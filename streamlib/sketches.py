"""
스트리밍 알고리즘 직접 구현 (외부 라이브러리는 해시 함수 mmh3 만 사용)

- BloomFilter            : 원소 포함 여부 근사 판정 (Kirsch-Mitzenmacher double hashing)
- CountMinSketch         : 항목별 빈도 근사 추정 (+ Conservative Update 변형)
- HyperLogLog            : 고유 원소 개수 근사 추정 (small-range 보정, merge 지원)
- reservoir_R / reservoir_L : 균등 무작위 표본 추출 (Vitter Algorithm R, Li Algorithm L)

모든 해시는 MurmurHash3 x64-128 (mmh3.hash64) 의 상위/하위 64bit (h1, h2) 를 사용한다.
i 번째 해시 = (h1 + i*h2) mod 2^64 mod m  →  numpy uint64 벡터 연산과 비트 단위로 동일한 결과를 낸다.
"""
import math
import random
from array import array

import mmh3

MASK64 = (1 << 64) - 1


def hash_pair(item: str, seed: int = 0):
    """item -> (h1, h2) 두 개의 독립적인 64bit 해시"""
    return mmh3.hash64(item, seed, signed=False)


# ---------------------------------------------------------------- Bloom Filter
class BloomFilter:
    """m 비트 배열 + k 개 해시. 삽입: k 비트를 1로, 조회: k 비트가 모두 1이면 '있음'(오탐 가능)."""

    def __init__(self, m: int, k: int, seed: int = 0):
        self.m, self.k, self.seed = int(m), int(k), seed
        self.bits = bytearray((self.m + 7) // 8)   # 1 bit / 슬롯
        self.n = 0

    @classmethod
    def for_capacity(cls, n: int, fpr: float, seed: int = 0):
        """목표 원소 수 n, 목표 오탐률 p 에 대한 최적 파라미터
        m = -n ln p / (ln 2)^2,  k = (m/n) ln 2"""
        m = math.ceil(-n * math.log(fpr) / (math.log(2) ** 2))
        k = max(1, round(m / n * math.log(2)))
        return cls(m, k, seed)

    def add(self, item: str):
        h1, h2 = mmh3.hash64(item, self.seed, signed=False)
        m, b = self.m, self.bits
        for i in range(self.k):
            j = ((h1 + i * h2) & MASK64) % m
            b[j >> 3] |= 1 << (j & 7)
        self.n += 1

    def __contains__(self, item: str) -> bool:
        h1, h2 = mmh3.hash64(item, self.seed, signed=False)
        m, b = self.m, self.bits
        for i in range(self.k):
            j = ((h1 + i * h2) & MASK64) % m
            if not (b[j >> 3] >> (j & 7)) & 1:
                return False
        return True

    def fill_ratio(self) -> float:
        return sum(bin(x).count("1") for x in self.bits) / self.m

    def theoretical_fpr(self, n=None) -> float:
        n = self.n if n is None else n
        return (1 - math.exp(-self.k * n / self.m)) ** self.k

    def nbytes(self) -> int:
        return len(self.bits)


# ------------------------------------------------------------- Count-Min Sketch
class CountMinSketch:
    """depth(d) x width(w) 카운터 행렬. 갱신: 각 행에서 해시 위치 +c, 조회: d 개 카운터의 최솟값.
    보장: est >= true,  P[est - true > (e/w) N] <= e^-d"""

    def __init__(self, width: int, depth: int, seed: int = 0, conservative: bool = False):
        self.w, self.d, self.seed = int(width), int(depth), seed
        self.conservative = conservative
        self.rows = [array("I", bytes(4 * self.w)) for _ in range(self.d)]  # uint32 카운터
        self.N = 0

    def _cols(self, item):
        h1, h2 = mmh3.hash64(item, self.seed, signed=False)
        w = self.w
        return [((h1 + i * h2) & MASK64) % w for i in range(self.d)]

    def add(self, item: str, c: int = 1):
        cols = self._cols(item)
        rows = self.rows
        if not self.conservative:
            for r, j in zip(rows, cols):
                r[j] += c
        else:
            # Conservative Update: 현재 추정치 + c 까지만 끌어올림 (과대추정 감소)
            target = min(r[j] for r, j in zip(rows, cols)) + c
            for r, j in zip(rows, cols):
                if r[j] < target:
                    r[j] = target
        self.N += c

    def estimate(self, item: str) -> int:
        return min(r[j] for r, j in zip(self.rows, self._cols(item)))

    def nbytes(self) -> int:
        return 4 * self.w * self.d


# ------------------------------------------------------------------ HyperLogLog
def hll_alpha(m: int) -> float:
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1 + 1.079 / m)


class HyperLogLog:
    """m = 2^p 개 레지스터. 해시 상위 p 비트로 버킷 선택, 나머지 비트의 leading-zero+1 의 최댓값 기록.
    E = alpha_m * m^2 / sum 2^-M[j],  표준오차 ~ 1.04/sqrt(m)"""

    def __init__(self, p: int, seed: int = 0):
        assert 4 <= p <= 18
        self.p, self.m, self.seed = p, 1 << p, seed
        self.reg = bytearray(self.m)            # 레지스터 1 byte (값 <= 61)
        self._q = 64 - p
        self._qmask = (1 << self._q) - 1

    def add(self, item: str):
        x = mmh3.hash64(item, self.seed, signed=False)[0]
        j = x >> self._q
        w = x & self._qmask
        rho = self._q - w.bit_length() + 1
        if rho > self.reg[j]:
            self.reg[j] = rho

    def count(self) -> float:
        m = self.m
        Z = sum(2.0 ** -r for r in self.reg)
        E = hll_alpha(m) * m * m / Z
        if E <= 2.5 * m:                       # small-range 보정 (Linear Counting)
            V = self.reg.count(0)
            if V:
                E = m * math.log(m / V)
        return E                                # 64bit 해시이므로 large-range 보정 불필요

    def merge(self, other: "HyperLogLog"):
        assert self.p == other.p and self.seed == other.seed
        self.reg = bytearray(max(a, b) for a, b in zip(self.reg, other.reg))

    def nbytes(self) -> int:
        return self.m


# ----------------------------------------------------------- Reservoir Sampling
def reservoir_R(stream, k: int, rng: random.Random):
    """Vitter Algorithm R: i 번째(1-based) 원소를 확률 k/i 로 채택해 무작위 위치 교체. O(N)"""
    R = []
    for i, x in enumerate(stream, 1):
        if i <= k:
            R.append(x)
        else:
            j = rng.randrange(i)          # 0..i-1
            if j < k:
                R[j] = x
    return R


def reservoir_L(stream, k: int, rng: random.Random):
    """Li Algorithm L: 다음 채택 위치까지 기하분포로 '건너뛰기'. 난수 호출 O(k(1+log(N/k)))"""
    R = []
    it = iter(stream)
    for x in it:
        R.append(x)
        if len(R) == k:
            break
    if len(R) < k:
        return R
    W = math.exp(math.log(rng.random()) / k)
    skip = math.floor(math.log(rng.random()) / math.log(1 - W))
    for x in it:
        if skip > 0:
            skip -= 1
            continue
        R[rng.randrange(k)] = x
        W *= math.exp(math.log(rng.random()) / k)
        skip = math.floor(math.log(rng.random()) / math.log(1 - W))
    return R
