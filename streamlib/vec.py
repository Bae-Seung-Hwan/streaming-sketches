"""
파라미터 스윕(수백 가지 설정)용 numpy 벡터화 버전.
sketches.py 의 스트리밍 클래스와 '같은 해시, 같은 인덱스 공식'을 쓰므로 결과가 비트 단위로 동일하다
(tests/test_equivalence.py 에서 검증). 해시값 (h1,h2) 를 한 번만 스트리밍으로 계산해 두고
여러 설정에 재사용하여 실험 시간을 줄이기 위한 용도이며, 처리시간 측정은 스트리밍 클래스로 별도 수행한다.
"""
import numpy as np
import mmh3

from .sketches import hll_alpha
import math


def hash_arrays(keys, seed=0):
    n = len(keys)
    h1 = np.empty(n, dtype=np.uint64)
    h2 = np.empty(n, dtype=np.uint64)
    for i, s in enumerate(keys):
        a, b = mmh3.hash64(s, seed, signed=False)
        h1[i] = a
        h2[i] = b
    return h1, h2


def _idx(h1, h2, i, m):
    # (h1 + i*h2) mod 2^64 mod m  — uint64 연산은 자연스럽게 2^64 에서 wrap
    with np.errstate(over="ignore"):
        return (h1 + np.uint64(i) * h2) % np.uint64(m)


# ---- Bloom
def bloom_build(h1, h2, m, k):
    bits = np.zeros(m, dtype=bool)
    for i in range(k):
        bits[_idx(h1, h2, i, m)] = True
    return bits


def bloom_query(bits, h1, h2, k):
    m = bits.shape[0]
    ok = np.ones(h1.shape[0], dtype=bool)
    for i in range(k):
        ok &= bits[_idx(h1, h2, i, m)]
    return ok


# ---- Count-Min
def cms_build(h1, h2, w, d):
    T = np.zeros((d, w), dtype=np.int64)
    for i in range(d):
        np.add.at(T[i], _idx(h1, h2, i, w).astype(np.int64), 1)
    return T


def cms_query(T, h1, h2):
    d, w = T.shape
    est = np.full(h1.shape[0], np.iinfo(np.int64).max, dtype=np.int64)
    for i in range(d):
        est = np.minimum(est, T[i][_idx(h1, h2, i, w).astype(np.int64)])
    return est


# ---- HyperLogLog
def _bitlen(w):
    w = w.copy()
    bl = np.zeros(w.shape[0], dtype=np.int64)
    for s in (32, 16, 8, 4, 2, 1):
        hi = (w >> np.uint64(s)) > 0
        bl[hi] += s
        w[hi] >>= np.uint64(s)
    bl[w > 0] += 1
    return bl


def hll_registers(h1, p):
    q = 64 - p
    j = (h1 >> np.uint64(q)).astype(np.int64)
    w = h1 & np.uint64((1 << q) - 1)
    rho = q - _bitlen(w) + 1
    reg = np.zeros(1 << p, dtype=np.int64)
    np.maximum.at(reg, j, rho)
    return reg


def hll_estimate(reg):
    m = reg.shape[0]
    Z = np.sum(np.power(2.0, -reg.astype(np.float64)))
    E = hll_alpha(m) * m * m / Z
    raw = E
    if E <= 2.5 * m:
        V = int(np.count_nonzero(reg == 0))
        if V:
            E = m * math.log(m / V)
    return E, raw
