"""스트리밍 구현의 정확성 검증 + 벡터화 버전과의 비트 단위 동일성 검증"""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from streamlib.sketches import BloomFilter, CountMinSketch, HyperLogLog, reservoir_R, reservoir_L
from streamlib import vec
from streamlib.stream import key_stream


def main():
    keys = []
    for i, s in enumerate(key_stream("pair")):
        keys.append(s)
        if i == 200_000 - 1:
            break
    movies = [s for i, s in zip(range(200_000), key_stream("movie"))]
    h1, h2 = vec.hash_arrays(keys)

    # Bloom: false negative 없음 + 벡터화와 동일한 비트
    bf = BloomFilter(m=2_000_003, k=7)
    for s in keys:
        bf.add(s)
    assert all(s in bf for s in keys), "Bloom false negative!"
    bits = vec.bloom_build(h1, h2, bf.m, bf.k)
    stream_bits = np.unpackbits(np.frombuffer(bf.bits, dtype=np.uint8), bitorder="little")[: bf.m].astype(bool)
    assert np.array_equal(bits, stream_bits), "Bloom vec != stream"

    # CMS: 과소추정 없음 + 벡터화와 동일한 테이블
    cms = CountMinSketch(width=512, depth=4)
    for s in movies:
        cms.add(s)
    m1, m2 = vec.hash_arrays(movies)
    T = vec.cms_build(m1, m2, 512, 4)
    assert all(np.array_equal(np.array(cms.rows[i]), T[i]) for i in range(4)), "CMS vec != stream"
    from collections import Counter
    true = Counter(movies)
    assert all(cms.estimate(k) >= v for k, v in true.items()), "CMS underestimate!"
    cu = CountMinSketch(width=512, depth=4, conservative=True)
    for s in movies:
        cu.add(s)
    assert all(true[k] <= cu.estimate(k) <= cms.estimate(k) for k in true), "CU bound violated"

    # HLL: 벡터화 레지스터 동일 + merge = 전체 스트림 결과
    for p in (4, 10, 14):
        h = HyperLogLog(p)
        for s in keys:
            h.add(s)
        reg = vec.hll_registers(h1, p)
        assert np.array_equal(np.frombuffer(bytes(h.reg), dtype=np.uint8).astype(np.int64), reg), f"HLL vec != stream p={p}"
        assert abs(vec.hll_estimate(reg)[0] - h.count()) < 1e-6
    a, b, c = HyperLogLog(12), HyperLogLog(12), HyperLogLog(12)
    for i, s in enumerate(keys):
        (a if i % 2 else b).add(s)
        c.add(s)
    a.merge(b)
    assert a.reg == c.reg, "HLL merge mismatch"

    # Reservoir: 크기 k, 원소는 스트림에 존재, 중복 없음
    for alg in (reservoir_R, reservoir_L):
        S = alg(range(100_000), 1000, random.Random(1))
        assert len(S) == 1000 and len(set(S)) == 1000 and all(0 <= x < 100_000 for x in S)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
