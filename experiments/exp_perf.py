"""처리 시간(스트리밍 클래스, 파일에서 한 줄씩) + 실제 메모리(tracemalloc) 측정. 결과: results/perf.json"""
import os, sys, json, time, random, statistics, tracemalloc, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from streamlib.sketches import BloomFilter, CountMinSketch, HyperLogLog, reservoir_R, reservoir_L
from streamlib.stream import key_stream, rating_stream

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "perf.json")
REPS = 5
N = 1_000_209


class ExactSet:
    def __init__(self): self.s = set()
    def add(self, x): self.s.add(x)


class ExactDict:
    def __init__(self): self.d = {}
    def add(self, x): self.d[x] = self.d.get(x, 0) + 1


def make_cases():
    C = []
    C.append(("baseline", "pair", "baseline (read+parse only)", None))
    C.append(("baseline", "movie", "baseline (read+parse only)", None))
    # Bloom
    C.append(("bloom", "pair", "Exact set", ExactSet))
    C.append(("bloom", "pair", "Bloom p=1% (m=9.59M,k=7)", lambda: BloomFilter.for_capacity(N, 0.01)))
    for k in [1, 3, 5, 7, 10, 14]:
        C.append(("bloom_k", "pair", f"Bloom m=10n k={k}", (lambda k=k: BloomFilter(10 * N, k))))
    # CMS
    C.append(("cms", "movie", "Exact dict", ExactDict))
    for d in [1, 2, 4, 8]:
        C.append(("cms", "movie", f"CMS w=2048 d={d}", (lambda d=d: CountMinSketch(2048, d))))
    C.append(("cms", "movie", "CMS-CU w=2048 d=4", lambda: CountMinSketch(2048, 4, conservative=True)))
    C.append(("cms_ud", "userday", "Exact dict", ExactDict))
    C.append(("cms_ud", "userday", "CMS w=2048 d=4", lambda: CountMinSketch(2048, 4)))
    # HLL
    C.append(("hll", "pair", "Exact set", ExactSet))
    for p in [8, 12, 14, 16]:
        C.append(("hll", "pair", f"HLL p={p}", (lambda p=p: HyperLogLog(p))))
    return C


def run_struct(stream_kind, factory):
    t = time.perf_counter()
    if factory is None:
        for x in key_stream(stream_kind):
            pass
        return time.perf_counter() - t, None
    obj = factory()
    add = obj.add
    for x in key_stream(stream_kind):
        add(x)
    return time.perf_counter() - t, obj


def measure_mem(stream_kind, factory):
    gc.collect()
    tracemalloc.start()
    _, obj = run_struct(stream_kind, factory)
    gc.collect()
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del obj
    return cur, peak


def main():
    out = {"time": [], "query": [], "reservoir": [], "hll_count": []}
    for group, kind, label, fac in make_cases():
        ts = [run_struct(kind, fac)[0] for _ in range(REPS)]
        t = statistics.median(ts)
        mem = measure_mem(kind, fac) if fac else (0, 0)
        row = dict(group=group, stream=kind, label=label, time_s=t, throughput=N / t,
                   mem_bytes=mem[0], peak_bytes=mem[1])
        if fac:
            o = fac()
            row["nominal_bytes"] = o.nbytes() if hasattr(o, "nbytes") else None
        out["time"].append(row)
        print(f"{label:35s} {t:6.2f}s  {N/t/1e3:7.1f}k/s  mem={mem[0]/1e6:8.2f}MB", flush=True)

    # 조회 속도: 양성 200k + 음성 200k
    pos = [x for _, x in zip(range(200_000), key_stream("pair"))]
    rng = random.Random(7)
    neg = [f"{rng.randint(1, 6040)}:{rng.randint(100000, 999999)}" for _ in range(200_000)]
    bf = BloomFilter.for_capacity(N, 0.01); s = set()
    for x in key_stream("pair"):
        bf.add(x); s.add(x)
    for name, st in [("Bloom p=1%", bf), ("Exact set", s)]:
        t = time.perf_counter(); c = sum(1 for x in pos if x in st); tp = time.perf_counter() - t
        t = time.perf_counter(); c2 = sum(1 for x in neg if x in st); tn = time.perf_counter() - t
        out["query"].append(dict(label=name, pos_qps=len(pos) / tp, neg_qps=len(neg) / tn,
                                 pos_hit=c / len(pos), neg_hit=c2 / len(neg)))
    # HLL count() 비용
    for p in [8, 12, 14, 16]:
        h = HyperLogLog(p)
        for x in key_stream("pair"):
            h.add(x)
        t = time.perf_counter()
        for _ in range(20):
            h.count()
        out["hll_count"].append(dict(p=p, ms=(time.perf_counter() - t) / 20 * 1e3))

    # Reservoir: 레코드 튜플 스트림
    for k in [1000, 10000]:
        for name, alg in [("Algorithm R", reservoir_R), ("Algorithm L", reservoir_L)]:
            ts = []
            for r in range(REPS):
                t = time.perf_counter(); S = alg(rating_stream(), k, random.Random(r)); ts.append(time.perf_counter() - t)
            gc.collect(); tracemalloc.start()
            S = alg(rating_stream(), k, random.Random(0)); gc.collect()
            cur, _ = tracemalloc.get_traced_memory(); tracemalloc.stop(); del S
            out["reservoir"].append(dict(k=k, label=name, time_s=statistics.median(ts), mem_bytes=cur))
            print(name, k, statistics.median(ts), cur, flush=True)
    ts = []
    for r in range(REPS):
        t = time.perf_counter(); L = list(rating_stream()); random.Random(r).sample(L, 1000); ts.append(time.perf_counter() - t); del L
    gc.collect(); tracemalloc.start(); L = list(rating_stream()); gc.collect()
    cur, _ = tracemalloc.get_traced_memory(); tracemalloc.stop(); del L
    out["reservoir"].append(dict(k=1000, label="Full load + random.sample", time_s=statistics.median(ts), mem_bytes=cur))
    t = time.perf_counter()
    for x in rating_stream():
        pass
    out["reservoir_baseline"] = time.perf_counter() - t
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
