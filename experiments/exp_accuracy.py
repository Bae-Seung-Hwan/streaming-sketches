"""정확도 + 자료구조 크기 + 파라미터 스윕 실험.  결과: results/accuracy.json"""
import os, sys, json, math, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from collections import Counter
import numpy as np
from streamlib import vec
from streamlib.sketches import BloomFilter, CountMinSketch, reservoir_R, reservoir_L
from streamlib.stream import key_stream, rating_stream

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "accuracy.json")
R = {}
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- 스트림 1회 통과: 키 수집 + Ground Truth
pairs, movies, userdays, users = [], [], [], []
ratings, tss = [], []
for u, m, r, t in rating_stream():
    pairs.append(u + ":" + m); movies.append(m); users.append(u)
    userdays.append(u + ":" + str(int(t) // 86400))
    ratings.append(int(r)); tss.append(int(t))
N = len(pairs)
ratings = np.array(ratings); tss = np.array(tss)
gt_pairs = set(pairs)
log("N =", N, "distinct pairs", len(gt_pairs))
R["dataset"] = dict(N=N, users=len(set(users)), movies=len(set(movies)), userdays=len(set(userdays)),
                    pairs=len(gt_pairs), rating_mean=float(ratings.mean()),
                    rating_dist=[float((ratings == v).mean()) for v in range(1, 6)],
                    ts_min=int(tss.min()), ts_max=int(tss.max()))

# ================================================================= 1. Bloom Filter
log("Bloom")
rng = random.Random(42)
uid = sorted(set(users), key=int); mid = sorted(set(movies), key=int)
neg = set()
while len(neg) < 200_000:
    q = rng.choice(uid) + ":" + rng.choice(mid)
    if q not in gt_pairs:
        neg.add(q)
neg = sorted(neg)
h1, h2 = vec.hash_arrays(pairs)
q1, q2 = vec.hash_arrays(neg)

grid = []
for b in [2, 4, 6, 8, 10, 12, 16, 20]:
    m = b * N
    for k in range(1, 15):
        bits = vec.bloom_build(h1, h2, m, k)
        assert vec.bloom_query(bits, h1, h2, k).all()           # false negative 0
        fp = float(vec.bloom_query(bits, q1, q2, k).mean())
        grid.append(dict(bits_per_elem=b, m=m, k=k, fpr=fp,
                         fpr_theory=(1 - math.exp(-k * N / m)) ** k,
                         fill=float(bits.mean()), bytes=(m + 7) // 8))
R["bloom_grid"] = grid

design = []
for p in [0.2, 0.1, 0.05, 0.01, 0.001, 0.0001]:
    bf = BloomFilter.for_capacity(N, p)
    bits = vec.bloom_build(h1, h2, bf.m, bf.k)
    design.append(dict(target=p, m=bf.m, k=bf.k, bytes=(bf.m + 7) // 8,
                       bits_per_elem=bf.m / N, fpr=float(vec.bloom_query(bits, q1, q2, bf.k).mean())))
R["bloom_design"] = design

# 용량 초과(over-fill): n=250,000 / p=1% 로 설계한 필터에 100만 개를 계속 넣을 때
bf = BloomFilter.for_capacity(250_000, 0.01)
growth = []
for n in list(range(50_000, N, 50_000)) + [N]:
    bits = vec.bloom_build(h1[:n], h2[:n], bf.m, bf.k)
    growth.append(dict(n=n, fpr=float(vec.bloom_query(bits, q1, q2, bf.k).mean()),
                       fpr_theory=(1 - math.exp(-bf.k * n / bf.m)) ** bf.k, fill=float(bits.mean())))
R["bloom_growth"] = dict(m=bf.m, k=bf.k, design_n=250_000, points=growth)
log("Bloom done")

# ================================================================= 2. Count-Min Sketch
def cms_metrics(T, k1, k2, truth_arr, Ntot, w):
    est = vec.cms_query(T, k1, k2)
    err = est - truth_arr
    assert (err >= 0).all()
    order = np.argsort(-truth_arr)
    heavy = order[:100]
    light = truth_arr <= 10
    top20_true = set(order[:20].tolist())
    top20_est = set(np.argsort(-est, kind="stable")[:20].tolist())
    eps = math.e / w
    return dict(AAE=float(err.mean()), ARE=float((err / truth_arr).mean()),
                max_err=int(err.max()), frac_exceed_bound=float((err > eps * Ntot).mean()),
                ARE_heavy100=float((err[heavy] / truth_arr[heavy]).mean()),
                ARE_light=float((err[light] / truth_arr[light]).mean()) if light.any() else None,
                exact_frac=float((err == 0).mean()),
                top20_precision=len(top20_true & top20_est) / 20)


def cms_block(name, stream_keys):
    log("CMS", name)
    cnt = Counter(stream_keys)
    items = list(cnt.keys())
    truth = np.array([cnt[x] for x in items], dtype=np.int64)
    Ntot = int(truth.sum())
    out = dict(distinct=len(items), N=Ntot, grid=[], budget=[])
    SEEDS = range(5)
    hashed = {}
    for s in SEEDS:
        a1, a2 = vec.hash_arrays(stream_keys, seed=s)   # 스트림 전체 해시(갱신용)
        b1, b2 = vec.hash_arrays(items, seed=s)          # 조회용
        hashed[s] = (a1, a2, b1, b2)
    widths = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    depths = [1, 2, 3, 4, 5, 6, 8, 10]
    for w in widths:
        for d in depths:
            ms = []
            for s in SEEDS:
                a1, a2, b1, b2 = hashed[s]
                ms.append(cms_metrics(vec.cms_build(a1, a2, w, d), b1, b2, truth, Ntot, w))
            agg = {k: float(np.mean([x[k] for x in ms])) for k in ms[0] if ms[0][k] is not None}
            agg.update(w=w, d=d, bytes=4 * w * d, eps=math.e / w, delta=math.exp(-d))
            out["grid"].append(agg)
    for C in [1024, 4096, 16384]:
        for d in [1, 2, 4, 8, 16]:
            w = C // d
            ms = []
            for s in SEEDS:
                a1, a2, b1, b2 = hashed[s]
                ms.append(cms_metrics(vec.cms_build(a1, a2, w, d), b1, b2, truth, Ntot, w))
            agg = {k: float(np.mean([x[k] for x in ms])) for k in ms[0] if ms[0][k] is not None}
            agg.update(C=C, w=w, d=d, bytes=4 * C)
            out["budget"].append(agg)
    # Conservative Update (스트리밍 클래스로 직접 실행, seed 0)
    cu = []
    for w in [64, 256, 1024, 4096]:
        d = 4
        std, con = CountMinSketch(w, d, 0), CountMinSketch(w, d, 0, conservative=True)
        for x in stream_keys:
            std.add(x); con.add(x)
        e_s = np.array([std.estimate(x) for x in items]); e_c = np.array([con.estimate(x) for x in items])
        cu.append(dict(w=w, d=d, ARE_std=float(((e_s - truth) / truth).mean()),
                       ARE_cu=float(((e_c - truth) / truth).mean()),
                       AAE_std=float((e_s - truth).mean()), AAE_cu=float((e_c - truth).mean())))
    out["conservative"] = cu
    out["truth_sorted"] = sorted(truth.tolist(), reverse=True)
    return out

R["cms_movie"] = cms_block("movie", movies)
R["cms_userday"] = cms_block("userday", userdays)
log("CMS done")

# ================================================================= 3. HyperLogLog
log("HLL")
hll = {}
streams = dict(movie=movies, user=users, userday=userdays, pair=pairs)
SEEDS = range(20)
for name, ks in streams.items():
    true = len(set(ks))
    rows = {p: [] for p in range(4, 17)}
    rows_raw = {p: [] for p in range(4, 17)}
    for s in SEEDS:
        a1, _ = vec.hash_arrays(ks, seed=s)
        for p in range(4, 17):
            E, raw = vec.hll_estimate(vec.hll_registers(a1, p))
            rows[p].append((E - true) / true); rows_raw[p].append((raw - true) / true)
    hll[name] = dict(true=true, res=[dict(p=p, m=1 << p, bytes=1 << p,
                                          mean_rel=float(np.mean(rows[p])),
                                          mean_abs_rel=float(np.mean(np.abs(rows[p]))),
                                          rmse_rel=float(np.sqrt(np.mean(np.square(rows[p])))),
                                          rmse_rel_raw=float(np.sqrt(np.mean(np.square(rows_raw[p])))),
                                          theory=1.04 / math.sqrt(1 << p)) for p in range(4, 17)])
    log(" ", name, true)
# 스트림 진행에 따른 추정치 추적 (userday: 중복이 많은 실제 '고유 사용자-일')
a1, _ = vec.hash_arrays(userdays, seed=0)
trace = []
seen = set(); true_prefix = []
cps = set(np.linspace(10_000, N, 60, dtype=int).tolist())
for i, x in enumerate(userdays, 1):
    seen.add(x)
    if i in cps:
        true_prefix.append((i, len(seen)))
for n, t in true_prefix:
    row = dict(n=n, true=t)
    for p in (6, 10, 14):
        row[f"p{p}"] = vec.hll_estimate(vec.hll_registers(a1[:n], p))[0]
    trace.append(row)
hll["trace_userday"] = trace
R["hll"] = hll
log("HLL done")

# ================================================================= 4. Reservoir Sampling
log("Reservoir")
true_dist = np.array([(ratings == v).mean() for v in range(1, 6)])
movie_idx = np.array([int(m) for m in movies])
mcount = Counter(movies); top100 = [int(k) for k, _ in mcount.most_common(100)]
top100_true = np.array([mcount[str(k)] for k in top100])
ts_sorted = np.sort(tss)

def ks_stat(sample_ts):
    s = np.sort(sample_ts)
    cdf_s = np.arange(1, len(s) + 1) / len(s)
    cdf_t = np.searchsorted(ts_sorted, s, side="right") / N
    return float(np.max(np.abs(cdf_s - cdf_t)))

res_rows = []
TRIALS = 50
pos_hist = {}
for k in [100, 500, 1000, 5000, 10000, 50000]:
    for alg_name, alg in [("R", reservoir_R), ("L", reservoir_L), ("first-k", None)]:
        errs, tvds, kss, freq_are = [], [], [], []
        hist = np.zeros(10)
        for t in range(TRIALS if alg else 1):
            if alg:
                S = np.array(alg(range(N), k, random.Random(1000 * k + t)))  # 스트림 위치를 샘플링
            else:
                S = np.arange(k)                                            # 비교군: 앞에서 k 개
            hist += np.bincount(S * 10 // N, minlength=10)
            rs = ratings[S]
            errs.append(abs(rs.mean() - ratings.mean()))
            tvds.append(0.5 * np.abs(np.array([(rs == v).mean() for v in range(1, 6)]) - true_dist).sum())
            kss.append(ks_stat(tss[S]))
            sc = Counter(movie_idx[S].tolist())
            est = np.array([sc.get(m, 0) * N / k for m in top100])
            freq_are.append(float(np.mean(np.abs(est - top100_true) / top100_true)))
        exp_cnt = hist.sum() / 10
        chi2 = float(((hist - exp_cnt) ** 2 / exp_cnt).sum())
        res_rows.append(dict(k=k, alg=alg_name, mean_abs_err=float(np.mean(errs)), tvd=float(np.mean(tvds)),
                             ks=float(np.mean(kss)), top100_freq_ARE=float(np.mean(freq_are)),
                             chi2_pos=chi2, bytes=k * 16))
        if alg_name == "R":
            pos_hist[k] = (hist / hist.sum()).tolist()
    log("  k", k)
R["reservoir"] = dict(rows=res_rows, pos_hist=pos_hist, trials=TRIALS)

json.dump(R, open(OUT, "w"), indent=1)
log("saved", OUT)
