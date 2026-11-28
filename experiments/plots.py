"""results/*.json → figures/*.png"""
import os, sys, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

BASE = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(BASE, "figures")
A = json.load(open(os.path.join(BASE, "results", "accuracy.json")))
P = json.load(open(os.path.join(BASE, "results", "perf.json")))

for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f:
        fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 9,
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#191919", "text.color": "#191919", "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 160, "savefig.bbox": "tight",
})
CAT = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]       # blue, orange, aqua, violet
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
GRAY = "#8a8a8a"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig)


# ---------------------------------------------------------------- Bloom
g = A["bloom_grid"]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
bs = [4, 6, 8, 10, 12, 16]
for c, b in zip(SEQ, bs):
    rows = [x for x in g if x["bits_per_elem"] == b]
    ks = [x["k"] for x in rows]
    ax[0].plot(ks, [max(x["fpr"], 2e-6) for x in rows], color=c, marker="o", ms=3.5, label=f"m/n={b}")
    ax[0].plot(ks, [x["fpr_theory"] for x in rows], color=c, lw=0.8, ls="--")
    best = min(rows, key=lambda x: x["fpr"])
    ax[0].plot(best["k"], best["fpr"], marker="o", ms=8, mfc="none", mec="#191919", mew=1)
    ax[0].text(14.3, max(rows[-1]["fpr"], 2e-6), f"m/n={b}", fontsize=7, va="center", color="#444444")
ax[0].set_yscale("log"); ax[0].set_xlabel("해시 함수 개수 k"); ax[0].set_ylabel("False Positive Rate (log)")
ax[0].set_title("(a) k 에 따른 FPR — 실선: 실측, 점선: 이론, ○: 최적 k", fontsize=9)
ax[0].set_xlim(0.5, 16.2)
# (b) 최적 k 에서의 bits/elem vs FPR
bb = sorted(set(x["bits_per_elem"] for x in g))
best = [min([x for x in g if x["bits_per_elem"] == b], key=lambda x: x["fpr"]) for b in bb]
ax[1].plot([x["bytes"] / 1e6 for x in best], [max(x["fpr"], 2e-6) for x in best], color=CAT[0], marker="o", ms=4, label="실측 (최적 k)")
ax[1].plot([x["bytes"] / 1e6 for x in best], [x["fpr_theory"] for x in best], color=GRAY, lw=1, ls="--", label="이론 (1-e^{-kn/m})^k")
for x in best:
    ax[1].annotate(f"{x['bits_per_elem']}b, k={x['k']}", (x["bytes"] / 1e6, max(x["fpr"], 2e-6)), fontsize=6.5,
                   xytext=(4, 3), textcoords="offset points", color="#666666")
ax[1].set_yscale("log"); ax[1].set_xlabel("Bloom Filter 크기 (MB)"); ax[1].set_ylabel("FPR (log)")
ax[1].set_title("(b) 메모리-정확도 곡선 (n = 1,000,209)", fontsize=9); ax[1].legend(fontsize=7.5)
save(fig, "bloom_k_mem.png")

G = A["bloom_growth"]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
pts = G["points"]
ax.plot([p["n"] / 1e3 for p in pts], [p["fpr"] for p in pts], color=CAT[0], marker="o", ms=3.5, label="실측 FPR")
ax.plot([p["n"] / 1e3 for p in pts], [p["fpr_theory"] for p in pts], color=GRAY, lw=1, ls="--", label="이론")
ax.plot([p["n"] / 1e3 for p in pts], [p["fill"] for p in pts], color=CAT[1], marker="s", ms=3.5, label="비트 채움률")
ax.axvline(250, color="#191919", lw=0.8, ls=":"); ax.text(258, 0.82, "설계 용량 n=250k (p=1%)", fontsize=7)
ax.set_xlabel("삽입된 원소 수 (천)"); ax.set_ylabel("비율"); ax.legend(fontsize=7.5, loc="upper left")
ax.set_title(f"용량 초과 시 FPR 붕괴 (m={G['m']:,}, k={G['k']})", fontsize=9)
save(fig, "bloom_growth.png")

# ---------------------------------------------------------------- CMS
def cms_heat(ax, C, title, metric="AAE"):
    ws = sorted(set(x["w"] for x in C["grid"])); ds = sorted(set(x["d"] for x in C["grid"]))
    M = np.array([[next(x[metric] for x in C["grid"] if x["w"] == w and x["d"] == d) for w in ws] for d in ds])
    im = ax.imshow(np.log10(M), cmap="Blues_r", aspect="auto", origin="lower")
    ax.set_xticks(range(len(ws)), [str(w) for w in ws], fontsize=7); ax.set_yticks(range(len(ds)), [str(d) for d in ds], fontsize=7)
    for i in range(len(ds)):
        for j in range(len(ws)):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=5.6,
                    color="white" if np.log10(v) < np.log10(M).mean() else "#191919")
    ax.set_xlabel("width w"); ax.set_ylabel("depth d"); ax.set_title(title, fontsize=9); ax.grid(False)
    return im

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
cms_heat(ax[0], A["cms_movie"], "(a) 영화 빈도 — 평균 절대오차(AAE)")
cms_heat(ax[1], A["cms_userday"], "(b) 사용자-일 빈도 — 평균 절대오차(AAE)")
save(fig, "cms_heat.png")

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3))
C = A["cms_movie"]
for c, d in zip([SEQ[0], SEQ[2], SEQ[3], SEQ[5]], [1, 2, 4, 8]):
    rows = [x for x in C["grid"] if x["d"] == d]
    ax[0].plot([x["w"] for x in rows], [x["AAE"] for x in rows], color=c, marker="o", ms=3.5, label=f"d={d}")
ws = sorted(set(x["w"] for x in C["grid"]))
ax[0].plot(ws, [math.e / w * C["N"] for w in ws], color=GRAY, lw=1, ls="--", label="εN = (e/w)·N")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("width w (log2)"); ax[0].set_ylabel("오차 (건, log)")
ax[0].set_title("(a) 영화 빈도: width·depth 와 AAE", fontsize=9); ax[0].legend(fontsize=7.5)
rows = [x for x in C["grid"] if x["d"] == 4]
ax[1].plot([x["w"] for x in rows], [x["ARE_heavy100"] for x in rows], color=CAT[0], marker="o", ms=3.5, label="상위 100개 영화")
ax[1].plot([x["w"] for x in rows], [x["ARE"] for x in rows], color=CAT[1], marker="s", ms=3.5, label="전체 3,706개 평균")
ax[1].plot([x["w"] for x in rows], [x["ARE_light"] for x in rows], color=CAT[2], marker="^", ms=3.5, label="평점 ≤10건 영화")
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("width w (d=4)"); ax[1].set_ylabel("평균 상대오차 (log, 1=100%)")
ax[1].axhline(0.05, color="#191919", lw=0.7, ls=":"); ax[1].text(18, 0.06, "5%", fontsize=7)
ax[1].set_title("(b) 빈도 구간별 상대오차 — heavy hitter 만 정확", fontsize=9); ax[1].legend(fontsize=7.5)
save(fig, "cms_width.png")

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=False)
for a, key, t in [(ax[0], "cms_movie", "(a) 영화"), (ax[1], "cms_userday", "(b) 사용자-일")]:
    for c, Cn in zip([SEQ[1], SEQ[3], SEQ[5]], [1024, 4096, 16384]):
        rows = [x for x in A[key]["budget"] if x["C"] == Cn]
        a.plot([x["d"] for x in rows], [x["AAE"] for x in rows], color=c, marker="o", ms=4, label=f"카운터 {Cn:,}개 ({Cn*4//1024}KB)")
    a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"]); a.set_yscale("log")
    a.set_xlabel("depth d (w = 예산/d)"); a.set_ylabel("AAE (log)"); a.set_title(t + " — 메모리 고정 시 depth 배분", fontsize=9)
    a.legend(fontsize=7)
save(fig, "cms_budget.png")

# ---------------------------------------------------------------- HLL
H = A["hll"]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3))
labels = dict(movie="영화 (3,706)", user="사용자 (6,040)", userday="사용자-일 (22,814)", pair="사용자-영화 (1,000,209)")
for c, k in zip(CAT, ["movie", "user", "userday", "pair"]):
    r = H[k]["res"]
    ax[0].plot([x["m"] for x in r], [x["rmse_rel"] * 100 for x in r], color=c, marker="o", ms=3.5, label=labels[k])
r = H["pair"]["res"]
ax[0].plot([x["m"] for x in r], [x["theory"] * 100 for x in r], color="#191919", lw=1, ls="--", label="이론 1.04/√m")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("레지스터 수 m = 2^p (= bytes)")
ax[0].set_ylabel("상대 RMSE (%) — 20 seeds"); ax[0].legend(fontsize=7); ax[0].set_title("(a) 레지스터 수와 오차", fontsize=9)
T = H["trace_userday"]
ax[1].plot([t["n"] / 1e3 for t in T], [t["true"] for t in T], color="#191919", lw=1.2, label="실제 고유 수")
for c, p in zip([CAT[1], CAT[0], CAT[2]], [6, 10, 14]):
    ax[1].plot([t["n"] / 1e3 for t in T], [t[f"p{p}"] for t in T], color=c, lw=1.2, alpha=0.95, label=f"HLL p={p} ({1<<p} B)")
ax[1].set_xlabel("처리한 이벤트 수 (천)"); ax[1].set_ylabel("고유 사용자-일 수"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) 스트림 진행 중 실시간 추정", fontsize=9)
save(fig, "hll.png")

# ---------------------------------------------------------------- Reservoir
RS = A["reservoir"]["rows"]
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))
for c, alg, mk in [(CAT[0], "R", "o"), (CAT[2], "L", "^"), (CAT[1], "first-k", "s")]:
    rows = [x for x in RS if x["alg"] == alg]
    nm = {"R": "Algorithm R", "L": "Algorithm L", "first-k": "앞 k개 (비교군)"}[alg]
    ax[0].plot([x["k"] for x in rows], [x["tvd"] for x in rows], color=c, marker=mk, ms=4, label=nm)
    ax[1].plot([x["k"] for x in rows], [x["ks"] for x in rows], color=c, marker=mk, ms=4, label=nm)
ks = [x["k"] for x in RS if x["alg"] == "R"]
ax[0].plot(ks, [0.03 * math.sqrt(1000 / k) for k in ks], color=GRAY, lw=1, ls="--", label="∝ 1/√k")
for a, t, yl in [(ax[0], "(a) 평점 분포 TVD", "Total Variation Distance"), (ax[1], "(b) 시간 분포 KS 통계량", "KS D")]:
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("표본 크기 k"); a.set_ylabel(yl); a.set_title(t, fontsize=9); a.legend(fontsize=6.8, loc="center right" if a is ax[1] else "upper right")
ph = A["reservoir"]["pos_hist"]["1000"]
ax[2].bar(range(1, 11), ph, color=CAT[0], width=0.8)
ax[2].axhline(0.1, color="#191919", lw=0.8, ls="--"); ax[2].set_ylim(0.08, 0.11)
ax[2].set_xticks(range(1, 11)); ax[2].set_xlabel("스트림 위치 10분위"); ax[2].set_ylabel("표본 비율")
ax[2].set_title("(c) R, k=1000, 50회 — 위치별 균등성", fontsize=9); ax[2].grid(axis="x", visible=False)
save(fig, "reservoir.png")

# ---------------------------------------------------------------- 메모리 / 시간
T = {(r["group"], r["label"]): r for r in P["time"]}
items = [
    ("Bloom vs set\n(사용자-영화 100만)", T[("bloom", "Exact set")], T[("bloom", "Bloom p=1% (m=9.59M,k=7)")], "Bloom p=1%"),
    ("CMS vs dict\n(영화 3,706종)", T[("cms", "Exact dict")], T[("cms", "CMS w=2048 d=4")], "CMS 2048×4"),
    ("CMS vs dict\n(사용자-일 22,814종)", T[("cms_ud", "Exact dict")], T[("cms_ud", "CMS w=2048 d=4")], "CMS 2048×4"),
    ("HLL vs set\n(사용자-영화 100만)", T[("hll", "Exact set")], T[("hll", "HLL p=14")], "HLL p=14"),
]
rv = {(r["label"], r["k"]): r for r in P["reservoir"]}
items.append(("Reservoir vs 전체적재\n(평점 레코드 100만)", rv[("Full load + random.sample", 1000)], rv[("Algorithm R", 10000)], "Reservoir k=10k"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
y = np.arange(len(items))
ex = [it[1]["mem_bytes"] for it in items]; sk = [it[2]["mem_bytes"] for it in items]
ax[0].barh(y + 0.2, ex, height=0.38, color=GRAY, label="정확 (Ground Truth)")
ax[0].barh(y - 0.2, sk, height=0.38, color=CAT[0], label="스트리밍 알고리즘")
for i in range(len(items)):
    ax[0].text(ex[i] * 1.15, y[i] + 0.2, f"{ex[i]/1e6:.2f} MB", va="center", fontsize=6.8)
    ax[0].text(sk[i] * 1.15, y[i] - 0.2, f"{sk[i]/1e3:.1f} KB  (×{ex[i]/sk[i]:.0f} 절감)", va="center", fontsize=6.8)
ax[0].set_xscale("log"); ax[0].set_yticks(y, [it[0] for it in items], fontsize=7.2); ax[0].invert_yaxis()
ax[0].set_xlabel("실측 메모리 (tracemalloc, bytes, log)", labelpad=1); ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2); ax[0].set_xlim(1e3, 2e10)
ax[0].set_title("(a) 메모리 사용량", fontsize=9); ax[0].grid(axis="y", visible=False)
# 처리량
labels2 = ["baseline (read+parse only)", "Exact set", "Bloom m=10n k=1", "Bloom m=10n k=7", "Bloom m=10n k=14",
           "Exact dict", "CMS w=2048 d=1", "CMS w=2048 d=4", "CMS w=2048 d=8", "CMS-CU w=2048 d=4", "HLL p=8", "HLL p=16"]
rows = []
for l in labels2:
    r = next(r for r in P["time"] if r["label"] == l and r["group"] not in ("cms_ud",))
    rows.append(r)
cols = [GRAY if ("Exact" in r["label"] or "baseline" in r["label"]) else CAT[0] for r in rows]
y2 = np.arange(len(rows))
ax[1].barh(y2, [r["throughput"] / 1e3 for r in rows], color=cols, height=0.65)
for i, r in enumerate(rows):
    ax[1].text(r["throughput"] / 1e3 + 40, i, f"{r['throughput']/1e3:,.0f}k/s", va="center", fontsize=6.8)
ax[1].set_yticks(y2, [r["label"].replace(" (read+parse only)", " (읽기+파싱)") for r in rows], fontsize=7); ax[1].invert_yaxis()
ax[1].set_xlabel("처리량 (천 이벤트/초, 파일 읽기 포함)"); ax[1].set_title("(b) 처리 시간 — 회색: 정확/기준선", fontsize=9)
ax[1].grid(axis="y", visible=False); ax[1].set_xlim(0, max(r["throughput"] for r in rows) / 1e3 * 1.25)
save(fig, "mem_time.png")
print("figures saved")
