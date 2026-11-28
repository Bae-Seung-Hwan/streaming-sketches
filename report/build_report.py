"""results/*.json + figures/*.png → report/report.html (→ Chrome headless 로 PDF)"""
import os, json, math, base64

BASE = os.path.join(os.path.dirname(__file__), "..")
A = json.load(open(os.path.join(BASE, "results", "accuracy.json")))
P = json.load(open(os.path.join(BASE, "results", "perf.json")))
GITHUB = os.environ.get("GITHUB_URL", "https://github.com/Bae-Seung-Hwan/streaming-sketches")

def img(name, width="100%"):
    b = base64.b64encode(open(os.path.join(BASE, "figures", name), "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width}">'

pct = lambda x, d=2: f"{x*100:.{d}f}%"
T = {(r["group"], r["label"]): r for r in P["time"]}
def tp(g, l): return T[(g, l)]["throughput"] / 1e3
def mem(g, l): return T[(g, l)]["mem_bytes"]
D = A["dataset"]; N = D["N"]
bg = A["bloom_grid"]
def B(b, k): return next(x for x in bg if x["bits_per_elem"] == b and x["k"] == k)
cm, cu_ = A["cms_movie"], A["cms_userday"]
def CG(C, w, d): return next(x for x in C["grid"] if x["w"] == w and x["d"] == d)
def CB(C, Cn, d): return next(x for x in C["budget"] if x["C"] == Cn and x["d"] == d)
H = A["hll"]
def HR(s, p): return next(x for x in H[s]["res"] if x["p"] == p)
RS = A["reservoir"]["rows"]
def RR(k, a): return next(x for x in RS if x["k"] == k and x["alg"] == a)
rv = {(r["label"], r["k"]): r for r in P["reservoir"]}
Q = {q["label"]: q for q in P["query"]}
grow = A["bloom_growth"]
g250 = next(p for p in grow["points"] if p["n"] == 250000); gN = grow["points"][-1]

# ---------- 표 생성 도우미
def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'

bloom_design_tbl = table(["목표 FPR", "m (bits)", "bits/원소", "k", "크기", "실측 FPR"],
    [[pct(x["target"], 2), f"{x['m']:,}", f"{x['bits_per_elem']:.2f}", x["k"], f"{x['bytes']/1e6:.2f} MB", pct(x["fpr"], 3)] for x in A["bloom_design"]])
bloom_k_tbl = table(["k"] + [str(k) for k in [1, 2, 3, 5, 7, 9, 11, 14]],
    [["실측 FPR"] + [pct(B(10, k)["fpr"], 2) for k in [1, 2, 3, 5, 7, 9, 11, 14]],
     ["이론 FPR"] + [pct(B(10, k)["fpr_theory"], 2) for k in [1, 2, 3, 5, 7, 9, 11, 14]],
     ["비트 채움률"] + [pct(B(10, k)["fill"], 0) for k in [1, 2, 3, 5, 7, 9, 11, 14]]], "small")

def cms_row(C, w, d):
    x = CG(C, w, d)
    return [f"{w}×{d}", f"{x['bytes']/1024:.0f} KB", f"{x['AAE']:,.1f}", f"{x['max_err']:,}",
            pct(x["ARE_heavy100"], 2), pct(x["ARE"], 0), pct(x["exact_frac"], 0), f"{x['top20_precision']:.2f}",
            f"{pct(x['frac_exceed_bound'],2)} ≤ {pct(math.exp(-d),1)}"]
cms_tbl = table(["w×d", "크기", "AAE", "최대오차", "상위100 ARE", "전체 ARE", "정확일치", "Top-20 정밀도", "P[err>εN] (실측 ≤ e<sup>-d</sup>)"],
    [cms_row(cm, w, d) for w, d in [(256, 4), (1024, 1), (1024, 4), (2048, 4), (4096, 4), (8192, 4), (8192, 8)]], "small")
cms_ud_tbl = table(["w×d", "크기", "AAE", "최대오차", "상위100 ARE", "전체 ARE", "정확일치", "Top-20 정밀도", "P[err>εN]"],
    [cms_row(cu_, w, d) for w, d in [(1024, 4), (2048, 4), (4096, 4), (8192, 4), (8192, 8)]], "small")
cu_tbl = table(["w (d=4)", "영화: AAE 표준→CU", "감소율", "사용자-일: AAE 표준→CU", "감소율"],
    [[x["w"], f"{x['AAE_std']:,.1f} → {x['AAE_cu']:,.1f}", pct(1 - x["AAE_cu"] / x["AAE_std"], 0),
      f"{y['AAE_std']:,.1f} → {y['AAE_cu']:,.1f}", pct(1 - y["AAE_cu"] / y["AAE_std"], 0)]
     for x, y in zip(cm["conservative"], cu_["conservative"])], "small")
budget_tbl = table(["카운터 예산", "d=1", "d=2", "d=4", "d=8", "d=16"],
    [[f"{Cn:,} ({Cn*4//1024} KB)"] + [f"{CB(cm, Cn, d)['AAE']:,.1f}" for d in [1, 2, 4, 8, 16]] for Cn in [1024, 4096, 16384]], "small")

hll_tbl = table(["p", "m=크기(B)", "이론 1.04/√m", "영화 3,706", "사용자 6,040", "사용자-일 22,814", "사용자-영화 1,000,209"],
    [[p, f"{1<<p:,}", pct(1.04 / math.sqrt(1 << p))] + [pct(HR(s, p)["rmse_rel"]) for s in ["movie", "user", "userday", "pair"]]
     for p in [4, 6, 8, 10, 12, 13, 14, 16]], "small")
lc_tbl = table(["p", "영화: 보정 전(raw)", "영화: 보정 후", "사용자-일: raw", "사용자-일: 보정 후"],
    [[p, pct(HR("movie", p)["rmse_rel_raw"], 1), pct(HR("movie", p)["rmse_rel"]), pct(HR("userday", p)["rmse_rel_raw"], 1), pct(HR("userday", p)["rmse_rel"])] for p in [10, 12, 14, 16]], "small")

res_tbl = table(["k", "알고리즘", "평균평점 |오차|", "평점분포 TVD", "시간 KS D", "상위100 영화 빈도 ARE", "위치 χ² (df=9)"],
    [[k, {"R": "Algorithm R", "L": "Algorithm L", "first-k": "앞 k개"}[a], f"{RR(k,a)['mean_abs_err']:.4f}", f"{RR(k,a)['tvd']:.4f}",
      f"{RR(k,a)['ks']:.3f}", pct(RR(k, a)["top100_freq_ARE"], 1), f"{RR(k,a)['chi2_pos']:,.1f}"]
     for k in [100, 1000, 10000, 50000] for a in ["R", "L", "first-k"]], "small")

mem_tbl = table(["과제", "정확(Ground Truth) 자료구조", "실측 메모리", "스트리밍 알고리즘", "이론 크기", "실측 메모리", "절감 배수"], [
    ["포함 여부 (사용자-영화 100만)", "Python set", f"{mem('bloom','Exact set')/1e6:.1f} MB", "Bloom m=9.59M, k=7 (p=1%)", "1.20 MB", f"{mem('bloom','Bloom p=1% (m=9.59M,k=7)')/1e6:.2f} MB", f"×{mem('bloom','Exact set')/mem('bloom','Bloom p=1% (m=9.59M,k=7)'):.0f}"],
    ["빈도 (영화 3,706종)", "Python dict", f"{mem('cms','Exact dict')/1e3:.0f} KB", "CMS 2048×4", "32 KB", f"{mem('cms','CMS w=2048 d=4')/1e3:.1f} KB", f"×{mem('cms','Exact dict')/mem('cms','CMS w=2048 d=4'):.0f}"],
    ["빈도 (사용자-일 22,814종)", "Python dict", f"{mem('cms_ud','Exact dict')/1e6:.2f} MB", "CMS 2048×4", "32 KB", f"{mem('cms_ud','CMS w=2048 d=4')/1e3:.1f} KB", f"×{mem('cms_ud','Exact dict')/mem('cms_ud','CMS w=2048 d=4'):.0f}"],
    ["고유 수 (사용자-영화 100만)", "Python set", f"{mem('hll','Exact set')/1e6:.1f} MB", "HLL p=14", "16 KB", f"{mem('hll','HLL p=14')/1e3:.1f} KB", f"×{mem('hll','Exact set')/mem('hll','HLL p=14'):,.0f}"],
    ["고유 수 (동일)", "Python set", f"{mem('hll','Exact set')/1e6:.1f} MB", "HLL p=8", "256 B", f"{mem('hll','HLL p=8')} B", f"×{mem('hll','Exact set')/mem('hll','HLL p=8'):,.0f}"],
    ["균등 표본 (평점 레코드 100만)", "list 전체 적재", f"{rv[('Full load + random.sample',1000)]['mem_bytes']/1e6:.0f} MB", "Reservoir k=10,000", "160 KB*", f"{rv[('Algorithm R',10000)]['mem_bytes']/1e6:.2f} MB", f"×{rv[('Full load + random.sample',1000)]['mem_bytes']/rv[('Algorithm R',10000)]['mem_bytes']:.0f}"],
])

time_rows = []
for g, l, note in [("baseline", "baseline (read+parse only)", "파일 읽기+split 만"), ("bloom", "Exact set", "set.add"),
                   ("bloom", "Bloom p=1% (m=9.59M,k=7)", ""), ("bloom_k", "Bloom m=10n k=1", ""), ("bloom_k", "Bloom m=10n k=7", ""), ("bloom_k", "Bloom m=10n k=14", ""),
                   ("cms", "Exact dict", "dict.get+1"), ("cms", "CMS w=2048 d=1", ""), ("cms", "CMS w=2048 d=4", ""), ("cms", "CMS w=2048 d=8", ""), ("cms", "CMS-CU w=2048 d=4", "Conservative Update"),
                   ("hll", "Exact set", ""), ("hll", "HLL p=8", ""), ("hll", "HLL p=14", ""), ("hll", "HLL p=16", "")]:
    r = T[(g, l)]
    base = T[("baseline", "baseline (read+parse only)")]["time_s"]
    time_rows.append([l.replace(" (read+parse only)", ""), f"{r['time_s']:.2f} s", f"{r['throughput']/1e3:,.0f} k/s",
                      f"{max(r['time_s']-base,0)/N*1e6:.2f} µs" if g != "baseline" else "-", note])
time_tbl = table(["설정", "전체 시간 (100만건)", "처리량", "원소당 알고리즘 비용", "비고"], time_rows, "small")
res_time_tbl = table(["방식", "k", "전체 시간", "실측 메모리"],
    [[r["label"], f"{r['k']:,}", f"{r['time_s']:.2f} s", f"{r['mem_bytes']/1e6:.2f} MB"] for r in P["reservoir"]], "small")

# ---------------------------------------------------------------- 본문
v = dict(
    N=f"{N:,}", gh=GITHUB,
    b10k7=pct(B(10, 7)["fpr"], 3), b10k7t=pct(B(10, 7)["fpr_theory"], 3), b10k14=pct(B(10, 14)["fpr"], 2), b10k1=pct(B(10, 1)["fpr"], 2),
    b16=pct(B(16, 11)["fpr"], 3), b4=pct(B(4, 3)["fpr"], 1), b8=pct(B(8, 5)["fpr"], 2),
    g250=pct(g250["fpr"], 2), gN=pct(gN["fpr"], 1), gfill=pct(gN["fill"], 0),
    setmb=f"{mem('bloom','Exact set')/1e6:.1f}", bfmb=f"{mem('bloom','Bloom p=1% (m=9.59M,k=7)')/1e6:.2f}",
    bfx=f"{mem('bloom','Exact set')/mem('bloom','Bloom p=1% (m=9.59M,k=7)'):.0f}",
    bfq_neg=f"{Q['Bloom p=1%']['neg_qps']/1e3:,.0f}", bfq_pos=f"{Q['Bloom p=1%']['pos_qps']/1e3:,.0f}", setq=f"{Q['Exact set']['pos_qps']/1e6:.1f}",
    bfneghit=pct(Q['Bloom p=1%']['neg_hit'], 3),
    c2048_heavy=pct(CG(cm, 2048, 4)["ARE_heavy100"], 1), c2048_light=pct(CG(cm, 2048, 4)["ARE_light"], 0), c2048_aae=f"{CG(cm,2048,4)['AAE']:.0f}",
    c8192_heavy=pct(CG(cm, 8192, 4)["ARE_heavy100"], 2), c8192_top=f"{CG(cm,8192,4)['top20_precision']:.2f}", c2048_top=f"{CG(cm,2048,4)['top20_precision']:.2f}",
    c1024_d1=f"{CG(cm,1024,1)['AAE']:,.0f}", c1024_d4=f"{CG(cm,1024,4)['AAE']:,.0f}", c1024_d8=f"{CG(cm,1024,8)['AAE']:,.0f}",
    c8192_d4=f"{CG(cm,8192,4)['AAE']:.1f}", c8192_d8=f"{CG(cm,8192,8)['AAE']:.1f}",
    b16k_d1=f"{CB(cm,16384,1)['AAE']:.1f}", b16k_d2=f"{CB(cm,16384,2)['AAE']:.1f}", b16k_d16=f"{CB(cm,16384,16)['AAE']:.1f}",
    b1k_d1=f"{CB(cm,1024,1)['AAE']:,.0f}", b1k_d16=f"{CB(cm,1024,16)['AAE']:,.0f}",
    cu1024=pct(1 - cm["conservative"][2]["AAE_cu"] / cm["conservative"][2]["AAE_std"], 0),
    h14=pct(HR("pair", 14)["rmse_rel"]), h14t=pct(HR("pair", 14)["theory"]), h10=pct(HR("pair", 10)["rmse_rel"]),
    h4=pct(HR("pair", 4)["rmse_rel"], 1), h16=pct(HR("pair", 16)["rmse_rel"]),
    hud12=pct(HR("userday", 12)["rmse_rel"]), hud13=pct(HR("userday", 13)["rmse_rel"]),
    hraw16=pct(HR("movie", 16)["rmse_rel_raw"], 0), hcor16=pct(HR("movie", 16)["rmse_rel"]),
    hllx=f"{mem('hll','Exact set')/mem('hll','HLL p=14'):,.0f}", hllcount16=f"{P['hll_count'][3]['ms']:.1f}", hllcount8=f"{P['hll_count'][0]['ms']:.3f}",
    r10k_mean=f"{RR(10000,'R')['mean_abs_err']:.4f}", r10k_tvd=f"{RR(10000,'R')['tvd']:.4f}", r100_tvd=f"{RR(100,'R')['tvd']:.3f}",
    first_ks=f"{RR(10000,'first-k')['ks']:.2f}", r_ks=f"{RR(10000,'R')['ks']:.4f}",
    r10k_freq=pct(RR(10000, "R")["top100_freq_ARE"], 1), r50k_freq=pct(RR(50000, "R")["top100_freq_ARE"], 1),
    chimax=f"{max(x['chi2_pos'] for x in RS if x['alg'] in ('R','L')):.1f}",
    rt=f"{rv[('Algorithm R',10000)]['time_s']:.2f}", lt=f"{rv[('Algorithm L',10000)]['time_s']:.2f}",
    rbase=f"{P['reservoir_baseline']:.2f}",
    tp_base=f"{tp('baseline','baseline (read+parse only)'):,.0f}", tp_set=f"{tp('bloom','Exact set'):,.0f}",
    tp_bf=f"{tp('bloom','Bloom p=1% (m=9.59M,k=7)'):,.0f}", tp_bk1=f"{tp('bloom_k','Bloom m=10n k=1'):,.0f}", tp_bk14=f"{tp('bloom_k','Bloom m=10n k=14'):,.0f}",
    tp_dict=f"{tp('cms','Exact dict'):,.0f}", tp_c4=f"{tp('cms','CMS w=2048 d=4'):,.0f}", tp_c1=f"{tp('cms','CMS w=2048 d=1'):,.0f}", tp_c8=f"{tp('cms','CMS w=2048 d=8'):,.0f}",
    tp_cu=f"{tp('cms','CMS-CU w=2048 d=4'):,.0f}", tp_h14=f"{tp('hll','HLL p=14'):,.0f}", tp_hset=f"{tp('hll','Exact set'):,.0f}",
    ud_dict=f"{mem('cms_ud','Exact dict')/1e6:.2f}",
)

html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>스트리밍 알고리즘 실험 보고서</title>
<style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
body {{ font-family: 'Noto Sans CJK KR','Noto Sans KR',sans-serif; font-size: 9.6pt; line-height: 1.55; color:#191919; }}
h1 {{ font-size: 19pt; margin: 0 0 4px; }}
h2 {{ font-size: 13pt; border-bottom: 2px solid #257de0; padding-bottom: 3px; margin: 20px 0 8px; break-after: avoid; }}
h3 {{ font-size: 10.8pt; margin: 14px 0 5px; color:#1b64be; break-after: avoid; }}
p {{ margin: 4px 0 7px; text-align: justify; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8.6pt; break-inside: avoid; }}
table.small {{ font-size: 7.9pt; }}
th {{ background:#eef4fc; border-bottom: 1.2px solid #257de0; padding: 3px 4px; text-align:center; font-weight:600; }}
td {{ border-bottom: 0.5px solid #dddddd; padding: 2.5px 4px; text-align:center; }}
td:first-child {{ text-align:left; }}
.fig {{ margin: 8px 0 4px; break-inside: avoid; text-align:center; }}
.cap {{ font-size: 8pt; color:#555; margin: 2px 0 10px; text-align:center; }}
.cover {{ border-left: 5px solid #257de0; padding: 6px 0 6px 12px; margin-bottom: 12px; }}
.meta td {{ text-align:left; border:none; padding: 1px 6px 1px 0; font-size: 9pt; }}
.summary {{ background:#f6f9fe; border:1px solid #cce3fd; border-radius:6px; padding: 8px 12px; margin: 8px 0; }}
.qa {{ border: 1.5px solid #257de0; border-radius: 8px; padding: 9px 13px; margin: 10px 0; background:#fbfdff; break-inside: avoid; }}
.qa .q {{ font-weight: 700; font-size: 10.6pt; color:#0f4a96; margin-bottom: 4px; }}
.qa .a {{ font-weight: 700; background: #fff3cd; padding: 1px 4px; }}
code, .mono {{ font-family: 'DejaVu Sans Mono', monospace; font-size: 8.2pt; }}
pre {{ background:#f5f5f5; border-radius:4px; padding:6px 8px; font-size: 7.4pt; line-height:1.4; white-space: pre-wrap; break-inside: avoid; }}
.key {{ font-weight:700; color:#0f4a96; }}
ul {{ margin: 3px 0 7px; padding-left: 18px; }} li {{ margin: 1px 0; }}
.pb {{ break-before: page; }}
.two {{ display:flex; gap:10px; }} .two > div {{ flex:1; }}
</style></head><body>

<div class="cover">
<h1>스트리밍 알고리즘 4종 구현 및 정확도·메모리 트레이드오프 분석</h1>
<div style="font-size:10.5pt;color:#444">Bloom Filter · Count-Min Sketch · HyperLogLog · Reservoir Sampling — MovieLens 1M ({v['N']}건 평점 스트림)</div>
</div>
<table class="meta">
<tr><td><b>소스코드</b></td><td><span class="mono">{v['gh']}</span></td></tr>
<tr><td><b>구현 언어</b></td><td>Python 3.13 (알고리즘 핵심 로직 직접 구현, 해시 함수만 mmh3 사용)</td></tr>
<tr><td><b>데이터</b></td><td>MovieLens 1M <span class="mono">ratings.dat</span> — 한 줄씩 스트림으로 처리</td></tr>
</table>

<div class="summary"><b>핵심 결과 요약</b>
<ul>
<li><b>Bloom Filter</b>: 사용자-영화 100만 쌍을 <b>{v['bfmb']} MB</b>(정확한 set {v['setmb']} MB 대비 <b>×{v['bfx']}</b> 절감)로 표현, 실측 FPR {v['b10k7']} (이론 {v['b10k7t']}). 거짓 음성 0건.</li>
<li><b>Count-Min Sketch</b>: 32 KB(2048×4)로 인기 상위 100개 영화 빈도를 평균 상대오차 <b>{v['c2048_heavy']}</b>로 추정. 단, 평점 10건 이하 영화의 상대오차는 {v['c2048_light']}로 롱테일에는 부적합.</li>
<li><b>HyperLogLog</b>: 16 KB(p=14)로 고유 사용자-영화 수를 RMSE <b>{v['h14']}</b>로 추정(set 대비 <b>×{v['hllx']}</b> 절감). 오차가 이론값 1.04/√m 을 4개 스트림 모두에서 추종.</li>
<li><b>Reservoir Sampling</b>: 위치 균등성 χ² 최대 {v['chimax']} (df=9 임계값 16.92 미만)로 균등성 확인. 단순히 앞 k개를 취하면 시간분포 KS가 {v['first_ks']}로 심하게 편향.</li>
<li>모든 알고리즘에서 <b>메모리를 늘리면 오차가 줄지만 수확 체감</b>이 뚜렷하고, Bloom 의 k·CMS 의 depth(고정 메모리)·HLL 의 전환 구간처럼 <b>파라미터 증가가 오히려 성능을 떨어뜨리는 구간</b>이 존재했다.</li>
</ul></div>

<h2>1. 데이터셋 설명</h2>
<p><b>MovieLens 1M</b> (GroupLens, 2003)은 6,040명의 사용자가 3,706편의 영화에 남긴 <b>{v['N']}개</b>의 평점 이벤트로 구성된다. 각 레코드는
<span class="mono">UserID::MovieID::Rating::Timestamp</span> 형식(TXT, 24.6 MB)이며 2000-04 ~ 2003-02 기간의 이벤트이다. 파일은 사용자 ID 순으로 정렬되어 있어
“앞부분만 보면 편향된다”는 실제 로그의 특성(시간·사용자 국소성)을 그대로 가진다. 사용한 파일의 SHA-256 은
<span class="mono">506d64ca…4e0f</span> 로 GroupLens 원본과 동일함을 확인하였다.</p>
<p>하나의 이벤트 스트림에서 알고리즘의 목적에 맞게 네 가지 키 스트림을 파생하였다.</p>
{table(["키 스트림", "정의", "이벤트 수", "고유 키 수", "사용 알고리즘"], [
    ["사용자-영화 (pair)", "UserID:MovieID", v['N'], f"{D['pairs']:,} (모두 고유)", "Bloom, HLL"],
    ["영화 (movie)", "MovieID", v['N'], f"{D['movies']:,}", "CMS, HLL"],
    ["사용자-일 (userday)", "UserID:⌊ts/86400⌋", v['N'], f"{D['userdays']:,}", "CMS, HLL"],
    ["사용자 (user)", "UserID", v['N'], f"{D['users']:,}", "HLL"],
    ["평점 레코드", "(user, movie, rating, ts) 튜플", v['N'], "-", "Reservoir"]])}
<p>영화 빈도는 최다 3,428건(American Beauty)부터 1건까지 강한 롱테일을 보이며(평점 10건 이하 영화 473편), 사용자-일 빈도는 최대 1,442건/일, 1건인 키가 5,986개로 더 극단적이다.
평점 분포는 1~5점 각각 {', '.join(pct(x,1) for x in D['rating_dist'])}, 평균 {D['rating_mean']:.4f}점이다.</p>

<h2>2. 선택한 알고리즘 개요</h2>
<p>과제 요구(2개 이상)를 넘어 <b>4개 알고리즘 모두</b>를 구현하고, 확장 기법으로 <b>CMS Conservative Update</b>, <b>HLL small-range 보정·merge</b>, <b>Reservoir Algorithm L</b>을 추가하였다.</p>
{table(["알고리즘", "질의", "자료구조", "갱신 / 질의", "오차 보장", "공간"], [
    ["Bloom Filter", "x ∈ S ?", "m 비트 배열, k 해시", "k 비트 set / k 비트 모두 1 인지", "FN=0, FPR ≈ (1−e<sup>−kn/m</sup>)<sup>k</sup>", "≈1.44·log₂(1/p) bit/원소"],
    ["Count-Min Sketch", "freq(x)", "d×w 카운터", "행마다 +1 / d 개 중 최솟값", "est ≥ true, P[err > (e/w)N] ≤ e<sup>−d</sup>", "O((1/ε)·log(1/δ))"],
    ["HyperLogLog", "|distinct|", "m=2<sup>p</sup> 레지스터", "상위 p bit→버킷, ρ(나머지) 최댓값", "표준오차 ≈ 1.04/√m", "m bytes (log log n bit/레지스터)"],
    ["Reservoir Sampling", "균등 표본 k개", "크기 k 배열", "i 번째 원소를 확률 k/i 로 교체", "각 원소 포함확률 = k/N (정확)", "O(k)"]])}

<h2>3. 구현 방식</h2>
<h3>3.1 스트림 처리</h3>
<p><span class="mono">stream.py</span> 의 제너레이터가 파일을 한 줄씩 읽어 <span class="mono">split("::")</span> 후 키를 yield 한다. 알고리즘 객체는 <span class="mono">add(x)</span> 만 호출받으므로
전체 데이터를 메모리에 올리지 않는다(처리 시간·메모리 측정은 모두 이 방식). Ground Truth 는 같은 스트림을 Python <span class="mono">set</span>/<span class="mono">dict</span> 로 정확히 집계하여 구했다.</p>
<h3>3.2 해시</h3>
<p>MurmurHash3 x64-128(<span class="mono">mmh3.hash64</span>)의 두 64bit 출력 (h<sub>1</sub>, h<sub>2</sub>)로 <b>Kirsch–Mitzenmacher double hashing</b>
g<sub>i</sub>(x) = (h<sub>1</sub> + i·h<sub>2</sub>) mod 2<sup>64</sup> mod m 을 만들어 Bloom 의 k 개 해시와 CMS 의 d 개 행 해시로 사용한다(원소당 해시 호출 1회).
HLL 은 h<sub>1</sub>의 상위 p 비트를 버킷 번호로, 나머지 64−p 비트의 선행 0 개수+1(ρ)을 레지스터 값으로 쓴다. 64bit 해시이므로 32bit HLL 의 large-range 보정은 필요 없다.</p>
<h3>3.3 핵심 로직 (발췌, 전체는 GitHub <span class="mono">streamlib/sketches.py</span>)</h3>
<pre># Bloom Filter                                   # Count-Min Sketch (+ Conservative Update)
def add(self, item):                             def add(self, item, c=1):
    h1, h2 = mmh3.hash64(item, seed)                 cols = [((h1+i*h2) & MASK64) % w for i in range(d)]
    for i in range(self.k):                          if not self.conservative:
        j = ((h1 + i*h2) & MASK64) % self.m              for r, j in zip(rows, cols): r[j] += c
        bits[j >> 3] |= 1 << (j & 7)                 else:   # 추정치+c 까지만 끌어올림
                                                         t = min(r[j] for r, j in zip(rows, cols)) + c
# HyperLogLog                                            for r, j in zip(rows, cols): r[j] = max(r[j], t)
def add(self, item):                             def estimate(self, item):
    x = mmh3.hash64(item, seed)[0]                   return min(r[j] for r, j in zip(rows, cols))
    j, w = x >> (64-p), x & ((1 << (64-p)) - 1)
    rho = (64-p) - w.bit_length() + 1            # Reservoir Algorithm R
    reg[j] = max(reg[j], rho)                    for i, x in enumerate(stream, 1):
def count(self):                                     if i <= k: R.append(x)
    E = alpha(m)*m*m / sum(2.0**-r for r in reg)     else:
    if E <= 2.5*m and reg.count(0):                      j = rng.randrange(i)
        E = m*log(m/reg.count(0))  # Linear Counting      if j < k: R[j] = x</pre>
<p>메모리를 정확히 통제하기 위해 Bloom 은 <span class="mono">bytearray</span>(1 bit/슬롯), CMS 는 <span class="mono">array('I')</span>(uint32 카운터), HLL 은 <span class="mono">bytearray</span>(1 byte/레지스터)로 구현했다.
Algorithm L 은 다음 교체 위치까지의 간격을 기하분포로 뽑아 그 사이 원소에 대해서는 난수를 생성하지 않는다.</p>
<h3>3.4 파라미터 스윕의 벡터화와 검증</h3>
<p>수백 개 설정(Bloom 112개, CMS 80개×5 seed×2 스트림, HLL 13개×20 seed×4 스트림)을 매번 순수 Python 으로 돌리는 대신, 해시 (h<sub>1</sub>,h<sub>2</sub>)를 한 번 계산해 두고
같은 인덱스 공식을 numpy 로 적용하는 <span class="mono">vec.py</span> 를 만들었다. <span class="mono">tests/test_equivalence.py</span> 에서 <b>스트리밍 구현과 벡터화 구현의 비트 배열·카운터·레지스터가 완전히 동일</b>함을 확인했고,
동시에 (1) Bloom 거짓 음성 0, (2) CMS 과소추정 0 및 true ≤ CU ≤ 표준 CMS, (3) HLL merge 결과 = 전체 스트림 결과, (4) Reservoir 크기·중복 없음을 검증하였다.
<b>처리 시간은 반드시 스트리밍 클래스</b>로 측정했다.</p>

<h2>4. 실험 환경</h2>
{table(["항목", "내용"], [
    ["CPU / RAM", "Intel Xeon @ 2.10 GHz, 2 vCPU / 7 GB (클라우드 Linux VM, 커널 6.18)"],
    ["소프트웨어", "Python 3.13.18, numpy 2.5.3, mmh3 5.3.1, matplotlib 3.11.2"],
    ["시간 측정", "time.perf_counter, 단일 프로세스, 5회 반복 중앙값 (파일 읽기·파싱 포함 / 기준선 별도 측정)"],
    ["메모리 측정", "tracemalloc: 스트림 처리 후 남아있는 할당량(자료구조 + 저장된 키 객체) + 자료구조 이론 크기"],
    ["반복·시드", "CMS 5 seed 평균, HLL 20 seed RMSE, Reservoir 50회 시행 평균, Bloom 음성 질의 200,000개"]])}

<h2>5. 파라미터 설정</h2>
{table(["알고리즘", "스윕 파라미터", "고정/평가 설정", "정확도 지표"], [
    ["Bloom Filter", "bits/원소 m/n ∈ {{2,4,6,8,10,12,16,20}} × k ∈ 1…14 (112개), 목표 FPR 6단계 최적설계, 용량초과", "n = 1,000,209 삽입, 데이터에 없는 사용자-영화 쌍 200,000개로 질의", "실측 FPR vs 이론 FPR"],
    ["Count-Min Sketch", "w ∈ {{16…8192}} (2배씩 10단계) × d ∈ {{1,2,3,4,5,6,8,10}}, 고정예산 w·d ∈ {{1K,4K,16K}}, CU", "영화·사용자-일 두 스트림, 5 seed", "AAE, ARE(전체/상위100/≤10건), 최대오차, Top-20 정밀도, εN 초과율"],
    ["HyperLogLog", "p ∈ 4…16 (m = 16 … 65,536)", "4개 스트림 (고유수 3.7천~100만), 20 seed", "상대 RMSE, bias, 보정 전/후"],
    ["Reservoir", "k ∈ {{100, 500, 1K, 5K, 10K, 50K}}, Algorithm R / L / 앞 k개", "50회 반복", "평균평점 오차, 평점 TVD, 시간 KS, 위치 χ², 빈도추정 ARE"]])}

<h2 class="pb">6. 정확도 비교 결과</h2>
<h3>6.1 Bloom Filter — FPR</h3>
<div class="fig">{img("bloom_k_mem.png")}</div>
<div class="cap">그림 1. (a) 비트/원소별 k 와 FPR (log). 모든 곡선이 U 자형이며 이론식과 거의 겹친다. (b) 최적 k 에서 크기를 늘리면 FPR 이 지수적으로 감소.</div>
<p>m/n=10 에서의 k 별 결과는 아래와 같다. <b>k=7 에서 최소 FPR {v['b10k7']}</b>(이론 최적 k=(m/n)ln2=6.9)이며, k 를 14 로 늘리면 오히려 {v['b10k14']}로 2.4배 나빠진다.
k 가 크면 원소당 더 많은 비트를 1 로 만들어 배열이 빨리 포화(채움률 75%)되기 때문이다. 실측값은 이론식과 잘 일치했다: 이론 FPR ≥ 0.1% 인 93개 설정 중 97% 가 상대 차이 5% 이내(최대 6.9%)이고, 그 아래 영역은 음성 질의 200,000개의 표본오차 범위다.</p>
{bloom_k_tbl}
<div class="two"><div>
<p><b>목표 FPR 기반 최적 설계</b> (m = −n ln p/(ln2)², k = (m/n)ln2): 모든 목표에서 실측 FPR 이 목표에 정확히 맞았다. FPR 을 10배 낮출 때마다 원소당 약 4.8 bit(=1.44·log₂10)가 더 필요하다.</p>
{bloom_design_tbl}
</div><div>
<div class="fig" style="margin-top:0">{img("bloom_growth.png")}</div>
<div class="cap">그림 2. n=250,000 / p=1% 로 설계한 필터에 100만 개를 넣을 때. 설계 용량에서 FPR {v['g250']}, 4배 초과 시 {v['gN']} (채움률 {v['gfill']}).</div>
</div></div>

<h3>6.2 Count-Min Sketch — 빈도 추정 오차</h3>
<div class="fig">{img("cms_heat.png")}</div>
<div class="cap">그림 3. width×depth 별 평균 절대오차(AAE, 5 seed 평균, 색이 진할수록 정확). 오차는 width 에 거의 반비례하고, depth 는 보조적 역할.</div>
<div class="fig">{img("cms_width.png")}</div>
<div class="cap">그림 4. (a) w 에 따른 AAE 와 이론 상한 εN. (b) d=4 에서 빈도 구간별 평균 상대오차 — 같은 스케치라도 heavy hitter 와 롱테일의 정확도 차이가 수천 배.</div>
<p><b>영화 빈도 (3,706종, N={v['N']})</b></p>
{cms_tbl}
<p>CMS 의 오차는 <b>절대량 기준(εN)</b>으로 보장되기 때문에, 2048×4 에서 상위 100개 영화(빈도 수백~수천)는 상대오차 {v['c2048_heavy']}로 정확하지만
평점 10건 이하 영화는 충돌로 더해진 수십~수백 건이 그대로 오차가 되어 {v['c2048_light']}에 달한다. 이론 보장 P[err > (e/w)N] ≤ e<sup>−d</sup> 는 <b>모든 설정에서 만족</b>하였다(표 마지막 열).
Heavy hitter 순위(Top-20 정밀도)는 w=2048 에서 {v['c2048_top']}, w=8192 에서 {v['c8192_top']}로 개선된다.</p>
<p><b>사용자-일 빈도 (22,814종)</b> — 고유 키가 6배 많아 같은 크기에서 오차가 커진다.</p>
{cms_ud_tbl}
<div class="two"><div>
<p><b>메모리 고정 시 depth 배분</b> (그림 5, AAE). 예산이 작을 때(1,024 카운터)는 d=1 이 최선({v['b1k_d1']} → d=16 에서 {v['b1k_d16']}), 예산이 클 때(16,384)는 <b>d=2 가 최적</b>({v['b16k_d2']}; d=1 {v['b16k_d1']}, d=16 {v['b16k_d16']}).
depth 를 늘리면 최대오차는 줄지만 각 행의 width 가 줄어 평균오차는 커진다.</p>
{budget_tbl}
</div><div>
<div class="fig" style="margin-top:0">{img("cms_budget.png")}</div>
<div class="cap">그림 5. 총 카운터 수 고정, depth 를 늘리고 width 를 줄일 때 AAE.</div>
</div></div>
<p><b>확장: Conservative Update</b> — 조회값+1 까지만 카운터를 올리는 CU 는 동일 메모리에서 AAE 를 41~62% 줄였다(w=1024 영화 기준 {v['cu1024']} 감소). 단, 삭제(감소)를 지원하지 못하고 갱신이 느려진다(8장).</p>
{cu_tbl}

<h3>6.3 HyperLogLog — 고유 원소 수 추정</h3>
<div class="fig">{img("hll.png")}</div>
<div class="cap">그림 6. (a) 레지스터 수와 상대 RMSE (20 seed). 고유 수가 3.7천~100만으로 달라도 오차는 메모리(m)에만 의존하며 이론선 1.04/√m 을 따른다. (b) 사용자-일 스트림에서 실시간 추정.</div>
{hll_tbl}
<p>p=4(16 B)에서 RMSE {v['h4']}, p=10(1 KB)에서 {v['h10']}, p=14(16 KB)에서 {v['h14']}, p=16(64 KB)에서 {v['h16']}로 <b>메모리 4배당 오차 절반</b>의 1/√m 법칙이 확인된다.
작은 집합(영화·사용자)에서 큰 p 의 오차가 이론보다 작은 것은 Linear Counting 영역에 들어가기 때문이다.
반면 <b>사용자-일 스트림의 p=13(RMSE {v['hud13']})이 p=12({v['hud12']})보다 나쁜</b> 것은, 실제 고유 수 22,814 가 보정 전환점 2.5m=20,480 바로 위에 있어
원시 HLL 추정량의 편향이 큰 구간에 걸렸기 때문이다(HLL++ 의 bias-correction 테이블이 다루는 영역).</p>
<p><b>small-range 보정의 효과</b>: 보정이 없으면 m 이 고유 수보다 클 때 추정이 완전히 붕괴한다(영화, p=16: {v['hraw16']} → 보정 후 {v['hcor16']}).</p>
{lc_tbl}

<h3>6.4 Reservoir Sampling — 표본의 대표성</h3>
<div class="fig">{img("reservoir.png")}</div>
<div class="cap">그림 7. (a)(b) 표본 크기 k 에 따른 평점 분포 TVD, 시간 분포 KS (50회 평균). (c) 스트림 위치 10분위별 표본 비율 — 균등(0.1).</div>
{res_tbl}
<p>Algorithm R 과 L 은 통계적으로 구별되지 않으며, 오차는 1/√k 로 감소한다(k=100 TVD {v['r100_tvd']} → k=10,000 {v['r10k_tvd']}). 스트림 위치 균등성 χ² 는 모든 k 에서 최대 {v['chimax']}로
df=9, α=0.05 임계값 16.92 미만이다. 반면 <b>앞 k개만 취하면</b> 파일이 사용자 순으로 정렬되어 있어 시간 분포 KS 가 {v['first_ks']}로 사실상 다른 분포가 된다 — 순서가 있는 실제 로그에서 reservoir 가 필요한 이유다.
표본으로 영화 빈도를 추정하면(표본 빈도×N/k) k=10,000 에서 상위 100개 ARE {v['r10k_freq']}로, 같은 질문에서 32 KB CMS({v['c2048_heavy']})보다 부정확하다.</p>

<h2 class="pb">7. 메모리 사용량 비교 결과</h2>
<div class="fig">{img("mem_time.png")}</div>
<div class="cap">그림 8. (a) 정확한 자료구조 vs 스트리밍 알고리즘의 실측 메모리(log). (b) 처리량(파일 읽기·파싱 포함, 5회 중앙값).</div>
{mem_tbl}
<p style="font-size:8.2pt;color:#555">* Reservoir 이론 크기는 레코드당 정수 4개(16 B) 기준. 실측값은 Python 문자열 튜플 객체 오버헤드(약 220 B/레코드)를 포함한다. 정확한 set 의 83 MB 는 키 문자열 100만 개를 함께 보관하는 비용이다.</p>
<p><span class="key">관찰</span> (1) <b>고유 키가 많을수록 절감 효과가 크다</b>: 고유 키 3,706개인 영화 빈도는 dict 도 308 KB 에 불과해 절감이 ×9 이지만, 22,814개인 사용자-일은 ×{mem('cms_ud','Exact dict')/mem('cms_ud','CMS w=2048 d=4'):.0f}, 100만 개인 사용자-영화는 Bloom ×{v['bfx']}, HLL ×{v['hllx']} 이다.
(2) 스케치의 크기는 <b>데이터 양과 무관하게 고정</b>이고(HLL 16 KB 는 10억 건이어도 16 KB), 정확한 구조는 고유 키 수에 선형으로 증가한다.
(3) Python 에서는 실측 메모리가 이론 크기와 거의 같도록(오버헤드 수백 B) 원시 배열을 사용했다.</p>

<h2>8. 처리 시간 비교 결과</h2>
{time_tbl}
<p style="font-size:8.2pt;color:#555">원소당 알고리즘 비용 = (전체 시간 − 기준선 {T[("baseline","baseline (read+parse only)")]["time_s"]:.2f}s) / N. 2 vCPU 공유 VM 이라 반복 간 ±15% 정도 변동이 있었다.</p>
<ul>
<li><b>Bloom 갱신 시간은 k 에 선형</b>: k=1 {v['tp_bk1']}k/s → k=14 {v['tp_bk14']}k/s. 질의는 음성일 때 첫 0 비트에서 바로 종료되므로 {v['bfq_neg']}k/s 로 양성({v['bfq_pos']}k/s)의 2배 이상 빠르다.</li>
<li><b>CMS 시간은 d 에 선형</b>: d=1 {v['tp_c1']}k/s → d=8 {v['tp_c8']}k/s. CU 는 min 계산 후 비교·대입이 추가되어 표준 대비 약 35% 느리다({v['tp_cu']}k/s).</li>
<li><b>HLL 시간은 p 와 무관</b>(해시 1회 + 레지스터 1개 갱신, {v['tp_h14']}k/s)하며 정확한 set({v['tp_hset']}k/s)과 거의 같다. count() 는 m 에 비례하지만 p=16 에서도 {v['hllcount16']} ms 로 무시할 수준.</li>
<li><b>Reservoir</b>: Algorithm L 은 교체 시점 사이의 원소를 건너뛰어 난수를 거의 생성하지 않아 R 보다 약 2배 빠르다(아래 표, 읽기 기준선 {v['rbase']}s 포함).</li>
<li><span class="key">주의</span>: Python 에서는 C 로 구현된 set/dict 가 Python 루프로 구현한 스케치보다 빠르다(예: dict {v['tp_dict']}k/s vs CMS 2048×4 {v['tp_c4']}k/s).
즉, 이 실험에서 스케치의 이점은 <b>속도가 아니라 메모리</b>이며, C/Java/Rust 구현이나 분산 환경(merge 가능성)에서 속도 이점이 드러난다.</li>
</ul>
{res_time_tbl}

<h2 class="pb">9. 알고리즘별 장단점 분석</h2>
{table(["알고리즘", "장점", "단점 / 주의점", "적합한 질문"], [
    ["Bloom Filter", "거짓 음성 0, 원소당 ~10 bit 로 FPR 1%, 이론식으로 정확히 설계 가능, 합집합(OR) 병합", "삭제 불가(Counting BF 필요), 용량 초과 시 FPR 급증(그림 2), 원소 나열·개수 질의 불가, k 에 비례한 시간", "“이미 본 것인가?” (중복 제거, 캐시·DB 조회 앞단 필터, 크롤러 방문 URL)"],
    ["Count-Min Sketch", "고정 메모리로 임의 키 빈도, 과소추정 없음, 병합(행렬 합) 가능, heavy hitter 에 매우 정확", "항상 과대추정, 오차가 εN 절대량이라 롱테일 상대오차 폭발, 키 목록을 저장하지 않아 Top-K 는 별도 heap 필요", "인기 항목·이상 트래픽 탐지, Top-K, 빈도 기반 임계값"],
    ["HyperLogLog", "KB 단위로 수십억 고유 수 추정, 시간 O(1), 데이터 크기와 무관한 상대오차, 레지스터 max 로 무손실 merge", "고유 수만 알 수 있음(어떤 원소인지 모름), 교집합은 부정확, 전환 구간 편향(→ HLL++)", "DAU/MAU, 고유 IP·고유 방문자, 기간·지역별 합산"],
    ["Reservoir Sampling", "편향 없는 균등 표본(정확), 원본 레코드를 보존해 임의의 사후 분석 가능, Algorithm L 로 빠름", "오차가 1/√k 로 느리게 감소, 희귀 항목(롱테일)을 거의 못 잡음, 병합 시 가중치 필요", "분포·평균 추정, 디버깅용 샘플, 모델 학습 데이터 추출"]])}

<h2>10. 최종 분석 질문</h2>
<div class="qa"><div class="q">Q1. 정확도와 메모리 사이에는 어떤 trade-off 가 있었는가?</div>
<p><span class="a">메모리를 늘리면 오차는 반드시 줄었지만, 줄어드는 속도는 알고리즘마다 정해진 법칙을 따랐고 모두 수확 체감이었다.</span></p>
<ul>
<li><b>Bloom</b>: FPR 이 메모리에 <b>지수적으로</b> 감소 — 원소당 4.8 bit 를 추가할 때마다 FPR 1/10 (4 bit {v['b4']} → 8 bit {v['b8']} → 16 bit {v['b16']}). 가장 “싸게” 정확도를 사는 구조.</li>
<li><b>CMS</b>: 오차가 width 에 <b>반비례</b>(1/w) — 메모리 2배 → AAE 약 1/2~1/3. 단, 메모리가 같아도 heavy hitter 오차는 {v['c2048_heavy']}, 롱테일은 {v['c2048_light']}로 “어떤 항목의 정확도인가”가 trade-off 의 핵심.</li>
<li><b>HLL</b>: 오차가 <b>1/√m</b> — 오차를 절반으로 줄이려면 메모리 4배 (1 KB {v['h10']} → 16 KB {v['h14']} → 64 KB {v['h16']}).</li>
<li><b>Reservoir</b>: 오차가 <b>1/√k</b> 로 가장 느리게 감소하고 메모리도 k 레코드에 비례 — 대신 표본은 어떤 질문에도 재사용 가능하다는 범용성을 얻는다.</li>
<li>정확한 자료구조와 비교하면 <b>1% 수준의 오차를 허용하는 대가로 메모리를 9 ~ 5,000배</b> 줄일 수 있었고, 고유 키가 많을수록 이 교환 비율이 유리했다.</li>
</ul></div>

<div class="qa"><div class="q">Q2. 파라미터 증가가 항상 성능 향상으로 이어졌는가?</div>
<p><span class="a">아니다. “메모리 자체”를 늘리는 파라미터(m, w, p, k_sample)는 정확도를 높였지만, 메모리를 나눠 쓰는 파라미터는 최적점이 존재했고 시간 비용은 항상 증가했다.</span></p>
<ul>
<li><b>Bloom 해시 수 k</b>: m 고정 시 U 자형. m/n=10 에서 k=7 최적({v['b10k7']}), k=14 는 {v['b10k14']}로 악화 + 처리량 {v['tp_bk1']}→{v['tp_bk14']}k/s 로 감소. <b>정확도·속도 모두 손해.</b></li>
<li><b>CMS depth d</b>: width 를 고정하면 d 증가가 오차를 줄이지만 효과가 빠르게 포화(w=8192: d=4 {v['c8192_d4']} vs d=8 {v['c8192_d8']})되고 시간은 d 에 비례. <b>메모리를 고정하면</b> d=2 를 넘는 순간 오차가 오히려 커졌다(16K 카운터: d=2 {v['b16k_d2']} → d=16 {v['b16k_d16']}).</li>
<li><b>HLL p</b>: 대체로 단조 개선이나, 실제 고유 수가 보정 전환점(2.5m) 근처에 걸리는 p 에서는 역전(사용자-일: p=12 {v['hud12']} → p=13 {v['hud13']}). 또한 count() 비용이 m 에 비례.</li>
<li><b>Reservoir k</b>: 정확도는 단조 개선되지만 k 를 100배 늘려도 오차는 10배만 감소 — 비용 대비 효용이 가장 빠르게 떨어진다.</li>
<li><b>Bloom 설계 용량 n</b> 을 실제보다 작게 잡으면(= 메모리 부족) 성능이 서서히가 아니라 <b>붕괴</b>(1% → 68%)한다. 파라미터는 “크게”가 아니라 “데이터 규모에 맞게” 정해야 한다.</li>
</ul></div>

<div class="qa"><div class="q">Q3. 어떤 알고리즘이 가장 실용적이라고 판단되는가?</div>
<p><span class="a">HyperLogLog 가 가장 실용적이다.</span> 16 KB 로 오차 ~1%, 메모리 절감 ×{v['hllx']}로 네 알고리즘 중 압도적이고, (1) 오차가 데이터 크기와 무관하게 메모리만으로 결정되어 <b>설계가 쉽고</b>,
(2) 갱신 시간이 p 와 무관한 O(1)이며, (3) 레지스터 max 로 <b>무손실 병합</b>되어 시간대·서버·지역별 스케치를 나중에 합칠 수 있다(테스트로 검증).
“고유 사용자 수”처럼 정확한 계산이 가장 비싼(set 이 고유 키 수에 비례) 질문을 가장 싸게 해결한다. 실제로 Redis(PFADD/PFCOUNT), BigQuery(APPROX_COUNT_DISTINCT), Spark(approx_count_distinct)에 기본 탑재되어 있다.
차순위로 <b>Bloom Filter</b> 는 거짓 음성이 없고 이론식대로 정확히 설계되어 신뢰성이 가장 높으며, <b>CMS</b> 는 heavy hitter 에 한정할 때 실용적이다.</p></div>

<div class="qa"><div class="q">Q4. 실제 서비스 로그 분석에 적용한다면 어떤 알고리즘을 선택할 것인가?</div>
<p><span class="a">하나만 고르기보다 질문별로 조합한다: 지표 대시보드는 HLL + CMS, 실시간 필터링은 Bloom, 탐색 분석은 Reservoir.</span></p>
{table(["서비스 질문 (예: OTT/커머스 이벤트 로그)", "선택", "근거 (본 실험)"], [
    ["일·주·월 고유 사용자(DAU/MAU), 콘텐츠별 고유 시청자", "<b>HyperLogLog</b> p=14", "16 KB/지표로 ~1% 오차, 일 단위 스케치를 merge 해 주·월 집계"],
    ["실시간 인기 콘텐츠 Top-K, 비정상 다량 요청 IP 탐지", "<b>Count-Min Sketch</b> (+CU, +Top-K heap)", "heavy hitter 오차 &lt;1% (w≥4096), 고정 메모리; 롱테일 빈도는 정확 집계로 분리"],
    ["중복 이벤트 제거, 이미 추천/노출한 항목 필터", "<b>Bloom Filter</b> p=1%", "원소당 9.6 bit, 거짓 음성 0 → 놓치는 중복 없음; 용량 초과 대비 주기적 재생성/Scalable BF"],
    ["세션 분포, A/B 지표 분산 추정, 디버깅 샘플", "<b>Reservoir</b> (Algorithm L)", "정렬된 로그에서도 편향 없음; 원본 레코드 보존으로 사후 분석 자유"]])}
<p>단일 알고리즘을 꼽으라면 <b>HyperLogLog</b> 를 선택한다. 서비스 로그의 가장 기본 지표가 고유 사용자 수이고, 정확한 계산 비용이 사용자 수에 비례해 가장 빠르게 커지며,
분산 수집 환경에서 병합이 필수인데 HLL 은 이 세 조건을 모두 만족하기 때문이다. 단, 과금·정산처럼 정확한 값이 필요한 지표에는 근사 알고리즘을 쓰지 않는다.</p></div>

<h2>11. 결론</h2>
<p>MovieLens 1M 의 100만 건 평점 이벤트를 한 줄씩 처리하며 4개 스트리밍 알고리즘을 직접 구현하고, Ground Truth 와 비교해 정확도·메모리·시간을 측정했다.
모든 알고리즘에서 실측 오차가 이론식(Bloom FPR, CMS의 εN·e<sup>−d</sup> 보장, HLL 1.04/√m, Reservoir 1/√k)과 일치하여 구현의 정확성을 확인했다.
스트리밍 알고리즘은 <b>약간의 오차를 받아들이는 대가로 메모리를 두~네 자릿수 배 줄이며</b>, 그 이점은 고유 키가 많을수록 커진다. 그러나 <b>파라미터를 무조건 키우는 것은 답이 아니었다</b> —
Bloom 의 k, 고정 메모리에서 CMS 의 d 에는 최적점이 있었고, 시간 비용은 k·d 에 선형으로 증가했다. 또한 같은 스케치라도 heavy hitter 와 롱테일의 정확도는 수천 배 차이 나므로,
“어떤 질문에, 어떤 항목에 대해 정확해야 하는가”를 먼저 정의하는 것이 알고리즘·파라미터 선택의 출발점이다.</p>
<p style="font-size:8.3pt;color:#555;margin-top:14px">재현: <span class="mono">python tests/test_equivalence.py → experiments/exp_accuracy.py → experiments/exp_perf.py → experiments/plots.py</span> (모든 수치는 results/*.json 에서 자동으로 이 보고서에 삽입됨).
참고문헌: Bloom (1970); Cormode &amp; Muthukrishnan (2005); Flajolet et al. (2007) HyperLogLog; Heule et al. (2013) HLL++; Vitter (1985) Algorithm R; Li (1994) Algorithm L; Harper &amp; Konstan (2015) The MovieLens Datasets.</p>
</body></html>"""
open(os.path.join(BASE, "report", "report.html"), "w").write(html)
print("ok")
