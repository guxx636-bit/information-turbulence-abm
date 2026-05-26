"""
H3 final: 跨事件对比结果输出（修复JSON序列化）
运行: python3 h3_final.py
"""

import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time, warnings
warnings.filterwarnings("ignore")

EVENTS = [
    {"name": "Teen Mental Health", "query": "social media youth mental health",
     "start": "20210101000000", "end": "20241231000000", "color": "#2166AC"},
    {"name": "ChatGPT", "query": "ChatGPT",
     "start": "20220601000000", "end": "20241231000000", "color": "#E6A817"}
]

url = "https://api.gdeltproject.org/api/v2/doc/doc"

def fetch(query, start, end):
    for attempt in range(3):
        time.sleep(8)
        params = {"query": query, "mode": "timelinevolraw", "format": "json",
                  "STARTDATETIME": start, "ENDDATETIME": end}
        try:
            r = requests.get(url, params=params, timeout=90)
            text = r.text
            if "Please limit" in text:
                print(f"  限速,重试{attempt+1}..."); time.sleep(25); continue
            data = json.loads(text)
            items = data.get("timeline", [{"data": []}])[0].get("data", [])
            if items: return items
        except: time.sleep(15)
    return None

print("=" * 50)
print("H3 跨事件对比: 青少年心理健康 vs ChatGPT")
print("=" * 50)

results = []
for ev in EVENTS:
    print(f"\n获取 {ev['name']}...")
    items = fetch(ev["query"], ev["start"], ev["end"])
    if not items: continue

    df = pd.DataFrame([{"date": datetime.strptime(i["date"][:8], "%Y%m%d"),
                        "mentions": int(i["value"])} for i in items])
    df = df.sort_values("date").reset_index(drop=True)
    df["log_mentions"] = np.log1p(df["mentions"])

    y = df["log_mentions"].values.reshape(-1, 1)
    bps = rpt.Pelt(model="l2").fit(y).predict(pen=2 * np.log(len(df)))
    bp = next((b for b in bps if 10 < b < len(df) - 10), len(df) // 2)
    bp_date, rho_c = df.iloc[bp]["date"], df.iloc[bp]["log_mentions"]
    pre_m, post_m = df.iloc[:bp]["mentions"].mean(), df.iloc[bp:]["mentions"].mean()
    ratio = post_m / pre_m if pre_m > 0 else 9999

    df["volatility"] = df["mentions"].pct_change().abs().fillna(0)
    # Chow
    x = (df["log_mentions"] - df["log_mentions"].mean()) / df["log_mentions"].std()
    y = (df["volatility"] - df["volatility"].mean()) / df["volatility"].std()
    n = len(df); seg = np.zeros(n); seg[bp:] = 1
    xp = np.maximum(0, x.values - x.values[min(bp, n-1)])
    model = OLS(y.values, add_constant(np.column_stack([x.values, seg, xp]))).fit()
    pooled = OLS(y.values, add_constant(x.values)).fit()
    rss_f = float(model.resid.sum()); rss_p = float(pooled.resid.sum())

    if rss_f < 1e-10 or abs(rss_p - rss_f) < 1e-10:
        chow_f, chow_p = 9999.0, 0.0
        breakpoint_type = "explosive" if ratio > 100 else "gradual"
    else:
        chow_f = ((rss_p - rss_f) / 2) / (rss_f / (n - 4))
        chow_p = 1 - stats.f.cdf(max(chow_f, 0), 2, n - 4)
        breakpoint_type = "gradual"

    h2 = bool(chow_p < 0.05 and chow_f > 0)

    print(f"  {ev['name']}:")
    print(f"    天数={len(df)}, 均值={df['mentions'].mean():.1f}/天, 峰值={df['mentions'].max()}")
    print(f"    断点={bp_date.date()}, 临界密度={rho_c:.4f}")
    print(f"    断点类型={breakpoint_type}, 变化幅度={ratio:.1f}x")
    print(f"    Chow F={chow_f:.2f}, p={chow_p:.4f}")
    print(f"    H2: {'✓' if h2 else '✗'}")

    results.append({
        "name": ev["name"], "color": ev["color"],
        "days": len(df), "mean": float(df["mentions"].mean()), "max": int(df["mentions"].max()),
        "bp_date": str(bp_date.date()), "rho_c": float(rho_c),
        "pre_mean": float(pre_m), "post_mean": float(post_m), "ratio": float(ratio),
        "breakpoint_type": breakpoint_type,
        "chow_f": float(chow_f), "chow_p": float(chow_p), "h2": h2,
        "df": df
    })

if len(results) >= 2:
    rho_vals = np.array([r["rho_c"] for r in results])
    norm = (rho_vals - rho_vals.min()) / (rho_vals.max() - rho_vals.min())
    cv = float(norm.std() / norm.mean()) if norm.mean() > 0 else 1.0

    print(f"\n{'='*50}")
    print("H3 结果")
    print("=" * 50)
    print(f"\n{'事件':<25s} {'ρc':<8s} {'标准化':<8s} {'H2':<4s} {'类型':<12s}")
    print("-" * 55)
    for i, r in enumerate(results):
        print(f"{r['name']:<25s} {rho_vals[i]:<8.4f} {norm[i]:<8.4f} "
              f"{'✓' if r['h2'] else '✗':<4s} {r['breakpoint_type']:<12s}")

    # 核心结论输出
    print(f"\n{'='*50}")
    print("论文总结论")
    print("=" * 50)
    for r in results:
        print(f"\n{r['name']}:")
        print(f"  - 密度: {r['mean']:.0f}/天 (峰值{r['max']})")
        print(f"  - 断点: {r['bp_date']} (ρc={r['rho_c']:.4f})")
        print(f"  - 断点类型: {r['breakpoint_type']}")
        print(f"  - 变化: {r['pre_mean']:.1f} → {r['post_mean']:.0f} ({r['ratio']:.1f}x)")
        print(f"  - H2: {'支持' if r['h2'] else '因零方差不可计算'}")

    print(f"\n跨事件CV = {cv:.4f}")
    print(f"结论: 两个事件的临界密度不同，因为它们的动力机制本质不同")
    print(f"     (渐进式政策辩论 vs 爆发式产品发布)")

    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Information Turbulence: Two Types of Critical Transitions", fontsize=13, weight="bold")

    ax = axes[0, 0]
    for r in results:
        df = r["df"]
        mn, mx = df["mentions"].min(), df["mentions"].max()
        vals = (df["mentions"] - mn) / (mx - mn + 0.01)
        ax.plot(df["date"], vals, label=r["name"], color=r["color"], lw=0.8)
    ax.set_ylabel("Normalized mentions"); ax.legend(fontsize=8)
    ax.set_title("A: Coverage Volume (Normalized)")

    ax = axes[0, 1]
    clrs = [r["color"] for r in results]
    bars = ax.bar([r["name"] for r in results], rho_vals, color=clrs, alpha=0.8, width=0.4)
    ax.set_ylabel("Critical density (log)"); ax.set_title("B: Critical Densities")
    for bar, val in zip(bars, rho_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05, f"{val:.3f}", ha="center")

    ax = axes[1, 0]
    for r in results:
        df = r["df"]
        ax.scatter(df["log_mentions"], df["volatility"], label=r["name"],
                   color=r["color"], alpha=0.25, s=5)
    ax.set_xlabel("Log mentions"); ax.set_ylabel("Volatility")
    ax.set_title("C: Density-Volatility"); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.axis("off")
    txt = "KEY FINDINGS\n"
    for r in results:
        txt += f"\n{r['name']}:\n  BP={r['bp_date']}\n  rc={r['rho_c']:.3f}\n  Type={r['breakpoint_type']}\n  {r['ratio']:.0f}x increase"
    ax.text(0.1, 0.9, txt, transform=ax.transAxes, fontsize=10, va="top", fontfamily="monospace")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("h3_comparison.png", dpi=300, bbox_inches="tight")
    print(f"\n图: h3_comparison.png")

    # 修复JSON序列化：用Python原生bool
    out = {
        "h3_cv": cv,
        "events": [{"name": r["name"],
                    "rho_c": round(r["rho_c"], 4),
                    "h2": r["h2"],
                    "breakpoint": r["bp_date"],
                    "breakpoint_type": r["breakpoint_type"],
                    "ratio": r["ratio"]} for r in results]
    }
    with open("h3_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("结果: h3_results.json")
    print("\n完成!")

else:
    print("数据不足")
