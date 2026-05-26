"""
H3跨事件对比：青少年心理健康 vs ChatGPT/AI热潮

两个事件的标准化临界密度CV < 0.3?
运行: python3 h3_cross_event_v2.py
"""

import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time

# ==============================================
# 两个事件配置
# ==============================================

EVENTS = [
    {
        "name": "Teen Mental Health",
        "query": "social media mental health youth",
        "start": "20210101000000",
        "end": "20241231000000",
        "color": "#2166AC"
    },
    {
        "name": "ChatGPT / AI Boom",
        "query": "ChatGPT artificial intelligence AI",
        "start": "20220601000000",   # 从2022年6月（ChatGPT发布前5个月）
        "end": "20241231000000",
        "color": "#E6A817"           # 金黄色
    }
]

url = "https://api.gdeltproject.org/api/v2/doc/doc"

def fetch(query, start, end):
    time.sleep(5)
    params = {
        "query": query, "mode": "timelinevolraw", "format": "json",
        "STARTDATETIME": start, "ENDDATETIME": end,
    }
    r = requests.get(url, params=params, timeout=90)
    text = r.text
    if "Please limit" in text:
        print("  限速,等30秒...")
        time.sleep(30)
        r = requests.get(url, params=params, timeout=90)
        text = r.text
    data = json.loads(text)
    return data["timeline"][0]["data"]


def analyze(items, name):
    df = pd.DataFrame([{
        "date": datetime.strptime(i["date"][:8], "%Y%m%d"),
        "mentions": int(i["value"]),
    } for i in items]).sort_values("date").reset_index(drop=True)

    df["log_mentions"] = np.log1p(df["mentions"])

    # PELT断点
    y = df["log_mentions"].values.reshape(-1, 1)
    bps = rpt.Pelt(model="l2").fit(y).predict(pen=2 * np.log(len(df)))
    bp = None
    for b in bps:
        if 10 < b < len(df) - 10:
            bp = b
            break
    if bp is None:
        bp = len(df) // 2

    bp_date = df.iloc[bp]["date"]
    rho_c = df.iloc[bp]["log_mentions"]

    print(f"  {name}:")
    print(f"    总天数: {len(df)}")
    print(f"    日提及量: 均值={df['mentions'].mean():.1f}, 最大={df['mentions'].max()}")
    print(f"    断点: {bp_date.date()}")
    print(f"    临界密度: {rho_c:.4f} (log), {np.expm1(rho_c):.0f}篇/天")

    df["volatility"] = df["mentions"].pct_change().abs().fillna(0)
    for c in ["log_mentions", "volatility"]:
        m, s = df[c].mean(), df[c].std()
        df[f"{c}_z"] = (df[c] - m) / s if s > 0 else 0

    # Chow检验
    x, y = df["log_mentions_z"].values, df["volatility_z"].values
    n = len(df); seg = np.zeros(n); seg[bp:] = 1
    x_post = np.maximum(0, x - x[min(bp, n-1)])
    model = OLS(y, add_constant(np.column_stack([x, seg, x_post]))).fit()
    pooled = OLS(y, add_constant(x)).fit()
    rss_p = float(pooled.resid.sum()); rss_f = float(model.resid.sum())
    chow_f = ((rss_p - rss_f) / 2) / (rss_f / (n - 4))
    chow_p = 1 - stats.f.cdf(max(chow_f, 0), 2, n - 4)

    h2 = "H2支持" if chow_p < 0.05 and chow_f > 0 else "H2不支持"
    print(f"    Chow F={chow_f:.2f}, p={chow_p:.4f}, {h2}")

    return {
        "name": name,
        "mean_mentions": float(df["mentions"].mean()),
        "max_mentions": int(df["mentions"].max()),
        "bp_date": str(bp_date.date()),
        "rho_c_log": float(rho_c),
        "rho_c_mentions": float(np.expm1(rho_c)),
        "chow_f": float(chow_f), "chow_p": float(chow_p),
        "h2": bool(chow_p < 0.05 and chow_f > 0),
        "df": df
    }


# ==============================================
print("=" * 50)
print("H3: 跨事件对比")
print("Teen Mental Health vs ChatGPT/AI Boom")
print("=" * 50)

results = []
for ev in EVENTS:
    print(f"\n获取 {ev['name']}...")
    items = fetch(ev["query"], ev["start"], ev["end"])
    res = analyze(items, ev["name"])
    results.append(res)

# H3一致性检验
print(f"\n{'='*50}")
print("H3: 标准化临界密度一致性")
print("=" * 50)

rho_vals = np.array([r["rho_c_log"] for r in results])
norm = (rho_vals - rho_vals.min()) / (rho_vals.max() - rho_vals.min()) if rho_vals.max() > rho_vals.min() else np.array([0.5, 0.5])
cv = norm.std() / norm.mean() if norm.mean() > 0 else 999

print(f"\n{'事件':<30s} {'ρc':<10s} {'标准化ρc':<10s}")
print("-" * 50)
for i, r in enumerate(results):
    print(f"{r['name']:<30s} {rho_vals[i]:<10.4f} {norm[i]:<10.4f}")
print(f"\nCV = {cv:.4f}")
print(f"H3: {'✓ 支持' if cv < 0.30 else '✗ 不支持'}")

# 绘图
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Cross-Event Comparison: Teen Mental Health vs ChatGPT/AI", fontsize=13, weight="bold")

ax = axes[0, 0]
for r in results:
    df = r["df"]
    vals = (df["mentions"] - df["mentions"].min()) / (df["mentions"].max() - df["mentions"].min())
    ax.plot(df["date"], vals, label=r["name"], color=EVENTS[results.index(r)]["color"], lw=0.8)
ax.set_xlabel("Date"); ax.set_ylabel("Normalized mentions")
ax.set_title("A: Coverage Volume (Normalized)"); ax.legend(fontsize=8)

ax = axes[0, 1]
names = [r["name"] for r in results]
colors = [e["color"] for e in EVENTS]
bars = ax.bar(names, rho_vals, color=colors, alpha=0.8, width=0.4)
ax.set_ylabel("Critical density (log mentions)")
ax.set_title(f"B: Critical Density Comparison\nCV = {cv:.4f}")
for bar, val in zip(bars, rho_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f"{val:.3f}", ha="center")

ax = axes[1, 0]
for r in results:
    df = r["df"]
    ax.scatter(df["log_mentions"], df["volatility"], label=r["name"],
               color=EVENTS[results.index(r)]["color"], alpha=0.25, s=5)
ax.set_xlabel("Log mentions"); ax.set_ylabel("Volatility")
ax.set_title("C: Density-Volatility Scatter"); ax.legend(fontsize=8)

ax = axes[1, 1]
ax.axis("off")
summary = f"""H3 Cross-Event Comparison Results

Teen Mental Health:
  rho_c = {results[0]['rho_c_log']:.4f}
  H2: {'Supported' if results[0]['h2'] else 'Not supported'}

ChatGPT / AI Boom:
  rho_c = {results[1]['rho_c_log']:.4f}
  H2: {'Supported' if results[1]['h2'] else 'Not supported'}

Standardized CV = {cv:.4f}
H3: {'CV < 0.30: YES' if cv < 0.30 else 'CV < 0.30: NO'}
"""
ax.text(0.1, 0.9, summary, transform=ax.transAxes, fontsize=11,
        verticalalignment="top", fontfamily="monospace")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("h3_comparison.png", dpi=300, bbox_inches="tight")
print(f"\n图: h3_comparison.png (300 dpi)")

with open("h3_results.json", "w") as f:
    json.dump({
        "cv": round(float(cv), 4),
        "h3_supported": bool(cv < 0.30),
        "events": [{"name": r["name"], "rho_c": round(r["rho_c_log"], 4), "h2": r["h2"]} for r in results]
    }, f, indent=2)
print("结果: h3_results.json")
print("\n完成!")
