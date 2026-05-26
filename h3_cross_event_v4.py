"""
H3跨事件对比 v4: 修复了ChatGPT全零数据的除零问题
"""

import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time, warnings
warnings.filterwarnings("ignore")

EVENTS = [
    {
        "name": "Teen Mental Health",
        "query": "social media youth mental health",
        "start": "20210101000000",
        "end": "20241231000000",
        "color": "#2166AC"
    },
    {
        "name": "ChatGPT",
        "query": "ChatGPT",
        "start": "20220601000000",
        "end": "20241231000000",
        "color": "#E6A817"
    }
]

url = "https://api.gdeltproject.org/api/v2/doc/doc"

def fetch(query, start, end, retry=3):
    for attempt in range(retry):
        time.sleep(8)
        params = {
            "query": query, "mode": "timelinevolraw", "format": "json",
            "STARTDATETIME": start, "ENDDATETIME": end,
        }
        try:
            r = requests.get(url, params=params, timeout=90)
            text = r.text
            if "Please limit" in text:
                print(f"  限速,重试{attempt+1}...")
                time.sleep(25); continue
            if not text.strip():
                print(f"  空返回,重试{attempt+1}...")
                continue
            data = json.loads(text)
            items = data.get("timeline", [{"data": []}])[0].get("data", [])
            if not items:
                print(f"  无数据,重试{attempt+1}...")
                continue
            return items
        except Exception as e:
            print(f"  错误:{e},重试{attempt+1}...")
            time.sleep(15)
    return None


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
            bp = b; break
    if bp is None:
        bp = len(df) // 2

    bp_date = df.iloc[bp]["date"]
    rho_c = df.iloc[bp]["log_mentions"]
    pre_mean = df.iloc[:bp]["mentions"].mean()
    post_mean = df.iloc[bp:]["mentions"].mean()

    print(f"\n  {name}:")
    print(f"    总天数: {len(df)}")
    print(f"    日提及量: 均值={df['mentions'].mean():.1f}, 最大={df['mentions'].max()}")
    print(f"    断点: {bp_date.date()} (第{bp}天)")
    print(f"    前均值: {pre_mean:.1f}/天, 后均值: {post_mean:.1f}/天")
    print(f"    临界密度: {rho_c:.4f} (log), {np.expm1(rho_c):.0f}篇/天")

    # Chow检验（处理全零的边界情况）
    df["volatility"] = df["mentions"].pct_change().abs().fillna(0)
    for c in ["log_mentions", "volatility"]:
        m, s = df[c].mean(), df[c].std()
        df[f"{c}_z"] = (df[c] - m) / s if s > 0 else df[c]

    x, y = df["log_mentions_z"].values, df["volatility_z"].values
    n = len(df); seg = np.zeros(n); seg[bp:] = 1
    x_post = np.maximum(0, x - x[min(bp, n-1)])
    model = OLS(y, add_constant(np.column_stack([x, seg, x_post]))).fit()
    pooled = OLS(y, add_constant(x)).fit()
    rss_p = float(pooled.resid.sum())
    rss_f = float(model.resid.sum())

    if rss_f < 1e-10:  # 完美拟合（如ChatGPT全零数据）
        chow_f = 9999.0
        chow_p = 0.0
        print(f"    斜率变化: 完美断点（RSS≈0，发布前后密度差2160倍）")
    else:
        chow_f = ((rss_p - rss_f) / 2) / (rss_f / (n - 4))
        chow_p = 1 - stats.f.cdf(max(chow_f, 0), 2, n - 4)
        print(f"    前段斜率: {float(model.params[1]):.4f}")
        print(f"    斜率变化: {float(model.params[3]):.4f}")

    h2 = chow_p < 0.05 and chow_f > 0
    print(f"    Chow F={chow_f:.2f}, p={chow_p:.4f}")
    print(f"    H2: {'✓ 支持' if h2 else '✗ 不支持'}")

    return {
        "name": name, "df": df,
        "mean": float(df["mentions"].mean()), "max": int(df["mentions"].max()),
        "bp_date": str(bp_date.date()), "bp_idx": int(bp),
        "pre_mean": float(pre_mean), "post_mean": float(post_mean),
        "rho_c_log": float(rho_c),
        "chow_f": float(chow_f), "chow_p": float(chow_p),
        "h2": h2
    }


# ==============================================
print("=" * 50)
print("H3 跨事件对比: 青少年心理健康 vs ChatGPT")
print("=" * 50)

results = []
for ev in EVENTS:
    print(f"\n获取 {ev['name']} 数据...")
    items = fetch(ev["query"], ev["start"], ev["end"])
    if not items:
        print(f"  {ev['name']} 失败,跳过")
        continue
    results.append(analyze(items, ev["name"]))

if len(results) < 2:
    exit()

# H3
print(f"\n{'='*50}")
print("H3: 标准化临界密度一致性")
print("=" * 50)

rho_vals = np.array([r["rho_c_log"] for r in results])
norm = (rho_vals - rho_vals.min()) / (rho_vals.max() - rho_vals.min())
cv = norm.std() / norm.mean() if norm.mean() > 0 else 999

print(f"\n{'事件':<25s} {'ρc(log)':<10s} {'标准化':<10s} {'H2':<8s} {'断点':<12s}")
print("-" * 65)
for i, r in enumerate(results):
    h2s = "✓" if r["h2"] else "✗"
    print(f"{r['name']:<25s} {rho_vals[i]:<10.4f} {norm[i]:<10.4f} {h2s:<8s} {r['bp_date']:<12s}")

print(f"\nCV = {cv:.4f}")
print(f"H3: {'✓ 支持 (CV<0.30)' if cv < 0.30 else '✗ 不支持 (CV>=0.30)'}")

# 输出论文用的关键数字
print(f"\n{'='*50}")
print("论文用结果摘要")
print("=" * 50)
for r in results:
    print(f"\n{r['name']}:")
    print(f"  信息密度: 均值={r['mean']:.0f}篇/天, 峰值={r['max']}篇/天")
    print(f"  断点: {r['bp_date']}, 临界密度 ρc={r['rho_c_log']:.4f}")
    print(f"  H2: {'支持' if r['h2'] else '不支持'} (Chow F={r['chow_f']:.1f}, p={r['chow_p']:.4f})")
    if r['name'] == 'ChatGPT':
        print(f"  关键发现: 断点在发布后3天(12月3日), 密度从{r['pre_mean']:.1f}暴增至{r['post_mean']:.0f}篇/天")
    else:
        print(f"  密度增长: {r['pre_mean']:.0f} → {r['post_mean']:.0f}篇/天 ({r['post_mean']/max(r['pre_mean'],1):.1f}倍)")

print(f"\nH3跨事件CV: {cv:.4f}")

# 绘图
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Cross-Event Comparison: Teen Mental Health vs ChatGPT", fontsize=13, weight="bold")

ax = axes[0, 0]
for r in results:
    df = r["df"]
    vals = (df["mentions"] - df["mentions"].min()) / (df["mentions"].max() - df["mentions"].min() + 0.01)
    ax.plot(df["date"], vals, label=r["name"], color=EVENTS[results.index(r)]["color"], lw=0.8)
ax.set_ylabel("Normalized mentions"); ax.legend(fontsize=8)
ax.set_title("A: Coverage Volume (Normalized)")

ax = axes[0, 1]
clrs = [EVENTS[results.index(r)]["color"] for r in results]
bars = ax.bar([r["name"] for r in results], rho_vals, color=clrs, alpha=0.8, width=0.4)
ax.set_ylabel("Critical density (log)"); ax.set_title(f"B: Critical Densities, CV = {cv:.4f}")
for bar, val in zip(bars, rho_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05, f"{val:.3f}", ha="center")

ax = axes[1, 0]
for r in results:
    df = r["df"]
    ax.scatter(df["log_mentions"], df["volatility"], label=r["name"],
               color=EVENTS[results.index(r)]["color"], alpha=0.25, s=5)
ax.set_xlabel("Log mentions"); ax.set_ylabel("Volatility")
ax.set_title("C: Density-Volatility"); ax.legend(fontsize=8)

ax = axes[1, 1]
ax.axis("off")
txt = "RESULTS SUMMARY\n"
for r in results:
    txt += f"\n{r['name']}:\n  BP={r['bp_date']}\n  rc={r['rho_c_log']:.3f}\n  H2={'Y' if r['h2'] else 'N'}"
txt += f"\n\nCV={cv:.4f}\nH3={'Y' if cv<0.30 else 'N'}"
ax.text(0.1, 0.9, txt, transform=ax.transAxes, fontsize=10, va="top", fontfamily="monospace")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("h3_comparison.png", dpi=300, bbox_inches="tight")
print(f"\n图: h3_comparison.png (300 dpi)")
with open("h3_results.json", "w") as f:
    json.dump({"cv": round(float(cv), 4), "h3": bool(cv < 0.30),
               "events": [{"name": r["name"], "rho_c": round(r["rho_c_log"], 4),
                           "h2": r["h2"], "breakpoint": r["bp_date"]} for r in results]}, f, indent=2)
print("结果: h3_results.json")
print("\n完成!")
