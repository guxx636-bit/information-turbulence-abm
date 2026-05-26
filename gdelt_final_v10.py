import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time

query = "social media mental health youth"
start = "20210101000000"
end = "20241231000000"
url = "https://api.gdeltproject.org/api/v2/doc/doc"

def fetch_gdelt(mode):
    params = {
        "query": query, "mode": mode, "format": "json",
        "STARTDATETIME": start, "ENDDATETIME": end,
    }
    print(f"  获取 {mode} ...", end=" ", flush=True)
    time.sleep(3)
    r = requests.get(url, params=params, timeout=60)
    text = r.text
    if "Please limit" in text:
        print(f"限速, 等20秒...", end=" ", flush=True)
        time.sleep(20)
        r = requests.get(url, params=params, timeout=60)
        text = r.text
    data = json.loads(text)
    items = data["timeline"][0]["data"]
    print(f"拿到 {len(items)} 条")
    return items

print("获取数据中...")
vol_items = fetch_gdelt("timelinevolraw")
tone_items = fetch_gdelt("timelinetone")

vol_d = {i["date"][:8]: int(i["value"]) for i in vol_items}
tone_d = {i["date"][:8]: float(i["value"]) for i in tone_items}
dates = sorted(set(vol_d.keys()) | set(tone_d.keys()))

df = pd.DataFrame([{
    "date": datetime.strptime(d, "%Y%m%d"),
    "mentions": vol_d.get(d, 0),
    "tone": tone_d.get(d, 0),
} for d in dates]).sort_values("date").reset_index(drop=True)

print(f"{len(df)} 天, {df['date'].min().date()} 至 {df['date'].max().date()}")
print(f"日提及量: 均值={df['mentions'].mean():.1f}, 最大={df['mentions'].max()}")
print(f"AvgTone: 均值={df['tone'].mean():.3f}, SD={df['tone'].std():.3f}")

# 构建变量
df["log_mentions"] = np.log1p(df["mentions"])
df["tone_change"] = df["tone"].diff().abs().fillna(0)
df["tone_intensity"] = df["tone"].abs()

# 选情绪强度作为因变量
df["dv"] = df["tone_intensity"]

for c in ["log_mentions", "dv", "tone_change"]:
    m, s = df[c].mean(), df[c].std()
    df[f"{c}_z"] = (df[c] - m) / s if s > 0 else 0

# ========== 方法A: 密度-情绪关系的断点 ==========

print("\n=== 方法A: 密度-情绪关系变点 ===")

X_2d = np.column_stack([df["log_mentions_z"], df["dv_z"]])
algo = rpt.Pelt(model="l2").fit(X_2d)
bps = algo.predict(pen=2 * np.log(len(df)))

bp_idx = None
for bp in bps:
    if 30 < bp < len(df) - 30:
        bp_idx = bp
        break
if bp_idx is None:
    bp_idx = len(df) // 2

bp_date = df.iloc[bp_idx]["date"]
rho_c = df.iloc[bp_idx]["log_mentions"]

print(f"断点: 第{bp_idx}天, {bp_date.date()}")
print(f"临界密度: {rho_c:.3f} (log), {np.expm1(rho_c):.0f}篇/天")

x, y = df["log_mentions_z"].values, df["dv_z"].values
pre = df.iloc[:bp_idx]
post = df.iloc[bp_idx:]
m1 = OLS(pre["dv_z"].values, add_constant(pre["log_mentions_z"].values)).fit()
m2 = OLS(post["dv_z"].values, add_constant(post["log_mentions_z"].values)).fit()

n = len(df)
seg = np.zeros(n); seg[bp_idx:] = 1
x_post = np.maximum(0, x - x[min(bp_idx, n-1)])
X_full = add_constant(np.column_stack([x, seg, x_post]))
model = OLS(y, X_full).fit()
pooled = OLS(y, add_constant(x)).fit()

rss_p = float(pooled.resid.sum())
rss_f = float(model.resid.sum())
chow_f = ((rss_p - rss_f) / 2) / (rss_f / (n - 4))
chow_p = 1 - stats.f.cdf(max(chow_f, 0), 2, n - 4)

b1 = float(m1.params[1]); b1_p = float(m1.pvalues[1])
b2 = float(m2.params[1]); b2_p = float(m2.pvalues[1])
beta2 = float(model.params[3]); beta2_p = float(model.pvalues[3])

print(f"前段斜率: {b1:.4f} (p={b1_p:.4f})")
print(f"后段斜率: {b2:.4f} (p={b2_p:.4f})")
print(f"斜率变化: {beta2:.4f} (p={beta2_p:.4f})")
print(f"Chow F={chow_f:.2f}, p={chow_p:.6f}")
r_a = "H2支持" if chow_p < 0.05 and chow_f > 0 else "H2不支持"
print(f"方法A: {r_a}")

# ========== 方法B: 文章量时间序列断点 ==========

print("\n=== 方法B: 时间序列结构断点 ===")

y_vol = df["mentions"].values.reshape(-1, 1)
bps_v = rpt.Pelt(model="l2").fit(y_vol).predict(pen=2 * np.log(len(df)))
bp_v = None
for bp in bps_v:
    if 30 < bp < len(df) - 30:
        bp_v = bp
        break
if bp_v is None:
    bp_v = len(df) // 2

bp_date_v = df.iloc[bp_v]["date"]
pre_mean = df.iloc[:bp_v]["mentions"].mean()
post_mean = df.iloc[bp_v:]["mentions"].mean()
ratio = post_mean / pre_mean if pre_mean > 0 else 0

print(f"断点: 第{bp_v}天, {bp_date_v.date()}")
print(f"断点前均值: {pre_mean:.1f}, 断点后均值: {post_mean:.1f}, 比值: {ratio:.2f}")

# ========== 方法C: 情感日变化幅度 ==========

print("\n=== 方法C: 情感日变化幅度 ===")

X_2c = np.column_stack([df["log_mentions_z"], df["tone_change_z"]])
algo_c = rpt.Pelt(model="l2").fit(X_2c)
bps_c = algo_c.predict(pen=2 * np.log(len(df)))
bp_c = None
for bp in bps_c:
    if 30 < bp < len(df) - 30:
        bp_c = bp
        break
if bp_c is None:
    bp_c = len(df) // 2

bp_date_c = df.iloc[bp_c]["date"]

x3, y3 = df["log_mentions_z"].values, df["tone_change_z"].values
seg3 = np.zeros(n); seg3[bp_c:] = 1
x3_post = np.maximum(0, x3 - x3[min(bp_c, n-1)])
model3 = OLS(y3, add_constant(np.column_stack([x3, seg3, x3_post]))).fit()
pooled3 = OLS(y3, add_constant(x3)).fit()
rss_p3 = float(pooled3.resid.sum())
rss_f3 = float(model3.resid.sum())
chow_f3 = ((rss_p3 - rss_f3) / 2) / (rss_f3 / (n - 4))
chow_p3 = 1 - stats.f.cdf(max(chow_f3, 0), 2, n - 4)
r_c = "H2支持" if chow_p3 < 0.05 and chow_f3 > 0 else "H2不支持"
print(f"Chow F={chow_f3:.2f}, p={chow_p3:.6f}, {r_c}")

# ========== 绘图 ==========

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Social Media & Youth Mental Health - GDELT Analysis", fontsize=13, weight="bold")

ax = axes[0, 0]
title_a = f"A: Mentions (Method B)\nPre={pre_mean:.0f}/day, Post={post_mean:.0f}/day"
ax.plot(df["date"], df["mentions"], color="#4472C4", lw=0.8)
ax.axvline(x=bp_date_v, color="red", ls="--", label=f"Breakpoint: {bp_date_v.date()}")
ax.set_ylabel("Daily Mentions")
ax.set_title(title_a, fontsize=10)
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(df["date"], df["tone"], color="#70AD47", lw=0.6, alpha=0.7)
ax.axhline(y=0, color="gray", lw=0.5)
ax.set_ylabel("AvgTone")
ax.set_title("B: Coverage Tone", fontsize=10)

ax = axes[1, 0]
ax.plot(df["date"], df["tone_intensity"], color="#ED7D31", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--", label=f"Breakpoint: {bp_date.date()}")
ax.set_ylabel("|AvgTone| (Intensity)")
ax.set_title("C: Emotional Intensity (Method A)", fontsize=10)
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.scatter(df["log_mentions"], df["tone_intensity"], c="#5B9BD5", alpha=0.3, s=8)
ax.axvline(x=rho_c, color="red", ls="--", lw=2, label=f"rc={rho_c:.2f}")
ax.set_xlabel("Log Mentions")
ax.set_ylabel("|Tone|")
title_d = f"D: Density-Intensity\nChow p={chow_p:.4f}, {r_a}"
ax.set_title(title_d, fontsize=10)
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("gdelt_result.png", dpi=200)
print(f"\n图片: gdelt_result.png")

res = {
    "method_A": {
        "breakpoint": str(bp_date.date()),
        "critical_density_log": float(rho_c),
        "pre_slope": b1, "post_slope": b2,
        "chow_f": float(chow_f), "chow_p": float(chow_p),
        "h2": bool(chow_p < 0.05 and chow_f > 0),
    },
    "method_B": {
        "breakpoint": str(bp_date_v.date()),
        "pre_mean": float(pre_mean), "post_mean": float(post_mean),
        "ratio": float(ratio),
    },
    "method_C": {
        "breakpoint": str(bp_date_c.date()),
        "chow_f": float(chow_f3), "chow_p": float(chow_p3),
        "h2": bool(chow_p3 < 0.05 and chow_f3 > 0),
    }
}
with open("gdelt_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(f"结果: gdelt_results.json")
print("完成!")
