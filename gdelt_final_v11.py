import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
import time

query = "social media mental health youth"
start = "20210101000000"
end = "20241231000000"
url = "https://api.gdeltproject.org/api/v2/doc/doc"

print("获取文章量数据...")
time.sleep(5)
params = {
    "query": query, "mode": "timelinevolraw", "format": "json",
    "STARTDATETIME": start, "ENDDATETIME": end,
}
r = requests.get(url, params=params, timeout=90)
text = r.text

if "Please limit" in text:
    print("限速了, 等30秒后重试...")
    time.sleep(30)
    r = requests.get(url, params=params, timeout=90)
    text = r.text

data = json.loads(text)
items = data["timeline"][0]["data"]
print(f"拿到 {len(items)} 条数据")

df = pd.DataFrame([{
    "date": datetime.strptime(i["date"][:8], "%Y%m%d"),
    "mentions": int(i["value"]),
} for i in items]).sort_values("date").reset_index(drop=True)

print(f"{len(df)} 天, {df['date'].min().date()} 至 {df['date'].max().date()}")
print(f"日提及量: 均值={df['mentions'].mean():.1f}, 最大={df['mentions'].max()}")

# 变量构建
df["log_mentions"] = np.log1p(df["mentions"])
df["log_mentions_z"] = (df["log_mentions"] - df["log_mentions"].mean()) / df["log_mentions"].std()

# ========== 方法A: PELT变点检测 ==========

print("\n=== 信息密度时间序列断点 ===")

signal = df["mentions"].values.reshape(-1, 1)
bps = rpt.Pelt(model="l2").fit(signal).predict(pen=2 * np.log(len(df)))

bp_idx = None
for bp in bps:
    if 30 < bp < len(df) - 30:
        bp_idx = bp
        break
if bp_idx is None:
    bp_idx = len(df) // 2

bp_date = df.iloc[bp_idx]["date"]
rho_c = df.iloc[bp_idx]["log_mentions"]

pre_mean = df.iloc[:bp_idx]["mentions"].mean()
post_mean = df.iloc[bp_idx:]["mentions"].mean()
ratio = post_mean / pre_mean if pre_mean > 0 else 0

print(f"断点: 第{bp_idx}天, {bp_date.date()}")
print(f"临界密度: {rho_c:.3f} (log), {np.expm1(rho_c):.0f}篇/天")
print(f"断点前均值: {pre_mean:.1f}, 断点后均值: {post_mean:.1f}")
print(f"比值: {ratio:.2f}x")

# 断点前后差异检验 (t-test)
t_stat, t_p = stats.ttest_ind(
    df.iloc[:bp_idx]["mentions"], df.iloc[bp_idx:]["mentions"],
    alternative="less"
)
print(f"t-test: t={t_stat:.2f}, p={t_p:.6f}")
print(f"密度显著增加: {'是' if t_p < 0.05 else '否'}")

# ========== 方法B: 密度-增长率关系 ==========

print("\n=== 密度-增长率关系 (波动性) ===")

df["growth_rate"] = df["mentions"].pct_change().abs().fillna(0)
df["growth_z"] = (df["growth_rate"] - df["growth_rate"].mean()) / df["growth_rate"].std()

X_2d = np.column_stack([df["log_mentions_z"], df["growth_z"]])
bps2 = rpt.Pelt(model="l2").fit(X_2d).predict(pen=2 * np.log(len(df)))

bp2 = None
for bp in bps2:
    if 30 < bp < len(df) - 30:
        bp2 = bp
        break
if bp2 is None:
    bp2 = len(df) // 2

bp_date2 = df.iloc[bp2]["date"]
rho_c2 = df.iloc[bp2]["log_mentions"]

from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

x = df["log_mentions_z"].values
y = df["growth_z"].values
n = len(df)
seg = np.zeros(n); seg[bp2:] = 1
x_post = np.maximum(0, x - x[min(bp2, n-1)])
X_full = add_constant(np.column_stack([x, seg, x_post]))
model = OLS(y, X_full).fit()
pooled = OLS(y, add_constant(x)).fit()

rss_p = float(pooled.resid.sum())
rss_f = float(model.resid.sum())
chow_f = ((rss_p - rss_f) / 2) / (rss_f / (n - 4))
chow_p = 1 - stats.f.cdf(max(chow_f, 0), 2, n - 4)

b1 = float(model.params[1])
beta2 = float(model.params[3])

print(f"断点: 第{bp2}天, {bp_date2.date()}")
print(f"临界密度: {rho_c2:.3f} (log), {np.expm1(rho_c2):.0f}篇/天")
print(f"前段斜率: {b1:.4f}, 斜率变化: {beta2:.4f}")
print(f"Chow F={chow_f:.2f}, p={chow_p:.6f}")
r_b = "H2支持" if chow_p < 0.05 and chow_f > 0 else "H2不支持"
print(f"方法B: {r_b}")

# ========== 绘图 ==========

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Social Media & Youth Mental Health - GDELT Analysis", fontsize=13, weight="bold")

ax = axes[0, 0]
ax.plot(df["date"], df["mentions"], color="#4472C4", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--", lw=2, label=f"Breakpoint: {bp_date.date()}")
ax.axhline(y=pre_mean, color="#4472C4", ls=":", lw=1, alpha=0.5)
ax.axhline(y=post_mean, color="#ED7D31", ls=":", lw=1, alpha=0.5)
ax.set_ylabel("Daily Mentions")
title_a = f"A: Information Density\nPre={pre_mean:.0f}/d, Post={post_mean:.0f}/d ({ratio:.1f}x)"
ax.set_title(title_a, fontsize=10)
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(df["date"], df["log_mentions"], color="#4472C4", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--")
ax.set_ylabel("Log Mentions")
ax.set_title(f"B: Log-Transformed Density", fontsize=10)

ax = axes[1, 0]
ax.plot(df["date"], df["growth_rate"], color="#ED7D31", lw=0.6, alpha=0.7)
ax.axvline(x=bp_date2, color="red", ls="--", lw=2, label=f"BP: {bp_date2.date()}")
ax.set_ylabel("|Growth Rate|")
title_c = f"C: Coverage Volatility\nChow F={chow_f:.1f}, p={chow_p:.4f}, {r_b}"
ax.set_title(title_c, fontsize=10)
ax.legend(fontsize=8)

ax = axes[1, 1]
colors_c = ["#4472C4" if i < bp2 else "#ED7D31" for i in range(len(df))]
ax.scatter(df["log_mentions"], df["growth_rate"], c=colors_c, alpha=0.4, s=8)
ax.axvline(x=rho_c2, color="red", ls="--", lw=2, label=f"rc={rho_c2:.2f}")
ax.set_xlabel("Log Mentions")
ax.set_ylabel("|Growth Rate|")
ax.set_title("D: Density-Volatility Phase Diagram", fontsize=10)
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("gdelt_result.png", dpi=200)
print(f"\n图片: gdelt_result.png")

res = {
    "method_A_timeseries": {
        "breakpoint": str(bp_date.date()),
        "pre_mean": round(float(pre_mean), 1),
        "post_mean": round(float(post_mean), 1),
        "ratio": round(float(ratio), 2),
        "ttest_p": round(float(t_p), 6),
    },
    "method_B_volatility": {
        "breakpoint": str(bp_date2.date()),
        "critical_density_log": round(float(rho_c2), 3),
        "chow_f": round(float(chow_f), 2),
        "chow_p": round(float(chow_p), 6),
        "h2_supported": bool(chow_p < 0.05 and chow_f > 0),
    }
}
with open("gdelt_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(f"结果: gdelt_results.json")
print("完成!")
