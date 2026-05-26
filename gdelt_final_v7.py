import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time

# ============================================
# 获取数据：文章量 + 情感值
# ============================================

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

print("请求数据中...")
vol_items = fetch_gdelt("timelinevolraw")
tone_items = fetch_gdelt("timelinetone")

# 合并
vol_d = {i["date"][:8]: int(i["value"]) for i in vol_items}
tone_d = {i["date"][:8]: float(i["value"]) for i in tone_items}
dates = sorted(set(vol_d.keys()) | set(tone_d.keys()))

df = pd.DataFrame([{
    "date": datetime.strptime(d, "%Y%m%d"),
    "mentions": vol_d.get(d, 0),
    "tone": tone_d.get(d, 0),
} for d in dates]).sort_values("date").reset_index(drop=True)

print(f"\n日期: {df['date'].min().date()} 至 {df['date'].max().date()}")
print(f"共 {len(df)} 天, 日提及量均值={df['mentions'].mean():.1f}, 最大={df['mentions'].max()}")

# ============================================
# 核心变量
# ============================================

df["log_mentions"] = np.log1p(df["mentions"])
df["emotion_vol"] = df["tone"].rolling(7, min_periods=3).std().fillna(
    df["tone"].rolling(14, min_periods=5).std().fillna(df["tone"].std())
)

# 标准化
for c in ["log_mentions", "emotion_vol"]:
    m, s = df[c].mean(), df[c].std()
    df[f"{c}_z"] = (df[c] - m) / s if s > 0 else 0

print(f"情绪波动: {df['emotion_vol'].min():.4f} ~ {df['emotion_vol'].max():.4f}")

# ============================================
# 变点检测
# ============================================

print("\n--- 变点检测 ---")
signal = df["emotion_vol_z"].values.reshape(-1, 1)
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

print(f"断点: 第{bp_idx}天, {bp_date.date()}")
print(f"临界密度: {rho_c:.3f} (log), 约{np.expm1(rho_c):.0f}篇/天")

# ============================================
# 分段回归 + Chow
# ============================================

print("\n--- 分段回归 ---")
x, y = df["log_mentions_z"].values, df["emotion_vol_z"].values

pre = df.iloc[:bp_idx]; m1 = OLS(pre["emotion_vol_z"], add_constant(pre["log_mentions_z"])).fit()
post = df.iloc[bp_idx:]; m2 = OLS(post["emotion_vol_z"], add_constant(post["log_mentions_z"])).fit()

n = len(df)
seg = np.zeros(n); seg[bp_idx:] = 1
x_post = np.maximum(0, x - x[min(bp_idx, n-1)])
model = OLS(y, add_constant(np.column_stack([x, seg, x_post]))).fit()

pooled = OLS(y, add_constant(x)).fit()
n_params = 4
rss_p = pooled.resid.sum()
rss_f = model.resid.sum()
chow_f = ((rss_p - rss_f) / (n_params - 2)) / (rss_f / (n - n_params))
chow_p = 1 - stats.f.cdf(chow_f, n_params - 2, n - n_params)

# 使用 .iloc[] 访问 params 和 pvalues
print(f"前段斜率 (β₁): {m1.params[1]:.4f} (p={m1.pvalues[1]:.4f})")
print(f"后段斜率 (β₁+β₂): {m2.params[1]:.4f} (p={m2.pvalues[1]:.4f})")
print(f"斜率变化 (β₂): {model.params[3]:.4f} (p={model.pvalues[3]:.4f})")
print(f"Chow F = {chow_f:.2f}, p = {chow_p:.6f}")
print(f"H2: {'✓ 支持' if chow_p < 0.05 else '✗ 不支持'}")

# ============================================
# 绘图
# ============================================

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Social Media & Youth Mental Health — GDELT Analysis", fontsize=14, weight="bold")

ax = axes[0, 0]
ax.plot(df["date"], df["mentions"], color="#4472C4", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--", label=f"Breakpoint: {bp_date.date()}")
ax.set_ylabel("Daily Mentions"); ax.legend(fontsize=8)
ax.set_title("A: Information Density")

ax = axes[0, 1]
ax.plot(df["date"], df["tone"], color="#70AD47", lw=0.6, alpha=0.7)
ax.axhline(y=0, color="gray", lw=0.5)
ax.axvline(x=bp_date, color="red", ls="--")
ax.set_ylabel("AvgTone"); ax.set_title("B: Coverage Tone")

ax = axes[1, 0]
ax.plot(df["date"], df["emotion_vol"], color="#ED7D31", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--")
ax.set_ylabel("7d σ of Tone"); ax.set_title("C: Emotional Volatility")

ax = axes[1, 1]
colors_c = ["#4472C4" if i < bp_idx else "#ED7D31" for i in range(len(df))]
ax.scatter(df["log_mentions"], df["emotion_vol"], c=colors_c, alpha=0.4, s=8)
ax.axvline(x=rho_c, color="red", ls="--", lw=2, label=f"ρc = {rho_c:.2f}")
ax.set_xlabel("Log Mentions"); ax.set_ylabel("Emotional Volatility")
ax.set_title(f"D: Density–Volatility Phase Diagram\nChow F={chow_f:.2f}, p={chow_p:.4f}")
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("gdelt_result.png", dpi=200)
print(f"\n图片: gdelt_result.png")

# 导出结果
res = {
    "breakpoint_date": str(bp_date.date()),
    "critical_density_log": float(rho_c),
    "critical_density_mentions": float(np.expm1(rho_c)),
    "pre_slope": float(m1.params[1]),
    "post_slope": float(m2.params[1]),
    "slope_change": float(model.params[3]),
    "slope_change_p": float(model.pvalues[3]),
    "chow_f": float(chow_f), "chow_p": float(chow_p),
    "h2_supported": bool(chow_p < 0.05),
}
with open("gdelt_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(f"结果: gdelt_results.json")
print(f"\n✅ 完成!")
