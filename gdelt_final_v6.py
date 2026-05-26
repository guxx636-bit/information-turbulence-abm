import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time

# ============================================
# 第一步：获取文章量数据 (timelinevolraw)
# 第二步：获取情感值数据 (timelinetone)
# ============================================

query = "social media mental health youth"
start = "20210101000000"
end = "20241231000000"
url = "https://api.gdeltproject.org/api/v2/doc/doc"

def fetch_gdelt(mode):
    params = {
        "query": query,
        "mode": mode,
        "format": "json",
        "STARTDATETIME": start,
        "ENDDATETIME": end,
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
    timeline = data.get("timeline", [])
    if not timeline:
        print(f"失败")
        return None
    items = timeline[0]["data"]
    print(f"拿到 {len(items)} 条")
    return items

print("请求数据中...")
vol_items = fetch_gdelt("timelinevolraw")
tone_items = fetch_gdelt("timelinetone")

if vol_items is None or tone_items is None:
    print("数据获取失败")
    exit()

# 合并两个数据
vol_dict = {item["date"][:8]: int(item["value"]) for item in vol_items}
tone_dict = {item["date"][:8]: float(item["value"]) for item in tone_items}

all_dates = sorted(set(vol_dict.keys()) | set(tone_dict.keys()))
records = []
for d in all_dates:
    records.append({
        "date": datetime.strptime(d, "%Y%m%d"),
        "mentions": vol_dict.get(d, 0),
        "tone": tone_dict.get(d, np.nan),
    })

df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)

# 填补缺失值
df["mentions"] = df["mentions"].fillna(0).astype(int)
df["tone"] = df["tone"].fillna(0)

print(f"\n日期范围: {df['date'].min().date()} 至 {df['date'].max().date()}")
print(f"共 {len(df)} 天")
print(f"日提及量: 均值={df['mentions'].mean():.1f}, 最大={df['mentions'].max()}")
print(f"情感值: 均值={df['tone'].mean():.3f}, SD={df['tone'].std():.3f}")

# ============================================
# 核心变量构建
# ============================================

# 信息密度: log(mentions + 1)
df["log_mentions"] = np.log1p(df["mentions"])

# 情绪波动: 7天滚动标准差 of tone
df["emotion_volatility"] = df["tone"].rolling(7, min_periods=3).std().fillna(
    df["tone"].rolling(14, min_periods=5).std().fillna(df["tone"].std())
)

# 标准化
for col in ["log_mentions", "emotion_volatility"]:
    m, s = df[col].mean(), df[col].std()
    df[f"{col}_z"] = (df[col] - m) / s

print(f"\n情绪波动范围: {df['emotion_volatility'].min():.4f} ~ {df['emotion_volatility'].max():.4f}")

# ============================================
# PELT 变点检测
# ============================================

print("\n--- 变点检测 ---")

# 用标准化后的情绪波动做检测
signal = df["emotion_volatility_z"].values.reshape(-1, 1)
algo = rpt.Pelt(model="l2").fit(signal)
bps = algo.predict(pen=2 * np.log(len(df)))

bp_idx = None
for bp in bps:
    if 30 < bp < len(df) - 30:  # 排除开头结尾的噪声
        bp_idx = bp
        break
if bp_idx is None:
    bp_idx = len(df) // 2

bp_date = df.iloc[bp_idx]["date"]
rho_c = df.iloc[bp_idx]["log_mentions"]

print(f"断点: 第{bp_idx}天, {bp_date.date()}")
print(f"临界密度: {rho_c:.3f} (log), 约{np.expm1(rho_c):.0f}篇/天")

# ============================================
# 分段回归 + Chow检验
# ============================================

print("\n--- 分段回归 ---")

x = df["log_mentions_z"].values
y = df["emotion_volatility_z"].values

# 前段回归
pre = df.iloc[:bp_idx]; m1 = OLS(pre["emotion_volatility_z"], add_constant(pre["log_mentions_z"])).fit()
# 后段回归
post = df.iloc[bp_idx:]; m2 = OLS(post["emotion_volatility_z"], add_constant(post["log_mentions_z"])).fit()

# 完整交互模型
n = len(df)
seg = np.zeros(n); seg[bp_idx:] = 1
x_post = np.maximum(0, x - x[min(bp_idx, n-1)])
X_full = add_constant(np.column_stack([x, seg, x_post]))
model = OLS(y, X_full).fit()

# Chow test
pooled = OLS(y, add_constant(x)).fit()
n_params = 4
rss_pooled = pooled.resid.sum()
rss_full = model.resid.sum()
chow_f = ((rss_pooled - rss_full) / (n_params - 2)) / (rss_full / (n - n_params))
chow_p = 1 - stats.f.cdf(chow_f, n_params - 2, n - n_params)

print(f"前段斜率 (β₁): {m1.params[1]:.4f} (p={m1.pvalues[1]:.4f})")
print(f"后段斜率 (β₁+β₂): {m2.params[1]:.4f} (p={m2.pvalues[1]:.4f})")
print(f"斜率变化 (β₂): {model.params[3]:.4f} (p={model.pvalues[3]:.4f})")
print(f"Chow F = {chow_f:.2f}, p = {chow_p:.6f}")
print(f"H2: {'✓ 支持' if chow_p < 0.05 else '✗ 不支持'}")

# ============================================
# 绘图
# ============================================

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Social Media & Youth Mental Health — GDELT Analysis\n(with AvgTone Emotional Volatility)",
             fontsize=13, weight="bold")

ax = axes[0, 0]
ax.plot(df["date"], df["mentions"], color="#4472C4", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--", label=f"Breakpoint: {bp_date.date()}")
ax.set_ylabel("Daily Mentions"), ax.legend(fontsize=8)
ax.set_title("A: Information Density (Daily Mentions)")

ax = axes[0, 1]
ax.plot(df["date"], df["tone"], color="#70AD47", lw=0.6, alpha=0.6)
ax.axhline(y=0, color="gray", lw=0.5)
ax.axvline(x=bp_date, color="red", ls="--")
ax.set_ylabel("AvgTone"), ax.set_title("B: Avg Tone Value")

ax = axes[1, 0]
ax.plot(df["date"], df["emotion_volatility"], color="#ED7D31", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--")
ax.set_ylabel("7d Rolling σ of Tone"), ax.set_title("C: Emotional Volatility")

ax = axes[1, 1]
colors_c = ["#4472C4" if i < bp_idx else "#ED7D31" for i in range(len(df))]
ax.scatter(df["log_mentions"], df["emotion_volatility"], c=colors_c, alpha=0.4, s=8)
ax.axvline(x=rho_c, color="red", ls="--", lw=2, label=f"ρc = {rho_c:.2f}")
# 回归线
x_range = np.linspace(df["log_mentions"].min(), df["log_mentions"].max(), 50)
ax.plot(x_range, m1.params[0] + m1.params[1] * (x_range - x_range.mean()) / x_range.std() * y.std() + y.mean(),
        color="#4472C4", lw=2, label="Pre-break")
ax.plot(x_range, m2.params[0] + m2.params[1] * (x_range - x_range.mean()) / x_range.std() * y.std() + y.mean(),
        color="#ED7D31", lw=2, label="Post-break")
ax.set_xlabel("Log Mentions"), ax.set_ylabel("Emotional Volatility")
ax.set_title(f"D: Density–Volatility Phase Diagram\nChow F={chow_f:.2f}, p={chow_p:.4f}")
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("gdelt_v6_result.png", dpi=200)
print(f"\n图片: gdelt_v6_result.png")

# 导出结果
res = {
    "total_days": len(df),
    "breakpoint_date": str(bp_date.date()),
    "critical_density_log": float(rho_c),
    "critical_density_mentions": float(np.expm1(rho_c)),
    "pre_slope": float(m1.params[1]),
    "post_slope": float(m2.params[1]),
    "slope_change": float(model.params[3]),
    "slope_change_p": float(model.pvalues[3]),
    "chow_f": float(chow_f),
    "chow_p": float(chow_p),
    "h2_supported": bool(chow_p < 0.05),
}
with open("gdelt_v6_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(f"结果: gdelt_v6_results.json")
print(f"\n✅ 完成!")
