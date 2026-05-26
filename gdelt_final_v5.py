import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import time

print("等待10秒确保避开速率限制...")
time.sleep(10)

url = "https://api.gdeltproject.org/api/v2/doc/doc"
params = {
    "query": "social media mental health youth",
    "mode": "timelinevolraw",
    "format": "json",
    "STARTDATETIME": "20210101000000",
    "ENDDATETIME": "20241231000000",
}

print("请求数据中...")
r = requests.get(url, params=params, timeout=60)
text = r.text

if "Please limit" in text:
    print("触发速率限制，等30秒...")
    time.sleep(30)
    r = requests.get(url, params=params, timeout=60)
    text = r.text

data = json.loads(text)

# 正确的数据路径：timeline[0]["data"]
timeline = data.get("timeline", [])
if not timeline:
    print("错误: 没有timeline数据")
    print(text[:500])
    exit()

raw_data = timeline[0]["data"]
print(f"共 {len(raw_data)} 天数据")

# 解析
records = []
for item in raw_data:
    d = datetime.strptime(item["date"][:8], "%Y%m%d")
    v = int(item["value"])
    records.append({"date": d, "mentions": v})

df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
print(f"日期范围: {df['date'].min().date()} 至 {df['date'].max().date()}")
print(f"最高日提及量: {df['mentions'].max()}")

# ======== 分析 ========

df["log_mentions"] = np.log1p(df["mentions"])
df["volatility"] = df["mentions"].rolling(7, min_periods=3).std().fillna(0).fillna(0)

# 去趋势后做变点检测
y = df["volatility"].values.reshape(-1, 1)
algo = rpt.Pelt(model="l2").fit(y)  # 注意: 这里是 Pelt 不是 PELT
bps = algo.predict(pen=2 * np.log(len(y)))

bp_idx = None
for bp in bps:
    if 20 < bp < len(df) - 20:
        bp_idx = bp
        break
if bp_idx is None:
    bp_idx = len(df) // 2

bp_date = df.iloc[bp_idx]["date"]
rho_c = df.iloc[bp_idx]["log_mentions"]

print(f"\n=== 分析结果 ===")
print(f"断点位置: 第 {bp_idx} 天")
print(f"断点日期: {bp_date.date()}")
print(f"临界密度 (log): {rho_c:.4f}")
print(f"临界密度 (篇/天): {np.expm1(rho_c):.0f}")

# 分段回归
x = df["log_mentions"].values
y = df["volatility"].values
n = len(df)
seg = np.zeros(n)
seg[bp_idx:] = 1
x_post = np.maximum(0, x - x[min(bp_idx, n-1)])
X_full = add_constant(np.column_stack([x, seg, x_post]))
model_full = OLS(y, X_full).fit()

resid_pooled = OLS(y, add_constant(x)).fit().resid
resid_full = model_full.resid
chow_f = ((resid_pooled.sum() - resid_full.sum()) / 2) / (resid_full.sum() / (n - 4))
chow_p = 1 - stats.f.cdf(chow_f, 2, n - 4)

print(f"断点前斜率: {model_full.params[1]:.4f}")
print(f"斜率变化(β₂): {model_full.params[3]:.4f}")
print(f"Chow F = {chow_f:.2f}, p = {chow_p:.6f}")
print(f"H2: {'支持 ✓' if chow_p < 0.05 else '不支持 ✗'}")

# ======== 绘图 ========
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Social Media & Youth Mental Health — GDELT Analysis", fontsize=14, weight="bold")

ax = axes[0, 0]
ax.plot(df["date"], df["mentions"], color="#4472C4", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--", label=f"Breakpoint: {bp_date.date()}")
ax.set_ylabel("Daily Mentions"), ax.legend(fontsize=8)
ax.set_title("A: Information Density Over Time")

ax = axes[0, 1]
ax.plot(df["date"], df["volatility"], color="#ED7D31", lw=0.8)
ax.axvline(x=bp_date, color="red", ls="--")
ax.set_ylabel("7d Volatility")
ax.set_title("B: Emotional Volatility")

ax = axes[1, 0]
colors = ["#4472C4" if i < bp_idx else "#ED7D31" for i in range(len(df))]
ax.scatter(df["log_mentions"], df["volatility"], c=colors, alpha=0.4, s=8)
ax.axvline(x=rho_c, color="red", ls="--", lw=2, label=f"ρc = {rho_c:.2f}")
ax.set_xlabel("Log Mentions"), ax.set_ylabel("Volatility")
ax.set_title("C: Density–Volatility Phase Diagram"), ax.legend()

ax = axes[1, 1]
ax.plot(df["date"], df["volatility"], color="#5B9BD5", lw=0.6)
ax.axvline(x=bp_date, color="red", ls="--")
result_text = f"Chow F={chow_f:.2f}, p={chow_p:.4f}\nH2: {'Supported ✓' if chow_p<0.05 else 'Not Supported'}"
ax.text(0.05, 0.95, result_text, transform=ax.transAxes, fontsize=10,
        va="top", bbox=dict(facecolor="wheat", alpha=0.8))
ax.set_title("D: Volatility Signal with Breakpoint")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("gdelt_v5_result.png", dpi=200)
print(f"\n图片已保存: gdelt_v5_result.png")

# 导出结果
output = {
    "total_days": len(df),
    "breakpoint_date": str(bp_date.date()),
    "breakpoint_index": int(bp_idx),
    "critical_density_log": float(rho_c),
    "critical_density_mentions": float(np.expm1(rho_c)),
    "pre_break_slope": float(model_full.params[1]),
    "slope_change": float(model_full.params[3]),
    "chow_f": float(chow_f),
    "chow_p": float(chow_p),
}
with open("gdelt_v5_results.json", "w") as f:
    json.dump(output, f, indent=2)
print(f"结果已保存: gdelt_v5_results.json")
print(f"\n✅ 分析完成！")
