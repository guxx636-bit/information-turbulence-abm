#!/usr/bin/env python3
"""
GDELT Analysis: Social Media & Teen Mental Health (v2)
修复了API参数格式，包含速率限制处理和超时重试。
"""

import requests, pandas as pd, numpy as np, json, time
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import ruptures as rpt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置区域（你可以在这里修改参数）
# ============================================================

# 关键词 - 如果搜不到结果，换成下面被注释的备选
QUERY = 'social media youth mental health'

# 时间范围（YYYYMMDDHHMMSS格式）
START_DATE = "20210101000000"  # 2021年1月1日
END_DATE = "20241231000000"    # 2024年12月31日

# ============================================================
# 第一步：从GDELT获取数据
# ============================================================

def fetch_gdelt(query, start_date, end_date, mode="timelinetone", retries=3):
    """
    从GDELT 2.0 API获取时间序列数据。
    处理速率限制，自动重试。
    """
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": mode,
        "format": "json",
        "STARTDATETIME": start_date,
        "ENDDATETIME": end_date,
    }

    print(f"正在连接 GDELT API...")
    print(f"  查询: {query}")
    print(f"  时间: {start_date[:8]} 至 {end_date[:8]}")

    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=30)
            text = response.text[:200]  # 只看前200字符

            # 检查速率限制
            if "Please limit requests" in text:
                wait = 6 + attempt * 2
                print(f"  触发速率限制，等待{wait}秒后重试 ({attempt+1}/{retries})...")
                time.sleep(wait)
                continue

            # 尝试解析JSON
            data = response.json()
            print(f"  成功获取 {len(data.get('timeline', []))} 条记录")
            return data

        except requests.exceptions.JSONDecodeError:
            print(f"  服务器返回非JSON数据:")
            print(f"  {text[:100]}")
            print(f"  等待后重试 ({attempt+1}/{retries})...")
            time.sleep(5)
        except requests.exceptions.RequestException as e:
            print(f"  网络错误: {e}")
            print(f"  等待后重试 ({attempt+1}/{retries})...")
            time.sleep(5)

    print("  多次重试后仍然失败。")
    return None

# ============================================================
# 第二步：解析数据
# ============================================================

def parse_data(data):
    """把GDELT返回的JSON解析成表格"""
    records = []
    for point in data.get("timeline", []):
        records.append({
            "date": datetime.strptime(str(point["date"]), "%Y%m%d"),
            "mentions": point.get("value", 0),
        })

    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)

    # 填充缺失的日期
    full_range = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_range).reset_index()
    df = df.rename(columns={"index": "date"})
    df["mentions"] = df["mentions"].fillna(0).astype(int)

    print(f"\n数据概览:")
    print(f"  日期范围: {df['date'].min().date()} 至 {df['date'].max().date()}")
    print(f"  总天数: {len(df)}")
    print(f"  有提及的天数: {(df['mentions'] > 0).sum()}")
    print(f"  日提及量: 最小={df['mentions'].min()}, "
          f"最大={df['mentions'].max()}, "
          f"平均={df['mentions'].mean():.1f}")

    return df

# ============================================================
# 第三步：数据预处理
# ============================================================

def preprocess(df):
    """预处理：log变换+标准化+去趋势"""
    df = df.copy()

    # 信息密度：log(mention+1)
    df["log_mentions"] = np.log1p(df["mentions"])

    # 没有tone数据时，用mention量本身的7天波动率作为情绪波动代理
    df["mentions_volatility"] = (
        df["mentions"].rolling(window=7, min_periods=3).std().fillna(0)
    )
    df["log_volatility"] = np.log1p(df["mentions_volatility"])

    # 标准化
    for col in ["log_mentions", "log_volatility"]:
        mean_val = df[col].mean()
        std_val = df[col].std()
        df[f"{col}_z"] = (df[col] - mean_val) / std_val if std_val > 0 else df[col]

    # 去趋势（一阶差分）
    df["density_dt"] = df["log_mentions_z"].diff().fillna(0)
    df["volatility_dt"] = df["log_volatility_z"].diff().fillna(0)

    df["t_idx"] = np.arange(len(df))
    return df

# ============================================================
# 第四步：变点检测
# ============================================================

def detect_breakpoint(df):
    """PELT算法检测断点"""
    print("\n" + "=" * 50)
    print("变点检测 (PELT算法)")
    print("=" * 50)

    # 用去趋势后的情绪波动信号做变点检测
    y = df["volatility_dt"].values.reshape(-1, 1)

    algo = rpt.PELT(model="l2").fit(y)
    n = len(y)
    penalty = 2 * np.log(n)
    breakpoints = algo.predict(pen=penalty)

    # 提取第一个有效的断点
    bp_idx = None
    for bp in breakpoints:
        if 20 < bp < n - 20:  # 不要太靠近边缘
            bp_idx = bp
            break

    if bp_idx is None:
        print("  未检测到明确断点，使用中位数分割作为替代。")
        bp_idx = n // 2

    rho_c = df.iloc[bp_idx]["log_mentions"]
    bp_date = df.iloc[bp_idx]["date"]

    print(f"  断点位置: 第 {bp_idx} 天")
    print(f"  断点日期: {bp_date.date()}")
    print(f"  临界密度 (日志): {rho_c:.4f}")
    print(f"  临界密度 (篇/天): {np.expm1(rho_c):.0f}")

    return bp_idx, rho_c

# ============================================================
# 第五步：分段回归 + Chow检验
# ============================================================

def run_segmented_regression(df, bp_idx):
    """分段线性回归 + Chow检验"""
    print("\n" + "=" * 50)
    print("分段回归和Chow检验")
    print("=" * 50)

    x = df["log_mentions_z"].values
    y = df["volatility_dt"].values
    n = len(df)

    # 分段回归
    pre_x, pre_y = x[:bp_idx], y[:bp_idx]
    post_x, post_y = x[bp_idx:], y[bp_idx:]

    # 前段回归
    model_pre = OLS(pre_y, add_constant(pre_x)).fit()
    # 后段回归
    model_post = OLS(post_y, add_constant(post_x)).fit()

    # 完整带交互项的模型
    seg = np.zeros(n)
    seg[bp_idx:] = 1
    x_post = np.maximum(0, x - x[min(bp_idx, n-1)])

    X_full = add_constant(np.column_stack([x, seg, x_post]))
    model_full = OLS(y, X_full).fit()

    # Chow检验
    resid_pooled = OLS(y, add_constant(x)).fit().resid
    resid_full = model_full.resid
    n_params = 2
    chow_f = ((resid_pooled.sum() - resid_full.sum()) / n_params) / \
             (resid_full.sum() / (n - 2 * n_params))
    chow_p = 1 - stats.f.cdf(chow_f, n_params, n - 2 * n_params)

    # 输出结果
    print(f"\n  断点前 (n={len(pre_x)}):")
    print(f"    斜率 = {model_pre.params[1]:.4f}, R² = {model_pre.rsquared:.4f}")
    print(f"\n  断点后 (n={len(post_x)}):")
    print(f"    斜率 = {model_post.params[1]:.4f}, R² = {model_post.rsquared:.4f}")
    print(f"\n  Chow检验:")
    print(f"    F统计量 = {chow_f:.4f}")
    print(f"    p值 = {chow_p:.6f}")
    if chow_p < 0.05:
        print(f"    ✅ H2成立：断点前后斜率存在显著差异")
    else:
        print(f"    ❌ H2不成立：未检测到显著斜率变化")

    return model_pre, model_post, model_full, chow_f, chow_p

# ============================================================
# 第六步：绘图
# ============================================================

def make_plots(df, bp_idx, chow_f, chow_p):
    """生成结果图表"""
    bp_date = df.iloc[bp_idx]["date"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Social Media & Teen Mental Health — Information Turbulence Analysis",
                 fontsize=14, fontweight="bold")

    # A：时间序列
    ax = axes[0, 0]
    ax.plot(df["date"], df["mentions"], color="#4472C4", linewidth=0.8)
    ax.axvline(x=bp_date, color="red", linestyle="--", linewidth=2,
               label=f"Critical Point: {bp_date.date()}")
    ax.set_ylabel("Daily Mentions"), ax.set_xlabel("Date")
    ax.set_title("A: Information Density"), ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())

    # B：波动率
    ax = axes[0, 1]
    ax.plot(df["date"], df["mentions_volatility"], color="#ED7D31", linewidth=0.8)
    ax.axvline(x=bp_date, color="red", linestyle="--", linewidth=2)
    ax.set_ylabel("7-day Volatility"), ax.set_xlabel("Date")
    ax.set_title("B: Volatility of Mentions"), ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())

    # C：相图
    ax = axes[1, 0]
    colors = ["#4472C4" if i < bp_idx else "#ED7D31" for i in range(len(df))]
    ax.scatter(df["log_mentions"], df["mentions_volatility"],
               c=colors, alpha=0.4, s=10)
    ax.axvline(x=df.iloc[bp_idx]["log_mentions"], color="red", linestyle="--",
               linewidth=2, label=f"ρc = {df.iloc[bp_idx]['log_mentions']:.2f}")
    ax.set_xlabel("Information Density (log mentions)")
    ax.set_ylabel("Volatility")
    ax.set_title("C: Density–Volatility Phase Diagram")
    ax.legend(fontsize=8)

    # D：去趋势+结果
    ax = axes[1, 1]
    ax.plot(df["date"], df["volatility_dt"], color="#5B9BD5", linewidth=0.6)
    ax.axvline(x=bp_date, color="red", linestyle="--", linewidth=2)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    result = "H₂ Supported ✓" if chow_p < 0.05 else "H₂ Not Supported"
    ax.text(0.05, 0.95, f"Chow F = {chow_f:.2f}\np = {chow_p:.4f}\n{result}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(facecolor="wheat", alpha=0.8))
    ax.set_xlabel("Date"), ax.set_title("D: Detrended Signal + Breakpoint")
    ax.xaxis.set_major_locator(mdates.YearLocator())

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存
    path = "teen_mental_health_v2_analysis.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"\n图表已保存: {path}")
    plt.close()

# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 50)
    print("信息湍流实证分析")
    print("主题: 社交媒体与青少年心理健康")
    print("=" * 50)

    # 获取数据
    data = fetch_gdelt(QUERY, START_DATE, END_DATE)

    if data is None:
        print("\n数据获取失败，尝试备用关键词...")
        print("请修改脚本顶部的 QUERY 变量后重试。")
        return

    # 解析和预处理
    df = parse_data(data)
    df = preprocess(df)

    # 如果数据太稀疏，提前警告
    if df["mentions"].max() < 10:
        print("\n⚠️ 警告: 日提及量最高不到10，数据太稀疏。")
        print("请尝试更宽泛的关键词。")
        return

    # 变点检测
    bp_idx, rho_c = detect_breakpoint(df)

    # 分段回归
    _, _, _, chow_f, chow_p = run_segmented_regression(df, bp_idx)

    # 绘图
    make_plots(df, bp_idx, chow_f, chow_p)

    # 导出数据
    output = {
        "topic": "Social Media & Teen Mental Health",
        "query": QUERY,
        "period": f"{START_DATE[:8]} to {END_DATE[:8]}",
        "total_days": len(df),
        "breakpoint_index": int(bp_idx),
        "breakpoint_date": str(df.iloc[bp_idx]["date"].date()),
        "critical_density_log": float(rho_c),
        "critical_density_mentions": float(np.expm1(rho_c)),
        "chow_f": float(chow_f),
        "chow_p": float(chow_p),
    }
    with open("teen_mental_health_results_v2.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"数据已导出: teen_mental_health_results_v2.json")

    print("\n✅ 分析完成！")


if __name__ == "__main__":
    main()
