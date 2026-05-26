#!/usr/bin/env python3
"""
GDELT Analysis: Social Media & Teen Mental Health (v3)
"""

import requests, pandas as pd, numpy as np, json, time
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import ruptures as rpt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置
# ============================================================
QUERY = 'climate change'
START_DATE = "20210101000000"
END_DATE = "20241231000000"

# ============================================================
# 获取数据（先看原始返回是什么格式）
# ============================================================

def fetch_gdelt(query, start_date, end_date):
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": "timelinevolraw",  # ← 改用这个模式，返回原始文章数
        "format": "json",
        "STARTDATETIME": start_date,
        "ENDDATETIME": end_date,
    }

    print(f"连接 GDELT...")
    print(f"  查询: {query}")
    print(f"  时间: {start_date[:8]} 至 {end_date[:8]}")
    print(f"  模式: timelinevolraw")
    print(f"\n等待20秒避免速率限制...")
    time.sleep(20)

    response = requests.get(url, params=params, timeout=60)
    raw_text = response.text

    # 先看原始返回的前500字符
    print(f"\n原始返回 (前500字符):")
    print(raw_text[:500])
    print("=" * 50)

    # 尝试解析JSON
    try:
        data = response.json()
        print(f"JSON解析成功")
        return data
    except:
        print(f"JSON解析失败，按文本格式处理")
        return raw_text

# ============================================================
# 解析（处理多种可能的返回格式）
# ============================================================

def parse_response(response):
    """尝试多种方式解析GDELT返回数据"""

    # 如果是字符串，先看是不是CSV
    if isinstance(response, str):
        print("\n返回的是纯文本，尝试按行解析...")
        lines = [l.strip() for l in response.split("\n") if l.strip()]
        for i, line in enumerate(lines[:20]):
            print(f"  第{i}行: {line[:200]}")
        return None

    # 如果是JSON，看是不是timeline格式
    if isinstance(response, dict):
        print(f"\nJSON顶层键: {list(response.keys())}")

        # 尝试 timeline 格式
        timeline = response.get("timeline", [])
        if timeline:
            print(f"timeline条目数: {len(timeline)}")
            if len(timeline) > 0:
                print(f"第一条数据样例: {json.dumps(timeline[0], indent=2)[:300]}")

            records = []
            for point in timeline:
                try:
                    # 多种可能的字段名
                    date_val = point.get("date") or point.get("Date") or point.get("datetime")
                    val = point.get("value") or point.get("Value") or point.get("count") or 0
                    records.append({
                        "date": datetime.strptime(str(date_val)[:8], "%Y%m%d"),
                        "mentions": int(val) if val else 0,
                    })
                except:
                    pass

            if records:
                df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
                full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
                df = df.set_index("date").reindex(full_range).reset_index()
                df = df.rename(columns={"index": "date"})
                df["mentions"] = df["mentions"].fillna(0).astype(int)

                print(f"\n解析成功! 共 {len(df)} 天数据")
                print(f"日期范围: {df['date'].min().date()} 至 {df['date'].max().date()}")
                print(f"最大日提及量: {df['mentions'].max()}")

                if df["mentions"].max() > 0:
                    return df

        # 尝试其他可能的格式
        print("timeline格式不匹配，尝试其他字段...")
        for key in response.keys():
            val = response[key]
            if isinstance(val, list) and len(val) > 5:
                print(f"  字段 '{key}' 是列表，长度={len(val)}")
                if len(val) > 0:
                    print(f"  第一条: {str(val[0])[:200]}")

    return None

# ============================================================
# 分析
# ============================================================

def analyze(df):
    """预处理+变点检测+绘图"""
    df["log_mentions"] = np.log1p(df["mentions"])
    df["volatility"] = df["mentions"].rolling(7, min_periods=3).std().fillna(0)
    df["log_vol"] = np.log1p(df["volatility"])

    # 标准化
    for col in ["log_mentions", "log_vol"]:
        m, s = df[col].mean(), df[col].std()
        df[f"{col}_z"] = (df[col] - m) / s if s > 0 else 0

    # 去趋势
    df["dt_density"] = df["log_mentions_z"].diff().fillna(0)
    df["dt_vol"] = df["log_vol_z"].diff().fillna(0)

    # PELT变点检测
    y = df["dt_vol"].values.reshape(-1, 1)
    algo = rpt.PELT(model="l2").fit(y)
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

    print(f"\n{'='*50}")
    print(f"分析结果")
    print(f"{'='*50}")
    print(f"断点位置: 第 {bp_idx} 天")
    print(f"断点日期: {bp_date.date()}")
    print(f"临界密度: {rho_c:.4f} (log), 约 {np.expm1(rho_c):.0f} 篇/天")
    print(f"断点前平均密度: {df.iloc[:bp_idx]['mentions'].mean():.1f} 篇/天")
    print(f"断点后平均密度: {df.iloc[bp_idx:]['mentions'].mean():.1f} 篇/天")

    # 简单图
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    ax = axes[0]
    ax.plot(df["date"], df["mentions"], color="#4472C4", linewidth=0.8)
    ax.axvline(x=bp_date, color="red", linestyle="--",
               label=f"Breakpoint: {bp_date.date()}")
    ax.set_ylabel("Daily Mentions"), ax.set_title("A: Information Density Over Time")
    ax.legend()
    ax.xaxis.set_major_locator(mdates.YearLocator())

    ax = axes[1]
    ax.scatter(df["log_mentions"], df["volatility"],
               c=["#4472C4" if i < bp_idx else "#ED7D31" for i in range(len(df))],
               alpha=0.4, s=10)
    ax.axvline(x=rho_c, color="red", linestyle="--",
               label=f"ρc = {rho_c:.2f}")
    ax.set_xlabel("Log Mentions"), ax.set_ylabel("Volatility (7d)")
    ax.set_title("B: Density–Volatility Phase Diagram")
    ax.legend()

    plt.tight_layout()
    path = "teen_mental_health_v3.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"\n图表保存: {path}")
    plt.close()

    # 保存结果
    output = {
        "query": QUERY,
        "total_days": len(df),
        "breakpoint_date": str(bp_date.date()),
        "critical_density_log": float(rho_c),
        "critical_density_mentions": float(np.expm1(rho_c)),
    }
    with open("teen_mental_health_v3_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"结果保存: teen_mental_health_v3_results.json")

# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 50)
    print("GDELT 数据获取与分析 (v3)")
    print("主题: 社交媒体与青少年心理健康")
    print("=" * 50)

    # 获取数据
    response = fetch_gdelt(QUERY, START_DATE, END_DATE)

    # 解析
    df = parse_response(response)

    if df is None or len(df) == 0:
        print("\n❌ 无法解析数据。")
        print("请尝试以下操作:")
        print("1. 修改 QUERY 变量为更宽泛的关键词")
        print("2. 检查网络连接")
        return

    if df["mentions"].max() < 5:
        print("\n⚠️ 数据太稀疏，日提及量最高不到5。请换关键词。")
        return

    # 分析
    analyze(df)
    print("\n✅ 完成!")


if __name__ == "__main__":
    main()
