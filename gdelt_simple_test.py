#!/usr/bin/env python3
"""
GDELT 极简测试脚本
用 gdelt-doc-api 库代替直接HTTP调用，自动处理速率限制
"""

# 第一步：安装库（只需运行一次）
# 打开终端，输入: pip3 install gdelt-doc-api

from gdeltdoc import GdeltDoc, Filters
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime

# 创建查询
f = Filters(
    keyword="social media youth mental health",
    start_date="2021-01-01",
    end_date="2024-12-31"
)

gd = GdeltDoc()

print("正在获取数据（可能需要10-30秒）...")

try:
    # 获取文章数量时间线
    timeline = gd.timeline_search("timelinevolraw", f)
    print(f"成功获取 {len(timeline)} 天数据")
    print(timeline.head())

    # 简单的分析
    timeline.columns = ["date", "mentions"]
    timeline["date"] = pd.to_datetime(timeline["date"])
    timeline = timeline.sort_values("date").reset_index(drop=True)
    timeline["log_mentions"] = np.log1p(timeline["mentions"])
    timeline["volatility"] = timeline["mentions"].rolling(7).std().fillna(0)

    # 找断点（简单方法：最大斜率点）
    timeline["slope"] = timeline["log_mentions"].diff()
    bp_idx = timeline["slope"].abs().idxmax()
    bp_date = timeline.iloc[bp_idx]["date"]

    # 绘图
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(timeline["date"], timeline["mentions"], color="#4472C4")
    ax.axvline(x=bp_date, color="red", linestyle="--",
               label=f"Peak Change: {bp_date.date()}")
    ax.set_ylabel("Daily Mentions")
    ax.set_title("Social Media & Youth Mental Health — GDELT Daily Coverage")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("gdelt_test_result.png", dpi=200)
    plt.show()

    print(f"\n最大变化点日期: {bp_date.date()}")
    print(f"峰值日提及量: {timeline.iloc[bp_idx]['mentions']}")

except Exception as e:
    print(f"错误: {e}")
    print("\n如果安装gdelt-doc-api失败，尝试:")
    print("  pip3 install --user gdelt-doc-api")
