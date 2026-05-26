"""
PELT稳健性检验：3种惩罚参数下的断点位置稳定性
运行: python3 pelt_robustness.py
输出: 两个事件的断点在不同pen下的变化
"""

import requests, json, pandas as pd, numpy as np, ruptures as rpt
from datetime import datetime
import time


def analyze(query, start, end, name):
    time.sleep(8)
    params = {
        "query": query, "mode": "timelinevolraw", "format": "json",
        "STARTDATETIME": start, "ENDDATETIME": end,
    }
    r = requests.get(url, params=params, timeout=90)
    text = r.text
    if "Please limit" in text:
        time.sleep(30)
        r = requests.get(url, params=params, timeout=90)
        text = r.text

    items = json.loads(text)["timeline"][0]["data"]
    df = pd.DataFrame([{
        "date": datetime.strptime(i["date"][:8], "%Y%m%d"),
        "mentions": int(i["value"]),
    } for i in items]).sort_values("date").reset_index(drop=True)

    df["log_mentions"] = np.log1p(df["mentions"])

    print(f"\n{'='*50}")
    print(f"{name} (共{len(df)}天)")
    print(f"{'='*50}")

    results = []
    y = df["log_mentions"].values.reshape(-1, 1)

    # 3种惩罚参数
    for pen_factor in [1, 2, 3]:
        pen = pen_factor * np.log(len(df))
        bps = rpt.Pelt(model="l2").fit(y).predict(pen=pen)

        # 找到第一个有效的断点
        bp = None
        for b in bps:
            if 10 < b < len(df) - 10:
                bp = b
                break
        if bp is None:
            bp = len(df) // 2

        bp_date = df.iloc[bp]["date"]
        rho_c = df.iloc[bp]["log_mentions"]

        pre_mean = df.iloc[:bp]["mentions"].mean()
        post_mean = df.iloc[bp:]["mentions"].mean()

        print(f"\n  pen = {pen_factor} x log(n):")
        print(f"    惩罚值: {pen:.2f}")
        print(f"    断点位置: 第{bp}天")
        print(f"    断点日期: {bp_date.date()}")
        print(f"    临界密度: {rho_c:.4f} (log), {np.expm1(rho_c):.0f}篇/天")
        print(f"    前均值: {pre_mean:.1f}, 后均值: {post_mean:.1f}")

        results.append({
            "pen_factor": pen_factor,
            "penalty": round(pen, 2),
            "breakpoint_idx": int(bp),
            "breakpoint_date": str(bp_date.date()),
            "rho_c": round(rho_c, 4),
            "pre_mean": round(pre_mean, 1),
            "post_mean": round(post_mean, 1),
        })

    # 稳定性判断
    bp_dates = [r["breakpoint_date"] for r in results]
    rho_vals = [r["rho_c"] for r in results]

    if len(set(bp_dates)) == 1:
        print(f"\n  ✅ 断点日期完全一致: {bp_dates[0]}")
    else:
        print(f"\n  ⚠️ 断点有变化: {', '.join(bp_dates)}")

    rho_range = max(rho_vals) - min(rho_vals)
    print(f"  ρc变化范围: {rho_range:.4f}")
    if rho_range < 0.5:
        print(f"  ✅ ρc稳定 (极差<0.5)")
    else:
        print(f"  ⚠️ ρc波动较大 (极差≥0.5)")

    return results


url = "https://api.gdeltproject.org/api/v2/doc/doc"

print("=" * 50)
print("PELT稳健性检验")
print("3种惩罚参数: pen = 1, 2, 3 x log(n)")
print("=" * 50)

r1 = analyze("social media youth mental health", "20210101000000", "20241231000000", "Teen Mental Health")
r2 = analyze("ChatGPT", "20220601000000", "20241231000000", "ChatGPT")

# 汇总表
print(f"\n{'='*50}")
print("汇总")
print("=" * 50)

for name, results in [("Teen Mental Health", r1), ("ChatGPT", r2)]:
    print(f"\n{name}:")
    print(f"  {'pen':<12} {'断点日期':<15} {'ρc':<10} {'前均值':<10} {'后均值':<10}")
    print(f"  {'-'*55}")
    for r in results:
        print(f"  {r['pen_factor']}*log(n):{r['breakpoint_date']:<15} {r['rho_c']:<10} {r['pre_mean']:<10} {r['post_mean']:<10}")

print(f"\n完成!")
