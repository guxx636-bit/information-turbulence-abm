"""
断点不确定性区间（bootstrap置信区间）
对两个GDELT事件分别计算断点日期的95%置信区间

运行: python3 breakpoint_ci.py
输出: 终端显示置信区间，保存结果到JSON
"""

import requests, json, pandas as pd, numpy as np, ruptures as rpt
from datetime import datetime
import time

url = "https://api.gdeltproject.org/api/v2/doc/doc"

def fetch(query, start, end):
    time.sleep(5)
    params = {"query": query, "mode": "timelinevolraw", "format": "json",
              "STARTDATETIME": start, "ENDDATETIME": end}
    r = requests.get(url, params=params, timeout=90)
    text = r.text
    if "Please limit" in text:
        print("  限速,等30秒...")
        time.sleep(30)
        r = requests.get(url, params=params, timeout=90)
        text = r.text
    data = json.loads(text)
    return data["timeline"][0]["data"]

def compute_ci(items, name, n_bootstrap=500):
    """用移动块bootstrap计算断点日期的置信区间"""
    df = pd.DataFrame([{
        "date": datetime.strptime(i["date"][:8], "%Y%m%d"),
        "mentions": int(i["value"]),
    } for i in items]).sort_values("date").reset_index(drop=True)

    signal = df["mentions"].values

    # 主断点检测
    algo = rpt.Pelt(model="l2").fit(signal.reshape(-1, 1))
    bps = algo.predict(pen=2 * np.log(len(signal)))
    main_bp = None
    for bp in bps:
        if 10 < bp < len(signal) - 10:
            main_bp = bp
            break
    if main_bp is None:
        main_bp = len(signal) // 2

    main_date = df.iloc[main_bp]["date"]

    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(f"  总数据点: {len(signal)}")
    print(f"  主断点: 第{main_bp}天 ({main_date.date()})")

    # Bootstrap置信区间
    print(f"\n  运行bootstrap ({n_bootstrap}次)...")
    try:
        # ruptures的bootstrap方法
        confidence_interval = rpt.bootstraps.confint_bootstrap(
            main_bp,              # 主断点位置
            signal.reshape(-1, 1), # 信号
            n_bootstrap=n_bootstrap,
            model="l2",
            penalty=2 * np.log(len(signal)),
            n_bkps=1               # 假设只有一个断点
        )
        ci_low = int(np.percentile(confidence_interval, 2.5))
        ci_high = int(np.percentile(confidence_interval, 97.5))

        print(f"  断点第{main_bp}天")
        print(f"  95% CI: 第{ci_low}天 — 第{ci_high}天")
        print(f"  区间宽度: {ci_high - ci_low}天")
        print(f"  日期范围: {df.iloc[ci_low]['date'].date()} — {df.iloc[ci_high]['date'].date()}")

        # 评估不确定性级别
        width_ratio = (ci_high - ci_low) / len(signal)
        if width_ratio < 0.05:
            print(f"  不确定性: 低 (区间宽度仅占总周期的{width_ratio*100:.1f}%)")
        elif width_ratio < 0.15:
            print(f"  不确定性: 中 (区间宽度占总周期的{width_ratio*100:.1f}%)")
        else:
            print(f"  不确定性: 高 (区间宽度占总周期的{width_ratio*100:.1f}%)")

        return {
            "name": name,
            "main_breakpoint_day": int(main_bp),
            "main_breakpoint_date": str(main_date.date()),
            "ci_low_day": int(ci_low),
            "ci_low_date": str(df.iloc[ci_low]['date'].date()),
            "ci_high_day": int(ci_high),
            "ci_high_date": str(df.iloc[ci_high]['date'].date()),
            "ci_width_days": int(ci_high - ci_low),
        }

    except AttributeError:
        # 旧版ruptures可能没有confint_bootstrap
        print("  此版本的ruptures不支持confint_bootstrap")
        print("  尝试手动bootstrap...")

        # 手动bootstrap
        bp_samples = []
        for b in range(n_bootstrap):
            # 生成bootstrap样本
            idx = np.random.choice(len(signal), len(signal), replace=True)
            boot_signal = signal[idx].reshape(-1, 1)
            try:
                boot_algo = rpt.Pelt(model="l2").fit(boot_signal)
                boot_bps = boot_algo.predict(pen=2 * np.log(len(boot_signal)))
                boot_bp = boot_bps[0] if boot_bps[0] < len(boot_signal) else len(boot_signal) // 2
                bp_samples.append(int(boot_bp))
            except:
                pass

        if bp_samples:
            ci_low = int(np.percentile(bp_samples, 2.5))
            ci_high = int(np.percentile(bp_samples, 97.5))
            print(f"  手动bootstrap ({len(bp_samples)}有效样本):")
            print(f"  95% CI: 第{ci_low}天 — 第{ci_high}天")

            # 限制度到有效范围
            ci_low = max(0, ci_low)
            ci_high = min(len(df)-1, ci_high)
            return {
                "name": name,
                "main_breakpoint_day": int(main_bp),
                "main_breakpoint_date": str(main_date.date()),
                "ci_low_day": int(ci_low),
                "ci_low_date": str(df.iloc[ci_low]['date'].date()),
                "ci_high_day": int(ci_high),
                "ci_high_date": str(df.iloc[ci_high]['date'].date()),
                "ci_width_days": int(ci_high - ci_low),
            }
        else:
            print("  bootstrap失败")
            return None


# ==============================================
print("=" * 50)
print("断点不确定性区间分析")
print("=" * 50)

# 获取数据
print("\n获取Teen Mental Health数据...")
items1 = fetch("social media youth mental health", "20210101000000", "20241231000000")
res1 = compute_ci(items1, "Teen Mental Health")

print("\n获取ChatGPT数据...")
items2 = fetch("ChatGPT", "20220601000000", "20241231000000")
res2 = compute_ci(items2, "ChatGPT")

# 汇总
print(f"\n{'='*50}")
print("汇总")
print("=" * 50)
for res in [res1, res2]:
    if res:
        print(f"\n{res['name']}:")
        print(f"  断点: {res['main_breakpoint_date']}")
        print(f"  95% CI: {res['ci_low_date']} — {res['ci_high_date']} ({res['ci_width_days']}天)")

# 保存
with open("breakpoint_ci_results.json", "w") as f:
    json.dump({"events": [res1, res2]}, f, indent=2, default=str)
print(f"\n结果已保存: breakpoint_ci_results.json")
print("\n完成!")
