import requests
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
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
    print("触发速率限制，等待30秒后重试...")
    time.sleep(30)
    r = requests.get(url, params=params, timeout=60)
    text = r.text

print("服务器返回:", text[:200])

try:
    data = r.json()
    timeline = data.get("timeline", [])
    print(f"共 {len(timeline)} 天数据")

    records = []
    for item in timeline:
        d = datetime.strptime(str(item["date"]), "%Y%m%d")
        v = int(item.get("value", 0))
        records.append({"date": d, "mentions": v})

    df = pd.DataFrame(records)
    df = df.sort_values("date")

    df["log_m"] = np.log1p(df["mentions"])
    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["mentions"])
    plt.title("Social Media & Youth Mental Health - Daily Mentions")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("gdelt_result.png", dpi=200)
    print("图片已保存: gdelt_result.png")
    print(f"日期范围: {df['date'].min().date()} 至 {df['date'].max().date()}")
    print(f"最高日提及量: {df['mentions'].max()}")

except Exception as e:
    print(f"解析失败: {e}")
    print("原始返回:", text[:500])
