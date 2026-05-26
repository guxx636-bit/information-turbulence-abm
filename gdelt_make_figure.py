"""
Generate publication-quality Figure 2 and Figure 3 for the paper.

Usage: python3 gdelt_make_figure.py
Output: figure2_timeseries.png, figure3_phasediagram.png (both 300 dpi)
"""

import requests, json, pandas as pd, numpy as np, matplotlib.pyplot as plt, ruptures as rpt
from datetime import datetime
import time

query = "social media mental health youth"
start = "20210101000000"
end = "20241231000000"
url = "https://api.gdeltproject.org/api/v2/doc/doc"

print("Fetching data...")
time.sleep(5)
params = {
    "query": query, "mode": "timelinevolraw", "format": "json",
    "STARTDATETIME": start, "ENDDATETIME": end,
}
r = requests.get(url, params=params, timeout=90)
text = r.text
if "Please limit" in text:
    print("Rate limited, waiting 30s...")
    time.sleep(30)
    r = requests.get(url, params=params, timeout=90)
    text = r.text

data = json.loads(text)
items = data["timeline"][0]["data"]

df = pd.DataFrame([{
    "date": datetime.strptime(i["date"][:8], "%Y%m%d"),
    "mentions": int(i["value"]),
} for i in items]).sort_values("date").reset_index(drop=True)

df["log_mentions"] = np.log1p(df["mentions"])

# PELT breakpoint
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

pre_mean = df.iloc[:bp_idx]["mentions"].mean()
post_mean = df.iloc[bp_idx:]["mentions"].mean()

# ================================================
# Figure 2: Daily Mentions Time Series
# ================================================

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(df["date"], df["mentions"], color="#2166AC", linewidth=0.7, alpha=0.8)
ax.axvline(x=bp_date, color="#B2182B", linestyle="--", linewidth=1.5,
           label=f"PELT breakpoint: {bp_date.strftime('%Y-%m-%d')}")
ax.axhline(y=pre_mean, color="#2166AC", linestyle=":", linewidth=1, alpha=0.5)
ax.axhline(y=post_mean, color="#B2182B", linestyle=":", linewidth=1, alpha=0.5)
ax.text(df["date"].iloc[len(df)//4], pre_mean + 15,
        f"Pre-break mean: {pre_mean:.0f}/day", fontsize=9, color="#2166AC")
ax.text(df["date"].iloc[3*len(df)//4], post_mean + 15,
        f"Post-break mean: {post_mean:.0f}/day", fontsize=9, color="#B2182B")
ax.set_xlabel("Date", fontsize=11)
ax.set_ylabel("Daily news mentions", fontsize=11)
ax.set_title("Figure 2. Daily GDELT News Mentions of Social Media\nand Adolescent Mental Health, 2021–2024",
             fontsize=12, loc="left")
ax.legend(fontsize=9, framealpha=0.9)
for label in ax.get_xticklabels():
    label.set_rotation(45); label.set_ha("right")

plt.tight_layout()
plt.savefig("figure2_timeseries.png", dpi=300, bbox_inches="tight")
print("Saved: figure2_timeseries.png (300 dpi)")

# ================================================
# Figure 3: Density-Volatility Phase Diagram
# ================================================

df["growth_rate"] = df["mentions"].pct_change().abs().fillna(0)

# PELT on bivariate
X_2d = np.column_stack([
    (df["log_mentions"] - df["log_mentions"].mean()) / df["log_mentions"].std(),
    (df["growth_rate"] - df["growth_rate"].mean()) / df["growth_rate"].std(),
])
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

# Colors: pre vs post
colors_c = ["#2166AC" if i < bp2 else "#B2182B" for i in range(len(df))]

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(df["log_mentions"], df["growth_rate"], c=colors_c, alpha=0.35, s=12, edgecolors="none")
ax.axvline(x=rho_c2, color="#B2182B", linestyle="--", linewidth=1.5,
           label=f"Critical density (log) = {rho_c2:.2f}")
ax.set_xlabel("Information density (log mentions)", fontsize=11)
ax.set_ylabel("Coverage volatility (|growth rate|)", fontsize=11)
ax.set_title("Figure 3. Density–Volatility Phase Diagram\n"
             + f"Breakpoint: {bp_date2.strftime('%Y-%m-%d')}",
             fontsize=12, loc="left")
ax.legend(fontsize=9, framealpha=0.9)
plt.tight_layout()
plt.savefig("figure3_phasediagram.png", dpi=300, bbox_inches="tight")
print("Saved: figure3_phasediagram.png (300 dpi)")

print("\nDone. Both figures saved as publication-ready 300 dpi PNGs.")
