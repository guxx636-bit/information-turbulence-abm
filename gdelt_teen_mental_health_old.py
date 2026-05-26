#!/usr/bin/env python3
"""
GDELT Empirical Analysis: Social Media & Teen Mental Health

Full pipeline:
  1. Fetch data from GDELT 2.0 HTTP API (timelinetone mode)
  2. Preprocess: daily aggregation, log transform, detrend
  3. PELT change-point detection (ruptures)
  4. Segmented regression + Chow test
  5. Visualization

Requirements:
  pip install pandas numpy scipy ruptures statsmodels matplotlib requests --break-system-packages

Usage:
  python gdelt_teen_mental_health.py
"""

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import ruptures as rpt
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

# GDELT query parameters
QUERY = '\"social media\" \"teen mental health\"'
TIMESPAN = "2021-01-01 2024-12-31"
# Alternative tighter queries if the above is too broad:
# QUERY = "\"social media\" \"teen\" \"mental health\""
# QUERY = "\"social media\" (teen OR adolescent) (\"mental health\" OR depression OR suicide)"

# Output
OUTPUT_DIR = "."
FIGURE_PREFIX = "teen_mental_health"

# ============================================================
# STEP 1: FETCH DATA FROM GDELT API
# ============================================================

def fetch_gdelt_timeline(query, timespan, mode="timelinetone"):
    """
    Fetch daily timeline data from GDELT 2.0 HTTP API.

    Parameters
    ----------
    query : str
        Search query (URL-encoded by requests library)
    timespan : str
        Time range, e.g. "2021-01-01 2024-12-31"
    mode : str
        API mode: "timelinetone" returns daily AvgTone + mention count

    Returns
    -------
    dict
        API response in JSON format
    """
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": mode,
        "format": "json",
        "timespan": timespan,
        "maxrecords": 2000,
    }

    print(f"Fetching GDELT data...")
    print(f"  URL: {url}")
    print(f"  Query: '{query}'")
    print(f"  Timespan: {timespan}")

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()

    print(f"  Retrieved {len(data.get('timeline', []))} daily records")
    return data


def parse_timeline(data):
    """
    Parse GDELT timeline JSON into a pandas DataFrame.

    The timeline contains daily data points with:
    - date: YYYYMMDD
    - value: total mentions
    - tone_avg: average tone for the day
    - tone_count: number of articles used for tone calculation
    - tone_std: standard deviation of tone (not in original API;
                 we approximate from available data)

    Note: The GDELT timelinetone mode returns `value` (mention count)
    and `tone_avg`. For emotional volatility we use tone_avg's
    rolling standard deviation as a proxy.
    """
    records = []
    for point in data.get("timeline", []):
        date_str = point.get("date", "")
        record = {
            "date": datetime.strptime(str(date_str), "%Y%m%d"),
            "mentions": point.get("value", 0),
            "tone_avg": point.get("tone_avg", None),
        }
        records.append(record)

    df = pd.DataFrame(records)
    df = df.sort_values("date").reset_index(drop=True)

    # Fill days with no data
    full_date_range = pd.date_range(
        start=df["date"].min(), end=df["date"].max(), freq="D"
    )
    df = df.set_index("date").reindex(full_date_range).reset_index()
    df = df.rename(columns={"index": "date"})
    df["mentions"] = df["mentions"].fillna(0).astype(int)

    print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  Total days: {len(df)}")
    print(f"  Days with mentions > 0: {(df['mentions'] > 0).sum()}")
    print(f"  Daily mention range: {df['mentions'].min()} - {df['mentions'].max()}")

    return df


# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

def preprocess_data(df):
    """
    Preprocess the raw GDELT timeline for change-point analysis.

    Steps:
    1. Log-transform mentions (information density proxy)
    2. Compute emotional volatility (7-day rolling std of tone_avg)
    3. Standardize both series
    4. Detrend via first-order differencing

    Returns
    -------
    pd.DataFrame
        Preprocessed data
    """
    df = df.copy()

    # --- Information density ---
    df["log_mentions"] = np.log1p(df["mentions"])

    # --- Emotional volatility ---
    # Use 7-day rolling standard deviation of AvgTone as volatility proxy
    df["tone_avg_smooth"] = df["tone_avg"].fillna(0)  # fill NaN with 0
    df["emotion_volatility"] = (
        df["tone_avg_smooth"].rolling(window=7, min_periods=3).std()
    )
    df["emotion_volatility"] = df["emotion_volatility"].fillna(
        df["emotion_volatility"].median()
    )

    # --- Standardize ---
    df["log_mentions_z"] = (
        (df["log_mentions"] - df["log_mentions"].mean()) /
        df["log_mentions"].std()
    )
    df["volatility_z"] = (
        (df["emotion_volatility"] - df["emotion_volatility"].mean()) /
        df["emotion_volatility"].std()
    )

    # --- Detrend ---
    df["log_mentions_dt"] = df["log_mentions_z"].diff().fillna(0)
    df["volatility_dt"] = df["volatility_z"].diff().fillna(0)

    # --- Add time index for regression ---
    df["t_idx"] = np.arange(len(df))

    print("\nPreprocessing complete:")
    print(f"  Mean daily mentions: {df['mentions'].mean():.1f}")
    print(f"  Mean log mentions: {df['log_mentions'].mean():.3f}")
    print(f"  Mean emotional volatility: {df['emotion_volatility'].mean():.4f}")

    return df


# ============================================================
# STEP 3: CHANGE-POINT DETECTION (PELT)
# ============================================================

def detect_change_point(df):
    """
    Detect the critical density breakpoint using PELT algorithm.

    Tests the relationship between information density (detrended
    log mentions) and emotional volatility (detrended).

    Returns
    -------
    int
        Index position of the breakpoint
    float
        The critical density value (ρc_obs) in log scale
    """
    print("\n" + "=" * 60)
    print("CHANGE-POINT DETECTION (PELT)")
    print("=" * 60)

    # Prepare signal: use detrended volatility as the signal
    y = df["volatility_dt"].values.reshape(-1, 1)

    # PELT algorithm
    algo = rpt.PELT(model="l2").fit(y)
    n = len(y)
    penalty = 2 * np.log(n)  # BIC penalty

    breakpoints = algo.predict(pen=penalty)

    if len(breakpoints) > 1:
        # First breakpoint (PELT returns cumulative breakpoints)
        bp_idx = breakpoints[0]
    elif len(breakpoints) == 1 and breakpoints[0] < n:
        bp_idx = breakpoints[0]
    else:
        print("  No breakpoint detected with PELT. Trying lower penalty...")
        # Fallback: use penalty = n / 10
        breakpoints = algo.predict(pen=n / 10)
        valid_bps = [bp for bp in breakpoints if bp > 10 and bp < n - 10]
        if valid_bps:
            bp_idx = valid_bps[0]
        else:
            print("  WARNING: No valid breakpoint found.")
            return None, None

    # Ensure breakpoint is not too close to edges
    if bp_idx < 10 or bp_idx > n - 10:
        print(f"  Breakpoint at index {bp_idx} too close to edge; adjusting...")
        bp_idx = max(10, min(bp_idx, n - 10))

    rho_c = float(df.iloc[bp_idx]["log_mentions"])
    bp_date = df.iloc[bp_idx]["date"]

    print(f"  Breakpoint index: {bp_idx}")
    print(f"  Breakpoint date: {bp_date.date()}")
    print(f"  Critical density (ρc_obs, log): {rho_c:.4f}")
    print(f"  Critical density (mentions/day): {np.expm1(rho_c):.1f}")

    return bp_idx, rho_c


# ============================================================
# STEP 4: SEGMENTED REGRESSION + CHOW TEST
# ============================================================

def segmented_regression(df, bp_idx):
    """
    Fit segmented (piecewise) linear regression and perform Chow test.

    Model:
        volatility = β₀ + β₁·density + β₂·(density - ρc)·I(density > ρc)

    H₂ (supported): β₂ > 0 (post-break slope steeper than pre-break)
    """
    print("\n" + "=" * 60)
    print("SEGMENTED REGRESSION & CHOW TEST")
    print("=" * 60)

    n = len(df)
    x = df["log_mentions_z"].values
    y = df["volatility_z"].values

    # Create piecewise variables
    x1 = x[:bp_idx]   # Pre-break
    y1 = y[:bp_idx]
    x2 = x[bp_idx:]   # Post-break
    y2 = y[bp_idx:]

    # --- Pre-break regression ---
    X1 = add_constant(x1)
    model1 = OLS(y1, X1).fit()

    # --- Post-break regression ---
    X2 = add_constant(x2)
    model2 = OLS(y2, X2).fit()

    # --- Full model with interaction ---
    # Encode segment: 0 = pre, 1 = post
    seg = np.zeros(n)
    seg[bp_idx:] = 1
    x_post = np.maximum(0, x - x[bp_idx])  # (density - ρc)+

    X_full = add_constant(
        np.column_stack([x, seg, x_post])
    )
    model_full = OLS(y, X_full).fit()

    # --- Chow test ---
    # H₀: β₁ (slope) does not change at breakpoint
    resid_full = model_full.resid
    resid_pooled = OLS(y, add_constant(x)).fit().resid

    n_params = 2  # intercept + slope
    chow_f = ((resid_pooled.sum() - resid_full.sum()) / n_params) / \
             (resid_full.sum() / (n - 2 * n_params))
    chow_p = 1 - stats.f.cdf(chow_f, n_params, n - 2 * n_params)

    print(f"\n  --- Pre-break segment (n = {len(x1)}) ---")
    print(f"    Slope β₁: {model1.params[1]:.4f} (p = {model1.pvalues[1]:.6f})")
    print(f"    R² = {model1.rsquared:.4f}")

    print(f"\n  --- Post-break segment (n = {len(x2)}) ---")
    print(f"    Slope β₁: {model2.params[1]:.4f} (p = {model2.pvalues[1]:.6f})")
    print(f"    R² = {model2.rsquared:.4f}")

    print(f"\n  --- Complete segmented model ---")
    print(f"    Slope change (β₂): {model_full.params[3]:.4f}")
    print(f"    p-value: {model_full.pvalues[3]:.6f}")

    print(f"\n  --- Chow test ---")
    print(f"    F-statistic: {chow_f:.4f}")
    print(f"    p-value: {chow_p:.6f}")
    print(f"    Result: {'H₂ SUPPORTED' if chow_p < 0.05 else 'H₂ NOT SUPPORTED'}")

    return model1, model2, model_full, chow_f, chow_p


# ============================================================
# STEP 5: VISUALIZATION
# ============================================================

def create_visualizations(df, bp_idx, chow_f, chow_p):
    """Generate publication-quality figures."""

    print("\n" + "=" * 60)
    print("GENERATING FIGURES")
    print("=" * 60)

    bp_date = df.iloc[bp_idx]["date"]
    rho_c = df.iloc[bp_idx]["log_mentions"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Information Turbulence: Social Media & Teen Mental Health",
        fontsize=16, fontweight="bold", y=0.98
    )

    # --- Panel A: Time series of mentions ---
    ax1 = axes[0, 0]
    ax1.plot(df["date"], df["mentions"], color="#4472C4", linewidth=1, alpha=0.7)
    ax1.axvline(x=bp_date, color="red", linestyle="--", linewidth=2,
                label=f"Breakpoint: {bp_date.date()}")
    ax1.set_ylabel("Daily Mentions", fontsize=11)
    ax1.set_xlabel("Date", fontsize=11)
    ax1.set_title("A: Information Density (Media Mentions)", fontsize=12)
    ax1.legend(fontsize=9)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # --- Panel B: Time series of emotional volatility ---
    ax2 = axes[0, 1]
    ax2.plot(df["date"], df["emotion_volatility"], color="#ED7D31",
             linewidth=1, alpha=0.7)
    ax2.axvline(x=bp_date, color="red", linestyle="--", linewidth=2,
                label=f"Breakpoint: {bp_date.date()}")
    ax2.set_ylabel("Emotional Volatility (7d rolling σ)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.set_title("B: Emotional Volatility (AvgTone σ)", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # --- Panel C: Density vs Volatility scatter with breakpoint ---
    ax3 = axes[1, 0]
    colors = ["#4472C4" if i < bp_idx else "#ED7D31"
              for i in range(len(df))]
    ax3.scatter(df["log_mentions"], df["emotion_volatility"],
                c=colors, alpha=0.5, s=15, edgecolors="none")
    ax3.axvline(x=rho_c, color="red", linestyle="--", linewidth=2,
                label=f"ρc = {rho_c:.2f}")

    # Piecewise regression lines
    pre_mask = np.arange(len(df)) < bp_idx
    post_mask = np.arange(len(df)) >= bp_idx

    if pre_mask.sum() > 10:
        z_pre = np.polyfit(df.loc[pre_mask, "log_mentions"],
                           df.loc[pre_mask, "emotion_volatility"], 1)
        x_line = np.linspace(df.loc[pre_mask, "log_mentions"].min(),
                             df.loc[pre_mask, "log_mentions"].max(), 50)
        ax3.plot(x_line, np.polyval(z_pre, x_line),
                 color="#4472C4", linewidth=2, linestyle="-")

    if post_mask.sum() > 10:
        z_post = np.polyfit(df.loc[post_mask, "log_mentions"],
                            df.loc[post_mask, "emotion_volatility"], 1)
        x_line = np.linspace(df.loc[post_mask, "log_mentions"].min(),
                             df.loc[post_mask, "log_mentions"].max(), 50)
        ax3.plot(x_line, np.polyval(z_post, x_line),
                 color="#ED7D31", linewidth=2, linestyle="-")

    ax3.set_xlabel("Information Density (log mentions)", fontsize=11)
    ax3.set_ylabel("Emotional Volatility", fontsize=11)
    ax3.set_title("C: Density–Volatility Phase Diagram", fontsize=12)
    ax3.legend(fontsize=9)

    # --- Panel D: Detrended signal with breakpoint ---
    ax4 = axes[1, 1]
    ax4.plot(df["date"], df["volatility_dt"],
             color="#5B9BD5", linewidth=0.8, alpha=0.6)
    ax4.axvline(x=bp_date, color="red", linestyle="--", linewidth=2)
    ax4.axhline(y=0, color="gray", linewidth=0.5)

    # Annotate results
    chow_text = f"Chow test:\nF = {chow_f:.2f}\np = {chow_p:.4f}"
    result_text = "H₂: Supported ✓" if chow_p < 0.05 else "H₂: Not supported"
    ax4.text(0.05, 0.95, f"{chow_text}\n{result_text}",
             transform=ax4.transAxes, fontsize=10,
             verticalalignment="top",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    ax4.set_xlabel("Date", fontsize=11)
    ax4.set_ylabel("Detrended Volatility", fontsize=11)
    ax4.set_title("D: Detrended Signal + Breakpoint", fontsize=12)
    ax4.xaxis.set_major_locator(mdates.YearLocator())
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save figure
    fig_path = f"{OUTPUT_DIR}/{FIGURE_PREFIX}_analysis.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"  Figure saved: {fig_path}")
    plt.close()

    # --- Supplementary: Detrended scatter ---
    fig2, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["log_mentions_dt"], df["volatility_dt"],
               c=colors, alpha=0.5, s=15, edgecolors="none")
    ax.axvline(x=0, color="gray", linewidth=0.5)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    ax.set_xlabel("Detrended Information Density", fontsize=11)
    ax.set_ylabel("Detrended Emotional Volatility", fontsize=11)
    ax.set_title("Detrended Density–Volatility Relationship", fontsize=12)

    fig2_path = f"{OUTPUT_DIR}/{FIGURE_PREFIX}_detrended_scatter.png"
    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight")
    print(f"  Figure saved: {fig2_path}")
    plt.close()


# ============================================================
# STEP 6: SUMMARY REPORT
# ============================================================

def print_summary(df, bp_idx, rho_c, chow_f, chow_p):
    """Print a formatted summary of findings."""

    bp_date = df.iloc[bp_idx]["date"]

    print("\n" + "=" * 60)
    print("FINDINGS SUMMARY")
    print("=" * 60)

    print(f"""
  Topic: Social Media & Teen Mental Health
  Data period: {df['date'].min().date()} to {df['date'].max().date()}
  Total days: {len(df)}

  ┌─────────────────────────────────────────────────────┐
  │  CRITICAL INFORMATION DENSITY DETECTED              │
  ├─────────────────────────────────────────────────────┤
  │  Breakpoint date:      {str(bp_date.date()):>20s}    │
  │  Critical density:     {rho_c:.4f} (log mentions)       │
  │  Corresponding to:     ~{np.expm1(rho_c):.0f} mentions/day    │
  │                                                      │
  │  Chow test:            F = {chow_f:.2f}              │
  │                        p = {chow_p:.6f}            │
  │  H₂ supported:         {'YES ✓' if chow_p < 0.05 else 'NO'}                 │
  └─────────────────────────────────────────────────────┘

  Interpretation:
  {"Below" if chow_p < 0.05 else "If"} this breakpoint, the relationship between
  information density and emotional volatility changes qualitatively.
  {"Additional news coverage beyond this density threshold is associated with"
    " disproportionately large increases in emotional volatility."
    if chow_p < 0.05 else
    "The relationship appears approximately linear across the observed density range."}
""")


# ============================================================
# DATA EXPORT
# ============================================================

def export_data(df, bp_idx, rho_c):
    """Export results for use in the paper."""

    output = {
        "topic": "Social Media & Teen Mental Health",
        "data_period": f"{df['date'].min().date()} to {df['date'].max().date()}",
        "total_days": len(df),
        "breakpoint_index": int(bp_idx),
        "breakpoint_date": str(df.iloc[bp_idx]["date"].date()),
        "critical_density_log": float(rho_c),
        "critical_density_mentions": float(np.expm1(rho_c)),
        "pre_break_density_mean": float(df.iloc[:bp_idx]["log_mentions"].mean()),
        "post_break_density_mean": float(df.iloc[bp_idx:]["log_mentions"].mean()),
    }

    export_path = f"{OUTPUT_DIR}/{FIGURE_PREFIX}_results.json"
    with open(export_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults exported: {export_path}")

    # Also export preprocessed CSV
    csv_path = f"{OUTPUT_DIR}/{FIGURE_PREFIX}_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"Data exported: {csv_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("INFORMATION TURBULENCE EMPIRICAL ANALYSIS")
    print("Topic: Social Media & Teen Mental Health")
    print("=" * 60)

    # Step 1: Fetch data
    data = fetch_gdelt_timeline(QUERY, TIMESPAN)

    # Step 2: Parse and preprocess
    df = parse_timeline(data)
    df = preprocess_data(df)

    # Step 3: Change-point detection
    bp_idx, rho_c = detect_change_point(df)
    if bp_idx is None:
        print("\nNo breakpoint detected. Try broadening the query or timespan.")
        return

    # Step 4: Segmented regression
    _, _, _, chow_f, chow_p = segmented_regression(df, bp_idx)

    # Step 5: Visualizations
    create_visualizations(df, bp_idx, chow_f, chow_p)

    # Step 6: Summary
    print_summary(df, bp_idx, rho_c, chow_f, chow_p)

    # Step 7: Export
    export_data(df, bp_idx, rho_c)

    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    main()
