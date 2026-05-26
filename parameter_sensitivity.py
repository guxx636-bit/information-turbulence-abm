"""
参数敏感性分析：检验ρc在θ∈[1.5,2.5]范围内的稳定性
运行: python3 parameter_sensitivity.py
输出: sensitivity_plot.png, 终端各θ下的ρc值
"""

import numpy as np, matplotlib.pyplot as plt, networkx as nx, time, csv
from scipy.optimize import curve_fit
from scipy.stats import truncnorm

np.random.seed(42)

def run(N, rho, theta=2.0, alpha=0.3, gamma=0.3, T=500):
    G = nx.watts_strogatz_graph(N, 6, 0.15)
    neigh = {i: list(G.neighbors(i)) for i in range(N)}
    bw = np.clip(truncnorm.rvs((3-7)/2, (12-7)/2, loc=7, scale=2, size=N), 3, 12)
    bw0 = bw.copy()
    e = np.zeros(N); D = np.zeros(N, dtype=int); rc = np.zeros(N, dtype=int)
    for _ in range(T):
        M = int(rho * N)
        if M == 0: continue
        shocks = np.clip(np.random.normal(0.5, 0.3, M), 0, 1)
        targets = np.random.randint(0, N, M)
        for i in range(N):
            idx = np.where(targets == i)[0][:int(bw[i])]
            if len(idx):
                mult = 1 + (gamma if D[i] else 0)
                e[i] += shocks[idx].sum() * mult
        newD = (e > theta) & (D == 0)
        D[newD] = 1; bw[newD] = bw0[newD] * 0.5
        for i in np.where(D)[0]:
            for j in neigh[i]:
                if e[i] > e[j]: e[j] += gamma * (e[i] - e[j])
        e *= (1 - alpha)
        rc[(D == 1) & (e < theta / 2)] += 1
        D[(D == 1) & (rc >= 3)] = 0
        bw[D == 0] = bw0[D == 0]
        rc[(D == 1) & (e >= theta / 2)] = 0
    return D.mean()

def logistic(rho, mn, mx, k, rc):
    return mn + (mx - mn) / (1 + np.exp(-k * (rho - rc)))

print("=" * 50)
print("参数敏感性分析: ρc vs θ")
print("=" * 50)

theta_values = [1.5, 1.8, 2.0, 2.2, 2.5]
rho_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
reps = 5
N = 200

print(f"\n{'θ':<8} {'ρc':<10} {'k':<10}")
print("-" * 28)

results = []
for theta in theta_values:
    Us = []
    for rho in rho_values:
        vals = [run(N, rho, theta=theta) for _ in range(reps)]
        Us.append(np.mean(vals))
    try:
        popt, _ = curve_fit(logistic, np.array(rho_values), np.array(Us),
                           p0=[0.05, 0.9, 4.0, 0.6],
                           bounds=([0, 0.3, 1, 0.2], [0.3, 1, 15, 1.5]),
                           maxfev=5000)
        rc_val, k_val = popt[3], popt[2]
    except:
        rc_val, k_val = np.nan, np.nan
    results.append((theta, rc_val, k_val))
    print(f"{theta:<8.1f} {rc_val:<10.4f} {k_val:<10.2f}")

if results:
    theta_arr = np.array([r[0] for r in results])
    rc_arr = np.array([r[1] for r in results])
    rc_range = np.nanmax(rc_arr) - np.nanmin(rc_arr)
    valid = rc_arr[~np.isnan(rc_arr)]
    print(f"\nρc范围: {np.nanmin(rc_arr):.4f} – {np.nanmax(rc_arr):.4f}")
    print(f"极差: {rc_range:.4f}")
    if rc_range < 0.1:
        print("✅ ρc对θ不敏感 (极差<0.1)")
    else:
        print("⚠️ ρc对θ敏感 (极差≥0.1)")

    # 绘图
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(theta_arr, rc_arr, "o-", color="#2166AC", lw=2, ms=8)
    ax.axhline(y=np.nanmean(rc_arr), color="gray", ls="--", alpha=0.5,
               label=f"Mean ρc = {np.nanmean(rc_arr):.3f}")
    ax.fill_between(theta_arr,
                    np.nanmean(rc_arr) - 0.05,
                    np.nanmean(rc_arr) + 0.05,
                    alpha=0.15, color="gray", label="±0.05 band")
    ax.set_xlabel("Destabilization threshold θ")
    ax.set_ylabel("Critical density ρc")
    ax.set_title("Parameter Sensitivity: ρc vs θ")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("sensitivity_plot.png", dpi=200)
    print(f"\n图: sensitivity_plot.png")

    with open("sensitivity_results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["theta", "rho_c", "k"])
        for t, rc, k in results:
            w.writerow([t, round(rc, 5) if not np.isnan(rc) else "NaN",
                        round(k, 3) if not np.isnan(k) else "NaN"])
    print("数据: sensitivity_results.csv")

print("\n完成!")
