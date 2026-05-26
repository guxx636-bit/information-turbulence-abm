"""
有限规模标度 - 校准版
提高阈值θ和衰减率α使ρc回到0.8附近
"""

import numpy as np, matplotlib.pyplot as plt, networkx as nx, time, csv
from scipy.optimize import curve_fit
from scipy.stats import truncnorm

np.random.seed(42)

def run(N, rho, gamma=0.3, theta=2.0, alpha=0.3, T=500):
    """一次仿真，返回最终U"""
    G = nx.watts_strogatz_graph(N, 6, 0.15)
    neigh = {i: list(G.neighbors(i)) for i in range(N)}
    bw = np.clip(truncnorm.rvs((3-7)/2, (12-7)/2, loc=7, scale=2, size=N), 3, 12)
    bw0 = bw.copy()
    e = np.zeros(N)
    D = np.zeros(N, dtype=int)
    rc = np.zeros(N, dtype=int)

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
        D[newD] = 1
        bw[newD] = bw0[newD] * 0.5

        for i in np.where(D)[0]:
            for j in neigh[i]:
                if e[i] > e[j]:
                    e[j] += gamma * (e[i] - e[j])

        e *= (1 - alpha)

        rc[(D == 1) & (e < theta / 2)] += 1
        D[(D == 1) & (rc >= 3)] = 0
        bw[D == 0] = bw0[D == 0]
        rc[(D == 1) & (e >= theta / 2)] = 0

    return D.mean()


def logistic(rho, U_min, U_max, k, rc):
    return U_min + (U_max - U_min) / (1 + np.exp(-k * (rho - rc)))


# ==============================================
# 第一步：先用N=200校准，看U(ρ)形状
# ==============================================

print("=" * 50)
print("第一步: N=200 校准")
print("=" * 50)

rho_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
reps_test = 5

print(f"\n{'ρ':<6} {'U':<10}")
print("-" * 16)
Us = []
for rho in rho_values:
    vals = [run(200, rho) for _ in range(reps_test)]
    avg = np.mean(vals)
    Us.append(avg)
    print(f"{rho:<6.1f} {avg:<.4f}")

# 试试拟合
try:
    popt, _ = curve_fit(logistic, np.array(rho_values), np.array(Us),
                        p0=[0.05, 0.9, 4.0, 0.8],
                        bounds=([0, 0.3, 1, 0.2], [0.3, 1, 15, 2]),
                        maxfev=10000)
    print(f"\n拟合成功: ρc = {popt[3]:.4f}, k = {popt[2]:.2f}")
except Exception as e:
    print(f"\n拟合失败: {e}")
    print("继续执行有限规模标度 (可能结果不准确)")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rho_values, Us, "o-", color="#2166AC", lw=2, ms=8)
# 拟合曲线
rho_smooth = np.linspace(0, 1.6, 100)
try:
    ax.plot(rho_smooth, logistic(rho_smooth, *popt), "--", color="#B2182B", lw=1.5,
            label=f"Fit: ρc={popt[3]:.3f}")
except:
    pass
ax.axhline(y=0.5, color="gray", ls=":")
ax.set_xlabel("ρ"), ax.set_ylabel("U")
ax.set_title("N=200: U(ρ) with Calibrated Parameters")
ax.set_ylim(-0.05, 1.05), ax.legend(), ax.grid(True, alpha=0.3)
plt.savefig("fss_calibration.png", dpi=200)
print(f"图: fss_calibration.png")

# ==============================================
# 第二步：FSS多N跑
# ==============================================

print(f"\n{'='*50}")
print("第二步: 有限规模标度")
print(f"{'='*50}")

N_list = [200, 400, 800, 1600]
all_rho = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
reps = 10
T = 400

results = []
for N in N_list:
    t0 = time.time()
    Us_N = []
    for rho in all_rho:
        vals = [run(N, rho) for _ in range(reps)]
        Us_N.append(np.mean(vals))

    rho_arr = np.array(all_rho)
    U_arr = np.array(Us_N)
    try:
        popt, _ = curve_fit(logistic, rho_arr, U_arr,
                            p0=[0.05, 0.9, 4.0, 0.8],
                            bounds=([0, 0.3, 1, 0.2], [0.3, 1, 15, 2]),
                            maxfev=10000)
        rho_c = popt[3]
    except:
        # 插值中点
        mid = (U_arr.min() + U_arr.max()) / 2
        rho_c = np.interp(mid, U_arr, rho_arr)

    results.append((N, rho_c))
    dt = time.time() - t0
    print(f"  N={N:5d}  ρc={rho_c:.4f}  ({dt:.0f}s)")

# ==============================================
# 外推
# ==============================================

N_arr = np.array([r[0] for r in results])
rc_arr = np.array([r[1] for r in results])
inv_N = 1.0 / N_arr
coeffs = np.polyfit(inv_N, rc_arr, 1)
rho_inf = coeffs[1]
slope = coeffs[0]

print(f"\n{'='*50}")
print(f"外推结果")
print(f"{'='*50}")
print(f"  ρc(∞) = {rho_inf:.4f}")
print(f"  ρc(N) = {rho_inf:.4f} + {slope:.2f}/N")
for N, rc in results:
    print(f"  ρc({N:5d}) = {rc:.4f}")

# FSS图
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(inv_N, rc_arr, color="#2166AC", s=80, zorder=5)
inv_fit = np.linspace(0, max(inv_N)*1.1, 100)
rc_fit = rho_inf + slope * inv_fit
ax.plot(inv_fit, rc_fit, color="#B2182B", ls="--", lw=1.5,
        label=f"ρc(N) = {rho_inf:.3f} + {slope:.1f}/N")
for i, n in enumerate(N_arr):
    ax.annotate(f"N={n}", (inv_N[i]+0.0001, rc_arr[i]+0.005), fontsize=9)
ax.axhline(y=rho_inf, color="gray", ls=":", alpha=0.5)
ax.annotate(f"ρc(∞)={rho_inf:.3f}", xy=(0, rho_inf),
            xytext=(0.0003, rho_inf+0.03), fontsize=10, color="#B2182B",
            arrowprops=dict(arrowstyle="->", color="#B2182B"))
ax.set_xlabel("1/N"), ax.set_ylabel("ρc(N)")
ax.set_title("Finite-Size Scaling of Critical Density")
ax.legend(), ax.grid(True, alpha=0.3)
ax.set_xlim(-0.0001, max(inv_N)*1.1)
plt.tight_layout()
plt.savefig("fss_final.png", dpi=300)
print(f"\n图: fss_final.png (300 dpi)")

with open("fss_results.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["N", "rho_c"])
    for n, rc in results:
        w.writerow([n, round(rc, 5)])
print("数据: fss_results.csv")
print("\n完成!")
