"""
有限规模标度 (Finite-Size Scaling)
纯 Python + NetworkX + NumPy （不需要Mesa）

用法: python3 finite_size_scaling_v2.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import truncnorm
import networkx as nx
import time, csv

np.random.seed(42)

# ==============================================
# 单次仿真运行
# ==============================================

def run_simulation(N, rho, gamma=0.5, theta=1.2, alpha=0.1, T=500):
    """一次完整的ABM仿真，返回最终平均失稳比例 U"""
    # 生成网络
    G = nx.watts_strogatz_graph(N, 6, 0.15)
    neighbors = {i: list(G.neighbors(i)) for i in range(N)}

    # 初始化主体
    bw_base = truncnorm.rvs((3-7)/2, (12-7)/2, loc=7, scale=2, size=N)
    bw_base = np.clip(bw_base, 3, 12)
    bw = bw_base.copy()
    e = np.zeros(N)
    D = np.zeros(N, dtype=int)
    rc = np.zeros(N, dtype=int)

    # 时间循环
    for t in range(T):
        # 生成信息包
        M = int(rho * N)
        shocks = np.clip(np.random.normal(0.5, 0.3, M), 0, 1)
        targets = np.random.randint(0, N, M)

        # 每个主体处理信息
        for i in range(N):
            mask = targets == i
            n_packets = min(mask.sum(), int(bw[i]))
            if n_packets > 0:
                mult = 1 + (gamma if D[i] else 0)
                e[i] += shocks[mask][:n_packets].sum() * mult

        # 失稳判断
        new_D = (e > theta) & (D == 0)
        D[new_D] = 1
        bw[new_D] = bw_base[new_D] * 0.5
        rc[new_D] = 0

        # 传播
        propagating = np.where(D == 1)[0]
        for i in propagating:
            for j in neighbors[i]:
                if e[i] > e[j]:
                    e[j] += gamma * (e[i] - e[j])

        # 衰减
        e *= (1 - alpha)

        # 恢复
        recovered = (D == 1) & (e < theta / 2)
        rc[recovered] += 1
        recovered3 = (D == 1) & (rc >= 3)
        D[recovered3] = 0
        bw[recovered3] = bw_base[recovered3]
        rc[recovered3] = 0
        rc[(D == 1) & ~recovered] = 0

    # 返回最后50步的平均U
    return float(D.mean())


def logistic(rho, U_min, U_max, k, rho_c):
    return U_min + (U_max - U_min) / (1 + np.exp(-k * (rho - rho_c)))


def find_rho_c(N, rho_values, reps=20, T=500):
    """对给定N，跑所有密度水平，拟合逻辑斯蒂曲线"""
    results = []
    total = len(rho_values) * reps
    done = 0

    for rho in rho_values:
        Us = []
        for rep in range(reps):
            seed = rep + int(rho * 100) + N
            np.random.seed(seed)
            U = run_simulation(N, rho, T=T)
            Us.append(U)
            done += 1
            if done % 10 == 0:
                print(f"    [{done}/{total}] done", flush=True)
        results.append(np.mean(Us))

    rho_arr = np.array(rho_values)
    U_arr = np.array(results)

    try:
        popt, _ = curve_fit(logistic, rho_arr, U_arr,
                           p0=[0.05, 0.8, 4.0, 0.8],
                           bounds=([0, 0, 1, 0.2], [0.3, 1, 15, 2]),
                           maxfev=5000)
        return popt[3]
    except:
        mid = (U_arr.min() + U_arr.max()) / 2
        idx = np.argmin(np.abs(U_arr - mid))
        return rho_arr[idx]


# ==============================================
# 主程序
# ==============================================

def main():
    print("=" * 50)
    print("有限规模标度 (Finite-Size Scaling)")
    print("纯Python版 (无Mesa依赖)")
    print("=" * 50)

    N_list = [200, 400, 800, 1600, 3200]
    rho_list = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
    reps = 15
    T = 400

    print(f"\nN值列表: {N_list}")
    print(f"ρ值列表: {rho_list}")
    print(f"每条件重复: {reps}")
    print(f"每步时间: {T}")
    print()

    results = []
    for N in N_list:
        t0 = time.time()
        rho_c = find_rho_c(N, rho_list, reps, T)
        dt = time.time() - t0
        results.append((N, rho_c))
        print(f"  N={N:5d}  ρc={rho_c:.4f}  ({dt:.0f}秒)")
        print()

    # 外推 ρc(N) = ρc(∞) + a/N
    N_arr = np.array([r[0] for r in results])
    rc_arr = np.array([r[1] for r in results])
    inv_N = 1.0 / N_arr

    coeffs = np.polyfit(inv_N, rc_arr, 1)
    rho_c_inf = coeffs[1]
    slope = coeffs[0]

    print(f"\n{'='*50}")
    print(f"外推结果:")
    print(f"  ρc(∞) = {rho_c_inf:.4f}")
    print(f"  a = {slope:.2f}")
    print(f"  ρc(N) = {rho_c_inf:.4f} + {slope:.2f}/N")
    print(f"{'='*50}")

    # 绘图
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(inv_N, rc_arr, color="#2166AC", s=80, zorder=5, label="Simulation")

    inv_fit = np.linspace(0, max(inv_N) * 1.1, 100)
    rc_fit = rho_c_inf + slope * inv_fit
    ax.plot(inv_fit, rc_fit, color="#B2182B", ls="--", lw=1.5,
            label=f"ρc(N) = {rho_c_inf:.3f} + {slope:.1f}/N")

    for i, n in enumerate(N_arr):
        ax.annotate(f"N={n}", (inv_N[i]+0.0001, rc_arr[i]+0.005), fontsize=9)

    ax.axhline(y=rho_c_inf, color="gray", ls=":", alpha=0.5)
    ax.annotate(f"ρc(∞) = {rho_c_inf:.3f}",
                xy=(0, rho_c_inf), xytext=(0.0005, rho_c_inf+0.02),
                fontsize=10, color="#B2182B",
                arrowprops=dict(arrowstyle="->", color="#B2182B"))

    ax.set_xlabel("1/N (inverse system size)")
    ax.set_ylabel("Critical density ρc(N)")
    ax.set_title("Finite-Size Scaling of Critical Density")
    ax.legend()
    ax.set_xlim(-0.0001, max(inv_N)*1.1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fss_plot.png", dpi=300, bbox_inches="tight")
    print(f"\n图已保存: fss_plot.png (300 dpi)")

    with open("fss_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "inv_N", "rho_c"])
        for n, rc in results:
            w.writerow([n, round(1/n, 6), round(rc, 5)])
    print("数据已保存: fss_results.csv")


if __name__ == "__main__":
    main()
