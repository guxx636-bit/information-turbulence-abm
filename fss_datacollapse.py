"""
FSS Data Collapse 分析
在不同N下跑仿真→测量U(ρ,N)→寻找最优标度指数→验证普适类

运行: python3 fss_datacollapse.py
输出: collapse_plot.png (质量评估和最优指数)
"""

import numpy as np, matplotlib.pyplot as plt, networkx as nx, time, csv
from scipy.optimize import minimize
from scipy.stats import truncnorm
from scipy.interpolate import interp1d

np.random.seed(42)

# ==============================================
# 仿真核心 (同之前版本)
# ==============================================

def run(N, rho, theta=2.0, alpha=0.3, gamma=0.3, T=500):
    G = nx.watts_strogatz_graph(N, 6, 0.15)
    neigh = {i: list(G.neighbors(i)) for i in range(N)}
    bw = np.clip(truncnorm.rvs((3-7)/2, (12-7)/2, loc=7, scale=2, size=N), 3, 12)
    bw0 = bw.copy()
    e = np.zeros(N); D = np.zeros(N, dtype=int); rc = np.zeros(N, dtype=int)
    for _ in range(T):
        M = int(rho * N)
        if M > 0:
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


# ==============================================
# 采集 U(ρ,N) 数据
# ==============================================

print("=" * 60)
print("FSS Data Collapse 分析")
print("=" * 60)

# 在临界点附近加密ρ网格
N_list = [200, 400, 800, 1600]
rho_fine = np.linspace(0.3, 0.8, 11)  # 在ρc≈0.5附近加密
reps = 10

# 存储 U(N, ρ)
data = {"N": [], "rho": [], "U": []}

total_runs = len(N_list) * len(rho_fine) * reps
done = 0

print(f"\n采集数据: {total_runs} runs")
print(f"N = {N_list}")
print(f"ρ = [{rho_fine[0]:.1f}, ..., {rho_fine[-1]:.1f}] ({len(rho_fine)} points)")
print()

for N in N_list:
    for rho in rho_fine:
        Us = []
        for rep in range(reps):
            U_val = run(N, rho)
            Us.append(U_val)
            done += 1
            if done % 20 == 0:
                pct = done / total_runs * 100
                print(f"  [{done}/{total_runs}] {pct:.0f}%", end="\r", flush=True)
        data["N"].extend([N] * reps)
        data["rho"].extend([rho] * reps)
        data["U"].extend(Us)

print(f"\n\n数据采集完成。共 {len(data['U'])} 个数据点。")

# ==============================================
# 寻找最优标度指数: ρc, a=1/ν, b=β/ν
# ==============================================

# 对每个N聚合U值
N_arr = np.array(N_list)
rho_unique = np.array(rho_fine)
U_mean = np.zeros((len(N_list), len(rho_fine)))
for i, N in enumerate(N_list):
    for j, rho in enumerate(rho_fine):
        idx = (np.array(data["N"]) == N) & (np.array(data["rho"]) == rho)
        U_mean[i, j] = np.mean(np.array(data["U"])[idx])


def collapse_quality(params):
    """评估data collapse的质量（越小越好）"""
    rho_c, a, b = params  # a = 1/ν, b = β/ν

    all_x = []
    all_y = []

    for i, N in enumerate(N_list):
        x_scaled = (rho_unique - rho_c) * N ** a
        y_scaled = U_mean[i] * N ** b
        all_x.extend(x_scaled)
        all_y.extend(y_scaled)

    all_x = np.array(all_x)
    all_y = np.array(all_y)

    # 按x排序
    order = np.argsort(all_x)
    all_x = all_x[order]
    all_y = all_y[order]

    # 去掉无效值
    valid = np.isfinite(all_x) & np.isfinite(all_y)
    if valid.sum() < 10:
        return 1e10

    all_x = all_x[valid]
    all_y = all_y[valid]

    # 用平滑样条拟合collapse后的曲线
    try:
        from scipy.interpolate import UnivariateSpline
        spline = UnivariateSpline(all_x, all_y, s=len(all_x) * 0.05)
        residuals = np.sum((all_y - spline(all_x)) ** 2) / len(all_x)
        return residuals
    except:
        # 简单方法：相邻点差异平方和
        residuals = np.sum(np.diff(all_y) ** 2) / len(all_y)
        return residuals


print("\n搜索最优标度指数...")
print("参数: ρc, a=1/ν, b=β/ν")

# 网格搜索
best_params = None
best_quality = 1e10

rho_candidates = np.linspace(0.40, 0.60, 11)
a_candidates = [0.5, 0.8, 1.0, 1.2, 1.5]  # 1/ν
b_candidates = [0.05, 0.1, 0.15, 0.2, 0.3]  # β/ν

print(f"\n网格搜索: {len(rho_candidates)}×{len(a_candidates)}×{len(b_candidates)} = {len(rho_candidates)*len(a_candidates)*len(b_candidates)} combos")

count = 0
total = len(rho_candidates) * len(a_candidates) * len(b_candidates)
for rc in rho_candidates:
    for a in a_candidates:
        for b in b_candidates:
            q = collapse_quality([rc, a, b])
            count += 1
            if count % 25 == 0:
                print(f"  [{count}/{total}] best so far: q={best_quality:.6f}", end="\r", flush=True)
            if q < best_quality:
                best_quality = q
                best_params = (rc, a, b)

print(f"\n\n最优标度指数:")
print(f"  ρc = {best_params[0]:.4f}")
print(f"  a (1/ν) = {best_params[1]:.3f}")
print(f"  b (β/ν) = {best_params[2]:.3f}")
print(f"  quality = {best_quality:.6f} (越小越好)")

# ==============================================
# 绘图
# ==============================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左：原始 U(ρ,N)
ax = axes[0]
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(N_list)))
for i, N in enumerate(N_list):
    ax.plot(rho_unique, U_mean[i], "o-", color=colors[i], lw=2, ms=6, label=f"N={N}")
ax.axvline(x=0.5, color="gray", ls="--", alpha=0.5, label="ρc≈0.5")
ax.set_xlabel("ρ (information density)")
ax.set_ylabel("U (destabilization ratio)")
ax.set_title("A: Raw U(ρ) for different N")
ax.legend(); ax.grid(True, alpha=0.3)

# 右：Data collapse
ax = axes[1]
for i, N in enumerate(N_list):
    x_scaled = (rho_unique - best_params[0]) * N ** best_params[1]
    y_scaled = U_mean[i] * N ** best_params[2]
    ax.scatter(x_scaled, y_scaled, c=[colors[i]], s=30, label=f"N={N}")

# 拟合collapse曲线
all_x, all_y = [], []
for i, N in enumerate(N_list):
    all_x.extend((rho_unique - best_params[0]) * N ** best_params[1])
    all_y.extend(U_mean[i] * N ** best_params[2])
all_x = np.array(all_x); all_y = np.array(all_y)
order = np.argsort(all_x)
all_x_sorted = all_x[order]; all_y_sorted = all_y[order]
valid = np.isfinite(all_x_sorted) & np.isfinite(all_y_sorted)
if valid.sum() > 5:
    try:
        from scipy.interpolate import UnivariateSpline
        spline = UnivariateSpline(all_x_sorted[valid], all_y_sorted[valid],
                                  s=len(all_x_sorted[valid])*0.05)
        x_smooth = np.linspace(all_x_sorted[valid].min(), all_x_sorted[valid].max(), 200)
        ax.plot(x_smooth, spline(x_smooth), "k--", lw=1.5, alpha=0.7)
    except:
        pass

ax.set_xlabel("(ρ - ρc) * N^(1/ν)")
ax.set_ylabel("U * N^(β/ν)")
ax.set_title(f"B: Data Collapse\nρc={best_params[0]:.3f}, 1/ν={best_params[1]:.2f}, β/ν={best_params[2]:.2f}")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("collapse_plot.png", dpi=200, bbox_inches="tight")
print(f"\n图: collapse_plot.png")

# 保存数据
with open("collapse_results.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["rho_c", "a_1nu", "b_betanu", "quality"])
    w.writerow([round(best_params[0], 4), round(best_params[1], 3),
                round(best_params[2], 3), round(best_quality, 6)])

print("数据: collapse_results.csv")
print("\n完成!")
