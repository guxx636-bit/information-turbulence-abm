"""
有限规模标度 - 调试版
先跑一个N=200，输出每个ρ下的U值，确认模型行为正常
"""

import numpy as np, matplotlib.pyplot as plt, networkx as nx, time
from scipy.optimize import curve_fit
from scipy.stats import truncnorm

np.random.seed(42)

def run(N, rho, gamma=0.5, theta=1.2, alpha=0.1, T=500):
    G = nx.watts_strogatz_graph(N, 6, 0.15)
    neigh = {i: list(G.neighbors(i)) for i in range(N)}
    bw = np.clip(truncnorm.rvs((3-7)/2, (12-7)/2, loc=7, scale=2, size=N), 3, 12)
    bw0 = bw.copy()
    e = np.zeros(N)
    D = np.zeros(N, dtype=int)

    for _ in range(T):
        M = int(rho * N)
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
        recovered = (D == 1) & (e < theta / 2)
        D[recovered] = 0
        bw[recovered] = bw0[recovered]
    return D.mean()

print("=" * 50)
print("调试: N=200, 各ρ下的U值")
print("=" * 50)

rho_list = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
reps = 3  # 快速测试用3次重复

print(f"\n{'ρ':<6} {'U(avg)':<10} {'U(min)':<10} {'U(max)':<10}")
print("-" * 40)

Us = []
for rho in rho_list:
    vals = []
    for rep in range(reps):
        np.random.seed(rep + int(rho * 100))
        u = run(200, rho)
        vals.append(u)
    avg = np.mean(vals)
    Us.append(avg)
    print(f"{rho:<6.1f} {avg:<10.4f} {min(vals):<10.4f} {max(vals):<10.4f}")

# 绘制U(ρ)曲线
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rho_list, Us, "o-", color="#2166AC", linewidth=2, markersize=8)
ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
ax.set_xlabel("Information density ρ")
ax.set_ylabel("Destabilization ratio U")
ax.set_title("N=200: U(ρ) Debug")
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fss_debug.png", dpi=150)
print(f"\n图已保存: fss_debug.png")
print("请把上面的数据发给我，我帮你分析问题出在哪。")
