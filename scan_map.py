"""
ka-S 평면 전체에서 Harris sheet tearing mode의 성장률을 계산한다.
출력 scan_map.json:
  S, kappa, gamma[iS][ik]          성장률 격자
  S_line, g_k05, g_k002            고정 파수(ka = 0.5, 0.02)에서의 S 스캔
  S_max, g_max, k_max              각 S에서 가장 빨리 자라는 모드
"""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from tearing1d import growth_rate, C_FKR

def estimate(S, k):
    dp = 2*(1/k - k)
    return min(C_FKR*S**-0.6*k**0.4*abs(dp)**0.8, S**(-1/3)*k**(2/3))

def curve(S, kappas, N=2000):
    """ka = 0.5 근처에서 시작해 이전 해를 초기값으로 양쪽으로 이어 간다."""
    kappas = np.asarray(kappas); g = np.zeros_like(kappas)
    i0 = int(np.argmin(abs(kappas - 0.5)))
    g[i0] = growth_rate(S, kappas[i0], N=N)
    for rng in (range(i0-1, -1, -1), range(i0+1, len(kappas))):
        prev = i0
        for i in rng:
            guess = g[prev]*estimate(S, kappas[i])/estimate(S, kappas[prev])
            guess = max(guess, 0.6*g[prev]) if abs(i-prev) == 1 else guess
            g[i] = growth_rate(S, kappas[i], N=N, guess=guess)
            prev = i
    return g

kappas = np.unique(np.concatenate([np.logspace(np.log10(0.004), np.log10(0.7), 44), np.linspace(0.7, 0.97, 19)]))
logS = np.arange(2.75, 8.2501, 0.125)
G = np.array([curve(10**ls, kappas) for ls in logS])

S_line = 10**np.arange(3, 8.01, 0.25)
g_k05 = [growth_rate(S, 0.5, N=2000) for S in S_line]
g_k002 = []
prev = None
for S in S_line[::-1]:                       # 큰 S(FKR 쪽)에서 시작해 내려온다
    g = growth_rate(S, 0.02, N=2000, guess=prev)
    g_k002.append(g); prev = g*1.3
g_k002 = g_k002[::-1]

S_max = 10**np.arange(3, 8.01, 0.5); g_max = []; k_max = []
for S in S_max:
    i = int(np.argmin(abs(logS - np.log10(S)))); j = int(np.argmax(G[i]))
    lo, hi = np.log(kappas[max(j-2, 0)]), np.log(kappas[min(j+2, len(kappas)-1)])
    f = lambda lk: -growth_rate(S, np.exp(lk), N=2000, guess=G[i, j])
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    g_max.append(-r.fun); k_max.append(float(np.exp(r.x)))

json.dump(dict(S=(10**logS).tolist(), kappa=kappas.tolist(), gamma=G.tolist(),
               S_line=S_line.tolist(), g_k05=g_k05, g_k002=g_k002,
               S_max=S_max.tolist(), g_max=g_max, k_max=k_max), open("scan_map.json", "w"))
m = S_max >= 1e5
pg = np.polyfit(np.log(S_max[m]), np.log(np.array(g_max)[m]), 1)
pk = np.polyfit(np.log(S_max[m]), np.log(np.array(k_max)[m]), 1)
print("gamma_max ~ %.3f S^%.4f ;  k_max ~ %.3f S^%.4f  (S >= 1e5)" % (np.exp(pg[1]), pg[0], np.exp(pk[1]), pk[0]))
for S, g, k in zip(S_max, g_max, k_max):
    print(f"S={S:8.1e}  gmax={g:.4e}  gmax*S^0.5={g*S**0.5:.4f}  kmax={k:.4f}  kmax*S^0.25={k*S**0.25:.3f}")
