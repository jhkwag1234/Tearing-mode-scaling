"""
Harris sheet 선형 tearing mode의 1차원 고유값 계산 (졸업논문 식 (4.14) 재구현).

무차원화: x -> a, t -> tau_A, B -> B0,  phi1 = -i*phihat
    gamma * psi                  = -kappa*tanh(x)*phihat + (1/S)*(psi'' - kappa^2 psi)
    gamma * (phihat'' - k^2 phihat) =  kappa*tanh(x)*(psi'' - kappa^2 psi) + 2*kappa*sech^2(x)*tanh(x)*psi
경계 조건(tearing parity): psi'(0) = 0, phihat(0) = 0, psi(L) = phihat(L) = 0
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

C_FKR = (2*np.pi*__import__("math").gamma(0.75)/__import__("math").gamma(0.25))**(-0.8)  # 0.547


def grid(L, N, dx_min):
    """x=0 근처에 몰리는 비균일 격자: x = L*sinh(alpha*xi)/sinh(alpha)."""
    # alpha를 dx_min에 맞춰 정한다
    from scipy.optimize import brentq
    f = lambda al: L*al/(N*np.sinh(al)) - dx_min
    al = brentq(f, 1e-3, 60.0)
    xi = np.linspace(0, 1, N+1)
    return L*np.sinh(al*xi)/np.sinh(al)


def d2_matrix(x, parity):
    """노드 0..N-1에 대한 2계 미분 행렬(비균일 3점 차분, 2차 정확도).
    x[N]에서 값 0(Dirichlet). parity='even'이면 f'(0)=0, 'odd'이면 f(0)=0 (노드 0 제거)."""
    N = len(x) - 1
    rows, cols, vals = [], [], []
    for j in range(1, N):
        hm, hp = x[j]-x[j-1], x[j+1]-x[j]
        cm, c0, cp = 2/(hm*(hm+hp)), -2/(hm*hp), 2/(hp*(hm+hp))
        rows += [j, j]; cols += [j-1, j]; vals += [cm, c0]
        if j+1 < N:
            rows.append(j); cols.append(j+1); vals.append(cp)
    if parity == 'even':
        h = x[1]-x[0]
        rows += [0, 0]; cols += [0, 1]; vals += [-2/h**2, 2/h**2]
        D = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
        return D                      # 노드 0..N-1
    else:
        D = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
        return D[1:, 1:]              # 노드 1..N-1


def growth_rate(S, kappa, N=1500, guess=None, return_vec=False):
    L = max(25.0, 25.0/kappa)
    # 내부층 두께 추정(상수-psi와 큰-Delta' 중 작은 쪽)보다 충분히 작은 최소 격자
    dprime = 2*(1/kappa - kappa)
    d_fkr = S**-0.4 * kappa**-0.4 * abs(dprime)**0.2
    d_cop = (S*kappa)**(-1/3)
    dx_min = min(d_fkr, d_cop)/40
    x = grid(L, N, dx_min)
    n_psi, n_phi = N, N-1
    D2e = d2_matrix(x, 'even')          # psi: 노드 0..N-1
    D2o = d2_matrix(x, 'odd')           # phihat: 노드 1..N-1
    T = np.tanh(x[:N]); sech2 = 1 - T**2
    I_psi = sp.identity(n_psi, format='csr')
    I_phi = sp.identity(n_phi, format='csr')
    Lpsi = D2e - kappa**2*I_psi
    # 블록 구성
    A11 = Lpsi/S
    A12 = (-kappa*sp.diags(T)).tocsr()[:, 1:]                         # psi 식에서 phihat(노드 1..N-1)
    A21 = (sp.diags(kappa*T) @ Lpsi + sp.diags(2*kappa*sech2*T)).tocsr()[1:, :]   # 와도 식은 노드 1..N-1
    A22 = sp.csr_matrix((n_phi, n_phi))
    A = sp.bmat([[A11, A12], [A21, A22]], format='csc')
    B = sp.bmat([[I_psi, None], [None, D2o - kappa**2*I_phi]], format='csc')
    if guess is None:
        g_fkr = C_FKR*S**-0.6*kappa**0.4*abs(dprime)**0.8
        g_cop = S**(-1/3)*kappa**(2/3)
        guess = min(g_fkr, g_cop)
    # scipy의 eigs(M=...)는 M이 대칭 양의 준정부호일 때만 쓸 수 있으므로,
    # shift-invert를 직접 구성한다: (A - sigma*B)^(-1) B v = theta v,  gamma = sigma + 1/theta
    sigma = 1.3*guess
    lu = spla.splu((A - sigma*B).tocsc())
    op = spla.LinearOperator(A.shape, matvec=lambda v: lu.solve(B @ v), dtype=float)
    # tearing mode는 유일한 양의 실수 고유값이고, 나머지는 0 이하에 몰려 있다.
    # sigma를 예상 성장률 바로 위에 두면 |theta| = 1/|gamma - sigma|가 가장 큰 것이 tearing mode이다.
    theta = spla.eigs(op, k=1, which='LM', return_eigenvectors=False, tol=1e-10, ncv=24, maxiter=5000)
    w = sigma + 1/theta
    assert abs(w[0].imag) < 1e-8*abs(w[0].real) and w[0].real > 0, w
    g = w[0].real
    if return_vec:
        return g, x
    return g


if __name__ == "__main__":
    k = 0.5
    print("C_FKR =", C_FKR)
    Ss = 10.0**np.arange(3, 8.5, 0.5)
    gs = []
    for S in Ss:
        g = growth_rate(S, k)
        fkr = C_FKR*S**-0.6*k**0.4*(2*(1/k-k))**0.8
        gs.append(g)
        print(f"S={S:9.3g}  gamma={g:.5e}  FKR={fkr:.5e}  ratio={g/fkr:.4f}")
    gs = np.array(gs)
    m = Ss >= 1e6
    print("slope (S>=1e6):", np.polyfit(np.log(Ss[m]), np.log(gs[m]), 1)[0])
    for N in (1500, 3000, 6000):
        print("N", N, growth_rate(1e6, k, N=N))
