import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

C_FKR = (2*np.pi*__import__("math").gamma(0.75)/__import__("math").gamma(0.25))**(-0.8)


def grid(L, N, dx_min):
    from scipy.optimize import brentq
    f = lambda al: L*al/(N*np.sinh(al)) - dx_min
    al = brentq(f, 1e-3, 60.0)
    xi = np.linspace(0, 1, N+1)
    return L*np.sinh(al*xi)/np.sinh(al)


def d2_matrix(x, parity):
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
        return D
    else:
        D = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
        return D[1:, 1:]


def growth_rate(S, kappa, N=1500, guess=None, return_vec=False):
    L = max(25.0, 25.0/kappa)
    dprime = 2*(1/kappa - kappa)
    d_fkr = S**-0.4 * kappa**-0.4 * abs(dprime)**0.2
    d_cop = (S*kappa)**(-1/3)
    dx_min = min(d_fkr, d_cop)/40
    x = grid(L, N, dx_min)
    n_psi, n_phi = N, N-1
    D2e = d2_matrix(x, 'even')
    D2o = d2_matrix(x, 'odd')
    T = np.tanh(x[:N]); sech2 = 1 - T**2
    I_psi = sp.identity(n_psi, format='csr')
    I_phi = sp.identity(n_phi, format='csr')
    Lpsi = D2e - kappa**2*I_psi
    A11 = Lpsi/S
    A12 = (-kappa*sp.diags(T)).tocsr()[:, 1:]
    A21 = (sp.diags(kappa*T) @ Lpsi + sp.diags(2*kappa*sech2*T)).tocsr()[1:, :]
    A22 = sp.csr_matrix((n_phi, n_phi))
    A = sp.bmat([[A11, A12], [A21, A22]], format='csc')
    B = sp.bmat([[I_psi, None], [None, D2o - kappa**2*I_phi]], format='csc')
    if guess is None:
        g_fkr = C_FKR*S**-0.6*kappa**0.4*abs(dprime)**0.8
        g_cop = S**(-1/3)*kappa**(2/3)
        guess = min(g_fkr, g_cop)
    sigma = 1.3*guess
    lu = spla.splu((A - sigma*B).tocsc())
    op = spla.LinearOperator(A.shape, matvec=lambda v: lu.solve(B @ v), dtype=float)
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
