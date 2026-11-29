"""3x3 PPT Bell violation reference (Pal-Vertesi ansatz, arXiv:1704.08600). Needs numpy, scipy."""
import time
import numpy as np
from scipy.optimize import minimize

I = np.eye(3)
P = lambda v: np.outer(v, v)


def get_measurements(t):
    """Return Alice POVMs ([2, 2, 2]) and Bob POVMs ([3, 2]) for parameters t=(a, b, c)."""
    a, b, c = t
    x = np.array([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)])
    y0, y1 = np.cos(c), np.sin(c)
    A_proj = [P(I[0])] + [
        P(x[0] * I[0] + x[1] * I[1] + x[2] * s * I[2]) for s in (1, -1)
    ]
    B0_proj = [P(-y1 * I[0] + y0 * I[1])] + [
        P((y0 * I[0] + y1 * I[1] + s * I[2]) / np.sqrt(2)) for s in (1, -1)
    ]
    B1_proj = P(I[0])
    A_povms = [[A_i, I - A_i] for A_i in A_proj]
    B_povms = [B0_proj, [B1_proj, I - B1_proj]]
    return A_povms, B_povms


def op(t):
    """Construct the 9x9 Bell operator M from the ansatz measurements."""
    A_povms, B_povms = get_measurements(t)
    k = np.kron
    M = k(A_povms[0][0], B_povms[1][0]) - k(A_povms[0][0], B_povms[0][0])
    for i in (1, 2):
        M = M - k(A_povms[i][0], B_povms[0][i]) - k(A_povms[i][1], B_povms[1][0])
    return M


# log-barrier Newton method for: max tr(M R), R>=0, R^TB>=0, tr R=1
def pt(X):
    return X.reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).reshape(9, 9)


basis = []
for i in range(9):
    for j in range(i, 9):
        E = np.zeros((9, 9))
        E[i, j] = E[j, i] = 1
        basis.append(E)
B = np.array(basis)
tr = np.array([np.trace(e) for e in B])
N = np.linalg.svd(tr[None, :])[2][1:]
D = np.einsum("ki,iab->kab", N, B)
DT = np.array([pt(d) for d in D])


def logdet(X):
    try:
        return 2 * np.log(np.diag(np.linalg.cholesky(X))).sum()
    except np.linalg.LinAlgError:
        return -np.inf


def solve(M):
    R = np.eye(9) / 9
    mu = 1e-3
    while mu > 2e-9:
        F = lambda X: np.sum(M * X) + mu * (logdet(X) + logdet(pt(X)))
        for _ in range(60):
            g = np.einsum("kab,ab->k", D, M)
            H = 0
            for X, Dk in ((R, D), (pt(R), DT)):
                Li = np.linalg.inv(np.linalg.cholesky(X))
                S = (Li @ Dk @ Li.T).reshape(len(Dk), -1)
                g = g + mu * np.einsum("kab,ab->k", Dk, Li.T @ Li)
                H = H + mu * S @ S.T
            step = np.linalg.solve(H + 1e-14 * np.trace(H) / 44 * np.eye(44), g)
            dec = g @ step
            if dec < mu * 1e-3:
                break
            dR = np.einsum("k,kab->ab", step, D)
            t_step = 1.0
            f0 = F(R)
            while t_step > 1e-10 and not F(R + t_step * dR) > f0 + 0.2 * t_step * dec:
                t_step /= 2
            if t_step <= 1e-10:
                break
            R = R + t_step * dR
        mu /= 6
    return R


def find_reference_solution(seed=0, verbose=False):
    """Run the Nelder-Mead reference search and return parameters, state, and POVMs."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    def obj(t):
        M = op(t)
        R = solve((M + M.T) / 2)
        return -float(np.sum(M * R))

    best = None
    candidates = [rng.uniform(0, np.pi, 3) for _ in range(300)]
    for s in sorted(candidates, key=obj)[:6]:
        r = minimize(
            obj,
            s,
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 600},
        )
        if best is None or r.fun < best.fun:
            best = r
            if verbose:
                print(-r.fun, r.x, time.time() - t0, flush=True)

    M = op(best.x)
    R = solve((M + M.T) / 2)
    A_povms, B_povms = get_measurements(best.x)
    return {
        "t": best.x,
        "violation": float(np.sum(M * R)),
        "rho": R,
        "A_povms": A_povms,
        "B_povms": B_povms,
        "elapsed": time.time() - t0,
    }


if __name__ == "__main__":
    res = find_reference_solution(seed=0, verbose=True)
    R = res["rho"]
    print(
        "final",
        res["violation"],
        np.linalg.eigvalsh(R).min(),
        np.linalg.eigvalsh(pt(R)).min(),
        res["elapsed"],
    )