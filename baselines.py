import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, linear_sum_assignment
from . import formulas as F


# ----------------------------------------------------------------------------------------------- JMH (paper B)

def _jmh_eta(r, Fc, d, y):
    """(B.31) eta_{k,n} = 1/r_{k,n} + (1+d)^(y_n - 1) / f_{k,n}."""
    return 1.0 / r + (1.0 + d) ** (y[None, :] - 1.0) / Fc


def jmh_p1_value(x_idx, r, Fc, d, cost, omega):
    """(B.7) objective of (P1) for an integer assignment x_idx[k] = n, with F from (B.4) and R from (B.6)."""
    N = r.shape[1]
    y = np.bincount(x_idx, minlength=N).astype(float)
    k = np.arange(len(x_idx))
    R = 1.0 / _jmh_eta(r, Fc, d, y)[k, x_idx]
    return float(np.sum(omega * R) - np.sum(cost[k, x_idx]))


def jmh_assign(r, Fc, d, cost, M_cap, omega=None, outer_iters=20, sub_iters=150, rho=0.5, eps_ls=0.1, nu=1.0):
    """Algorithm 2 of [7] for (P1), (B.7)-(B.10). Returns x_idx[k] = assigned n."""
    K, N = r.shape
    omega = np.ones(K) if omega is None else omega
    scale = float(np.median(r))  # keeps the subgradient step O(1)
    r, Fc, cost = r / scale, Fc / scale, cost / scale
    M_cap = np.asarray(M_cap, dtype=float)
    zc = cost.max() - cost  # (B.17) z_{k,n} = Z - lambda sum_j x0 c >= 0
    ln1d = np.log1p(d)

    def solve_p2(a, b):
        """(P2) by the dual (B.23)-(B.30); returns the averaged primal."""
        mu = np.zeros(N)
        x_bar, y_bar, wsum = np.zeros((K, N)), np.zeros(N), 0.0
        gain = a * omega[:, None] + zc
        q = np.sum(a * b / Fc, axis=0) * ln1d  # (B.27)
        for t in range(1, sub_iters + 1):
            x = np.zeros((K, N))
            x[np.arange(K), np.argmax(gain - mu[None, :], axis=1)] = 1.0  # (B.26)
            with np.errstate(divide="ignore", invalid="ignore"):
                y_int = np.minimum(np.log(np.maximum(mu, 1e-300) / q) / ln1d + 1.0, M_cap)
            y = np.where(q > 0, np.where(mu >= q / (1.0 + d), np.maximum(y_int, 0.0), 0.0),
                         np.where(mu > 0, M_cap, 0.0))  # (B.27); q = 0 -> xi_n linear in y_n
            mu = np.maximum(0.0, mu - (1.0 / t) * (y - x.sum(axis=0)))  # (B.28), eps^t = eps/(t+1)
            w = t ** nu
            wsum += w
            x_bar += (w / wsum) * (x - x_bar)  # (B.29)
            y_bar += (w / wsum) * (y - y_bar)  # (B.30)
        return x_bar, y_bar

    # start from x0
    x = np.zeros((K, N))
    x[np.arange(K), np.argmin(cost, axis=1)] = 1.0
    y = np.minimum(x.sum(axis=0), M_cap)
    eta = _jmh_eta(r, Fc, d, y)
    a, b, g = 1.0 / eta, x * omega[:, None] / eta, x * zc

    def psi_norm(a_, b_, g_, eta_, x_):  # (B.32)-(B.34), squared norm used in (B.38)-(B.39)
        return float(np.sum((a_ * eta_ - 1) ** 2 + (b_ * eta_ - x_ * omega[:, None]) ** 2 + (g_ - x_ * zc) ** 2))

    for _ in range(outer_iters):
        x, y = solve_p2(a, b)
        eta = _jmh_eta(r, Fc, d, y)
        base = psi_norm(a, b, g, eta, x)
        if base < 1e-6:  # (B.39)
            break
        ta, tb, tg = 1.0 / eta, x * omega[:, None] / eta, x * zc  # Newton targets (B.35)-(B.37)
        step = 1.0
        for _m in range(30):  # (B.38): smallest m with sufficient decrease
            na, nb, ng = (1 - step) * a + step * ta, (1 - step) * b + step * tb, (1 - step) * g + step * tg
            if psi_norm(na, nb, ng, eta, x) <= (1 - eps_ls * step) * base:
                break
            step *= rho
        a, b, g = na, nb, ng

    # (B.46): integer loads within [0, M_n] summing to K
    y_p = np.minimum(x.sum(axis=0), M_cap)
    y_r = np.floor(y_p + 1e-9).astype(int)
    for n in np.argsort(-(y_p - y_r), kind="stable"):  # largest fractional parts first
        if y_r.sum() >= K:
            break
        if y_r[n] < M_cap[n]:
            y_r[n] += 1
    while y_r.sum() < K:  # y' was clipped by M_n
        room = np.where(y_r < M_cap)[0]
        y_r[room[np.argmax((omega[:, None] / _jmh_eta(r, Fc, d, y_r.astype(float)) - cost)[:, room].sum(0))]] += 1

    # (B.41)-(B.45): Hungarian assignment over y_n seats per BS
    u = omega[:, None] / _jmh_eta(r, Fc, d, y_r.astype(float)) - cost
    seats = np.repeat(np.arange(N), y_r)
    rows, cols = linear_sum_assignment(-u[:, seats])
    x_idx = np.empty(K, dtype=int)
    x_idx[rows] = seats[cols]
    return x_idx


def jmh_slot_plan(env, snr_mat):
    """One JMH decision: r from (1) at alpha = 1, c = jmh_lambda * b_i per move, M_n from (20)."""
    cfg = env.cfg
    I, M = cfg.I, cfg.M
    r = F.rate(1.0, cfg.W_m, snr_mat)
    Fc = np.full((I, M), cfg.f_es / cfg.beta_i)
    cost = np.where(env.m_cached[:, None] == np.arange(M)[None, :], 0.0, cfg.jmh_lambda * cfg.b_i)
    cap = int(np.floor(cfg.C_max / cfg.b_i + 1e-9))
    M_cap = np.bincount(env.m_cached, minlength=M) + cap
    access = jmh_assign(r, Fc, cfg.jmh_d, cost, M_cap)
    # (20): seats freed by services leaving n are not cache, so migrants beyond cap stay where they are
    for n in range(M):
        movers = np.where((access == n) & (env.m_cached != n))[0]
        access[movers[cap:]] = env.m_cached[movers[cap:]]
    varpi = (access != env.m_cached).astype(int)
    return access, varpi, 1 - varpi, np.ones(I, dtype=bool), None


# ---------------------------------------------------------------------------------------------- O2TL (paper C)

def o2tl_edge_value(cfg, Q, S, r, bits):
    """Per-bit kappa coefficient of (C.34) in A's model: S + drift-plus-penalty saved by serving at the edge."""
    d_loc, e_loc = F.d_loc(cfg, 1.0), F.e_loc(cfg, 1.0)
    d_edge = F.d_tra(1.0, r) + F.d_com(cfg, 1.0, 1.0)
    e_edge = F.e_tra(cfg, 1.0, r) + F.e_com(cfg, 1.0)
    return S + cfg.V * (d_loc - d_edge) + Q * (e_loc - e_edge)


def o2tl_frame_plan(env, snr_mat, est_bits, S_est):
    """Per-frame placement of [18]: the x-part of (C.34) under memory (C.2), as a MILP."""
    cfg = env.cfg
    I, M, K = cfg.I, cfg.M, cfg.K
    share = 1.0 / max(1.0, np.ceil(I / M))  # equal bandwidth
    r = F.rate(share, cfg.W_m, snr_mat)
    served = np.minimum(est_bits[:, None], r * cfg.gamma)
    value = o2tl_edge_value(cfg, env.Q[:, None], S_est[:, None], r, est_bits[:, None])
    new = env.m_cached[:, None] != np.arange(M)[None, :]
    gain = K * np.maximum(value, 0.0) * served - np.where(new, env.Q[:, None] * F.e_mig(cfg) + cfg.V * F.d_mig(cfg), 0.0)
    gain = gain / max(1.0, float(np.max(np.abs(gain))))  # scale for the solver

    cap = int(np.floor(cfg.C_max / cfg.b_i + 1e-9))
    one_copy = np.kron(np.eye(I), np.ones(M))  # sum_n x_{i,n} = 1
    memory = np.hstack([np.diag(new[i]) for i in range(I)]).astype(float)  # (C.2): new copies on n <= cap
    res = milp(-gain.ravel(), integrality=np.ones(I * M), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(one_copy, 1, 1), LinearConstraint(memory, 0, cap)])
    access = (np.argmax(res.x.reshape(I, M), axis=1) if res.success else env.m_cached.copy())
    varpi = (access != env.m_cached).astype(int)
    return access, varpi, 1 - varpi, np.ones(I, dtype=bool), None


def o2tl_cpu(cfg, bits, Q, S, r):
    """CPU rho by [18]: (C.34) is linear in kappa, so greedy by coefficient, capped by (C.10) and (C.6)."""
    n = len(bits)
    need = bits * cfg.beta_i / (cfg.gamma * cfg.f_es)
    rho = np.zeros(n)
    left = 1.0 - n * cfg.eps_rho
    for i in np.argsort(-o2tl_edge_value(cfg, Q, S, r, bits), kind="stable"):
        rho[i] = min(need[i], max(left, 0.0))
        left -= rho[i]
    # in A's model idle CPU only adds delay (9), so the CPU left over is shared in proportion to the grants
    if left > 0 and rho.sum() > 0:
        rho += left * rho / rho.sum()
    return rho + cfg.eps_rho
