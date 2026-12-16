import numpy as np
from scipy.optimize import linprog
from . import formulas as F


shannon_rate = F.rate  # Eq. (1)


def solve_p6_bandwidth_bisection(
    snr_vec: np.ndarray,
    bits_vec: np.ndarray,
    Q_vec: np.ndarray,
    S_vec: np.ndarray,
    cfg,
) -> np.ndarray:
    """P6 (40)-(44): bandwidth shares of the offloading MDs on one ES, by dual bisection."""
    n = len(snr_vec)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)

    k_ln2 = cfg.W_m / np.log(2.0)
    eps = cfg.eps_alpha  # (41)-(42)
    c_vec = (Q_vec * cfg.p_md + cfg.V) * bits_vec  # Q e_tra + V D_tra = c / r
    d_vec = S_vec * cfg.gamma

    def mu_of(a):
        """(43), decreasing in alpha."""
        x = snr_vec / a
        lg = np.log1p(x)
        r = np.maximum(a * k_ln2 * lg, 1e-3)
        return (c_vec / (r * r) + d_vec) * k_ln2 * (lg - x / (1.0 + x))

    # mu_i tabulated on a log grid and inverted by interpolation (<0.5% error); a nested bisection was ~95% of run time
    grid = np.geomspace(eps, 1.0, 400)
    lgrid = np.log(grid)
    x = snr_vec[:, None] / grid[None, :]
    lg = np.log1p(x)
    r = np.maximum(grid[None, :] * k_ln2 * lg, 1e-3)
    MU = (c_vec[:, None] / (r * r) + d_vec[:, None]) * k_ln2 * (lg - x / (1.0 + x))  # mu_of on the grid
    MU = np.log(np.maximum(MU, 1e-300))  # (n, G), decreasing in alpha
    rows = np.arange(n)

    def alpha_of(mu):
        """(42): alpha_i = max{eps, R_i(mu)}."""
        lm = np.log(max(mu, 1e-300))
        k = np.clip(np.sum(MU > lm, axis=1), 1, len(grid) - 1)  # MU[k-1] > lm >= MU[k]
        m0, m1 = MU[rows, k - 1], MU[rows, k]
        w = np.clip((m0 - lm) / np.maximum(m0 - m1, 1e-300), 0.0, 1.0)
        a = np.exp(lgrid[k - 1] + w * (lgrid[k] - lgrid[k - 1]))
        a = np.where(MU[:, 0] <= lm, eps, a)
        return np.where(MU[:, -1] >= lm, 1.0, a)

    # (44) bracket from mu_i(1) and mu_i(eps): the printed mu_L can miss the root (README)
    mu_L = float(np.min(mu_of(np.ones(n))))
    mu_U = float(np.max(mu_of(np.full(n, eps))))
    alpha = np.full(n, 1.0 / n)
    for _ in range(cfg.bisect_max_iter):
        mu_mid = np.sqrt(mu_L * mu_U) if mu_L > 0 else 0.5 * (mu_L + mu_U)
        alpha = alpha_of(mu_mid)
        s_sum = float(np.sum(alpha))
        if abs(s_sum - 1.0) <= cfg.bisect_tol:
            break
        if s_sum > 1.0:
            mu_L = mu_mid
        else:
            mu_U = mu_mid
    return alpha / np.sum(alpha)  # (38) exactly


def solve_p7_cpu_bisection(
    bits_vec: np.ndarray,
    Q_vec: np.ndarray,
    cfg,
) -> np.ndarray:
    """P7 (45)-(46): CPU shares on one ES; e_com (10) does not depend on rho, so phi_i = V bits beta / (rho^2 f_es)."""
    n = len(bits_vec)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)

    eps = min(cfg.eps_rho, 0.25 / n)
    num = np.maximum(1e-9, cfg.V * bits_vec * cfg.beta_i / cfg.f_es)

    # interior root in closed form; bisection only when the eps bound is active
    sq = np.sqrt(num)
    rho_interior = sq / np.sum(sq)
    if np.all(rho_interior >= eps):
        return rho_interior

    phi_L = float(np.min(num)) * 0.99
    phi_U = float(np.max(num / (eps ** 2))) * 1.01
    if phi_U <= phi_L * (1.0 + 1e-9):
        return np.full(n, 1.0 / n, dtype=float)

    best_rho = np.full(n, 1.0 / n, dtype=float)
    for _ in range(cfg.bisect_max_iter):
        phi_mid = 0.5 * (phi_L + phi_U)
        rho_cand = np.clip(np.sqrt(num / max(phi_mid, 1e-18)), eps, 1.0)
        s_sum = float(np.sum(rho_cand))
        best_rho = rho_cand
        if abs(s_sum - 1.0) <= cfg.bisect_tol:
            break
        if s_sum > 1.0:
            phi_L = phi_mid
        else:
            phi_U = phi_mid

    best_rho = np.maximum(best_rho, eps)
    return best_rho / np.sum(best_rho)


def solve_jasto_lp_rounding(
    env,
    est_snr_mat: np.ndarray,
    est_bits: np.ndarray,
    S_est: np.ndarray,
    alpha_est: np.ndarray,
    allow_rerouting: bool = True,
    horizon: int = None,
    rng_seed: int = None,
):
    """
    Algorithm 1 (JASTO) for P4 on the previous frame's state (Footnote 2).
    LP variables w = x*y (access m, migrate there) and u = x*(1-y) (access m, reroute to m'); constraints (2), (20).
    Randomized rounding; a migration into a full ES falls back to rerouting, keeping (20).
    Returns (access_m, varpi, vartheta, has_service, objective).
    """
    cfg = env.cfg
    I, M = cfg.I, cfg.M
    H = cfg.K if horizon is None else horizon
    m_prev = env.m_cached
    has_copy = m_prev >= 0
    cols = np.arange(M)

    r_est = shannon_rate(alpha_est, cfg.W_m, est_snr_mat)  # (1)
    d_mig, e_mig = F.d_mig(cfg), F.e_mig(cfg)  # (12), (15)
    d_rou, e_rou = F.d_rou(cfg, est_bits), F.e_rou(cfg, est_bits)  # (13), (16), per slot

    same = m_prev[:, None] == cols[None, :]
    benefit = H * S_est[:, None] * r_est * cfg.gamma
    w_cost = np.where(same, 0.0, (env.Q * e_mig + cfg.V * d_mig)[:, None]) - benefit
    u_cost = np.where(same, 0.0, (H * (env.Q * e_rou + cfg.V * d_rou))[:, None]) - benefit
    u_allowed = has_copy[:, None] & (same | allow_rerouting)

    n_vars = 2 * I * M
    c = np.concatenate([w_cost.ravel(), np.where(u_allowed, u_cost, 0.0).ravel()])
    bounds = [(0.0, 1.0)] * (I * M) + [(0.0, 1.0) if a else (0.0, 0.0) for a in u_allowed.ravel()]  # (36)

    A_ub = np.zeros((I + M, n_vars))
    for i in range(I):
        A_ub[i, i * M:(i + 1) * M] = 1.0  # (2)
        A_ub[i, I * M + i * M:I * M + (i + 1) * M] = 1.0
        A_ub[I:I + M, i * M:(i + 1) * M] += np.diag(~same[i])  # (18)
        if has_copy[i]:
            A_ub[I + m_prev[i], I * M + i * M:I * M + (i + 1) * M] += ~same[i]  # (19)
    cap = int(np.floor(cfg.C_max / cfg.b_i + 1e-9))
    b_ub = np.concatenate([np.ones(I), np.full(M, cap)])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        x_lp = np.clip(res.x, 0.0, 1.0)
        w_p = x_lp[:I * M].reshape(I, M)
        u_p = x_lp[I * M:].reshape(I, M)
    else:  # keep every service where it is
        w_p = np.zeros((I, M))
        u_p = (same & has_copy[:, None]).astype(float)

    nearest = env.get_nearest_es()
    rng = np.random.RandomState(rng_seed)
    occ = np.zeros(M, dtype=int)  # C^A + C^B of this frame
    access = np.full(I, -1, dtype=int)
    varpi = np.zeros(I, dtype=int)
    obj = 0.0
    for i in rng.permutation(I):
        mp = int(m_prev[i])
        y_t = float(w_p[i].sum())
        u_t = float(u_p[i].sum())
        if y_t > 1e-9 and rng.rand() < y_t:
            m = int(rng.choice(M, p=w_p[i] / y_t))
            if m == mp:  # stay
                access[i] = m
                obj += w_cost[i, m]
                continue
            if occ[m] < cap:
                occ[m] += 1
                access[i], varpi[i] = m, 1
                obj += w_cost[i, m]
                continue
            if mp < 0:  # no copy and no room
                continue
            if not allow_rerouting:
                m = mp
        elif u_t > 1e-9 and rng.rand() < u_t / max(1.0 - y_t, 1e-12):
            m = int(rng.choice(M, p=u_p[i] / u_t))
        else:
            continue  # no access: local only
        if m != mp:
            if occ[mp] < cap:  # (19)
                occ[mp] += 1
            else:  # m' full: access m' directly
                m = mp
        access[i] = m
        obj += u_cost[i, m]
    has_service = access >= 0
    return np.where(has_service, access, nearest), varpi, 1 - varpi, has_service, obj


def evaluate_small_timescale_slot(
    env,
    access_m: np.ndarray,
    hosted_m: np.ndarray,
    has_service: np.ndarray,
    vartheta: np.ndarray,
    snr_mat: np.ndarray,
    arrived_bits: np.ndarray,
    equal_bw: bool = False,
    S: np.ndarray = None,
    o2tl_cpu: bool = False,
):
    """
    One slot: P6 (alpha), P7 (rho, or the kappa rule of [18] if o2tl_cpu) and offloading z by (47)-(48).
    Returns slot delay, energy, z, effective rate and alpha.
    """
    cfg = env.cfg
    I, M = cfg.I, cfg.M
    S = env.S * cfg.s_scale if S is None else S
    alpha = np.zeros(I, dtype=float)
    rho = np.zeros(I, dtype=float)

    # Algorithm 2 step 8: start from z = 1
    z_cur = has_service.astype(int)

    for m in range(M):
        idx = np.where((access_m == m) & (z_cur == 1))[0]
        if len(idx) > 0:
            alpha[idx] = (np.full(len(idx), 1.0 / len(idx)) if equal_bw else
                          solve_p6_bandwidth_bisection(snr_mat[idx, m], arrived_bits[idx], env.Q[idx], S[idx], cfg))

    for m in range(M):
        idx = np.where((hosted_m == m) & (z_cur == 1))[0]
        if len(idx) > 0 and o2tl_cpu:
            from .baselines import o2tl_cpu as cpu_rule
            r_idx = shannon_rate(np.maximum(alpha[idx], cfg.eps_alpha), cfg.W_m, snr_mat[idx, access_m[idx]])
            rho[idx] = cpu_rule(cfg, arrived_bits[idx], env.Q[idx], S[idx], r_idx)
        elif len(idx) > 0:
            rho[idx] = solve_p7_cpu_bisection(arrived_bits[idx], env.Q[idx], cfg)

    # P5, (47)-(48)
    local_cap = F.local_service_bits(cfg)
    d_loc_arr = F.d_loc(cfg, arrived_bits)
    e_loc_arr = F.e_loc(cfg, arrived_bits)
    p5_local = cfg.V * d_loc_arr + env.Q * e_loc_arr - S * local_cap

    snr_access = snr_mat[np.arange(I), access_m]
    r_all = shannon_rate(np.maximum(alpha, cfg.eps_alpha), cfg.W_m, snr_access)
    d_edge_arr = F.d_tra(arrived_bits, r_all) + F.d_com(cfg, arrived_bits, np.maximum(rho, cfg.eps_rho))
    e_edge_arr = F.e_tra(cfg, arrived_bits, r_all) + F.e_com(cfg, arrived_bits)

    # (13), (16): charged every slot regardless of z, so not part of the z comparison
    is_rerouted = has_service & (vartheta == 1) & (hosted_m != access_m)
    d_rou_arr = np.where(is_rerouted, F.d_rou(cfg, arrived_bits), 0.0)
    e_rou_arr = np.where(is_rerouted, F.e_rou(cfg, arrived_bits), 0.0)

    p5_edge = cfg.V * d_edge_arr + env.Q * e_edge_arr - S * (local_cap + r_all * cfg.gamma)
    z = np.where((z_cur == 1) & (p5_edge <= p5_local), 1, 0)

    alpha = np.where(z == 1, alpha, 0.0)
    d_slot = np.where(z == 1, d_edge_arr, d_loc_arr) + d_rou_arr
    e_slot = np.where(z == 1, e_edge_arr, e_loc_arr) + e_rou_arr
    r_eff = np.where(z == 1, r_all, 0.0)

    return d_slot, e_slot, z, r_eff, alpha


def alpha_estimate(cfg, access_m: np.ndarray, z: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """alpha_{i,m} for JASTO's rates: the P6 share where MD i offloaded, else 1/(n_m + 1)."""
    n_m = np.bincount(access_m[z == 1], minlength=cfg.M)
    est = np.tile(1.0 / (n_m + 1.0), (cfg.I, 1))
    off = np.where(z == 1)[0]
    est[off, access_m[off]] = np.maximum(alpha[off], cfg.eps_alpha)
    return est


def plan_large_timescale(
    env,
    est_snr: np.ndarray,
    est_bits: np.ndarray,
    S_est: np.ndarray,
    alpha_est: np.ndarray,
    allow_rerouting: bool,
    equal_bw: bool,
    horizon: int,
    max_iter: int,
    seed: int,
):
    """
    Algorithm 2 (steps 3-14): alternate JASTO with P6/P7/z on the previous frame's state until the
    P3 objective G changes by at most cfg.alt_tol. Returns (best solution, its alpha_est, iterations, stop reason
    "tol" | "cycle" | "max_iter", G per iteration).
    """
    cfg = env.cfg
    H = horizon
    local_cap = F.local_service_bits(cfg)
    d_mig, e_mig = F.d_mig(cfg), F.e_mig(cfg)
    def evaluate(sol):
        access_m, varpi, vartheta, has_service, _ = sol
        hosted = np.where(varpi == 1, access_m, env.m_cached)
        # P3 summed over the H predicted slots, (26)-(27). Channel and load stay at the frame-start estimates
        # (footnote 2: future slots are unknown online); only S (5) is rolled forward slot by slot.
        G, S_k, first = 0.0, S_est, None
        for _ in range(H):
            d, e, z, r, alpha = evaluate_small_timescale_slot(
                env, access_m, hosted, has_service, vartheta, est_snr, est_bits, equal_bw=equal_bw, S=S_k,
            )
            served = local_cap + z * r * cfg.gamma
            G += float(np.sum(
                env.Q * (e + varpi * e_mig / H - cfg.e_th_slot)
                + S_k * (est_bits - served)
                + cfg.V * (d + varpi * d_mig / H)
            ))
            first = first or (z, alpha)
            S_k = np.maximum(0.0, S_k - served * cfg.s_scale) + est_bits * cfg.s_scale
        return G, alpha_estimate(cfg, access_m, *first)

    def close(a, b):
        return abs(a - b) <= cfg.alt_tol * max(1.0, abs(b))

    G_hist, best, stop = [], None, "max_iter"
    for nu in range(1, max_iter + 1):
        sol = solve_jasto_lp_rounding(
            env, est_snr, est_bits, S_est, alpha_est,
            allow_rerouting=allow_rerouting, horizon=H, rng_seed=seed * 100 + nu,
        )
        G, alpha_est = evaluate(sol)
        G_hist.append(G)
        if best is None or G < best[0]:
            best = (G, sol, alpha_est)
        if nu > 1 and close(G, G_hist[-2]):
            stop = "tol"  # Algorithm 2 step 13: |G^nu - G^(nu-1)| <= varphi
            break
        if nu > 2 and close(G, G_hist[-3]):
            stop = "cycle"  # G alternates between two decisions (alpha_est feedback); README
            break
    # Lowest G seen (P3 is a minimization): in a cycle the last round's solution is arbitrary
    return best[1], best[2], len(G_hist), stop, G_hist


def run_simulation(cfg, algorithm: str = "OASTR", seed: int = 42):
    """
    Simulates OASTR (per-frame Algorithm 2), O2TL [18] (per-frame placement, equal bandwidth, no rerouting) or
    JMH [7] (per-slot placement, P6/P7, no rerouting). Delay/energy: (21), sums of (14)/(17) per frame.
    """
    from .environment import MECEnvironment
    from .baselines import jmh_slot_plan, o2tl_frame_plan

    if algorithm not in ("OASTR", "O2TL", "JMH"):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    env = MECEnvironment(cfg, seed=seed)
    I, M, K = cfg.I, cfg.M, cfg.K
    H = 1 if algorithm == "JMH" else K  # slots one decision covers

    frame_delays, frame_energies, q_hist, s_hist = [], [], [], []
    mig_counts, reroute_counts, offload_ratios, alt_iters = [], [], [], []
    alt_stops = []  # OASTR only: Algorithm 2 stop reason

    # Footnote 2: previous-frame estimates
    est_bits = env.sample_slot_workloads_bits()
    alpha_est = np.full((I, M), min(1.0, M / I))

    for t in range(cfg.num_frames):
        d_tol = np.zeros(I)
        e_tol = np.zeros(I)
        frame_bits = np.zeros(I)
        n_mig = n_rou = n_off = 0
        for tau in range(K):
            if tau == 0 and algorithm != "JMH":
                # Algorithm 2 step 2: mean channel at the frame start, load from the previous frame
                plan_in = (env.sample_snr_matrix(fading=False), est_bits, (env.S + est_bits) * cfg.s_scale)
            env.step_mobility()
            snr_mat = env.sample_snr_matrix()
            arrived_bits = env.sample_slot_workloads_bits()
            env.add_arrivals(arrived_bits)
            frame_bits += arrived_bits
            if algorithm == "JMH":
                plan_in = (env.sample_snr_matrix(fading=False), arrived_bits, env.S * cfg.s_scale)

            if tau == 0 or algorithm == "JMH":
                if algorithm == "OASTR":
                    sol, alpha_est, nu, stop, _ = plan_large_timescale(
                        env, *plan_in, alpha_est, allow_rerouting=True, equal_bw=False,
                        horizon=H, max_iter=cfg.alt_max_iter, seed=seed * 1000 + t * K + tau,
                    )
                    alt_stops.append(stop)
                elif algorithm == "O2TL":
                    sol, nu = o2tl_frame_plan(env, *plan_in), 1
                else:
                    sol, nu = jmh_slot_plan(env, plan_in[0]), 1
                access_m, varpi, vartheta, has_service, _ = sol
                env.apply_migration(varpi, access_m)
                hosted_m = env.m_cached.copy()
                alt_iters.append(nu)
                n_mig += int(np.sum(varpi))
                n_rou += int(np.sum(has_service & (vartheta == 1) & (access_m != hosted_m)))
                # (26)-(27)
                d_mev = varpi * F.d_mig(cfg) / H
                e_mev = varpi * F.e_mig(cfg) / H

            d_slot, e_slot, z, r_eff, _ = evaluate_small_timescale_slot(
                env, access_m, hosted_m, has_service, vartheta, snr_mat, arrived_bits,
                equal_bw=(algorithm == "O2TL"), o2tl_cpu=(algorithm == "O2TL"),
            )
            env.update_queues(e_tol_slot=e_slot + e_mev, z=z, r=r_eff)
            d_tol += d_slot + d_mev
            e_tol += e_slot + e_mev
            n_off += int(np.sum(z))
            q_hist.append(float(np.mean(env.Q)))
            s_hist.append(float(np.mean(env.S)))

        frame_delays.append(float(np.sum(d_tol)))
        frame_energies.append(float(np.sum(e_tol)))
        mig_counts.append(n_mig)
        reroute_counts.append(n_rou)
        offload_ratios.append(n_off / float(K * I))
        est_bits = frame_bits / K

    return {
        "algorithm": algorithm,
        "avg_frame_delay_s": float(np.mean(frame_delays)),  # F, Eq. (21)
        "avg_frame_energy_J": float(np.mean(frame_energies)),
        "frame_delays": np.array(frame_delays),
        "frame_energies": np.array(frame_energies),
        "q_hist": np.array(q_hist),  # mean Q_i over MDs, every slot
        "s_hist": np.array(s_hist),  # mean S_i (bits), every slot
        "avg_migrations_per_frame": float(np.mean(mig_counts)),
        "avg_reroutes_per_frame": float(np.mean(reroute_counts)),
        "avg_offload_ratio": float(np.mean(offload_ratios)),
        "avg_alt_iters": float(np.mean(alt_iters)),
        "alt_stop_counts": {k: alt_stops.count(k) for k in ("tol", "cycle", "max_iter")},
    }
