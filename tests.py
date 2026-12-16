import numpy as np
from .config import Shi2024Config
from . import formulas as F

# 1. Table III: v = 1 Mb, beta = 300 cycles/bit, f_md = 1 GHz, f_es = 20 GHz, n = 1e-27, p_md = 0.5 W, p_es = 5 W
cfg = Shi2024Config(b_i=30e9, r_backhaul_bps=1e9, K=10, v_i=1e6, kappa_es=1e-27)
bits = 1.5e6
close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))
assert close(F.d_loc(cfg, bits), 0.45)                    # (3) 1.5e6*300/1e9 s
assert close(F.e_loc(cfg, bits), 0.45)                    # (4) 1e-27*(1e9)^3*0.45 J
assert close(F.local_service_bits(cfg), 1e9 * 0.1 / 300)  # (5) f_md*gamma/beta
assert close(F.d_tra(bits, 15e6), 0.1)                    # (7)
assert close(F.e_tra(cfg, bits, 15e6), 0.05)              # (8) 0.5 W * 0.1 s
assert close(F.d_com(cfg, bits, 0.5), 0.045)              # (9) 4.5e8 cycles / 1e10
assert close(F.e_com(cfg, bits), 180.0)                   # (10) 1e-27*(2e10)^2*4.5e8 J
assert close(F.d_mig(cfg), 30.0) and close(F.e_mig(cfg), 150.0)            # (12), (15)
assert close(F.d_rou(cfg, bits), 1.5e-3) and close(F.e_rou(cfg, bits), 7.5e-3)  # (13), (16)
assert close(F.rate(1.0, 5e6, 1.0), 5e6)                  # (1) log2(2) = 1
assert close(F.rate(0.5, 5e6, 1.0), 2.5e6 * np.log2(3))   # (1) SNR/alpha = 2
assert close(F.snr(cfg, 1.0), cfg.p_md / cfg.noise_power) # Sec. III-B at 1 m, |h|^2 = 1
assert close(float(F.q_next(cfg, 0.0, cfg.e_th_slot + 5.0)), 5.0)  # (29)
assert close(float(F.q_next(cfg, 3.0, 0.0)), max(0.0, 3.0 - cfg.e_th_slot))  # (29) Theorem 1 form, drains
assert close(float(F.s_next(cfg, 1e6, 1, 1e6)), 1e6 - 1e9 * 0.1 / 300 - 1e5)  # (5)
print("Formula self-check passed")
from .algorithms import solve_p6_bandwidth_bisection, shannon_rate

cfg = Shi2024Config()
rng = np.random.RandomState(0)
for n in [2, 5, 12, 30]:
    snr, bits = 10 ** rng.uniform(1, 6, n), rng.uniform(5e5, 2e6, n)
    Q, S = rng.uniform(0, 5e3, n), rng.uniform(0, 300, n)
    a = solve_p6_bandwidth_bisection(snr, bits, Q, S, cfg)

    def obj(al):
        r = shannon_rate(al, cfg.W_m, snr)
        return np.sum((Q * cfg.p_md + cfg.V) * bits / r - S * r * cfg.gamma)

    assert abs(a.sum() - 1.0) < 1e-9 and a.min() >= cfg.eps_alpha * 0.99
    for _ in range(200):
        p = np.maximum(cfg.eps_alpha, 0.95 * a + 0.05 * rng.dirichlet(np.ones(n)))
        assert obj(p / p.sum()) >= obj(a) - 1e-6 * abs(obj(a)), n
print("P6 self-check passed")

# JASTO (Algorithm 1): after rounding, each ES takes at most floor(C_max/b_i) new copies + rerouted services (20)
from .environment import MECEnvironment
from .algorithms import solve_jasto_lp_rounding

for b in [20e9, 40e9]:
    cfg = Shi2024Config(M=10, I=40, b_i=b)
    env = MECEnvironment(cfg, seed=3)
    for _ in range(300):  # let the MDs move so migration/rerouting is needed
        env.step_mobility()
    env.S[:] = 5e6
    bits = np.full(cfg.I, 15e6)
    access, varpi, vartheta, has_service, _ = solve_jasto_lp_rounding(
        env, env.sample_snr_matrix(), bits, env.S + bits, np.full((cfg.I, cfg.M), 0.25), rng_seed=1)
    cap = int(cfg.C_max // cfg.b_i)
    rerouted = has_service & (vartheta == 1) & (access != env.m_cached)
    used = np.bincount(access[varpi == 1], minlength=cfg.M) + np.bincount(env.m_cached[rerouted], minlength=cfg.M)
    assert used.max() <= cap, (b, used)
    assert np.all(varpi + vartheta == 1)  # (24)
    print(f"JASTO cache check passed (b_i={b/1e9:.0f} Gb): mig={varpi.sum()}, reroute={rerouted.sum()}, max use={used.max()}/{cap}")

lam = MECEnvironment(Shi2024Config(v_i=1e6), seed=0).sample_slot_workloads_bits() / 1e6  # v_i = 1 Mb
assert lam.min() >= 10 and lam.max() <= 20 and np.all(lam == np.round(lam)), lam
print("Arrival check passed: lambda_i(tau) in [10, 20] tasks per slot")

# Baselines (baselines.py). JMH [7]: Algorithm 2 vs exhaustive search of (P1) on small cases, and (B.9) holds.
import itertools
from .baselines import jmh_assign, jmh_p1_value, jmh_slot_plan, o2tl_frame_plan, o2tl_cpu

rng = np.random.RandomState(1)
ratios = []
for trial in range(20):
    K_u, N = 5, 3
    r = rng.uniform(5e6, 6e7, (K_u, N))
    Fc = np.full((K_u, N), 6.7e7)
    x0 = rng.randint(0, N, K_u)
    cost = np.where(x0[:, None] == np.arange(N), 0.0, rng.uniform(0, 3e7))
    M_cap = np.array([2, 2, 3])
    best = max(jmh_p1_value(np.array(p), r, Fc, 0.1, cost, np.ones(K_u))
               for p in itertools.product(range(N), repeat=K_u) if np.all(np.bincount(p, minlength=N) <= M_cap))
    x = jmh_assign(r, Fc, 0.1, cost, M_cap)
    assert np.all(np.bincount(x, minlength=N) <= M_cap), x
    ratios.append(jmh_p1_value(x, r, Fc, 0.1, cost, np.ones(K_u)) / best)
assert min(ratios) > 0.9, ratios  # [7] Table II: Algorithm 2 matches exhaustive search
print(f"JMH check passed: Algorithm 2 / exhaustive = {np.mean(ratios):.4f} mean, {min(ratios):.4f} worst")

# Both baselines keep the caching rule (20): at most floor(C_max/b_i) new copies per ES, no rerouting.
for plan in (lambda e: jmh_slot_plan(e, e.sample_snr_matrix()),
             lambda e: o2tl_frame_plan(e, e.sample_snr_matrix(), np.full(e.cfg.I, 15e6), e.S + 15e6)):
    cfg = Shi2024Config(M=10, I=40, b_i=40e9)
    env = MECEnvironment(cfg, seed=3)
    for _ in range(300):
        env.step_mobility()
    env.S[:] = 5e6
    access, varpi, vartheta, _, _ = plan(env)
    assert np.bincount(access[varpi == 1], minlength=cfg.M).max() <= cfg.C_max // cfg.b_i
    assert np.all(vartheta == 1 - varpi) and np.all(varpi == (access != env.m_cached))
# O2TL kappa rule: sum rho <= 1 (C.6), each rho >= eps; overloaded, nobody gets more than needed (C.10);
# underloaded, the spare CPU is handed out so the whole ES is used.
cfg = Shi2024Config()
for lo, hi in ((1e7, 2e7), (1e4, 2e4)):
    bits = rng.uniform(lo, hi, 8)
    rho = o2tl_cpu(cfg, bits, np.zeros(8), rng.uniform(0, 1e7, 8), np.full(8, 3e7))
    assert rho.sum() <= 1 + 1e-12 and rho.min() >= cfg.eps_rho
assert abs(rho.sum() - 1.0) < 1e-9
bits = rng.uniform(1e7, 2e7, 8)
rho = o2tl_cpu(cfg, bits, np.zeros(8), rng.uniform(0, 1e7, 8), np.full(8, 3e7))
assert np.all(rho <= bits * cfg.beta_i / (cfg.gamma * cfg.f_es) + cfg.eps_rho + 1e-12)
print("Baseline cache and CPU checks passed")

# Algorithm 2: G summed over K predicted slots; stops on tol, a 2-cycle or the cap, and keeps the lowest-G round.
from .algorithms import plan_large_timescale
cfg = Shi2024Config(num_frames=1)
env = MECEnvironment(cfg, seed=5)
bits = env.sample_slot_workloads_bits()
sol, _, nu, stop, G_hist = plan_large_timescale(
    env, env.sample_snr_matrix(fading=False), bits, (env.S + bits) * cfg.s_scale, np.full((cfg.I, cfg.M), 0.25),
    allow_rerouting=True, equal_bw=False, horizon=cfg.K, max_iter=8, seed=1,
)
assert stop in ("tol", "cycle", "max_iter") and nu == len(G_hist) <= 8
assert (stop == "max_iter") == (nu == 8 and not np.isclose(G_hist[-1], G_hist[-2], rtol=cfg.alt_tol))
print(f"Algorithm 2 check passed: stop={stop} after {nu} rounds")
