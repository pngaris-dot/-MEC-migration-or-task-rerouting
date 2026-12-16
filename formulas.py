import numpy as np


def snr(cfg, dist, h_sq=1.0):
    """Sec. III-B: SNR = p_i |h|^2 L^-theta / (N0 W_m)."""
    return cfg.p_md * h_sq / ((dist / cfg.ref_dist) ** cfg.theta * cfg.noise_power)


def rate(alpha, W_m, snr_val):
    """(1) r = alpha W_m log2(1 + SNR / alpha)."""
    a = np.maximum(alpha, 1e-6)
    return a * W_m * np.log2(1.0 + snr_val / a)


def d_loc(cfg, bits):
    """(3) D_loc = lambda v beta / f_md."""
    return bits * cfg.beta_i / cfg.f_md


def e_loc(cfg, bits):
    """(4) e_loc = n_md f_md^3 D_loc."""
    return cfg.kappa_md * cfg.f_md ** 3 * d_loc(cfg, bits)


def local_service_bits(cfg):
    """(5) bits served locally per slot: f_md gamma / beta."""
    return cfg.f_md * cfg.gamma / cfg.beta_i


def d_tra(bits, r):
    """(7) D_tra = lambda v / r."""
    return bits / r


def e_tra(cfg, bits, r):
    """(8) e_tra = p_i D_tra."""
    return cfg.p_md * d_tra(bits, r)


def d_com(cfg, bits, rho):
    """(9) D_com = lambda v beta / (rho f_es)."""
    return bits * cfg.beta_i / (rho * cfg.f_es)


def e_com(cfg, bits):
    """(10) e_com = n_es rho f_es^3 D_com = n_es f_es^2 lambda v beta (rho cancels)."""
    return cfg.kappa_es * cfg.f_es ** 2 * bits * cfg.beta_i


def d_mig(cfg):
    """(12) D_mig = b_i / r_{m',m} (once per frame)."""
    return cfg.b_i / cfg.r_backhaul_bps


def d_rou(cfg, bits):
    """(13) D_rou = lambda v / r_{m,m'} (every slot)."""
    return bits / cfg.r_backhaul_bps


def e_mig(cfg):
    """(15) e_mig = p_es D_mig."""
    return cfg.p_es * d_mig(cfg)


def e_rou(cfg, bits):
    """(16) e_rou = p_es D_rou."""
    return cfg.p_es * d_rou(cfg, bits)


def q_next(cfg, Q, e_tol_slot):
    """(29) in the form Theorem 1 (33) needs: Q(tau+1) = [Q(tau) + e_tol(tau) - e_th/K]^+ (printed (29) never drains)."""
    return np.maximum(0.0, Q + cfg.q_weight * (e_tol_slot - cfg.e_th_slot))


def s_next(cfg, S, z, r):
    """(5) without the arrival term: [S - f_md gamma/beta - z r gamma]^+ (arrivals are added per slot)."""
    return np.maximum(0.0, S - local_service_bits(cfg) - z * r * cfg.gamma)
