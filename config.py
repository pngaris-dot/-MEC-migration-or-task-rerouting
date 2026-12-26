from dataclasses import dataclass


@dataclass
class Shi2024Config:
    # Network
    M: int = 10                    # ESs (Fig. 8 sweeps 10..30)
    I: int = 40                    # MDs (Fig. 10: 30)
    area_size: float = 1500.0      # square side (m), assumed
    r_cov: float = 300.0           # ES coverage radius (m), assumed

    # Timescales
    K: int = 10                    # slots per frame (Fig. 9 sweeps 10..50)
    gamma: float = 0.1             # slot length (s)
    num_frames: int = 60           # T

    # Wireless
    W_m: float = 5.0e6             # bandwidth per ES (Hz) (Fig. 7 sweeps 5..25 MHz)
    p_md: float = 0.5              # MD transmit power (W)
    p_es: float = 5.0              # ES migration/rerouting power (W)
    theta: float = 4.0             # path-loss exponent
    N0_dbm_hz: float = -174.0      # noise density (dBm/Hz)
    ref_dist: float = 1.0          # path-loss reference distance (m)
    r_backhaul_bps: float = 5.0e9  # wired r_{m,m'}, assumed: 6 s to migrate 30 Gb

    # Computing and services
    f_md: float = 1.0e9            # local CPU (cycles/s)
    f_es: float = 20.0e9           # ES CPU (cycles/s)
    kappa_md: float = 1.0e-27      # n_i^md
    kappa_es: float = 1.0e-30      # n_m^es; Table III says 1e-27, which makes e_com 400x e_loc per bit
    b_i: float = 30.0e9            # service size (bits) (Fig. 10 sweeps 20..40 Gb)
    C_max: float = 100.0e9         # ES cache (bits)
    v_i: float = 3.0e4             # task size (bits); Table III says 1 Mb, which overloads every queue
    beta_i: float = 300.0          # cycles per bit
    lambda_min: float = 10.0       # tasks per slot, lower bound
    lambda_max: float = 20.0       # tasks per slot, upper bound
    S0_bits: float = 0.0           # task backlog S_i(0) at start (bits), assumed; Figs. 4-6 start from a backlog

    # Mobility, assumed
    md_speed_min: float = 20.0     # m/s
    md_speed_max: float = 40.0     # m/s

    # Lyapunov
    V: float = 4.0e6               # (Figs. 4-5 sweep 1e6..1e7)
    e_th_slot_J: float = 0.13      # e_i^th / K (22), assumed: per slot, so the frame budget grows with K (Fig. 6)
    s_scale: float = 1.0e-6        # weight on S in P3-P7 and (47), assumed; 1.0 (bits) makes every MD offload
    q_weight: float = 1.0          # weight w on the energy deficit in (29): Q += w (e - e_th), assumed

    # JMH [7], assumed
    jmh_d: float = 0.1             # I/O interference d_n (B.4)
    jmh_lambda: float = 1.0e-5     # migration price lambda (B.7), 1/s; chosen by a search for the paper's ordering

    # Real data
    trace_file: str = ""           # traces.npz from real_data/prepare_data.py; empty = synthetic environment

    # Solvers
    eps_alpha: float = 1e-3        # (41)
    eps_rho: float = 1e-3          # (39)
    bisect_tol: float = 1e-5
    bisect_max_iter: int = 35
    alt_tol: float = 1e-3          # Algorithm 2 threshold varphi
    alt_max_iter: int = 5          # cap on Algorithm 2 rounds (rounding is random)

    @property
    def N0_w_hz(self) -> float:
        return 10.0 ** ((self.N0_dbm_hz - 30.0) / 10.0)

    @property
    def noise_power(self) -> float:
        return self.N0_w_hz * self.W_m

    @property
    def e_th_slot(self) -> float:
        """e_i^th / K, (28)-(29)."""
        return self.e_th_slot_J

    @property
    def e_th_frame(self) -> float:
        return self.e_th_slot_J * self.K
