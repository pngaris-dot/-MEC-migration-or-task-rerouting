import numpy as np
from . import formulas as F


class MECEnvironment:
    def __init__(self, cfg, seed: int = 42):
        self.cfg = cfg
        self.rng = np.random.RandomState(seed)

        grid_dim = int(np.ceil(np.sqrt(cfg.M)))
        margin = cfg.area_size * 0.08
        xs = np.linspace(margin, cfg.area_size - margin, grid_dim)
        ys = np.linspace(margin, cfg.area_size - margin, grid_dim)
        xv, yv = np.meshgrid(xs, ys)
        all_coords = np.column_stack([xv.ravel(), yv.ravel()])
        if len(all_coords) > cfg.M:
            idx = np.linspace(0, len(all_coords) - 1, cfg.M, dtype=int)
            self.es_coords = all_coords[idx]
        else:
            self.es_coords = all_coords[:cfg.M]

        self.md_coords = self.rng.uniform(0.0, cfg.area_size, size=(cfg.I, 2))

        angles = self.rng.uniform(0.0, 2.0 * np.pi, size=cfg.I)
        speeds = self.rng.uniform(cfg.md_speed_min, cfg.md_speed_max, size=cfg.I)
        self.md_vel = np.column_stack([speeds * np.cos(angles), speeds * np.sin(angles)])

        # services "placed in history": a random ES each, not counted in (20)
        self.m_cached = self.rng.randint(0, cfg.M, size=cfg.I)

        self.Q = np.zeros(cfg.I, dtype=float)
        self.S = np.full(cfg.I, cfg.S0_bits, dtype=float)
        self.slot_counter = 0

    def get_distances(self) -> np.ndarray:
        """L_{i,m} (m), shape (I, M)."""
        diff = self.md_coords[:, None, :] - self.es_coords[None, :, :]
        return np.linalg.norm(diff, axis=2)

    def get_nearest_es(self) -> np.ndarray:
        return np.argmin(self.get_distances(), axis=1)

    def step_mobility(self):
        """One slot of movement, reflecting at the borders."""
        self.md_coords += self.md_vel * self.cfg.gamma
        if self.slot_counter % 20 == 0:
            jitter = self.rng.normal(0.0, 0.25, size=self.cfg.I)
            c, s = np.cos(jitter), np.sin(jitter)
            vx_new = c * self.md_vel[:, 0] - s * self.md_vel[:, 1]
            vy_new = s * self.md_vel[:, 0] + c * self.md_vel[:, 1]
            self.md_vel[:, 0], self.md_vel[:, 1] = vx_new, vy_new

        for i in range(self.cfg.I):
            for d in range(2):
                if self.md_coords[i, d] < 0.0:
                    self.md_coords[i, d] = -self.md_coords[i, d]
                    self.md_vel[i, d] = abs(self.md_vel[i, d])
                elif self.md_coords[i, d] > self.cfg.area_size:
                    self.md_coords[i, d] = 2.0 * self.cfg.area_size - self.md_coords[i, d]
                    self.md_vel[i, d] = -abs(self.md_vel[i, d])

    def sample_snr_matrix(self, fading: bool = True) -> np.ndarray:
        """Sec. III-B, Rayleigh fading (mean channel if not fading); -60 dB outside the ES coverage radius."""
        dists = self.get_distances()
        h_sq = self.rng.exponential(scale=1.0, size=(self.cfg.I, self.cfg.M)) if fading else 1.0
        return F.snr(self.cfg, dists, h_sq) * np.where(dists <= self.cfg.r_cov, 1.0, 1e-6)

    def sample_slot_workloads_bits(self) -> np.ndarray:
        """lambda_i(tau) v_i bits, lambda uniform in [lambda_min, lambda_max] (Sec. III-C)."""
        tasks_in_slot = self.rng.randint(int(self.cfg.lambda_min), int(self.cfg.lambda_max) + 1, size=self.cfg.I)
        return tasks_in_slot * self.cfg.v_i

    def apply_migration(self, varpi: np.ndarray, access_m: np.ndarray):
        """(11)."""
        for i in range(self.cfg.I):
            if varpi[i] == 1:
                self.m_cached[i] = int(access_m[i])

    def add_arrivals(self, arrived_bits: np.ndarray):
        """(5), arrival term."""
        self.S = self.S + arrived_bits

    def update_queues(self, e_tol_slot: np.ndarray, z: np.ndarray, r: np.ndarray):
        """End of slot: (5) and (29)."""
        self.S = F.s_next(self.cfg, self.S, z, r)
        self.Q = F.q_next(self.cfg, self.Q, e_tol_slot)
        self.slot_counter += 1
