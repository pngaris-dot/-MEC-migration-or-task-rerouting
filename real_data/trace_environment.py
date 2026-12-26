import numpy as np
from ..environment import MECEnvironment


def reflect(p, side):
    """Folds coordinates back into [0, side], as a path mirrored at the borders."""
    p = np.mod(p, 2.0 * side)
    return np.where(p > side, 2.0 * side - p, p)


class TraceEnvironment(MECEnvironment):
    """MECEnvironment with real ES sites, taxi paths and uplink sizes from prepare_data.py (README "Real data")."""

    def __init__(self, cfg, seed: int = 42):
        super().__init__(cfg, seed)
        with np.load(cfg.trace_file) as d:
            es, taxi, req, req_len = d["es"], d["taxi"], d["req"], d["req_len"]
        if cfg.M > len(es) or cfg.I > min(len(taxi), len(req_len)):
            raise ValueError(f"Traces hold {len(es)} ESs, {len(taxi)} taxi windows, {len(req_len)} users")
        if cfg.num_frames * cfg.K * cfg.gamma > taxi.shape[1] - 1:
            raise ValueError(f"Run is longer than the {taxi.shape[1] - 1} s taxi windows")
        self.es_coords = es[:cfg.M]
        self.paths = taxi[self.rng.choice(len(taxi), cfg.I, replace=False)].astype(float)  # (I, seconds, 2)
        self.md_coords = self._position(0.0)

        users = self.rng.choice(len(req_len), cfg.I, replace=False)
        ends = np.cumsum(req_len)
        self.loads = [req[ends[u] - req_len[u]:ends[u]] for u in users]
        self.load_pos = np.array([self.rng.randint(len(x)) for x in self.loads])
        # bytes -> bits per slot, so that the mean over the MDs is the synthetic one, (lambda_min + lambda_max) / 2 * v_i
        mean_bits = (cfg.lambda_min + cfg.lambda_max) / 2 * cfg.v_i
        self.load_scale = mean_bits / np.mean([x.mean() for x in self.loads])

    def _position(self, t: float) -> np.ndarray:
        """Taxi positions at t seconds; paths leaving the area are reflected at its borders, as in step_mobility."""
        k = min(int(t), self.paths.shape[1] - 2)
        p = self.paths[:, k] + (t - k) * (self.paths[:, k + 1] - self.paths[:, k])
        return reflect(p, self.cfg.area_size)

    def step_mobility(self):
        self.md_coords = self._position((self.slot_counter + 1) * self.cfg.gamma)

    def sample_slot_workloads_bits(self) -> np.ndarray:
        """The user's next recorded connection, one per slot, repeating from the start at the end of the record."""
        bits = np.array([x[k] for x, k in zip(self.loads, self.load_pos)]) * self.load_scale
        self.load_pos = (self.load_pos + 1) % [len(x) for x in self.loads]
        return bits
