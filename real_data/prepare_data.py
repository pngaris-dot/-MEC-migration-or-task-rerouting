"""Builds data/traces.npz from the three public traces (README "Real data"). Run from D:\\: python -m MEC.real_data.prepare_data
Needs python-calamine to read the Telecom .xlsx. Raw files are downloaded to data/raw/ when missing."""
import csv
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from ..config import Shi2024Config
from .trace_environment import reflect

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW = os.path.join(DATA, "raw")
TELECOM_URL = "https://wangshangguang.github.io/files/telecom.zip"
ROMA_URL = "https://zenodo.org/api/records/4680770/files/taxi_february.txt/content"
ROMA_BYTES = (200_000_000, 359_999_999)  # the file is sorted by time: a slice of a few days is enough
BUPT_URL = "https://raw.githubusercontent.com/BuptMecMigration/Edge-Computing-Dataset/HEAD/Data/shanghai/BY_USER_20_XJL_201508{:02d}.csv"

SIDE = 1500.0         # Shi2024Config.area_size (m)
DURATION = 1500       # s, longest run: Fig. 6 full mode, 500 frames x 30 slots x 0.1 s
MAX_GAP = 60.0        # s between GPS fixes
MAX_SPEED = 40.0      # m/s, above it a fix is a GPS jump (also Shi2024Config.md_speed_max)
MAX_STANDING = 0.5    # share of a window below 0.5 m/s; most dropped windows are taxis parked for a fare
MIN_REQUESTS = 100    # BUPT users with fewer connections are skipped
CLIP_PCT = 99.0       # uplink sizes are clipped here: single 30 MB uploads would be the whole load


def _fetch(url, path, byte_range=None):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % byte_range} if byte_range else {})
    with urllib.request.urlopen(req, timeout=60) as r, open(path + ".part", "wb") as f:
        if byte_range and r.status != 206:
            raise RuntimeError(f"{url} ignored the byte range")
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(path + ".part", path)


def to_metres(lat, lon, lat0, lon0):
    """Local flat projection around (lat0, lon0), columns x (east), y (north)."""
    return np.column_stack([(lon - lon0) * 111195.0 * np.cos(np.radians(lat0)), (lat - lat0) * 111195.0])


def densest_box(p):
    """Lower-left corner of the SIDE x SIDE box, centred on one of the points, that holds the most points."""
    n = [np.sum(np.all(np.abs(p - c) <= SIDE / 2, axis=1)) for c in p]
    return p[int(np.argmax(n))] - SIDE / 2


def coverage_order(es, paths, r_cov):
    """Greedy order: each next ES leaves the least taxi time out of coverage (ties: least mean distance to an ES),
    so the first M serve the taxis best and a larger M only adds ESs. paths: (windows, times, 2), inside the area."""
    d = np.linalg.norm(paths[:, :, None] - es, axis=3).astype(np.float32)
    best = np.full(d.shape[:2], np.inf, np.float32)
    order = []
    while len(order) < len(es):
        rest = [k for k in range(len(es)) if k not in order]
        near = [np.minimum(best, d[:, :, k]) for k in rest]
        i = int(np.argmin([np.mean(n > r_cov) + 1e-6 * n.mean() for n in near]))
        order.append(rest[i])
        best = near[i]
    return order


def load_stations():
    path = os.path.join(RAW, "telecom.zip")
    _fetch(TELECOM_URL, path)
    with zipfile.ZipFile(path) as z, z.open(next(n for n in z.namelist() if n.endswith(".xlsx"))) as f:
        sheets = pd.read_excel(f, sheet_name=None, engine="calamine", usecols=[4])
    loc = pd.concat([s.iloc[:, 0] for s in sheets.values()]).dropna().astype(str).unique()
    ll = np.array([s.split("/") for s in loc if s.count("/") == 1], dtype=float)
    p = to_metres(ll[:, 0], ll[:, 1], 31.2, 121.5)
    p = p - densest_box(p)
    return p[np.all((p >= 0) & (p <= SIDE), axis=1)]


def taxi_windows(t, p):
    """Consecutive DURATION-second windows of one taxi (t in s, sorted), resampled at 1 s; bad stretches are skipped."""
    dt = np.diff(t)
    bad = np.where((dt > MAX_GAP) | (np.linalg.norm(np.diff(p, axis=0), axis=1) > MAX_SPEED * dt))[0]
    out = []
    for a, b in zip(np.r_[0, bad + 1], np.r_[bad, len(t) - 1]):
        for start in np.arange(t[a], t[b] - DURATION, DURATION):
            s = np.arange(DURATION + 1) + start
            out.append(np.column_stack([np.interp(s, t[a:b + 1], p[a:b + 1, k]) for k in range(2)]))
    return out


def load_taxis():
    path = os.path.join(RAW, "taxi_february_part.txt")
    _fetch(ROMA_URL, path, ROMA_BYTES)
    with open(path, encoding="ascii") as f:
        lines = f.read().split("\n")[1:-1]  # the slice cuts its first and last lines
    d = pd.Series(lines).str.extract(r"^(\d+);([^;]+);POINT\(([-\d.]+) ([-\d.]+)\)\s*$")
    if d.isna().any().any():
        raise ValueError("unexpected line format in the Rome taxi file")
    t = pd.to_datetime(d[1], format="ISO8601", utc=True)
    t = (t - t.min()).dt.total_seconds().to_numpy()
    p = to_metres(d[2].astype(float).to_numpy(), d[3].astype(float).to_numpy(), 41.9, 12.5)
    box = densest_box(p[np.random.RandomState(0).choice(len(p), 5000, replace=False)])
    p -= box
    wins = []
    for idx in d.groupby(0).indices.values():
        idx = idx[np.argsort(t[idx], kind="stable")]
        idx = idx[np.r_[True, np.diff(t[idx]) > 0]]
        wins += taxi_windows(t[idx], p[idx])
    wins = np.array(wins, dtype=np.float32)
    wins = wins[np.all((wins[:, 0] >= 0) & (wins[:, 0] <= SIDE), axis=1)]  # starts inside the box
    return wins[np.mean(np.linalg.norm(np.diff(wins, axis=1), axis=2) < 0.5, axis=1) <= MAX_STANDING]


def load_requests():
    rows = []
    for day in range(1, 32):
        path = os.path.join(RAW, "bupt", f"201508{day:02d}.csv")
        _fetch(BUPT_URL.format(day), path)
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            rows += [(r[0], r[7], float(r[10])) for r in csv.reader(f)]  # user, start time, uplink bytes only
    d = pd.DataFrame(rows, columns=["user", "t", "up"]).sort_values(["user", "t"], kind="stable")
    d["up"] = d["up"].clip(upper=np.percentile(d["up"], CLIP_PCT))
    n = d.groupby("user")["up"].transform("size")
    return [g.to_numpy() for _, g in d[n >= MIN_REQUESTS].groupby("user")["up"]]


def main():
    es, taxi, req = load_stations(), load_taxis(), load_requests()
    es = es[coverage_order(es, reflect(taxi[:, ::60].astype(float), SIDE), Shi2024Config.r_cov)]
    np.savez_compressed(os.path.join(DATA, "traces.npz"), es=es, taxi=taxi, req=np.concatenate(req),
                        req_len=[len(r) for r in req])
    step = np.linalg.norm(np.diff(taxi, axis=1), axis=2)
    print(f"ESs: {len(es)} | taxi windows: {len(taxi)}, mean speed {step.mean():.1f} m/s, "
          f"standing (<0.5 m/s) {np.mean(step < 0.5):.0%} of the time | "
          f"BUPT users: {len(req)}, mean uplink {np.concatenate(req).mean():.0f} B, "
          f"user mean p10/p50/p90 {np.percentile([r.mean() for r in req], [10, 50, 90]).round()}")


if __name__ == "__main__":
    main()
