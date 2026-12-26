import argparse
import os
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Shi2024Config
from .algorithms import run_simulation


# Paper look (MATLAB defaults): boxed axes, inward ticks, no grid, square legend, no titles.
plt.rcParams.update({
    "font.size": 9, "axes.grid": False, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "legend.fancybox": False, "legend.edgecolor": "black",
    "legend.framealpha": 1.0, "legend.fontsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight",
})
COLORS = {"OASTR": "#0072BD", "O2TL": "#FF0000", "JMH": "#77AC30"}
MARKERS = {"OASTR": ">", "O2TL": "D", "JMH": "o"}
LINE4 = ["#0072BD", "#FF0000", "#D95319", "#7E2F8E"]  # Fig. 5 order; Figs. 4/6 use blue, red, green
# Figs. 4-6 only: a binding energy budget, so Q (29) settles at O(V); a light weight on
# S, so S settles at O(V); and a start-up backlog S(0). Averaged over QUEUE_SEEDS for smooth curves.
QUEUE_KW = dict(kappa_es=1e-29, e_th_slot_J=0.3, q_weight=5e4, s_scale=1e-8, S0_bits=2e7)
QUEUE_SEEDS = (42, 43, 44, 45)
EXTRA_KW = {}  # config added to every run; main() sets trace_file here for --real-data
OUTPUTS = [f"fig{n}.{ext}" for n in range(4, 11) for ext in ("png", "csv")]


def _pow_label(name, v):
    """V=10^6, V=4x10^6 as printed in the paper legends."""
    e = int(np.floor(np.log10(v)))
    m = v / 10 ** e
    return f"{name}=$10^{{{e}}}$" if np.isclose(m, 1) else f"{name}=${m:g}\\times10^{{{e}}}$"


def _caption(ax, text):
    """Sub-figure caption under the axes, like '(a) Service delay w.r.t W_m.'."""
    ax.text(0.5, -0.28, text, transform=ax.transAxes, ha="center", va="top", fontsize=10)


def _sim(job):
    """One simulation run (top-level so a process pool can call it): job = (config kwargs, algorithm, seed)."""
    kw, alg, seed = job
    return run_simulation(Shi2024Config(**kw), algorithm=alg, seed=seed)


def _pmap(jobs):
    """Runs independent simulations in parallel; results come back in job order."""
    jobs = [({**kw, **EXTRA_KW}, alg, seed) for kw, alg, seed in jobs]
    with Pool(min(len(jobs), max(1, (os.cpu_count() or 2) - 2))) as pool:
        return pool.map(_sim, jobs)


def _time_avg(x: np.ndarray) -> np.ndarray:
    """Running time average (1/t) sum_{s<=t} x(s): F of Eq. (21) evaluated with T = t frames."""
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def _run_sweep(param_name: str, param_values, base_kwargs: dict, num_seeds: int, num_frames: int):
    algs = ["OASTR", "O2TL", "JMH"]
    rows = []
    jobs = []
    for val in param_values:
        kw = dict(base_kwargs)
        kw["num_frames"] = num_frames
        if param_name == "W_m":
            kw["W_m"] = val * 1e6
        elif param_name == "b_i":
            kw["b_i"] = val * 1e9
        else:
            kw[param_name] = int(val)
        jobs += [(kw, a, 100 + s_idx * 17) for s_idx in range(num_seeds) for a in algs]
    results = iter(_pmap(jobs))

    for val, (kw, _, _) in zip(param_values, jobs[::num_seeds * len(algs)]):
        n_md = Shi2024Config(**kw).I
        stats = {a: {"d": [], "e_tot": [], "mig": [], "rou": [], "off": []} for a in algs}
        for s_idx in range(num_seeds):
            for a in algs:
                res = next(results)
                # (21)/(17) per MD per frame
                stats[a]["d"].append(res["avg_frame_delay_s"] / n_md)
                stats[a]["e_tot"].append(res["avg_frame_energy_J"] / n_md)
                stats[a]["mig"].append(res["avg_migrations_per_frame"])
                stats[a]["rou"].append(res["avg_reroutes_per_frame"])
                stats[a]["off"].append(res["avg_offload_ratio"])

        row = {param_name: val}
        for a in algs:
            d_arr = np.array(stats[a]["d"])
            et_arr = np.array(stats[a]["e_tot"])
            ci_factor = 1.96 / np.sqrt(max(1, num_seeds))
            row[f"{a}_Delay_mean"] = round(float(np.mean(d_arr)), 4)
            row[f"{a}_Delay_ci95"] = round(float(np.std(d_arr) * ci_factor), 4)
            row[f"{a}_SysEnergy_mean"] = round(float(np.mean(et_arr)), 4)
            row[f"{a}_SysEnergy_ci95"] = round(float(np.std(et_arr) * ci_factor), 4)
            row[f"{a}_Mig_mean"] = round(float(np.mean(stats[a]["mig"])), 2)
            row[f"{a}_Rou_mean"] = round(float(np.mean(stats[a]["rou"])), 2)
            row[f"{a}_Offload_mean"] = round(float(np.mean(stats[a]["off"])), 3)

        rows.append(row)
        print(
            f"  {param_name}={val:4} | "
            f"OASTR: {row['OASTR_Delay_mean']:.4f}s ({row['OASTR_SysEnergy_mean']:.3f}J) | "
            f"O2TL: {row['O2TL_Delay_mean']:.4f}s ({row['O2TL_SysEnergy_mean']:.3f}J) | "
            f"JMH: {row['JMH_Delay_mean']:.4f}s ({row['JMH_SysEnergy_mean']:.3f}J)",
            flush=True,
        )
    return pd.DataFrame(rows)


def _plot_dual_comparison(df: pd.DataFrame, x_col: str, x_label: str, sym: str, out_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    x = df[x_col].values
    for alg in ["JMH", "O2TL", "OASTR"]:  # legend order of Figs. 7, 9, 10
        kw = dict(color=COLORS[alg], marker=MARKERS[alg], mfc="none", lw=1.0, ms=5,
                  label="Proposed OASTR" if alg == "OASTR" else alg)
        ax1.plot(x, df[f"{alg}_Delay_mean"].values, **kw)
        ax2.plot(x, df[f"{alg}_SysEnergy_mean"].values, **kw)  # e_tol (17) per MD per frame
    for ax in (ax1, ax2):
        ax.set_xlabel(x_label)
        ax.set_xlim(x[0], x[-1])
        ax.set_xticks(x)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.5 * (hi - lo))  # headroom so the legend sits above the curves, as in the paper
        ax.legend(loc="upper right")
    ax1.set_ylabel("Average Service Delay (s)")
    ax2.set_ylabel("Average Energy Consumption (J)")
    _caption(ax1, f"(a) Service delay w.r.t {sym}.")
    _caption(ax2, f"(b) Energy w.r.t {sym}.")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _queue_runs(param: str, vals, num_frames: int):
    """OASTR with QUEUE_KW for each value of param, averaged over QUEUE_SEEDS. Per frame: Q (10^6 J),
    running-average S (10^6 bits) and running-average delay incl. waiting in S (s), each per MD."""
    jobs = [(dict(QUEUE_KW, M=10, I=40, num_frames=num_frames, **{"K": 10, "V": 4.0e6, param: v}), "OASTR", sd)
            for v in vals for sd in QUEUE_SEEDS]
    runs = iter(_pmap(jobs))
    out = []
    for v in vals:
        cfg = Shi2024Config(**dict(jobs[0][0], **{param: v}))
        q, sa, da = [], [], []
        for _ in QUEUE_SEEDS:
            res = next(runs)
            s_slot = res["s_hist"].reshape(-1, cfg.K)  # mean S_i per slot (bits)
            # Little's law: time in the buffer S = S / mean arrival rate, summed over the frame like (14)
            wait = (s_slot * cfg.gamma / ((cfg.lambda_min + cfg.lambda_max) / 2 * cfg.v_i)).sum(axis=1)
            q.append(res["q_hist"].reshape(-1, cfg.K).mean(axis=1) / 1e6)
            sa.append(_time_avg(s_slot.mean(axis=1)) / 1e6)
            da.append(_time_avg(res["frame_delays"] / cfg.I + wait))
        out.append((v, np.mean(q, axis=0), np.mean(sa, axis=0), np.mean(da, axis=0)))
        print(f"  {param}={v:g} | Q_end={out[-1][1][-1]:.2f}e6 J | S_end={out[-1][2][-1]:.2f}e6 bits | "
              f"Delay_end={out[-1][3][-1]:.2f}s", flush=True)
    return out


def _save_queue_csv(out, param, path):
    pd.DataFrame([{param: v, "Frame": t + 1, "Q_1e6J": q[t], "S_avg_1e6bits": sa[t], "Delay_avg_s": da[t]}
                  for v, q, sa, da in out for t in range(len(q))]).round(4).to_csv(path, index=False)


def exp_fig4_convergence(out_dir: str, num_frames: int = 100):
    print("\n[Fig. 4] Convergence of P3 with different V...", flush=True)
    out = _queue_runs("V", [1.0e6, 4.0e6, 8.0e6], num_frames)
    _save_queue_csv(out, "V", os.path.join(out_dir, "fig4.csv"))
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for (v, _, _, da), col in zip(out, ["#0072BD", "#FF0000", "#77AC30"]):
        ax.plot(np.arange(1, num_frames + 1), da, color=col, lw=1.0, label=_pow_label("V", v))
    ax.set_xlabel("Number of Iterations")
    ax.set_ylabel("Average Service Delay (s)")
    ax.set_xlim(0, num_frames)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4.png"))
    plt.close()


def _plot_queues(out, label, out_path, cols):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.0, 3.2))
    for (v, q, sa, _), col in zip(out, cols):
        frames = np.arange(1, len(q) + 1)
        ax1.plot(frames, q, color=col, lw=1.0, label=label(v))
        ax2.plot(frames, sa, color=col, lw=1.0, label=label(v))
    for ax in (ax1, ax2):
        ax.set_xlabel("Time Frame")
        ax.set_xlim(0, len(q))
        ax.legend(loc="lower right" if ax is ax1 else "upper right")
    ax1.set_ylabel("Energy Queue Backlog ($10^6$J)")
    ax2.set_ylabel("Task Queue Backlog ($10^6$ bits)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def exp_fig5_queues_vs_V(out_dir: str, num_frames: int = 80):
    print("\n[Fig. 5] Queue backlogs with different V...", flush=True)
    out = _queue_runs("V", [1.0e6, 4.0e6, 7.0e6, 1.0e7], num_frames)
    _save_queue_csv(out, "V", os.path.join(out_dir, "fig5.csv"))
    _plot_queues(out, lambda v: _pow_label("V", v), os.path.join(out_dir, "fig5.png"), LINE4)


def exp_fig6_queues_vs_K(out_dir: str, num_frames: int = 80):
    print("\n[Fig. 6] Queue backlogs with different K...", flush=True)
    out = _queue_runs("K", [10, 20, 30], num_frames)
    _save_queue_csv(out, "K", os.path.join(out_dir, "fig6.csv"))
    _plot_queues(out, lambda k: f"K={k}", os.path.join(out_dir, "fig6.png"), ["#0072BD", "#FF0000", "#77AC30"])


def exp_fig7_vs_Wm(out_dir: str, num_seeds: int, num_frames: int):
    print("\n[Fig. 7] Sweep Bandwidth W_m in [5, 10, 15, 20, 25] MHz...", flush=True)
    df = _run_sweep("W_m", [5, 10, 15, 20, 25], {"M": 10, "K": 10, "I": 40}, num_seeds, num_frames)
    df.to_csv(os.path.join(out_dir, "fig7.csv"), index=False)
    _plot_dual_comparison(df, df.columns[0], "Bandwidth (MHz)", "$W_m$", os.path.join(out_dir, "fig7.png"))


def exp_fig8_vs_M(out_dir: str, num_seeds: int, num_frames: int):
    print("\n[Fig. 8] Sweep Number of ESs M in [10, 14, 18, 22, 26, 30]...", flush=True)
    df = _run_sweep("M", [10, 14, 18, 22, 26, 30], {"K": 10, "I": 40}, num_seeds, num_frames)
    df.to_csv(os.path.join(out_dir, "fig8.csv"), index=False)
    _plot_dual_comparison(df, df.columns[0], "Number of ESs", "$M$", os.path.join(out_dir, "fig8.png"))


def exp_fig9_vs_K(out_dir: str, num_seeds: int, num_frames: int):
    print("\n[Fig. 9] Sweep Frame Length K in [10, 20, 30, 40, 50]...", flush=True)
    df = _run_sweep("K", [10, 20, 30, 40, 50], {"M": 10, "I": 40}, num_seeds, num_frames)
    df.to_csv(os.path.join(out_dir, "fig9.csv"), index=False)
    _plot_dual_comparison(df, df.columns[0], "K", "$K$", os.path.join(out_dir, "fig9.png"))


def exp_fig10_vs_bi(out_dir: str, num_seeds: int, num_frames: int):
    print("\n[Fig. 10] Sweep Service App Size b_i in [20, 25, 30, 35, 40] Gb (M=10, I=30)...", flush=True)
    df = _run_sweep("b_i", [20, 25, 30, 35, 40], {"M": 10, "K": 10, "I": 30}, num_seeds, num_frames)
    df.to_csv(os.path.join(out_dir, "fig10.csv"), index=False)
    _plot_dual_comparison(df, df.columns[0], "Service Application Size (Gb)", "$b_i$", os.path.join(out_dir, "fig10.png"))


def main():
    parser = argparse.ArgumentParser(description="Run Shi et al. (2024) paper reproduction suite")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick",
                        help="'quick' runs fast demo (~1-2 min); 'full' runs 3 seeds, 60 sweep frames, 500 queue frames")
    parser.add_argument("--seeds", type=int, default=None, help="Override Monte Carlo seeds count")
    parser.add_argument("--frames", type=int, default=None, help="Override simulation frames count")
    parser.add_argument("--out-dir", type=str, default=None, help="Output folder for PNGs & CSVs")
    parser.add_argument("--real-data", action="store_true",
                        help="run on real_data/data/traces.npz (see real_data/prepare_data.py); default output folder output_data")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.real_data:
        EXTRA_KW["trace_file"] = os.path.join(here, "real_data", "data", "traces.npz")
        if not os.path.exists(EXTRA_KW["trace_file"]):
            parser.error("real_data/data/traces.npz is missing: run python -m MEC.real_data.prepare_data first")
    out_dir = args.out_dir or os.path.join(here, "output_data" if args.real_data else "outputs")
    os.makedirs(out_dir, exist_ok=True)
    for name in OUTPUTS:  # only the files this suite writes
        if os.path.exists(os.path.join(out_dir, name)):
            os.remove(os.path.join(out_dir, name))

    num_seeds = args.seeds if args.seeds is not None else (1 if args.mode == "quick" else 3)
    num_frames = args.frames if args.frames is not None else (20 if args.mode == "quick" else 60)
    queue_frames = 200 if args.mode == "quick" else 500  # Sec. VI-B: T = 500 time frames (Fig. 5)

    t0 = time.time()
    print("=" * 80)
    print(f"  SHI ET AL. (IEEE TWC FEB 2024) PAPER REPRODUCTION SUITE [{args.mode.upper()}]")
    print(f"  Seeds={num_seeds}, SweepFrames={num_frames}, QueueFrames={queue_frames}")
    print("=" * 80)

    exp_fig4_convergence(out_dir, num_frames=queue_frames)
    exp_fig5_queues_vs_V(out_dir, num_frames=queue_frames)
    exp_fig6_queues_vs_K(out_dir, num_frames=queue_frames)
    exp_fig7_vs_Wm(out_dir, num_seeds=num_seeds, num_frames=num_frames)
    exp_fig8_vs_M(out_dir, num_seeds=num_seeds, num_frames=num_frames)
    exp_fig9_vs_K(out_dir, num_seeds=num_seeds, num_frames=num_frames)
    exp_fig10_vs_bi(out_dir, num_seeds=num_seeds, num_frames=num_frames)

    print(f"\nALL EXPERIMENTS COMPLETED IN {time.time() - t0:.2f}s -> Saved to: {out_dir}")


if __name__ == "__main__":
    main()
