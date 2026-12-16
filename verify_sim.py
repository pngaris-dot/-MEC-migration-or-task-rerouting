import time
from .config import Shi2024Config
from .algorithms import run_simulation


def main():
    print("=== 1. Table III: M=10, K=10, I=40, 20 frames ===")
    for alg in ["OASTR", "O2TL", "JMH"]:
        t0 = time.time()
        res = run_simulation(Shi2024Config(M=10, K=10, num_frames=20), algorithm=alg, seed=42)
        print(
            f"{alg:5s} | Delay F: {res['avg_frame_delay_s']:.3f}s | Energy: {res['avg_frame_energy_J']:.1f}J | "
            f"Q_end: {res['q_hist'][-1]:.1f}J | S_end: {res['s_hist'][-1]/1e6:.1f}Mb | "
            f"Mig/f: {res['avg_migrations_per_frame']:.2f} | Rou/f: {res['avg_reroutes_per_frame']:.2f} | "
            f"Offload: {res['avg_offload_ratio']:.2f} | Alg2 rounds: {res['avg_alt_iters']:.1f} {res.get('alt_stop_counts', '')} | Wall: {time.time()-t0:.1f}s",
            flush=True,
        )

    for name, sweep in [("M", [10, 20, 30]), ("K", [10, 30, 50])]:
        print(f"\n=== Sweep {name}={sweep} (15 frames) ===")
        for val in sweep:
            parts = []
            for alg in ["OASTR", "O2TL", "JMH"]:
                res = run_simulation(Shi2024Config(**{name: val}, num_frames=15), algorithm=alg, seed=42)
                parts.append(f"{alg}={res['avg_frame_delay_s']:.1f}s (E={res['avg_frame_energy_J']:.0f}J)")
            print(f"{name}={val:2d}: " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
