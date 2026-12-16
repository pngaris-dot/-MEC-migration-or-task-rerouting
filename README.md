# Reproducing Shi et al., "Service Migration or Task Rerouting" (IEEE TWC, Feb 2024)

Simulates OASTR (the paper's method) and the baselines O2TL [18] and JMH [7], and draws Figs. 4–10.

## Running

Run from `D:\`:

```
python -m MEC.tests                     # self-checks, a few seconds
python -m MEC.verify_sim                # quick summary run
python -m MEC.experiments --mode quick  # all figures, 1 seed
python -m MEC.experiments --mode full   # all figures, 3 seeds, T = 500 frames for Figs. 4-6
```

Output: `outputs/`.

## Files

| File | Contents |
|---|---|
| `config.py` | Parameters (Table III and assumed values) |
| `formulas.py` | System-model formulas (1), (3)–(5), (7)–(10), (12)–(13), (15)–(16), (29), numbered as in the paper |
| `environment.py` | ES and MD placement, mobility, Rayleigh channel, arrivals λ_i(τ), queues S (5) and Q (29), app location (11) |
| `algorithms.py` | JASTO (P4, Alg. 1), P6, P7, offload rule (47)–(48), Alg. 2, simulation loop |
| `baselines.py` | JMH from [7] (formulas B.x) and O2TL from [18] (formulas C.x), on paper A's system model |
| `experiments.py` | Runs the experiments and draws Figs. 4–10 |
| `tests.py` | Formulas against hand-computed values, P6 optimality, constraints (20) and (24), arrivals |
| `verify_sim.py` | Quick summary run |

## Where each constraint is enforced

- (2) Σ_m x ≤ 1: LP rows of JASTO. Σ α ≤ 1: P6. (23)/(39) Σ ρ ≤ 1: P7.
- (18)–(20) cache: LP rows and rounding of JASTO.
- (24) ϑ = 1 − ϖ and (25) z ∈ {0, 1}: JASTO rounding and (48).
- (6) and (22)/(28): through the queues S (5) and Q (29), as in the paper.
- (14), (17), (21), (26)–(27): simulation loop in `run_simulation`.

## Values the paper does not give

- Area 1500 m × 1500 m, ESs on a grid, MDs moving at 20–40 m/s with random turns.
- ES coverage radius 300 m: outside it the SNR is cut by 60 dB. Without it an MD keeps a usable link to any ES, so
  the baselines never have to migrate and b_i and K barely change their delay.
- Wired backhaul r_{m,m'} = 5 Gbps (6 s to migrate 30 Gb).
- JMH [7]: I/O interference d_n = 0.1, JMH cost c_{k,j,n} = b_i bits with price λ = 10⁻⁵ /s ([7]'s Table I is an
  image for a different setting). Coverage, backhaul, speed and λ were picked by a small search
  (1 seed, 15 frames, end points of each sweep) for the paper's delay ordering OASTR < O2TL < JMH and its trends;
  λ sets how often JMH migrates. Still unmatched: OASTR's energy grows a little with W_m (more MDs reroute, the
  cache rule (19) binds and forces a few 30 J migrations), and JMH's energy grows a little with M (more ESs, more
  migrations).
- ES switched capacitance n_m^es = 10⁻³⁰ instead of Table III's 10⁻²⁷. With 10⁻²⁷, e_com (10) costs 400× more per bit
  than local execution, so energy only counts how much is offloaded and cannot fall with W_m or M as Sec. VI-B says
  (through e_tra). With 10⁻³⁰ offloading costs about as much as local execution.
- Energy budget e_th = 0.13 J per slot, K × 0.13 J per frame (Eq. 22), a little above the energy of offloading in
  every slot. A fixed 1 J per frame made Q (29) grow without bound for K = 20, 30 in Fig. 6, since energy per frame
  grows with K.
- Figs. 5–6 plot the frame-mean Q (in 10⁶ J, as the paper) and the running time average of the frame-mean S; S itself
  is dominated by the random arrivals of each slot. Figs. 4–6 average 4 seeds.
- Fig. 4's delay adds the time a task waits in the buffer S to (14): S / (mean arrival rate), by Little's law, summed
  over the frame's slots, then running-averaged like F (21). (14) alone counts only the bits that arrive in the slot,
  so it cannot fall from a start-up backlog as the paper's Fig. 4 does, nor grow with V as S does.

## Two parameter sets

Figs. 4–6 run with `QUEUE_KW` in `experiments.py`: n_m^es = 10⁻²⁹, e_th = 0.3 J per slot, q_weight = 5·10⁴,
s_scale = 10⁻⁸ (S then settles at O(V) rather than at the capacity floor) and a start-up backlog S_i(0) = 20 Mb
(`S0_bits`; the paper's S starts high and falls).
Figs. 7–10 run with the defaults of `config.py`. No single set gave the paper's shapes for both groups:

- With the defaults, offloading is both faster and cheaper than local execution, so there is no delay–energy trade-off
  for Q to arbitrate. Q (29) either stays near 0 (budget slack) or grows without bound (budget tight), and does not
  depend on V; the paper's Fig. 5 has Q settle at 2–4·10⁶ J, higher for larger V.
- With `QUEUE_KW`, offloading costs more energy than local execution, the budget binds, and Q settles at
  at O(V); S and the delay of Fig. 4 settle higher for larger V, as in the paper. But then energy rises with W_m and M in
  Figs. 7–8 (more offloading), where the paper has it fall, and OASTR's energy falls with b_i in Fig. 10.
- Still unmatched: Q settles at about 0.15–1.6·10⁶ J, below the paper's 2–4·10⁶ J; the paper's smaller V converges
  more slowly in Fig. 4, here all V converge at about the same pace.
- Each MD's service starts on a random ES ("placed in history").
- Access and migration decisions (JASTO, O2TL placement, JMH assignment) use the mean channel (path loss, no fading):
  they hold for a whole frame (or, for JMH, would otherwise chase each slot's fading and migrate whenever a farther
  ES has a lucky draw). P6, P7 and the offloading rule use the slot's faded channel.
- O2TL CPU: after the greedy κ rule of [18], CPU left over is shared in proportion to the grants. [18] leaves it
  idle, which in A's delay model (9) makes every O2TL task take a full slot of edge time.
- `s_scale`: weight on S in the drift-plus-penalty decisions (P3–P7, (47)); 1.0 = S in bits as printed; default 1e-6.
- Task size v_i = 30 kb instead of Table III's 1 Mb (see below: 1 Mb overloads every queue).
- Figs. 4, 7–10 plot delay and energy per MD per frame, F (21) and (17) divided by I. Per frame, as (21), so both grow
  with K in Fig. 9, as the paper says for every scheme (JMH, deciding every slot, can only grow with K this way).
- Solver settings: ε_α, ε_ρ, φ (relative to G), bisection tolerance, at most `alt_max_iter` rounds of Algorithm 2.
- Algorithm 2's G (P3 over the frame) sums K predicted slots. Channel and load stay at the frame-start estimates
  (footnote 2: future slots are unknown when the frame is planned); only S is rolled forward by (5) slot by slot.
  Summing the K slots that actually happen instead would use future data.
- Algorithm 2 stopping: besides |G^ν − G^(ν−1)| ≤ φ (step 13), it stops when G^ν ≈ G^(ν−2). In practice G
  alternates between two decisions: JASTO's choice changes the P6 shares α, and the new α flips the choice
  back, so step 13 alone never holds and every frame ran to `alt_max_iter`. The frame then uses the round with
  the lowest G, not the last one. The stop reason is logged (`alt_stop_counts`).

## Printed typos the code corrects

- P4 / Lemma 1: the code follows y = 1 ⇔ migration (35), not the printed sign of the y-term.
- P6 bracket (44): the printed μ_L can miss the root; the code brackets with μ_i(1) and μ_i(ε).
- (47): no ϖ factor on e_loc, D_loc. P6 "s.t. (35)" and P7 "s.t. (36)" read as (38) and (39).
- The S-term of P3/P5 uses z_i r γ, as in (5).

## Linearized or rebuilt

- P4 has products x·y; the LP uses w = x·y and u = x·(1−y). A rounding draw that would break (20) falls back to
  rerouting, or to the ES already holding the service.
- Baselines use their own papers' algorithms (numbering of "Tong hop cong thuc 3 bai MEC.pdf"), scored with A's
  delay and energy (14), (17):
  - JMH [7], every slot: Algorithm 2 of [7] — sum-of-ratios relaxation, dual subgradient and Newton steps
    (B.17)–(B.39), load rounding (B.46), Hungarian assignment (B.41)–(B.45) — picks access = service host, then P6
    and P7. Rate r_{k,n} = W_m log2(1+SNR) (ES bands orthogonal), f_{k,n} = f_es/β, M_n = services already on n +
    ⌊C_max/b_i⌋ (rule (20)).
  - O2TL [18], every frame: service placement maximizing the x-part of (C.34) under memory (C.2), solved exactly as a
    MILP (scipy `milp`; [18] uses Gurobi). Per slot: equal bandwidth (Sec. VI-A of A), CPU κ by the linear rule of
    (C.34) with (C.5), (C.6), (C.10). Mapping to A: Q^t_{n,s} → S_i, V(a_s − c_f) → per-bit drift-plus-penalty saved
    by serving at the edge, V c_{s,n} → Q e_mig + V D_mig, no cloud (m = 0).

## What the literal parameters do

- λ_i(τ) ∈ [10, 20] tasks per slot of 1 Mb is 100–200 Mbps per MD, far more than a 5 MHz ES gives one MD
  (about 10–20 Mbps). S grows by about 130 Mb per frame and never settles.
- (29) as printed adds [e_tol − e_th/K]^+ to Q and never subtracts, so Q never decreases.
  Theorem 1 (33) needs the usual [Q + e_tol − e_th/K]^+, which the code uses.
- S is in bits (5), so S·r·γ outweighs V·D by many orders of magnitude; P6 gives most bandwidth to the MDs with
  the largest S·r and starves the rest.
- e_com = n f_es² λvβ (ρ cancels in (10)) dominates the energy (with n_m^es = 10⁻²⁷).
