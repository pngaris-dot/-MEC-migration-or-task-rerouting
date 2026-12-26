# MEC simulation: service migration or task rerouting

Compares OASTR with two baselines, O2TL and JMH, on synthetic data and on real data.

## Running

<<<<<<< HEAD
python -m MEC.experiments --mode quick              # synthetic data -> outputs/
python -m MEC.experiments --real-data --mode quick  # real data -> output_data/

=======
```
python -m MEC.tests                     # self-checks, a few seconds
python -m MEC.verify_sim                # quick summary run
python -m MEC.experiments --mode quick  # all figures, 1 seed
python -m MEC.experiments --mode full   # all figures, 3 seeds, T = 500 frames for Figs. 4-6
```

Output: `outputs/`.
>>>>>>> dabc3c9d320578a675d02e2c3b16a5a0cd042b79

## Files

| File | What it does |
|---|---|
| `config.py` | All parameters |
| `formulas.py` | Rate, delay, energy and queue formulas |
| `environment.py` | Synthetic environment: ES positions, MD movement, channel, task arrivals, queues |
| `algorithms.py` | OASTR and the simulation loop |
| `baselines.py` | O2TL and JMH |
| `experiments.py` | Runs the simulations, writes the CSVs and figures |
| `real_data/prepare_data.py` | Downloads the datasets and builds `real_data/data/traces.npz` |
| `real_data/trace_environment.py` | Environment that replays the real data |

## Real data

| Used for | Dataset |
|---|---|
| ES positions | [Shanghai Telecom](https://wangshangguang.github.io/telecom_dataset) |
| MD movement | [Roma taxi](https://zenodo.org/records/4680770) |
| Task sizes | [BUPT Edge Computing](https://github.com/BuptMecMigration/Edge-Computing-Dataset) |


`real_data/data/` is not in git because the Telecom data may not be redistributed. To rebuild it (about 230 MB):

pip install python-calamine
python -m MEC.real_data.prepare_data

<<<<<<< HEAD
=======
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

>>>>>>> dabc3c9d320578a675d02e2c3b16a5a0cd042b79
