# MEC simulation: service migration or task rerouting

Compares OASTR with two baselines, O2TL and JMH, on synthetic data and on real data.

## Running

<<<<<<< HEAD
python -m MEC.experiments --mode quick              # synthetic data -> outputs/
python -m MEC.experiments --real-data --mode quick  # real data -> output_data/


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
