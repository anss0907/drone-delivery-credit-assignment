# Delivery drone experiments

Run from this directory after activating the project Python environment.
The program requires NumPy and PyTorch. The test suite also requires pytest.

The CLI selects the task in `drone_delivery/__main__.py`.
`config.py` defines the experiment settings, `environments.py` contains
the grid rules, and `training.py` handles rollouts, all three updates,
and evaluation across all five modes.

```bash
python -m drone_delivery --help
python -m pytest -q
```

| Mode | Step limit | Episodes per batch |
|---|---:|---:|
| sparse-delivery-reward | 60 | 16 |
| distance-potential-shaping | 60 | 16 |
| pickup-and-progress-rewards | 60 | 16 |
| light-and-heavy-parcels | 40 | 8 |
| three-drone-escort | 40 | 8 |

The CLI supports Shared reward (Central-V), Dr.Reinforce, and COMA.
The baselines retain their previous update rules and settings. The COMA
training procedure follows Foerster et al. with legal action masking
and the delivery-specific episode budgets.
https://arxiv.org/html/1705.08926#A2

Run the five modes sequentially, with five seeds in parallel per mode.
Each seed trains all three methods for 10,000 batches.

```bash
for mode in sparse-delivery-reward distance-potential-shaping \
            pickup-and-progress-rewards light-and-heavy-parcels three-drone-escort; do
  seq 0 4 | xargs -P 5 -I SEED python -m drone_delivery \
    --mode "$mode" --method all --seed SEED --batches 10000 \
    --out-dir results || break
done
```

Each mode and run has its own directory under results. Each run saves
its configuration, checkpoint and episode CSVs, and actor weights.
Use actual environment steps for sample efficiency and the final
checkpoint for equal-batch comparisons. Successful coordination
episodes end early, so equal batch budgets can yield different numbers
of environment steps.
