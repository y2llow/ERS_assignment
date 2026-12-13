# Emergency Response System (ERS) – Assignment 2

Artificial Intelligence Practicum, University of Antwerp
Student: Eray Ayyildiz (s0243673)
Repository: https://github.com/y2llow/ERS_assignment

Theory, design choices, results and limitations are in the report. This README only explains how to run the code and reproduce the generated data, training and evaluation.

## 1. Setup

Python 3.10 or later (tested with 3.12). The simulator, generator and RL agent only use the standard library. `pytest` is needed for the tests and `matplotlib` only for plotting.

```bash
git clone https://github.com/y2llow/ERS_assignment.git
cd ERS_assignment
python -m pip install -r docs/requirements.txt
python -m pytest -q          # expected: 216 passed
```

Run every command from the repository root (use `python3` if needed).

## 2. Repository layout

```text
run.py                 Run the baseline (no RL) on one scenario
generate_day.py        Generate a single incidents.csv
incident_generator.py  Generate full scenario folders + splits.csv (batch mode)
train_rl.py            Train the approximate Q-learning agent (training split only)
evaluate_rl.py         Compare baseline vs. frozen RL on validation or evaluation split
plot_training.py       Plot the training history of a run
src/                   Simulation, allocator, Bayesian/HMM/A* and RL agent
city/                  Fixed Assignment 2 city (graph, responders, shifts, traffic)
assignment1_files/     Original Assignment 1 scenarios (also used by the tests)
tests/                 Automated tests
output/experiments/    Archived runs (run_04, run_02_preview) with saved models and results
```

## 3. Run the baseline (no RL)

Assignment 1 scenarios (no shifts file, so responders are always on duty):

```bash
python run.py assignment1_files/Scenario1 --output output/assignment1/scenario1
```

One generated day on the fixed city:

```bash
python generate_day.py --seed 42 --day 0 --split training --output output/days/day0.csv
python run.py city --incidents output/days/day0.csv --output output/day0
```

This writes `plan.json` and `statistics.txt` to the output directory. `generate_day.py` refuses to overwrite an existing file; use a new path.

## 4. Generate incident days

```bash
python incident_generator.py --seed 42 --training 200 --validation 40 --evaluation 20 --output output/scenarios
```

- Creates `Scenario1…ScenarioN` folders (fixed city files + a generated `incidents.csv`) and `splits.csv`, listing each scenario as `training`, `validation` or `evaluation`.
- Same seed + counts + `--demand-scale` (default 1.0) always gives the same incidents.
- `--evaluation` is optional. It is required if you want to use `evaluate_rl.py --split evaluation`.
- An existing directory is not overwritten unless `--overwrite` is given.
- Generated scenarios are not committed to Git; regenerate them with the commands here.

## 5. Train

```bash
python train_rl.py --scenarios output/scenarios --seed 42 --epsilon 0.90 --epsilon-decay 0.98 --output output/rl_training
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--scenarios` | Folder with scenarios + `splits.csv` | `output/scenarios` |
| `--output` | Output folder | `output/rl_training` |
| `--seed` | Agent seed | 42 |
| `--epsilon` | Initial epsilon | **0.90** |
| `--epsilon-decay` | Epsilon multiplier per episode | **0.999** |
| `--checkpoint-every` | Save a checkpoint every N episodes | 25 |
| `--limit N` | Train on the first N training days only (quick test) | all |

**Note:** the code defaults (0.90 / 0.999) are the settings of run_02 (epsilon decays slowly, so the agent keeps exploring). run_04 starts at the same epsilon but decays faster (0.98 per episode), so epsilon reaches its minimum of 0.05 after roughly three quarters of the 200 training episodes. Pass `--epsilon-decay 0.98` explicitly to reproduce run_04. Other fixed values: alpha 0.01, gamma 0.90, minimum epsilon 0.05, initial weights 0.

Training uses only the `training` split, one day per episode. Weights are kept between episodes and epsilon decays after every episode. Output files:

- `initial_model.json`: untrained agent
- `rl_model.json`: final weights, actions, features and hyperparameters
- `training_history.jsonl`: per-episode reward, epsilon, deadlines met, action counts and weights
- `checkpoints/episode_XXXX.json`: intermediate models
- `splits.csv`: copy of the split manifest

Training takes about 2 seconds per day (200 days ≈ 6–7 minutes on a normal laptop).

## 6. Plot training

```bash
python plot_training.py --run output/rl_training
```

Writes PNGs into the run folder: `training_actions.png` (share of A0/A1/A2 per episode), `training_reward.png`, `training_deadlines.png`, `training_epsilon.png` and `weights_A0/A1/A2.png`.

## 7. Frozen evaluation (baseline vs. RL)

```bash
python evaluate_rl.py --scenarios output/scenarios --split evaluation --model output/rl_training/rl_model.json --output output/rl_evaluation
```

- `--split` is `validation` (default) or `evaluation`.
- `--limit N` evaluates only the first N days.
- Every day is run twice on identical incidents: the baseline (fixed priority weights, no RL) and the frozen RL policy. Epsilon is set to 0, weights are not updated, and the script aborts if they change.
- Output: `evaluation_summary.json` (totals, deadlines met, mean response time, results per priority, action counts, difference RL − baseline), `evaluation_days.json` and `evaluation_days.csv` (per day).

## 8. Reproduce the archived runs

The runs are stored in `output/experiments/` with `rl_model.json`, `training_history.jsonl`, `splits.csv` and `evaluation_summary.json` / `evaluation_days.*`.

| | run_04 | run_02 |
| --- | --- | --- |
| Generator seed | 42 | 1 |
| Training / validation / evaluation days | 200 / 40 / 20 | 200 / 40 / – |
| Agent seed | 42 | 42 |
| Initial epsilon / decay | 0.90 / 0.98 | 0.90 / 0.999 |
| Evaluated on split | evaluation | validation |

**run_04** (epsilon starts high and is low by about three quarters of training; the agent converges to action A0)

```bash
python incident_generator.py --seed 42 --training 200 --validation 40 --evaluation 20 --output output/scenarios_run_04
python train_rl.py --scenarios output/scenarios_run_04 --seed 42 --epsilon 0.90 --epsilon-decay 0.98 --output output/rl_training_run_04
python plot_training.py --run output/rl_training_run_04
python evaluate_rl.py --scenarios output/scenarios_run_04 --split evaluation --model output/rl_training_run_04/rl_model.json --output output/rl_evaluation/run_04
```

**run_02** (epsilon stays high, so the agent keeps exploring)

```bash
python incident_generator.py --seed 1 --training 200 --validation 40 --output output/scenarios_run_02
python train_rl.py --scenarios output/scenarios_run_02 --seed 42 --epsilon 0.90 --epsilon-decay 0.999 --output output/rl_training_run_02
python evaluate_rl.py --scenarios output/scenarios_run_02 --split validation --model output/rl_training_run_02/rl_model.json --output output/rl_evaluation/run_02
```

To evaluate an archived model without retraining, regenerate the matching scenarios (commands above) and point `--model` to `output/experiments/run_04/rl_model.json` (or `run_02_preview`).

## 9. Tests

```bash
python -m pytest -q
```

216 tests: data loading (skills, shifts), allocation, simulation, route/traffic model (including the cache), validator, statistics, RL agent (features, Q-update, epsilon-greedy), training and evaluation.