# Emergency Response System (ERS)

Artificial Intelligence Practicum — University of Antwerp  
Student: Eray Ayyildiz (s0243673)  
Assignment 2 — Multiple Skills, Shifts and Reinforcement Learning

## Overview

This project extends the emergency response system from Assignment 1 with multi-skill incidents, responder shifts, generated incident days and an approximate Q-learning agent. The existing Bayesian road model, Hidden Markov Model (HMM), A* routing and constraint-based allocation remain in use. The adapted baseline uses fixed priority weights; the RL policy selects between three predefined sets of priority weights for the same allocator.

Incidents become available at their timestamps. The planner and RL agent use only released incidents and public information, not future incident rows, generator seeds or hidden demand patterns.

Processing pipeline:

`Generated incidents + fixed city -> Bayesian road model + HMM traffic model -> A* routing -> feasible responder teams -> baseline or RL priority strategy -> CSP allocation -> simulation and statistics`

## Requirements

- Python 3.10 or later (Python 3.13 recommended for the archived test environment dependencies).
- The simulator, generator and RL implementation use the Python standard library.
- `pytest` and its dependencies are needed for the automated tests. The archived dependency versions are listed in `requirements.txt` and `output/experiments/run_01/requirements.txt`.

## Quick start

From the project root:

```bash
git clone https://github.com/y2llow/ERS_assignment.git
cd ERS_assignment
python -m pip install -r requirements.txt
python -m pytest -q
```

To generate and run a single baseline day:

```bash
python generate_day.py --seed 42 --day 0 --split training --demand-scale 1.0 --output output/days/day0.csv
python run.py city --incidents output/days/day0.csv --output output/day0
```

The baseline run writes `plan.json` and `statistics.txt` to the chosen output directory. `generate_day.py` refuses to overwrite an existing CSV; use a fresh path. For a complete scenario, `incident_generator.py` supports `--overwrite` explicitly. Run all commands from the repository root; use `python3` if necessary.

## Repository structure

```text
ERS_assignment_AI/
├── README.md
├── requirements.txt
├── run.py                  # Run the adapted baseline (Assignment 1 or 2)
├── generate_day.py         # Generate only incidents.csv
├── incident_generator.py   # Generate complete scenarios / batches
├── train_rl.py              # Train approximate Q-learning
├── evaluate_rl.py           # Compare baseline and frozen RL
├── assignment1_files/      # Original three scenarios (also used by tests)
├── city/                   # Fixed Assignment 2 input files
├── src/                    # Simulation and AI implementation
├── tests/                  # Existing automated tests
├── docs/plan.txt            # Original RL design notes
└── output/
    ├── scenarios/          # Generated 200/40 dataset supplied in the ZIP
    ├── experiments/
    │   ├── run_01/         # Archived 96/24 experiment
    │   └── run_02/         # Archived 200/40 experiment
    ├── plan.json           # Previous baseline output
    └── statistics.txt
```

New training and evaluation runs write to `output/rl_training/` and `output/rl_evaluation/` by default. `evaluate_rl.py` defaults to the new training checkpoint at `output/rl_training/rl_model.json`; to evaluate an archived checkpoint before retraining, supply `--model` as shown below. All other generated data can also live under `output/`. The archive directories are kept in Git; regenerated outputs and scenarios are ignored.

## Assignment 1 — original baseline

Run the original scenarios with the same adapted simulator (no shifts file means always on duty):

```bash
python run.py assignment1_files/Scenario1 --output output/assignment1/scenario1
python run.py assignment1_files/Scenario2 --output output/assignment1/scenario2
python run.py assignment1_files/Scenario3 --output output/assignment1/scenario3
```

`python run.py` defaults to the first original scenario and writes directly into `output/`. The simulator uses Bayesian road-condition reasoning, HMM traffic prediction, A* routing and CSP allocation, then validates the resulting plan and computes statistics. Each `plan.json` entry describes one responder assignment (`responder_id`, `incident_id`, `path`, `time`, where time is departure in seconds). The validator checks constraints against the model; it does not establish real-world travel accuracy.

## Assignment 2 — implementation

| Module in `src/` | Responsibility |
| --- | --- |
| `data_loader.py` | Read and validate scenario files and shifts |
| `demand_process.py` | Internal demand generation used by the root generator |
| `road_reasoning.py` | Bayesian road-status estimates |
| `traffic_model.py` | HMM traffic filtering and prediction |
| `route_planner.py` | A* routing with expected travel costs |
| `duty.py` | Skill and duty checks |
| `responder_allocator.py` | Feasible teams and bounded CSP allocation |
| `simulation.py` | Event scheduling, incident releases, RL integration |
| `rl_agent.py` | Features, Q-values, learning, rewards and model persistence |
| `application.py` | Baseline pipeline and output writing |
| `validator.py` / `statistics.py` | Plan validation and performance metrics |

### Retained components from Assignment 1

Bayesian reasoning estimates road-condition probabilities from weather and road reports. The HMM estimates and predicts traffic levels. A* uses expected road travel costs to find routes. The CSP allocator uses priority-aware ordering, a greedy initial solution, backtracking and bounded branch-and-bound search. Its objective prioritizes total served priority weight, then weighted response time. The search limit means optimality is not always established.

### Multi-skill allocation and shifts

Responder capabilities and incident requirements are represented as sets of skills. The allocator constructs inclusion-minimal teams covering all required skills. Team members are dispatched simultaneously. Work begins when the last required team member arrives, and the team remains busy until the work finishes. The incident deadline is evaluated using the last team arrival.

Duty and availability are separate conditions. A responder can be free but off duty. Shifts are half-open intervals `[shift_start, shift_end)`. The allocator requires the assignment to fit within one shift, including work time; overtime is not modelled. Scenarios without a shift file retain legacy always-on-duty behaviour.

### Incident releases

The supplied generator produces 12-hour incident days for a fixed city. The simulation replays CSV incidents in timestamp order. Its event scheduler can advance to the next release, but allocation and feature extraction only receive released pending incidents. Each day starts from fresh responder state. The fixed city contains the graph, responder roster, shifts, road reports, observed traffic and probability tables. The generator also exposes `IncidentGenerator.release_until(t)`, which returns each incident once when its timestamp is reached. The simulation currently uses CSV replay, not that online generator interface.

### Approximate Q-learning

The agent chooses an allocation strategy rather than assigning individual responders or calculating routes itself. Each action supplies priority weights to the existing CSP allocator. The action is selected when feasible allocation options exist.

| Action | Critical | High | Medium | Low |
| --- | ---: | ---: | ---: | ---: |
| A0 — baseline | 10 | 10 | 3 | 1 |
| A1 — priority focused | 20 | 10 | 3 | 1 |
| A2 — balanced | 4 | 3 | 2 | 1 |

The Q-value is a linear combination of seven state features with separate weights per action (21 learnable parameters). The features are:

| Feature | Definition |
| --- | --- |
| Bias | Constant 1 |
| Availability | Free on-duty responders divided by on-duty responders |
| Workload | Pending incident count divided by 20, clipped to [0, 1] |
| Travel time | Mean normalized shortest estimated travel time from an available responder sharing a required skill; clipped per incident using 1800 seconds, with 1 for no reachable suitable responder |
| Urgency | Fraction of pending incidents with 0–300 seconds remaining before their deadline |
| Skill coverage | Fraction of pending incidents whose required skills are present among available responders |
| Time | Current simulation time divided by 86400, clipped to [0, 1] |

Empty denominators produce zero. Skill coverage and travel time are approximate features, not guarantees of feasible complete teams. Actual allocation constraints remain the responsibility of the CSP allocator.

The agent uses epsilon-greedy exploration during training and approximate Q-learning updates based on the temporal-difference error. A deadline met yields +1 and a missed deadline yields -1. Each incident is counted once, including incidents left unhandled at the end. Rewards accumulate between decisions. The terminal update uses zero future Q-value.

For state features `f_i(s)` and action-specific weights `w[a,i]`, the agent computes `Q(s,a) = sum_i w[a,i] * f_i(s)`. At the next decision it computes `delta = reward + gamma * max Q(s_next,a_next) - Q(s,a)` and updates only the selected action's weights by `alpha * delta * f_i(s)`. At the terminal update the future value is zero. Epsilon-greedy selection explores with probability epsilon during training, otherwise selects a maximum-Q action (seeded random tie-breaking). The discount applies per decision, not per second. There is no fitted scaler; the feature normalization constants are stored with the model.

## Experiments and reproduction

Two distinct experiments were supplied in the original ZIP. Their artifacts are preserved separately, without changing their learned weights or historical results.

| Setting | Run 01 | Run 02 |
| --- | ---: | ---: |
| Generator seed | 42 (documented; all day counts match) | 1 (verified against all 240 supplied days) |
| Agent seed | 42 | 42 |
| Training / validation days | 96 / 24 | 200 / 40 |
| Demand scale | 1.0 | 1.0 (verified) |
| Alpha | 0.01 | 0.01 |
| Gamma | 0.90 | 0.90 |
| Initial epsilon | 0.30 | 0.90 |
| Minimum epsilon | 0.05 | 0.05 |
| Epsilon decay | 0.98 | 0.999 |
| Final saved epsilon | 0.05 | 0.736784 |

Current `RLAgent()` defaults match run 02's exploration settings; its constructor seed is 41, whereas `train_rl.py` defaults to seed 42. The archived runs both used seed 42 for the agent. Initial epsilon is recorded in the first training-history row; the model JSON stores final epsilon.

### Run 02 — 200 training days and 40 validation days

The supplied ZIP already includes this dataset at `output/scenarios/`. Skip generation if it exists. Otherwise generate it with:

```bash
python incident_generator.py --seed 1 --training 200 --validation 40 --demand-scale 1.0 --output output/scenarios
```

Evaluate the saved policy directly, without retraining:

```bash
python evaluate_rl.py --scenarios output/scenarios --model output/experiments/run_02/rl_model.json --output output/rl_evaluation/run_02_archived
```

To reproduce training and then evaluate the new model:

```bash
python train_rl.py --scenarios output/scenarios --seed 42 --epsilon 0.90 --epsilon-decay 0.999 --output output/rl_training
python evaluate_rl.py --scenarios output/scenarios --model output/rl_training/rl_model.json --output output/rl_evaluation
```

### Run 01 — 96 training days and 24 validation days

Use a separate directory to avoid mixing or overwriting run 02. The generator seed and scale are from the earlier README; the full run 01 input dataset was not included in the ZIP. Regeneration with seed 42 matches all 96 training and 24 validation incident counts in the archive; this does not prove that the absent original CSVs were byte-identical.

```bash
python incident_generator.py --seed 42 --training 96 --validation 24 --demand-scale 1.0 --output output/scenarios_run_01
python evaluate_rl.py --scenarios output/scenarios_run_01 --model output/experiments/run_01/rl_model.json --output output/rl_evaluation/run_01_archived
```

To retrain with the earlier exploration settings rather than the current defaults:

```bash
python train_rl.py --scenarios output/scenarios_run_01 --seed 42 --epsilon 0.30 --epsilon-decay 0.98 --output output/rl_training_run_01
python evaluate_rl.py --scenarios output/scenarios_run_01 --model output/rl_training_run_01/rl_model.json --output output/rl_evaluation/run_01_retrained
```

Both scripts support `--limit N` for quick checks. Use new output paths for new runs. The batch generator writes `splits.csv` and complete scenarios; by default it targets `output/scenarios`, or `output/quickstart/Scenario1` in single-day mode. It refuses to overwrite existing scenario files unless `--overwrite` is supplied. When generating a different batch, use a new directory.

Training reads only the training split, resets the simulation and reward tracking each episode, retains the weights and RNG, and decays epsilon after each day. Evaluation runs baseline and frozen RL on the same validation days, disables exploration and learning, and checks that weights and epsilon remain unchanged. The RNG can still resolve ties. The evaluation CLI currently accepts validation rows only, not the generator's separate evaluation split.

### Output files

Each archived experiment contains:

- `rl_model.json`: learned weights, actions, features, hyperparameters, rewards and normalization constants.
- `training_history.jsonl`: per-episode rewards, epsilon, metrics, action counts and learned weights.
- `splits.csv`: scenario-to-split manifest.
- `evaluation_summary.json`: aggregated paired metrics and differences.
- `evaluation_days.json` / `evaluation_days.csv`: per-day results.

Run 01 additionally includes the archived dependency manifest. The model path embedded in historical summary JSON files records the original run location; use the new archive paths in the commands above. Both archive directories should remain in version control. The supplied 240 scenario folders can be regenerated exactly from seed 1 and need not be committed.

### Archived results (not new measurements)

| Metric | Run 01 baseline | Run 01 RL | Run 02 baseline | Run 02 RL |
| --- | ---: | ---: | ---: | ---: |
| Total incidents | 9,789 | 9,789 | 16,355 | 16,355 |
| Deadlines met | 6,936 | 6,926 | 11,556 | 11,562 |
| Deadlines met (%) | 70.86 | 70.75 | 70.66 | 70.69 |
| Mean response time (s) | 509.84 | 511.97 | 514.63 | 515.51 |
| Critical deadlines met | 469 | 483 | 838 | 868 |
| Total reward | 4,083 | 4,063 | 6,757 | 6,769 |

Source: each archive's `evaluation_summary.json`. Run 01 RL action counts: A0=29, A1=6,612, A2=161. Run 02: A0=0, A1=0, A2=11,392. The runs use different days and exploration settings, so their absolute results are not a controlled comparison of hyperparameters. Unhandled incidents count as missed and are excluded from mean response time. Neither run establishes statistical significance or independent held-out performance.

## Validation and tests

```bash
python -m pytest -q
```

The original tests were left unchanged. With Python 3.13.5 and pytest 9.0.2, the original ZIP had 211 passing and 3 failing tests: `test_hyperparameters`, `test_epsilon_decay`, and `test_training_loop`. They expect epsilon 0.30 / decay 0.98 (run 01) but the current agent uses 0.90 / 0.999 (run 02). The refactor deliberately preserves those defaults. After restructuring, the same 211 tests passed and the same three failed. All three original Assignment 1 scenarios produced byte-identical plan and statistics files before and after the restructuring. A two-day smoke test (seed 42, demand scale 0.1, one training day and one validation day) completed generation, baseline plan validation, training and frozen evaluation. The first supplied run 02 validation day (Scenario201) was rerun with the archived model and exactly matched the archived daily JSON metrics. Full retraining and full evaluation were not rerun. The baseline validates its plan; RL training and evaluation call simulation and statistics directly, not the independent plan validator for each day.

## Known limitations

- The RL policy selects among three fixed priority strategies; it cannot directly choose individual responders, reserve future resources or reposition idle responders.
- The linear feature representation loses information about incident priorities, geography, team synchronization and future availability. Different situations may have the same features.
- The reward treats each incident equally, regardless of priority, and does not directly optimize response time.
- The discount is per decision step even though elapsed simulation time varies between decisions.
- Travel times are model estimates, not measured outcomes. The allocator's bounded search does not bound all team enumeration or route calculations.
- Both archived evaluations use the validation split. No independent held-out evaluation is claimed here.
- Full retraining and frozen evaluation should be rerun to verify the archived results on the submitted revision.

## Submission notes

The report is separate from this README. Document your actual experiments, limitations and LLM assistance as required by the assignment. `docs` retains the original design notes; it is historical and not the authority for current hyperparameters. Use the saved configuration and source code for the actual implementation.
