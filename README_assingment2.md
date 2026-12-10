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
- `pytest` and its dependencies are needed for the automated tests. The archived dependency versions are listed in `requirements.txt` and `experiments/run_01/requirements.txt`.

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
python assignment2_files/generate_day.py --seed 42 --day 0 --split training --demand-scale 1.0 --output Days/day0.csv
python run.py assignment2_files/city --incidents Days/day0.csv --output output/day0
```

The baseline run writes `plan.json` and `statistics.txt` to the chosen output directory. The incident generator refuses to overwrite an existing incident file unless explicitly requested. Use a fresh output path when repeating generation. Run all commands from the repository root; use `python3` if necessary.

## Repository structure

```text
ERS_assignment/
  assignment1_files/          Original Assignment 1 scenarios
  assignment2_files/
    city/                     Fixed city, responder roster and road inputs
    demand_process.py         Incident demand generation
    incident_generator.py     Batch scenario generation and release interface
    generate_day.py           Incident-only CSV generator
    Scenarios/                Generated training and validation days (ignored)
  src/
    application.py            Application orchestration
    data_loader.py            Scenario and shift loading
    duty.py                   Skill and duty checks
    road_reasoning.py         Bayesian road-condition estimates
    traffic_model.py          Hidden Markov Model for traffic
    route_planner.py          A* routing and road costs
    responder_allocator.py    Constraint-based team allocation
    simulation.py             Event-based simulation and RL integration
    rl_agent.py               Approximate Q-learning, features, model I/O
    statistics.py             Performance metrics
    validator.py              Plan validation
  tests/                      Automated tests
  experiments/run_01/         Archived training and evaluation artifacts
    rl_model.json             Learned weights and model configuration
    training_history.jsonl    Per-episode rewards, weights and metrics
    splits.csv                Training/validation scenario manifest
    evaluation_summary.json   Aggregate baseline/RL results
    evaluation_days.json      Detailed paired daily results
    evaluation_days.csv       Tabular daily results
    requirements.txt          Archived dependency versions
  run.py                      Baseline command-line entry point
  train_rl.py                 RL training entry point
  evaluate_rl.py              Frozen evaluation entry point
  requirements.txt            Test dependencies
  README.md
```

## AI methods and design decisions

### Retained components from Assignment 1

Bayesian reasoning estimates road-condition probabilities from weather and road reports. The HMM estimates and predicts traffic levels. A* uses expected road travel costs to find routes. The CSP allocator uses priority-aware ordering, a greedy initial solution, backtracking and bounded branch-and-bound search. Its objective prioritizes total served priority weight, then weighted response time. The search limit means optimality is not always established.

### Multi-skill allocation and shifts

Responder capabilities and incident requirements are represented as sets of skills. The allocator constructs inclusion-minimal teams covering all required skills. Team members are dispatched simultaneously. Work begins when the last required team member arrives, and the team remains busy until the work finishes. The incident deadline is evaluated using the last team arrival.

Duty and availability are separate conditions. A responder can be free but off duty. Shifts are half-open intervals `[shift_start, shift_end)`. The allocator requires the assignment to fit within one shift, including work time; overtime is not modelled. Scenarios without a shift file retain legacy always-on-duty behaviour.

### Incident releases

The supplied generator produces 12-hour incident days for a fixed city. The simulation replays CSV incidents in timestamp order. Its event scheduler can advance to the next release, but allocation and feature extraction only receive released pending incidents. Each day starts from fresh responder state.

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

| Training parameter | Value |
| --- | ---: |
| Learning rate (alpha) | 0.01 |
| Discount factor (gamma) | 0.90 |
| Initial epsilon | 0.30 |
| Minimum epsilon | 0.05 |
| Epsilon decay per day | 0.98 |
| Initial learnable weights | 0 |
| Agent random seed | 42 |
| Training episodes | 96 |
| Validation days | 24 |

The discount applies per decision, not per second. The agent's random generator also resolves equal Q-values. No fitted scaler is used; preprocessing consists of the fixed feature definitions and normalization constants above.

## Reproducing generation, training and frozen evaluation

### 1. Generate the same days

```bash
python assignment2_files/incident_generator.py --seed 42 --training 96 --validation 24 --demand-scale 1.0 --output assignment2_files/Scenarios
```

This produces `Scenario1`–`Scenario96` for training, `Scenario97`–`Scenario120` for validation, and `splits.csv`. The generator seed, split, zero-based day index and demand scale determine the incident stream. Keep the supplied fixed city files unchanged. Generated scenarios are not required in Git; the generator and fixed inputs are.

If the output already exists, use a fresh directory or deliberately add `--overwrite` to regenerate the same batch. The archived `experiments/run_01/splits.csv` records the split membership.

### 2. Reproduce training

```bash
python train_rl.py --scenarios assignment2_files/Scenarios --seed 42 --output output/rl_training
```

The script reads only training rows from `splits.csv` in manifest order. Each day is one episode. The simulation and reward tracking reset between episodes while the weights and agent RNG are retained. Epsilon decays after each episode. The script writes:

- `output/rl_training/rl_model.json`: final learned weights, hyperparameters, action definitions, feature names, rewards and normalization constants.
- `output/rl_training/training_history.jsonl`: per-episode rewards, epsilon, metrics, action counts and learned weights.

The saved epsilon is the final training epsilon, not the initial epsilon. Training starts with the defaults in `src/rl_agent.py` and the explicit seed above. The archived model is already trained; it is not necessary to repeat training to evaluate it.

### 3. Evaluate the archived frozen model

```bash
python evaluate_rl.py --scenarios assignment2_files/Scenarios --model experiments/run_01/rl_model.json --output output/rl_evaluation
```

To evaluate the newly reproduced model instead:

```bash
python evaluate_rl.py --scenarios assignment2_files/Scenarios --model output/rl_training/rl_model.json --output output/rl_evaluation_retrained
```

The evaluation script uses only validation rows from `splits.csv`. Baseline and RL run on the same days. The agent loads the saved weights and configuration, initializes its random generator using the saved seed (42), sets epsilon to zero and disables learning updates. The script checks that weights and epsilon remain unchanged after each paired day. Random tie-breaking between equally valued actions remains possible but uses the seeded RNG.

The evaluation produces `evaluation_summary.json`, `evaluation_days.json` and `evaluation_days.csv`. Compare these with the archived files in `experiments/run_01/`. The `model` path in the summary can differ depending on which checkpoint was loaded.

Both scripts support `--limit N` for smaller debugging runs. Omit this option to reproduce the full archived experiment. The reported comparison uses validation days, not a separate final held-out evaluation split.

## Validation and testing

```bash
python -m pytest -q
```

The tests cover probabilistic inference, traffic, routing, skill and shift constraints, simulation timing, validation, feature extraction, RL updates, model persistence, training and frozen evaluation. The inspected submission passed 214 tests under Python 3.13.5 and pytest 9.0.2. Run the tests on the checked-out revision to obtain the actual count.

The baseline application validates its plan against the implemented constraints. The RL training and evaluation scripts call the simulator and statistics functions directly; the aggregate evaluation is not an independent validation of every plan. The model uses expected rather than realized travel times.

## Archived experiment results

These values are taken from `experiments/run_01/evaluation_summary.json` (24 validation days). They are archived results, not a new experiment performed for this README.

| Metric | Baseline | Frozen RL |
| --- | ---: | ---: |
| Total incidents | 9,789 | 9,789 |
| Deadlines met | 6,936 | 6,926 |
| Deadlines missed | 2,853 | 2,863 |
| Deadlines met (%) | 70.86% | 70.75% |
| Mean response time | 509.84 s | 511.97 s |
| Critical deadlines met | 469 / 1,380 | 483 / 1,380 |
| High deadlines met | 1,877 / 2,773 | 1,853 / 2,773 |
| Medium deadlines met | 3,172 / 3,905 | 3,169 / 3,905 |
| Low deadlines met | 1,418 / 1,731 | 1,421 / 1,731 |
| Total reward | 4,083 | 4,063 |

Unhandled incidents count as missed deadlines and are excluded from mean response time. The archived RL run met 10 fewer deadlines overall, while meeting 14 more critical deadlines. The action counts were A0: 29, A1: 6,612, A2: 161. These descriptive results do not establish statistical significance or generalization to other workloads.

## Known limitations

- The RL policy selects among three fixed priority strategies; it cannot directly choose individual responders, reserve future resources or reposition idle responders.
- The linear feature representation loses information about incident priorities, geography, team synchronization and future availability. Different situations may have the same features.
- The reward treats each incident equally, regardless of priority, and does not directly optimize response time.
- The discount is per decision step even though elapsed simulation time varies between decisions.
- Travel times are model estimates, not measured outcomes. The allocator's bounded search does not bound all team enumeration or route calculations.
- The archived evaluation uses the validation split. No independent held-out evaluation is claimed here.
- Full retraining and frozen evaluation should be rerun to verify the archived results on the submitted revision.

## Reproducibility artifacts

Keep `experiments/run_01/` in version control, including the trained model, history, split manifest, dependency versions and evaluation files. Keep the generation, training and evaluation scripts and fixed city data. Generated scenario folders and temporary outputs can be regenerated and are excluded through `.gitignore`.

The project report contains the design rationale, experimental interpretation, limitations, proposed improvements and LLM collaboration disclosure.