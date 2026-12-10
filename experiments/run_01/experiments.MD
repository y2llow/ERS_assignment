# Experiment 01 — Approximate Q-learning

## Configuration

- Algorithm: Approximate Q-learning
- Exploration: Epsilon-greedy
- Training episodes: 96
- Validation episodes: 24
- Generator seed: 42
- RL seed: 42
- Demand scale: 1.0
- Initial feature weights: 0.0

The complete experiment configuration is stored in `experiment_config.json`.

## Reproduction

Run the following commands from the project root.

### 1. Install dependencies

```bash
python -m pip install -r experiments/run_01/requirements.txt
```

### 2. Generate scenarios

```bash
python assignment2_files/incident_generator.py \
    --seed 42 \
    --training 96 \
    --validation 24 \
    --demand-scale 1.0 \
    --output assignment2_files/Scenarios
```

### 3. Train the RL agent

```bash
python train_rl.py \
    --scenarios assignment2_files/Scenarios \
    --seed 42 \
    --output output/rl_training
```

### 4. Evaluate the frozen model

```bash
python evaluate_rl.py \
    --scenarios assignment2_files/Scenarios \
    --model experiments/run_01/rl_model.json \
    --output output/rl_evaluation
```

During evaluation, epsilon is set to zero and learning updates are disabled. The baseline and RL policy are evaluated on identical validation scenarios.

## Saved artifacts

- `rl_model.json`: learned weights and model configuration.
- `training_history.jsonl`: training statistics and weight history.
- `evaluation_summary.json`: aggregated evaluation results.
- `evaluation_days.json`: detailed daily evaluation results.
- `evaluation_days.csv`: daily performance metrics.
- `splits.csv`: training and validation split.
- `experiment_config.json`: experimental configuration.
- `requirements.txt`: Python dependencies.

Generated scenario folders can be reproduced using the generation command and do not need to be committed to the repository.