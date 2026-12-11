# Reproduce run 03

Run from the repository root. Keep the original run_01 and run_02 unchanged.

```bash
python -m pip install pytest matplotlib
python -m pytest -q
python incident_generator.py --seed 1 --training 200 --validation 40 --evaluation 20 --demand-scale 1.0 --output output/scenarios_run_03
python train_rl.py --scenarios output/scenarios_run_03 --seed 42 --epsilon 0.90 --epsilon-decay 0.999 --checkpoint-every 25 --output output/experiments/run_03
python plot_training.py --run output/experiments/run_03
python evaluate_rl.py --scenarios output/scenarios_run_03 --split validation --model output/experiments/run_03/initial_model.json --output output/experiments/run_03/validation_initial
python evaluate_rl.py --scenarios output/scenarios_run_03 --split validation --model output/experiments/run_03/rl_model.json --output output/experiments/run_03/validation_final
python evaluate_rl.py --scenarios output/scenarios_run_03 --split evaluation --model output/experiments/run_03/initial_model.json --output output/experiments/run_03/evaluation_initial
python evaluate_rl.py --scenarios output/scenarios_run_03 --split evaluation --model output/experiments/run_03/rl_model.json --output output/experiments/run_03/evaluation_final
python -m pip freeze > output/experiments/run_03/requirements.txt
```

The initial model has tied zero Q-values and therefore uses seeded random tie-breaking, not the fixed A0 baseline. Both evaluations include the same fixed baseline. Compare initial and final RL on identical days. Use validation only for any model selection; do not tune on evaluation days. Checkpoints are frozen-policy snapshots, not exact resumable training states (RNG state is not saved). Training rewards include exploration and different daily demand, so a learning curve alone does not establish improved performance. The model stores final epsilon; initial_model.json stores initial epsilon. Generated days need not be committed. Keep fixed city files, code, seeds, manifest, history, model snapshots, plots and evaluation results. Copy this file into your repository and commit it. The original README describes historical runs; its statements about defaults, failing tests and validation-only support are superseded for run 03. No historical training history has been reconstructed.

The fixed `city/city_graph.json` must exist locally; it was absent in the supplied Gitingest export. If it is ignored by Git, explicitly include it in the submission or provide the original city input separately.
