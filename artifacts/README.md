# Artifacts

This directory is where the pipeline writes reproducible outputs:

- `baseline_outputs/`: inference outputs from the untuned student model
- `checkpoint_1_outputs/`: inference outputs after Stage 1 Alpaca tuning
- `checkpoint_2_outputs/`: inference outputs after Stage 2 JSON tuning
- `judge_scores/`: pairwise LLM-as-a-Judge decisions
- `training_logs/`: HPC training and evaluation job logs
- `summary/`: aggregated checkpoint metrics, judge summaries, plots, qualitative examples, and the final three-checkpoint report summary

Prediction folders also receive `*.metadata.json` sidecars recording the model path, prompt file, generation settings, and number of predictions for each inference run.

For the final submission, each trained checkpoint folder also includes a compact manifest:

- `checkpoint_1_outputs/checkpoint_manifest.json`
- `checkpoint_2_outputs/checkpoint_manifest.json`

The global artifact manifest is `summary/submission_manifest.json`.

The repository tracks the directory structure so generated artifacts have a stable location. Populate these folders by running the training and evaluation pipeline before final submission.
