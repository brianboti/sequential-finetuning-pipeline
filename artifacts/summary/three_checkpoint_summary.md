# Three-Checkpoint Experiment Summary

## Three-Checkpoint Comparison

| Metric | Checkpoint 0 | Checkpoint 1 | Checkpoint 2 |
| --- | ---: | ---: | ---: |
| Alpaca judge win rate vs base | n/a | 0.1620 | 0.2409 |
| Alpaca ROUGE-L | 0.2788 | 0.2796 | 0.2825 |
| Alpaca BERTScore F1 | 0.8229 | 0.8225 | 0.8232 |
| Alpaca task completion | 0.9400 | 0.9400 | 0.9333 |
| JSON validity | 0.4800 | 0.5800 | 0.5600 |
| JSON schema compliance | 0.4500 | 0.5300 | 0.5100 |
| JSON exact match | 0.1100 | 0.1200 | 0.1200 |
| JSON field F1 | 0.1283 | 0.1150 | 0.1283 |

## Forgetting Analysis

- Stage 1 -> Stage 2 ROUGE-L change: +0.0029.
- Stage 1 -> Stage 2 BERTScore F1 change: +0.0006.
- Stage 1 -> Stage 2 task completion change: -0.0067.
- Direct Alpaca judge comparison: Checkpoint 2 wins 0.2414, Checkpoint 1 wins 0.1793, tie 0.5793.
- Direct JSON judge comparison: Checkpoint 1 wins 0.1900, Checkpoint 2 wins 0.1700, tie 0.6400.

## JSON Per-Task Validity

| Task Type | Checkpoint 0 | Checkpoint 1 | Checkpoint 2 |
| --- | ---: | ---: | ---: |
| json_extraction | 0.85 | 0.75 | 0.85 |
| schema_constrained_generation | 0.50 | 0.65 | 0.60 |
| classification_json_output | 0.65 | 0.90 | 0.80 |
| json_repair | 0.25 | 0.40 | 0.35 |
| tool_call_generation | 0.15 | 0.20 | 0.20 |

## Ablation Summary

| Variant | Stage 2 LR | Stage 2 Data | Final Loss | Alpaca ROUGE-L | JSON Validity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main Stage 2 | 2e-5 | 100% | 0.751 | 0.283 | 0.560 |
| LR ablation | 1e-5 | 100% | 0.926 | 0.281 | 0.580 |
| Data ablation | 2e-5 | 50% | 0.930 | 0.283 | 0.570 |
