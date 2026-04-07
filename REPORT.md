# Sequential Instruction Tuning of a Small LLM with Judge-Based Evaluation

## Abstract

This project studies whether sequential fine-tuning improves structured JSON behavior without erasing general instruction-following ability. The pipeline uses a small student model, first fine-tuned on an Alpaca-style instruction dataset and then continued on a teacher-generated JSON instruct dataset. The central question is whether Stage 2 imitation learning improves structured-output reliability while preserving the gains from Stage 1, or whether catastrophic forgetting harms general capability.

This report is organized as a GitHub-blog-style write-up and is meant to be updated with final metrics from the UTSA HPC runs. The repository now includes the benchmark generator, the end-to-end training/evaluation pipeline, and a three-checkpoint summary script. Replace the placeholder values below with your measured checkpoint outputs before submission.

## 1. Methodology

### Student Model Choice

The default student model in this repository is `microsoft/Phi-3.5-mini-instruct`. I selected this class of model because it is compact enough for QLoRA-based post-training on a single GPU while still being strong enough to show meaningful changes after sequential alignment. A practical small model is important here because the assignment is about realistic post-training tradeoffs rather than maximal benchmark performance.

### Stage 1 Data

Stage 1 uses an Alpaca-style instruction-following corpus normalized into a consistent schema:

- `instruction`
- `input`
- `output`

The repository includes a preparation script that:

1. loads the source dataset,
2. normalizes each example,
3. removes format irregularities through schema enforcement,
4. splits out a held-out evaluation set, and
5. writes train/eval JSONL files for downstream training and evaluation.

### Stage 2 Data Construction Through Imitation Learning

Stage 2 uses teacher-generated JSON outputs across five structured-output task families:

1. JSON extraction from unstructured text
2. Schema-constrained generation
3. Exact-label classification with JSON output
4. JSON repair
5. Tool-call argument generation

The repository includes a deterministic generator that creates a full JSON benchmark seed file with 250 train prompts and 100 held-out evaluation prompts across the five required task families. Each seed prompt is then sent to a stronger teacher model, validated for JSON correctness, and stored as a training example in the same `instruction/input/output` schema used in Stage 1. Invalid JSON responses are discarded or regenerated.

### Training Design

Both training stages use QLoRA. The Stage 1 run fine-tunes the base student model on Alpaca-style instructions. The Stage 2 run resumes from the Stage 1 checkpoint and continues training on the teacher-generated JSON instruct dataset. This design makes it possible to measure retention versus forgetting directly by evaluating all checkpoints on both general and structured tasks.

### Teacher and Judge Models

The teacher and judge are configured as `Llama-3.1-70B-Instruct`-class models accessed through an OpenAI-compatible API. The teacher creates high-quality JSON demonstrations for supervised fine-tuning. The judge evaluates pairwise checkpoint outputs using a structured JSON rubric with dimensions for instruction following, correctness, clarity, completeness, structured-output validity, and hallucination risk. Response order is randomized before each judge call and remapped afterward to reduce ordering bias.

### UTSA HPC Setup

The repository includes example `sbatch` launch scripts for:

- Stage 1 fine-tuning
- Stage 2 fine-tuning
- Evaluation

These scripts are intended as reproducible launch points and should be adapted to the exact UTSA HPC modules, partitions, and allocation limits used for the final experiments.

## 2. Experiments

### Experimental Checkpoints

- Checkpoint 0: original untuned student model
- Checkpoint 1: post-Alpaca fine-tuning
- Checkpoint 2: post-JSON imitation fine-tuning

### Three-Checkpoint Comparison Table

Fill this table with the final measured values:

| Metric | Checkpoint 0 | Checkpoint 1 | Checkpoint 2 |
| --- | ---: | ---: | ---: |
| Alpaca judge win rate vs previous checkpoint | TODO | TODO | TODO |
| ROUGE-L on Alpaca eval | TODO | TODO | TODO |
| BERTScore F1 on Alpaca eval | TODO | TODO | TODO |
| Task completion rate on Alpaca eval | TODO | TODO | TODO |
| JSON validity rate | TODO | TODO | TODO |
| Schema compliance rate | TODO | TODO | TODO |
| JSON exact-match accuracy | TODO | TODO | TODO |
| Field-level F1 | TODO | TODO | TODO |

### Alpaca Evaluation

The Alpaca evaluation follows the assignment brief:

- held-out general instruction prompts,
- checkpoint inference on the same prompt set,
- pairwise judge comparison,
- automatic metrics using ROUGE and BERTScore,
- completion-rate and output-length summaries.

Use this section to insert:

- win/tie rates for Checkpoint 0 vs 1 and Checkpoint 1 vs 2,
- a table of ROUGE and BERTScore by checkpoint,
- a short interpretation of whether Stage 1 improved instruction following,
- a short interpretation of whether Stage 2 preserved those gains,
- and a by-category summary using the automatically generated `by_category` metrics.

### JSON Evaluation

The structured-output benchmark measures:

- JSON validity,
- schema compliance,
- exact-match accuracy,
- field-level F1,
- common failure modes,
- and per-task-type breakdowns generated automatically in the JSON summary.

Suggested final table:

| Task Type | Valid JSON | Schema Match | Exact Match | Notes |
| --- | ---: | ---: | ---: | --- |
| Extraction | TODO | TODO | TODO | TODO |
| Schema-constrained generation | TODO | TODO | TODO | TODO |
| Classification | TODO | TODO | TODO | TODO |
| JSON repair | TODO | TODO | TODO | TODO |
| Tool-call arguments | TODO | TODO | TODO | TODO |

### Ablation Study

At least one ablation is required. This repository is set up so you can vary either:

- Stage 2 epochs,
- Stage 2 learning rate,
- Stage 2 dataset size,
- or sequential training vs merged training.

Recommended ablation table:

| Ablation | JSON Exact Match | Alpaca ROUGE-L | Alpaca Judge Win Rate | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Stage 2 LR = 2e-5 | TODO | TODO | TODO | TODO |
| Stage 2 LR = 1e-5 | TODO | TODO | TODO | TODO |
| Stage 2 LR = 5e-6 | TODO | TODO | TODO | TODO |

Ready-to-run ablation configs are included in:

- `configs/ablations/stage2_lr_2e5.yaml`
- `configs/ablations/stage2_lr_5e6.yaml`
- `configs/ablations/stage2_epochs_1.yaml`

## 3. Analysis

### Forgetting vs Retention

The key analytical comparison is between Checkpoint 1 and Checkpoint 2 on the held-out Alpaca benchmark. Use this section to report:

- the absolute change in judge win rate,
- the change in ROUGE-L and BERTScore,
- which prompt categories regressed most,
- whether structured-output gains justified any observed degradation.

The helper script `scripts/build_three_checkpoint_summary.py` writes:

- `artifacts/summary/three_checkpoint_summary.json`
- `artifacts/summary/three_checkpoint_summary.md`

These files contain the three-checkpoint comparison table, Stage 1 -> Stage 2 deltas, and category-level forgetting summaries that can be pasted directly into this report.

Suggested interpretation questions:

1. Did Stage 2 substantially improve structured JSON reliability?
2. Did Stage 2 preserve general instruction-following performance?
3. If performance dropped, was the drop small and acceptable, or did it indicate meaningful catastrophic forgetting?
4. Which training settings most influenced the tradeoff?

### Qualitative Examples

Add at least one example in each category:

- regression after Stage 2
- stability after Stage 2
- improvement after Stage 2

Suggested format:

```text
Prompt:
...

Checkpoint 1:
...

Checkpoint 2:
...

Analysis:
...
```

## 4. Prompt Engineering

### Teacher Prompt Design

The teacher-generation prompt is designed to force strict JSON behavior by:

- explicitly banning prose,
- reinforcing schema adherence,
- requiring minimal correct outputs,
- and treating JSON validity as a hard constraint.

### Judge Prompt Design

The judge prompt asks for structured JSON output with scores on:

- instruction following,
- correctness,
- clarity,
- completeness,
- structured-output validity,
- hallucination risk.

This makes downstream aggregation reproducible and prevents free-form judge responses from becoming hard to analyze.

### Prompt Iteration Notes

Document prompt changes here after your experiments. Good examples include:

- adding stronger "JSON only" constraints after malformed teacher outputs,
- clarifying tie rules for the judge,
- tightening schema descriptions for extraction tasks,
- adding explicit fixed-label lists for classification prompts.

## 5. Conclusion

This experiment is designed to mirror a common real-world post-training workflow: broad instruction tuning followed by specialization with synthetic supervision from a stronger teacher. The final claim of the report should connect the measured results to the broader alignment question: whether sequential fine-tuning can add structured behavior without destroying existing capabilities. Once the final UTSA HPC runs are complete, replace the placeholder values in this document with measured results and update the conclusion accordingly.

## Appendix A: Final Prompt Templates

### Teacher JSON Generation Prompt

See:

- `prompts/teacher_json_generation.jinja2`

### Judge Pairwise Prompt

See:

- `prompts/judge_pairwise.jinja2`

### Student Formatting Prompt

See:

- `prompts/student_formatting_system.txt`
