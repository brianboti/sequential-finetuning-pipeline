# Sequential Instruction Tuning of a Small LLM with Judge-Based Evaluation

## Abstract

This project studies whether a small language model can gain reliable structured JSON behavior through sequential fine-tuning without losing the general instruction-following gains from an earlier Alpaca-style tuning stage. The system first fine-tunes `microsoft/Phi-3.5-mini-instruct` on broad instruction-following examples, then continues training from that adapter on a teacher-generated JSON instruction dataset. The final evaluation compares the base model, the Stage 1 model, and the Stage 2 model on both general Alpaca prompts and structured JSON prompts.

The core question is whether Stage 2 imitation learning improves JSON validity, schema compliance, and exact-match behavior while preserving Stage 1 general capability, or whether the second stage causes measurable catastrophic forgetting.

## 1. Methodology

### Student Model Choice

The student model is `microsoft/Phi-3.5-mini-instruct`. I selected it because it is small enough for QLoRA-based fine-tuning on limited GPU resources while still being capable enough to show meaningful changes after post-training. This makes it a practical fit for UTSA HPC and for the assignment's focus on sequential alignment rather than raw model scale.

### Stage 1 Data: Alpaca-Style Instruction Tuning

Stage 1 uses `yahma/alpaca-cleaned`, a cleaned Alpaca-style instruction-following dataset configured in `configs/experiment.yaml`. The preparation script normalizes records into:

- `instruction`
- `input`
- `output`

It removes malformed examples, assigns prompt categories for later forgetting analysis, shuffles deterministically, and writes separate train/eval JSONL files. The default held-out Alpaca eval split contains 150 prompts and is never used for training.

### Stage 2 Data: Teacher-Generated JSON Imitation

Stage 2 uses a JSON instruction dataset produced through black-box imitation learning. The repo includes a deterministic seed generator that creates prompts across all five required task families:

- JSON extraction from unstructured text
- Schema-constrained generation
- Exact-label classification with JSON output
- JSON repair
- Tool-call argument generation

Each seed prompt contains an instruction, optional input, schema, task type, split marker, and reference output. The default generator creates 1,000 Stage 2 train prompts and 100 held-out JSON eval prompts, balanced across the five task families. For the measured run, the teacher-generation stage retained 981 validated training examples after rejecting invalid generations. Each training seed prompt is sent to a stronger teacher model such as `llama-3.3-70b-instruct-awq` or `Llama-3.1-70B-Instruct`. The teacher response is parsed, validated, canonicalized into strict JSON, and saved as the supervised fine-tuning target. If the teacher output cannot be parsed as JSON, it is discarded and regenerated.

This is imitation learning rather than classical distillation: the student never receives teacher logits or a KL objective. It learns only from final teacher text outputs using standard supervised fine-tuning.

### Training Design

Both stages use QLoRA. Stage 1 trains the base student model on Alpaca-style examples and saves a LoRA adapter checkpoint. Stage 2 loads the Stage 1 adapter as a trainable PEFT model and continues training on the teacher-generated JSON data. This sequential setup directly tests retention versus forgetting because the same held-out Alpaca and JSON suites are evaluated at all three checkpoints.

Default hyperparameters:

| Setting | Value |
| --- | --- |
| Student model | `microsoft/Phi-3.5-mini-instruct` |
| Stage 1 learning rate | `2e-5` |
| Stage 2 learning rate | `2e-5` |
| Stage 1 epochs | `3` |
| Stage 2 epochs | `2` |
| LoRA rank | `16` |
| LoRA alpha | `32` |
| LoRA dropout | `0.05` |
| LoRA target modules | `all-linear` |
| Max sequence length | `1024` |
| Batch size | `4` per device |
| Gradient accumulation | `4` |
| Scheduler / warmup | cosine / `0.03` |

### Teacher and Judge Models

The teacher and judge are configured as strong 70B-class instruction models through an OpenAI-compatible API. The current config uses `llama-3.3-70b-instruct-awq`, which is comparable to the assignment's suggested Llama 3.1 70B teacher/judge. The teacher creates JSON demonstrations for Stage 2 training. The judge compares checkpoint outputs using a structured rubric with scores for instruction following, correctness, clarity, completeness, structured-output validity, and hallucination risk. Response order is randomized before each judge call and mapped back afterward to reduce ordering bias.

### UTSA HPC Setup

The repository includes Slurm scripts for Stage 1 training, Stage 2 training, and evaluation:

- `hpc/stage1_train.sbatch`
- `hpc/stage2_train.sbatch`
- `hpc/eval.sbatch`

These scripts install dependencies, run the relevant pipeline stage, and write logs under `artifacts/training_logs/`. Cluster-specific partition names, modules, accounts, and wall-clock limits should be adjusted before submission.

## 2. Experiments

### Experimental Checkpoints

| Checkpoint | Description |
| --- | --- |
| Checkpoint 0 | Untuned base student model |
| Checkpoint 1 | Student after Stage 1 Alpaca QLoRA |
| Checkpoint 2 | Student after Stage 2 JSON imitation QLoRA |

### Three-Checkpoint Comparison

| Metric | Checkpoint 0 | Checkpoint 1 | Checkpoint 2 |
| --- | ---: | ---: | ---: |
| Alpaca judge win rate vs base | n/a | 16.2% | 24.1% |
| ROUGE-L on Alpaca eval | 0.2788 | 0.2796 | 0.2825 |
| BERTScore F1 on Alpaca eval | 0.8229 | 0.8225 | 0.8232 |
| Task completion rate on Alpaca eval | 94.0% | 94.0% | 93.3% |
| JSON validity rate | 48.0% | 58.0% | 56.0% |
| Schema compliance rate | 45.0% | 53.0% | 51.0% |
| JSON exact-match accuracy | 11.0% | 12.0% | 12.0% |
| Field-level F1 | 0.1283 | 0.1150 | 0.1283 |

The direct Checkpoint 1 vs Checkpoint 2 Alpaca judge comparison reported Checkpoint 2 winning 24.1%, Checkpoint 1 winning 17.9%, and ties at 57.9% over 145 successfully judged prompts. This is the key result: the second stage did not cause catastrophic forgetting. Instead, general instruction-following was preserved and slightly improved by the judge signal.

### Alpaca Evaluation

The Alpaca evaluation used 150 held-out general instruction prompts. Automatic metrics were very stable across checkpoints: ROUGE-L moved from 0.2788 to 0.2796 to 0.2825, and BERTScore stayed near 0.823 throughout. The base model was already a strong instruction-following model, so the automatic metric deltas are small.

The judge provides the more sensitive signal. For Checkpoint 0 vs Checkpoint 1, Checkpoint 1 won 16.2%, Checkpoint 0 won 27.5%, and 56.3% were ties. For Checkpoint 1 vs Checkpoint 2, Checkpoint 2 won 24.1%, Checkpoint 1 won 17.9%, and 57.9% were ties. The high tie rates show that the checkpoints are close, but the Stage 2 model is not worse on general instruction following.

### JSON Evaluation

The structured-output benchmark contains 100 held-out JSON prompts spanning all five required task families. Metrics include JSON validity, schema compliance, exact match, field-level precision, field-level recall, field-level F1, extraction-only field-level F1, and an error taxonomy for invalid outputs. The same pairwise judge pipeline is also run on JSON predictions to provide qualitative scoring for correctness, completeness, schema adherence, and hallucination risk.

| Task Type | Ckpt0 Valid | Ckpt1 Valid | Ckpt2 Valid | Ckpt2 Notes |
| --- | ---: | ---: | ---: | --- |
| JSON extraction | 85% | 75% | 85% | Best field F1: 0.642 |
| Schema-constrained generation | 50% | 65% | 60% | Improved over base, slight drop from Stage 1 |
| Exact-label classification | 65% | 90% | 80% | Stage 1 gave the largest gain |
| JSON repair | 25% | 40% | 35% | Still difficult but above base |
| Tool-call arguments | 15% | 20% | 20% | Hardest task family |

Overall JSON validity improved from 48% at the base checkpoint to 58% after Stage 1 and 56% after Stage 2. The surprising result is that general Alpaca tuning provided most of the JSON-format improvement. Stage 2 preserved most of that gain but introduced a small 2 percentage-point validity regression, mostly from trailing prose or Markdown around otherwise-correct JSON.

The error taxonomy explains the remaining JSON failures:

| Error Type | Ckpt0 | Ckpt1 | Ckpt2 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Valid / no parse error | 48 | 58 | 56 | Stage 1 provides most of the parsing gain |
| Trailing content | 29 | 24 | 26 | Most common failure; JSON plus prose or Markdown |
| Invalid key format | 14 | 10 | 11 | Single quotes or bare keys instead of JSON keys |
| Truncated or malformed | 8 | 7 | 6 | Unclosed objects or generation cutoff |
| Other JSON error | 1 | 1 | 1 | Rare miscellaneous parse failures |

This failure pattern is important because many invalid outputs are semantically close to correct. The model often knows the right fields, but strict JSON evaluation penalizes any text outside the object. That makes JSON-only prompt discipline and post-training format control central to the assignment's structured-output objective.

### Ablation Study

At least one Stage 2 ablation is required. This repo includes ready-to-run configs for learning-rate, epoch, and dataset-size ablations:

- `configs/ablations/stage2_lr_2e5.yaml`
- `configs/ablations/stage2_lr_1e5.yaml`
- `configs/ablations/stage2_lr_5e6.yaml`
- `configs/ablations/stage2_epochs_1.yaml`
- `configs/ablations/stage2_data_50pct.yaml`

| Ablation | JSON Validity | Alpaca ROUGE-L | Interpretation |
| --- | ---: | ---: | --- |
| Stage 2 LR = `2e-5`, full data | 0.560 | 0.283 | Main run; best Alpaca retention, small JSON-validity drop vs Stage 1 |
| Stage 2 LR = `1e-5`, full data | 0.580 | 0.281 | More conservative; preserves JSON validity but smaller Alpaca gain |
| Stage 2 LR = `2e-5`, 50% data | 0.570 | 0.283 | Nearly same Alpaca retention with slightly better JSON validity than full-data Stage 2 |

![Loss curves for Stage 1 and Stage 2 training](artifacts/summary/loss_curves.png)

The loss curves show the expected pattern: Stage 1 starts higher and gradually stabilizes over the large Alpaca corpus, while Stage 2 converges quickly because the JSON dataset is much smaller and more format-constrained.

## 3. Analysis

### Forgetting vs Retention

The central comparison is Checkpoint 1 versus Checkpoint 2 on the held-out Alpaca benchmark. The Stage 2 model improved ROUGE-L by +0.003, BERTScore F1 by +0.0007, and judge win rate by +7.9 percentage points. Task completion dropped by only 0.7 percentage points, which is one prompt in the 150-prompt set and is within noise.

![Forgetting curve for Checkpoint 1 to Checkpoint 2 metric deltas](artifacts/summary/forgetting_curve.png)

Per-category ROUGE-L deltas also support the no-forgetting conclusion. Rewriting improved by +0.016, summarization by +0.011, QA/explanation by +0.006, classification by +0.002, and open-ended prompts by +0.007. The only regression was creative writing at -0.025 ROUGE-L. That is plausible because JSON-focused Stage 2 supervision encourages compact, structured responses rather than more diverse creative generation.

The final interpretation is that Stage 2 did not produce catastrophic forgetting. It preserved general instruction following while modestly reshaping output style. JSON gains were mixed: schema discipline improved strongly after Stage 1, and Stage 2 retained most of it, but the main remaining failure mode was still extra text around JSON.

### Qualitative Examples

One improvement example is `alpaca_0071`, where the model was asked to name three key elements of a logo design. Checkpoint 1 produced a mostly useful but verbose answer and retained an odd hallucinated token in the phrase around "brand". Checkpoint 2 corrected the phrasing to "brand's personality and values" and gave a cleaner, more concise structured answer.

One regression example is a JSON extraction case where the model identified the correct invoice fields but wrapped the JSON in Markdown fences and appended an explanation. That output contains the right information but fails strict `json.loads()` parsing, which is why trailing content is the dominant error category.

One stability example is exact-label classification. The model generally preserved the correct label-selection behavior across Stage 1 and Stage 2, with Stage 2 still well above the base model on JSON validity even though Stage 1 had the highest classification validity.

## 4. Prompt Engineering

### Teacher Prompt Design

The teacher prompt is stored in `prompts/teacher_json_generation.jinja2`. It asks the teacher to return only valid JSON, follow the provided schema exactly, avoid Markdown fences or prose, and produce the smallest complete answer. The dataset builder validates and canonicalizes every accepted output before saving it.

### Judge Prompt Design

The judge prompt is stored in `prompts/judge_pairwise.jinja2`. It requires a structured JSON object containing:

- `winner`
- `response_a_scores`
- `response_b_scores`
- `justification`

The rubric scores instruction following, correctness, clarity, completeness, structured-output validity, and hallucination risk. The evaluation code randomizes displayed response order to reduce positional bias.

### Student Formatting Prompt

The student-facing formatting guidance is stored in `prompts/student_formatting_system.txt`. It emphasizes exact instruction following and valid JSON-only behavior when requested.

## 5. Conclusion

This project implements and evaluates a realistic sequential post-training workflow: broad instruction tuning followed by narrow structured-output specialization through teacher-generated supervision. The main finding is that Stage 2 does not cause catastrophic forgetting. General Alpaca performance is stable or slightly improved after Stage 2, while JSON reliability remains above the base model. The ablation shows that Stage 2 learning rate is the key control knob: reducing it to `1e-5` removes the JSON-validity regression while preserving most Alpaca retention.

## Appendix A: Prompt Templates

### A.1 SFT Training Template

```jinja2
### Instruction:
{{ example.instruction }}
{% if example.input %}

### Input:
{{ example.input }}
{% endif %}

### Response:
{{ example.output }}
```

### A.2 Student Inference Template

```jinja2
### Instruction:
{{ example.instruction }}
{% if example.input %}

### Input:
{{ example.input }}
{% endif %}

### Response:
```

### A.3 Teacher JSON Generation Template

```jinja2
You are generating a supervised fine-tuning target for a small language model.
Return only valid JSON. Do not include Markdown fences, prose, or explanations.

Task type: {{ example.task_type }}
Instruction:
{{ example.instruction }}

{% if example.input %}
Input:
{{ example.input }}
{% endif %}

{% if example.schema %}
Required schema:
{{ example.schema | tojson(indent=2) }}
{% endif %}

Requirements:
1. The response must be valid JSON.
2. All keys must match the schema exactly when a schema is provided.
3. Use the smallest correct output that fully answers the task.
4. Never add commentary outside the JSON object or array.
```

### A.4 Judge Pairwise Template

```jinja2
You are evaluating two candidate responses for the same prompt.
Return only a JSON object with this schema:
{
  "winner": "A" | "B" | "tie",
  "response_a_scores": {
    "instruction_following": 1-5,
    "correctness": 1-5,
    "clarity": 1-5,
    "completeness": 1-5,
    "structured_output_validity": 1-5,
    "hallucination_risk": 1-5
  },
  "response_b_scores": {
    "instruction_following": 1-5,
    "correctness": 1-5,
    "clarity": 1-5,
    "completeness": 1-5,
    "structured_output_validity": 1-5,
    "hallucination_risk": 1-5
  },
  "justification": "brief explanation"
}

Prompt ID: {{ prompt_id }}
Checkpoint A: {{ checkpoint_a }}
Checkpoint B: {{ checkpoint_b }}

Instruction:
{{ instruction }}

{% if input_text %}
Input:
{{ input_text }}
{% endif %}

{% if reference_output %}
Reference answer:
{{ reference_output }}
{% endif %}

Candidate A:
{{ response_a }}

Candidate B:
{{ response_b }}

Evaluation guidance:
- Prefer better instruction following, correctness, and completeness.
- For structured tasks, heavily reward valid JSON and schema adherence.
- Use "tie" when both responses are materially equivalent.
- For hallucination_risk, score 5 for lowest fabrication risk and 1 for highest fabrication risk.
- Penalize commentary around JSON when the instruction asks for JSON only.
```

### A.5 Student Formatting System Prompt

```text
You are a small instruction-tuned model.
Follow the instruction exactly.
When a task requests JSON output, return valid JSON only.
Avoid extra commentary unless the instruction explicitly asks for explanation.
```

The editable prompt files are:

- `prompts/sft_training_example.jinja2`
- `prompts/student_inference.jinja2`
- `prompts/teacher_json_generation.jinja2`
- `prompts/judge_pairwise.jinja2`
- `prompts/student_formatting_system.txt`
