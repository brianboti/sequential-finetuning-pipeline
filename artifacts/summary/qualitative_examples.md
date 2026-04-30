# Qualitative Examples

## Improvement After Stage 2

Prompt `alpaca_0071` asks for three key elements of a logo design. Checkpoint 1 gave a mostly useful but verbose answer and retained an awkward hallucinated token around the word "brand". Checkpoint 2 corrected the wording to "brand's personality and values" and produced a cleaner, more concise response. This matches the judge trend where Checkpoint 2 slightly outperforms Checkpoint 1 on general instruction-following.

## JSON Formatting Regression

Several JSON extraction prompts show the same failure pattern: the model identifies the correct fields but wraps the JSON object in Markdown fences or appends an explanation. Under strict parsing, this fails even when the semantic content is right. This is why trailing content remains the dominant JSON error type after Stage 2.

## Stable Behavior

Exact-label classification is mostly stable after Stage 2. Checkpoint 1 gives the largest validity jump on this task family, and Checkpoint 2 remains well above the base model even though it drops from 90% to 80% validity.
