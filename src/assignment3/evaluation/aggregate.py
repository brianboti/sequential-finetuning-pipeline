from __future__ import annotations

from pathlib import Path
from collections import defaultdict
from statistics import mean
from typing import Any

from rouge_score import rouge_scorer

from assignment3.utils.io import read_json, read_jsonl, write_json


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred) for pred, ref in zip(predictions, references)]
    return {
        "rouge1": mean(item["rouge1"].fmeasure for item in scores) if scores else 0.0,
        "rouge2": mean(item["rouge2"].fmeasure for item in scores) if scores else 0.0,
        "rougeL": mean(item["rougeL"].fmeasure for item in scores) if scores else 0.0,
    }


def compute_bertscore(predictions: list[str], references: list[str]) -> dict[str, float]:
    from bert_score import score

    precision, recall, f1 = score(predictions, references, lang="en", verbose=False)
    return {
        "bertscore_precision": float(precision.mean().item()),
        "bertscore_recall": float(recall.mean().item()),
        "bertscore_f1": float(f1.mean().item()),
    }


def aggregate_row_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = [row["prediction"] for row in rows]
    references = [row.get("reference_output", "") for row in rows]
    completed = sum(1 for row in rows if row["prediction"].strip())
    lengths = [len(row["prediction"].split()) for row in rows]
    return {
        **compute_rouge(predictions, references),
        **compute_bertscore(predictions, references),
        "avg_output_tokens": mean(lengths) if lengths else 0.0,
        "task_completion_rate": completed / len(rows) if rows else 0.0,
        "num_examples": len(rows),
    }


def aggregate_alpaca_metrics(predictions_path: str | Path, output_path: str | Path | None = None) -> dict[str, Any]:
    rows = read_jsonl(predictions_path)
    metrics: dict[str, Any] = aggregate_row_metrics(rows)
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        category = row.get("category") or row.get("metadata", {}).get("category")
        if category:
            grouped_rows[str(category)].append(row)
    if grouped_rows:
        metrics["by_category"] = {
            category: aggregate_row_metrics(category_rows)
            for category, category_rows in sorted(grouped_rows.items())
        }
    if output_path is not None:
        write_json(output_path, metrics)
    return metrics


def combine_experiment_results(
    alpaca_metrics_path: str | Path,
    json_metrics_path: str | Path,
    judge_summary: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    summary = {
        "alpaca": read_json(alpaca_metrics_path),
        "json": read_json(json_metrics_path),
        "judge": judge_summary,
    }
    write_json(output_path, summary)
    return summary
