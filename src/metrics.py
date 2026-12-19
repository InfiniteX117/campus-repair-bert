"""Evaluation metrics that match the original report.

* NER token accuracy over all non-ignored tokens
* NER macro F1 over the four entity tags (O is excluded from macro F1)
* category / severity accuracy and macro F1
"""
from __future__ import annotations

from typing import Iterable, Sequence

from .config import BIO_LABELS, IGNORE_INDEX


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": tp + fn,
    }


def compute_ner_metrics(
    predictions: Iterable[int],
    labels: Iterable[int],
    ignore_index: int = IGNORE_INDEX,
    bio_labels: Sequence[str] = BIO_LABELS,
) -> dict:
    """Token accuracy on non-ignored tokens and macro F1 over entity tags."""
    preds = list(predictions)
    gold = list(labels)
    if len(preds) != len(gold):
        raise ValueError("predictions and labels must have the same length")
    evaluated = [
        (pred, truth)
        for pred, truth in zip(preds, gold)
        if truth != ignore_index
    ]
    total = len(evaluated)
    correct = sum(int(pred == truth) for pred, truth in evaluated)
    per_class: dict[str, dict[str, float | int]] = {}
    for class_id, name in enumerate(bio_labels):
        tp = fp = fn = 0
        for pred, truth in evaluated:
            is_gold = truth == class_id
            is_pred = pred == class_id
            if is_gold and is_pred:
                tp += 1
            elif is_pred:
                fp += 1
            elif is_gold:
                fn += 1
        if name != "O":
            per_class[name] = _prf(tp, fp, fn)
    macro_f1 = (
        sum(float(v["f1"]) for v in per_class.values()) / len(per_class)
        if per_class
        else 0.0
    )
    return {
        "token_accuracy": correct / total if total else 0.0,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "total_tokens": total,
    }


def compute_classification_metrics(
    predictions: Iterable[int],
    labels: Iterable[int],
    class_names: Sequence[str],
) -> dict:
    preds = list(predictions)
    gold = list(labels)
    if len(preds) != len(gold):
        raise ValueError("predictions and labels must have the same length")
    total = len(gold)
    accuracy = sum(int(p == g) for p, g in zip(preds, gold)) / total if total else 0.0
    per_class: dict[str, dict[str, float | int]] = {}
    for class_id, name in enumerate(class_names):
        tp = fp = fn = 0
        for pred, truth in zip(preds, gold):
            is_gold = truth == class_id
            is_pred = pred == class_id
            if is_gold and is_pred:
                tp += 1
            elif is_pred:
                fp += 1
            elif is_gold:
                fn += 1
        per_class[name] = _prf(tp, fp, fn)
    macro_f1 = (
        sum(float(v["f1"]) for v in per_class.values()) / len(per_class)
        if per_class
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
