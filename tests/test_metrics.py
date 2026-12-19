from __future__ import annotations

import pytest

from src.config import BIO_LABEL2ID, IGNORE_INDEX
from src.metrics import compute_classification_metrics, compute_ner_metrics


def test_ner_perfect_predictions():
    labels = ["O", "B-LOC", "I-LOC", "B-FAC", "I-FAC", "O", "B-LOC", "I-LOC"]
    ids = [BIO_LABEL2ID[label] for label in labels]
    metrics = compute_ner_metrics(ids, ids)
    assert metrics["token_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["total_tokens"] == len(labels)
    assert set(metrics["per_class"]) == {"B-LOC", "I-LOC", "B-FAC", "I-FAC"}
    assert metrics["per_class"]["B-LOC"]["f1"] == 1.0
    assert metrics["per_class"]["B-LOC"]["support"] == 2


def test_ner_ignores_padded_tokens():
    preds = [0, 0, 0, 3]
    gold = [0, 1, IGNORE_INDEX, IGNORE_INDEX]
    metrics = compute_ner_metrics(preds, gold)
    assert metrics["total_tokens"] == 2
    assert metrics["token_accuracy"] == 0.5
    # Gold B-LOC was predicted as O: no true positives at all.
    assert metrics["macro_f1"] == 0.0
    assert metrics["per_class"]["B-LOC"]["recall"] == 0.0


def test_ner_macro_f1_hand_computed():
    # 2 tokens: one LOC token predicted correctly, one FAC token confused.
    preds = [1, 0]
    gold = [1, 3]
    metrics = compute_ner_metrics(preds, gold)
    assert metrics["token_accuracy"] == 0.5
    assert metrics["per_class"]["B-LOC"]["f1"] == 1.0
    assert metrics["per_class"]["B-FAC"]["f1"] == 0.0
    assert metrics["per_class"]["I-LOC"]["f1"] == 0.0
    assert metrics["per_class"]["I-FAC"]["f1"] == 0.0
    assert metrics["macro_f1"] == 0.25


def test_classification_metrics_hand_computed():
    metrics = compute_classification_metrics([0, 0, 1], [0, 1, 1], ["a", "b", "c"])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["a"]["precision"] == 0.5
    assert metrics["per_class"]["a"]["recall"] == 1.0
    assert metrics["per_class"]["a"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["b"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["c"]["f1"] == 0.0
    assert metrics["macro_f1"] == pytest.approx(4 / 9)


def test_metrics_reject_length_mismatch():
    with pytest.raises(ValueError):
        compute_ner_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        compute_classification_metrics([0], [0, 1], ["a", "b"])
