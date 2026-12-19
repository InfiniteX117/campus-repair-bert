from __future__ import annotations

import json
from collections import Counter

from src.config import BIO_LABELS, CATEGORY_KEYS, DATA_DIR, SEVERITY_KEYS
from src.data_generator import (
    generate_dataset,
    generate_samples,
    render_sample,
    split_samples,
)
from src.knowledge_base import (
    BUILDINGS,
    CATEGORY_SAMPLE_COUNTS,
    FACILITIES,
    TEMPLATES,
)


def test_knowledge_base_shape_and_templates():
    assert len(BUILDINGS) == 76
    assert sum(len(items) for items in FACILITIES.values()) == 58
    assert set(CATEGORY_SAMPLE_COUNTS) == set(CATEGORY_KEYS) - {"other"}
    assert sum(CATEGORY_SAMPLE_COUNTS.values()) == 484
    for category, templates in TEMPLATES.items():
        assert category in CATEGORY_KEYS
        for pattern, severity, allowed in templates:
            assert "{loc}" in pattern and "{fac}" in pattern, pattern
            assert severity in SEVERITY_KEYS, severity
            if allowed is not None:
                assert set(allowed) <= set(FACILITIES[category]), (category, allowed)


def test_generate_samples_counts_and_alignment():
    samples = generate_samples(seed=42)
    assert len(samples) == 484
    counts = Counter(sample["category"] for sample in samples)
    assert counts == Counter(CATEGORY_SAMPLE_COUNTS)
    assert counts["other"] == 0
    assert Counter(sample["severity"] for sample in samples).keys() == set(SEVERITY_KEYS)
    assert [sample["id"] for sample in samples] == list(range(1, 485))
    for sample in samples:
        text = sample["text"]
        assert len(text) == len(sample["bio"]) == len(sample["tokens"])
        assert len(text) <= 128
        assert sample["tokens"] == list(text)
        assert all(label in BIO_LABELS for label in sample["bio"])
        loc_start, loc_end = sample["location_span"]
        fac_start, fac_end = sample["facility_span"]
        assert text[loc_start:loc_end] == sample["location"]
        assert text[fac_start:fac_end] == sample["facility"]
        assert sample["bio"][loc_start] == "B-LOC"
        assert sample["bio"][fac_start] == "B-FAC"
        assert all(label == "I-LOC" for label in sample["bio"][loc_start + 1:loc_end])
        assert all(label == "I-FAC" for label in sample["bio"][fac_start + 1:fac_end])
    again = generate_samples(seed=42)
    assert [s["text"] for s in again] == [s["text"] for s in samples]
    assert [s["bio"] for s in again] == [s["bio"] for s in samples]


def test_render_sample_alignment():
    rendered = render_sample("{loc}的{fac}坏了", "第一食堂一楼", "下水道", "你好，", "，谢谢")
    assert rendered["text"] == "你好，第一食堂一楼的下水道坏了，谢谢"
    assert rendered["location_span"] == [3, 9]
    assert rendered["facility_span"] == [10, 13]
    assert rendered["bio"][3] == "B-LOC"
    assert rendered["bio"][4:9] == ["I-LOC"] * 5
    assert rendered["bio"][10] == "B-FAC"
    assert rendered["bio"][11:13] == ["I-FAC"] * 2
    assert rendered["bio"][:3] == ["O"] * 3


def test_split_is_stratified_and_deterministic():
    samples = generate_samples(seed=42)
    train, val, test = split_samples(samples, seed=42)
    assert (len(train), len(val), len(test)) == (387, 48, 49)
    ids = {row["id"] for row in train + val + test}
    assert len(ids) == 484
    for split in (train, val, test):
        assert set(Counter(row["category"] for row in split)) == set(CATEGORY_KEYS) - {"other"}
    assert Counter(row["category"] for row in train + val + test) == Counter(
        CATEGORY_SAMPLE_COUNTS
    )
    train2, val2, test2 = split_samples(samples, seed=42)
    assert [row["id"] for row in train] == [row["id"] for row in train2]
    assert [row["id"] for row in val] == [row["id"] for row in val2]
    assert [row["id"] for row in test] == [row["id"] for row in test2]


def test_committed_dataset_matches_generator():
    all_rows = json.loads((DATA_DIR / "all.json").read_text(encoding="utf-8"))
    assert all_rows == generate_samples(seed=42)
    train = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    val = json.loads((DATA_DIR / "val.json").read_text(encoding="utf-8"))
    test = json.loads((DATA_DIR / "test.json").read_text(encoding="utf-8"))
    assert (len(train), len(val), len(test)) == (387, 48, 49)
    stats = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    assert stats["total"] == 484
    assert stats["by_category"] == dict(CATEGORY_SAMPLE_COUNTS)


def test_generate_dataset_is_reproducible(tmp_path):
    produce = generate_dataset(seed=42, out_dir=tmp_path)
    assert produce["total"] == 484
    assert produce["train"] == 387 and produce["val"] == 48 and produce["test"] == 49
    for name in ("train", "val", "test", "all"):
        first = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        second = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        assert first == second
