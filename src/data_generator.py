"""Synthetic data generator for the campus repair NLP task.

Generates 484 samples with character-level BIO labels and an 8:1:1
train/val/test split (387 / 48 / 49), matching the original report.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .config import CATEGORY_KEYS, DATA_DIR, MAX_LEN
from .knowledge_base import (
    BUILDINGS,
    CATEGORY_SAMPLE_COUNTS,
    CN_FLOORS,
    FACILITIES,
    PREFIXES,
    SUFFIXES,
    TEMPLATES,
)

PLACEHOLDER_RE = re.compile(r"(\{loc\}|\{fac\})")


def _room(rng: random.Random) -> str:
    return f"{rng.randint(1, 6)}{rng.randint(0, 9)}{rng.randint(0, 9)}"


def generate_location(rng: random.Random, building: str) -> str:
    """Return a location phrase that contains the building name."""
    floor = rng.choice(CN_FLOORS)
    room = _room(rng)
    if building.endswith("宿舍楼"):
        forms = [
            f"{building}{room}室",
            f"{building}{room}室",
            f"{building}{room}室",
            f"{building}{floor}楼",
            f"{building}{floor}楼{room}室",
            building,
        ]
    elif building.startswith("第") and building.endswith("教学楼"):
        forms = [
            f"{building}{room}教室",
            f"{building}{room}教室",
            f"{building}{room}教室",
            f"{building}{room}室",
            f"{building}{floor}楼",
            f"{building}{floor}楼{room}教室",
        ]
    elif building == "综合教学楼":
        forms = [
            f"{building}B区{room}",
            f"{building}A区{room}",
            f"{building}{room}教室",
            f"{building}{floor}楼",
        ]
    elif "图书馆" in building:
        forms = [
            f"{building}{floor}楼阅览室",
            f"{building}{floor}楼阅览室",
            f"{building}{floor}楼自习室",
            f"{building}{floor}楼",
            building,
        ]
    elif "食堂" in building:
        forms = [
            f"{building}{floor}楼",
            f"{building}{floor}楼",
            f"{building}{floor}楼就餐区",
            building,
        ]
    elif "实验室" in building:
        forms = [
            f"{building}{room}室",
            f"{building}{room}室",
            f"{building}{floor}楼",
            building,
        ]
    elif any(k in building for k in ("体育馆", "馆", "场", "礼堂", "中心")):
        forms = [
            f"{building}{floor}楼",
            f"{building}{floor}楼入口",
            building,
        ]
    else:
        forms = [
            f"{building}{floor}楼",
            f"{building}{room}室",
            f"{building}{floor}楼{room}室",
            building,
        ]
    return rng.choice(forms)


def render_sample(
    pattern: str,
    location: str,
    facility: str,
    prefix: str,
    suffix: str,
) -> dict[str, Any]:
    """Render a template and build aligned character-level BIO labels."""
    text = prefix
    labels = ["O"] * len(prefix)
    loc_span = None
    fac_span = None

    for part in PLACEHOLDER_RE.split(pattern):
        if not part:
            continue
        if part == "{loc}":
            start = len(text)
            text += location
            labels += ["B-LOC"] + ["I-LOC"] * (len(location) - 1)
            loc_span = (start, len(text))
        elif part == "{fac}":
            start = len(text)
            text += facility
            labels += ["B-FAC"] + ["I-FAC"] * (len(facility) - 1)
            fac_span = (start, len(text))
        else:
            text += part
            labels += ["O"] * len(part)

    text += suffix
    labels += ["O"] * len(suffix)
    assert loc_span is not None and fac_span is not None, pattern
    assert len(labels) == len(text), (pattern, len(labels), len(text))
    assert text[loc_span[0]:loc_span[1]] == location
    assert text[fac_span[0]:fac_span[1]] == facility
    return {
        "text": text,
        "bio": labels,
        "location": location,
        "facility": facility,
        "location_span": list(loc_span),
        "facility_span": list(fac_span),
    }


def generate_samples(seed: int = 42) -> list[dict[str, Any]]:
    """Generate exactly 484 samples with the original per-category counts."""
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []
    for category in CATEGORY_KEYS:
        count = CATEGORY_SAMPLE_COUNTS.get(category, 0)
        templates = TEMPLATES.get(category, [])
        if count == 0:
            continue
        assert templates, f"no templates for {category}"
        for _ in range(count):
            pattern, severity, allowed = rng.choice(templates)
            if allowed:
                facility = rng.choice(allowed)
            else:
                facility = rng.choice(FACILITIES[category])
            building = rng.choice(BUILDINGS)
            location = generate_location(rng, building)
            prefix = rng.choice(PREFIXES) if rng.random() < 0.5 else ""
            suffix = rng.choice(SUFFIXES) if rng.random() < 0.5 else ""
            rendered = render_sample(pattern, location, facility, prefix, suffix)
            if len(rendered["text"]) > MAX_LEN:
                # Extremely unlikely, but keep every sample within the model limit.
                rendered = render_sample(pattern, location, facility, "", "")
            samples.append(
                {
                    "text": rendered["text"],
                    "tokens": list(rendered["text"]),
                    "bio": rendered["bio"],
                    "location": rendered["location"],
                    "facility": rendered["facility"],
                    "location_span": rendered["location_span"],
                    "facility_span": rendered["facility_span"],
                    "category": category,
                    "severity": severity,
                }
            )
    rng.shuffle(samples)
    for i, sample in enumerate(samples, 1):
        sample["id"] = i
    return samples


def _allocate(total: int, counts: dict[str, int]) -> dict[str, int]:
    """Largest-remainder allocation of a split size across categories."""
    denom = sum(counts.values())
    raw = {c: total * n / denom for c, n in counts.items()}
    alloc = {c: int(v) for c, v in raw.items()}
    remainder = total - sum(alloc.values())
    order = sorted(
        counts,
        key=lambda c: (raw[c] - alloc[c], counts[c]),
        reverse=True,
    )
    for c in order[:remainder]:
        alloc[c] += 1
    return alloc


def split_samples(
    samples: list[dict[str, Any]],
    seed: int = 42,
    val_size: int = 48,
    test_size: int = 49,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 8:1:1 split with exact sizes 387 / 48 / 49."""
    rng = random.Random(seed + 1)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        by_cat.setdefault(sample["category"], []).append(sample)
    counts = {c: len(v) for c, v in by_cat.items()}
    val_alloc = _allocate(val_size, counts)
    test_alloc = _allocate(test_size, counts)
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for category, items in by_cat.items():
        items = list(items)
        rng.shuffle(items)
        n_test = test_alloc[category]
        n_val = val_alloc[category]
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    assert (len(train), len(val), len(test)) == (387, 48, 49), (
        len(train), len(val), len(test)
    )
    return train, val, test


def dataset_stats(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> dict[str, Any]:
    all_samples = train + val + test
    return {
        "total": len(all_samples),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "by_category": dict(Counter(s["category"] for s in all_samples)),
        "by_category_split": {
            name: dict(Counter(s["category"] for s in split))
            for name, split in (("train", train), ("val", val), ("test", test))
        },
        "by_severity": dict(Counter(s["severity"] for s in all_samples)),
        "buildings": len(BUILDINGS),
        "facilities": sum(len(v) for v in FACILITIES.values()),
        "templates": sum(len(v) for v in TEMPLATES.values()),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def generate_dataset(seed: int = 42, out_dir: Path = DATA_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = generate_samples(seed=seed)
    assert len(samples) == 484, len(samples)
    train, val, test = split_samples(samples, seed=seed)
    stats = dataset_stats(train, val, test)
    for name, split in (("train", train), ("val", val), ("test", test), ("all", samples)):
        _write_json(out_dir / f"{name}.json", split)
        _write_jsonl(out_dir / f"{name}.jsonl", split)
    _write_json(out_dir / "dataset_stats.json", stats)
    return stats


if __name__ == "__main__":
    result = generate_dataset()
    print(json.dumps(result, ensure_ascii=False, indent=2))
