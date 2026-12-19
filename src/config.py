"""Shared configuration for the BERT-based campus repair system."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models" / "repair-bert"
FRONTEND_DIR = PROJECT_ROOT / "web" / "frontend"
TICKETS_FILE = DATA_DIR / "tickets.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
HF_CACHE_DIR = PROJECT_ROOT / "hf-cache"
BASE_MODEL_DIR = PROJECT_ROOT / "models" / "base" / "bert-base-chinese"

BASE_MODEL_NAME = "bert-base-chinese"


def base_model_source() -> str:
    """Prefer the locally downloaded base model, fall back to the hub name."""
    if (BASE_MODEL_DIR / "config.json").exists():
        return str(BASE_MODEL_DIR)
    return BASE_MODEL_NAME

# (key, Chinese label) — order is the class order used by both training and inference.
CATEGORIES = [
    ("plumbing", "水管维修"),
    ("electrical", "电力维修"),
    ("carpentry", "木工维修"),
    ("hvac", "暖通维修"),
    ("network", "网络维修"),
    ("cleaning", "保洁卫生"),
    ("elevator", "电梯维修"),
    ("other", "其他报修"),
]

SEVERITIES = [
    ("urgent", "紧急"),
    ("normal", "普通"),
    ("low", "不急"),
]

CATEGORY_KEYS = [key for key, _ in CATEGORIES]
CATEGORY_NAMES = [name for _, name in CATEGORIES]
SEVERITY_KEYS = [key for key, _ in SEVERITIES]
SEVERITY_NAMES = [name for _, name in SEVERITIES]

CATEGORY_KEY_BY_NAME = {name: key for key, name in CATEGORIES}
CATEGORY_LABEL_BY_KEY = {key: name for key, name in CATEGORIES}
SEVERITY_KEY_BY_NAME = {name: key for key, name in SEVERITIES}
SEVERITY_LABEL_BY_KEY = {key: name for key, name in SEVERITIES}

# BIO labels: index is the label id used by the NER head.
BIO_LABELS = ["O", "B-LOC", "I-LOC", "B-FAC", "I-FAC"]
BIO_LABEL2ID = {label: i for i, label in enumerate(BIO_LABELS)}

IGNORE_INDEX = -100
MAX_LEN = 128
NUM_BIO = len(BIO_LABELS)
NUM_CATEGORIES = len(CATEGORIES)
NUM_SEVERITIES = len(SEVERITIES)

DEFAULT_TRAIN_CONFIG = {
    "max_len": 128,
    "batch_size": 8,
    "epochs": 8,
    "learning_rate": 2e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "lambda_ner": 1.0,
    "lambda_cls": 0.5,
    "dropout": 0.3,
    "grad_clip": 1.0,
    "seed": 42,
    "hidden_size": 256,
}


def category_label(value: str) -> str | None:
    """Accept either a category key or its Chinese label; return the label."""
    if value in CATEGORY_LABEL_BY_KEY:
        return CATEGORY_LABEL_BY_KEY[value]
    if value in CATEGORY_NAMES:
        return value
    return None


def category_key(value: str) -> str | None:
    if value in CATEGORY_KEYS:
        return value
    return CATEGORY_KEY_BY_NAME.get(value)


def severity_label(value: str) -> str | None:
    if value in SEVERITY_LABEL_BY_KEY:
        return SEVERITY_LABEL_BY_KEY[value]
    if value in SEVERITY_NAMES:
        return value
    return None


def severity_key(value: str) -> str | None:
    if value in SEVERITY_KEYS:
        return value
    return SEVERITY_KEY_BY_NAME.get(value)
