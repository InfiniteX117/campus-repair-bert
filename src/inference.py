"""Model packaging, span decoding and single-text inference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, BertConfig

from .config import (
    BIO_LABELS,
    CATEGORIES,
    MAX_LEN,
    MODEL_DIR,
    SEVERITIES,
)
from .model import CampusRepairModel


def decode_spans(
    labels: list[str],
    text: str,
    confidences: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Decode char-level BIO labels into character spans.

    Tolerant of malformed tag sequences: ``I-X`` without an open span starts a
    new span, and a non-contiguous ``I-X`` likewise starts a new span.
    """
    if len(labels) != len(text):
        raise ValueError("labels must align with the characters of text")
    spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def close() -> None:
        nonlocal current
        if current is None:
            return
        start, end = current["start"], current["end"]
        confs = current["confs"]
        spans.append(
            {
                "type": current["type"],
                "start": start,
                "end": end,
                "text": text[start:end],
                "confidence": sum(confs) / len(confs) if confs else 0.0,
            }
        )
        current = None

    for index, (label, char) in enumerate(zip(labels, text)):
        if label == "O" or not label:
            close()
            continue
        prefix, _, entity_type = label.partition("-")
        confidence = float(confidences[index]) if confidences else 0.0
        if prefix == "B" or current is None:
            close()
            current = {
                "type": entity_type,
                "start": index,
                "end": index + 1,
                "confs": [confidence],
            }
        elif current["type"] == entity_type and current["end"] == index:
            current["end"] = index + 1
            current["confs"].append(confidence)
        else:
            # Malformed I-* tag (wrong type or gap): be lenient and start anew.
            close()
            current = {
                "type": entity_type,
                "start": index,
                "end": index + 1,
                "confs": [confidence],
            }
    close()
    return spans


def merge_adjacent_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge directly adjacent spans of the same entity type."""
    merged: list[dict[str, Any]] = []
    for span in sorted(spans, key=lambda s: s["start"]):
        if (
            merged
            and merged[-1]["type"] == span["type"]
            and merged[-1]["end"] == span["start"]
        ):
            previous = merged[-1]
            length_a = previous["end"] - previous["start"]
            length_b = span["end"] - span["start"]
            previous["confidence"] = (
                previous["confidence"] * length_a + span["confidence"] * length_b
            ) / (length_a + length_b)
            previous["end"] = span["end"]
            previous["text"] += span["text"]
        else:
            merged.append(dict(span))
    return merged


class RepairExtractor:
    """Singleton-style wrapper around the trained multi-task model."""

    def __init__(
        self,
        model: CampusRepairModel,
        tokenizer: Any,
        *,
        device: torch.device | str = "cpu",
        bio_labels: list[str] | None = None,
        categories: list[dict[str, str]] | None = None,
        severities: list[dict[str, str]] | None = None,
        max_len: int = MAX_LEN,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.bio_labels = list(bio_labels or BIO_LABELS)
        self.categories = list(
            categories or [{"key": key, "label": label} for key, label in CATEGORIES]
        )
        self.severities = list(
            severities or [{"key": key, "label": label} for key, label in SEVERITIES]
        )
        self.max_len = max_len

    @classmethod
    def from_pretrained_dir(
        cls,
        model_dir: str | Path = MODEL_DIR,
        device: str | torch.device | None = None,
    ) -> "RepairExtractor":
        directory = Path(model_dir)
        checkpoint = directory / "model.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"未找到模型文件 {checkpoint}，请先运行 python -m src.train"
            )
        meta_path = directory / "model_meta.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(str(directory), use_fast=True)
        config = BertConfig.from_pretrained(str(directory))
        categories = meta.get("categories") or [
            {"key": key, "label": label} for key, label in CATEGORIES
        ]
        severities = meta.get("severities") or [
            {"key": key, "label": label} for key, label in SEVERITIES
        ]
        bio_labels = meta.get("bio_labels") or BIO_LABELS
        model = CampusRepairModel(
            config=config,
            pretrained=False,
            hidden_size=int(meta.get("hidden_size", 256)),
            dropout=float(meta.get("dropout", 0.3)),
            num_bio=len(bio_labels),
            num_categories=len(categories),
            num_severities=len(severities),
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
            bio_labels=bio_labels,
            categories=categories,
            severities=severities,
            max_len=int(meta.get("max_len", MAX_LEN)),
        )

    def _char_predictions(
        self, text: str
    ) -> tuple[list[str], list[float], list[float], list[float]]:
        chars = list(text)
        encoded = self.tokenizer(
            chars,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        word_ids = encoded.word_ids()
        input_ids = torch.tensor([encoded["input_ids"]], device=self.device, dtype=torch.long)
        attention_mask = torch.tensor(
            [encoded["attention_mask"]], device=self.device, dtype=torch.long
        )
        token_type_ids = torch.tensor(
            [encoded.get("token_type_ids", [0] * len(encoded["input_ids"]))],
            device=self.device,
            dtype=torch.long,
        )
        with torch.inference_mode():
            ner_logits, cat_logits, sev_logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        ner_probs = F.softmax(ner_logits[0], dim=-1).cpu()
        token_label_ids = ner_probs.argmax(dim=-1).tolist()
        token_confidences = ner_probs.max(dim=-1).values.tolist()

        # One character may map to several sub-tokens. Prefer a non-O
        # prediction when one exists, otherwise keep the most confident one.
        candidates: dict[int, list[int]] = {}
        for token_index, word_index in enumerate(word_ids):
            if word_index is None or word_index >= len(chars):
                continue
            candidates.setdefault(word_index, []).append(token_index)
        labels = ["O"] * len(chars)
        confidences = [0.0] * len(chars)
        for char_index, token_indices in candidates.items():
            best = max(
                token_indices,
                key=lambda ti: (
                    token_label_ids[ti] != 0,
                    token_confidences[ti],
                ),
            )
            label_index = int(token_label_ids[best])
            if 0 <= label_index < len(self.bio_labels):
                labels[char_index] = self.bio_labels[label_index]
            confidences[char_index] = float(token_confidences[best])

        cat_probs = F.softmax(cat_logits[0], dim=-1).cpu().tolist()
        sev_probs = F.softmax(sev_logits[0], dim=-1).cpu().tolist()
        return labels, confidences, cat_probs, sev_probs

    def extract(self, text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("报修描述不能为空")
        labels, confidences, cat_probs, sev_probs = self._char_predictions(text)
        spans = merge_adjacent_spans(decode_spans(labels, text, confidences))

        def pick(entity_type: str) -> dict[str, Any] | None:
            for span in spans:
                if span["type"] == entity_type:
                    return span
            return None

        loc_span = pick("LOC")
        fac_span = pick("FAC")

        category_items = [
            {
                "key": item["key"],
                "label": item["label"],
                "confidence": round(float(prob), 4),
            }
            for item, prob in zip(self.categories, cat_probs)
        ]
        category_items.sort(key=lambda item: item["confidence"], reverse=True)
        severity_items = [
            {
                "key": item["key"],
                "label": item["label"],
                "confidence": round(float(prob), 4),
            }
            for item, prob in zip(self.severities, sev_probs)
        ]
        severity_items.sort(key=lambda item: item["confidence"], reverse=True)

        category = category_items[0]
        severity = severity_items[0]
        return {
            "text": text,
            "location": loc_span["text"] if loc_span else "",
            "facility": fac_span["text"] if fac_span else "",
            "location_confidence": round(float(loc_span["confidence"]), 4) if loc_span else 0.0,
            "facility_confidence": round(float(fac_span["confidence"]), 4) if fac_span else 0.0,
            "category": category["label"],
            "category_key": category["key"],
            "category_confidence": category["confidence"],
            "category_top3": category_items[:3],
            "all_categories": category_items,
            "severity": severity["label"],
            "severity_key": severity["key"],
            "severity_confidence": severity["confidence"],
            "severity_top3": severity_items[:3],
            "all_severities": severity_items,
            "entities": [
                {
                    "type": "LOC" if span["type"] == "LOC" else "FAC",
                    "text": span["text"],
                    "start": span["start"],
                    "end": span["end"],
                    "confidence": round(float(span["confidence"]), 4),
                }
                for span in spans
            ],
        }
