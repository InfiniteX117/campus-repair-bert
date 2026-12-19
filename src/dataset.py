"""Datasets and token alignment for character-level BIO tagging."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import torch

from .config import (
    BIO_LABEL2ID,
    CATEGORY_KEYS,
    IGNORE_INDEX,
    MAX_LEN,
    SEVERITY_KEYS,
)


def load_split(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return rows


class RepairDataset(torch.utils.data.Dataset):
    """Encodes one sample as characters, aligning BERT sub-tokens to BIO labels."""

    def __init__(
        self,
        rows: Iterable[dict[str, Any]],
        tokenizer: Any,
        max_len: int = MAX_LEN,
    ) -> None:
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        row = self.rows[index]
        text = row["text"]
        bio = row["bio"]
        if len(text) != len(bio):
            raise ValueError(f"bio length mismatch for sample {row.get('id', index)}")
        encoded = self.tokenizer(
            list(text),
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        word_ids = encoded.word_ids()
        labels = [IGNORE_INDEX] * len(encoded["input_ids"])
        previous_word = None
        for token_index, word_index in enumerate(word_ids):
            if word_index is None:
                continue
            if token_index > 0 and word_index == previous_word:
                # Only the first sub-token of a character carries its label.
                continue
            previous_word = word_index
            if word_index >= len(bio):
                continue
            labels[token_index] = BIO_LABEL2ID.get(bio[word_index], 0)
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "token_type_ids": torch.tensor(
                encoded.get("token_type_ids", [0] * len(encoded["input_ids"])),
                dtype=torch.long,
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
            "category": CATEGORY_KEYS.index(row["category"]),
            "severity": SEVERITY_KEYS.index(row["severity"]),
        }


def make_collate_fn(pad_token_id: int):
    """Right-pad variable-length sequences inside a batch."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)

        def pad(values: Any, pad_value: int) -> list[int]:
            items = values.tolist() if hasattr(values, "tolist") else list(values)
            return items + [pad_value] * (max_len - len(items))

        return {
            "input_ids": torch.tensor(
                [pad(item["input_ids"], pad_token_id) for item in batch], dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                [pad(item["attention_mask"], 0) for item in batch], dtype=torch.long
            ),
            "token_type_ids": torch.tensor(
                [pad(item["token_type_ids"], 0) for item in batch], dtype=torch.long
            ),
            "labels": torch.tensor(
                [pad(item["labels"], IGNORE_INDEX) for item in batch], dtype=torch.long
            ),
            "category": torch.tensor([item["category"] for item in batch], dtype=torch.long),
            "severity": torch.tensor([item["severity"] for item in batch], dtype=torch.long),
        }

    return collate
