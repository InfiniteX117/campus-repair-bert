from __future__ import annotations

import pytest
import torch
from torch import nn

from src.inference import RepairExtractor, decode_spans, merge_adjacent_spans


class FakeEncoding(dict):
    def __init__(self, input_ids, word_ids):
        super().__init__(
            input_ids=list(input_ids),
            attention_mask=[1] * len(input_ids),
            token_type_ids=[0] * len(input_ids),
        )
        self._word_ids = list(word_ids)

    def word_ids(self):
        return self._word_ids


class CharTokenizer:
    """One token per character; records call arguments for assertions."""

    def __init__(self):
        self.last_kwargs = None

    def __call__(self, chars, **kwargs):
        self.last_kwargs = kwargs
        input_ids = [101] + [10 + i for i in range(len(chars))] + [102]
        word_ids = [None] + list(range(len(chars))) + [None]
        return FakeEncoding(input_ids, word_ids)


class StubModel(nn.Module):
    def __init__(self, word_labels, category_index=0, severity_index=1):
        super().__init__()
        self.word_labels = word_labels
        self.category_index = category_index
        self.severity_index = severity_index
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        batch, length = input_ids.shape
        ner = torch.full((batch, length, 5), -5.0)
        ner[:, :, 0] = 5.0
        for index, label in enumerate(self.word_labels):
            position = index + 1
            if position < length:
                ner[:, position, :] = -5.0
                ner[:, position, label] = 5.0
        cat = torch.full((batch, 8), -5.0)
        cat[:, self.category_index] = 5.0
        sev = torch.full((batch, 3), -5.0)
        sev[:, self.severity_index] = 5.0
        return ner, cat, sev


def test_decode_spans_basic_and_confidence():
    text = "一二三四五"
    labels = ["B-LOC", "I-LOC", "O", "B-FAC", "O"]
    spans = decode_spans(labels, text, [0.8, 0.6, 0.9, 0.7, 0.5])
    assert len(spans) == 2
    assert spans[0]["type"] == "LOC"
    assert spans[0]["text"] == "一二"
    assert (spans[0]["start"], spans[0]["end"]) == (0, 2)
    assert abs(spans[0]["confidence"] - 0.7) < 1e-9
    assert spans[1]["type"] == "FAC"
    assert spans[1]["text"] == "四"
    assert (spans[1]["start"], spans[1]["end"]) == (3, 4)


def test_decode_spans_is_lenient_with_malformed_tags():
    text = "一二三四"
    spans = decode_spans(["I-LOC", "I-LOC", "I-FAC", "B-LOC"], text)
    assert [span["type"] for span in spans] == ["LOC", "FAC", "LOC"]
    assert [span["text"] for span in spans] == ["一二", "三", "四"]
    assert all(span["confidence"] == 0.0 for span in spans)
    with pytest.raises(ValueError):
        decode_spans(["O"], "一二")


def test_merge_adjacent_spans():
    spans = [
        {"type": "LOC", "start": 0, "end": 2, "text": "一二", "confidence": 0.8},
        {"type": "LOC", "start": 2, "end": 4, "text": "三四", "confidence": 0.4},
        {"type": "FAC", "start": 4, "end": 5, "text": "五", "confidence": 0.6},
    ]
    merged = merge_adjacent_spans(spans)
    assert len(merged) == 2
    assert merged[0]["text"] == "一二三四"
    assert (merged[0]["start"], merged[0]["end"]) == (0, 4)
    assert abs(merged[0]["confidence"] - 0.6) < 1e-9
    assert merged[1]["text"] == "五"


def test_extractor_outputs_all_fields():
    tokenizer = CharTokenizer()
    extractor = RepairExtractor(
        model=StubModel([1, 2, 0, 3, 0]),
        tokenizer=tokenizer,
        device="cpu",
        max_len=10,
    )
    result = extractor.extract("甲乙丙丁戊")
    assert result["text"] == "甲乙丙丁戊"
    assert result["location"] == "甲乙"
    assert result["facility"] == "丁"
    assert result["location_confidence"] > 0.95
    assert result["facility_confidence"] > 0.95
    assert result["category"] == "水管维修"
    assert result["category_key"] == "plumbing"
    assert result["severity"] == "普通"
    assert result["severity_key"] == "normal"
    assert len(result["category_top3"]) == 3
    assert len(result["all_categories"]) == 8
    assert len(result["severity_top3"]) == 3
    assert len(result["all_severities"]) == 3
    assert [entity["type"] for entity in result["entities"]] == ["LOC", "FAC"]
    assert result["entities"][0]["text"] == "甲乙"
    assert result["entities"][1]["start"] == 3 and result["entities"][1]["end"] == 4
    assert tokenizer.last_kwargs["is_split_into_words"] is True
    assert tokenizer.last_kwargs["max_length"] == 10
    confidences = [item["confidence"] for item in result["all_categories"]]
    assert confidences == sorted(confidences, reverse=True)
    assert abs(sum(confidences) - 1.0) < 1e-2


def test_extractor_no_entities_and_empty_text():
    extractor = RepairExtractor(
        model=StubModel([0, 0, 0]),
        tokenizer=CharTokenizer(),
        device="cpu",
    )
    result = extractor.extract("甲乙丙")
    assert result["location"] == ""
    assert result["facility"] == ""
    assert result["location_confidence"] == 0.0
    assert result["facility_confidence"] == 0.0
    assert result["entities"] == []
    with pytest.raises(ValueError):
        extractor.extract("   ")
