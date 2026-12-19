from __future__ import annotations

import torch
from transformers import BertConfig

from src.config import BIO_LABEL2ID, CATEGORY_KEYS, IGNORE_INDEX, SEVERITY_KEYS
from src.dataset import RepairDataset, make_collate_fn
from src.model import CampusRepairModel, compute_total_loss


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


class SubtokenTokenizer:
    """Two sub-tokens per character, like a real BERT tokenizer can produce."""

    def __init__(self):
        self.last_kwargs = None

    def __call__(self, chars, **kwargs):
        self.last_kwargs = kwargs
        input_ids = [101]
        word_ids = [None]
        for index in range(len(chars)):
            input_ids.extend([10 + index, 20 + index])
            word_ids.extend([index, index])
        input_ids.append(102)
        word_ids.append(None)
        return FakeEncoding(input_ids, word_ids)


def test_model_forward_shapes_and_loss():
    config = BertConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        type_vocab_size=2,
        pad_token_id=0,
    )
    model = CampusRepairModel(
        config=config,
        pretrained=False,
        hidden_size=8,
        dropout=0.0,
    )
    input_ids = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 2, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    token_type_ids = torch.zeros_like(input_ids)
    ner_logits, cat_logits, sev_logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
    )
    assert ner_logits.shape == (2, 5, 5)
    assert cat_logits.shape == (2, 8)
    assert sev_logits.shape == (2, 3)

    labels = torch.tensor(
        [
            [IGNORE_INDEX, BIO_LABEL2ID["B-LOC"], BIO_LABEL2ID["I-LOC"], 0, IGNORE_INDEX],
            [IGNORE_INDEX, 0, 0, IGNORE_INDEX, IGNORE_INDEX],
        ]
    )
    total, parts = compute_total_loss(
        ner_logits,
        cat_logits,
        sev_logits,
        labels,
        torch.tensor([0, 3]),
        torch.tensor([1, 2]),
    )
    assert set(parts) == {"ner_loss", "category_loss", "severity_loss", "loss"}
    assert float(total) == parts["loss"]
    total.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_total_loss_weighting():
    ner_logits = torch.zeros(1, 3, 5)
    cat_logits = torch.zeros(1, 8)
    sev_logits = torch.zeros(1, 3)
    ner_labels = torch.tensor([[0, 1, IGNORE_INDEX]])
    total, parts = compute_total_loss(
        ner_logits,
        cat_logits,
        sev_logits,
        ner_labels,
        torch.tensor([0]),
        torch.tensor([1]),
        lambda_ner=1.0,
        lambda_cls=0.5,
    )
    expected = parts["ner_loss"] + 0.5 * (parts["category_loss"] + parts["severity_loss"])
    assert abs(parts["loss"] - expected) < 1e-6
    assert abs(float(total) - expected) < 1e-6
    # cross entropy with uniform logits is log(5) for NER and log(8)/log(3) for cls
    assert abs(parts["ner_loss"] - torch.log(torch.tensor(5.0)).item()) < 1e-6
    assert abs(parts["category_loss"] - torch.log(torch.tensor(8.0)).item()) < 1e-6
    assert abs(parts["severity_loss"] - torch.log(torch.tensor(3.0)).item()) < 1e-6


def test_dataset_aligns_first_subtoken_and_ignores_continuation():
    tokenizer = SubtokenTokenizer()
    rows = [
        {
            "text": "甲乙",
            "bio": ["B-LOC", "I-FAC"],
            "category": "plumbing",
            "severity": "normal",
        }
    ]
    dataset = RepairDataset(rows, tokenizer, max_len=128)
    item = dataset[0]
    assert item["input_ids"].tolist() == [101, 10, 20, 11, 21, 102]
    assert item["labels"].tolist() == [
        IGNORE_INDEX,
        BIO_LABEL2ID["B-LOC"],
        IGNORE_INDEX,
        BIO_LABEL2ID["I-FAC"],
        IGNORE_INDEX,
        IGNORE_INDEX,
    ]
    assert item["attention_mask"].tolist() == [1, 1, 1, 1, 1, 1]
    assert item["token_type_ids"].tolist() == [0, 0, 0, 0, 0, 0]
    assert item["category"] == CATEGORY_KEYS.index("plumbing")
    assert item["severity"] == SEVERITY_KEYS.index("normal")
    assert tokenizer.last_kwargs["is_split_into_words"] is True
    assert tokenizer.last_kwargs["truncation"] is True
    assert tokenizer.last_kwargs["max_length"] == 128


def test_dataset_rejects_misaligned_bio():
    rows = [
        {
            "text": "甲乙",
            "bio": ["B-LOC"],
            "category": "plumbing",
            "severity": "normal",
        }
    ]
    dataset = RepairDataset(rows, SubtokenTokenizer(), max_len=128)
    try:
        dataset[0]
    except ValueError as exc:
        assert "bio length mismatch" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_collate_pads_dynamically():
    collate = make_collate_fn(pad_token_id=0)
    batch = [
        {
            "input_ids": [101, 1, 2, 102],
            "attention_mask": [1, 1, 1, 1],
            "token_type_ids": [0, 0, 0, 0],
            "labels": [-100, 1, 2, -100],
            "category": 0,
            "severity": 2,
        },
        {
            "input_ids": [101, 3, 102],
            "attention_mask": [1, 1, 1],
            "token_type_ids": [0, 0, 0],
            "labels": [-100, 3, -100],
            "category": 4,
            "severity": 0,
        },
    ]
    output = collate(batch)
    assert output["input_ids"].shape == (2, 4)
    assert output["input_ids"][1].tolist() == [101, 3, 102, 0]
    assert output["attention_mask"][1].tolist() == [1, 1, 1, 0]
    assert output["token_type_ids"][1].tolist() == [0, 0, 0, 0]
    assert output["labels"][1].tolist() == [-100, 3, -100, IGNORE_INDEX]
    assert output["category"].tolist() == [0, 4]
    assert output["severity"].tolist() == [2, 0]
