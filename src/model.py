"""Multi-task BERT model for campus repair information extraction.

The shared encoder feeds three heads:
* NER head (token level, 5 BIO labels)
* category head (pooled [CLS], 8 classes)
* severity head (pooled [CLS], 3 classes)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertConfig, BertModel

from .config import (
    BASE_MODEL_DIR,
    BIO_LABELS,
    DEFAULT_TRAIN_CONFIG,
    HF_CACHE_DIR,
    IGNORE_INDEX,
    NUM_BIO,
    NUM_CATEGORIES,
    NUM_SEVERITIES,
)


class CampusRepairModel(nn.Module):
    def __init__(
        self,
        model_name: str | None = None,
        *,
        config: BertConfig | None = None,
        pretrained: bool = True,
        hidden_size: int = 256,
        dropout: float = 0.3,
        num_bio: int = NUM_BIO,
        num_categories: int = NUM_CATEGORIES,
        num_severities: int = NUM_SEVERITIES,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        if pretrained:
            source = model_name or str(BASE_MODEL_DIR)
            self.bert = BertModel.from_pretrained(
                source,
                cache_dir=str(HF_CACHE_DIR),
                local_files_only=local_files_only,
            )
        else:
            if config is None:
                raise ValueError("config is required when pretrained=False")
            self.bert = BertModel(config)

        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.ner_fc = nn.Linear(hidden, hidden_size)
        self.ner_act = nn.GELU()
        self.ner_classifier = nn.Linear(hidden_size, num_bio)
        self.cat_fc = nn.Linear(hidden, hidden_size)
        self.cat_act = nn.GELU()
        self.cat_classifier = nn.Linear(hidden_size, num_categories)
        self.sev_fc = nn.Linear(hidden, hidden_size)
        self.sev_act = nn.GELU()
        self.sev_classifier = nn.Linear(hidden_size, num_severities)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence = self.dropout(outputs.last_hidden_state)
        pooled = self.dropout(outputs.pooler_output)
        ner_logits = self.ner_classifier(
            self.dropout(self.ner_act(self.ner_fc(sequence)))
        )
        cat_logits = self.cat_classifier(
            self.dropout(self.cat_act(self.cat_fc(pooled)))
        )
        sev_logits = self.sev_classifier(
            self.dropout(self.sev_act(self.sev_fc(pooled)))
        )
        return ner_logits, cat_logits, sev_logits


def compute_total_loss(
    ner_logits: torch.Tensor,
    cat_logits: torch.Tensor,
    sev_logits: torch.Tensor,
    ner_labels: torch.Tensor,
    cat_labels: torch.Tensor,
    sev_labels: torch.Tensor,
    *,
    lambda_ner: float = DEFAULT_TRAIN_CONFIG["lambda_ner"],
    lambda_cls: float = DEFAULT_TRAIN_CONFIG["lambda_cls"],
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted sum of the three task losses."""
    ner_loss = F.cross_entropy(
        ner_logits.reshape(-1, ner_logits.size(-1)),
        ner_labels.reshape(-1),
        ignore_index=ignore_index,
    )
    cat_loss = F.cross_entropy(cat_logits, cat_labels)
    sev_loss = F.cross_entropy(sev_logits, sev_labels)
    total = lambda_ner * ner_loss + lambda_cls * (cat_loss + sev_loss)
    parts = {
        "ner_loss": float(ner_loss.detach()),
        "category_loss": float(cat_loss.detach()),
        "severity_loss": float(sev_loss.detach()),
        "loss": float(total.detach()),
    }
    return total, parts


__all__ = [
    "CampusRepairModel",
    "compute_total_loss",
    "BIO_LABELS",
]
