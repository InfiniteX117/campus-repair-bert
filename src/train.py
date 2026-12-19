"""Fine-tune the multi-task BERT model.

Usage:
    python -m src.train                 # full run (387/48/49 split, 8 epochs)
    python -m src.train --epochs 2 --batch-size 4 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .config import (
    BASE_MODEL_DIR,
    BASE_MODEL_NAME,
    BIO_LABELS,
    CATEGORIES,
    DATA_DIR,
    DEFAULT_TRAIN_CONFIG,
    HF_CACHE_DIR,
    IGNORE_INDEX,
    MAX_LEN,
    MODEL_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEVERITIES,
    base_model_source,
)


def portable_model_source(source: str) -> str:
    """Avoid writing the trainer's absolute local path into committed artifacts."""
    try:
        resolved = Path(source).resolve()
        if resolved == BASE_MODEL_DIR.resolve():
            return BASE_MODEL_NAME
        if resolved.is_relative_to(PROJECT_ROOT):
            return resolved.relative_to(PROJECT_ROOT).as_posix()
    except OSError:
        pass
    return source
from .dataset import RepairDataset, load_split, make_collate_fn
from .metrics import compute_classification_metrics, compute_ner_metrics
from .model import CampusRepairModel, compute_total_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return device


def run_evaluation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    ner_preds: list[int] = []
    ner_gold: list[int] = []
    cat_preds: list[int] = []
    cat_gold: list[int] = []
    sev_preds: list[int] = []
    sev_gold: list[int] = []
    samples: list[dict[str, Any]] = []
    loss_sum = 0.0
    sample_count = 0
    with torch.inference_mode():
        for batch in loader:
            batch_gpu = {key: value.to(device) for key, value in batch.items()}
            ner_logits, cat_logits, sev_logits = model(
                input_ids=batch_gpu["input_ids"],
                attention_mask=batch_gpu["attention_mask"],
                token_type_ids=batch_gpu["token_type_ids"],
            )
            loss, _ = compute_total_loss(
                ner_logits,
                cat_logits,
                sev_logits,
                batch_gpu["labels"],
                batch_gpu["category"],
                batch_gpu["severity"],
            )
            batch_size = batch["input_ids"].size(0)
            loss_sum += float(loss) * batch_size
            sample_count += batch_size
            ner_pred_list = ner_logits.argmax(dim=-1).cpu().tolist()
            ner_gold_list = batch["labels"].tolist()
            cat_pred_list = cat_logits.argmax(dim=-1).cpu().tolist()
            cat_gold_list = batch["category"].tolist()
            sev_pred_list = sev_logits.argmax(dim=-1).cpu().tolist()
            sev_gold_list = batch["severity"].tolist()
            for index in range(batch_size):
                prediction = ner_pred_list[index]
                gold = ner_gold_list[index]
                ner_preds.extend(prediction)
                ner_gold.extend(gold)
                samples.append(
                    {
                        "ner_pred": prediction,
                        "ner_gold": gold,
                        "category_pred": cat_pred_list[index],
                        "category_gold": cat_gold_list[index],
                        "severity_pred": sev_pred_list[index],
                        "severity_gold": sev_gold_list[index],
                    }
                )
            cat_preds.extend(cat_pred_list)
            cat_gold.extend(cat_gold_list)
            sev_preds.extend(sev_pred_list)
            sev_gold.extend(sev_gold_list)
    return {
        "loss": loss_sum / sample_count if sample_count else 0.0,
        "ner": compute_ner_metrics(ner_preds, ner_gold),
        "category": compute_classification_metrics(cat_preds, cat_gold, [n for _, n in CATEGORIES]),
        "severity": compute_classification_metrics(sev_preds, sev_gold, [n for _, n in SEVERITIES]),
        "samples": samples,
    }


def _without_samples(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "samples"}


def save_model_artifacts(
    output_dir: Path,
    model: CampusRepairModel,
    tokenizer: Any,
    meta: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {key: value.detach().cpu() for key, value in model.state_dict().items()},
        output_dir / "model.pt",
    )
    tokenizer.save_pretrained(output_dir)
    model.bert.config.save_pretrained(output_dir)
    (output_dir / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_config(path: Path | None) -> dict[str, Any]:
    config = dict(DEFAULT_TRAIN_CONFIG)
    if path is not None:
        overrides = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Config file must contain a JSON object")
        config.update(overrides)
    return config


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Train the multi-task BERT repair model")
    parser.add_argument("--model-name", default=None, help="Base model path or hub id")
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--config", type=Path, default=None, help="JSON override file")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", dest="learning_rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    if not (DATA_DIR / "train.json").exists():
        from .data_generator import generate_dataset

        print("data/train.json not found; generating dataset...", flush=True)
        generate_dataset()

    config = load_config(args.config)
    for key in ("epochs", "batch_size", "learning_rate", "seed"):
        override = getattr(args, key)
        if override is not None:
            config[key] = override

    seed = int(config["seed"])
    set_seed(seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    max_len = int(config["max_len"])
    batch_size = int(config["batch_size"])
    epochs = int(config["epochs"])

    source = args.model_name or base_model_source()
    print(f"Loading base model from {source} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        use_fast=True,
        cache_dir=str(HF_CACHE_DIR),
        local_files_only=args.local_files_only,
    )

    train_rows = load_split(DATA_DIR / "train.json")
    val_rows = load_split(DATA_DIR / "val.json")
    test_rows = load_split(DATA_DIR / "test.json")
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    train_dataset = RepairDataset(train_rows, tokenizer, max_len=max_len)
    val_dataset = RepairDataset(val_rows, tokenizer, max_len=max_len)
    test_dataset = RepairDataset(test_rows, tokenizer, max_len=max_len)
    collate = make_collate_fn(tokenizer.pad_token_id)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)

    model = CampusRepairModel(
        model_name=source,
        hidden_size=int(config["hidden_size"]),
        dropout=float(config["dropout"]),
        local_files_only=args.local_files_only,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(total_steps * float(config["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val: dict[str, Any] | None = None

    def composite(metrics: dict[str, Any]) -> float:
        return (
            float(metrics["ner"]["macro_f1"])
            + float(metrics["category"]["macro_f1"])
            + float(metrics["severity"]["macro_f1"])
        ) / 3.0

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            ner_logits, cat_logits, sev_logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
            )
            loss, _ = compute_total_loss(
                ner_logits,
                cat_logits,
                sev_logits,
                batch["labels"],
                batch["category"],
                batch["severity"],
                lambda_ner=float(config["lambda_ner"]),
                lambda_cls=float(config["lambda_cls"]),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
            optimizer.step()
            scheduler.step()
            batch_size_now = batch["input_ids"].size(0)
            running_loss += float(loss.detach()) * batch_size_now
            seen += batch_size_now

        val_metrics = run_evaluation(model, val_loader, device)
        elapsed = time.time() - started
        score = composite(val_metrics)
        entry = {
            "epoch": epoch,
            "train_loss": running_loss / seen if seen else 0.0,
            "val_loss": val_metrics["loss"],
            "ner_token_accuracy": val_metrics["ner"]["token_accuracy"],
            "ner_macro_f1": val_metrics["ner"]["macro_f1"],
            "category_accuracy": val_metrics["category"]["accuracy"],
            "category_macro_f1": val_metrics["category"]["macro_f1"],
            "severity_accuracy": val_metrics["severity"]["accuracy"],
            "severity_macro_f1": val_metrics["severity"]["macro_f1"],
            "score": score,
            "seconds": round(elapsed, 2),
            "val_metrics": _without_samples(val_metrics),
        }
        history.append(entry)
        print(
            f"epoch {epoch}/{epochs} | train_loss={entry['train_loss']:.4f} "
            f"val_loss={entry['val_loss']:.4f} | NER acc={entry['ner_token_accuracy']:.4f} "
            f"F1={entry['ner_macro_f1']:.4f} | cat acc={entry['category_accuracy']:.4f} "
            f"F1={entry['category_macro_f1']:.4f} | sev acc={entry['severity_accuracy']:.4f} "
            f"F1={entry['severity_macro_f1']:.4f} | {elapsed:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val = _without_samples(val_metrics)
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            print(f"  -> new best (score={score:.4f}), checkpoint kept", flush=True)

    if best_state is None:
        best_state = {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        }
        best_val = _without_samples(run_evaluation(model, val_loader, device))
        best_epoch = epochs
    model.load_state_dict(best_state)
    model.to(device)

    output_dir: Path = args.output_dir
    meta: dict[str, Any] = {
        "base_model": portable_model_source(str(source)),
        "hidden_size": int(config["hidden_size"]),
        "dropout": float(config["dropout"]),
        "max_len": max_len,
        "bio_labels": BIO_LABELS,
        "categories": [{"key": key, "label": label} for key, label in CATEGORIES],
        "severities": [{"key": key, "label": label} for key, label in SEVERITIES],
        "best_epoch": best_epoch,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_model_artifacts(output_dir, model, tokenizer, meta)

    test_metrics = run_evaluation(model, test_loader, device)
    test_report = _without_samples(test_metrics)

    from .inference import RepairExtractor

    extractor = RepairExtractor.from_pretrained_dir(output_dir, device=device)
    predictions: list[dict[str, Any]] = []
    for row in test_rows:
        prediction = extractor.extract(row["text"])
        predictions.append(
            {
                "id": row.get("id"),
                "text": row["text"],
                "gold": {
                    "location": row["location"],
                    "facility": row["facility"],
                    "category": row["category"],
                    "severity": row["severity"],
                },
                "prediction": {
                    "location": prediction["location"],
                    "facility": prediction["facility"],
                    "category": prediction["category"],
                    "severity": prediction["severity"],
                    "category_confidence": prediction["category_confidence"],
                    "severity_confidence": prediction["severity_confidence"],
                },
            }
        )
    category_label_to_key = {label: key for key, label in CATEGORIES}
    severity_label_to_key = {label: key for key, label in SEVERITIES}

    def field_matches(item: dict[str, Any], field: str) -> bool:
        gold_value = item["gold"][field]
        pred_value = item["prediction"][field]
        if field == "category":
            return category_label_to_key.get(pred_value) == gold_value
        if field == "severity":
            return severity_label_to_key.get(pred_value) == gold_value
        return gold_value == pred_value

    field_names = ["location", "facility", "category", "severity"]
    field_accuracy = {
        f"{field}_accuracy": sum(field_matches(item, field) for item in predictions)
        / max(1, len(predictions))
        for field in field_names
    }
    field_accuracy["full_match_accuracy"] = (
        sum(all(field_matches(item, field) for field in field_names) for item in predictions)
        / max(1, len(predictions))
    )

    meta["best_val_metrics"] = best_val
    meta["test_metrics"] = test_report
    meta["field_accuracy"] = field_accuracy
    (output_dir / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_gb = round(properties.total_memory / 1024**3, 1)
    else:
        gpu_name = None
        gpu_memory_gb = None
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": str(device),
        "gpu": gpu_name,
        "gpu_memory_gb": gpu_memory_gb,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    full_report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": environment,
        "config": config,
        "base_model": portable_model_source(str(source)),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val,
        "test_metrics": test_report,
        "field_accuracy": field_accuracy,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "train_metrics.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(
            {
                "environment": environment,
                "best_epoch": best_epoch,
                "test_metrics": test_report,
                "field_accuracy": field_accuracy,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (REPORTS_DIR / "test_predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Test results (best epoch %d) ===" % best_epoch, flush=True)
    print(
        "NER token accuracy=%.4f macro F1=%.4f" % (
            test_report["ner"]["token_accuracy"],
            test_report["ner"]["macro_f1"],
        ),
        flush=True,
    )
    print(
        "Category accuracy=%.4f macro F1=%.4f" % (
            test_report["category"]["accuracy"],
            test_report["category"]["macro_f1"],
        ),
        flush=True,
    )
    print(
        "Severity accuracy=%.4f macro F1=%.4f" % (
            test_report["severity"]["accuracy"],
            test_report["severity"]["macro_f1"],
        ),
        flush=True,
    )
    print("Field accuracy: " + json.dumps(field_accuracy, ensure_ascii=False), flush=True)
    print(f"Model saved to {output_dir}", flush=True)
    return full_report


if __name__ == "__main__":
    main()
