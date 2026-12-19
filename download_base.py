"""下载 bert-base-chinese 基础模型到 models/base/bert-base-chinese。

用法：
    python download_base.py

默认使用 hf-mirror.com 镜像（国内网络更稳定），也可以通过环境变量 HF_ENDPOINT 覆盖。
训练脚本 src/train.py 会优先读取这个本地目录，避免训练时再次访问网络。
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "models" / "base" / "bert-base-chinese"

# 只下载推理/训练需要的文件（不下载 TensorFlow 权重、flax 权重等冗余文件）。
ALLOW_PATTERNS = [
    "config.json",
    "vocab.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
]


def main() -> None:
    from huggingface_hub import snapshot_download

    TARGET.mkdir(parents=True, exist_ok=True)
    print(f"下载 bert-base-chinese -> {TARGET}", flush=True)
    snapshot_download(
        repo_id="bert-base-chinese",
        local_dir=str(TARGET),
        allow_patterns=ALLOW_PATTERNS,
    )
    print("完成：", TARGET, flush=True)


if __name__ == "__main__":
    main()
