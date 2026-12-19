"""从 GitHub Release 下载训练好的 model.pt 到 models/repair-bert/。

仓库里提交了模型配置与分词器文件（config.json / tokenizer* / model_meta.json），
但 model.pt 约 400MB，不适合直接放进 Git 仓库，因此作为 Release 附件发布。

用法：
    python scripts/download_model.py
    python scripts/download_model.py --url <Release 附件直链>
    python scripts/download_model.py --tag v1.0.0

默认仓库：InfiniteX117/campus-repair-bert；默认 Release tag：v1.0.0。
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "InfiniteX117/campus-repair-bert"
DEFAULT_TAG = "v1.0.0"
ASSET_NAME = "model.pt"
TARGET = ROOT / "models" / "repair-bert" / ASSET_NAME


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    headers = {"User-Agent": "campus-repair-bert/download_model"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        with tmp.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded * 100 / total
                    print(
                        f"\r下载中 {downloaded / 1048576:.1f} / {total / 1048576:.1f} MB "
                        f"({percent:.0f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r下载中 {downloaded / 1048576:.1f} MB", end="", flush=True)
    print()
    tmp.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载训练好的 model.pt")
    parser.add_argument("--url", default=None, help="直接指定下载地址")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    args = parser.parse_args()

    if TARGET.exists():
        print(f"已存在：{TARGET}（如需重新下载请先删除）")
        return

    url = args.url or (
        f"https://github.com/{args.repo}/releases/download/{args.tag}/{ASSET_NAME}"
    )
    print(f"下载 {url}")
    try:
        download(url, TARGET)
    except Exception as exc:  # 给出可操作提示而不是堆栈
        print(f"下载失败：{exc}", file=sys.stderr)
        print(
            "请检查网络，或手动从 GitHub Release 页面下载 model.pt 并放到：\n"
            f"  {TARGET}\n"
            "也可运行 `python -m src.train` 在本地重新训练。",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"已保存到 {TARGET}")


if __name__ == "__main__":
    main()
