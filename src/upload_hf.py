"""Publish a LoRA adapter with its model card on Hugging Face.

Usage: python src/upload_hf.py --adapter outputs/lora/mamay_sft_units --repo <user>/<name> --card model_card.md [--private]
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--card", required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    adapter = Path(args.adapter)
    shutil.copy(args.card, adapter / "README.md")

    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(adapter), repo_id=args.repo,
                      allow_patterns=["*.json", "*.safetensors", "*.md", "*.jinja", "tokenizer*"])
    print(f"https://huggingface.co/{args.repo}")
