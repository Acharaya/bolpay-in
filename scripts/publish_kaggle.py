"""Prepare a clean Kaggle staging folder and optionally upload BolPay-IN to Kaggle.

Requirements:
    pip install kaggle
    Place ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME and KAGGLE_KEY)

Examples:
    python scripts/publish_kaggle.py --username YOUR_KAGGLE_USER --dry-run
    python scripts/publish_kaggle.py --username YOUR_KAGGLE_USER --upload
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
STAGE_DIR = ROOT_DIR / "artifacts" / "kaggle_bundle"


def build_bundle(username: str, slug: str) -> Path:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    files_to_copy = [
        ("data/bolpay_sft_train.jsonl", "bolpay_sft_train.jsonl"),
        ("data/bolpay_dpo_train.jsonl", "bolpay_dpo_train.jsonl"),
        ("data/bolpay_val.jsonl", "bolpay_val.jsonl"),
        ("data/bolpay_test_iid.jsonl", "bolpay_test_iid.jsonl"),
        ("data/bolpay_test_adversarial.jsonl", "bolpay_test_adversarial.jsonl"),
        ("data/bolpay_sft_train.csv", "bolpay_sft_train.csv"),
        ("data/bolpay_dpo_train.csv", "bolpay_dpo_train.csv"),
        ("data/bolpay_sample_50.csv", "bolpay_sample_50.csv"),
        ("data/dataset_stats.json", "dataset_stats.json"),
        ("data/raw/bolpay_raw_noisy_sample.jsonl", "bolpay_raw_noisy_sample.jsonl"),
        ("schema/bolpay_schema.json", "bolpay_schema.json"),
        ("cards/DATASET_CARD.md", "README.md"),
    ]
    for src_rel, dst_name in files_to_copy:
        src = ROOT_DIR / src_rel
        if src.exists():
            shutil.copy2(src, STAGE_DIR / dst_name)

    metadata = {
        "title": "BolPay-IN: Hinglish UPI & Voice-Commerce Parser Dataset",
        "id": f"{username}/{slug}",
        "licenses": [{"name": "apache-2.0"}],
        "subtitle": "Disjoint SFT + DPO + Adversarial dataset for safe offline Hinglish financial NLU",
        "keywords": ["nlp", "india", "hinglish", "fine-tuning", "dpo", "structured-output", "upi"],
    }
    (STAGE_DIR / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return STAGE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and publish BolPay-IN to Kaggle Datasets.")
    parser.add_argument("--username", required=True, help="Your Kaggle username")
    parser.add_argument("--slug", default="bolpay-hinglish-upi-commerce", help="Kaggle dataset slug")
    parser.add_argument("--upload", action="store_true", help="Actually invoke `kaggle datasets create`")
    parser.add_argument("--dry-run", action="store_true", help="Only build staging bundle and print CLI command")
    args = parser.parse_args()

    bundle = build_bundle(args.username, args.slug)
    cmd = ["kaggle", "datasets", "create", "-p", str(bundle), "--dir-mode", "zip"]
    print(f"Prepared Kaggle bundle at: {bundle}")
    print("Upload command:", " ".join(cmd))
    print(f"URL after upload: https://www.kaggle.com/datasets/{args.username}/{args.slug}")

    if args.upload and not args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
