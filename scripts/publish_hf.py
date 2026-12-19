"""Publish BolPay-IN dataset and trained model checkpoint to Hugging Face Hub.

Requirements:
    pip install huggingface_hub
    export HF_TOKEN=hf_...

Examples:
    python scripts/publish_hf.py --username YOUR_HF_USER --dataset-only --dry-run
    python scripts/publish_hf.py --username YOUR_HF_USER --model-dir artifacts/checkpoint_unpacked
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload BolPay-IN dataset/model to Hugging Face Hub.")
    parser.add_argument("--username", required=True, help="Your Hugging Face username or org")
    parser.add_argument("--dataset-repo", default="bolpay-hinglish-upi-commerce", help="Dataset repo name")
    parser.add_argument("--model-repo", default="bolpay-slm-hinglish-upi", help="Model repo name")
    parser.add_argument("--model-dir", type=Path, default=None, help="Local unpacked model checkpoint directory")
    parser.add_argument("--dataset-only", action="store_true", help="Only publish the dataset")
    parser.add_argument("--dry-run", action="store_true", help="Print upload plan without calling HF Hub")
    args = parser.parse_args()

    ds_repo_id = f"{args.username}/{args.dataset_repo}"
    mdl_repo_id = f"{args.username}/{args.model_repo}"

    ds_files = [
        "data/bolpay_sft_train.jsonl",
        "data/bolpay_dpo_train.jsonl",
        "data/bolpay_val.jsonl",
        "data/bolpay_test_iid.jsonl",
        "data/bolpay_test_adversarial.jsonl",
        "data/bolpay_sample_50.csv",
        "data/dataset_stats.json",
        "data/raw/bolpay_raw_noisy_sample.jsonl",
        "schema/bolpay_schema.json",
        "cards/DATASET_CARD.md",
    ]

    if args.dry_run:
        print(f"[dry-run] Would create/update dataset repo: https://huggingface.co/datasets/{ds_repo_id}")
        for f in ds_files:
            print(f"  - {f}")
        if not args.dataset_only:
            print(f"[dry-run] Would create/update model repo: https://huggingface.co/{mdl_repo_id}")
            print(f"  - model_dir: {args.model_dir or '(not set yet — pass --model-dir after extracting .tgz)'}")
            print("  - cards/MODEL_CARD.md -> README.md")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Create a write token at https://huggingface.co/settings/tokens")

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    api = HfApi(token=token)
    api.create_repo(repo_id=ds_repo_id, repo_type="dataset", exist_ok=True)
    for rel in ds_files:
        fp = ROOT_DIR / rel
        if not fp.exists():
            continue
        path_in_repo = "README.md" if rel == "cards/DATASET_CARD.md" else rel
        api.upload_file(path_or_fileobj=str(fp), path_in_repo=path_in_repo, repo_id=ds_repo_id, repo_type="dataset")
    print(f"Published dataset -> https://huggingface.co/datasets/{ds_repo_id}")

    if not args.dataset_only:
        if not args.model_dir or not args.model_dir.exists():
            raise SystemExit("Pass --model-dir pointing to your unpacked AutoScientist checkpoint directory.")
        api.create_repo(repo_id=mdl_repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(args.model_dir), repo_id=mdl_repo_id, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(ROOT_DIR / "cards" / "MODEL_CARD.md"),
            path_in_repo="README.md",
            repo_id=mdl_repo_id,
            repo_type="model",
        )
        print(f"Published model -> https://huggingface.co/{mdl_repo_id}")


if __name__ == "__main__":
    main()
