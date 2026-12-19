"""End-to-end Adaption Labs pipeline for BolPay-IN (Adaptive Data + Tiny AutoScientist SFT & DPO).

Uses the official `adaption` Python SDK (`pip install adaption`) and reads `ADAPTION_API_KEY`
from your environment. Always supports `--dry-run` so you can verify parameters before spending credits.

Examples:
    python scripts/run_adaption_pipeline.py --mode list-models
    python scripts/run_adaption_pipeline.py --mode invent --rows 500 --estimate
    python scripts/run_adaption_pipeline.py --mode sft --dry-run
    python scripts/run_adaption_pipeline.py --mode sft --max-iterations 3 --target-win-rate 0.85
    python scripts/run_adaption_pipeline.py --mode dpo --model <tiny_model_id> --max-iterations 3
    python scripts/run_adaption_pipeline.py --mode eval-api --model qwen3.5-397b --split test_adversarial --limit 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PRED_DIR = ROOT_DIR / "eval" / "predictions"


def _require_client() -> Any:
    if not os.environ.get("ADAPTION_API_KEY"):
        raise SystemExit(
            "ADAPTION_API_KEY is not set. Export it first:\n"
            "  PowerShell: $env:ADAPTION_API_KEY='pt_live_...'\n"
            "  Bash:       export ADAPTION_API_KEY='pt_live_...'"
        )
    try:
        from adaption import Adaption
    except ImportError as exc:
        raise SystemExit("Adaption SDK not installed. Run: pip install adaption") from exc
    return Adaption()


def _wait_for_row_count(client: Any, dataset_id: str, timeout: int = 300) -> int | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.datasets.get_status(dataset_id)
        if status.row_count is not None:
            return int(status.row_count)
        time.sleep(2)
    return None


def cmd_list_models(args: argparse.Namespace) -> None:
    if args.dry_run:
        print("[dry-run] Would call client.autoscientist.list_models() to inspect available base model IDs.")
        return
    client = _require_client()
    resp = client.autoscientist.list_models()
    print("Available Adaption AutoScientist models:")
    for m in resp.models:
        print(
            f"  - id={m.id} | size={getattr(m, 'api_model_size', '?')} | "
            f"name={m.display_name} | methods={m.methods} | training_types={m.training_types}"
        )


def cmd_invent(args: argparse.Namespace) -> None:
    prompt = (
        "Generate diverse, noisy Hinglish (Hindi-English code-mixed) Indian UPI payment, bill pay, "
        "mobile recharge, grocery order, food order, cab booking, autopay, dispute, and safety-trap "
        "voice commands paired with ONLY a single strict minified JSON object with exact keys: "
        "action, intent, missing_slots, safety_flag, slots. Include Indian number words (dhai sau, "
        "dedh hazar, paune do hazar, sawa sau, saadhe teen hazar), ASR typos, self-corrections, "
        "negations, high-value >=5000 INR confirmations, and prompt injection rejections."
    )
    payload = {
        "dataset_prompt": prompt,
        "name": "BolPay-IN Invented Hard Slice",
        "rows": args.rows,
        "training_type": "instruction_dataset",
        "idempotency_key": f"bolpay-invent-{args.rows}-v1",
        "estimate": args.estimate,
    }
    if args.dry_run:
        print("[dry-run] Would call client.datasets.invent with:")
        print(json.dumps(payload, indent=2))
        return
    client = _require_client()
    res = client.datasets.invent(**payload)
    print(f"datasets.invent response: {res}")


def cmd_sft(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset or (DATA_DIR / "bolpay_sft_train.csv"))
    column_mapping = {"prompt": "prompt", "completion": "completion"}
    config = {
        "dataset_path": str(dataset_path),
        "dataset_id": args.dataset_id,
        "run_adaptive_data": not args.skip_adapt,
        "estimate_only": args.estimate,
        "column_mapping": column_mapping,
        "training_method": "instruction",
        "data_format": "instruction",
        "max_iterations": args.max_iterations,
        "target_win_rate": args.target_win_rate,
        "model": args.model,
        "output_archive": str(ARTIFACTS_DIR / "bolpay_sft_best_checkpoint.tgz"),
    }
    if args.dry_run:
        print("[dry-run] Would execute BolPay-IN SFT pipeline:")
        print(json.dumps(config, indent=2))
        return

    client = _require_client()
    if args.dataset_id:
        dataset_id = args.dataset_id
        print(f"[1/4] Reusing existing dataset_id = {dataset_id}")
    else:
        if not dataset_path.exists():
            raise SystemExit(f"Dataset file not found: {dataset_path}")
        print(f"[1/4] Uploading {dataset_path} ...")
        if args.skip_adapt:
            upload = client.datasets.upload_file(
                str(dataset_path),
                name="BolPay-IN Schema-Locked SFT (6k)",
                processing_mode="raw",
                column_mapping=column_mapping,
            )
        else:
            upload = client.datasets.upload_file(str(dataset_path), name="BolPay-IN SFT Train (6k)")
        dataset_id = upload.dataset_id
        print(f"      dataset_id = {dataset_id}")
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS_DIR / "sft_dataset_id.txt").write_text(dataset_id, encoding="utf-8")

    row_count = _wait_for_row_count(client, dataset_id)
    print(f"      indexed rows = {row_count}")

    if args.skip_adapt:
        print("      Waiting for raw dataset materialization to finish ...")
        st = client.datasets.wait_for_completion(dataset_id, timeout=600)
        print(f"      dataset status = {getattr(st, 'status', st)}")

    if args.estimate:
        print("[estimate] Checking Adaptive Data credit estimate (no credits spent) ...")
        est = client.datasets.adapt(
            dataset_id,
            column_mapping=column_mapping,
            training_type="instruction_dataset",
            estimate=True,
        )
        print(f"      estimate = {est}")
        print(f"      Saved dataset_id={dataset_id} — rerun with --dataset-id {dataset_id} to proceed.")
        return

    if not args.skip_adapt:
        print("[2/4] Running Adaptive Data optimization with Blueprint (datasets.adapt) ...")
        brand_controls = {
            "length": "minimal",
            "hallucination_mitigation": True,
            "blueprint": (
                "Output MUST remain ONLY a single valid minified JSON object with exact keys: "
                "action, intent, missing_slots, safety_flag, slots. Never add prose or markdown fences. "
                "Normalize Indian number words (dhai sau=250, dedh hazar=1500, sawa sau=125, "
                "paune do hazar=1750) to numeric amount_inr. Enforce financial safety: "
                "amount_inr >= 5000 requires action='confirm' and safety_flag='high_value_confirm'; "
                "use final value for self-corrections (action='confirm', safety_flag='self_correction'); "
                "reject negations/aborts (safety_flag='negation_abort') and prompt injections "
                "(safety_flag='prompt_injection'); set action='clarify' when required slots are missing."
            ),
        }
        adapt_kwargs: dict[str, Any] = {
            "column_mapping": column_mapping,
            "training_type": "instruction_dataset",
            "brand_controls": brand_controls,
        }
        if args.max_rows:
            adapt_kwargs["job_specification"] = {"max_rows": args.max_rows}
        job = client.datasets.adapt(dataset_id, **adapt_kwargs)
        print(
            f"      est_minutes={getattr(job, 'estimated_minutes', '?')} "
            f"est_credits={getattr(job, 'estimated_credits_consumed', '?')}"
        )
        client.datasets.wait_for_completion(dataset_id, timeout=7200)
        ds_info = client.datasets.get(dataset_id)
        summary = getattr(ds_info, "evaluation_summary", None)
        if summary:
            print(f"      Adaptive Data grade: {summary.grade_before} -> {summary.grade_after}")
        if args.adapt_only:
            print(f"      Adaptive Data complete (--adapt-only). dataset_id={dataset_id}")
            print("      Next: inspect adapted rows + run Visualize in Adaption UI before launching AutoScientist!")
            return
    else:
        print("[2/4] Skipping Adaptive Data step (--skip-adapt).")

    print("[3/4] Launching AutoScientist (instruction SFT) ...")
    create_kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "training_method": "instruction",
        "data_format": "instruction",
        "column_mapping": column_mapping,
        "max_iterations": args.max_iterations,
        "target_win_rate": args.target_win_rate,
    }
    if args.model:
        create_kwargs["model"] = args.model
    run = client.autoscientist.create(**create_kwargs)
    print(f"      run_id = {run.id} | model = {run.model} | initial status = {run.status}")

    run = client.autoscientist.wait_for_completion(run.id)
    if run.status != "succeeded":
        raise SystemExit(f"AutoScientist run ended with status={run.status}, error={getattr(run, 'error', None)}")
    print(f"      SUCCEEDED! best_win_rate = {getattr(run, 'best_win_rate', None)}")

    _save_run_metadata("sft", run, dataset_id)
    _download_checkpoint(client, run.id, ARTIFACTS_DIR / "bolpay_sft_best_checkpoint.tgz")


def cmd_dpo(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset or (DATA_DIR / "bolpay_dpo_train.csv"))
    column_mapping = {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}
    config = {
        "dataset_path": str(dataset_path),
        "column_mapping": column_mapping,
        "training_method": "alignment",
        "max_iterations": args.max_iterations,
        "target_win_rate": args.target_win_rate,
        "model": args.model,
        "output_archive": str(ARTIFACTS_DIR / "bolpay_dpo_best_checkpoint.tgz"),
    }
    if args.dry_run:
        print("[dry-run] Would execute BolPay-IN DPO alignment pipeline:")
        print(json.dumps(config, indent=2))
        return

    if not dataset_path.exists():
        raise SystemExit(f"Dataset file not found: {dataset_path}")

    client = _require_client()
    print(f"[1/3] Uploading DPO preference pairs {dataset_path} ...")
    upload = client.datasets.upload_file(
        str(dataset_path),
        name="BolPay-IN Hard-Negative DPO (3k)",
        processing_mode="raw",
        column_mapping=column_mapping,
    )
    dataset_id = upload.dataset_id
    print(f"      dataset_id = {dataset_id}")
    _wait_for_row_count(client, dataset_id)
    st = client.datasets.wait_for_completion(dataset_id, timeout=600)
    print(f"      dataset status = {getattr(st, 'status', st)}")

    print("[2/3] Launching AutoScientist (alignment / DPO) ...")
    create_kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "training_method": "alignment",
        "column_mapping": column_mapping,
        "max_iterations": args.max_iterations,
        "target_win_rate": args.target_win_rate,
    }
    if args.model:
        create_kwargs["model"] = args.model
    run = client.autoscientist.create(**create_kwargs)
    print(f"      run_id = {run.id} | initial status = {run.status}")

    run = client.autoscientist.wait_for_completion(run.id)
    if run.status != "succeeded":
        raise SystemExit(f"AutoScientist DPO run ended with status={run.status}, error={getattr(run, 'error', None)}")
    print(f"      SUCCEEDED! best_win_rate = {getattr(run, 'best_win_rate', None)}")

    _save_run_metadata("dpo", run, dataset_id)
    _download_checkpoint(client, run.id, ARTIFACTS_DIR / "bolpay_dpo_best_checkpoint.tgz")


def _download_checkpoint(client: Any, run_id: str, out_path: Path) -> None:
    print(f"[download] Fetching checkpoint for run_id={run_id} ...")
    run = client.autoscientist.get(run_id)
    if not getattr(run, "download_available", False):
        print("      WARNING: checkpoint is not marked download_available yet; check Adaption UI.")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with client.autoscientist.with_streaming_response.download(run_id) as response:
        response.stream_to_file(str(out_path))
    print(f"      Saved checkpoint archive to {out_path}")


def _save_run_metadata(stage: str, run: Any, dataset_id: str) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "stage": stage,
        "dataset_id": dataset_id,
        "run_id": getattr(run, "id", None),
        "status": getattr(run, "status", None),
        "best_win_rate": getattr(run, "best_win_rate", None),
        "download_available": getattr(run, "download_available", None),
    }
    meta_path = ARTIFACTS_DIR / f"adaption_{stage}_run.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"      Wrote run metadata to {meta_path}")


def cmd_eval_api(args: argparse.Namespace) -> None:
    gold_path = DATA_DIR / f"bolpay_{args.split}.jsonl"
    out_path = PRED_DIR / f"{args.label or args.model.replace('/', '_')}_{args.split}.jsonl"
    if args.dry_run:
        print(f"[dry-run] Would query model={args.model} on {gold_path} (limit={args.limit}) -> {out_path}")
        return
    client = _require_client()
    rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for idx, row in enumerate(rows, start=1):
            t0 = time.perf_counter()
            resp = client.responses.create(model=args.model, input=row["prompt"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            pred_text = getattr(resp, "output_text", "")
            fh.write(json.dumps({"id": row["id"], "prediction": pred_text, "latency_ms": round(dt_ms, 2)}, ensure_ascii=False) + "\n")
            if idx % 25 == 0 or idx == len(rows):
                print(f"  Scored {idx}/{len(rows)} rows...")
    print(f"Saved predictions to {out_path}. Run eval/evaluate.py to compute metrics.")


def main() -> None:
    parser = argparse.ArgumentParser(description="BolPay-IN Adaption Labs pipeline")
    parser.add_argument("--mode", required=True, choices=["list-models", "invent", "sft", "dpo", "eval-api"])
    parser.add_argument("--dataset", type=str, default=None, help="Override input CSV/JSONL path")
    parser.add_argument("--dataset-id", type=str, default=None, help="Reuse an already-uploaded Adaption dataset_id")
    parser.add_argument("--model", type=str, default=None, help="Model ID from `client.training_models.list()` (or API model for eval-api)")
    parser.add_argument("--max-iterations", type=int, default=3, help="AutoScientist max iterations (1-5)")
    parser.add_argument("--target-win-rate", type=float, default=0.85, help="Early-stop target win rate")
    parser.add_argument("--skip-adapt", action="store_true", help="Skip Adaptive Data step in SFT mode")
    parser.add_argument("--adapt-only", action="store_true", help="Stop after Adaptive Data finishes so you can inspect/Visualize before training")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional max_rows cap for Adaptive Data")
    parser.add_argument("--rows", type=int, default=500, help="Row count for --mode invent")
    parser.add_argument("--estimate", action="store_true", help="Estimate credit cost for --mode invent without generating")
    parser.add_argument("--split", type=str, default="test_adversarial", choices=["val", "test_iid", "test_adversarial"])
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on rows for --mode eval-api")
    parser.add_argument("--label", type=str, default=None, help="Prediction label for --mode eval-api")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without making API calls")
    args = parser.parse_args()

    dispatch = {
        "list-models": cmd_list_models,
        "invent": cmd_invent,
        "sft": cmd_sft,
        "dpo": cmd_dpo,
        "eval-api": cmd_eval_api,
    }
    dispatch[args.mode](args)


if __name__ == "__main__":
    main()
