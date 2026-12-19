"""Run inference on an unpacked AutoScientist checkpoint (.tgz) or Hugging Face model repo
and save BolPay-IN predictions JSONL for `eval/evaluate.py`.

Handles BOTH:
- Full merged Hugging Face checkpoint directories (contains config.json + *.safetensors/*.bin)
- LoRA adapter directories (contains adapter_config.json + adapter_model.safetensors)

Run on a GPU machine (e.g., Kaggle T4 / Google Colab T4) for fast scoring (~2-3 min for 500 rows):
    pip install transformers torch accelerate peft safetensors
    python scripts/score_checkpoint.py --model-dir artifacts/checkpoint_unpacked --base-model Qwen/Qwen3.5-4B --split test_adversarial --label bolpay_sft
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from bolpay.schema import format_prompt

DATA_DIR = ROOT_DIR / "data"
PRED_DIR = ROOT_DIR / "eval" / "predictions"


def extract_json_line(text: str) -> str:
    """Return raw model completion trimmed cleanly without altering formatting defects (honest eval!)."""
    stripped = text.strip()
    if not stripped:
        return ""
    # Stop at the first newline only if the model continued rambling after a blank line;
    # keep fences/prose intact so JSON% honestly penalizes prose wrappers.
    return stripped.split("\n\n", 1)[0].strip()


def load_model_and_tokenizer(model_dir: str, base_model: str | None, use_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mpath = Path(model_dir)
    is_lora = mpath.exists() and (mpath / "adapter_config.json").exists()
    tok_src = model_dir if (mpath.exists() and (mpath / "tokenizer_config.json").exists()) else (base_model or model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16 if torch.cuda.is_available() else torch.float32

    if is_lora:
        if not base_model:
            cfg = json.loads((mpath / "adapter_config.json").read_text(encoding="utf-8"))
            base_model = cfg.get("base_model_name_or_path")
        if not base_model:
            raise SystemExit("LoRA adapter detected — pass --base-model Qwen/Qwen3.5-4B")
        from peft import PeftModel

        print(f"Loading base model {base_model} + LoRA adapter {model_dir} ...")
        base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        model = PeftModel.from_pretrained(base, model_dir)
    else:
        print(f"Loading model {model_dir} ...")
        model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)

    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an unpacked BolPay-IN checkpoint on held-out JSONL.")
    parser.add_argument("--model-dir", required=True, help="Local checkpoint directory or Hugging Face repo ID")
    parser.add_argument("--base-model", default=None, help="Base model ID if --model-dir is a LoRA adapter")
    parser.add_argument("--split", default="test_adversarial", choices=["val", "test_iid", "test_adversarial"])
    parser.add_argument("--label", default="bolpay_sft", help="Label for output predictions file")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--prompt-style", choices=["raw", "chat"], default="raw", help="Try 'raw' (prompt+\\nAssistant:) or 'chat' (tokenizer.apply_chat_template)")
    parser.add_argument("--use-4bit", action="store_true")
    args = parser.parse_args()

    gold_path = DATA_DIR / f"bolpay_{args.split}.jsonl"
    rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    import torch

    model, tokenizer = load_model_and_tokenizer(args.model_dir, args.base_model, args.use_4bit)

    def build_input(row: dict) -> str:
        prompt = row.get("prompt") or format_prompt(row["utterance"])
        if args.prompt_style == "chat" and hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt + "\n"

    out_path = PRED_DIR / f"{args.label}_{args.split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        texts = [build_input(r) for r in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0 / len(batch)
        prompt_len = inputs["input_ids"].shape[1]
        for row, seq in zip(batch, gen):
            decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            results.append(
                {
                    "id": row["id"],
                    "prediction": extract_json_line(decoded),
                    "latency_ms": round(dt_ms, 2),
                }
            )
        print(f"  Scored {min(start + args.batch_size, len(rows))}/{len(rows)} rows...")

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved predictions to {out_path}")
    print(
        f"Score now:\n  python eval/evaluate.py --gold {gold_path} --pred {args.label}={out_path}"
    )


if __name__ == "__main__":
    main()
