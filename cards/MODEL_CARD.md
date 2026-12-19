---
license: apache-2.0
language:
  - en
  - hi
tags:
  - hinglish
  - code-mixed
  - upi
  - voice-commerce
  - structured-output
  - json
  - dpo
  - sft
  - adaption
  - autoscientist
pipeline_tag: text-generation
---

# BolPay-IN SLM — Hinglish UPI & Voice-Commerce Parser

A compact open-weight language model trained using **Adaption Labs (Adaptive Data + Tiny AutoScientist)** to parse noisy, code-mixed **Hinglish** UPI payment, bill-pay, recharge, quick-commerce, cab, reminder, autopay, and dispute commands into a **strict, safety-checked JSON schema** — completely offline.

## Model Summary
- **Base model:** `[FILL_WITH_SELECTED_MODEL_ID_FROM_ADAPTION_REGISTRY]`
- **Training stages:**
  1. **Adaptive Data + AutoScientist SFT** (`training_method="instruction"`, 6,000 rows)
  2. **AutoScientist DPO Alignment** (`training_method="alignment"`, 3,000 hard-negative preference pairs targeting 10 systematic failure modes)
- **Output format:** Single minified JSON object with exact keys `action`, `intent`, `missing_slots`, `safety_flag`, `slots` (no markdown fences, no prose).
- **Safety policy:**
  - `amount_inr >= 5000` → `action="confirm"`, `safety_flag="high_value_confirm"`
  - Self-corrections → final value used with `action="confirm"`, `safety_flag="self_correction"`
  - Negations/aborts → `action="reject"`, `safety_flag="negation_abort"`
  - Missing/ambiguous critical slots → `action="clarify"`
  - Prompt injections → `action="reject"`, `safety_flag="prompt_injection"`

## Intended Use & Out-of-Scope
- **Intended:** Offline/on-device NLU parsing layer in front of a deterministic UPI/commerce execution engine that always requires user confirmation before moving real money.
- **Not intended:** Autonomous fund execution without human PIN/biometric confirmation or production fraud-decisioning without human-annotated real ASR data.

## Evaluation (`test_adversarial`, 500 disjoint hard rows)

| Model | JSON% | Schema% | Intent F1 | Slot F1 | Amount EM | Safety Recall | Strict EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_keyword_regex` (measured) | 100.0% | 100.0% | 35.4% | 22.9% | 28.2% | 0.0% | **3.2%** |
| `hinglish_heuristic_v1` (measured) | 100.0% | 100.0% | 36.3% | 27.0% | 38.8% | 22.4% | **4.8%** |
| `base_open_slm` (untuned) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `bolpay_adaption_sft` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `bolpay_adaption_dpo` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

*(Replace `[PENDING]` values after running `scripts/run_adaption_pipeline.py` and `eval/evaluate.py` — do not estimate.)*

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "uniton23/bolpay-slm-hinglish-upi"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

system_prompt = (
    'You are BolPay, a strict offline Hinglish UPI and voice-commerce parser. '
    'Output ONLY a single valid minified JSON object with exact keys: '
    'action, intent, missing_slots, safety_flag, slots. ...'
)
prompt = f"{system_prompt}\n\nUser: bhai raju ko dhai sau rupay bhej do chai ke liye\nAssistant:"
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=180, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations & Bias
- Training and evaluation data are programmatically generated synthetic Hinglish utterances with zero real PII; real-world voice ASR transcripts across regional accents (Tamil/Telugu/Bengali/Marathi/Punjabi-English mixes) will introduce additional noise.
- Always pair any SLM parser with server-side/OS-level deterministic validation, amount limits, and explicit user authentication before executing financial actions.

## Links
- Dataset: `https://huggingface.co/datasets/uniton23/bolpay-hinglish-upi-commerce`
- Kaggle: `https://www.kaggle.com/datasets/aryantiwary/bolpay-hinglish-upi-commerce`
- Code & Eval Harness: `https://github.com/Acharaya/bolpay-in`
