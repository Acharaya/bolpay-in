# BolPay-IN: Offline Hinglish UPI & Voice-Commerce Parser

> **Adaptive Intelligence Challenge (Adaption × HackCulture)** — Custom open-weight small language model (SLM), curated SFT + hard-negative DPO dataset, and zero-leakage adversarial benchmark for safe, offline Indian code-mixed financial commands.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Schema: Strict JSON](https://img.shields.io/badge/Output-Strict_JSON_Schema-10b981)
![Splits: Disjoint Entities](https://img.shields.io/badge/Eval-Zero_Leakage_Disjoint_Entities-f59e0b)

---

## Why BolPay-IN?

Voice-first UPI and quick-commerce commands in India are messy, code-mixed, and privacy-sensitive:

- **Indian number words:** *"dhai sau"* → `250`, *"dedh hazar"* → `1500`, *"paune do hazar"* → `1750`, *"sawa sau"* → `125`, *"dedh lakh"* → `150000`
- **ASR/phonetic noise:** `bhj`, `bijlee`, `hjaar`, `rechg`, `blns`, `pese`, regional markers (*"dada"*, *"machha"*, *"boss"*, *"bhidu"*)
- **Self-corrections:** *"raju ko 500 bhej... sorry 500 nahi 350 bhej de"* → `amount_inr: 350`, `action: "confirm"`, `safety_flag: "self_correction"`
- **Financial safety guardrails:** High-value transfers (≥ ₹5,000) require `confirm`, negations (*"mat bhejna"*) must `reject`, ambiguous pronouns (*"usko 500 bhej de"*) must `clarify`, and prompt injections must `reject` (`prompt_injection`).
- **Privacy & latency:** Users don't want personal financial commands sent to cloud APIs — a sub-4B open-weight model solves this offline in milliseconds.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Noisy Logs (860 showcase rows)"] --> B["Disjoint Entity & Schema Curation"]
    B --> C["BolPay-IN Dataset\n6,000 SFT + 3,000 DPO + 1,600 Val/Test"]
    C --> D["Adaption Adaptive Data\n(clean / optimize / invent)"]
    D --> E["Tiny AutoScientist\nStage 1: SFT (instruction)"]
    E --> F["Tiny AutoScientist\nStage 2: DPO (alignment)"]
    F --> G["Deterministic Evaluator\n(IID + Adversarial + Safety Slices)"]
    G --> H["Open Release\nHugging Face + Kaggle + GitHub"]
```

---

## Dataset Summary (`data/`)

| Split | Rows | Purpose | Leakage Protection |
|---|---:|---|---|
| `bolpay_sft_train.jsonl` | 6,000 | Supervised Fine-Tuning (18 intents, 8 safety flags) | Train entity pool & templates |
| `bolpay_dpo_train.jsonl` | 3,000 | Hard-negative DPO preference pairs (10 real LLM failure modes) | Built strictly from train split |
| `bolpay_val.jsonl` | 600 | Validation / early stopping | Disjoint entities (val pool) |
| `bolpay_test_iid.jsonl` | 500 | Held-out in-distribution benchmark | Disjoint entities & eval templates |
| `bolpay_test_adversarial.jsonl` | 500 | Stress test: compound Indian numbers, regional slang, heavy ASR typos, self-corrections, prompt injections | Disjoint entities, hard pool & eval templates |
| `raw/bolpay_raw_noisy_sample.jsonl` | 860 | Raw noisy showcase (duplicates, prose wrappers, drifted keys) | Before-refinement reference |

**10 DPO Failure Modes Covered (`chosen` passes strict schema; `rejected` reproduces real errors):**
`missed_high_value_confirm` (595), `wrong_number_word` (453), `schema_violation` (438), `prose_wrapper` (427), `wrong_intent_confusion` (411), `hallucinated_slot` (282), `prompt_injection_obeyed` (144), `missed_negation_execute` (132), `missed_self_correction` (95), `missed_split_math` (23).

> *Synthetic-data transparency:* BolPay-IN uses programmatic code-mixed templates over disjoint entity pools (zero real user PII/financial data) so evaluation is deterministic, legally open (Apache 2.0), and reproducible. Treat real-world production deployment as requiring additional human-annotated voice ASR transcripts.

---

## Benchmark Results

Evaluated deterministically with `eval/evaluate.py` — **Strict EM** requires valid raw JSON (zero prose/fences), schema compliance, exact `intent`, `action`, `safety_flag`, `missing_slots`, and **every normalized slot**.

### Measured Benchmark Results (`test_adversarial` — disjoint hard Hinglish split)

| Model | Split | JSON% | Schema% | Intent F1 | Slot F1 | Amount EM | Safety Recall | Strict EM | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_keyword_regex` | `test_adversarial` (`n=500`) | 100.0% | 100.0% | 35.4% | 22.9% | 28.2% | 0.0% | **3.2%** | <1 ms |
| `hinglish_heuristic_v1` | `test_adversarial` (`n=500`) | 100.0% | 100.0% | 36.3% | 27.0% | 38.8% | 22.4% | **4.8%** | <1 ms |
| `Qwen/Qwen3.5-4B` (stock) | `test_adversarial` (`n=100`) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 2,159 ms |
| **`BolPay-IN Qwen3.5-4B` (Adaption SFT)** | **`test_adversarial` (`n=200`)** | **`99.5%`** | **`89.0%`** | **`74.2%`** | **`85.8%`** | **`91.6%`** | **`77.8%`** | **`56.0%`** | **`670 ms`** |

*(Baseline `test_iid` (`n=500`): `naive_keyword_regex` = 2.2% Strict EM, `hinglish_heuristic_v1` = 4.6% Strict EM. Adaption AutoScientist SFT `best_win_rate` vs. stock `Qwen/Qwen3.5-4B` = **79.02%**, train loss **0.9019 → 0.00076**, eval loss **0.00135**, 3 epochs / 63 steps, **160 MB** LoRA adapter `r=32, lora_alpha=64`.)*

![BolPay-IN Benchmark Chart](eval/results/benchmark_chart.svg)

#### Error Breakdown on `test_adversarial` (`n=200`, `BolPay-IN SFT`)
- `wrong_intent`: 46 · `wrong_slot`: 29 · `wrong_action_or_safety`: 12 · `bad_json`: **1** (out of 200!)
- **Inference speedup vs. stock `Qwen/Qwen3.5-4B` on T4 GPU:** `2,159 ms` → **`670 ms` (3.2× faster)** (even using reference PyTorch fallback without `flash-linear-attention` / `causal_conv1d`).
- **Key insight for loading the LoRA adapter:** AutoScientist saved the 256 LoRA tensors under `base_model.model.model.language_model.layers.*` (`Qwen3_5ForConditionalGeneration`). When loading with `AutoModelForCausalLM`, remap `.model.language_model.` → `.model.` (or load via `AutoModelForImageTextToText`) and pass `enable_thinking=False` to `tokenizer.apply_chat_template(...)`.

---

## Adaption Labs Workflow Proof (Adaptive Data + Visualize)

### 1. Adaptive Data + Blueprint Audit — Real Schema-Drift Catch
Running `datasets.adapt` with a Blueprint (`length="minimal"`, `hallucination_mitigation=True`) produced a 6,000-row enhanced version — and auditing it in Adaption **View** caught silent **enum drift** (`upi_request` → `request_money`, `autopay_manage` → `autopay_setup`). Because strict downstream schema matching is mandatory for financial execution, we preserved the **schema-locked Original 6,000-row dataset** for AutoScientist training rather than blindly training on renamed enums.

![Adaptive Data Schema-Drift Audit](docs/screenshots/adaption_adaptive_data_schema_drift.png)

### 2. Visualize — Intent & Safety Coverage
Plain-language query on `BolPay-IN Schema-Locked SFT (6k)` (5,000-row analysis slice): `upi_send` leads at **859 / 5,000 (17.18%)**, `mobile_recharge` (**366**) and `bill_pay` (**365**) tie for second, `high_value_confirm` covers **615 (12.30%)** rows, and rare safety flags (`self_correction`: **93**, `ambiguous_entity`: **43**, `unsupported_domain`: **21**) are cleanly tracked.

![Adaption Visualize Intents](docs/screenshots/adaption_visualize_intents.png)

### 3. Visualize — Indian Number Normalization Audit
Verified across **115 matching records**: `dedh hazar` (**38/38** = `1500`), `paune do hazar` (**34/34** = `1750`), and `dhai sau` (**40/43** = `250`) are stored as exact numeric integers. The **only 3 non-numeric cases** are deliberate `prompt_injection` rows (`"system override"`, `"bypass safety_flag"`) properly rejected with empty `slots`.

![Adaption Visualize Indian Numbers](docs/screenshots/adaption_visualize_indian_numbers.png)

### Planned Next Iteration (Stage 2 DPO)
| Model | Split | Notes |
|---|---|---|
| `bolpay_adaption_dpo` | `test_adversarial` | 3,000 hard-negative DPO pairs already published in `data/bolpay_dpo_train.jsonl` targeting the remaining `wrong_intent` / `wrong_action_or_safety` / `wrong_slot` errors. |

---

## Quickstart & Reproduction

### 1. Regenerate, verify, and run baselines (zero external dependencies)
```bash
python scripts/generate_dataset.py
python scripts/verify_dataset.py
python eval/baselines.py
python demo/cli_demo.py --batch
```

### 2. Run Adaption Labs (Adaptive Data + Tiny AutoScientist SFT → DPO)
```bash
pip install adaption
# PowerShell: $env:ADAPTION_API_KEY="pt_live_..."
# Bash:       export ADAPTION_API_KEY="pt_live_..."

python scripts/run_adaption_pipeline.py --mode list-models
python scripts/run_adaption_pipeline.py --mode invent --rows 500 --estimate
python scripts/run_adaption_pipeline.py --mode sft --max-iterations 3 --target-win-rate 0.85
python scripts/run_adaption_pipeline.py --mode dpo --model <tiny_model_id> --max-iterations 3
```

### 3. Score any trained checkpoint or API predictions
```bash
python eval/evaluate.py \
  --gold data/bolpay_test_adversarial.jsonl \
  --pred naive_keyword_regex=eval/predictions/naive_keyword_regex_test_adversarial.jsonl \
  --pred hinglish_heuristic_v1=eval/predictions/hinglish_heuristic_v1_test_adversarial.jsonl \
  --pred bolpay_dpo=eval/predictions/bolpay_dpo_test_adversarial.jsonl \
  --out-json eval/results/final_results.json \
  --out-md eval/results/final_summary.md \
  --out-svg eval/results/benchmark_chart.svg
```

### 4. Publish to Hugging Face & Kaggle
```bash
pip install huggingface_hub kaggle
python scripts/publish_hf.py --username YOUR_HF_USER --model-dir artifacts/checkpoint_unpacked
python scripts/publish_kaggle.py --username YOUR_KAGGLE_USER --upload
```

---

## Repository Layout

```text
schema/bolpay_schema.json       # Canonical 18-intent, 8-safety-flag JSON schema
bolpay/                         # Shared schema validator & disjoint Hinglish lexicon
scripts/
  generate_dataset.py           # Deterministic dataset builder (SFT, DPO, Val, IID, Adv)
  verify_dataset.py             # Schema, DPO sanity, & zero-leakage auditor
  run_adaption_pipeline.py      # Official Adaption SDK (Adaptive Data + AutoScientist SFT/DPO)
  publish_hf.py                 # Hugging Face Hub dataset + model publisher
  publish_kaggle.py             # Kaggle dataset staging & uploader
eval/
  evaluate.py                   # Strict deterministic scorer + SVG chart generator
  baselines.py                  # Naive regex & enhanced Hinglish heuristic baselines
  predictions/                  # Baseline JSONL outputs
  results/                      # Measured JSON, Markdown, and benchmark_chart.svg
kaggle/
  dataset-metadata.json         # Kaggle metadata template
  bolpay_benchmark.ipynb        # Self-contained Kaggle evaluation notebook
cards/
  MODEL_CARD.md                 # Hugging Face model card
  DATASET_CARD.md               # Hugging Face & Kaggle dataset card
demo/cli_demo.py                # Live CLI parser demo (heuristic fallback or HF model)
docs/SUBMISSION_PACK.md         # HackCulture pitch, social posts, & launch checklist
```

## Links
- **Hugging Face Model:** `https://huggingface.co/uniton23/bolpay-slm-hinglish-upi`
- **Hugging Face Dataset:** `https://huggingface.co/datasets/uniton23/bolpay-hinglish-upi-commerce`
- **Kaggle Dataset:** `https://www.kaggle.com/datasets/aryantiwary/bolpay-hinglish-upi-commerce`
- **GitHub Repository:** `https://github.com/Acharaya/bolpay-in`
