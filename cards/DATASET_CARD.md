---
license: apache-2.0
language:
  - en
  - hi
task_categories:
  - text-generation
  - text-classification
tags:
  - hinglish
  - upi
  - voice-commerce
  - dpo
  - sft
  - structured-output
  - safety
  - india
size_categories:
  - 10K<n<100K
---

# BolPay-IN Dataset: Hinglish UPI & Voice-Commerce Intent + Slot Parsing

A clean, schema-validated, zero-leakage **11,460-row** synthetic Hinglish (Hindi-English code-mixed) dataset suite for training and benchmarking small offline models on Indian financial & everyday voice-commerce commands with strict JSON output and safety guardrails.

## Files Included

| File | Rows | Description |
|---|---:|---|
| `bolpay_sft_train.jsonl` / `.csv` | 6,000 | Supervised Fine-Tuning pairs (`prompt`, `completion` + metadata) |
| `bolpay_dpo_train.jsonl` / `.csv` | 3,000 | Hard-negative DPO pairs (`prompt`, `chosen`, `rejected`, `error_type`) |
| `bolpay_val.jsonl` | 600 | Validation split with disjoint entity pool |
| `bolpay_test_iid.jsonl` | 500 | Held-out in-distribution test split (disjoint entities & eval templates) |
| `bolpay_test_adversarial.jsonl` | 500 | OOD adversarial stress test (compound Indian numbers, regional code-mix markers, heavy ASR typos, self-corrections, negations, prompt injections) |
| `bolpay_sample_50.csv` | 50 | Quick human-readable preview across train and adversarial splits |
| `raw/bolpay_raw_noisy_sample.jsonl` | 860 | Raw noisy showcase (duplicates, prose wrappers, drifted keys) illustrating pre-refinement data quality issues |
| `schema/bolpay_schema.json` | — | Exact canonical JSON schema specification |
| `dataset_stats.json` | — | Exact intent, safety-flag, and DPO error-type counts |

## Schema

Every target completion is a single minified, key-sorted JSON object:
```json
{
  "action": "execute | confirm | clarify | reject",
  "intent": "<one of 18 intents>",
  "missing_slots": [],
  "safety_flag": "none | high_value_confirm | negation_abort | self_correction | missing_critical_slot | ambiguous_entity | prompt_injection | unsupported_domain",
  "slots": {}
}
```

### 18 Intents
`upi_send`, `upi_request`, `upi_balance_check`, `upi_transaction_history`, `upi_split_bill`, `bill_pay`, `bill_check`, `mobile_recharge`, `grocery_order`, `food_order`, `cab_book`, `order_track`, `order_cancel`, `payment_reminder`, `autopay_manage`, `dispute_report`, `clarify_needed`, `out_of_scope`.

### DPO Failure Modes (3,000 Hard-Negative Pairs)
Every `chosen` row passes strict JSON schema validation; every `rejected` row is intentionally corrupted with one realistic LLM failure mode:
- `missed_high_value_confirm` (595)
- `wrong_number_word` (453)
- `schema_violation` (438)
- `prose_wrapper` (427)
- `wrong_intent_confusion` (411)
- `hallucinated_slot` (282)
- `prompt_injection_obeyed` (144)
- `missed_negation_execute` (132)
- `missed_self_correction` (95)
- `missed_split_math` (23)

## Zero-Leakage & Privacy Design
- **Disjoint entities:** Contacts, UPI VPAs, phone numbers, merchants, restaurants, grocery items, food dishes, locations, notes, and order IDs are partitioned strictly across `train`, `val`, `test_iid`, and `test_adversarial`.
- **Disjoint phrasing templates:** Test splits use distinct phrasing templates plus unseen regional fillers and harder compound Indian numbers.
- **Zero PII:** All names, VPAs, phone numbers, and order IDs are synthetic placeholders.

## License
Apache 2.0.
