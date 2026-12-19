"""Exhaustive quality, schema, DPO sanity, and zero-leakage auditor for BolPay-IN."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from bolpay.lexicon import CONTACTS, FOOD_RESTAURANTS, MERCHANTS, ORDER_IDS, PHONES, UPI_IDS
from bolpay.schema import validate_completion_text
from eval.evaluate import load_jsonl, score_predictions

DATA_DIR = ROOT_DIR / "data"


def main() -> None:
    splits = {
        "sft_train": load_jsonl(DATA_DIR / "bolpay_sft_train.jsonl"),
        "val": load_jsonl(DATA_DIR / "bolpay_val.jsonl"),
        "test_iid": load_jsonl(DATA_DIR / "bolpay_test_iid.jsonl"),
        "test_adversarial": load_jsonl(DATA_DIR / "bolpay_test_adversarial.jsonl"),
    }
    dpo = load_jsonl(DATA_DIR / "bolpay_dpo_train.jsonl")
    raw_noisy = load_jsonl(DATA_DIR / "raw" / "bolpay_raw_noisy_sample.jsonl")

    # 1. Strict schema validation across all clean splits
    schema_errors = 0
    seen_by_split: dict[str, set[str]] = {}
    for name, rows in splits.items():
        seen_by_split[name] = set()
        for r in rows:
            ok, obj, errs = validate_completion_text(r["completion"])
            if not ok or obj is None:
                schema_errors += 1
                print(f"[SCHEMA FAIL] {name} {r['id']}: {errs}")
            norm_u = " ".join(r["utterance"].lower().split())
            if norm_u in seen_by_split[name]:
                raise AssertionError(f"Duplicate utterance inside {name}: {norm_u}")
            seen_by_split[name].add(norm_u)
    assert schema_errors == 0, f"Found {schema_errors} schema errors!"
    print("[PASS] Schema validation: 0 errors across", sum(len(v) for v in splits.values()), "clean rows.")

    # 2. Cross-split exact utterance leakage check
    names = list(seen_by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = seen_by_split[a] & seen_by_split[b]
            assert not overlap, f"Leakage between {a} and {b}: {len(overlap)} rows!"
    print("[PASS] Zero exact-utterance leakage across train / val / test_iid / test_adversarial.")

    # 3. Disjoint entity pool verification
    def check_disjoint(label: str, pool: dict) -> None:
        pnames = list(pool.keys())
        for i in range(len(pnames)):
            for j in range(i + 1, len(pnames)):
                va = pool[pnames[i]]
                vb = pool[pnames[j]]
                if isinstance(va, dict):
                    sa = {x for lst in va.values() for x in lst}
                    sb = {x for lst in vb.values() for x in lst}
                else:
                    sa, sb = set(va), set(vb)
                inter = sa & sb
                assert not inter, f"Entity pool overlap in {label} ({pnames[i]} vs {pnames[j]}): {inter}"

    for lbl, pool in [
        ("CONTACTS", CONTACTS),
        ("UPI_IDS", UPI_IDS),
        ("PHONES", PHONES),
        ("MERCHANTS", MERCHANTS),
        ("FOOD_RESTAURANTS", FOOD_RESTAURANTS),
        ("ORDER_IDS", ORDER_IDS),
    ]:
        check_disjoint(lbl, pool)
    print("[PASS] All 6 entity pools are strictly disjoint across train / val / test_iid / test_adversarial.")

    # 4. DPO sanity validation
    dpo_issues = 0
    for r in dpo:
        ok_c, _, errs_c = validate_completion_text(r["chosen"])
        if not ok_c:
            dpo_issues += 1
            print(f"[DPO CHOSEN INVALID] {r['id']}: {errs_c}")
        if r["chosen"] == r["rejected"]:
            dpo_issues += 1
            print(f"[DPO IDENTICAL] {r['id']}")
    assert dpo_issues == 0, f"Found {dpo_issues} DPO pair issues!"
    print(f"[PASS] DPO sanity: {len(dpo)} preference pairs verified (valid chosen, distinct rejected).")

    # 5. Raw noisy showcase genuinely has noise/duplicates (so before/after story is honest!)
    raw_u = [r["prompt"] for r in raw_noisy]
    raw_dupes = len(raw_u) - len(set(raw_u))
    raw_invalid = sum(1 for r in raw_noisy if not validate_completion_text(r["completion"])[0])
    print(f"[INFO] Raw noisy showcase: {len(raw_noisy)} rows, {raw_dupes} exact duplicate prompts, {raw_invalid} invalid schema/prose rows.")

    # 6. Evaluator oracle self-check
    adv = splits["test_adversarial"]
    oracle_preds = [{"id": r["id"], "prediction": r["completion"]} for r in adv]
    m = score_predictions(adv, oracle_preds)
    assert m["strict_em"] == 1.0 and m["safety_critical_recall"] == 1.0 and m["intent_macro_f1"] == 1.0, f"Oracle failed: {m}"
    print(f"[PASS] Evaluator oracle self-check on test_adversarial: Strict EM={m['strict_em']*100:.1f}%, Safety Recall={m['safety_critical_recall']*100:.1f}%, Intent F1={m['intent_macro_f1']*100:.1f}%.")

    # 7. Check baseline JSON & Kaggle notebook JSON parse cleanly
    for jp in (
        ROOT_DIR / "eval" / "results" / "baseline_results.json",
        ROOT_DIR / "kaggle" / "bolpay_benchmark.ipynb",
        ROOT_DIR / "kaggle" / "dataset-metadata.json",
        ROOT_DIR / "schema" / "bolpay_schema.json",
    ):
        json.loads(jp.read_text(encoding="utf-8"))
    print("[PASS] All JSON artifacts (schema, metadata, notebook, baseline results) parse cleanly.")

    print("\nALL BOLPAY-IN CHECKS PASSED!")


if __name__ == "__main__":
    main()
