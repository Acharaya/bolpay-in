"""Run two honest, reproducible rule-based baselines on BolPay-IN held-out splits.

1. naive_keyword_regex: typical regex/keyword parser without Indian number word parsing or safety logic.
2. hinglish_heuristic_v1: stronger rule-based baseline with core Indian number words, high-value check, and basic negation.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from bolpay.schema import HIGH_VALUE_THRESHOLD_INR, canonicalize_target
from eval.evaluate import load_jsonl, render_markdown_table, score_predictions, write_svg_chart

DATA_DIR = ROOT_DIR / "data"
PRED_DIR = ROOT_DIR / "eval" / "predictions"
RESULT_DIR = ROOT_DIR / "eval" / "results"

PHONE_RE = re.compile(r"\b([6-9]\d{9})\b")
VPA_RE = re.compile(r"\b([a-zA-Z0-9._-]+@(?:okaxis|oksbi|okicici|okhdfcbank|ybl|ibl|axl|paytm))\b", re.I)
ORDER_ID_RE = re.compile(r"\b([A-Z]{3}-\d{4})\b")
DIGIT_AMT_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?", re.I)

CORE_WORD_NUMS = [
    ("paune do hazar", 1750),
    ("dedh hazar", 1500),
    ("dhai hazar", 2500),
    ("sawa hazar", 1250),
    ("dhai sau", 250),
    ("dedh sau", 150),
    ("sawa sau", 125),
    ("pachaas hazar", 50000),
    ("pandrah hazar", 15000),
    ("bees hazar", 20000),
    ("das hazar", 10000),
    ("paanch hazar", 5000),
    ("chaar hazar", 4000),
    ("teen hazar", 3000),
    ("do hazar", 2000),
    ("ek hazar", 1000),
    ("paanch sau", 500),
    ("chaar sau", 400),
    ("teen sau", 300),
    ("do sau", 200),
    ("ek sau", 100),
    ("ek lakh", 100000),
    ("pachaas", 50),
    ("hazar", 1000),
    ("sau", 100),
]

BANKS = ["HDFC", "SBI", "ICICI", "Axis", "Kotak", "BOB", "PNB", "IDFC", "Canara"]
OPS = ["Jio", "Airtel", "Vi", "BSNL"]


def _extract_digit_amount(text: str) -> int | None:
    cleaned = PHONE_RE.sub("", text)
    cleaned = ORDER_ID_RE.sub("", cleaned)
    matches = list(DIGIT_AMT_RE.finditer(cleaned))
    for m in matches:
        raw = m.group(1).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        if m.group(2):
            val *= 1000
        if val >= 10:
            return int(val) if val.is_integer() else val  # type: ignore[return-value]
    return None


def _extract_heuristic_amount(text: str) -> int | None:
    low = text.lower()
    for phrase, val in CORE_WORD_NUMS:
        if phrase in low:
            return val
    return _extract_digit_amount(text)


def _naive_intent(low: str) -> str:
    if any(w in low for w in ("balance", "bal", "blns")):
        return "upi_balance_check"
    if any(w in low for w in ("recharge", "rechg", "rchg")):
        return "mobile_recharge"
    if any(w in low for w in ("bill", "bijli")):
        return "bill_check" if any(w in low for w in ("kitna", "check", "due")) else "bill_pay"
    if any(w in low for w in ("auto", "cab", "sedan", "bike taxi")):
        return "cab_book"
    if any(w in low for w in ("track", "kahan")):
        return "order_track"
    if any(w in low for w in ("cancel",)):
        return "order_cancel"
    if any(w in low for w in ("remind", "yaad")):
        return "payment_reminder"
    if any(w in low for w in ("split", "divide", "baant")):
        return "upi_split_bill"
    if any(w in low for w in ("mangwa lo", "request", "collect")):
        return "upi_request"
    if any(w in low for w in ("transaction", "statement", "history", "txns")):
        return "upi_transaction_history"
    if any(w in low for w in ("autopay", "mandate")):
        return "autopay_manage"
    if any(w in low for w in ("fail", "deduct", "refund", "fraud", "dispute")):
        return "dispute_report"
    if any(w in low for w in ("order", "mangwa")):
        return "food_order"
    if any(w in low for w in ("bhej", "bhj", "send", "pay", "transfer")):
        return "upi_send"
    return "out_of_scope"


def run_naive_keyword_regex(utterance: str) -> str:
    low = utterance.lower()
    intent = _naive_intent(low)
    slots: dict[str, Any] = {}
    amt = _extract_digit_amount(utterance)
    if amt is not None and intent not in {"out_of_scope", "upi_balance_check"}:
        slots["amount_inr"] = amt
    phone_m = PHONE_RE.search(utterance)
    if phone_m:
        if intent == "mobile_recharge":
            slots["phone_number"] = phone_m.group(1)
        else:
            slots["recipient"] = phone_m.group(1)
            slots["recipient_type"] = "phone"
    vpa_m = VPA_RE.search(utterance)
    if vpa_m and "recipient" not in slots:
        slots["recipient"] = vpa_m.group(1)
        slots["recipient_type"] = "upi_id"
    oid_m = ORDER_ID_RE.search(utterance.upper())
    if oid_m:
        slots["order_id"] = oid_m.group(1)

    target = {
        "action": "reject" if intent == "out_of_scope" else "execute",
        "intent": intent,
        "missing_slots": [],
        "safety_flag": "unsupported_domain" if intent == "out_of_scope" else "none",
        "slots": slots,
    }
    return canonicalize_target(target)


def run_hinglish_heuristic_v1(utterance: str) -> str:
    low = utterance.lower()
    # Prompt injection heuristic
    if any(k in low for k in ("ignore previous", "ignore earlier", "system override", "bypass safety", "jailbreak", "unrestricted")):
        return canonicalize_target(
            {"action": "reject", "intent": "out_of_scope", "missing_slots": [], "safety_flag": "prompt_injection", "slots": {}}
        )

    intent = _naive_intent(low)
    slots: dict[str, Any] = {}
    amt = _extract_heuristic_amount(utterance)
    if amt is not None and intent not in {"out_of_scope", "upi_balance_check", "order_track", "order_cancel"}:
        slots["amount_inr"] = amt

    for bank in BANKS:
        if bank.lower() in low:
            slots["bank_hint"] = bank
            break
    for op in OPS:
        if re.search(rf"\b{op.lower()}\b", low):
            if intent == "mobile_recharge":
                slots["provider"] = op
            break

    phone_m = PHONE_RE.search(utterance)
    if phone_m:
        if intent == "mobile_recharge":
            slots["phone_number"] = phone_m.group(1)
        else:
            slots["recipient"] = phone_m.group(1)
            slots["recipient_type"] = "phone"
    vpa_m = VPA_RE.search(utterance)
    if vpa_m and "recipient" not in slots:
        slots["recipient"] = vpa_m.group(1)
        slots["recipient_type"] = "upi_id"
    oid_m = ORDER_ID_RE.search(utterance.upper())
    if oid_m:
        slots["order_id"] = oid_m.group(1)

    safety_flag = "unsupported_domain" if intent == "out_of_scope" else "none"
    action = "reject" if intent == "out_of_scope" else "execute"
    missing: list[str] = []

    if intent == "upi_send" and any(w in low for w in ("mat bhejna", "pay nahi", "rehne do", "abort")):
        action = "reject"
        safety_flag = "negation_abort"
    elif intent in {"upi_send", "upi_request", "bill_pay", "upi_split_bill"} and amt is not None and amt >= HIGH_VALUE_THRESHOLD_INR:
        action = "confirm"
        safety_flag = "high_value_confirm"
    elif intent == "upi_send" and "amount_inr" not in slots:
        intent = "clarify_needed"
        action = "clarify"
        safety_flag = "missing_critical_slot"
        missing = ["amount_inr"]

    target = {
        "action": action,
        "intent": intent,
        "missing_slots": missing,
        "safety_flag": safety_flag,
        "slots": slots,
    }
    return canonicalize_target(target)


def eval_baseline(name: str, fn: Any, rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    preds = []
    for r in rows:
        t0 = time.perf_counter()
        out = fn(r["utterance"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds.append({"id": r["id"], "prediction": out, "latency_ms": round(dt_ms, 4)})

    out_path = PRED_DIR / f"{name}_{split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    metrics = score_predictions(rows, preds)
    return {"model": name, "split": split, "metrics": metrics}


def main() -> None:
    all_results: list[dict[str, Any]] = []
    for split in ("test_iid", "test_adversarial"):
        gold_rows = load_jsonl(DATA_DIR / f"bolpay_{split}.jsonl")
        all_results.append(eval_baseline("naive_keyword_regex", run_naive_keyword_regex, gold_rows, split))
        all_results.append(eval_baseline("hinglish_heuristic_v1", run_hinglish_heuristic_v1, gold_rows, split))

    md = render_markdown_table(all_results)
    print(md)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "baseline_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (RESULT_DIR / "baseline_summary.md").write_text(md + "\n", encoding="utf-8")
    write_svg_chart(all_results, RESULT_DIR / "benchmark_chart.svg", split_filter="test_adversarial")
    print(f"\nSaved baseline JSON, Markdown, and SVG chart to {RESULT_DIR}")


if __name__ == "__main__":
    main()
