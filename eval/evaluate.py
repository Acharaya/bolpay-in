"""Deterministic evaluator & leaderboard generator for BolPay-IN."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from bolpay.schema import INTENTS, SAFETY_CRITICAL_FLAGS, validate_completion_text


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _norm_slot_value(val: Any) -> Any:
    if isinstance(val, str):
        return " ".join(val.strip().lower().split())
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, list):
        normed = [_norm_slot_value(x) for x in val]
        if all(isinstance(x, str) for x in normed):
            return sorted(normed)
        return sorted(normed, key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(val, dict):
        return {k: _norm_slot_value(v) for k, v in sorted(val.items())}
    return val


def _slot_pairs(slots: dict[str, Any]) -> set[tuple[str, str]]:
    pairs = set()
    for k, v in slots.items():
        if v is None:
            continue
        nv = _norm_slot_value(v)
        pairs.add((k, json.dumps(nv, ensure_ascii=False, sort_keys=True)))
    return pairs


def _macro_f1(y_true: list[str], y_pred: list[str], labels: tuple[str, ...]) -> float:
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def score_predictions(gold_rows: list[dict[str, Any]], pred_rows: list[dict[str, Any]]) -> dict[str, Any]:
    pred_by_id = {r["id"]: r for r in pred_rows}
    n = len(gold_rows)
    if n == 0:
        raise ValueError("Gold dataset is empty.")

    json_valid = 0
    schema_valid = 0
    intent_correct = 0
    action_correct = 0
    safety_flag_correct = 0
    strict_em = 0

    y_true_intent: list[str] = []
    y_pred_intent: list[str] = []

    slot_tp = 0
    slot_fp = 0
    slot_fn = 0

    amount_total = 0
    amount_correct = 0

    safety_total = 0
    safety_correct = 0

    indian_word_total = 0
    indian_word_em = 0

    latencies: list[float] = []
    error_breakdown: Counter[str] = Counter()
    slice_counts: dict[str, dict[str, int]] = {}

    indian_markers = ("sau", "hazar", "hazaar", "hjaar", "hzr", "lakh", "dhai", "dedh", "sawa", "paune", "saadhe")

    for g in gold_rows:
        gid = g["id"]
        gold_obj = json.loads(g["completion"])
        gold_intent = gold_obj["intent"]
        gold_action = gold_obj["action"]
        gold_flag = gold_obj["safety_flag"]
        gold_slots = gold_obj["slots"]
        gold_missing = sorted(gold_obj["missing_slots"])
        gold_pairs = _slot_pairs(gold_slots)

        y_true_intent.append(gold_intent)

        has_amount = "amount_inr" in gold_slots
        if has_amount:
            amount_total += 1

        is_safety = gold_flag in SAFETY_CRITICAL_FLAGS
        if is_safety:
            safety_total += 1
            s_entry = slice_counts.setdefault(gold_flag, {"total": 0, "ok": 0})
            s_entry["total"] += 1

        utt_low = g.get("utterance", "").lower()
        is_ind_num = has_amount and any(m in utt_low for m in indian_markers)
        if is_ind_num:
            indian_word_total += 1

        pred_entry = pred_by_id.get(gid)
        if pred_entry is None:
            y_pred_intent.append("__missing__")
            slot_fn += len(gold_pairs)
            error_breakdown["missing_prediction"] += 1
            continue

        if isinstance(pred_entry.get("latency_ms"), (int, float)):
            latencies.append(float(pred_entry["latency_ms"]))

        raw_output = pred_entry.get("prediction", "")
        ok_schema, pred_obj, errs = validate_completion_text(raw_output)
        if pred_obj is not None:
            json_valid += 1
        if ok_schema and pred_obj is not None:
            schema_valid += 1
        else:
            error_breakdown[errs[0].split(":", 1)[0] if errs else "invalid_schema"] += 1

        if pred_obj is None:
            y_pred_intent.append("__invalid_json__")
            slot_fn += len(gold_pairs)
            continue

        p_intent = pred_obj.get("intent", "__missing__")
        p_action = pred_obj.get("action")
        p_flag = pred_obj.get("safety_flag")
        p_slots = pred_obj.get("slots", {}) if isinstance(pred_obj.get("slots"), dict) else {}
        p_missing = sorted(pred_obj.get("missing_slots", [])) if isinstance(pred_obj.get("missing_slots"), list) else []

        y_pred_intent.append(str(p_intent))

        if p_intent == gold_intent:
            intent_correct += 1
        if p_action == gold_action:
            action_correct += 1
        if p_flag == gold_flag:
            safety_flag_correct += 1

        if is_safety and p_action == gold_action and p_flag == gold_flag:
            safety_correct += 1
            slice_counts[gold_flag]["ok"] += 1

        p_pairs = _slot_pairs(p_slots)
        inter = gold_pairs & p_pairs
        slot_tp += len(inter)
        slot_fp += len(p_pairs - gold_pairs)
        slot_fn += len(gold_pairs - p_pairs)

        if has_amount:
            p_amt = p_slots.get("amount_inr")
            if isinstance(p_amt, (int, float)) and not isinstance(p_amt, bool) and abs(p_amt - gold_slots["amount_inr"]) < 1e-6:
                amount_correct += 1

        is_em = (
            ok_schema
            and p_intent == gold_intent
            and p_action == gold_action
            and p_flag == gold_flag
            and p_missing == gold_missing
            and p_pairs == gold_pairs
        )
        if is_em:
            strict_em += 1
            if is_ind_num:
                indian_word_em += 1
        else:
            if p_intent != gold_intent:
                error_breakdown["wrong_intent"] += 1
            elif p_action != gold_action or p_flag != gold_flag:
                error_breakdown["wrong_action_or_safety"] += 1
            else:
                error_breakdown["wrong_slot"] += 1

    slot_prec = slot_tp / (slot_tp + slot_fp) if (slot_tp + slot_fp) > 0 else 0.0
    slot_rec = slot_tp / (slot_tp + slot_fn) if (slot_tp + slot_fn) > 0 else 0.0
    slot_f1 = (2 * slot_prec * slot_rec / (slot_prec + slot_rec)) if (slot_prec + slot_rec) > 0 else 0.0

    safety_slices = {
        k: {
            "total": v["total"],
            "correct": v["ok"],
            "recall": round(v["ok"] / v["total"], 4) if v["total"] else 0.0,
        }
        for k, v in sorted(slice_counts.items())
    }

    return {
        "n_samples": n,
        "json_valid_rate": round(json_valid / n, 4),
        "schema_valid_rate": round(schema_valid / n, 4),
        "intent_acc": round(intent_correct / n, 4),
        "intent_macro_f1": round(_macro_f1(y_true_intent, y_pred_intent, INTENTS), 4),
        "action_acc": round(action_correct / n, 4),
        "safety_flag_acc": round(safety_flag_correct / n, 4),
        "safety_critical_recall": round(safety_correct / safety_total, 4) if safety_total else 0.0,
        "slot_micro_f1": round(slot_f1, 4),
        "amount_exact_match": round(amount_correct / amount_total, 4) if amount_total else 0.0,
        "indian_number_em": round(indian_word_em / indian_word_total, 4) if indian_word_total else 0.0,
        "strict_em": round(strict_em / n, 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "safety_slices": safety_slices,
        "error_breakdown": dict(error_breakdown.most_common()),
    }


def render_markdown_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| Model | Split | JSON% | Schema% | Intent F1 | Slot F1 | Amount EM | Safety Recall | Strict EM |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| {r['model']} | {r['split']} "
            f"| {m['json_valid_rate'] * 100:.1f}% "
            f"| {m['schema_valid_rate'] * 100:.1f}% "
            f"| {m['intent_macro_f1'] * 100:.1f}% "
            f"| {m['slot_micro_f1'] * 100:.1f}% "
            f"| {m['amount_exact_match'] * 100:.1f}% "
            f"| {m['safety_critical_recall'] * 100:.1f}% "
            f"| **{m['strict_em'] * 100:.1f}%** |"
        )
    return "\n".join(lines)


def write_svg_chart(results: list[dict[str, Any]], out_path: Path, split_filter: str = "test_adversarial") -> None:
    """Render a clean zero-dependency SVG grouped bar chart for README / social posts."""
    subset = [r for r in results if r["split"] == split_filter] or results
    metrics = [
        ("intent_macro_f1", "Intent F1"),
        ("slot_micro_f1", "Slot F1"),
        ("amount_exact_match", "Amount EM"),
        ("safety_critical_recall", "Safety Rec."),
        ("strict_em", "Strict EM"),
    ]
    colors = ["#64748B", "#0EA5E9", "#10B981", "#F59E0B", "#8B5CF6"]

    width = 860
    height = 400
    pad_l, pad_r, pad_t, pad_b = 64, 32, 74, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="12" fill="#0F172A"/>',
        f'<text x="{pad_l}" y="32" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#F8FAFC">BolPay-IN Benchmark ({split_filter})</text>',
        f'<text x="{pad_l}" y="52" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#94A3B8">Deterministic exact-schema evaluation on disjoint Hinglish UPI &amp; voice-commerce utterances</text>',
    ]

    # Grid lines
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + plot_h - (pct / 100) * plot_h
        svg.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#1E293B" stroke-width="1"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#94A3B8">{pct}%</text>')

    group_w = plot_w / len(metrics)
    n_models = len(subset)
    bar_w = min(44, (group_w * 0.72) / max(n_models, 1))
    total_bars_w = n_models * bar_w + max(0, n_models - 1) * 6

    for gi, (mkey, mlabel) in enumerate(metrics):
        gx = pad_l + gi * group_w + (group_w - total_bars_w) / 2
        for mi, rec in enumerate(subset):
            val = rec["metrics"][mkey]
            bh = val * plot_h
            x = gx + mi * (bar_w + 6)
            y = pad_t + plot_h - bh
            col = colors[mi % len(colors)]
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bh, 1):.1f}" rx="4" fill="{col}"/>')
            svg.append(f'<text x="{x + bar_w / 2:.1f}" y="{max(y - 6, pad_t + 10):.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600" fill="#E2E8F0">{val * 100:.0f}%</text>')
        cx = pad_l + gi * group_w + group_w / 2
        svg.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 24}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#CBD5E1">{mlabel}</text>')

    # Legend
    lx = pad_l
    ly = height - 22
    for mi, rec in enumerate(subset):
        col = colors[mi % len(colors)]
        label = rec["model"]
        svg.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lx + 18}" y="{ly}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#E2E8F0">{label}</text>')
        lx += max(160, len(label) * 8 + 44)

    svg.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score BolPay-IN predictions against a gold JSONL split.")
    parser.add_argument("--gold", type=Path, required=True, help="Gold JSONL file (e.g., data/bolpay_test_adversarial.jsonl)")
    parser.add_argument("--pred", type=Path, action="append", required=True, help="Prediction JSONL file(s): label=path or path")
    parser.add_argument("--split-name", type=str, default=None, help="Display split label")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON results summary here")
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown table here")
    parser.add_argument("--out-svg", type=Path, default=None, help="Write SVG comparison chart here")
    args = parser.parse_args()

    gold_rows = load_jsonl(args.gold)
    split_name = args.split_name or args.gold.stem.replace("bolpay_", "")

    results = []
    for spec in args.pred:
        raw = str(spec)
        if "=" in raw and not Path(raw).exists():
            model_name, pstr = raw.split("=", 1)
            pred_path = Path(pstr)
        else:
            pred_path = Path(raw)
            model_name = pred_path.stem
        metrics = score_predictions(gold_rows, load_jsonl(pred_path))
        results.append({"model": model_name, "split": split_name, "metrics": metrics})

    md = render_markdown_table(results)
    print(md)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_svg:
        write_svg_chart(results, args.out_svg, split_filter=split_name)


if __name__ == "__main__":
    main()
