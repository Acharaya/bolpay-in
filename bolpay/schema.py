"""Canonical schema, normalization, formatting, and validation helpers for BolPay-IN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT_DIR / "schema" / "bolpay_schema.json"


def load_schema() -> dict[str, Any]:
    with SCHEMA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


SCHEMA = load_schema()
INTENTS: tuple[str, ...] = tuple(SCHEMA["intents"])
ACTIONS: tuple[str, ...] = tuple(SCHEMA["actions"])
SAFETY_FLAGS: tuple[str, ...] = tuple(SCHEMA["safety_flags"])
SAFETY_CRITICAL_FLAGS: set[str] = set(SCHEMA["safety_critical_flags"])
ENUMS: dict[str, set[str]] = {k: set(v) for k, v in SCHEMA["enums"].items()}
SLOT_TYPES: dict[str, str] = dict(SCHEMA["slot_types"])
REQUIRED_TOP_KEYS: set[str] = set(SCHEMA["required_top_keys"])
HIGH_VALUE_THRESHOLD_INR: int = int(SCHEMA["high_value_threshold_inr"])
SYSTEM_PROMPT: str = SCHEMA["system_prompt"]


def format_prompt(utterance: str) -> str:
    """Format a user utterance with the compact canonical system prompt."""
    return f"{SYSTEM_PROMPT}\n\nUser: {utterance.strip()}"


def canonicalize_target(obj: dict[str, Any]) -> str:
    """Serialize a target dict into deterministic compact sorted JSON."""
    clean_slots = {k: v for k, v in sorted(obj.get("slots", {}).items()) if v is not None}
    normalized = {
        "action": obj["action"],
        "intent": obj["intent"],
        "missing_slots": sorted(obj.get("missing_slots", [])),
        "safety_flag": obj["safety_flag"],
        "slots": clean_slots,
    }
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_json_strict(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse strictly raw JSON with no surrounding prose or markdown fences."""
    stripped = text.strip()
    if not stripped:
        return None, "empty_output"
    if stripped.startswith("```") or stripped.endswith("```"):
        return None, "markdown_fence_wrapper"
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error:{exc.msg}"
    if not isinstance(parsed, dict):
        return None, "root_not_object"
    return parsed, None


def validate_object(obj: dict[str, Any]) -> list[str]:
    """Return a list of schema violation strings (empty means valid)."""
    errors: list[str] = []
    keys = set(obj.keys())
    missing = REQUIRED_TOP_KEYS - keys
    extra = keys - REQUIRED_TOP_KEYS
    if missing:
        errors.append(f"missing_top_keys:{sorted(missing)}")
    if extra:
        errors.append(f"extra_top_keys:{sorted(extra)}")

    intent = obj.get("intent")
    if intent not in INTENTS:
        errors.append(f"invalid_intent:{intent}")

    action = obj.get("action")
    if action not in ACTIONS:
        errors.append(f"invalid_action:{action}")

    safety_flag = obj.get("safety_flag")
    if safety_flag not in SAFETY_FLAGS:
        errors.append(f"invalid_safety_flag:{safety_flag}")

    missing_slots = obj.get("missing_slots")
    if not isinstance(missing_slots, list) or not all(isinstance(x, str) for x in missing_slots):
        errors.append("invalid_missing_slots_type")

    slots = obj.get("slots")
    if not isinstance(slots, dict):
        errors.append("invalid_slots_type")
        return errors

    for key, val in slots.items():
        if key not in SLOT_TYPES:
            errors.append(f"unknown_slot:{key}")
            continue
        expected = SLOT_TYPES[key]
        if expected == "string":
            if not isinstance(val, str) or not val.strip():
                errors.append(f"invalid_string_slot:{key}")
        elif expected == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
                errors.append(f"invalid_number_slot:{key}:{val}")
        elif expected == "integer":
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                errors.append(f"invalid_int_slot:{key}:{val}")
        elif expected.startswith("enum:"):
            enum_name = expected.split(":", 1)[1]
            if val not in ENUMS[enum_name]:
                errors.append(f"invalid_enum_slot:{key}:{val}")
        elif expected == "list:string":
            if not isinstance(val, list) or not val or not all(isinstance(x, str) and x.strip() for x in val):
                errors.append(f"invalid_list_string_slot:{key}")
        elif expected == "list:item":
            if not isinstance(val, list) or not val:
                errors.append(f"invalid_items_slot:{key}")
            else:
                for idx, item in enumerate(val):
                    if not isinstance(item, dict):
                        errors.append(f"invalid_item_type:{idx}")
                        continue
                    if not isinstance(item.get("name"), str) or not item["name"].strip():
                        errors.append(f"invalid_item_name:{idx}")
                    qty = item.get("qty")
                    if isinstance(qty, bool) or not isinstance(qty, (int, float)) or qty <= 0:
                        errors.append(f"invalid_item_qty:{idx}")
                    if not isinstance(item.get("unit"), str) or not item["unit"].strip():
                        errors.append(f"invalid_item_unit:{idx}")

    return errors


def validate_completion_text(text: str) -> tuple[bool, dict[str, Any] | None, list[str]]:
    obj, parse_err = parse_json_strict(text)
    if parse_err is not None or obj is None:
        return False, None, [parse_err or "parse_failed"]
    errs = validate_object(obj)
    return len(errs) == 0, obj, errs
