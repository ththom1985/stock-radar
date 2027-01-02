"""Rule change log (audit 2026-12, M12): date, version and change per rule."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

CHANGELOG_PATH = Path(__file__).with_name("rule_changelog.json")
_REQUIRED = ("date", "version", "component", "change")


def load_rule_changelog(path: Path = CHANGELOG_PATH) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "stock-radar-rule-changelog":
        raise ValueError("unsupported rule changelog schema")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("rule changelog has no entries")
    previous = ""
    for entry in entries:
        if any(not isinstance(entry.get(key), str) or not entry[key].strip() for key in _REQUIRED):
            raise ValueError(f"rule changelog entry is incomplete: {entry}")
        date.fromisoformat(entry["date"])
        if entry["date"] < previous:
            raise ValueError("rule changelog must be append-only in date order")
        previous = entry["date"]
    if not isinstance(payload.get("current_rules_version"), str):
        raise ValueError("rule changelog needs current_rules_version")
    return payload


def current_rules_version() -> str:
    try:
        return load_rule_changelog()["current_rules_version"]
    except (OSError, ValueError, json.JSONDecodeError):
        return "unknown"
