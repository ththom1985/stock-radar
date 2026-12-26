"""Append-only expert observation journal and horizon outcome evaluation."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from .config import DATA
from .persistence import effective_path

LOG_PATH = DATA / "recommendation_log.jsonl"
OUTCOME_PATH = DATA / "recommendation_outcomes.jsonl"
HORIZONS = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
MIN_CALIBRATION_WINDOWS = 100
# Audit 2026-12 (M12): forward cohort of the decision categories.
FORWARD_COHORT_ID = "radar-kategorien-v1"
CATEGORY_HORIZON = "category"
CATEGORIES = ("idealfall", "guenstig", "teuer")
JOURNAL_BENCHMARK = "world_tr_eur"


def _read_jsonl(path):
    resolved = effective_path(path, for_write=False)
    if not resolved.exists():
        return []
    rows = []
    for line_number, line in enumerate(
        resolved.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"corrupt JSONL {resolved}:{line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"invalid JSONL object {resolved}:{line_number}")
        rows.append(value)
    return rows


# The full signal payload was ~90% of the log and is never read back. It pushed
# the file past GitHub's 100 MB limit on 2026-12-20. Tier and contributing groups
# remain; older payloads stay available in the git history.
RETIRED_FIELDS = frozenset({"alternative_signals"})


def _write_jsonl(path, rows):
    resolved = effective_path(path, for_write=True)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.{os.getpid()}.tmp")
    text = "".join(
        json.dumps(
            {key: value for key, value in row.items() if key not in RETIRED_FIELDS},
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
        for row in rows
    )
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, resolved)


def _observation_id(observed_date, symbol, horizon):
    value = f"{observed_date}|{symbol}|{horizon}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:24]


def record_top_observations(rows, rankings, generated_at):
    observed_at = datetime.fromisoformat(str(generated_at).replace("Z", "+00:00"))
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    observed_date = observed_at.date().isoformat()
    existing = _read_jsonl(LOG_PATH)
    existing_ids = {row.get("id") for row in existing}
    by_symbol = {row.get("symbol"): row for row in rows}
    additions = []
    for horizon in ("long_term", "short_term"):
        for rank, item in enumerate(rankings.get(horizon) or [], 1):
            symbol = item.get("symbol")
            source = by_symbol.get(symbol) or {}
            observation_id = _observation_id(observed_date, symbol, horizon)
            if observation_id in existing_ids:
                continue
            analysis = source.get("expert_analysis") or {}
            detail = analysis.get(horizon) or {}
            additions.append(
                {
                    "id": observation_id,
                    "observed_at": observed_at.astimezone(timezone.utc).isoformat(),
                    "bar_date": source.get("bar_date"),
                    "symbol": symbol,
                    "name": source.get("display_name_full") or source.get("name"),
                    "currency": source.get("currency"),
                    "price_local": source.get("price_local"),
                    "horizon": horizon,
                    "rank": rank,
                    "score": detail.get("score"),
                    "coverage_pct": detail.get("coverage_pct"),
                    "signal": analysis.get("signal"),
                    "evidence_quality": analysis.get("evidence_quality"),
                    "components": detail.get("components"),
                    "confluence_tier": (
                        source.get("alternative_signals") or {}
                    ).get("confluence_tier"),
                    "contributing_groups": (
                        source.get("alternative_signals") or {}
                    ).get("contributing_groups") or [],
                    "actionable": False,
                }
            )
    if additions:
        _write_jsonl(LOG_PATH, [*existing, *additions])
    return additions


def record_confluence_observations(rows, generated_at):
    observed_at = datetime.fromisoformat(str(generated_at).replace("Z", "+00:00"))
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    observed_date = observed_at.date().isoformat()
    existing = _read_jsonl(LOG_PATH)
    existing_ids = {row.get("id") for row in existing}
    additions = []
    for row in rows:
        alternative = row.get("alternative_signals") or {}
        if alternative.get("activation_status") != "active":
            continue
        observation_id = _observation_id(
            observed_date, row.get("symbol"), "confluence"
        )
        if observation_id in existing_ids:
            continue
        additions.append(
            {
                "id": observation_id,
                "observed_at": observed_at.astimezone(timezone.utc).isoformat(),
                "bar_date": row.get("bar_date"),
                "symbol": row.get("symbol"),
                "name": row.get("display_name_full") or row.get("name"),
                "currency": row.get("currency"),
                "price_local": row.get("price_local"),
                "horizon": "confluence",
                "score": alternative.get("confluence_score"),
                "signal": "confluence_active",
                "confluence_tier": alternative.get("confluence_tier"),
                "contributing_groups": alternative.get("contributing_groups") or [],
                "actionable": False,
            }
        )
    if additions:
        _write_jsonl(LOG_PATH, [*existing, *additions])
    return additions


def category_members(question_views):
    """Map the decision lists to forward-cohort categories."""
    members = []
    for item in (question_views or {}).get("cheap_with_potential") or []:
        code = (item.get("situation") or {}).get("code")
        members.append(("idealfall" if code == "ideal" else "guenstig", item))
    for item in (question_views or {}).get("expensive_now") or []:
        members.append(("teuer", item))
    return [(category, item) for category, item in members if item.get("symbol")]


def record_category_observations(rows, question_views, generated_at, rules_version):
    """Freeze today's category members with price and rule version (append-only)."""
    observed_at = datetime.fromisoformat(str(generated_at).replace("Z", "+00:00"))
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    observed_date = observed_at.date().isoformat()
    existing = _read_jsonl(LOG_PATH)
    existing_ids = {row.get("id") for row in existing}
    by_symbol = {row.get("symbol"): row for row in rows}
    additions = []
    for category, item in category_members(question_views):
        symbol = item["symbol"]
        source = by_symbol.get(symbol) or {}
        observation_id = _observation_id(
            observed_date, symbol, f"{CATEGORY_HORIZON}:{category}"
        )
        if observation_id in existing_ids or not source.get("bar_date"):
            continue
        existing_ids.add(observation_id)
        additions.append(
            {
                "id": observation_id,
                "cohort_id": FORWARD_COHORT_ID,
                "rules_version": rules_version,
                "observed_at": observed_at.astimezone(timezone.utc).isoformat(),
                "bar_date": source.get("bar_date"),
                "symbol": symbol,
                "name": source.get("display_name_full") or source.get("name"),
                "currency": source.get("currency"),
                "price_local": source.get("price_local"),
                "horizon": CATEGORY_HORIZON,
                "category": category,
                "situation": (item.get("situation") or {}).get("code"),
                "deal_quality": (item.get("deal_quality") or {}).get("score"),
                "discount_pct": item.get("discount_pct"),
                "premium_pct": item.get("premium_pct"),
                "actionable": False,
            }
        )
    if additions:
        _write_jsonl(LOG_PATH, [*existing, *additions])
    return additions


def _fx_to_eur(currency, day, eurusd_by_date):
    """Local -> EUR factor for one date; only USD and EUR are supported."""
    if currency == "EUR":
        return 1.0
    if currency == "USD":
        rate = ((eurusd_by_date or {}).get(day) or {}).get("close")
        return 1.0 / rate if isinstance(rate, (int, float)) and rate > 0 else None
    return None


def _excess_return(observation, start_day, end_day, end_price, benchmark_series, eurusd_by_date):
    entry = observation.get("price_local")
    bench = benchmark_series or {}
    start_bench, end_bench = bench.get(start_day), bench.get(end_day)
    if not (isinstance(start_bench, (int, float)) and isinstance(end_bench, (int, float))):
        return None, None, "benchmark_series_missing_for_dates"
    fx_start = _fx_to_eur(observation.get("currency"), start_day, eurusd_by_date)
    fx_end = _fx_to_eur(observation.get("currency"), end_day, eurusd_by_date)
    if fx_start is None or fx_end is None:
        return None, None, "fx_history_unavailable_for_currency"
    instrument_eur = (end_price * fx_end) / (entry * fx_start) - 1.0
    benchmark = end_bench / start_bench - 1.0
    return (
        round(instrument_eur * 100.0, 4),
        round((instrument_eur - benchmark) * 100.0, 4),
        None,
    )


def evaluate_mature_observations(price_histories, benchmark_series=None, eurusd_by_date=None):
    observations = _read_jsonl(LOG_PATH)
    outcomes = _read_jsonl(OUTCOME_PATH)
    existing = {(row.get("observation_id"), row.get("horizon")) for row in outcomes}
    additions = []
    for observation in observations:
        history = price_histories.get(observation.get("symbol"))
        if history is None or getattr(history, "empty", True):
            continue
        bar_date = observation.get("bar_date")
        if not bar_date:
            continue
        dates = [index.date().isoformat() for index in history.index]
        try:
            start_index = dates.index(bar_date)
        except ValueError:
            continue
        entry_price = observation.get("price_local")
        if not isinstance(entry_price, (int, float)) or entry_price <= 0:
            continue
        for horizon, sessions in HORIZONS.items():
            key = (observation["id"], horizon)
            end_index = start_index + sessions
            if key in existing or end_index >= len(history):
                continue
            end_price = float(history.iloc[end_index]["RawClose"])
            return_pct = (end_price / entry_price - 1.0) * 100.0
            return_eur, excess, excess_reason = _excess_return(
                observation, bar_date, dates[end_index], end_price,
                benchmark_series, eurusd_by_date,
            )
            additions.append(
                {
                    "observation_id": observation["id"],
                    "symbol": observation["symbol"],
                    "category": observation.get("category"),
                    "cohort_id": observation.get("cohort_id"),
                    "rules_version": observation.get("rules_version"),
                    "return_eur_pct": return_eur,
                    "excess_return_pct": excess,
                    "excess_benchmark": JOURNAL_BENCHMARK,
                    "excess_unavailable_reason": excess_reason,
                    "horizon": horizon,
                    "sessions": sessions,
                    "start_bar_date": bar_date,
                    "end_bar_date": dates[end_index],
                    "start_price_local": entry_price,
                    "end_price_local": end_price,
                    "return_pct": round(return_pct, 4),
                    "positive": return_pct > 0,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
    if additions:
        _write_jsonl(OUTCOME_PATH, [*outcomes, *additions])
    return additions


def journal_summary():
    observations = _read_jsonl(LOG_PATH)
    outcomes = _read_jsonl(OUTCOME_PATH)
    by_horizon = {}
    for horizon in HORIZONS:
        # The category forward cohort is reported separately below.
        subset = [
            row for row in outcomes
            if row.get("horizon") == horizon and row.get("cohort_id") != FORWARD_COHORT_ID
        ]
        by_horizon[horizon] = {
            "evaluated": len(subset),
            "positive": sum(bool(row.get("positive")) for row in subset),
            "hit_rate_pct": (
                round(
                    sum(bool(row.get("positive")) for row in subset)
                    / len(subset)
                    * 100.0,
                    1,
                )
                if subset
                else None
            ),
            "calibration_status": (
                "calibrated"
                if len(subset) >= MIN_CALIBRATION_WINDOWS * 3
                else "coarse"
                if len(subset) >= MIN_CALIBRATION_WINDOWS
                else "uncalibrated"
            ),
            "minimum_windows": MIN_CALIBRATION_WINDOWS,
            "windows_remaining": max(0, MIN_CALIBRATION_WINDOWS - len(subset)),
            "probability_band": (
                [
                    max(0, round(
                        sum(bool(row.get("positive")) for row in subset)
                        / len(subset) * 100 - 10
                    )),
                    min(100, round(
                        sum(bool(row.get("positive")) for row in subset)
                        / len(subset) * 100 + 10
                    )),
                ]
                if len(subset) >= MIN_CALIBRATION_WINDOWS
                else None
            ),
        }
    cohort_observations = [
        row for row in observations if row.get("cohort_id") == FORWARD_COHORT_ID
    ]
    cohort_outcomes = [
        row for row in outcomes if row.get("cohort_id") == FORWARD_COHORT_ID
    ]
    by_category = {}
    for category in CATEGORIES:
        members = [row for row in cohort_observations if row.get("category") == category]
        horizons = {}
        for horizon in HORIZONS:
            subset = [
                row for row in cohort_outcomes
                if row.get("category") == category and row.get("horizon") == horizon
            ]
            excess = [
                row["excess_return_pct"] for row in subset
                if isinstance(row.get("excess_return_pct"), (int, float))
            ]
            horizons[horizon] = {
                "evaluated": len(subset),
                "with_excess": len(excess),
                "average_excess_return_pct": (
                    round(sum(excess) / len(excess), 2) if excess else None
                ),
                "median_excess_return_pct": (
                    round(median(excess), 2) if excess else None
                ),
                "beat_benchmark_pct": (
                    round(sum(value > 0 for value in excess) / len(excess) * 100.0, 1)
                    if excess else None
                ),
            }
        by_category[category] = {
            "observations": len(members),
            "distinct_symbols": len({row.get("symbol") for row in members}),
            "by_horizon": horizons,
        }
    first = min((row.get("observed_at") or "" for row in cohort_observations), default=None)
    forward_cohort = {
        "cohort_id": FORWARD_COHORT_ID,
        "status": "collecting" if cohort_observations else "not_started",
        "started_at": first or None,
        "rules_versions": sorted({
            row.get("rules_version") for row in cohort_observations if row.get("rules_version")
        }),
        "benchmark": JOURNAL_BENCHMARK,
        "excess_definition": (
            "instrument return in EUR (USD via EURUSD close, EUR direct; other "
            "currencies not yet supported) minus MSCI World Acc (EUNL.DE) return "
            "over the same completed bar dates"
        ),
        "judgement_not_before": (
            "ab etwa 100 abgeschlossenen Fällen je Kategorie und 2 bis 3 Jahren Daten"
        ),
        "by_category": by_category,
    }
    return {
        "schema": "stock-radar-recommendation-journal-summary",
        "schema_version": 1,
        "forward_cohort": forward_cohort,
        "model_status": "unvalidated",
        "actionable": False,
        "observation_count": len(observations),
        "outcome_count": len(outcomes),
        "by_horizon": by_horizon,
    }
