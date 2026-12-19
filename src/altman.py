"""Altman Z applicability, variant choice and currency-consistent inputs.

Audit 2026-12 (K5):
- The original Z (1968) was estimated on US manufacturing firms. It is only
  used for US-domiciled manufacturing-type companies.
- All other companies get Z'' (Altman 1995, non-manufacturing / emerging
  markets): book equity instead of market capitalisation, no sales term.
- Banks, insurers, other financials, REITs/real estate and utilities are
  outside the model: no value, no warning, no exclusion.
- A missing balance-sheet/income item yields no score instead of a zero term.
- Market capitalisation (trading currency) is converted into the reporting
  currency before it is set against reported liabilities.
"""
from __future__ import annotations

import math
from typing import Any

MODEL_VERSION = 2

ORIGINAL = "Z"
NON_MANUFACTURING = "Z''"
THRESHOLDS = {
    ORIGINAL: {"distress_below": 1.81, "safe_above": 2.99},
    NON_MANUFACTURING: {"distress_below": 1.1, "safe_above": 2.6},
}

EXCLUDED_SECTORS = {"financial services", "financial", "financials", "real estate", "utilities"}
EXCLUDED_INDUSTRY_TOKENS = (
    "bank", "insurance", "reit", "real estate", "utilities", "capital markets",
    "asset management", "credit services", "mortgage", "financial data",
    "stock exchange", "shell companies",
)
MANUFACTURING_SECTORS = {
    "industrials", "basic materials", "energy", "consumer defensive",
    "consumer cyclical", "healthcare", "technology",
}
# Service-type industries inside otherwise "manufacturing" sectors.
SERVICE_INDUSTRY_TOKENS = (
    "software", "services", "retail", "restaurant", "internet", "resorts",
    "casino", "gambling", "lodging", "travel", "leisure", "education",
    "staffing", "consulting", "rental", "airline", "trucking", "railroad",
    "marine shipping", "waste management", "distribution", "health information",
    "medical care facilities", "health care plans", "pharmaceutical retailers",
    "personal services", "advertising", "security & protection",
)
US_COUNTRIES = {"united states", "us", "usa", "united states of america"}

_LABELS = {
    "total_assets": ("Total Assets",),
    "current_assets": ("Current Assets", "Total Current Assets"),
    "current_liabilities": ("Current Liabilities", "Total Current Liabilities"),
    "retained_earnings": ("Retained Earnings",),
    "total_liabilities": (
        "Total Liabilities Net Minority Interest", "Total Liab", "Total Liabilities",
    ),
    "book_equity": (
        "Stockholders Equity", "Common Stock Equity",
        "Total Equity Gross Minority Interest", "Total Stockholder Equity",
    ),
}
_INCOME_LABELS = {
    "ebit": ("EBIT", "Operating Income", "Total Operating Income As Reported"),
    "sales": ("Total Revenue", "Operating Revenue"),
}


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _statement_value(frame: Any, names: tuple[str, ...]) -> float | None:
    if frame is None or getattr(frame, "empty", True) or frame.shape[1] < 1:
        return None
    for name in names:
        if name in frame.index:
            try:
                value = float(frame.iloc[frame.index.get_loc(name), 0])
            except Exception:  # noqa: BLE001 - provider frames vary
                continue
            if math.isfinite(value):
                return value
    return None


def statement_components(income: Any, balance: Any) -> dict[str, float | None]:
    """Raw latest-annual items; absent items stay None (never zero)."""
    components = {
        key: _statement_value(balance, names) for key, names in _LABELS.items()
    }
    components.update(
        {key: _statement_value(income, names) for key, names in _INCOME_LABELS.items()}
    )
    return components


def not_applicable_reason(sector: Any, industry: Any) -> str | None:
    sector_text = str(sector or "").strip().casefold()
    industry_text = str(industry or "").strip().casefold()
    if sector_text in EXCLUDED_SECTORS:
        return f"sector {sector}"
    for token in EXCLUDED_INDUSTRY_TOKENS:
        if token in industry_text:
            return f"industry {industry}"
    return None


def is_manufacturing(sector: Any, industry: Any) -> bool:
    sector_text = str(sector or "").strip().casefold()
    industry_text = str(industry or "").strip().casefold()
    if sector_text not in MANUFACTURING_SECTORS:
        return False
    return not any(token in industry_text for token in SERVICE_INDUSTRY_TOKENS)


def _convert(
    amount: float,
    from_currency: str | None,
    to_currency: str | None,
    rates_to_usd: dict[str, float] | None,
) -> float | None:
    if not from_currency or not to_currency:
        return None
    if from_currency == to_currency:
        return amount
    rates = rates_to_usd or {}
    source = 1.0 if from_currency == "USD" else rates.get(from_currency)
    target = 1.0 if to_currency == "USD" else rates.get(to_currency)
    if not (_finite(source) and _finite(target) and source > 0 and target > 0):
        return None
    return amount * source / target


def assess_altman(
    components: dict[str, Any] | None,
    *,
    sector: Any = None,
    industry: Any = None,
    country: Any = None,
    market_cap: Any = None,
    market_cap_currency: str | None = None,
    financial_currency: str | None = None,
    rates_to_usd: dict[str, float] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "altman_z": None,
        "altman_variant": None,
        "altman_status": "no_data",
        "altman_zone": None,
        "altman_distress": False,
        "altman_model_version": MODEL_VERSION,
    }
    reason = not_applicable_reason(sector, industry)
    if reason:
        result.update(altman_status="not_applicable", altman_reason=reason)
        return result
    if not isinstance(components, dict):
        return result
    us = str(country or "").strip().casefold() in US_COUNTRIES
    variant = ORIGINAL if us and is_manufacturing(sector, industry) else NON_MANUFACTURING
    result["altman_variant"] = variant
    ta = components.get("total_assets")
    tl = components.get("total_liabilities")
    needed = ["current_assets", "current_liabilities", "retained_earnings", "ebit"]
    needed += ["sales"] if variant == ORIGINAL else ["book_equity"]
    missing = [key for key in needed if not _finite(components.get(key))]
    if not (_finite(ta) and ta > 0):
        missing.append("total_assets")
    if not (_finite(tl) and tl > 0):
        missing.append("total_liabilities")
    if missing:
        result.update(altman_status="missing_items", altman_missing=sorted(set(missing)))
        return result
    x1 = (components["current_assets"] - components["current_liabilities"]) / ta
    x2 = components["retained_earnings"] / ta
    x3 = components["ebit"] / ta
    if variant == ORIGINAL:
        if not (_finite(market_cap) and market_cap > 0):
            result.update(altman_status="missing_items", altman_missing=["market_cap"])
            return result
        converted = _convert(
            float(market_cap), market_cap_currency, financial_currency, rates_to_usd
        )
        if converted is None:
            result.update(
                altman_status="currency_unconvertible",
                altman_reason=(
                    f"market cap {market_cap_currency or '?'} -> reporting currency "
                    f"{financial_currency or 'unknown'}"
                ),
            )
            return result
        x4 = converted / tl
        x5 = components["sales"] / ta
        score = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
    else:
        x4 = components["book_equity"] / tl
        score = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
    score = round(score, 2)
    limits = THRESHOLDS[variant]
    zone = (
        "distress"
        if score < limits["distress_below"]
        else "safe"
        if score > limits["safe_above"]
        else "grey"
    )
    result.update(
        altman_z=score,
        altman_status="computed",
        altman_zone=zone,
        altman_distress=zone == "distress",
        altman_thresholds=dict(limits),
    )
    return result


LEGACY_DISTRESS_BELOW = 1.81


def is_distress(row: dict[str, Any]) -> bool:
    """Distress flag; rows from pre-v2 snapshots keep their recorded verdict.

    Snapshots written before this model carry only ``altman_z`` (old formula).
    They are re-validated by the workflow's tests before the next rebuild, so
    their stored verdict must stay reproducible; every new row carries
    ``altman_distress`` and never uses the legacy threshold.
    """
    if row.get("altman_distress") is not None:
        return row.get("altman_distress") is True
    value = row.get("altman_z")
    return _finite(value) and float(value) < LEGACY_DISTRESS_BELOW


def distress_text(row: dict[str, Any]) -> str | None:
    """Short label for a computed distress zone, else None."""
    if not is_distress(row) or not _finite(row.get("altman_z")):
        return None
    variant = row.get("altman_variant") or ORIGINAL
    return f"Altman-{variant} {row['altman_z']:.2f}"
