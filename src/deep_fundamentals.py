"""Statement-based fundamental scores from the literature:
  - Piotroski F-Score (0-9): fundamental strength/quality
  - Altman Z-Score: bankruptcy risk (safe / grey / distress)

Financial statements are slow to fetch, so results are cached with a long
staleness and only a bounded number of new tickers is fetched per run — the
cache fills up over a few runs and daily runs stay fast. Failures never raise.
"""
import os
import time
from datetime import datetime, timezone, timedelta

import yfinance as yf

from .altman import MODEL_VERSION as ALTMAN_MODEL_VERSION, statement_components
from .config import DATA
from .persistence import atomic_write_json, cache_failure, load_json, schema_meta, utc_now

DEEP_CACHE = DATA / "deep_fundamentals.json"
MAX_AGE_DAYS = 30
# Bounded per run so CI stays fast; raise via env for the one-time full build.
MAX_NEW_PER_RUN = int(os.environ.get("STOCK_RADAR_DEEP_MAX", "60"))
FETCH_PAUSE = 0.4


def _load():
    return load_json(DEEP_CACHE, expected_type=dict, default={})


def _save(cache):
    cache = dict(cache)
    cache["_meta"] = schema_meta("stock-radar-deep-fundamentals-cache")
    atomic_write_json(DEEP_CACHE, cache, indent=1)


def _row(df, names, col=0):
    """Look up a statement line item by trying several possible labels."""
    if df is None or getattr(df, "empty", True) or df.shape[1] <= col:
        return None
    for n in names:
        if n in df.index:
            try:
                val = df.iloc[df.index.get_loc(n), col]
                val = float(val)
                return val if val == val else None
            except Exception:  # noqa: BLE001
                continue
    return None


def _piotroski(inc, bs, cf):
    """Return (score 0-9, computable_count)."""
    pts, n = 0, 0

    def add(cond):
        nonlocal pts, n
        if cond is None:
            return
        n += 1
        if cond:
            pts += 1

    ni = _row(inc, ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"], 0)
    ni_p = _row(inc, ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"], 1)
    ta = _row(bs, ["Total Assets"], 0)
    ta_p = _row(bs, ["Total Assets"], 1)
    cfo = _row(cf, ["Operating Cash Flow", "Total Cash From Operating Activities",
                    "Cash Flow From Continuing Operating Activities"], 0)
    rev = _row(inc, ["Total Revenue", "Operating Revenue"], 0)
    rev_p = _row(inc, ["Total Revenue", "Operating Revenue"], 1)
    gp = _row(inc, ["Gross Profit"], 0)
    gp_p = _row(inc, ["Gross Profit"], 1)
    ca = _row(bs, ["Current Assets", "Total Current Assets"], 0)
    ca_p = _row(bs, ["Current Assets", "Total Current Assets"], 1)
    cl = _row(bs, ["Current Liabilities", "Total Current Liabilities"], 0)
    cl_p = _row(bs, ["Current Liabilities", "Total Current Liabilities"], 1)
    ltd = _row(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], 0)
    ltd_p = _row(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], 1)
    sh = _row(bs, ["Ordinary Shares Number", "Share Issued", "Common Stock Shares Outstanding"], 0)
    sh_p = _row(bs, ["Ordinary Shares Number", "Share Issued", "Common Stock Shares Outstanding"], 1)

    roa = (ni / ta) if (ni is not None and ta) else None
    roa_p = (ni_p / ta_p) if (ni_p is not None and ta_p) else None

    add((ni > 0) if ni is not None else None)                       # 1 profitable
    add((cfo > 0) if cfo is not None else None)                     # 2 positive CFO
    add((roa > roa_p) if (roa is not None and roa_p is not None) else None)  # 3 ROA rising
    add((cfo > ni) if (cfo is not None and ni is not None) else None)       # 4 accruals
    add(((ltd / ta) < (ltd_p / ta_p)) if (ltd is not None and ta and ltd_p is not None and ta_p) else None)  # 5 lev down
    add(((ca / cl) > (ca_p / cl_p)) if (ca and cl and ca_p and cl_p) else None)  # 6 current ratio up
    add((sh <= sh_p * 1.01) if (sh is not None and sh_p) else None)          # 7 no dilution
    add(((gp / rev) > (gp_p / rev_p)) if (gp and rev and gp_p and rev_p) else None)  # 8 gross margin up
    add(((rev / ta) > (rev_p / ta_p)) if (rev and ta and rev_p and ta_p) else None)  # 9 asset turnover up
    return (pts, n)


def _financial_currency(ticker):
    """Reporting currency of the statements (may differ from the quote, e.g. ADRs)."""
    try:
        info = ticker.get_info() if hasattr(ticker, "get_info") else ticker.info
        value = (info or {}).get("financialCurrency")
        return str(value) if value else None
    except Exception:  # noqa: BLE001 - provider errors vary
        return None


def _needs_refresh(entry):
    # Audit 2026-12 (K5): records from the old Altman formula (missing items
    # counted as 0, market cap in quote currency) are refreshed with raw items.
    return entry.get("altman_model_version") != ALTMAN_MODEL_VERSION


def fetch_deep(symbols, market_caps, max_new=MAX_NEW_PER_RUN, verbose=True):
    """Return {symbol: {piotroski, piotroski_n, altman_components, ...}}. Bounded & cached.

    ``market_caps`` is kept for call compatibility; Altman needs it only at
    assessment time (src.altman), after currency conversion.
    """
    cache = _load()
    cutoff = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_DAYS)
    stale = []
    for s in symbols:
        e = cache.get(s)
        if not e:
            stale.append(s)
            continue
        try:
            if (
                datetime.fromisoformat(e.get("fetched_at", "1970-01-01T00:00:00+00:00")) < cutoff
                or _needs_refresh(e)
            ):
                stale.append(s)
        except Exception:  # noqa: BLE001
            stale.append(s)

    # Model upgrade (Altman v2): allow an extra bounded batch per run so the
    # cache is rebuilt in about two weeks instead of four.
    upgrades = sum(1 for s in stale if cache.get(s) and _needs_refresh(cache[s]))
    extra = min(upgrades, int(os.environ.get("STOCK_RADAR_DEEP_UPGRADE_MAX", "60")))
    todo = stale[:max_new + extra]
    if verbose:
        print(f"Deep fundamentals (Piotroski/Altman): {len(symbols) - len(stale)} cached, "
              f"refreshing {len(todo)} of {len(stale)} ...")

    for sym in todo:
        try:
            t = yf.Ticker(sym)
            inc, bs, cf = t.income_stmt, t.balance_sheet, t.cashflow
            pio, pion = _piotroski(inc, bs, cf)
            rec = {"fetched_at": utc_now(), "last_success_at": utc_now()}
            rec["piotroski"] = pio if pion >= 5 else None
            rec["piotroski_n"] = pion
            # The score itself is computed in src.altman with sector, country
            # and FX context; the cache keeps auditable raw items only.
            rec["altman_components"] = statement_components(inc, bs)
            rec["financial_currency"] = _financial_currency(t)
            rec["altman_model_version"] = ALTMAN_MODEL_VERSION
            cache[sym] = rec
        except Exception as exc:  # noqa: BLE001
            cache[sym] = cache_failure(cache.get(sym), exc)
        time.sleep(FETCH_PAUSE)

    if todo:
        _save(cache)
    return {s: cache.get(s, {}) for s in symbols}
