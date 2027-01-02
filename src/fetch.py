"""Reliable completed-daily-bar ingestion from Yahoo Finance."""
from __future__ import annotations

import math
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pandas as pd
import yfinance as yf

from .config import FETCH_CHUNK, FETCH_PAUSE, HISTORY_PERIOD
from .markets import market_profile, session_is_complete, session_metadata
from .freshness import latest_completed_session


@dataclass
class PriceFetchResult:
    prices: dict[str, pd.DataFrame] = field(default_factory=dict)
    bar_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed_symbols: dict[str, str] = field(default_factory=dict)


def _chunks(seq: list[str], n: int):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def completed_daily_bars(
    df: pd.DataFrame,
    *,
    now: datetime | None = None,
    symbol: str | None = None,
    close_buffer_minutes: int = 90,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return adjusted OHLC using only sessions past a conservative close buffer.

    The yfinance index timezone is preserved when present. Naive indexes use a
    conservative suffix profile; unknown/24x7 markets require the UTC day to end.
    """
    if df is None or getattr(df, "empty", True):
        return pd.DataFrame(), {}
    now = now or datetime.now(timezone.utc)
    clean = df.sort_index().dropna(how="all").copy()
    profile = market_profile(symbol, getattr(clean.index, "tz", None))
    keep = [
        session_is_complete(
            ts.date(),
            profile,
            now,
            close_buffer_minutes=close_buffer_minutes,
        )
        for ts in clean.index
    ]
    excluded = int(len(clean) - sum(keep))
    clean = clean.loc[keep]
    if clean.empty or "Close" not in clean.columns:
        return pd.DataFrame(), {"excluded_partial_rows": excluded}

    action_source = clean.copy()
    required_ohlc = ("Open", "High", "Low", "Close")
    if any(column not in clean.columns for column in required_ohlc):
        return pd.DataFrame(), {
            "excluded_partial_rows": excluded,
            "excluded_incomplete_price_rows": len(clean),
        }
    complete_prices = clean.loc[:, required_ohlc].apply(
        pd.to_numeric, errors="coerce"
    )
    valid_price_row = complete_prices.notna().all(axis=1)
    valid_price_row &= (complete_prices > 0).all(axis=1)
    excluded_incomplete = int((~valid_price_row).sum())
    # Audit 2026-12 (K1): a dropped raw row used to vanish silently. EU night
    # runs lost the newest session this way while the status stayed "ok".
    excluded_detail = [
        {
            "bar_date": ts.date().isoformat(),
            "invalid_columns": [
                column
                for column in required_ohlc
                if not (
                    pd.notna(complete_prices.at[ts, column])
                    and complete_prices.at[ts, column] > 0
                )
            ],
            "raw_values": {
                column: (
                    None
                    if pd.isna(complete_prices.at[ts, column])
                    else float(complete_prices.at[ts, column])
                )
                for column in required_ohlc
            },
        }
        for ts in complete_prices.index[~valid_price_row]
    ][-5:]
    newest_dropped = bool(len(clean)) and not bool(valid_price_row.iloc[-1])
    if newest_dropped:
        print(
            f"  WARN {symbol or '?'}: newest completed row "
            f"{excluded_detail[-1]['bar_date']} dropped (invalid OHLC "
            f"{excluded_detail[-1]['invalid_columns']}; raw {excluded_detail[-1]['raw_values']})"
        )
    clean = clean.loc[valid_price_row].copy()
    if clean.empty:
        return pd.DataFrame(), {
            "excluded_partial_rows": excluded,
            "excluded_incomplete_price_rows": excluded_incomplete,
            "excluded_incomplete_price_detail": excluded_detail,
        }

    raw_open = clean["Open"].astype(float).copy()
    raw_high = clean["High"].astype(float).copy()
    raw_low = clean["Low"].astype(float).copy()
    raw_close = clean["Close"].astype(float).copy()
    if "Adj Close" in clean.columns:
        factor = (clean["Adj Close"].astype(float) / raw_close.replace(0, float("nan"))).fillna(1.0)
    else:
        factor = pd.Series(1.0, index=clean.index)
    clean["RawOpen"] = raw_open
    clean["RawHigh"] = raw_high
    clean["RawLow"] = raw_low
    clean["RawClose"] = raw_close
    clean["Open"] = raw_open * factor
    clean["High"] = raw_high * factor
    clean["Low"] = raw_low * factor
    clean["Close"] = raw_close * factor
    if "Dividends" not in clean.columns:
        clean["Dividends"] = 0.0
    if "Stock Splits" not in clean.columns:
        clean["Stock Splits"] = 0.0

    last = clean.index[-1]
    timestamp = last.isoformat() if hasattr(last, "isoformat") else str(last)
    actions = []
    for ts, row in action_source.iterrows():
        dividend = float(row.get("Dividends") or 0.0)
        split = float(row.get("Stock Splits") or 0.0)
        dividend = dividend if math.isfinite(dividend) else 0.0
        split = split if math.isfinite(split) else 0.0
        if dividend or split:
            actions.append(
                {
                    "bar_date": ts.date().isoformat(),
                    "bar_timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                    "dividend_local": dividend,
                    "stock_split": split,
                }
            )
    actions = actions[-128:]
    return clean, {
        "bar_date": last.date().isoformat(),
        "bar_timestamp": timestamp,
        "excluded_partial_rows": excluded,
        "excluded_incomplete_price_rows": excluded_incomplete,
        "excluded_incomplete_price_detail": excluded_detail,
        "newest_row_dropped": newest_dropped,
        "source_interval": "1d",
        "completed_bars_only": True,
        "corporate_actions": actions,
        **session_metadata(
            last.date(),
            profile,
            close_buffer_minutes=close_buffer_minutes,
        ),
    }


def _symbol_frame(data: pd.DataFrame, symbol: str, chunk_size: int) -> pd.DataFrame:
    if chunk_size == 1:
        if isinstance(data.columns, pd.MultiIndex):
            for level in range(data.columns.nlevels):
                if symbol in data.columns.get_level_values(level):
                    return data.xs(symbol, axis=1, level=level)
        return data
    try:
        return data[symbol]
    except (KeyError, TypeError):
        if isinstance(data.columns, pd.MultiIndex):
            for level in range(data.columns.nlevels):
                if symbol in data.columns.get_level_values(level):
                    return data.xs(symbol, axis=1, level=level)
        raise


def _default_download(symbols: list[str], period: str) -> pd.DataFrame:
    return yf.download(
        tickers=symbols,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        actions=True,
        threads=True,
        progress=False,
        timeout=30,
    )


def _refresh_download(symbols: list[str], period: str) -> pd.DataFrame:
    """Explicit exclusive end avoids accepting a stale nonempty range response."""
    match = re.fullmatch(r"(\d+)(y|mo|d)", period)
    count, unit = (int(match[1]), match[2]) if match else (5, "y")
    end = pd.Timestamp(datetime.now(timezone.utc).date() + timedelta(days=1))
    start = end - pd.DateOffset(**{ {"y": "years", "mo": "months", "d": "days"}[unit]: count})
    return yf.download(
        tickers=symbols, start=start.date().isoformat(), end=end.date().isoformat(),
        interval="1d", group_by="ticker", auto_adjust=False, actions=True,
        threads=False, progress=False, timeout=30,
    )


def _history_refresh(symbol: str) -> pd.DataFrame:
    """Second, independent Yahoo endpoint for the newest sessions (K1)."""
    return yf.Ticker(symbol).history(
        period="5d", interval="1d", auto_adjust=False, actions=True, timeout=30,
    )


def _splice_recent(base: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Append only sessions newer than ``base``; older rows stay untouched."""
    base_tz = getattr(base.index, "tz", None)
    recent_tz = getattr(recent.index, "tz", None)
    if base_tz is None and recent_tz is not None:
        recent = recent.copy()
        recent.index = recent.index.tz_localize(None)
    elif base_tz is not None and recent_tz is None:
        recent = recent.tz_localize(base_tz)
    elif base_tz is not None:
        recent = recent.tz_convert(base_tz)
    newer = recent.loc[recent.index > base.index[-1]] if len(base) else recent
    if newer.empty:
        return base
    combined = pd.concat([base, newer.reindex(columns=base.columns)])
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def _stooq_symbol(symbol: str) -> str | None:
    """Conservative Stooq mapping for ordinary US ticker symbols only."""
    if not re.fullmatch(r"[A-Z]{1,5}", symbol):
        return None
    return f"{symbol.lower()}.us"


def _default_stooq_download(symbol: str, period: str) -> pd.DataFrame:
    mapped = _stooq_symbol(symbol)
    if not mapped:
        return pd.DataFrame()
    years = 3 if period == "2y" else 6
    end = datetime.now(timezone.utc).date()
    start = end.replace(year=end.year - years)
    query = urllib.parse.urlencode(
        {
            "s": mapped,
            "d1": start.strftime("%Y%m%d"),
            "d2": end.strftime("%Y%m%d"),
            "i": "d",
        }
    )
    frame = pd.read_csv(f"https://stooq.com/q/d/l/?{query}")
    if frame.empty or "Date" not in frame:
        return pd.DataFrame()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).set_index("Date").sort_index()
    if "Close" in frame:
        frame["Adj Close"] = frame["Close"]
    frame["Dividends"] = 0.0
    frame["Stock Splits"] = 0.0
    return frame


def fetch_prices_with_status(
    symbols: list[str],
    period: str = HISTORY_PERIOD,
    *,
    retries: int = 2,
    now: datetime | None = None,
    downloader: Callable[[list[str], str], pd.DataFrame] | None = None,
    fallback_downloader: Callable[[str, str], pd.DataFrame] | None = None,
    history_refresher: Callable[[str], pd.DataFrame] | None = None,
    verbose: bool = True,
) -> PriceFetchResult:
    """Download with retries, recursive batch splitting and a failure manifest."""
    result = PriceFetchResult()
    download = downloader or _default_download
    now = now or datetime.now(timezone.utc)

    def ingest(chunk: list[str]) -> None:
        last_error: Exception | None = None
        data: pd.DataFrame | None = None
        for attempt in range(retries + 1):
            try:
                data = download(chunk, period)
                last_error = None
                break
            except Exception as exc:  # provider exceptions vary across releases
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2**attempt, 4))
        if last_error is not None:
            if len(chunk) > 1:
                mid = len(chunk) // 2
                ingest(chunk[:mid])
                ingest(chunk[mid:])
            else:
                result.failed_symbols[chunk[0]] = f"download failed: {str(last_error)[:200]}"
            return

        missing: list[str] = []
        for symbol in chunk:
            try:
                frame = _symbol_frame(data, symbol, len(chunk))
                frame, info = completed_daily_bars(frame, now=now, symbol=symbol)
                if frame.empty or len(frame) < 30:
                    missing.append(symbol)
                    continue
                result.prices[symbol] = frame
                result.bar_info[symbol] = {**info, "price_provider": "yfinance"}
                result.failed_symbols.pop(symbol, None)
            except Exception as exc:
                result.failed_symbols[symbol] = f"invalid response: {str(exc)[:200]}"
                missing.append(symbol)

        # A successful multi-ticker request may still omit/rate-limit individual
        # names. Retry those one by one rather than silently losing a whole slice.
        if len(chunk) > 1:
            for symbol in missing:
                ingest([symbol])
        else:
            for symbol in missing:
                result.failed_symbols.setdefault(symbol, "no usable completed daily bars")

    total = len(symbols)
    for index, chunk in enumerate(_chunks(symbols, FETCH_CHUNK), 1):
        ingest(chunk)
        if verbose:
            done = min(index * FETCH_CHUNK, total)
            print(f"  Batch {index}: {done}/{total} | successful {len(result.prices)}")
        if index * FETCH_CHUNK < total:
            time.sleep(FETCH_PAUSE)

    # A nonempty provider response is not evidence that its latest session arrived.
    # Retry stale symbols once, individually, before retaining explicitly stale data.
    refresh = _refresh_download if downloader is None else downloader
    history_source = history_refresher or (_history_refresh if downloader is None else None)
    for symbol in list(result.prices):
        try:
            expected = latest_completed_session(symbol, now).isoformat()
        except ValueError:
            continue
        info = result.bar_info[symbol]
        info["expected_bar_date"] = expected
        if info["bar_date"] >= expected:
            continue
        info["refresh_attempted"] = True
        try:
            raw = _symbol_frame(refresh([symbol], period), symbol, 1)
            frame, refreshed = completed_daily_bars(raw, now=now, symbol=symbol)
            if not frame.empty and refreshed["bar_date"] > info["bar_date"]:
                result.prices[symbol] = frame
                result.bar_info[symbol] = {
                    **refreshed, "price_provider": "yfinance",
                    "expected_bar_date": expected, "refresh_attempted": True,
                    "refresh_method": "download_explicit_range",
                }
            result.bar_info[symbol]["missing_latest_session"] = result.bar_info[symbol]["bar_date"] < expected
        except Exception as exc:
            info["missing_latest_session"] = True
            info["refresh_error"] = str(exc)[:200]
        if result.bar_info[symbol].get("missing_latest_session") and history_source is not None:
            current = result.bar_info[symbol]
            try:
                recent, recent_info = completed_daily_bars(
                    history_source(symbol), now=now, symbol=symbol
                )
                if not recent.empty and recent_info["bar_date"] > current["bar_date"]:
                    spliced = _splice_recent(result.prices[symbol], recent)
                    result.prices[symbol] = spliced
                    actions = [
                        *(current.get("corporate_actions") or []),
                        *[
                            action
                            for action in recent_info.get("corporate_actions") or []
                            if action["bar_date"] > current["bar_date"]
                        ],
                    ][-128:]
                    result.bar_info[symbol] = {
                        **recent_info,
                        "corporate_actions": actions,
                        "price_provider": "yfinance",
                        "expected_bar_date": expected,
                        "refresh_attempted": True,
                        "refresh_method": "ticker_history_5d_splice",
                        "stale_bar_date_before_refresh": current["bar_date"],
                    }
                else:
                    current["history_refresh"] = (
                        "no newer completed bar in Ticker.history(period='5d')"
                    )
                    for item in recent_info.get("excluded_incomplete_price_detail") or []:
                        current.setdefault("excluded_incomplete_price_detail", []).append(item)
                result.bar_info[symbol]["missing_latest_session"] = (
                    result.bar_info[symbol]["bar_date"] < expected
                )
            except Exception as exc:
                current["history_refresh_error"] = str(exc)[:200]
        if result.bar_info[symbol].get("missing_latest_session") and verbose:
            stale = result.bar_info[symbol]
            print(
                f"  STALE {symbol}: newest completed bar {stale['bar_date']} < expected "
                f"{expected}; dropped rows {stale.get('excluded_incomplete_price_detail') or []}"
            )

    fallback_enabled = (
        os.environ.get("STOCK_RADAR_STOOQ_FALLBACK", "1") == "1"
        and (fallback_downloader is not None or downloader is None)
    )
    if fallback_enabled:
        fallback = fallback_downloader or _default_stooq_download
        for symbol in list(result.failed_symbols):
            if _stooq_symbol(symbol) is None:
                continue
            try:
                frame = fallback(symbol, period)
                frame, info = completed_daily_bars(frame, now=now, symbol=symbol)
                if frame.empty or len(frame) < 30:
                    continue
                result.prices[symbol] = frame
                result.bar_info[symbol] = {
                    **info,
                    "price_provider": "stooq",
                    "fallback_reason": result.failed_symbols[symbol],
                    "adjustment_status": (
                        "Stooq EOD fallback; adjusted-close/corporate-action parity "
                        "with Yahoo is not claimed"
                    ),
                }
                result.failed_symbols.pop(symbol, None)
            except Exception as exc:
                result.failed_symbols[symbol] = (
                    f"{result.failed_symbols[symbol]}; Stooq fallback failed: "
                    f"{str(exc)[:120]}"
                )
            time.sleep(0.15)
    return result


def fetch_prices(symbols: list[str], period: str = HISTORY_PERIOD) -> dict[str, pd.DataFrame]:
    """Backward-compatible mapping API; new code should use status metadata."""
    return fetch_prices_with_status(symbols, period).prices
