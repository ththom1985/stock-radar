"""Audit 2026-12 (K1): stale EU night bars must be visible, not silently ok."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data_quality import build_data_status
from src.fetch import completed_daily_bars, fetch_prices_with_status
from tests.helpers import ROOT

# Night run from the audit: 05.12.2026 04:29Z, Xetra session 04.12. complete.
NIGHT_RUN = datetime(2026, 12, 5, 4, 29, tzinfo=timezone.utc)


def _frame(end="2026-12-04", periods=40):
    index = pd.bdate_range(end=end, periods=periods)
    frame = pd.DataFrame(
        {key: 570.0 for key in ("Open", "High", "Low", "Close", "Adj Close")},
        index=index,
    )
    frame["Volume"] = 1000
    return frame


class EuFreshnessTests(unittest.TestCase):
    def test_dropped_newest_row_is_logged_with_raw_values(self):
        frame = _frame()
        frame.iloc[-1, frame.columns.get_loc("Open")] = np.nan
        clean, info = completed_daily_bars(frame, now=NIGHT_RUN, symbol="MUV2.DE")
        self.assertEqual(info["bar_date"], "2026-12-03")
        self.assertTrue(info["newest_row_dropped"])
        detail = info["excluded_incomplete_price_detail"][-1]
        self.assertEqual(detail["bar_date"], "2026-12-04")
        self.assertEqual(detail["invalid_columns"], ["Open"])
        self.assertIsNone(detail["raw_values"]["Open"])
        self.assertEqual(detail["raw_values"]["Close"], 570.0)

    def test_ticker_history_refresh_splices_missing_eu_session(self):
        broken = _frame()
        broken.iloc[-1, broken.columns.get_loc("Open")] = np.nan
        history_calls = []

        def download(symbols, period):
            return broken.copy()

        def history(symbol):
            history_calls.append(symbol)
            recent = _frame().tail(5).copy()
            recent.loc[recent.index[-1], ["Open", "High", "Low", "Close", "Adj Close"]] = 575.0
            return recent

        result = fetch_prices_with_status(
            ["MUV2.DE"], downloader=download, history_refresher=history,
            now=NIGHT_RUN, verbose=False,
        )
        info = result.bar_info["MUV2.DE"]
        self.assertEqual(history_calls, ["MUV2.DE"])
        self.assertEqual(info["bar_date"], "2026-12-04")
        self.assertFalse(info["missing_latest_session"])
        self.assertEqual(info["refresh_method"], "ticker_history_5d_splice")
        self.assertEqual(info["stale_bar_date_before_refresh"], "2026-12-03")
        frame = result.prices["MUV2.DE"]
        self.assertEqual(len(frame), 40)
        self.assertEqual(float(frame["RawClose"].iloc[-1]), 575.0)
        self.assertEqual(float(frame["RawClose"].iloc[-2]), 570.0)

    def test_market_without_fresh_bars_degrades_status_with_reason(self):
        rows = [{"symbol": f"US{i}", "bar_date": "2026-12-04"} for i in range(50)]
        rows += [{"symbol": f"EU{i}.DE", "bar_date": "2026-12-03"} for i in range(3)]
        status = build_data_status(
            universe_size=len(rows), rows=rows, failed_symbols={}, now=NIGHT_RUN,
            min_coverage_pct=90.0,
        )
        self.assertEqual(status["status"], "degraded")
        self.assertTrue(status["data_actionable"])
        self.assertEqual(len(status["degraded_markets"]), 1)
        self.assertIn("0 % frische Tageskurse", status["degraded_reasons"][0])

    def test_fully_fresh_run_stays_ok(self):
        rows = [{"symbol": f"US{i}", "bar_date": "2026-12-04"} for i in range(5)]
        status = build_data_status(
            universe_size=5, rows=rows, failed_symbols={}, now=NIGHT_RUN,
        )
        self.assertEqual(status["status"], "ok")
        self.assertEqual(status["degraded_reasons"], [])

    def test_older_bar_than_previous_snapshot_is_reported(self):
        rows = [{"symbol": "US1", "bar_date": "2026-12-04"}]
        status = build_data_status(
            universe_size=1, rows=rows, failed_symbols={}, now=NIGHT_RUN,
            previous_bar_dates={"US1": "2026-12-05"},
        )
        self.assertEqual(status["status"], "degraded")
        self.assertEqual(status["bar_date_regressions"], ["US1"])

    def test_dashboard_shows_degraded_banner_and_accepts_degraded(self):
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="degraded-banner"', html)
        self.assertIn('["ok", "degraded"].includes(status.status)', html)


if __name__ == "__main__":
    unittest.main()
