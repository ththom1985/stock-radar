"""Audit 2026-12 (M5): total-return EUR benchmark, quota curve, trade stats."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src import analyze
from src.fetch import PriceFetchResult
import src.paper_trader as paper
from tests.helpers import ROOT


def _point(as_of, equity, invested, currency="EUR"):
    status = {"sp500": {"aligned": True}}
    if currency:
        status["sp500"]["currency"] = currency
    return {"date": as_of, "as_of_bar_date": as_of, "equity": equity,
            "invested": invested, "cash": equity - invested, "benchmark_status": status}


class BenchmarkComparisonTests(unittest.TestCase):
    def test_usd_start_point_is_excluded_and_quota_curve_scales_benchmark(self):
        curve = [
            # 2026-09-03: USD index levels stored without currency -> excluded.
            _point("2026-09-02", 10000.0, 0.0, currency=None),
            _point("2026-09-08", 10000.0, 5000.0),
            _point("2026-09-09", 10100.0, 5100.0),
            _point("2026-09-10", 10200.0, 0.0),
            _point("2026-09-11", 10200.0, 0.0),
        ]
        series = {"world_tr_eur": {
            "2026-09-02": 50.0,  # would distort the start if used
            "2026-09-08": 100.0, "2026-09-09": 110.0,
            "2026-09-10": 99.0, "2026-09-11": 120.0,
        }}
        result = paper.benchmark_comparison(curve, series)
        item = result["benchmarks"]["world_tr_eur"]
        self.assertEqual(item["start_date"], "2026-09-08")
        self.assertAlmostEqual(item["depot_return_pct"], 2.0, places=3)
        self.assertAlmostEqual(item["benchmark_return_pct"], 20.0, places=3)
        # Quota: 50 % * +10 %, then ~50.5 % * -10 %, then 0 % * +21.2 %.
        quota = (1 + 0.5 * 0.10) * (1 + (5100 / 10100) * -0.10) - 1
        self.assertAlmostEqual(item["quota_benchmark_return_pct"], quota * 100, places=3)
        self.assertEqual(result["primary"], "world_tr_eur")
        self.assertFalse(result["statistically_meaningful"])

    def test_trade_statistics_hit_rate_average_and_turnover(self):
        portfolio = paper._initial("2026-09-01")
        portfolio["equity_curve"] = [
            {"date": "2026-09-01", "equity": 10000.0},
            {"date": "2026-12-01", "equity": 10000.0},
        ]
        portfolio["ledger"] = [
            {"type": "FILL", "action": "BUY", "gross_value": 1000.0, "strategy_version": 3},
            {"type": "FILL", "action": "SELL", "gross_value": 1100.0, "commission": 0.0,
             "realized_pnl": 100.0, "exit_trigger": "signal_break", "strategy_version": 3},
            {"type": "FILL", "action": "BUY", "gross_value": 1000.0, "strategy_version": 4},
            {"type": "FILL", "action": "SELL", "gross_value": 900.0, "commission": 0.0,
             "realized_pnl": -100.0, "exit_trigger": "hard_stop", "strategy_version": 4},
        ]
        stats = paper.trade_statistics(portfolio)
        self.assertEqual(stats["closed_trades"], 2)
        self.assertEqual(stats["hit_rate_pct"], 50.0)
        self.assertEqual(stats["average_result_eur"], 0.0)
        self.assertAlmostEqual(stats["average_result_pct"], (10.0 - 10.0) / 2, places=3)
        self.assertAlmostEqual(stats["turnover_ratio"], 4000.0 / 2 / 10000.0, places=3)
        self.assertEqual(stats["by_strategy_version"]["4"]["exit_triggers"], {"hard_stop": 1})


class BenchmarkFetchTests(unittest.TestCase):
    def test_eur_etf_is_not_fx_converted_and_sp500_tr_is(self):
        index = pd.to_datetime(["2026-12-03", "2026-12-04"])

        def frame(values):
            return pd.DataFrame({"Close": values, "RawOpen": values, "RawClose": values},
                                index=index)

        prices = {
            "EUNL.DE": frame([129.0, 130.0]),
            "^SP500TR": frame([15000.0, 15200.0]),
            "EURUSD=X": frame([1.10, 1.25]),
        }
        info = {symbol: {"bar_date": "2026-12-04", "bar_timestamp": "2026-12-04T00:00:00"}
                for symbol in prices}
        with patch.object(analyze, "fetch_prices_with_status",
                          return_value=PriceFetchResult(prices=prices, bar_info=info)):
            values, _, _ = analyze._fetch_benchmarks(datetime(2026, 12, 5, tzinfo=timezone.utc))
        self.assertEqual(values["world_tr_eur"]["currency"], "EUR")
        self.assertEqual(values["world_tr_eur"]["value"], 130.0)
        self.assertEqual(values["world_tr_eur"]["series_eur"]["2026-12-03"], 129.0)
        self.assertAlmostEqual(values["sp500_tr_eur"]["value"], 15200.0 / 1.25)
        self.assertAlmostEqual(values["sp500_tr_eur"]["series_eur"]["2026-12-03"], 15000.0 / 1.10)
        self.assertTrue(values["sp500_tr_eur"]["total_return"])

    def test_dashboard_shows_comparison_and_trade_figures(self):
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for text in ("Benchmark bei Depot-Investitionsquote", "Trefferquote",
                     "Ø Ergebnis je Trade", "Umschlag"):
            self.assertIn(text, html)


if __name__ == "__main__":
    unittest.main()
