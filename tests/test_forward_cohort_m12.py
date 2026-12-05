"""Audit 2026-12 (M12): forward cohort, excess return, rule change log."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import recommendation_journal as journal
from src.rule_changelog import current_rules_version, load_rule_changelog
from tests.helpers import ROOT

QUESTION_VIEWS = {
    "cheap_with_potential": [
        {"symbol": "ASB", "situation": {"code": "ideal"}, "deal_quality": {"score": 70},
         "discount_pct": 25.0},
        {"symbol": "BR", "situation": {"code": "cheap_falling"}, "discount_pct": 31.9},
    ],
    "expensive_now": [{"symbol": "MUV2.DE", "situation": {"code": "momentum_only"},
                       "premium_pct": 20.0}],
}
ROWS = [
    {"symbol": "ASB", "bar_date": "2026-01-02", "price_local": 100.0, "currency": "USD"},
    {"symbol": "BR", "bar_date": "2026-01-02", "price_local": 50.0, "currency": "USD"},
    {"symbol": "MUV2.DE", "bar_date": "2026-01-02", "price_local": 500.0, "currency": "EUR"},
]


def _history(start_price, end_price, sessions=30):
    index = pd.bdate_range("2026-01-02", periods=sessions)
    values = [start_price] * (sessions - 1) + [end_price]
    return pd.DataFrame({"RawClose": values, "Close": values}, index=index)


class ForwardCohortTests(unittest.TestCase):
    def _paths(self, directory):
        return (
            patch.object(journal, "LOG_PATH", Path(directory) / "log.jsonl"),
            patch.object(journal, "OUTCOME_PATH", Path(directory) / "out.jsonl"),
        )

    def test_categories_are_frozen_with_rules_version_once_per_day(self):
        with tempfile.TemporaryDirectory() as directory:
            log_patch, out_patch = self._paths(directory)
            with log_patch, out_patch:
                added = journal.record_category_observations(
                    ROWS, QUESTION_VIEWS, "2026-01-02T23:30:00+00:00", "rules-test"
                )
                again = journal.record_category_observations(
                    ROWS, QUESTION_VIEWS, "2026-01-03T01:30:00+00:00", "rules-test"
                )
        self.assertEqual(
            sorted((item["symbol"], item["category"]) for item in added),
            [("ASB", "idealfall"), ("BR", "guenstig"), ("MUV2.DE", "teuer")],
        )
        self.assertTrue(all(item["rules_version"] == "rules-test" for item in added))
        self.assertTrue(all(item["cohort_id"] == journal.FORWARD_COHORT_ID for item in added))
        # Next calendar day = new observations; same day would be deduplicated.
        self.assertEqual(len(again), 3)

    def test_outcomes_carry_excess_return_against_eur_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            log_patch, out_patch = self._paths(directory)
            histories = {
                "ASB": _history(100.0, 110.0),      # +10 % in USD
                "BR": _history(50.0, 50.0),
                "MUV2.DE": _history(500.0, 520.0),  # +4 % in EUR
            }
            dates = [day.date().isoformat() for day in histories["ASB"].index]
            start, end = dates[0], dates[21]
            benchmark = {start: 100.0, end: 103.0}           # MSCI World +3 %
            eurusd = {start: {"close": 1.10}, end: {"close": 1.21}}  # USD -9.1 % vs EUR
            for symbol in histories:
                frame = histories[symbol]
                frame.iloc[21] = frame.iloc[-1]
            with log_patch, out_patch:
                journal.record_category_observations(
                    ROWS, QUESTION_VIEWS, "2026-01-02T23:30:00+00:00", "rules-test"
                )
                outcomes = journal.evaluate_mature_observations(
                    histories, benchmark_series=benchmark, eurusd_by_date=eurusd
                )
                summary = journal.journal_summary()
        one_month = {row["symbol"]: row for row in outcomes if row["horizon"] == "1m"}
        asb = one_month["ASB"]
        expected_eur = (110.0 / 1.21) / (100.0 / 1.10) - 1.0
        self.assertAlmostEqual(asb["return_eur_pct"], expected_eur * 100, places=3)
        self.assertAlmostEqual(asb["excess_return_pct"], (expected_eur - 0.03) * 100, places=3)
        self.assertEqual(asb["category"], "idealfall")
        self.assertAlmostEqual(one_month["MUV2.DE"]["excess_return_pct"], 1.0, places=3)
        cohort = summary["forward_cohort"]
        self.assertEqual(cohort["status"], "collecting")
        self.assertEqual(cohort["by_category"]["teuer"]["by_horizon"]["1m"]["evaluated"], 1)
        self.assertEqual(summary["by_horizon"]["1m"]["evaluated"], 0,
                         "cohort outcomes are reported separately")

    def test_unsupported_currency_has_explicit_reason(self):
        value, excess, reason = journal._excess_return(
            {"price_local": 10.0, "currency": "JPY"}, "2026-01-02", "2026-02-02", 11.0,
            {"2026-01-02": 1.0, "2026-02-02": 1.0}, {},
        )
        self.assertIsNone(excess)
        self.assertEqual(reason, "fx_history_unavailable_for_currency")


class RuleChangelogTests(unittest.TestCase):
    def test_changelog_has_dated_versioned_entries(self):
        payload = load_rule_changelog()
        versions = [entry["version"] for entry in payload["entries"]]
        self.assertIn("paper-3", versions)
        self.assertIn("paper-4", versions)
        self.assertIn("forward-cohort-1", versions)
        self.assertEqual(current_rules_version(), payload["current_rules_version"])

    def test_dashboard_shows_cohort_and_changelog(self):
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Vorwärts-Validierung", html)
        self.assertIn("Regeländerungsprotokoll", html)


if __name__ == "__main__":
    unittest.main()
