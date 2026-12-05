"""Audit 2026-12 (K4, M2): annual-only, split-consistent, unadjusted, median."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

import src.valuation_history as vh
from src.persistence import load_json
from src.sec_companyfacts import parse_companyfacts
from tests.helpers import ProjectTempMixin


def _eps_fact(entries):
    return {
        "EarningsPerShareDiluted": {
            "units": {
                "USD/shares": [
                    {
                        "val": value, "start": start, "end": end, "filed": filed,
                        "form": "10-K", "fp": "FY", "accn": f"acc-{filed}",
                    }
                    for start, end, filed, value in entries
                ]
            }
        }
    }


def _frame(dates, raw_close, adjusted=None, splits=None):
    index = pd.to_datetime(dates)
    frame = pd.DataFrame({"RawClose": raw_close}, index=index)
    frame["Close"] = adjusted if adjusted is not None else raw_close
    frame["Stock Splits"] = splits if splits is not None else [0.0] * len(dates)
    return frame


class AnnualPeriodTests(unittest.TestCase):
    def test_tsla_quarterly_eps_inside_10k_is_not_an_annual_value(self):
        # The 2024 10-K also tags Q1-Q3 EPS with fp=FY. Before the fix they
        # became "annual" points with KGV 517/471/422.
        payload = {
            "cik": 1318605, "entityName": "Tesla",
            "facts": {"us-gaap": _eps_fact([
                ("2024-01-01", "2024-03-31", "2025-01-30", 0.34),
                ("2024-04-01", "2024-06-30", "2025-01-30", 0.42),
                ("2024-07-01", "2024-09-30", "2025-01-30", 0.62),
                ("2024-01-01", "2024-12-31", "2026-01-29", 2.04),
                ("2025-01-01", "2025-12-31", "2026-01-29", 1.08),
            ])},
        }
        parsed = parse_companyfacts(payload)
        self.assertEqual(
            [item["period_end"] for item in parsed["annual"]],
            ["2024-12-31", "2025-12-31"],
        )
        self.assertEqual(parsed["annual"][0]["diluted_eps"], 2.04)
        self.assertEqual(parsed["annual"][0]["diluted_eps_filed"], "2026-01-29")
        self.assertEqual(parsed["parser_version"], 3)

    def test_fifty_three_week_year_is_kept(self):
        payload = {"cik": 1, "facts": {"us-gaap": _eps_fact([
            ("2023-01-30", "2024-01-28", "2024-02-21", 11.93),  # 363 days
            ("2022-01-31", "2023-01-29", "2023-02-24", 1.74),   # 363 days
        ])}}
        self.assertEqual(len(parse_companyfacts(payload)["annual"]), 2)


class BackfillTests(unittest.TestCase):
    def test_nvda_split_after_filing_is_applied_to_eps(self):
        # FY2022 EPS 3.85 was filed 2022-03-18, before the 10:1 split of
        # 2024-06-10. Yahoo's close for 2022-01-28 is already split-adjusted
        # (22.8). Old result: KGV 5.9; correct: about 59.
        sec = {"parser_version": 3, "annual": [{
            "period_end": "2022-01-30", "filed": "2022-03-18",
            "diluted_eps": 3.85, "diluted_eps_filed": "2022-03-18",
        }]}
        frame = _frame(
            ["2022-01-28", "2024-06-07", "2024-06-10"],
            [22.8, 120.9, 121.8],
            splits=[0.0, 0.0, 10.0],
        )
        points = vh._sec_annual_backfill(sec, frame)
        self.assertAlmostEqual(points[0]["metrics"]["pe"], 22.8 / 0.385, places=3)
        self.assertEqual(points[0]["method_version"], vh.BACKFILL_METHOD_VERSION)

    def test_restated_eps_after_split_needs_no_extra_factor(self):
        sec = {"parser_version": 3, "annual": [{
            "period_end": "2023-01-29", "filed": "2025-02-26",
            "diluted_eps": 0.17, "diluted_eps_filed": "2025-02-26",
        }]}
        frame = _frame(["2023-01-27", "2024-06-10"], [20.3, 121.8], splits=[0.0, 10.0])
        points = vh._sec_annual_backfill(sec, frame)
        self.assertAlmostEqual(points[0]["metrics"]["pe"], 20.3 / 0.17, places=3)

    def test_multiples_use_dividend_unadjusted_close(self):
        # M2: the dividend-adjusted close (90) understates the historic price.
        sec = {"parser_version": 3, "annual": [{
            "period_end": "2022-12-30", "filed": "2023-02-01", "diluted_eps": 5.0,
        }]}
        frame = _frame(["2022-12-30"], [100.0], adjusted=[90.0])
        points = vh._sec_annual_backfill(sec, frame)
        self.assertEqual(points[0]["metrics"]["pe"], 20.0)

    def test_old_parser_reductions_are_not_used(self):
        sec = {"parser_version": 2, "annual": [{
            "period_end": "2022-12-30", "filed": "2023-02-01", "diluted_eps": 5.0,
        }]}
        self.assertEqual(vh._sec_annual_backfill(sec, _frame(["2022-12-30"], [100.0])), [])

    def test_five_year_baseline_uses_median(self):
        points = [
            {"kind": "sec_annual_backfill", "method_version": vh.BACKFILL_METHOD_VERSION,
             "period_end": f"{2021 + index}-12-31",
             "metrics": {"pe": pe, "price_to_sales": 2.0 + index}}
            for index, pe in enumerate([10.0, 11.0, 12.0, 13.0, 517.0])
        ]
        result = vh.five_year_averages({"symbols": {"AAA": points}}, "AAA")
        self.assertEqual(result["metrics"]["pe"], 12.0)
        self.assertEqual(result["aggregation"], "median")

    def test_old_method_points_are_ignored(self):
        points = [
            {"kind": "sec_annual_backfill", "period_end": f"{2021 + index}-12-31",
             "metrics": {"pe": 5.9, "price_to_sales": 1.0}}
            for index in range(5)
        ]
        result = vh.five_year_averages({"symbols": {"NVDA": points}}, "NVDA")
        self.assertEqual(result["annual_points_available"], 0)
        self.assertNotEqual(result["history_type"], "sec_annual_backfill")


class RebuildTests(ProjectTempMixin, unittest.TestCase):
    def test_update_drops_old_method_points_and_rebuilds(self):
        path = self.work / "valuation_history.json"
        old = {"kind": "sec_annual_backfill", "period_end": "2022-01-30",
               "metrics": {"pe": 5.897748}}
        from src.persistence import atomic_write_json
        atomic_write_json(path, {"symbols": {"NVDA": [old]}})
        sec = {"NVDA": {"parser_version": 3, "annual": [{
            "period_end": "2022-01-30", "filed": "2022-03-18",
            "diluted_eps": 3.85, "diluted_eps_filed": "2022-03-18",
        }]}}
        frame = _frame(["2022-01-28", "2024-06-10"], [22.8, 121.8], splits=[0.0, 10.0])
        with patch.object(vh, "HISTORY_PATH", path):
            vh.update_valuation_history(
                [{"symbol": "NVDA", "pe": 40.0}],
                sec_by_symbol=sec, price_histories={"NVDA": frame},
            )
        stored = load_json(path)["symbols"]["NVDA"]
        annual = [point for point in stored if point["kind"] == "sec_annual_backfill"]
        self.assertEqual(len(annual), 1)
        self.assertAlmostEqual(annual[0]["metrics"]["pe"], 22.8 / 0.385, places=3)


if __name__ == "__main__":
    unittest.main()
