"""Audit 2026-12 (K5): Altman Z applicability, Z'' variant, no zero-filled items."""
from __future__ import annotations

import unittest

from src.altman import assess_altman, distress_text
from src.sweet_spot import build_sweet_spot
from tests.test_sweet_spot import model_row

COMPONENTS = {
    "total_assets": 1000.0,
    "current_assets": 400.0,
    "current_liabilities": 250.0,
    "retained_earnings": 300.0,
    "total_liabilities": 600.0,
    "book_equity": 400.0,
    "ebit": 90.0,
    "sales": 800.0,
}


class AltmanTests(unittest.TestCase):
    def test_financials_insurers_reits_utilities_get_no_value(self):
        cases = (
            ("DB1.DE", "Financial Services", "Financial Data & Stock Exchanges"),
            ("MUV2.DE", "Financial Services", "Insurance - Reinsurance"),
            ("ES", "Utilities", "Utilities - Regulated Electric"),
            ("O", "Real Estate", "REIT - Retail"),
            ("JPM", "Financial Services", "Banks - Diversified"),
        )
        for symbol, sector, industry in cases:
            with self.subTest(symbol=symbol):
                result = assess_altman(
                    COMPONENTS, sector=sector, industry=industry,
                    country="United States", market_cap=5e9,
                    market_cap_currency="USD", financial_currency="USD",
                )
                self.assertIsNone(result["altman_z"])
                self.assertFalse(result["altman_distress"])
                self.assertEqual(result["altman_status"], "not_applicable")
                self.assertIsNone(distress_text(result))

    def test_non_us_and_non_manufacturing_use_z_double_prime(self):
        # TSM ADR (USD quote) and 2330.TW (TWD quote) share TWD statements: Z''
        # ignores the quote currency, so both listings get the same value.
        adr = assess_altman(
            COMPONENTS, sector="Technology", industry="Semiconductors",
            country="Taiwan", market_cap=1.9e12, market_cap_currency="USD",
            financial_currency="TWD", rates_to_usd={"TWD": 0.031},
        )
        local = assess_altman(
            COMPONENTS, sector="Technology", industry="Semiconductors",
            country="Taiwan", market_cap=6.1e13, market_cap_currency="TWD",
            financial_currency="TWD", rates_to_usd={"TWD": 0.031},
        )
        self.assertEqual(adr["altman_variant"], "Z''")
        self.assertEqual(adr["altman_z"], local["altman_z"])
        expected = round(
            6.56 * 0.15 + 3.26 * 0.30 + 6.72 * 0.09 + 1.05 * (400 / 600), 2
        )
        self.assertEqual(adr["altman_z"], expected)
        # BYD (Boyd Gaming): casino operator, not manufacturing -> Z''.
        byd = assess_altman(
            COMPONENTS, sector="Consumer Cyclical", industry="Resorts & Casinos",
            country="United States", market_cap=5.4e9,
            market_cap_currency="USD", financial_currency="USD",
        )
        self.assertEqual(byd["altman_variant"], "Z''")

    def test_us_manufacturer_uses_original_z_with_converted_market_cap(self):
        base = dict(
            sector="Industrials", industry="Specialty Industrial Machinery",
            country="United States",
        )
        same = assess_altman(COMPONENTS, market_cap=1200.0, market_cap_currency="USD",
                             financial_currency="USD", **base)
        self.assertEqual(same["altman_variant"], "Z")
        expected = round(1.2 * 0.15 + 1.4 * 0.30 + 3.3 * 0.09 + 0.6 * 2.0 + 1.0 * 0.8, 2)
        self.assertEqual(same["altman_z"], expected)
        # Quote in USD, statements in EUR: 1200 USD = 1000 EUR at 1.2.
        converted = assess_altman(COMPONENTS, market_cap=1200.0, market_cap_currency="USD",
                                  financial_currency="EUR", rates_to_usd={"EUR": 1.2}, **base)
        expected_eur = round(1.2 * 0.15 + 1.4 * 0.30 + 3.3 * 0.09 + 0.6 * (1000 / 600) + 1.0 * 0.8, 2)
        self.assertEqual(converted["altman_z"], expected_eur)
        unknown = assess_altman(COMPONENTS, market_cap=1200.0, market_cap_currency="USD",
                                financial_currency=None, **base)
        self.assertIsNone(unknown["altman_z"])
        self.assertEqual(unknown["altman_status"], "currency_unconvertible")

    def test_missing_items_give_no_score_instead_of_zero(self):
        partial = {**COMPONENTS, "retained_earnings": None}
        result = assess_altman(partial, sector="Industrials", industry="Tools",
                               country="Germany")
        self.assertIsNone(result["altman_z"])
        self.assertEqual(result["altman_status"], "missing_items")
        self.assertIn("retained_earnings", result["altman_missing"])
        self.assertFalse(result["altman_distress"])

    def test_distress_zone_uses_variant_threshold(self):
        weak = {**COMPONENTS, "retained_earnings": -200.0, "ebit": -20.0,
                "current_assets": 200.0, "book_equity": 50.0}
        result = assess_altman(weak, sector="Industrials", industry="Tools",
                               country="Germany")
        self.assertEqual(result["altman_variant"], "Z''")
        self.assertLess(result["altman_z"], 1.1)
        self.assertTrue(result["altman_distress"])
        self.assertTrue(distress_text(result).startswith("Altman-Z'' "))
        # 1.5 is distress for the original Z but grey for Z''.
        grey = {"altman_z": 1.5, "altman_variant": "Z''", "altman_distress": False}
        self.assertIsNone(distress_text(grey))
        # Rows of snapshots written before model v2 keep their recorded
        # verdict so the pre-rebuild contract tests stay reproducible.
        self.assertEqual(distress_text({"altman_z": 1.5}), "Altman-Z 1.50")

    def test_excluded_utility_no_longer_blocks_sweet_spot_overlay(self):
        # ES used to drop out of the lists with an Altman-Z below 1.81.
        row = model_row()
        row.update(assess_altman(COMPONENTS, sector="Utilities",
                                 industry="Utilities - Regulated Electric",
                                 country="United States"))
        sweet = build_sweet_spot(row, data_ready=True)
        self.assertNotIn("Altman", " ".join(sweet["investor_overlay_reasons"]))
        distressed = model_row()
        distressed.update({"altman_z": 0.5, "altman_variant": "Z''",
                           "altman_distress": True})
        sweet = build_sweet_spot(distressed, data_ready=True)
        self.assertIn("Altman-Z'' 0.50", " ".join(sweet["investor_overlay_reasons"]))


if __name__ == "__main__":
    unittest.main()
