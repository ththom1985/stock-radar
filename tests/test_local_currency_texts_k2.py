"""Audit 2026-12 (K2): detail texts use the trading currency with a code."""
from __future__ import annotations

import unittest

from src.insights import _entry_thesis
from src.sweet_spot import build_sweet_spot
from tests.helpers import ROOT
from tests.test_sweet_spot import model_row

MUV2_FX = 1.0813  # EURUSD on the audited run


def muv2_row():
    row = model_row()
    row.update({
        "symbol": "MUV2.DE",
        "currency": "EUR",
        "fx_usd": MUV2_FX,
        # USD-normalized values from the snapshot (616.35 USD = 570.00 EUR).
        "price": 616.341,
        "sma50": 601.04,
        "sma200": 580.0,
        "atr": 9.0,
        "ret_20d": 2.0,
        "ret_60d": 4.0,
    })
    return row


class LocalCurrencyTextTests(unittest.TestCase):
    def test_muv2_entry_thesis_shows_eur_not_bare_usd(self):
        thesis = _entry_thesis(
            muv2_row(), timing_score=60.0, phase={}, downside={}, analyst={}
        )
        texts = " ".join(
            thesis["why_timing_may_be_good"] + thesis["what_confirms"]
            + thesis["what_invalidates"] + thesis["strongest_supporting_evidence"]
        )
        self.assertIn("Schlusskurs 570.00 EUR liegt über SMA50 555.85 EUR.", texts)
        self.assertNotIn("616.35", texts)
        self.assertNotIn("601.04", texts)

    def test_usd_instrument_is_labelled_usd(self):
        row = model_row()
        row["fx_usd"] = 1.0
        thesis = _entry_thesis(row, timing_score=60.0, phase={}, downside={}, analyst={})
        self.assertIn(
            "Schlusskurs 100.00 USD liegt über SMA50 99.60 USD.",
            thesis["why_timing_may_be_good"],
        )

    def test_sweet_spot_invalidation_is_in_trading_currency(self):
        sweet = build_sweet_spot(muv2_row(), data_ready=True)
        first = sweet["invalidation_signals"][0]
        self.assertIn(" EUR ", first)
        self.assertNotIn("USD", first)

    def test_frontend_word_filter_removed(self):
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('!String(item).includes("USD")', html)
        self.assertNotIn("Maßgeblich sind die oben in Handelswährung gezeigten Marken.", html)


if __name__ == "__main__":
    unittest.main()
