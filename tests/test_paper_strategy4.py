"""Audit 2026-12 (K3, S1, M4): paper strategy 4 regression cases."""
from __future__ import annotations

import unittest

import src.paper_trader as paper
from src.persistence import atomic_write_json, load_json
from src.score import score_daily_signal
from tests.helpers import ProjectTempMixin
from tests.test_paper_backtest import observed, research_row


def _position(symbol="ASB", entry=100.0, **extra):
    return {
        "symbol": symbol,
        "name": symbol,
        "quantity": 10.0,
        "entry_price": entry,
        "entry_price_usd": entry,
        "cost_basis": entry * 10,
        "last_price": entry,
        "last_price_usd": entry,
        "high_watermark": entry,
        "high_watermark_usd": entry,
        "entry_bar_date": "2026-09-01",
        "last_action_bar_date": "2026-09-01",
        "legacy": False,
        "signal_observations": {},
        **extra,
    }


class PaperStrategyFourTests(ProjectTempMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.original = paper.PORTFOLIO_FILE
        paper.PORTFOLIO_FILE = self.work / "portfolio.json"

    def tearDown(self):
        paper.PORTFOLIO_FILE = self.original
        super().tearDown()

    def _seed(self, **position_extra):
        portfolio = paper._initial("2026-09-01")
        portfolio["cash"] = 9000.0
        portfolio["positions"]["ASB"] = _position(**position_extra)
        atomic_write_json(paper.PORTFOLIO_FILE, portfolio)

    def _run(self, bar_date, observed_at, **row_extra):
        return paper.update_portfolio(
            [research_row(bar_date, symbol="ASB", **row_extra)],
            today=observed_at[:10],
            observed_at=observed(observed_at),
            entry_symbols=set(),
        )

    def test_rsi_above_70_is_not_a_short_vote(self):
        # Before strategy 4 a strong close (RSI >= 70) flipped the daily
        # direction to NEGATIVE and sold winners such as ASB/ZBH/ALV.
        _, direction, reasons = score_daily_signal({"price": 100.0, "rsi": 76.0})
        self.assertNotEqual(direction, "NEGATIVE")
        self.assertTrue(any("kein Verkaufssignal" in text for text in reasons))

    def test_single_weak_day_and_negative_direction_do_not_sell(self):
        # ASB pattern: one weak daily reading used to trigger signal_break.
        self._seed()
        self._run("2026-09-08", "2026-09-08T23:15:00",
                  radar_score=35, daily_signal_direction="NEGATIVE")
        state = load_json(paper.PORTFOLIO_FILE)
        self.assertEqual(state["pending_orders"], [])
        self.assertIn("ASB", state["positions"])

    def test_three_consecutive_weak_scores_confirm_signal_break(self):
        self._seed()
        self._run("2026-09-08", "2026-09-08T23:15:00", radar_score=40)
        self._run("2026-09-08", "2026-09-09T02:15:00", radar_score=40)  # same bar again
        self._run("2026-09-09", "2026-09-09T23:15:00", radar_score=41)
        state = load_json(paper.PORTFOLIO_FILE)
        self.assertEqual(state["pending_orders"], [], "two bars are not enough")
        self._run("2026-09-10", "2026-09-10T23:15:00", radar_score=39)
        order = load_json(paper.PORTFOLIO_FILE)["pending_orders"][0]
        self.assertEqual(order["action"], "SELL")
        self.assertEqual(order["exit_trigger"], "signal_break")
        self.assertEqual(order["signal_break_type"], "score_confirmed")

    def test_recovered_score_resets_the_confirmation(self):
        self._seed()
        self._run("2026-09-08", "2026-09-08T23:15:00", radar_score=40)
        self._run("2026-09-09", "2026-09-09T23:15:00", radar_score=55)
        self._run("2026-09-10", "2026-09-10T23:15:00", radar_score=40)
        self.assertEqual(load_json(paper.PORTFOLIO_FILE)["pending_orders"], [])

    def test_three_closes_below_frozen_invalidation_confirm_break(self):
        self._seed(entry_invalidation_usd=95.0)
        for day in ("2026-09-08", "2026-09-09", "2026-09-10"):
            self._run(day, f"{day}T23:15:00", radar_score=70,
                      close_price=94.0, price=94.0)
        order = load_json(paper.PORTFOLIO_FILE)["pending_orders"][0]
        self.assertEqual(order["signal_break_type"], "invalidation_confirmed")

    def test_hard_stop_uses_daily_low_and_target_uses_daily_high(self):
        self._seed()
        self._run("2026-09-08", "2026-09-08T23:15:00",
                  close_price=96.0, raw_low_usd=89.5, raw_high_usd=97.0)
        order = load_json(paper.PORTFOLIO_FILE)["pending_orders"][0]
        self.assertEqual(order["exit_trigger"], "hard_stop")
        self.assertEqual(order["measurement_currency"], "USD")

        paper.PORTFOLIO_FILE.unlink()
        self._seed()
        self._run("2026-09-08", "2026-09-08T23:15:00",
                  close_price=125.0, raw_low_usd=118.0, raw_high_usd=131.0)
        order = load_json(paper.PORTFOLIO_FILE)["pending_orders"][0]
        self.assertEqual(order["exit_trigger"], "take_profit")

    def test_stop_is_measured_in_trading_currency_not_eur(self):
        # S1: USD price flat, EUR strengthens 1.10 -> 1.25. In EUR the position
        # is -12 %, in the trading currency 0 %: no hard stop.
        self._seed(entry_price=100.0 / 1.10, entry_base_fx_usd=1.10)
        paper.update_portfolio(
            [research_row("2026-09-08", symbol="ASB", close_price=100.0)],
            today="2026-09-08",
            observed_at=observed("2026-09-08T23:15:00"),
            entry_symbols=set(),
            base_fx_bars={"2026-09-08": {"close": 1.25, "open": 1.25}},
        )
        state = load_json(paper.PORTFOLIO_FILE)
        self.assertEqual(state["pending_orders"], [])
        self.assertLess(state["positions"]["ASB"]["last_price"] / (100.0 / 1.10), 0.9)

    def test_reentry_cooldown_blocks_ten_sessions_after_sale(self):
        portfolio = paper._initial("2026-09-01")
        portfolio["ledger"].append({
            "type": "FILL", "action": "SELL", "symbol": "ASB",
            "fill_bar_date": "2026-09-08", "realized_pnl": -5.0,
        })
        atomic_write_json(paper.PORTFOLIO_FILE, portfolio)
        # 2026-09-15 is 5 sessions later: still blocked (ASB had 4 round trips).
        paper.update_portfolio(
            [research_row("2026-09-15", symbol="ASB")],
            today="2026-09-15", observed_at=observed("2026-09-15T23:15:00"),
        )
        state = load_json(paper.PORTFOLIO_FILE)
        self.assertEqual(state["pending_orders"], [])
        self.assertEqual(paper.reentry_cooldown(state, "ASB", "2026-09-15"), "2026-09-08")
        # 2026-09-22 is the 10th session after the sale: allowed again.
        self.assertIsNone(paper.reentry_cooldown(state, "ASB", "2026-09-22"))
        paper.update_portfolio(
            [research_row("2026-09-22", symbol="ASB")],
            today="2026-09-22", observed_at=observed("2026-09-22T23:15:00"),
        )
        orders = load_json(paper.PORTFOLIO_FILE)["pending_orders"]
        self.assertEqual([order["action"] for order in orders], ["BUY"])

    def test_version_four_labels_strategy_three_history_without_rewriting(self):
        portfolio = paper._initial("2026-09-03")
        portfolio["strategy_version"] = 3
        portfolio["clean_v2_started_at"] = "2026-09-03T10:18:04+00:00"
        point = {"date": "2026-09-09", "as_of_bar_date": "2026-09-08",
                 "equity": 9968.25, "cash": 9000.0, "invested": 968.25, "n_positions": 1}
        portfolio["equity_curve"] = [dict(point)]
        fill = {"type": "FILL", "action": "SELL", "symbol": "ZBH",
                "exit_trigger": "signal_break", "strategy_version": 3, "realized_pnl": 3.0}
        portfolio["ledger"] = [dict(fill)]
        atomic_write_json(paper.PORTFOLIO_FILE, portfolio)
        paper.update_portfolio([], today="2026-12-07",
                               observed_at=observed("2026-12-07T23:15:00"),
                               allow_orders=False, action_data_allowed=False)
        state = load_json(paper.PORTFOLIO_FILE)
        self.assertEqual(state["strategy_version"], 4)
        self.assertEqual(state["equity_curve"][0]["strategy_version"], 3)
        self.assertEqual(state["equity_curve"][0]["equity"], point["equity"])
        self.assertEqual(state["ledger"][0], fill)
        history = state["strategy_history"]
        self.assertEqual([item["strategy_version"] for item in history], [3, 4])
        self.assertEqual(history[1]["start_date"], "2026-12-07")
        self.assertIsNotNone(history[0]["ended_at"])

    def test_country_cap_allows_full_us_position_target(self):
        # M4: with a pure US universe the old cap of 4 kept the depot at <= 4
        # positions (about 24 % invested).
        rows = [
            research_row("2026-08-10", symbol=f"C{index}",
                         sector=f"Sector {index}", country="us")
            for index in range(12)
        ]
        paper.update_portfolio(rows, today="2026-08-11",
                               observed_at=observed("2026-08-11T23:15:00"))
        orders = load_json(paper.PORTFOLIO_FILE)["pending_orders"]
        self.assertEqual(len(orders), paper.TARGET_POSITIONS)


if __name__ == "__main__":
    unittest.main()
