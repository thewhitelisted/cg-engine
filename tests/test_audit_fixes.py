"""Regression tests for the 2026-12-19 methodology & implementation audit fixes and advisor.py league-rule enforcement.

    python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import advisor  # noqa: E402
import inseason as I  # noqa: E402
import league as L  # noqa: E402
import league_page as LP  # noqa: E402
import live as LV  # noqa: E402
import live_server as S  # noqa: E402
import model as M  # noqa: E402
import waiver  # noqa: E402
from research_lineup import SLOTS, eligible  # noqa: E402


class AuditFixesTest(unittest.TestCase):
    def test_first_post_trade_ignores_unscheduled_nba_cup_days(self):
        # Team 1 plays periods 1, 2, 3, 6; period 4 is an unscheduled NBA Cup game absent from ALL teams
        sched = {1: {1, 2, 3, 6}, 2: {1, 2, 5, 7}}
        self.assertEqual(waiver.first_post_trade([1, 2, 3, 4, 6], sched), 0)
        # Real mid-season trade from team 1 (periods 1, 2, 3) to team 2 (periods 5, 7) is still detected
        self.assertEqual(waiver.first_post_trade([1, 2, 3, 5, 7], sched), 3)

    def test_fg_ft_shrinkage_uses_efficiency_priors_not_volume_k(self):
        # Verify PCT_PRIOR_ATT is far larger than shot-volume K_GAMES["fga"] * fga
        self.assertGreaterEqual(waiver.PCT_PRIOR_ATT["fgx"], 300.0)
        self.assertGreaterEqual(waiver.PCT_PRIOR_ATT["ftx"], 120.0)
        df = pd.DataFrame({
            "id": [1], "pts": [20.0], "reb": [5.0], "ast": [5.0], "stl": [1.0], "blk": [0.5],
            "tov": [2.0], "tpm": [2.0], "fga": [15.0], "fta": [5.0], "fgm": [7.5], "ftm": [4.0],
            "fgx": [7.5 - M.LG_FG * 15.0], "ftx": [4.0 - M.LG_FT * 5.0],
        })
        s = object.__new__(M.Season)
        s.t, s.df = 2027, df
        # 5 terrible shooting games (2/15 FG = 13.3%): should NOT drag a 50% shooter below 44%
        g = pd.DataFrame([{"id": 1, "scoring_period": k, "min": 32.0, "pts": 10.0, "reb": 5.0, "ast": 5.0,
                           "stl": 1.0, "blk": 0.5, "tov": 2.0, "tpm": 1.0, "fga": 15.0, "fta": 5.0, "fgm": 2.0, "ftm": 4.0}
                          for k in range(1, 6)])
        with mock.patch.object(waiver, "game_weights", lambda g_, sc_: pd.Series(1.0, index=g_.index)):
            mu, _ = waiver.updated_rates(s, g)
        blended_fgp = mu[0, M.SK["fgx"]] / mu[0, M.SK["fga"]] + M.LG_FG
        self.assertGreater(blended_fgp, 0.43)

    def test_period_weeks_covers_playoffs_20_22(self):
        for p in (20, 21, 22):
            self.assertIn(p, I.PERIOD_WEEKS)

    def test_disk_cached_skips_invalid_writes(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(M, "DATA", Path(tmp)):
            out = I.disk_cached("tips_test", 3600, lambda: {}, valid=bool)
            self.assertEqual(out, {})
            self.assertFalse((Path(tmp) / ".cache_tips_test.pkl").exists())
            out2 = I.disk_cached("player_feed", 600, lambda: {"status": {}, "team": {}})
            self.assertEqual(out2["status"], {})
            self.assertFalse((Path(tmp) / ".cache_player_feed.pkl").exists())

    def test_win_week_exact_on_completed_ties_and_single_swing_cat(self):
        # Completed 4-3-2 win must be 1.0 (previously 0.729)
        self.assertAlmostEqual(LV.win_week(np.array([1, 1, 1, 1, 0, 0, 0, 0.5, 0.5])), 1.0)
        # Completed 4-4-1 tie must be 0.5
        self.assertAlmostEqual(LV.win_week(np.array([1, 1, 1, 1, 0, 0, 0, 0, 0.5])), 0.5)
        # 1 deciding category at 0.70 must be exact 0.70 (previously 0.646)
        self.assertAlmostEqual(LV.win_week(np.array([1, 1, 1, 1, 0, 0, 0, 0, 0.70])), 0.70)
        # 1 deciding category at 0.99 must be exact 0.99 (previously 0.99999)
        self.assertAlmostEqual(LV.win_week(np.array([1, 1, 1, 1, 0, 0, 0, 0, 0.99])), 0.99)
        # 2 deciding categories at 0.20 each (need both to win from 3W-4L): 0.04; from 4W-3L: 1 - 0.8^2 = 0.36
        self.assertAlmostEqual(LV.win_week(np.array([1, 1, 1, 1, 0, 0, 0, 0.20, 0.20])), 0.36)

    def test_can_start_all_catches_positional_conflicts_and_pos_weights(self):
        # Two C-only players trying to fit into 1 C slot + 1 PG slot: individually eligible, NOT simultaneously!
        el = np.array([[1.0, 0.0], [1.0, 0.0]])
        self.assertFalse(LV.Live._can_start_all(el))
        # One C-only + one PG/C into [C, PG]: simultaneously feasible!
        el_ok = np.array([[1.0, 0.0], [1.0, 1.0]])
        self.assertTrue(LV.Live._can_start_all(el_ok))
        # Negative static_value shifted strictly positive
        w = LV.Live._pos_weights(np.array([-15.0, -12.0, 3.0]))
        self.assertTrue((w >= 1.0).all())

    def test_out_today_zeroed_and_offday_late_not_zeroed(self):
        today = pd.Timestamp("2026-12-19")
        tmr = pd.Timestamp("2026-12-20")
        lv = LV.Live.__new__(LV.Live)
        lv.season = mock.Mock(df=pd.DataFrame({"id": [1, 2], "pro_team_id": [10, 20]}))
        lv.elig = np.array([[eligible("PG", s) for s in SLOTS], [eligible("SG", s) for s in SLOTS]], float)
        lv.val = np.array([5.0, 5.0])
        lv.share = np.array([0.9, 0.9])
        lv.m_now = np.array([4, 0], int)
        lv.rest = np.array([False, False])
        lv.out_today = np.array([True, False])
        lv.dtd_today = np.array([False, True])
        lv.p11, lv.S = LV.RHO, np.array([1.0, 0.7, 0.5, 0.35, 0.26, 0.22, 0.18])
        lv.today = today
        lv.days = [(today, np.array([1.0, 1.0]))]
        lv.slot_now = np.array([0, 1])
        lv.locks, lv._cache, lv._daily = False, {}, {}
        lv.lock_day, lv.lock_started = None, np.array([False, False])
        E, _ = lv.expected_starts(np.array([0, 1]))
        # Player 0 is OUT today -> must get 0.0 (not 15.8% * pi)
        self.assertEqual(E[0], 0.0)
        # Player 1 is DTD with m=0 -> discounted by 0.55
        self.assertLess(E[1], 0.60)
        # Off-day test: days starts tomorrow (tmr > today), late add must STILL play tomorrow!
        lv.days = [(tmr, np.array([1.0, 1.0]))]
        lv.out_today = np.array([False, False])
        lv.dtd_today = np.array([False, False])
        lv.m_now = np.array([0, 0], int)
        lv._cache, lv._daily = {}, {}
        E2, _ = lv.expected_starts(np.array([0, 1]), late=(1,))
        self.assertGreater(E2[1], 0.85)

    def test_cat_probs_no_nan_with_zero_attempts(self):
        mA = np.zeros(len(M.STATK))
        vA = np.ones(len(M.STATK))
        mB = np.ones(len(M.STATK))
        vB = np.ones(len(M.STATK))
        pc = M.Evaluator.cat_probs(mA, vA, mB, vB)
        self.assertTrue(np.isfinite(pc).all())

    def test_displaced_games_sorts_ir_by_avail_and_skips_open_slots(self):
        G = np.array([[4.0, 4.0]] * 5)
        A = np.ones_like(G)
        A[3] = [0.0, 0.0]   # season-ending IR player in slot 0
        A[4] = [1.0, 1.0]   # healthy returning IR player in slot 1
        VAL = np.array([5.0, 1.0, 3.0, 6.0, 6.0])
        # Active team 0 has [0, 1, 2]; weakest is player 1 -> player 4 (A=1.0) must displace player 1, NOT player 2!
        g = I.displaced_games(G, A, np.array([[0, 1, 2]]), np.array([[3, 4]]), VAL)
        np.testing.assert_allclose(g[1], [0.0, 0.0])
        np.testing.assert_allclose(g[2], [4.0, 4.0])
        # With an open active slot (-1), player 4 is absorbed with zero displacement of active players
        g_open = I.displaced_games(G, A, np.array([[0, 1, -1]]), np.array([[3, 4]]), VAL)
        np.testing.assert_allclose(g_open[1], [4.0, 4.0])

    def test_seed_recursive_four_way_h2h_tiebreak(self):
        # 4-way tie on points: A(0) and B(1) are both 2-1 in group (h=4), C(2) and D(3) are 1-2 (h=2), and A beat B!
        pts = np.array([[10.0, 10.0, 10.0, 10.0]])
        hh = np.zeros((1, 4, 4), np.int16)
        mt = np.ones((1, 4, 4), np.int16) - np.eye(4, dtype=np.int16)
        # A beat B & C (lost D); B beat C & D (lost A); C beat D; D beat A
        for w, l in ((0, 1), (0, 2), (3, 0), (1, 2), (1, 3), (2, 3)):
            hh[0, w, l] = 2
        # Give B a higher coin flip than A: recursive H2H must STILL pick A(0) first!
        flip = np.zeros((1, 4, 4))
        flip[0, :, 1] = 0.9
        flip[0, :, 0] = 0.1
        seeds = L._seed(pts, hh, mt, flip)
        self.assertEqual(int(seeds[0, 0]), 0)
        self.assertEqual(int(seeds[0, 1]), 1)

    def test_all_play_uses_matchup_win_pct(self):
        lg = {
            "completed_weeks": [1],
            "teams": [{"id": 1, "name": "A", "record": [1, 0, 0]}, {"id": 2, "name": "B", "record": [0, 1, 0]}],
            "week_totals": {"1": {
                "1": {"pts": 100, "reb": 50, "ast": 30, "stl": 10, "blk": 10, "tpm": 5, "tov": 20, "fgm": 40, "fga": 100, "ftm": 10, "fta": 20},
                "2": {"pts": 90, "reb": 40, "ast": 20, "stl": 5, "blk": 5, "tpm": 15, "tov": 10, "fgm": 50, "fga": 100, "ftm": 18, "fta": 20},
            }},
        }
        # Team A won 5-4 (matchup win pct = 1.0, all-play matchup win pct = 1.0 -> luck must be 0.0, not +0.444!)
        rows = {r["team"]: r for r in LP.all_play(lg)}
        self.assertAlmostEqual(rows["A"]["allplay_pct"], 1.0)
        self.assertAlmostEqual(rows["A"]["luck"], 0.0)

    def test_scoreboard_postponed_zero_and_overtime_positive(self):
        ev_post = {"date": "2026-12-19T23:00Z", "competitions": [{
            "status": {"period": 0, "clock": 0, "type": {"state": "pre", "name": "STATUS_POSTPONED", "shortDetail": "Postponed"}},
            "competitors": [{"team": {"id": "1", "abbreviation": "ATL"}, "score": "0"},
                            {"team": {"id": "2", "abbreviation": "BOS"}, "score": "0"}],
        }]}
        ev_ot = {"date": "2026-12-19T23:00Z", "competitions": [{
            "status": {"period": 5, "clock": 240, "type": {"state": "in", "name": "STATUS_IN_PROGRESS", "shortDetail": "OT 4:00"}},
            "competitors": [{"team": {"id": "3", "abbreviation": "NOP"}, "score": "110"},
                            {"team": {"id": "4", "abbreviation": "CHI"}, "score": "110"}],
        }]}
        resp = mock.Mock(json=lambda: {"events": [ev_post, ev_ot]}, raise_for_status=lambda: None)
        with mock.patch.object(S.requests, "get", return_value=resp):
            sb = S.scoreboard(pd.Timestamp("2026-12-19"), now=pd.Timestamp("2026-12-20T01:00Z"))
        self.assertEqual(sb[1][1], 0.0)     # postponed -> 0.0 remaining, not 1.0
        self.assertFalse(sb[1][4])          # postponed -> not started
        self.assertGreater(sb[3][1], 0.05)  # OT 4:00 left -> positive remaining share


class AdvisorRulesTest(unittest.TestCase):
    def test_acquisition_cap_regular_and_allstar_double_week(self):
        s = M.get_season(2027, "stack")
        lg = {"acquisition_limit_per_day": 3 / 7, "acquisition_per_scoring_period": True}
        self.assertEqual(advisor.period_acquisition_cap(lg, s, 9), 3)
        self.assertEqual(advisor.period_acquisition_cap(lg, s, 18), 6)  # All-Star double week = 14 days

    def test_roster_legal_enforces_center_limit_across_active_and_ir(self):
        df = pd.DataFrame({"pos": ["C", "C", "C", "C", "C", "PG"]})
        # 3 active Cs + 1 IR C = 4 Cs -> legal
        self.assertTrue(advisor.check_roster_legal(df, [0, 1, 2, 5], [3], {"C": 4}))
        # 4 active Cs + 1 IR C = 5 Cs -> ILLEGAL!
        self.assertFalse(advisor.check_roster_legal(df, [0, 1, 2, 3], [4], {"C": 4}))

    def test_extract_rules_lock_waiver_and_undroppable(self):
        s = M.get_season(2027, "stack")
        lg = {
            "ir_slots": 2, "position_limits": {"C": 4},
            "acquisition_limit_per_day": 3 / 7, "acquisition_per_scoring_period": True,
            "latest_scoring_period": 61, "transaction_scoring_period": 62,
            "trade_deadline": 1803056400000, "trade_review_hours": 24,
            "undroppable": [101],
            "teams": [{"id": 13, "waiver_rank": 1, "matchup_acquisitions": {"9": 2}}],
        }
        rules = advisor.extract_rules(lg, s, 9, 13)
        self.assertEqual(rules.acquisition_cap, 3)
        self.assertEqual(rules.acquisitions_left, 1)
        self.assertEqual(rules.waiver_rank, 1)
        self.assertTrue(rules.roster_locked_today)
        self.assertIn(101, rules.undroppable)

    def test_sunday_option_value_monotonic(self):
        v_last = advisor.sunday_option_value(adds_left=1, days_left=4, swing_cats=4, lam_wk=6.0)
        v_two = advisor.sunday_option_value(adds_left=2, days_left=4, swing_cats=4, lam_wk=6.0)
        v_sun = advisor.sunday_option_value(adds_left=1, days_left=1, swing_cats=4, lam_wk=6.0)
        self.assertGreater(v_last, v_two)
        self.assertEqual(v_sun, 0.0)


if __name__ == "__main__":
    unittest.main()
