"""U1 (DECISIONS.md 2026-11-09): a rostered player with no row in the preseason table gets one, with a per-game line
blended from the player's game logs and a comparison group of table players with similar minutes; every table row is
unchanged.

    python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inseason as I  # noqa: E402
import model as M  # noqa: E402
import waiver  # noqa: E402

N = 40                                   # table players; player k plays 5 games at 10 + k/2 minutes


def table():
    k = np.arange(N, dtype=float)
    df = pd.DataFrame({"id": np.arange(1, N + 1), "name": [f"P{i}" for i in range(N)], "pro_team_id": 1 + np.arange(N) % 30,
                       "pos": "SG", "elig": "PG/SG", "injury": "ACTIVE", "adp": 100 + k, "espn_rank": 100 + k,
                       "mkt": 1 + k, "wp_prev": 0.3 + 0.01 * (np.arange(N) % 30), "avail": 0.6 + 0.005 * k,
                       "espn_min": 10 + k / 2, "team": "AAA"})
    df["po_mult"] = 0.8 + 0.5 * df["wp_prev"]
    for j, c in enumerate(M.STATK):
        df[c] = 1.0 + 0.1 * k + j
    df["fga"], df["fta"] = 6.0 + 0.1 * k, 2.0 + 0.05 * k
    df["fgm"], df["ftm"] = 0.45 * df["fga"], 0.75 * df["fta"]
    df["fgx"], df["ftx"] = df["fgm"] - M.LG_FG * df["fga"], df["ftm"] - M.LG_FT * df["fta"]
    df["games_to_date"], df["u1"] = 5.0, False
    s = object.__new__(M.Season)
    s.t, s.df = 2027, df
    return s


def logs(extra=()):
    rows = []
    for k in range(N):
        for sp in range(1, 6):
            rows.append({"id": k + 1, "scoring_period": sp, "min": 10 + k / 2, "pts": 10.0, "reb": 4.0, "ast": 2.0,
                         "stl": 1.0, "blk": 0.5, "tov": 1.0, "tpm": 1.0, "fga": 8.0, "fta": 2.0, "fgm": 4.0, "ftm": 1.5})
    for pid, mins, n in extra:
        for sp in range(1, n + 1):
            rows.append({"id": pid, "scoring_period": sp, "min": mins, "pts": 20.0, "reb": 6.0, "ast": 5.0, "stl": 2.0,
                         "blk": 1.0, "tov": 2.0, "tpm": 3.0, "fga": 15.0, "fta": 5.0, "fgm": 7.0, "ftm": 4.0})
    return pd.DataFrame(rows)


def league(ids_slots):
    return {"teams": [{"id": 1, "roster": [[pid, f"New{pid}", slot, "ACTIVE"] for pid, slot in ids_slots]}],
            "pro_team": {str(pid): 5 for pid, _ in ids_slots}}


INFO = {900: {"pro_team_id": 5, "pos": "PG", "elig": "PG/SG", "injury": "ACTIVE"},
        901: {"pro_team_id": 6, "pos": "C", "elig": "C", "injury": "OUT"},
        902: {"pro_team_id": 7, "pos": "SF", "elig": "SF/PF", "injury": "ACTIVE"}}


def run(s, lg, g):
    with mock.patch.object(waiver, "game_weights", lambda g, sched: pd.Series(1.0, index=g.index)):
        I.add_missing(s, lg, g, info=INFO)
    return s


class MissingRowsTest(unittest.TestCase):
    def test_row_added_and_table_unchanged(self):
        s = table()
        before = s.df.copy()
        run(s, league([(900, 0), (3, 1)]), logs([(900, 21.0, 4)]))   # player 3 is in the table already
        self.assertEqual(len(s.df), N + 1)
        pd.testing.assert_frame_equal(s.df.iloc[:N], before)
        new = s.df.iloc[N]
        self.assertEqual(int(new["id"]), 900)
        self.assertTrue(bool(new["u1"]))
        self.assertEqual(new["elig"], "PG/SG")
        self.assertEqual(int(new["pro_team_id"]), 5)                 # the league feed's team
        self.assertGreater(new["mkt"], before["mkt"].max())
        self.assertAlmostEqual(new["espn_min"], 21.0)
        self.assertEqual(new["games_to_date"], 4.0)

    def test_line_is_the_blend_of_group_prior_and_logs(self):
        s = table()
        before = s.df.copy()
        run(s, league([(900, 0)]), logs([(900, 21.0, 4)]))
        mpg = 10 + np.arange(N) / 2
        C = np.abs(mpg - 21.0) <= 3.0                                  # 13 players: no widening
        self.assertEqual(C.sum(), 13)
        for k, tot in (("pts", 20.0), ("reb", 6.0), ("ast", 5.0), ("tpm", 3.0)):
            K = waiver.K_GAMES[k]
            want = (K * before.loc[C, k].mean() + 4 * tot) / (K + 4)
            self.assertAlmostEqual(s.df.iloc[N][k], want, places=10)

    def test_band_widens_to_ten_players(self):
        tab_n, mpg = np.full(N, 5), 10 + np.arange(N) / 2
        C = I.u1_group(tab_n, mpg, 40.0)                               # nobody within 3 minutes of 40
        self.assertEqual(C.sum(), 10)
        self.assertTrue(set(np.where(C)[0]) == set(range(N - 10, N)))

    def test_no_logged_game_uses_the_lowest_minutes(self):
        tab_n, mpg = np.full(N, 5), 10 + np.arange(N) / 2
        C = I.u1_group(tab_n, mpg, None)
        self.assertEqual(set(np.where(C)[0]), set(range(30)))
        s = table()
        run(s, league([(902, 12)]), logs())
        self.assertEqual(s.df.iloc[N]["games_to_date"], 0.0)
        self.assertEqual(s.df.iloc[N]["espn_min"], 0.0)

    def test_mixed_logged_and_unlogged_players(self):
        s = table()
        run(s, league([(900, 0), (902, 0)]), logs([(900, 21.0, 4)]))   # 902 has no logged game
        new = s.df.set_index("id").loc[[900, 902]]
        self.assertAlmostEqual(new.loc[900, "espn_min"], 21.0)
        self.assertEqual(new.loc[902, "espn_min"], 0.0)
        self.assertFalse(s.df["espn_min"].isna().any())
        self.assertEqual(new.loc[902, "games_to_date"], 0.0)

    def test_ir_players_and_unknown_positions(self):
        s = table()
        lg = league([(901, I.IR_SLOT), (903, 0)])                     # 903: no position anywhere -> left out
        run(s, lg, logs([(901, 25.0, 6)]))
        self.assertEqual(s.df["id"].iloc[N:].tolist(), [901])

    def test_belief_arrays_get_neutral_entries(self):
        s = table()
        s.belief = {"Dm": np.ones((2, N)), "A": np.ones(N) * 3, "mbar": np.ones(N) * 1.1, "gshift": np.ones(N),
                    "m_sd": np.ones(N), "g_sd": np.ones(N), "s_v": 1.0}
        run(s, league([(900, 0), (902, 0)]), logs([(900, 21.0, 4)]))
        b = s.belief
        self.assertEqual(b["Dm"].shape, (2, N + 2))
        np.testing.assert_array_equal(b["Dm"][:, N:], 0.0)
        np.testing.assert_array_equal(b["mbar"][N:], 1.0)
        np.testing.assert_array_equal(b["m_sd"][N:], 0.0)
        np.testing.assert_array_equal(b["mbar"][:N], 1.1)

    def test_nothing_added_without_logs(self):
        s = table()
        run(s, league([(900, 0)]), logs().iloc[:0])
        self.assertEqual(len(s.df), N)


if __name__ == "__main__":
    unittest.main()
