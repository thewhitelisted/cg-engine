"""In-season state shared by weekly.py and dashboard_data.py.

League snapshot (data/league_2027.json, written by sync.py or the browser snippet web/espn_sync.js):
  teams [{id, name, roster [[espn_id, name, lineup_slot, injury]], record [w, l, t], waiver_rank}],
  order (team ids by draft slot), schedule [[period, home, away]], results [[period, home, away, winner,
  hw, hl, ht, {stat: result}]], completed_weeks, current_period, generated.
Player rates are the preseason projections blended with season-to-date stats (waiver.updated_rates, fitted K
per stat); remaining uncertainty about each player's rate shrinks as sqrt(K / (K + n)).
"""
import copy
import json

import numpy as np
import pandas as pd
import requests

import fetch
import model as M
import waiver

LEAGUE_FILE = M.DATA / "league_2027.json"
IR_SLOT = 13
K_MED = float(np.median(list(waiver.K_GAMES.values())))
# U1 (DECISIONS.md 2026-11-09): rows for rostered players the preseason table lacks. Comparison group: table players
# with >= U1_MIN_GAMES logged games within +-U1_BAND minutes per game (widened 1 minute at a time to U1_MIN_C
# players); with no logged game, the U1_LOW_N table players with the fewest minutes per game.
U1_BAND, U1_MIN_C, U1_LOW_N, U1_MIN_GAMES = 3.0, 10, 30, 3


def load_league(path=LEAGUE_FILE):
    lg = json.loads(path.read_text())
    return json.loads(lg) if isinstance(lg, str) else lg


_GAMELOGS = None


def disk_cached(name, ttl_s, fetch_fn, valid=None):
    """fetch_fn() result cached on disk for ttl_s seconds (shared by the separate publish processes of one cloud run,
    so frequent publishing doesn't re-download ESPN's large player feeds every time); valid(cached) False refetches."""
    import pickle
    import time
    f = M.DATA / f".cache_{name}.pkl"
    if f.exists() and time.time() - f.stat().st_mtime < ttl_s:
        try:
            got = pickle.loads(f.read_bytes())
            if valid is None or valid(got):
                return got
        except Exception:
            pass
    out = fetch_fn()
    empty_feed = (name == "player_feed" and isinstance(out, dict) and not out.get("status"))
    if (valid is None or valid(out)) and not empty_feed:
        try:
            import os
            tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
            tmp.write_bytes(pickle.dumps(out))
            os.replace(tmp, f)
        except Exception:
            pass
    return out


GAMELOG_TTL, STATUS_TTL = 1800, 600
SCOREBOARD = "https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
WEB_HEADERS = {"User-Agent": "Mozilla/5.0"}
ET = pd.Timestamp.now(tz="US/Eastern").tzinfo


GAME_DAY_ROLL_H = 3                 # ESPN's fantasy day (latestScoringPeriod) rolls over at 03:00 ET (lineup_log.csv)


def game_day(now=None):
    """The ET date the engine treats as today: ESPN's scoring day, which runs until 03:00 ET the next morning, so a
    game still being played after midnight stays on its own day. A naive `now` is read as ET."""
    now = pd.Timestamp.now(tz="US/Eastern") if now is None else pd.Timestamp(now)
    now = now.tz_localize("US/Eastern") if now.tzinfo is None else now.tz_convert("US/Eastern")
    return (now - pd.Timedelta(hours=GAME_DAY_ROLL_H)).tz_localize(None).normalize()


def gamelogs():
    """Season-to-date game logs (completed days only), fetched at most every 30 minutes (ESPN can be slow) and again
    when the game day changes, so last night's box scores count from the 03:00 ET rollover on."""
    global _GAMELOGS
    if _GAMELOGS is None:
        day = game_day()
        _GAMELOGS = disk_cached("gamelogs", GAMELOG_TTL, lambda: (day, _fetch_gamelogs()),
                                valid=lambda x: isinstance(x, tuple) and x[0] == day and len(x[1]) > 0)[1]
    return _GAMELOGS


def _fetch_gamelogs():
    """Box scores from completed days only (a game in progress would enter as a short, partial game)."""
    g = _fetch_all_gamelogs()
    if len(g):
        sched = pd.read_csv(M.DATA / "schedule_2027.csv", parse_dates=["date"])
        sp_today = sched.loc[sched.date >= game_day(), "scoring_period"]
        if len(sp_today):
            g = g[g["scoring_period"] < sp_today.min()]
    return g


def _fetch_all_gamelogs():
    try:
        extra = None
        try:
            lg = load_league()
            extra = [int(e[0]) for t in lg.get("teams", []) for e in t.get("roster", [])]
        except Exception:
            extra = None
        g = fetch.fetch_gamelogs(M.LIVE_SEASON, limit=700, extra_ids=extra)
        return g[g["min"] > 0]
    except Exception:
        return pd.DataFrame(columns=["id", "min"])


def with_teams(season, teams):
    """Copy of `season` with each listed player on his current NBA team ({espn id: pro team id}; 0 = no team, so no
    games); unlisted players keep the preseason file's team. The schedules derived from the team are recomputed
    (DECISIONS.md T1)."""
    s = copy.copy(season)
    df = season.df.copy()
    cur = df["id"].map(teams)
    moved = cur.notna() & (cur != df["pro_team_id"])
    if moved.any():
        df.loc[moved, "pro_team_id"] = cur[moved].astype(int)
        abbrev = pd.read_csv(M.DATA / "teams.csv").set_index("pro_team_id")["abbrev"]
        df.loc[moved, "team"] = df.loc[moved, "pro_team_id"].map(abbrev).fillna("FA")
        if "wp_prev" in df and "po_mult" in df and (M.DATA / "team_records.csv").exists():
            rec = pd.read_csv(M.DATA / "team_records.csv")
            win = rec[rec.season == getattr(season, "t", M.LIVE_SEASON) - 1].set_index("pro_team_id")["win_pct"]
            wp_po = df.drop_duplicates("wp_prev").sort_values("wp_prev")[["wp_prev", "po_mult"]].to_numpy(float)
            if len(wp_po):
                new_wp = df.loc[moved, "pro_team_id"].map(win).fillna(0.5).to_numpy(float)
                df.loc[moved, "wp_prev"] = new_wp
                df.loc[moved, "po_mult"] = np.interp(new_wp, wp_po[:, 0], wp_po[:, 1])
    s.df = df
    for k in ("games_matrix", "team_idx"):                  # cached_property values copied from the preseason season
        s.__dict__.pop(k, None)
    return s


def inseason_season(season, g, teams=None, lg=None):
    """Copy of `season` whose df carries blended rates and current NBA teams (default: current_teams());
    season.err_mult shrinks projection error. Rostered players the table lacks get rows at the end (U1; lg: the league
    snapshot, default load_league()); every other row is unchanged and df["u1"] marks the added ones."""
    s = with_teams(season, current_teams() if teams is None else teams)
    df = s.df
    mu, n = waiver.updated_rates(season, g)
    df[M.STATK] = mu
    df["fgm"] = df["fga"] * (df["fgx"] / df["fga"].clip(lower=0.1) + M.LG_FG)
    df["ftm"] = df["fta"] * (df["ftx"] / df["fta"].clip(lower=0.1) + M.LG_FT)
    df["games_to_date"] = n
    df["u1"] = False
    s.df = df
    add_missing(s, load_league() if lg is None else lg, g)
    s.err_mult = np.sqrt(K_MED / (K_MED + s.df["games_to_date"].to_numpy(float)))
    return s


def missing_ids(df, lg):
    """Rostered players (active or IR) with no row in df, in league order: [(espn id, name)]."""
    have, out = set(int(i) for i in df["id"]), {}
    for t in lg["teams"]:
        for e in t["roster"]:
            if int(e[0]) not in have:
                out.setdefault(int(e[0]), e[1])
    return list(out.items())


def u1_group(tab_n, tab_mpg, mpg):
    """U1's comparison group C over the table's rows (bool mask): players with >= U1_MIN_GAMES logged games whose
    minutes per game are within +-U1_BAND of `mpg`, widened 1 minute at a time until C has U1_MIN_C players; with
    mpg None (no logged game), the U1_LOW_N such players with the fewest minutes per game."""
    ok = np.asarray(tab_n) >= U1_MIN_GAMES
    tab_mpg = np.asarray(tab_mpg, float)
    if mpg is None:
        idx = np.where(ok)[0]
        mask = np.zeros(len(ok), bool)
        mask[idx[np.argsort(tab_mpg[idx], kind="stable")[:U1_LOW_N]]] = True
        return mask
    band = U1_BAND
    while True:
        mask = ok & (np.abs(tab_mpg - mpg) <= band)
        if mask.sum() >= min(U1_MIN_C, ok.sum()):
            return mask
        band += 1.0


def player_info(ids, t=M.LIVE_SEASON):
    """{espn id: {pro_team_id, pos, elig, injury}} from the preseason player file, else ESPN's public player record
    (cached on disk); a player in neither is left out."""
    import projections as Pj
    f = Pj.files()[t]
    out = {int(i): {k: f.at[int(i), k] for k in ("pro_team_id", "pos", "elig", "injury")} for i in ids if int(i) in f.index}
    need = sorted(int(i) for i in ids if int(i) not in out)
    if need:
        def get():
            try:
                pl = fetch.flatten(fetch.fetch_players_by_id(t, need), t)
                return {int(r.id): {k: getattr(r, k) for k in ("pro_team_id", "pos", "elig", "injury")}
                        for r in pl.itertuples() if r.pos and r.elig}
            except Exception:
                return {}
        out.update(disk_cached("u1_info", STATUS_TTL, get, valid=lambda x: set(need) <= set(x)))
    return out


def u1_lines(s, g, ids):
    """U1's per-game lines (DECISIONS.md 2026-11-09) for these players, from s.df's current (blended) rows and the game
    logs g. Returns a frame with s.df's numeric columns: the comparison group's mean, with STATK, fgm, ftm and
    games_to_date then set by production's updated_rates, that mean standing in for a projection. Also mpg (None: no
    logged game) and c_size. None when no table player has U1_MIN_GAMES logged games."""
    df = s.df
    gg = g[g["min"] > 0]
    st = gg.groupby("id")["min"].agg(["size", "mean"])
    tab_n = df["id"].map(st["size"]).fillna(0).to_numpy()
    tab_mpg = df["id"].map(st["mean"]).fillna(0.0).to_numpy()
    if not (tab_n >= U1_MIN_GAMES).any():
        return None
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]
    rows, mpgs, sizes = [], [], []
    for pid in ids:
        mpg = float(st.at[pid, "mean"]) if pid in st.index else None
        mask = u1_group(tab_n, tab_mpg, mpg)
        rows.append({**df.loc[mask, num].mean().to_dict(), "id": int(pid)})
        mpgs.append(mpg)
        sizes.append(int(mask.sum()))
    out = pd.DataFrame(rows, columns=num)
    ps = copy.copy(s)
    ps.df = out
    mu, n = waiver.updated_rates(ps, g)                     # production's blending, the prior as the projection
    out[M.STATK] = mu
    out["fgm"] = out["fga"] * (out["fgx"] / out["fga"].clip(lower=0.1) + M.LG_FG)
    out["ftm"] = out["fta"] * (out["ftx"] / out["fta"].clip(lower=0.1) + M.LG_FT)
    out["games_to_date"] = n
    out["mpg"], out["c_size"] = mpgs, sizes
    return out


def add_missing(s, lg, g, info=None):
    """U1 (DECISIONS.md 2026-11-09): append a row to s.df for each rostered player with no row, with u1_lines' per-game
    line. The new rows sit after every table player in mkt (so static_value's pool is unchanged) and get neutral
    belief-layer entries (no preseason market information)."""
    df = s.df
    miss = missing_ids(df, lg)
    if not miss or g is None or not len(g):
        return
    info = player_info([i for i, _ in miss], s.t) if info is None else info
    miss = [(pid, name) for pid, name in miss if pid in info]
    lines = u1_lines(s, g, [pid for pid, _ in miss]) if miss else None
    if lines is None:
        return
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]
    rec = pd.read_csv(M.DATA / "team_records.csv")
    win = rec[rec.season == s.t - 1].set_index("pro_team_id")["win_pct"]
    wp_po = df.drop_duplicates("wp_prev").sort_values("wp_prev")[["wp_prev", "po_mult"]].to_numpy(float)
    abbrev = pd.read_csv(M.DATA / "teams.csv").set_index("pro_team_id")["abbrev"]
    pro = {int(k): int(v) for k, v in (lg.get("pro_team") or {}).items() if v is not None}
    rows = []
    for k, ((pid, name), line) in enumerate(zip(miss, lines.itertuples(index=False)), start=1):
        team = int(pro.get(pid, info[pid]["pro_team_id"]) or 0)
        wp = float(win.get(team, 0.5))
        row = {c: getattr(line, c) for c in num}
        row.update(id=pid, name=name, pro_team_id=team, pos=info[pid]["pos"], elig=info[pid]["elig"],
                   injury=info[pid]["injury"], team=abbrev.get(team, "FA"), espn_min=0.0 if pd.isna(line.mpg) else float(line.mpg), wp_prev=wp,
                   po_mult=float(np.interp(wp, wp_po[:, 0], wp_po[:, 1])), mkt=df["mkt"].max() + k,
                   adp=df["adp"].max() + k, espn_rank=df["espn_rank"].max() + k, u1=True)
        if "belief_mult" in df:
            row["belief_mult"] = 1.0
        rows.append(row)
    new = pd.DataFrame(rows, columns=df.columns)
    new = new.astype({**{c: df[c].dtype for c in df.columns if c not in num}, "id": df["id"].dtype,
                      "pro_team_id": df["pro_team_id"].dtype})
    s.df = pd.concat([df, new], ignore_index=True)
    for c in ("games_matrix", "team_idx"):                   # cached per-player arrays: rebuilt for the new rows
        s.__dict__.pop(c, None)
    b = getattr(s, "belief", None)
    if b is not None:
        k = len(new)
        b = dict(b)
        b["Dm"] = np.concatenate([np.asarray(b["Dm"]), np.zeros((np.asarray(b["Dm"]).shape[0], k))], axis=1)
        for key, fill in (("A", 1.0), ("mbar", 1.0), ("gshift", 0.0), ("m_sd", 0.0), ("g_sd", 0.0)):
            b[key] = np.concatenate([np.asarray(b[key], float), np.full(k, fill)])
        s.belief = b


def rosters(season, lg, n=M.ROSTER):
    """Active (non-IR) rosters [12, n] of model indices by draft slot (-1 = empty or unmodeled)."""
    idx = {int(i): k for k, i in enumerate(season.df["id"])}
    teams = {t["id"]: t for t in lg["teams"]}
    rost = np.full((12, n), -1, int)
    unmodeled, ir = [], {}
    for s, tid in enumerate(lg["order"]):
        active = [e for e in teams[tid]["roster"] if e[2] != IR_SLOT]
        ir[tid] = [e for e in teams[tid]["roster"] if e[2] == IR_SLOT]
        m = [idx[e[0]] for e in active if e[0] in idx][:n]
        unmodeled += [e[1] for e in active if e[0] not in idx]
        rost[s, : len(m)] = m
    return rost, list(lg["order"]), [teams[t]["name"] for t in lg["order"]], unmodeled, ir


# ESPN matchup periods -> model calendar weeks (Mon-Sun from the season start), read off the league scoreboard
# on 2026-10-19: matchups 1-17 are single weeks from Oct 20-25; matchup 18 is the All-Star double week Feb 15-28;
# matchup 19 is the final regular-season week; matchups 20-22 are the three playoff rounds (Mar 8-28).
PERIOD_WEEKS = {**{p: [p - 1] for p in range(1, 18)}, 18: [17, 18], 19: [19], 20: [20], 21: [21], 22: [22]}


# The NBA adds each team's last 2 games (NBA Cup knockout or replacement games, Dec 9-15) after the Cup group
# stage; until ESPN lists them, a team's unscheduled games are placed in the week of Dec 7-13 (model week 7).
N_GAMES, TBD_WEEK = 82, 7


def week_games(season):
    """Team x week scheduled games, with not-yet-scheduled games placed in TBD_WEEK."""
    wg = season.wg.copy()
    if TBD_WEEK in wg:
        wg[TBD_WEEK] = wg[TBD_WEEK] + (N_GAMES - wg.sum(axis=1)).clip(lower=0)
    return wg


def games_by_period(season, periods):
    """Scheduled games per player for each listed matchup period, then the three playoff weeks: [P, n + 3]."""
    team = season.df["pro_team_id"]
    wg = week_games(season)
    cols = [sum(team.map(wg[w] if w in wg else 0).fillna(0).to_numpy() for w in PERIOD_WEEKS[p])
            for p in periods]
    return np.column_stack(cols + [season.games_matrix[:, 1:]]).astype(float)


def state(lg, tids, n_reg=19):
    """Remaining regular-season schedule as slot pairs [weeks, 6, 2] and standings points so far [12] (ESPN's record,
    which in this league's format, H2H Most Categories, is the matchup record: wins + ties / 2)."""
    slot = {t: s for s, t in enumerate(tids)}
    done = set(lg.get("completed_weeks", []))
    sched = sorted(m for m in lg["schedule"] if m[0] <= n_reg)
    weeks = sorted({m[0] for m in sched if m[0] not in done})
    pairs = [[[slot[h], slot[a]] for w, h, a in sched if w == wk] for wk in weeks]
    teams = {t["id"]: t for t in lg["teams"]}
    rec = {t: teams[t].get("record") or lg.get("records", {}).get(str(t)) or [0, 0, 0] for t in tids}
    tot0 = np.array([rec[t][0] + 0.5 * rec[t][2] for t in tids], float)
    return pairs, tot0, weeks, sched


def head_to_head(lg, tids, n_reg=19):
    """Finished regular-season weeks between each pair of teams [2, 12, 12]: points of i against j (ties half) and
    meetings (for the head-to-head seeding tiebreak, league.py)."""
    slot = {t: s for s, t in enumerate(tids)}
    out = np.zeros((2, len(tids), len(tids)))
    for wk, h, a, winner in (r[:4] for r in lg.get("results", [])):
        if wk > n_reg or winner not in ("HOME", "AWAY", "TIE"):
            continue
        x, y = slot[h], slot[a]
        ph = {"HOME": 1.0, "AWAY": 0.0, "TIE": 0.5}[winner]
        out[0, x, y] += ph
        out[0, y, x] += 1 - ph
        out[1, x, y] += 1
        out[1, y, x] += 1
    return out


# ---------------------------------------------------------------- availability (DECISIONS.md A1)
AVAIL = json.loads((M.DATA / "availability.json").read_text()) if (M.DATA / "availability.json").exists() else None
OUT_STATUSES = ("OUT", "INJURY_RESERVE", "SUSPENSION")
START_M = 4                     # an OUT/IR player with no in-season absence yet: typical start of a long absence
ACTIVE_MIN = 20                 # S2: an ESPN-ACTIVE player projected for >= 20 minutes has no missed run
N_IR = 2


_STATUSES = _TEAMS = None


def player_feed():
    """ESPN's public player feed (top 700 by draft rank): injury status and current NBA team (0 = none) by player id,
    cached on disk for STATUS_TTL."""
    def fetch_all():
        try:
            pl = fetch.flatten(fetch.fetch_players(M.LIVE_SEASON, limit=700), M.LIVE_SEASON)
            return {"status": {int(i): str(s) for i, s in zip(pl["id"], pl["injury"].fillna(""))},
                    "team": {int(i): int(t) for i, t in zip(pl["id"], pl["pro_team_id"]) if pd.notna(t)}}
        except Exception:
            return {"status": {}, "team": {}}
    return disk_cached("player_feed", STATUS_TTL, fetch_all)


def all_statuses():
    """ESPN injury status for every player (public player feed), fetched once per run."""
    global _STATUSES
    if _STATUSES is None:
        _STATUSES = player_feed()["status"]
    return _STATUSES


def all_teams():
    """Current NBA team for every player in the public player feed, fetched once per run (DECISIONS.md T1)."""
    global _TEAMS
    if _TEAMS is None:
        _TEAMS = player_feed()["team"]
    return _TEAMS


def current_teams():
    """Each player's NBA team now: the player feed, with the league feed's rostered players on top (DECISIONS.md T1)."""
    teams = dict(all_teams())
    try:
        teams.update({int(k): int(v) for k, v in load_league().get("pro_team", {}).items() if v is not None})
    except Exception:
        pass
    return teams


def participation(season, g, today=None):
    """Per player: team games so far c, games played n, current run of missed team games m.
    Handles mid-season NBA trades by evaluating pre-trade games against the player's prior team schedule."""
    sched = pd.read_csv(M.DATA / "schedule_2027.csv", parse_dates=["date"])
    today = game_day() if today is None else today
    past = sched[sched.date < today]
    team_past = {int(t): np.sort(s.unique()) for t, s in past.groupby("pro_team_id")["scoring_period"]}
    sched_sets = {t: set(arr.tolist()) for t, arr in team_past.items()}
    played = g.groupby("id")["scoring_period"].apply(set) if len(g) else pd.Series(dtype=object)
    df = season.df
    c, n, m = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df), int)
    for i, (pid, tm) in enumerate(zip(df["id"], df["pro_team_id"])):
        tp = team_past.get(int(tm), np.array([], dtype=int))
        pl = played.get(pid, set())
        if len(pl) and len(tp) and not pl.issubset(sched_sets.get(int(tm), set())):
            days = sorted(pl)
            k = waiver.first_post_trade(days, sched_sets)
            if k > 0:
                cut = days[k]
                pre_days = set(days[:k])
                old_tm = max(sched_sets, key=lambda t: len(pre_days & sched_sets[t]))
                tp_old = team_past[old_tm]
                tp = np.concatenate([tp_old[tp_old < cut], tp[tp >= cut]])
        seq = np.array([p in pl for p in tp], bool)
        c[i], n[i] = len(seq), seq.sum()
        run = 0
        for x in seq[::-1]:
            if x:
                break
            run += 1
        m[i] = run
    return c, n, m


def rest_nights(season, g, status, today=None):
    """Per player: a rest night on a back-to-back (DECISIONS.md S3). Listed OUT with espn_min >= ACTIVE_MIN, his NBA
    team played yesterday and plays today, and he played (minutes > 0) in yesterday's game."""
    df = season.df
    sched = pd.read_csv(M.DATA / "schedule_2027.csv", parse_dates=["date"])
    today = game_day() if today is None else today
    yday = dict(zip(*sched.loc[sched.date == today - pd.Timedelta(days=1), ["pro_team_id", "scoring_period"]].values.T))
    playing = set(sched.loc[sched.date == today, "pro_team_id"])
    played = set() if g is None or not len(g) else set(zip(g.loc[g["min"] > 0, "id"], g.loc[g["min"] > 0, "scoring_period"]))
    return np.array([status.get(i, "") == "OUT" and mins >= ACTIVE_MIN and tm in playing and tm in yday
                     and (pid, yday[tm]) in played
                     for i, (pid, tm, mins) in enumerate(zip(df["id"], df["pro_team_id"], df["espn_min"]))], bool)


def tip_times(day):
    """Scheduled tip (UTC) of each NBA team's game on `day`: {pro_team_id: Timestamp}, from ESPN's scoreboard. A past
    day's tips don't change, so it is cached on disk; {} if the feed fails (fetched again next time)."""
    def get():
        try:
            r = requests.get(SCOREBOARD, params={"dates": day.strftime("%Y%m%d")}, headers=WEB_HEADERS, timeout=20)
            r.raise_for_status()
            out = {}
            for e in r.json().get("events", []):
                tip = pd.Timestamp(e["date"])
                if tip.tz_convert("US/Eastern").strftime("%Y-%m-%d") == day.strftime("%Y-%m-%d"):
                    out.update({int(t["team"]["id"]): tip for t in e["competitions"][0]["competitors"]})
            return out
        except Exception:
            return {}
    return disk_cached(f"tips_{day:%Y%m%d}", 30 * 86400, get, valid=bool)


def rest_carry(season, g, status, today=None, log=None):
    """Per player: a gap day after a rest night (DECISIONS.md S3b). His NBA team has no game today and its last game
    day was a rest night for him: espn_min >= ACTIVE_MIN, his team played the day before and he played in that game,
    he did not play on the rest night, and his ESPN status at that game's scheduled tip (the last status_log.csv row
    before it) was OUT. While ESPN still lists him OUT or DAY_TO_DAY he keeps S3's treatment (no missed run) until
    his team's next game day; from then on the normal status logic applies. No tip time (feed down): no carry."""
    df = season.df
    out = np.zeros(len(df), bool)
    log = M.DATA / "status_log.csv" if log is None else log
    if g is None or not len(g) or not log.exists():
        return out
    sched = pd.read_csv(M.DATA / "schedule_2027.csv", parse_dates=["date"])
    today = game_day() if today is None else today
    period = {(int(t), d): int(p) for t, p, d in zip(sched["pro_team_id"], sched["scoring_period"], sched["date"])}
    playing = set(sched.loc[sched.date == today, "pro_team_id"])
    last = sched[sched.date < today].groupby("pro_team_id")["date"].max()
    played = set(zip(g.loc[g["min"] > 0, "id"], g.loc[g["min"] > 0, "scoring_period"]))
    st_log, tips = None, {}
    for i, (pid, tm, mins) in enumerate(zip(df["id"], df["pro_team_id"], df["espn_min"])):
        if status.get(i, "") not in ("OUT", "DAY_TO_DAY") or mins < ACTIVE_MIN or tm in playing or tm not in last.index:
            continue
        day = last[tm]
        p_rest, p_prev = period.get((int(tm), day)), period.get((int(tm), day - pd.Timedelta(days=1)))
        if p_prev is None or (pid, p_prev) not in played or (pid, p_rest) in played:
            continue
        if day not in tips:
            tips[day] = tip_times(day)
        tip = tips[day].get(int(tm))
        if tip is None:
            continue
        if st_log is None:
            st_log = pd.read_csv(log, dtype={"player_id": int, "status": str})
            st_log["time_utc"] = pd.to_datetime(st_log["time_utc"], utc=True)
            st_log = st_log.sort_values("time_utc", kind="stable")
        x = st_log[(st_log["player_id"] == int(pid)) & (st_log["time_utc"] <= tip)]
        out[i] = len(x) > 0 and x["status"].iloc[-1] == "OUT"
    return out


def latest_return_dates(path=None, live=True):
    """Expected return dates per player_id: {player_id: (status, Timestamp)}.
    Prefers live ESPN injury_returns (cached on disk for STATUS_TTL) and falls back to data/return_log.csv."""
    out = {}
    if live and path is None:
        def _get_live():
            try:
                import live_server as S
                raw = S.injury_returns()
                return {int(pid): (st, rd) for pid, (st, rd) in raw.items() if rd}
            except Exception:
                return {}
        got = disk_cached("injury_returns", STATUS_TTL, _get_live, valid=bool)
        for pid, (st, rd) in (got or {}).items():
            try:
                out[int(pid)] = (st, pd.Timestamp(rd).normalize())
            except Exception:
                pass
        if out:
            return out
    p = M.DATA / "return_log.csv" if path is None else path
    if not p.exists():
        return out
    try:
        df = pd.read_csv(p, dtype={"player_id": int, "status": str, "return_date": str})
    except Exception:
        return out
    if df.empty:
        return out
    last = df.drop_duplicates("player_id", keep="last")
    for pid, st, rd in zip(last["player_id"], last["status"].fillna(""), last["return_date"].fillna("")):
        if st in (*OUT_STATUSES, "DAY_TO_DAY") and rd:
            try:
                out[int(pid)] = (st, pd.Timestamp(rd).normalize())
            except Exception:
                pass
    return out


def availability(season, g, status, periods, G, today=None, returns=None):
    """Blended games-played share (df avail) and per-period availability multipliers A [P, n + 3].

    status: ESPN injury status by player index. A player out (current run >= 2, or listed OUT / on IR) gets
    P(back) at each remaining team game from the absence-length survival curve (conditioned on ESPN expected return
    date when available and in the future); others get A = 1. A player listed ACTIVE with espn_min >= ACTIVE_MIN (or
    season mpg >= ACTIVE_MIN, excluding chronic healthy DNP-CDs) is off the injury report, so his missed run is 0
    (DECISIONS.md S2). So is a player OUT on a rest night (S3) or its gap day (S3b)."""
    df = season.df
    K = AVAIL["K_gp"]
    S = np.asarray(AVAIL["survival"])
    today = game_day() if today is None else today
    c, n, m = participation(season, g, today=today)
    mpg = g.groupby("id")["min"].mean() if (g is not None and len(g)) else pd.Series(dtype=float)
    cur_mpg = df["id"].map(mpg).fillna(0.0).to_numpy(float)
    out_now = np.array([status.get(i, "") in OUT_STATUSES for i in range(len(df))])
    dtd_now = np.array([status.get(i, "") == "DAY_TO_DAY" for i in range(len(df))])
    is_active = np.array([status.get(i, "") == "ACTIVE" for i in range(len(df))])
    dnp_cd = is_active & (m >= 4) & (cur_mpg < 15.0) & (n > 0)
    active = is_active & ((df["espn_min"].to_numpy() >= ACTIVE_MIN) | (cur_mpg >= ACTIVE_MIN)) & ~dnp_cd
    rest = rest_nights(season, g, status, today=today)
    carry = rest_carry(season, g, status, today=today)
    ret_map = latest_return_dates(live=bool("pro_team_id" in df and len(df) > 20)) if returns is None else returns
    # Imminent DAY_TO_DAY return (expected back within 3 days) should not be treated as an indefinite long absence
    dtd_imminent = np.zeros(len(df), bool)
    if ret_map and "id" in df:
        for i in np.where(dtd_now)[0]:
            pid = int(df["id"].iloc[i])
            if pid in ret_map:
                rd = ret_map[pid][1] if isinstance(ret_map[pid], tuple) else ret_map[pid]
                if rd <= today + pd.Timedelta(days=3):
                    dtd_imminent[i] = True
    m_eff = np.where(rest | carry | active, 0, np.where(dtd_imminent, np.minimum(m, 1), np.where(out_now, np.maximum(m, START_M), m)))
    absent = m_eff >= AVAIL["absent_m"]
    c0 = np.where(absent, c - np.minimum(m, c), c)          # data before the current absence
    n0 = n                                                   # games played all fall before the absence
    share = (K * df["avail"].to_numpy() + n0) / (K + c0)
    sched_rem = None
    if ret_map and (M.DATA / "schedule_2027.csv").exists():
        sch = pd.read_csv(M.DATA / "schedule_2027.csv", parse_dates=["date"])
        sched_rem = sch[sch.date >= today].groupby("pro_team_id")["date"].apply(lambda x: np.sort(x.to_numpy()))
    A = np.ones_like(G)
    cum = np.cumsum(G, axis=1)                               # team games through each remaining period
    for i in np.where(absent)[0]:
        if G[i].sum() == 0:
            continue
        start = np.r_[0, cum[i, :-1]]
        g_out = 0
        if out_now[i] and "id" in df and "pro_team_id" in df and sched_rem is not None:
            pid, tm = int(df["id"].iloc[i]), int(df["pro_team_id"].iloc[i])
            if pid in ret_map and tm in sched_rem.index:
                val_ret = ret_map[pid]
                rd = val_ret[1] if isinstance(val_ret, tuple) else val_ret
                if rd > today:
                    g_out = int((sched_rem[tm] < np.datetime64(rd)).sum())
        mm = min(int(m_eff[i]), len(S) - 1)
        for k in range(G.shape[1]):
            if G[i, k] <= 0:
                continue
            j = np.arange(int(round(start[k])) + 1, int(round(start[k] + G[i, k])) + 1)
            if g_out > 0:
                after = np.maximum(j - g_out, 0)
                p_play = np.where(j <= g_out, 0.0, 1.0 - S[np.minimum(1 + after, len(S) - 1)] / max(S[1], 1e-12))
                A[i, k] = float(np.mean(p_play)) if len(j) else 1.0
            else:
                idx = np.minimum(mm + j, len(S) - 1)
                p_out = S[idx] / S[mm] if S[mm] > 0 else np.ones(len(j))
                A[i, k] = float(np.mean(1 - p_out)) if len(j) else 1.0
    return share, A, {"c": c, "n": n, "m": m_eff, "absent": absent, "rest": rest, "rest_carry": carry, "status": status}


def build(season, lg, g, today=None, returns=None):
    """Everything the in-season simulations need from the league snapshot and game logs."""
    rost, tids, names, unmodeled, ir = rosters(season, lg)
    pairs, tot0, weeks_left, sched = state(lg, tids)
    G = games_by_period(season, weeks_left)
    idx = {int(i): k for k, i in enumerate(season.df["id"])}
    status = {idx[pid]: st for pid, st in all_statuses().items() if pid in idx}       # free agents too
    status.update({idx[e[0]]: e[3] for t in lg["teams"] for e in t["roster"] if e[0] in idx})
    share, A, info = availability(season, g, status, weeks_left, G, today=today, returns=returns)
    season.df["avail"] = np.clip(share, 0, 1)
    if "gp" in season.df:
        season.df["gp"] = season.df["avail"] * N_GAMES
    irs = np.full((12, N_IR), -2, int)
    val, _ = M.static_value(season.df)
    ros_a = np.where(G.sum(axis=1) > 0, (G * A).sum(axis=1) / np.maximum(G.sum(axis=1), 1e-9), 1.0)
    val_eff = val * ros_a
    for s, tid in enumerate(tids):
        ir_idx = [idx[e[0]] for e in ir.get(tid, []) if e[0] in idx][:N_IR]
        irs[s, : len(ir_idx)] = ir_idx
    Geff = displaced_games(G, A, rost, irs, val_eff)
    return {"rost": rost, "ir": irs, "ir_dict": ir, "tids": tids, "names": names, "unmodeled": unmodeled, "pairs": pairs,
            "tot0": tot0, "h2h0": head_to_head(lg, tids), "weeks_left": weeks_left, "sched": sched, "G": G, "Geff": Geff,
            "A": A, "info": info, "val_eff": val_eff}


def displaced_games(G, A, rost, irs, val):
    """Games x availability [P, periods] for these rosters: as a team's IR players return, each takes the games of one
    of its weakest active players (by availability-adjusted value). IR players are sorted by descending mean return
    availability so higher-probability returners displace the weakest active slots first; open active slots (-1)
    absorb returners without displacing active players, and weak IR players don't displace stronger active players."""
    Geff = G * A
    for s in range(len(rost)):
        open_slots = int((rost[s] == -1).sum())
        weakest = sorted((p for p in rost[s] if p >= 0), key=lambda p: val[p])
        ir_list = sorted((p for p in irs[s] if p >= 0), key=lambda p: -float(np.mean(A[p])))
        # Open active slots absorb the highest-availability returning IR players first
        q = 0
        for p_ir in ir_list[open_slots:]:
            while q < len(weakest) and val[p_ir] < val[weakest[q]]:
                break
            if q < len(weakest) and val[p_ir] >= val[weakest[q]]:
                Geff[weakest[q]] *= 1 - A[p_ir]
                q += 1
    return Geff


def full(rost, irs):
    """Active roster plus IR slots: [12, 13 + N_IR] (-1 empty active slot, -2 empty IR slot)."""
    return np.concatenate([rost, irs], axis=1)
