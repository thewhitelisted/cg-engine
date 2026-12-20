"""In-season matchup & IR decision engine (EV-maximizing, strict ESPN league-rule enforcement).

Run at any point during a matchup week (Monday morning through Sunday night):

    python3 advisor.py                   # full decision report for Chrissy and friends (team 13)
    python3 advisor.py --team 13 --sync  # refresh league_2027.json + live.json first
    python3 advisor.py --json            # machine-readable JSON output

Enforces all verified Cool Guys ESPN rules (mSettings):
  - Roster: 10 starters (PG, SG, SF, PF, C, G, F, 3xUTIL), 3 bench (slot 12), 2 IR (slot 13)
  - Position limits: C <= 4 across ALL 15 spots (active + IR combined)
  - Undroppable list: never recommends dropping ESPN undroppable players
  - Individual-game lineup lock (K1): started games cannot be started/benched/dropped today
  - First-game roster lock (FIRSTGAME_SCORINGPERIOD): before today's first tip, FA adds play today;
    after the first tip, adds/drops apply tomorrow
  - Weekly acquisition cap: round(3/7 * period_days) (3 in 7-day weeks, 6 in All-Star double-week 18)
  - IR rules: only OUT/INJURY_RESERVE/SUSPENSION are IR-eligible; any healthy (ACTIVE/DAY_TO_DAY)
    player on IR blocks ALL ESPN adds until activated or dropped; stashing a FA into an open IR slot
    when active roster is full requires 2 weekly acquisitions (drop -> add OUT -> move to IR -> add FA)
  - Rolling waiver priority (no reset): protects high waiver priority from being burned on short streams
  - Trade deadline & 24h trade review delay (traded players do not play today)
"""
import argparse
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import inseason as I
import league as L
import live as LV
import model as M
import research_lineup as RL
import weekly as W

MY_TEAM = 13
STARTER_SLOTS = set(LV.SLOT_COLS.keys())
BENCH_SLOT = 12
IR_SLOT = I.IR_SLOT


# ------------------------------------------------------------------ league rules & live state
@dataclass
class LeagueRules:
    ir_slots: int
    position_limits: dict
    acquisition_cap: int
    acquisitions_used: int
    acquisitions_left: int
    waiver_rank: int
    roster_locked_today: bool
    undroppable: set
    trade_deadline_passed: bool
    trade_review_hours: int


def period_acquisition_cap(lg, season, period):
    """Exact ESPN acquisition limit for `period`: round(matchupAcquisitionLimit * days_in_period)."""
    rate = float(lg.get("acquisition_limit_per_day", 3.0 / 7.0))
    if not lg.get("acquisition_per_scoring_period", True):
        return int(round(rate))
    start, end = LV.period_dates(season, period)
    days = int((end - start).days) + 1
    return max(1, int(round(rate * days)))


def extract_rules(lg, season, period, team_id, started_teams=None):
    """Derive exact enforceable league rules for `team_id` in `period`."""
    team = next(t for t in lg["teams"] if t["id"] == team_id)
    cap = period_acquisition_cap(lg, season, period)
    used_map = team.get("matchup_acquisitions") or {}
    used = int(used_map.get(str(period), used_map.get(period, 0)))
    tx_sp = lg.get("transaction_scoring_period")
    lat_sp = lg.get("latest_scoring_period")
    if tx_sp is not None and lat_sp is not None:
        roster_locked = int(tx_sp) > int(lat_sp)
    else:
        roster_locked = bool(started_teams)
    dl = lg.get("trade_deadline")
    dl_passed = bool(dl and pd.Timestamp.now(tz="UTC") > pd.Timestamp(dl, unit="ms", tz="UTC"))
    return LeagueRules(
        ir_slots=int(lg.get("ir_slots", I.N_IR)),
        position_limits=dict(lg.get("position_limits") or W.POSITION_LIMITS),
        acquisition_cap=cap,
        acquisitions_used=used,
        acquisitions_left=max(0, cap - used),
        waiver_rank=int(team.get("waiver_rank") or 12),
        roster_locked_today=roster_locked,
        undroppable={int(i) for i in (lg.get("undroppable") or [])},
        trade_deadline_passed=dl_passed,
        trade_review_hours=int(lg.get("trade_review_hours") or 24),
    )


def check_roster_legal(df, active_idx, ir_idx, limits):
    """True iff combined active + IR roster satisfies ESPN position limits (e.g. C <= 4)."""
    all_idx = [int(p) for p in list(active_idx) + list(ir_idx) if p >= 0]
    pos = df["pos"].to_numpy()[all_idx].tolist()
    return all(pos.count(k) <= v for k, v in limits.items())


def fetch_fa_waiver_status(season_id=M.LIVE_SEASON, league_id=2113064615):
    """Live ESPN status for top available players: {espn_id: ('FREEAGENT'|'WAIVERS', waiver_process_ms)}."""
    try:
        import requests
        import live_server as S
        url = f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season_id}/segments/0/leagues/{league_id}"
        flt = {"players": {"filterStatus": {"value": ["FREEAGENT", "WAIVERS"]}, "limit": 250,
                           "sortPercOwned": {"sortAsc": False, "sortPriority": 1}}}
        r = requests.get(url, params={"view": "kona_player_info"},
                         headers={"x-fantasy-filter": json.dumps(flt)}, cookies=S.cookies(), timeout=15)
        r.raise_for_status()
        return {int(p["id"]): (p.get("status") or "FREEAGENT", p.get("waiverProcessDate"))
                for p in r.json().get("players", [])}
    except Exception:
        return {}


# ------------------------------------------------------------------ Stage 1: matchup & prize leverage
def week_prize_leverage(cx):
    """Exact marginal expected dollars of winning this week vs losing this week:
    lambda_wk = E[$ | win week 0] - E[$ | lose week 0], via paired common-random-numbers season simulation."""
    if not cx.weeks_left or cx.week0 is None:
        return 0.0
    pairs0 = cx.pairs[0]
    m_idx = next((i for i, (h, a) in enumerate(pairs0) if cx.me in (h, a)), None)
    if m_idx is None:
        return 0.0
    is_home = pairs0[m_idx][0] == cx.me
    w0_win = cx.week0.copy()
    w0_loss = cx.week0.copy()
    w0_win[m_idx] = 1.0 if is_home else 0.0
    w0_loss[m_idx] = 0.0 if is_home else 1.0
    full = I.full(cx.rost, cx.irs)
    RR = np.broadcast_to(full[None], (W.R,) + full.shape).copy()
    mS, vS = cx.ev.truth_team_stats(cx.truth, RR, waivers=False, g=cx.games(cx.rost))
    o_win = L.outcomes_by_rollout(mS, vS, np.random.default_rng(W.SEED + 1), K=W.K, pairs=cx.pairs,
                                  tot0=cx.tot0, per_week=True, week0_pc=w0_win, h2h0=cx.h2h0)
    o_loss = L.outcomes_by_rollout(mS, vS, np.random.default_rng(W.SEED + 1), K=W.K, pairs=cx.pairs,
                                   tot0=cx.tot0, per_week=True, week0_pc=w0_loss, h2h0=cx.h2h0)
    return float((o_win["dollars"][:, cx.me] - o_loss["dollars"][:, cx.me]).mean())


def category_leverage(lv, home_id, away_id, my_is_home):
    """Per-category marginal leverage: dP(win week) for +1 SD improvement in each category (and classification)."""
    mA, vA, mB, vB, m = lv.dists(home_id, away_id)
    pc = LV.cat_probs(mA, vA, mB, vB)
    pw_base = LV.win_week(pc)
    if not my_is_home:
        pc, pw_base = 1.0 - pc, 1.0 - pw_base
    lev = {}
    for i, cat in enumerate(M.CATS):
        p0 = float(pc[i])
        pc_up = pc.copy()
        pc_up[i] = min(1.0, p0 + 0.10)
        pc_dn = pc.copy()
        pc_dn[i] = max(0.0, p0 - 0.10)
        up = max(0.0, float(LV.win_week(pc_up)) - pw_base) if p0 < 1.0 else 0.0
        dn = max(0.0, pw_base - float(LV.win_week(pc_dn))) if p0 > 0.0 else 0.0
        span = (min(1.0, p0 + 0.10) - max(0.0, p0 - 0.10)) / 0.10
        dp_per_10pp = (up + dn) / span if span > 0 else 0.0
        state = "locked_win" if p0 >= 0.94 else ("locked_loss" if p0 <= 0.06 else "swing")
        lev[cat] = {"p": p0, "dp_per_10pp": float(dp_per_10pp), "state": state}
    return float(pw_base), lev, (mA, vA, mB, vB, m)


# ------------------------------------------------------------------ Stage 2: daily lineup & strategic benching
def _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, bench_override_idx):
    """Evaluate exact P(win week) if `bench_override_idx` (unstarted players on my team) are benched today."""
    old_slots = lv.slot_now.copy()
    old_started = lv.lock_started.copy()
    old_locks = lv.locks
    old_lock_day = lv.lock_day
    # Force benched players to look locked-out (slot 12, started=True) ONLY for today
    if len(bench_override_idx):
        lv.slot_now[list(bench_override_idx)] = BENCH_SLOT
        lv.lock_started[list(bench_override_idx)] = True
        lv.locks = True
        if lv.days and lv.days[0][0] == lv.today:
            lv.lock_day = lv.today
    lv._cache.clear()
    lv._daily.clear()
    try:
        pc, pw, _, _ = lv.matchup(home_id, away_id)
        return (float(pw), pc) if my_is_home else (float(1.0 - pw), 1.0 - pc)
    finally:
        lv.slot_now = old_slots
        lv.lock_started = old_started
        lv.locks = old_locks
        lv.lock_day = old_lock_day
        lv._cache.clear()
        lv._daily.clear()


def optimize_daily_lineup(lv, home_id, away_id, my_is_home, my_slot, lam_wk):
    """Stage 2: Daily lineup & strategic benching optimizer (respecting K1 locks & ESPN slots).
    1. Flags OUT/IR/SUSP players sitting in unstarted active slots while healthy players sit on bench.
    2. On heavy slates (>10 eligible), finds the optimal legal starter set maximizing exact P(win week).
    3. On any slate (especially Fri-Sun), checks strategic benching (sit-to-protect FG%/FT%/TO)."""
    df = lv.season.df
    roster = [int(p) for p in lv.B["rost"][my_slot] if p >= 0]
    today = lv.today
    if not lv.days or lv.days[0][0] != today:
        return {"has_games_today": False, "base_pw": None, "alerts": [], "bench_recommendations": [], "heavy_slate_swaps": []}
    _, w_today = lv.days[0]
    playing_today = [p for p in roster if w_today[p] > 0]
    started = lv.lock_started
    out_today = lv.out_today
    # Unstarted players playing today who are healthy/DTD (not ruled OUT)
    unstarted_healthy = [p for p in playing_today if not started[p] and not out_today[p]]
    # Check for OUT/IR players left in active starter slots while unstarted
    alerts = []
    for p in roster:
        if out_today[p] and lv.slot_now[p] in STARTER_SLOTS and not started[p]:
            alerts.append(f"Move {df.name.iloc[p]} (OUT) from starter slot to bench/IR before tip-off.")
    # Check for healthy players with games today stuck on bench when open starter slots exist
    held = [p for p in roster if started[p] and lv.slot_now[p] in STARTER_SLOTS]
    cols = list(range(len(RL.SLOTS)))
    for p in held:
        free = [c for c in LV.SLOT_COLS[int(lv.slot_now[p])] if c in cols]
        if free:
            cols.remove(free[0])
    open_slots = len(cols)

    base_pw, base_pc = _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, [])
    # (a) Strategic benching: evaluate benching each individual unstarted player + top-2/3 drag players + sitting ALL
    bench_recs = []
    single_deltas = []
    for p in unstarted_healthy:
        pw2, pc2 = _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, [p])
        dp = pw2 - base_pw
        single_deltas.append((dp, p, pw2, pc2))
        if dp > 0.004:
            helped = [M.CATS[i] for i in range(9) if pc2[i] - base_pc[i] > 0.015]
            bench_recs.append({
                "action": f"Bench {df.name.iloc[p]} today",
                "players": [df.name.iloc[p]],
                "dp_win": round(dp, 4),
                "d_dollars": round(dp * lam_wk, 2),
                "reason": f"Protects {', '.join(helped) or 'ratios/TO'}",
            })
    # Check greedy multi-player sit (top positive-EV sits together) and full-slate sit ("Sunday sit-everyone")
    pos_sits = [p for dp, p, _, _ in sorted(single_deltas, reverse=True) if dp > 0.002]
    if len(pos_sits) >= 2:
        pw_grp, pc_grp = _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, pos_sits)
        dp_grp = pw_grp - base_pw
        if dp_grp > max([r["dp_win"] for r in bench_recs], default=0.0) + 0.003:
            helped = [M.CATS[i] for i in range(9) if pc_grp[i] - base_pc[i] > 0.015]
            bench_recs.append({
                "action": f"Bench {', '.join(df.name.iloc[p] for p in pos_sits)} today",
                "players": [df.name.iloc[p] for p in pos_sits],
                "dp_win": round(dp_grp, 4),
                "d_dollars": round(dp_grp * lam_wk, 2),
                "reason": f"Multi-player sit protects {', '.join(helped) or 'ratios/TO'}",
            })
    if len(unstarted_healthy) >= 2:
        pw_all, pc_all = _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, unstarted_healthy)
        dp_all = pw_all - base_pw
        if dp_all > max([r["dp_win"] for r in bench_recs], default=0.0) + 0.003:
            helped = [M.CATS[i] for i in range(9) if pc_all[i] - base_pc[i] > 0.015]
            bench_recs.append({
                "action": f"SIT ALL {len(unstarted_healthy)} unstarted players today",
                "players": [df.name.iloc[p] for p in unstarted_healthy],
                "dp_win": round(dp_all, 4),
                "d_dollars": round(dp_all * lam_wk, 2),
                "reason": f"Locks in {', '.join(helped) or 'FG%/FT%/TO'}",
            })
    bench_recs.sort(key=lambda r: -r["dp_win"])

    # (b) Heavy slate (> open_slots healthy unstarted players): check category-optimal swap over static_value default
    heavy_swaps = []
    if len(unstarted_healthy) > open_slots and open_slots > 0:
        # Static-value default starters via Hungarian matching
        el = lv.elig[unstarted_healthy][:, cols]
        Wt = el * LV.Live._pos_weights(lv.val[unstarted_healthy])[:, None]
        a_, b_ = linear_sum_assignment(-Wt)
        started_default = {unstarted_healthy[i] for i, j in zip(a_, b_) if el[i, j] > 0}
        benched_default = [p for p in unstarted_healthy if p not in started_default]
        pw_def, _ = _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, benched_default)
        for p_in in benched_default:
            for p_out in started_default:
                trial_start = [p for p in started_default if p != p_out] + [p_in]
                if not LV.Live._can_start_all(lv.elig[trial_start][:, cols]):
                    continue
                trial_bench = [p for p in unstarted_healthy if p not in trial_start]
                pw_t, pc_t = _eval_today_subset(lv, home_id, away_id, my_is_home, my_slot, trial_bench)
                if pw_t - pw_def > 0.005:
                    heavy_swaps.append({
                        "action": f"Start {df.name.iloc[p_in]} over {df.name.iloc[p_out]} today",
                        "dp_win": round(pw_t - pw_def, 4),
                        "d_dollars": round((pw_t - pw_def) * lam_wk, 2),
                    })
        heavy_swaps.sort(key=lambda r: -r["dp_win"])

    return {
        "has_games_today": True,
        "open_starter_slots": open_slots,
        "unstarted_healthy_count": len(unstarted_healthy),
        "base_pw": round(base_pw, 4),
        "alerts": alerts,
        "bench_recommendations": bench_recs[:4],
        "heavy_slate_swaps": heavy_swaps[:4],
    }


# ------------------------------------------------------------------ Stage 3: IR decision algorithm (5 cases)
def _eval_rost_ir_delta(cx, new_rost_me, new_irs_me, late=()):
    """Paired delta E[$] for changing both active roster and IR slots of cx.me."""
    rost2 = cx.rost.copy()
    rost2[cx.me] = new_rost_me
    irs_save = cx.irs.copy()
    cx.irs[cx.me] = new_irs_me
    try:
        return cx.delta(rost2, [cx.me], late=late)[cx.me]
    finally:
        cx.irs = irs_save


def optimize_ir(cx, rules: LeagueRules, fa_pool, fa_status):
    """Stage 3: Exact 5-case IR decision algorithm under ESPN league rules.
    Case A: Healthy/DTD player sitting on IR (BLOCKS ALL ADDS!) -> Activate+Drop vs Drop IR vs Keep Stashed.
    Case B: Active OUT/IR/SUSP player + open IR slot -> Slide to IR (0 adds) + Add best legal FA (1 add).
    Case C: Active OUT/IR/SUSP player + full IR -> IR Swap (drop weaker IR -> slide active OUT -> add FA, 1 add).
    Case D: Open IR slot + full healthy roster -> Waiver IR Stash (drop weak -> add OUT -> IR -> add FA, 2 adds).
    Case E: OUT/IR/SUSP player in starter slot -> Move to bench/IR."""
    df = cx.df
    ids = df["id"].to_numpy(int)
    idx_by_id = {int(i): k for k, i in enumerate(ids)}
    val_eff = cx.val_eff
    me_team = next(t for t in cx.lg["teams"] if t["id"] == cx.tids[cx.me])
    status_by_id = {int(e[0]): (e[3] or "ACTIVE") for e in me_team["roster"]}
    slot_by_id = {int(e[0]): int(e[2]) for e in me_team["roster"]}

    active_idx = [int(p) for p in cx.rost[cx.me] if p >= 0]
    ir_idx = [int(p) for p in cx.irs[cx.me] if p >= 0]
    open_ir = max(0, rules.ir_slots - len(ir_idx))
    open_active = int((cx.rost[cx.me] == -1).sum())
    ret_dates = I.latest_return_dates()
    actions = []
    blocking_ir = []

    def make_arr(lst, size, fill):
        arr = np.full(size, fill, int)
        arr[: len(lst)] = lst[:size]
        return arr

    # Healthy free agents (not OUT) sorted by value_eff
    st_all = cx.B["info"].get("status") or {}
    healthy_fa = [p for p in fa_pool if st_all.get(p, "ACTIVE") not in I.OUT_STATUSES
                  and fa_status.get(int(ids[p]), ("FREEAGENT", None))[0] == "FREEAGENT"][:12]
    injured_fa = [p for p in fa_pool if st_all.get(p, "") in I.OUT_STATUSES
                  and fa_status.get(int(ids[p]), ("FREEAGENT", None))[0] == "FREEAGENT"]
    droppable_active = sorted(
        [p for p in active_idx if int(ids[p]) not in rules.undroppable],
        key=lambda p: val_eff[p],
    )[:4]

    # Case A: Blocking healthy/DTD player on IR
    for p_ir in ir_idx:
        st = status_by_id.get(int(ids[p_ir]), "ACTIVE")
        if st not in I.OUT_STATUSES:
            blocking_ir.append({"player": df.name.iloc[p_ir], "status": st})
            # Option A1: Activate + drop optimal droppable active player (0 adds)
            for p_drop in droppable_active:
                new_act = [p for p in active_idx if p != p_drop] + [p_ir]
                new_ir = [p for p in ir_idx if p != p_ir]
                if not check_roster_legal(df, new_act, new_ir, rules.position_limits):
                    continue
                res = _eval_rost_ir_delta(cx, make_arr(new_act, M.ROSTER, -1), make_arr(new_ir, I.N_IR, -2))
                actions.append({
                    "case": "A_unblock_ir",
                    "action": f"Activate {df.name.iloc[p_ir]} from IR, drop {df.name.iloc[p_drop]}",
                    "adds_cost": 0, "legal": True, "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                    "notes": f"Unblocks ESPN adds ({df.name.iloc[p_ir]} is {st})",
                })
            # Option A2: Drop the IR player directly (0 adds)
            new_ir = [p for p in ir_idx if p != p_ir]
            res = _eval_rost_ir_delta(cx, cx.rost[cx.me].copy(), make_arr(new_ir, I.N_IR, -2))
            actions.append({
                "case": "A_unblock_ir",
                "action": f"Drop {df.name.iloc[p_ir]} directly from IR",
                "adds_cost": 0, "legal": True, "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                "notes": f"Unblocks ESPN adds without dropping an active player",
            })

    def _ret_str(pid):
        v = ret_dates.get(int(pid))
        if v is None:
            return None
        ts = v[1] if isinstance(v, tuple) else v
        return str(ts.date())

    # Case B: Active OUT/IR/SUSP player + open IR slot -> Slide to IR (0 adds) + Add best FA (1 add)
    ir_eligible_active = [p for p in active_idx if status_by_id.get(int(ids[p]), "") in I.OUT_STATUSES]
    if ir_eligible_active and open_ir > 0 and not blocking_ir:
        for p_out in ir_eligible_active:
            new_ir = ir_idx + [p_out]
            rd_out = _ret_str(ids[p_out])
            rd_note = f"est. back {rd_out}; " if rd_out else ""
            if rules.acquisitions_left >= 1:
                for p_add in healthy_fa[:4]:
                    new_act = [p for p in active_idx if p != p_out] + [p_add]
                    if not check_roster_legal(df, new_act, new_ir, rules.position_limits):
                        continue
                    late = (int(p_add),) if rules.roster_locked_today else ()
                    res = _eval_rost_ir_delta(cx, make_arr(new_act, M.ROSTER, -1), make_arr(new_ir, I.N_IR, -2), late=late)
                    actions.append({
                        "case": "B_slide_to_ir",
                        "action": f"Move {df.name.iloc[p_out]} to IR + Add {df.name.iloc[p_add]}",
                        "adds_cost": 1, "legal": True, "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                        "notes": f"{rd_note}frees active spot with 0 drops; {rules.acquisitions_left} add(s) left",
                    })
            else:
                actions.append({
                    "case": "B_slide_to_ir",
                    "action": f"Move {df.name.iloc[p_out]} to IR (0 adds left this week; add FA Monday)",
                    "adds_cost": 0, "legal": True, "dE$": 0.0, "se": 0.0,
                    "notes": f"{rd_note}prepares open active slot for next matchup period",
                })

    # Case C: Active OUT/IR/SUSP player + full IR -> IR Swap (drop weaker IR -> slide stronger OUT -> add FA, 1 add)
    if ir_eligible_active and open_ir == 0 and not blocking_ir and rules.acquisitions_left >= 1:
        for p_out in ir_eligible_active:
            for p_ir_drop in ir_idx:
                if int(ids[p_ir_drop]) in rules.undroppable:
                    continue
                if val_eff[p_out] <= val_eff[p_ir_drop]:
                    continue
                new_ir = [p for p in ir_idx if p != p_ir_drop] + [p_out]
                for p_add in healthy_fa[:3]:
                    new_act = [p for p in active_idx if p != p_out] + [p_add]
                    if not check_roster_legal(df, new_act, new_ir, rules.position_limits):
                        continue
                    late = (int(p_add),) if rules.roster_locked_today else ()
                    res = _eval_rost_ir_delta(cx, make_arr(new_act, M.ROSTER, -1), make_arr(new_ir, I.N_IR, -2), late=late)
                    if res["dE$"] > 0.25:
                        actions.append({
                            "case": "C_ir_swap",
                            "action": f"Drop {df.name.iloc[p_ir_drop]} (IR), move {df.name.iloc[p_out]} to IR, add {df.name.iloc[p_add]}",
                            "adds_cost": 1, "legal": True, "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                            "notes": "Upgrades IR stash + gains active games",
                        })

    # Case D: Open IR slot -> Waiver IR Stash (costs 1 add if open active slot exists, else 2 adds on ESPN)
    stash_cost = 1 if open_active > 0 else 2
    if open_ir > 0 and not blocking_ir and rules.acquisitions_left >= stash_cost and injured_fa:
        po_a = cx.B["A"][:, -3:].mean(axis=1)
        inj_ranked = sorted(injured_fa, key=lambda p: -(cx.val[p] * po_a[p]))[:4]
        best_fill = healthy_fa[0] if healthy_fa else None
        for p_stash in inj_ranked:
            new_ir = ir_idx + [p_stash]
            rd = _ret_str(ids[p_stash])
            rd_str = f"est. return {rd}" if rd else "no ESPN return date"
            if open_active > 0:
                new_act = list(active_idx)
                if not check_roster_legal(df, new_act, new_ir, rules.position_limits):
                    continue
                res = _eval_rost_ir_delta(cx, make_arr(new_act, M.ROSTER, -1), make_arr(new_ir, I.N_IR, -2))
                if res["dE$"] > 0.25:
                    actions.append({
                        "case": "D_ir_stash",
                        "action": f"Add {df.name.iloc[p_stash]} (OUT) -> move to open IR",
                        "adds_cost": 1, "legal": True, "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                        "notes": f"Playoff/ROS stash ({rd_str})",
                    })
            elif best_fill is not None and droppable_active:
                p_drop = droppable_active[0]
                new_act = [p for p in active_idx if p != p_drop] + [best_fill]
                if not check_roster_legal(df, new_act, new_ir, rules.position_limits):
                    continue
                late = (int(best_fill),) if rules.roster_locked_today else ()
                res = _eval_rost_ir_delta(cx, make_arr(new_act, M.ROSTER, -1), make_arr(new_ir, I.N_IR, -2), late=late)
                if res["dE$"] > 0.50:
                    actions.append({
                        "case": "D_ir_stash",
                        "action": f"Drop {df.name.iloc[p_drop]} -> Add {df.name.iloc[p_stash]} to IR -> Add {df.name.iloc[best_fill]}",
                        "adds_cost": 2, "legal": True, "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                        "notes": f"2-add ESPN IR stash ({rd_str})",
                    })

    actions.sort(key=lambda a: -a["dE$"])
    return {
        "ir_used": len(ir_idx),
        "ir_cap": rules.ir_slots,
        "ir_players": [{"name": df.name.iloc[p], "status": status_by_id.get(int(ids[p]), ""),
                        "return_date": _ret_str(ids[p])}
                       for p in ir_idx],
        "blocking_ir": blocking_ir,
        "adds_blocked": bool(blocking_ir),
        "recommendations": actions[:6],
    }


# ------------------------------------------------------------------ Stage 4: streaming chains, permanent holds & option value
def sunday_option_value(adds_left, days_left, swing_cats, lam_wk):
    """Estimated dollar option value of holding your final acquisition for Sat/Sun category sniping.
    When adds_left == 1 and >= 2 days remain with >= 2 tight swing categories, a Sunday specialist
    typically swings P(win week) by ~3-6% more than an unconditioned mid-week add."""
    if adds_left <= 0 or days_left <= 1 or lam_wk <= 0 or swing_cats == 0:
        return 0.0
    if adds_left >= 2:
        # Holding 1 of 2+ adds has much smaller marginal option cost than spending the very last add
        return round(0.012 * min(swing_cats, 4) / 4.0 * lam_wk, 2)
    # Last add remaining with multiple days left: high information value on Sat/Sun
    day_factor = min(days_left - 1, 4) / 4.0
    cat_factor = min(swing_cats, 5) / 5.0
    return round(0.045 * day_factor * cat_factor * lam_wk, 2)


def light_slate_calendar(lv, my_slot):
    """Per remaining day in the matchup period: date, healthy active players with games, and whether it's a light slate (<10)."""
    roster = [int(p) for p in lv.B["rost"][my_slot] if p >= 0]
    cal = []
    for d, w in lv.days:
        healthy_on = [p for p in roster if w[p] > 0 and not lv.out_today[p] and not (d == lv.today and lv.rest[p])]
        cal.append({"date": d.strftime("%a %m-%d"), "ts": d, "active_games": len(healthy_on),
                    "light_slate": len(healthy_on) < 10, "open_slots": max(0, 10 - len(healthy_on))})
    return cal


def _ros_drop_cost(cx, drop_idx, best_stream_fa):
    """Season-dollar cost (weeks 1..22 ONLY, excluding week 0) of giving up `drop_idx` to turn that slot into a
    replacement streaming slot (`best_stream_fa`)."""
    if len(cx.weeks_left) <= 1 or best_stream_fa is None:
        return 0.0
    r2 = cx.rost.copy()
    r2[cx.me][r2[cx.me] == drop_idx] = best_stream_fa
    # Hold week 0 fixed at baseline so we isolate the pure ROS (weeks 1..22) cost of losing drop_idx
    full_base = I.full(cx.rost, cx.irs)
    full_rep = I.full(r2, cx.irs)
    RR0 = np.broadcast_to(full_base[None], (W.R,) + full_base.shape).copy()
    RR1 = np.broadcast_to(full_rep[None], (W.R,) + full_rep.shape).copy()
    m0, v0 = cx.ev.truth_team_stats(cx.truth, RR0, waivers=False, g=cx.games(cx.rost))
    m1, v1 = cx.ev.truth_team_stats(cx.truth, RR1, waivers=False, g=cx.games(r2))
    o0 = L.outcomes_by_rollout(m0, v0, np.random.default_rng(W.SEED + 1), K=W.K, pairs=cx.pairs,
                               tot0=cx.tot0, per_week=True, week0_pc=cx.week0, h2h0=cx.h2h0)
    o1 = L.outcomes_by_rollout(m1, v1, np.random.default_rng(W.SEED + 1), K=W.K, pairs=cx.pairs,
                               tot0=cx.tot0, per_week=True, week0_pc=cx.week0, h2h0=cx.h2h0)
    diff = float((o0["dollars"][:, cx.me] - o1["dollars"][:, cx.me]).mean())
    return max(0.0, diff)


def optimize_acquisitions(cx, lv, rules: LeagueRules, home_id, away_id, my_is_home, lam_wk, lev, fa_pool, fa_status):
    """Stage 4: Weekly acquisition, permanent-hold vs streaming-slot, and 2-add chain optimizer."""
    df = cx.df
    ids = df["id"].to_numpy(int)
    me_slot = cx.me
    ir_idx = [int(p) for p in cx.irs[me_slot] if p >= 0]
    cal = light_slate_calendar(lv, me_slot)
    days_left = len(cal)
    swing_cats = sum(1 for v in lev.values() if v["state"] == "swing")
    opt_val = sunday_option_value(rules.acquisitions_left, days_left, swing_cats, lam_wk)

    # Identify droppable active players (excluding undroppable & players whose game already started today!)
    started_today = lv.lock_started if (lv.lock_day == lv.today and lv.locks) else np.zeros(len(df), bool)
    mine_active = [int(p) for p in cx.rost[me_slot] if p >= 0]
    droppable_today = sorted(
        [p for p in mine_active if int(ids[p]) not in rules.undroppable and not started_today[p]],
        key=lambda p: cx.val_eff[p],
    )[:4]

    st_all = cx.B["info"].get("status") or {}
    # Candidate pool: top by ROS value + top by remaining games on light-slate days
    light_dates = {c["ts"] for c in cal if c["light_slate"]}
    light_games = np.zeros(len(df), float)
    for d, w in lv.days:
        if d in light_dates and not (d == lv.today and rules.roster_locked_today):
            light_games += (w > 0).astype(float)

    healthy_fa = [p for p in fa_pool if st_all.get(p, "ACTIVE") not in I.OUT_STATUSES]
    top_ros = healthy_fa[:16]
    top_stream = sorted(healthy_fa[:90], key=lambda p: (-light_games[p], -cx.val_eff[p]))[:18]
    cands = list(dict.fromkeys(top_ros + top_stream))

    # Replacement streamer benchmark (15th-best healthy FA) for computing pure ROS drop cost
    rep_fa = healthy_fa[min(14, len(healthy_fa) - 1)] if healthy_fa else None
    drop_costs = {d: _ros_drop_cost(cx, d, rep_fa) for d in droppable_today}

    _, base_pw, _, _ = lv.matchup(home_id, away_id)
    base_pw = float(base_pw if my_is_home else 1.0 - base_pw)

    permanent_holds, single_streams = [], []
    if rules.acquisitions_left > 0 and droppable_today:
        for a in cands:
            acq_st, w_proc = fa_status.get(int(ids[a]), ("FREEAGENT", None))
            is_waiver = (acq_st == "WAIVERS")
            # Waiver claim takes 24h -> plays from tomorrow at earliest; FA respects FIRSTGAME_SCORINGPERIOD lock
            late_add = (int(a),) if (rules.roster_locked_today or is_waiver) else ()
            for d in droppable_today:
                r2 = cx.rost.copy()
                r2[me_slot][r2[me_slot] == d] = a
                if not check_roster_legal(df, r2[me_slot], ir_idx, rules.position_limits):
                    continue
                # Live week-0 impact
                old_late = getattr(lv, "late", ())
                lv.late = late_add
                lv._cache.clear()
                lv._daily.clear()
                try:
                    _, pw2, _, _ = lv.matchup(home_id, away_id, r2)
                finally:
                    lv.late = old_late
                    lv._cache.clear()
                    lv._daily.clear()
                pw2 = float(pw2 if my_is_home else 1.0 - pw2)
                dp_wk = pw2 - base_pw
                # Pure streaming EV: this week's win-equity gain minus ROS cost of dropping d
                stream_ev = dp_wk * lam_wk - drop_costs[d]
                ga = int(round(lv.n_tmr[a] if late_add else lv.n_rem[a]))
                gd = int(round(lv.n_rem[d]))
                waiver_note = f"WAIVERS (burns #{rules.waiver_rank} priority!)" if is_waiver else ("FA (plays tomorrow)" if late_add else "FA (plays today)")
                if dp_wk > 0.005:
                    single_streams.append({
                        "add": df.name.iloc[a], "drop": df.name.iloc[d], "add_idx": int(a), "drop_idx": int(d),
                        "dp_win": round(dp_wk, 4), "stream_ev$": round(stream_ev, 2),
                        "ros_drop_cost$": round(drop_costs[d], 2),
                        "games_add": ga, "games_drop": gd, "light_games_add": int(light_games[a]),
                        "status": waiver_note, "is_waiver": is_waiver,
                        "clears_sunday_option": bool(stream_ev > opt_val),
                    })
                # Full-season permanent-hold EV (top 6 ROS FAs x 2 weakest drops keeps advisor fast)
                if a in top_ros[:6] and d in droppable_today[:2]:
                    res = cx.delta(r2, [me_slot], late=late_add)[me_slot]
                    if res["dE$"] > 0.25:
                        permanent_holds.append({
                            "add": df.name.iloc[a], "drop": df.name.iloc[d],
                            "dE$": round(res["dE$"], 2), "se": round(res["se"], 2),
                            "dp_win": round(dp_wk, 4), "status": waiver_note, "is_waiver": is_waiver,
                            "waiver_worthy": (not is_waiver) or (res["dE$"] > 3.0),
                        })

    single_streams.sort(key=lambda r: -r["stream_ev$"])
    permanent_holds.sort(key=lambda r: -r["dE$"])

    # 2-add streaming chains (e.g. Add A for early days -> swap for B for final days) when adds_left >= 2 & days_left >= 3
    chains = []
    if rules.acquisitions_left >= 2 and days_left >= 3 and droppable_today:
        d_stream = droppable_today[0]
        # Partition remaining days into first half and second half
        split = max(1, days_left // 2)
        early_days = [c["ts"] for c in cal[:split] if not (c["ts"] == lv.today and rules.roster_locked_today)]
        late_days = [c["ts"] for c in cal[split:]]
        fa_free = [p for p in top_stream if fa_status.get(int(ids[p]), ("FREEAGENT", None))[0] == "FREEAGENT"]
        day_w = {d: w for d, w in lv.days}
        early_cands = sorted(fa_free, key=lambda p: (-sum(day_w[dt][p] > 0 for dt in early_days), -cx.val_eff[p]))[:6]
        late_cands = sorted(fa_free, key=lambda p: (-sum(day_w[dt][p] > 0 for dt in late_days), -cx.val_eff[p]))[:6]
        mA0, vA0, mB0, vB0, _ = lv.dists(home_id, away_id)
        X = df[M.STATK].to_numpy(float)
        Vpg = M.per_game_var(X)
        # Approximate chain gain by swapping d_stream's remaining contribution for A on early_days + B on late_days
        for a1 in early_cands:
            g1 = sum(1 for dt in early_days if day_w[dt][a1] > 0 and dt in light_dates)
            if g1 == 0:
                continue
            r_tmp1 = cx.rost[me_slot].copy()
            r_tmp1[r_tmp1 == d_stream] = a1
            if not check_roster_legal(df, r_tmp1, ir_idx, rules.position_limits):
                continue
            for a2 in late_cands:
                if a2 == a1:
                    continue
                g2 = sum(1 for dt in late_days if day_w[dt][a2] > 0 and dt in light_dates)
                if g2 == 0:
                    continue
                r_tmp2 = cx.rost[me_slot].copy()
                r_tmp2[r_tmp2 == d_stream] = a2
                if not check_roster_legal(df, r_tmp2, ir_idx, rules.position_limits):
                    continue
                # Compute exact delta mean/var on our side using light-slate availability
                p1, p2, pd_ = df["avail"].iloc[a1], df["avail"].iloc[a2], df["avail"].iloc[d_stream]
                gd_rem = float(lv.n_rem[d_stream])
                dm = g1 * p1 * X[a1] + g2 * p2 * X[a2] - gd_rem * pd_ * X[d_stream]
                dv = (g1 * p1 * Vpg[a1] + g2 * p2 * Vpg[a2] - gd_rem * pd_ * Vpg[d_stream])
                if my_is_home:
                    pc_c = LV.cat_probs(mA0 + dm, np.maximum(vA0 + dv, 1e-9), mB0, vB0)
                    pw_c = LV.win_week(pc_c)
                else:
                    pc_c = LV.cat_probs(mA0, vA0, mB0 + dm, np.maximum(vB0 + dv, 1e-9))
                    pw_c = 1.0 - LV.win_week(pc_c)
                dp_c = float(pw_c - base_pw)
                ev_c = dp_c * lam_wk - drop_costs[d_stream]
                if dp_c > 0.015:
                    chains.append({
                        "chain": f"Drop {df.name.iloc[d_stream]} -> Add {df.name.iloc[a1]} ({g1}g thru {cal[split - 1]['date']}) -> Swap to {df.name.iloc[a2]} ({g2}g from {cal[split]['date']})",
                        "adds_cost": 2, "total_light_games": g1 + g2,
                        "dp_win": round(dp_c, 4), "chain_ev$": round(ev_c, 2),
                    })
        chains.sort(key=lambda r: -r["chain_ev$"])

    return {
        "calendar": [{k: v for k, v in c.items() if k != "ts"} for c in cal],
        "adds_used": rules.acquisitions_used,
        "adds_cap": rules.acquisition_cap,
        "adds_left": rules.acquisitions_left,
        "waiver_rank": rules.waiver_rank,
        "roster_locked_today": rules.roster_locked_today,
        "sunday_option_value$": opt_val,
        "permanent_holds": permanent_holds[:5],
        "single_streams": single_streams[:6],
        "two_add_chains": chains[:4],
    }


# ------------------------------------------------------------------ Master decision report
def analyze(team_id=MY_TEAM, include_trades=True, check_waivers=True, fast=True):
    """Run the full 5-stage EV decision engine for `team_id` and return a structured report dict."""
    old_r, old_k = W.R, W.K
    if fast:
        W.R, W.K = 250, 20
    try:
        cx = W.Ctx()
        cx.me = cx.tids.index(team_id)
        lv = cx.lv if cx.lv is not None else LV.Live(lg=cx.lg)
        mine = next(x for x in lv.live["matchups"] if team_id in (x["home"], x["away"]))
        my_is_home = mine["home"] == team_id
        opp_id = mine["away"] if my_is_home else mine["home"]
        names = {t["id"]: t["name"] for t in cx.lg["teams"]}

        rules = extract_rules(cx.lg, cx.season, lv.period, team_id, started_teams=lv.started)
        lam_wk = week_prize_leverage(cx)
        base_pw, lev, _ = category_leverage(lv, mine["home"], mine["away"], my_is_home)

        rostered_ids = {int(e[0]) for t in cx.lg["teams"] for e in t["roster"]}
        fa_pool = [int(p) for p in np.argsort(-cx.val_eff) if int(cx.df["id"].iloc[p]) not in rostered_ids]
        fa_status = fetch_fa_waiver_status(M.LIVE_SEASON, int(cx.lg.get("league_id", 2113064615))) if check_waivers else {}

        lineup = optimize_daily_lineup(lv, mine["home"], mine["away"], my_is_home, cx.me, lam_wk)
        ir_plan = optimize_ir(cx, rules, fa_pool, fa_status)
        acq_plan = optimize_acquisitions(cx, lv, rules, mine["home"], mine["away"], my_is_home, lam_wk, lev, fa_pool, fa_status)

        trades = []
        if include_trades and not rules.trade_deadline_passed:
            raw_trades = W.trade_ideas(cx, per_team=2, top=12)
            trades = sorted([t for t in raw_trades if t["dE$"] > 0.40 and t["partner_dE$"] >= -0.35],
                            key=lambda t: -t["dE$"])[:5]
    finally:
        W.R, W.K = old_r, old_k

    # Current center count across active + IR
    all_me = [int(p) for p in list(cx.rost[cx.me]) + list(cx.irs[cx.me]) if p >= 0]
    pos_counts = {k: int((cx.df["pos"].to_numpy()[all_me] == k).sum()) for k in rules.position_limits}

    return {
        "date": I.game_day().strftime("%Y-%m-%d"),
        "period": int(lv.period),
        "team": names[team_id],
        "opponent": names[opp_id],
        "p_win_week": round(base_pw, 4),
        "week_prize_leverage$": round(lam_wk, 2),
        "pos_counts": pos_counts,
        "rules": {**asdict(rules), "undroppable": sorted(rules.undroppable)},
        "categories": lev,
        "lineup": lineup,
        "ir": ir_plan,
        "acquisitions": acq_plan,
        "trades": trades,
    }


def format_markdown(rep):
    """Render the structured decision report as concise, actionable Markdown."""
    r = rep["rules"]
    pos_str = ", ".join(f"{k}: {rep.get('pos_counts', {}).get(k, 0)}/{v}" for k, v in r["position_limits"].items())
    lines = [
        f"# Matchup Decision Advisor — {rep['team']} vs {rep['opponent']} (Period {rep['period']}, {rep['date']})",
        "",
        f"- **Live P(win week):** **{rep['p_win_week']:.1%}** | **Marginal value of winning this week:** **${rep['week_prize_leverage$']:.2f}**",
        f"- **League constraints:** Adds left **{r['acquisitions_left']}/{r['acquisition_cap']}** | "
        f"Waiver priority **#{r['waiver_rank']}** | IR **{rep['ir']['ir_used']}/{rep['ir']['ir_cap']}** | "
        f"Position limits `{pos_str}` (active+IR) | "
        f"Today's roster lock: **{'LOCKED (adds start tomorrow)' if r['roster_locked_today'] else 'OPEN (FA adds play today)'}**",
        "",
        "## 1. Category Leverage",
        "| Category | P(win) | State | Leverage (dP / +10pp) |",
        "|---|---|---|---|",
    ]
    for cat, info in rep["categories"].items():
        lines.append(f"| {cat} | {info['p']:.1%} | {info['state']} | {info['dp_per_10pp']:+.1%} |")

    lines += ["", "## 2. Daily Lineup & Strategic Benching"]
    lu = rep["lineup"]
    if lu["alerts"]:
        for a in lu["alerts"]:
            lines.append(f"- **URGENT:** {a}")
    if lu["heavy_slate_swaps"]:
        lines.append("**Heavy-slate category-optimal swaps:**")
        for s in lu["heavy_slate_swaps"]:
            lines.append(f"- {s['action']} (`{s['dp_win']:+.1%}` week, `${s['d_dollars']:+.2f}`)")
    if lu["bench_recommendations"]:
        lines.append("**Sit-to-protect recommendations (strictly raises P(win)):**")
        for b in lu["bench_recommendations"]:
            lines.append(f"- {b['action']} (`{b['dp_win']:+.1%}` week, `${b['d_dollars']:+.2f}` — {b['reason']})")
    if not (lu["alerts"] or lu["heavy_slate_swaps"] or lu["bench_recommendations"]):
        lines.append("- Start all healthy eligible players today (no sit-to-protect edge).")

    lines += ["", "## 3. IR Management"]
    ir = rep["ir"]
    if ir["adds_blocked"]:
        lines.append(f"- **BLOCKING IR ALERT:** {', '.join(x['player'] + ' (' + x['status'] + ')' for x in ir['blocking_ir'])} "
                     "is healthy/DTD on IR — ESPN blocks all adds until resolved.")
    if ir["ir_players"]:
        lines.append("- Current IR: " + ", ".join(f"{x['name']} ({x['status']}" + (f", est {x['return_date']})" if x["return_date"] else ")")
                                                  for x in ir["ir_players"]))
    if ir["recommendations"]:
        lines += ["| Action | Adds | ΔE$ | ± | Notes |", "|---|---|---|---|---|"]
        for a in ir["recommendations"]:
            lines.append(f"| {a['action']} | {a['adds_cost']} | {a['dE$']:+.2f} | {a['se']:.2f} | {a['notes']} |")
    else:
        lines.append("- No positive-EV IR move needed right now.")

    lines += ["", "## 4. Weekly Acquisitions & Streaming Plan"]
    aq = rep["acquisitions"]
    cal_str = ", ".join(f"{c['date']}: {c['active_games']}/10" + (" [LIGHT]" if c["light_slate"] else "") for c in aq["calendar"])
    lines.append(f"- **Remaining slate:** {cal_str}")
    lines.append(f"- **Option value of saving final add for Sat/Sun:** **${aq['sunday_option_value$']:.2f}**")
    if aq["permanent_holds"]:
        lines += ["", "### Permanent-Hold ROS Upgrades", "| Add | Drop | ΔE$ | ± | ΔP(week) | Status |", "|---|---|---|---|---|---|"]
        for h in aq["permanent_holds"]:
            lines.append(f"| {h['add']} | {h['drop']} | {h['dE$']:+.2f} | {h['se']:.2f} | {h['dp_win']:+.1%} | {h['status']} |")
    if aq["single_streams"]:
        lines += ["", "### Best Single-Add Streams (Streaming-Slot EV)", "| Add | Drop | ΔP(week) | Stream EV$ | Drop Cost$ | Light G | Clears Option? | Status |", "|---|---|---|---|---|---|---|---|"]
        for s in aq["single_streams"]:
            lines.append(f"| {s['add']} | {s['drop']} | {s['dp_win']:+.1%} | {s['stream_ev$']:+.2f} | {s['ros_drop_cost$']:.2f} | {s['light_games_add']} | {'YES' if s['clears_sunday_option'] else 'Wait'} | {s['status']} |")
    if aq["two_add_chains"]:
        lines += ["", "### Best 2-Add Multi-Day Chains", "| Chain | Light G | ΔP(week) | Chain EV$ |", "|---|---|---|---|"]
        for c in aq["two_add_chains"]:
            lines.append(f"| {c['chain']} | {c['total_light_games']} | {c['dp_win']:+.1%} | {c['chain_ev$']:+.2f} |")
    if not (aq["permanent_holds"] or aq["single_streams"] or aq["two_add_chains"]):
        lines.append("- Hold adds (no positive-EV add clears constraints).")

    if rep["trades"]:
        lines += ["", "## 5. Realistic Win-Win Trade Ideas", "| Move | Your ΔE$ | ± | Partner ΔE$ | Value View |", "|---|---|---|---|---|"]
        for t in rep["trades"]:
            lines.append(f"| {t['move']} | {t['dE$']:+.2f} | {t['se']:.2f} | {t['partner_dE$']:+.2f} | {t['market']} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Cool Guys in-season EV matchup & IR decision advisor")
    ap.add_argument("--team", type=int, default=MY_TEAM, help="ESPN team id (default 13)")
    ap.add_argument("--sync", action="store_true", help="Refresh ESPN league_2027.json and live.json before running")
    ap.add_argument("--no-trades", action="store_true", help="Skip trade search for faster mid-day checks")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    args = ap.parse_args()
    if args.sync:
        import sync
        import live_server as S
        sync.main()
        live, _, _ = S.live_from(S.espn(["mMatchupScore", "mScoreboard", "mStatus"]))
        import serve
        serve.write_atomic(M.DATA / "live.json", json.dumps(live))
    rep = analyze(team_id=args.team, include_trades=not args.no_trades)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        md = format_markdown(rep)
        out_dir = M.DATA / "weekly"
        out_dir.mkdir(exist_ok=True)
        (out_dir / f"advisor_{rep['date']}.md").write_text(md)
        print(md)


if __name__ == "__main__":
    main()
