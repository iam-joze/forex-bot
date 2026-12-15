"""
confluence.py - H1 swing-leg fib -> H1 zone POI -> M5 MSS -> M5 POI entry -> position.
Causal: an H1 candle counts only once closed (close time = next candle's open).
One position at a time: the next POI is taken only after the previous trade hit its stop;
a take-profit ends the setup. D1 and H4 are not used.
Swing detector per timeframe: see structure/swing_methods.py.
scan(P, pair, rules=DEFAULT_RULES, log=[]) appends (time, message) notes explaining what the engine did
(see trace_setup.py). Pip size comes from the pair, entry/stop/simulation rules from risk/rules.py.
The 8 strategy guardrails (docs: risk-guardrails) are part of this file: see the GUARDRAILS section below.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from structure.swing import find_swings
from structure.choch_mss import find_structure
from structure.fvg import find_fvgs, validate_fvgs
from structure.order_blocks import find_order_blocks
from structure.fib_zones import provisional_fib, validate_pois
from structure.utils import atr
from structure.swings import find_swings as guard_swings
from risk.rules import DEFAULT_RULES, poi_entry, stop_loss

DUR = {"H1": np.timedelta64(1, "h"), "M5": np.timedelta64(15, "m")}
OTE = (0.62, 0.79)
ZONE_FAIL_KILLS = False  # True: an M5 close beyond the touched zone POI's far edge also ends the setup
EXCLUDE_MITIGATED = True  # True: a POI that was touched before it became valid counts as mitigated, not traded


# ================================================================ GUARDRAILS (docs: risk-guardrails)
# Built into this strategy, on top of its own entry, stop and target logic. Each rule is switched off by
# setting its field to None in the Guardrails passed to scan(guard=...). Thresholds are starting values.
#
# Before the fill (the order is rejected; the setup stays alive; the reason is one of PRE_FILL_REASONS):
#     SL_WIDE        stop wider than max_sl_pips
#     LOW_RR         reward to risk below min_rr (no take profit counts as below)
#     PB_SWINGS      pullback_swings or more swings formed in the pullback (M5 MSS trigger -> fill)
#     STACKED_FVG    a run of stack_fvgs or more FVGs on consecutive candles, each at least stack_fvg_pips, formed
#                    against the trade in the pullback (a strong, impulsive move against the setup)
#     FAST_APPROACH  either of the 2 candles before the fill is at least fast_atr x ATR tall
# While the trade is open (exit at the close of the candle on which the rule fires; SL and TP win inside a candle):
#     SWINGS   trade_swings swings formed after the entry candle before TP was hit
#     LOWMOM   at candle progress_candle after entry, the best move in favour is below progress_atr x ATR
#     QUIET    at candle quiet_candle after entry, the average candle range is below quiet_atr x ATR
# Swings: structure.swings.find_swings(n=swing_n) on M5; a swing counts only from its confirmed_idx.
# ATR: ATR(14) at the candle before the entry, frozen for the trade.
PRE_FILL_REASONS = ("SL_WIDE", "LOW_RR", "PB_SWINGS", "STACKED_FVG", "FAST_APPROACH")
EARLY_EXITS = ("SWINGS", "LOWMOM", "QUIET")


@dataclass(frozen=True)
class Guardrails:
    max_sl_pips: Optional[float] = 40
    min_rr: Optional[float] = 3.0
    pullback_swings: Optional[int] = 2
    stack_fvgs: Optional[int] = 2
    stack_fvg_pips: float = 30
    fast_atr: Optional[float] = 1.5
    trade_swings: Optional[int] = 4
    progress_candle: Optional[int] = 5
    progress_atr: float = 1.0
    quiet_candle: Optional[int] = 10
    quiet_atr: float = 0.5
    swing_n: int = 5


DEFAULT_GUARDS = Guardrails()
NO_GUARDS = Guardrails(None, None, None, None, 30, None, None, None, 1.0, None, 0.5)


def count_swings(sw_idx, sw_conf, after_idx, known_by):
    """Swings that formed after candle after_idx (extreme candle > after_idx) and are known by the close of
    candle known_by (confirmed_idx <= known_by)."""
    return int(((sw_idx > after_idx) & (sw_conf <= known_by)).sum())


def count_stacked_fvgs(f_c2, f_c3, f_bull, f_size, bull, after_idx, i, min_size):
    """Stacked FVGs: the longest run of FVGs on CONSECUTIVE candles (middle candles c2, c2+1, c2+2, ...) against
    the trade (bear FVGs for a long, bull FVGs for a short), each of at least min_size (price units), formed in the
    pullback: middle candle after candle after_idx, third candle closed before the fill candle i.
    Returns the length of that run (0 when there is none)."""
    m = (f_bull != bull) & (f_c2 > after_idx) & (f_c3 <= i - 1) & (f_size >= min_size)
    c2 = np.unique(f_c2[m])
    best = run = 0
    for k in range(len(c2)):
        run = run + 1 if k and c2[k] == c2[k - 1] + 1 else 1
        best = max(best, run)
    return best


def pre_fill_reason(g, sl_pips, rr, pb_swings, stacked, approach_atr):
    """First rule (in the order of the docs) that rejects the order, or None."""
    if g.max_sl_pips is not None and sl_pips > g.max_sl_pips:
        return "SL_WIDE"
    if g.min_rr is not None and not (rr == rr and rr >= g.min_rr - 1e-9):
        return "LOW_RR"
    if g.pullback_swings is not None and pb_swings >= g.pullback_swings:
        return "PB_SWINGS"
    if g.stack_fvgs is not None and stacked >= g.stack_fvgs:
        return "STACKED_FVG"
    if g.fast_atr is not None and approach_atr >= g.fast_atr:
        return "FAST_APPROACH"
    return None


def managed_exit(low, high, close, i, bull, entry, sl, tp, atr_in, sw_idx, sw_conf, g):
    """
    Plays a trade forward from the entry candle i. Returns (exit_idx, outcome, exit_price) with outcome
    "SL" | "TP" | "SWINGS" | "LOWMOM" | "QUIET" | None (still open at the last candle, price NaN).
    Same order as risk.rules.simulate inside a candle (stop first, TP only from the candle after entry),
    then the in-trade rules at the candle's close. With every in-trade rule off it is simulate().
    """
    n = len(low)
    for j in range(i, n):
        if (low[j] <= sl) if bull else (high[j] >= sl):
            return j, "SL", sl
        if j > i and tp == tp and ((high[j] >= tp) if bull else (low[j] <= tp)):
            return j, "TP", tp
        k = j - i
        if g.trade_swings is not None and count_swings(sw_idx, sw_conf, i, j) >= g.trade_swings:
            return j, "SWINGS", close[j]
        if g.progress_candle is not None and k == g.progress_candle:
            best = high[i + 1:j + 1].max() - entry if bull else entry - low[i + 1:j + 1].min()
            if best < g.progress_atr * atr_in:
                return j, "LOWMOM", close[j]
        if g.quiet_candle is not None and k == g.quiet_candle:
            if (high[i + 1:j + 1] - low[i + 1:j + 1]).mean() < g.quiet_atr * atr_in:
                return j, "QUIET", close[j]
    return n - 1, None, np.nan
# ================================================================ end of GUARDRAILS



def prepare(df, tf, full=False, fvg_min_atr=0.3, min_leg_atr=2.0):
    """Swings (method per timeframe), BOS/MSS events, FVGs, OBs.
    full=True (M5 only) also builds the BOS/MSS-leg fib and POI validity."""
    df = df.reset_index(drop=True)
    sw = find_swings(df, history=True)
    marks = find_swings(df)                                       # the swings as marked
    settled = marks.dropna(subset=["final_idx"]).copy()
    settled["confirmed_idx"] = settled["final_idx"].astype(int)   # usable only once it can't move
    ev = find_structure(df, sw)
    raw_fv = find_fvgs(df, fvg_min_atr)
    fv = validate_fvgs(raw_fv, ev, df)
    ob = find_order_blocks(df, ev, min_leg_atr=min_leg_atr)
    P = dict(df=df, sw=sw, ev=ev, fv=fv, ob=ob, raw_fv=raw_fv, marks=marks)
    if full:
        P["fib"] = provisional_fib(df, ev, sw)
        P["poi"] = validate_pois(df, P["fib"], ob, fv)
    return P


def close_times(df, tf):
    t = df["time"].to_numpy()
    return np.append(t[1:], t[-1] + DUR[tf])


def swing_leg_fib(df, sw, tol_atr=0.3, ote=OTE):
    """
    Fib of the CURRENT leg = the last two CONFIRMED alternating swings (no BOS/MSS needed).
    Latest confirmed swing is a high -> bull leg (low -> high); a low -> bear leg.
    Double top/bottom (within tol_atr x ATR): the first extreme is kept; the second one and the
    swing that led to it are ignored. Live from the candle the later swing is confirmed until the
    next swing is confirmed. leg_id = start_idx * 1e6 + end_idx.
    """
    n = len(df)
    a = atr(df).to_numpy()
    s = sw.sort_values("idx", kind="stable").reset_index(drop=True)
    sidx = s["idx"].to_numpy(int)
    px = s["price"].to_numpy(float)
    hi = (s["kind"] == "high").to_numpy()
    conf = s["confirmed_idx"].to_numpy(int)
    dirn = np.full(n, None, dtype=object)
    cols = {c: np.full(n, np.nan) for c in ("start", "end", "start_idx", "end_idx", "leg_id")}
    legs = []                                   # rows of the alternating swings as known at this point
    for j in range(len(s)):
        if legs and hi[legs[-1]] == hi[j]:
            legs[-1] = j                        # the newest swing moved
        else:
            legs.append(j)
        if len(legs) < 2:
            continue
        e = len(legs) - 1
        tol = tol_atr * a[conf[j]]
        while e - 3 >= 0 and abs(px[legs[e]] - px[legs[e - 2]]) <= tol:
            e -= 2
        t0 = conf[j]
        t1 = (conf[j + 1] - 1) if j + 1 < len(s) else n - 1
        if t1 < t0:
            continue
        first, last = legs[e - 1], legs[e]
        sl = slice(t0, t1 + 1)
        dirn[sl] = "bull" if hi[last] else "bear"
        cols["start"][sl], cols["end"][sl] = px[first], px[last]
        cols["start_idx"][sl], cols["end_idx"][sl] = sidx[first], sidx[last]
        cols["leg_id"][sl] = sidx[first] * 1_000_000 + sidx[last]
    start, end = cols["start"], cols["end"]

    def price(r):
        return end + r * (start - end)

    p62, p79 = price(ote[0]), price(ote[1])
    return pd.DataFrame({"dir": dirn, **cols, "mid": price(0.5), "lvl62": p62, "lvl79": p79,
                         "ote_lo": np.minimum(p62, p79), "ote_hi": np.maximum(p62, p79)})


def pois_on_fib(Pp, fib, t_fib, k_of_poi):
    """
    OB/FVG of one timeframe (Pp) judged against the swing-leg fib of the same timeframe.
    k_of_poi[j] = fib-frame candle already closed when candle j of the POI frame closes.
    Valid from the first candle on which the POI was formed inside the leg, matches the leg direction
    and sits wholly on the right side of 0.5; valid until the leg is replaced.
    fail_idx = first close beyond the POI's far edge after it became valid.
    """
    mid, leg, st = fib["mid"].to_numpy(), fib["leg_id"].to_numpy(), fib["start_idx"].to_numpy()
    is_bull = (fib["dir"] == "bull").to_numpy()
    is_bear = (fib["dir"] == "bear").to_numpy()
    t_p = Pp["df"]["time"].to_numpy()
    c = Pp["df"]["close"].to_numpy()
    n = len(c)
    rows = []
    for kind, tbl in (("OB", Pp["ob"]), ("FVG", Pp["fv"])):
        if tbl is None or not len(tbl):
            continue
        for r in tbl.itertuples(index=False):
            bot, top, idx = (r.low, r.high, r.idx) if kind == "OB" else (r.bottom, r.top, r.c2)
            bull = r.direction == "bull"
            j0 = int(r.known_idx)
            kk = k_of_poi[j0:]
            kc = np.where(kk >= 0, kk, 0)
            side = (top <= mid[kc]) if bull else (bot >= mid[kc])
            formed = t_p[int(idx)] >= t_fib[np.nan_to_num(st[kc]).astype(int)]
            cond = (kk >= 0) & (is_bull[kc] if bull else is_bear[kc]) & side & formed
            if not cond.any():
                continue
            vf = j0 + int(np.argmax(cond))
            L = leg[kc[vf - j0]]
            ch = np.where(leg[kc[vf - j0:]] != L)[0]
            vt = vf + int(ch[0]) - 1 if len(ch) else n - 1
            seg = c[vf:vt + 1]
            bad = np.where(seg < bot)[0] if bull else np.where(seg > top)[0]
            rows.append((kind, int(idx), r.direction, bot, top, int(L), vf, vt,
                         vf + int(bad[0]) if len(bad) else np.nan))
    return pd.DataFrame(rows, columns=["kind", "idx", "direction", "bottom", "top", "leg",
                                       "valid_from", "valid_to", "fail_idx"])


def _active(g, k, bdir):
    if g is None:
        return []
    m = ((g.direction == bdir) & (g.valid_from <= k) & (g.valid_to >= k)
         & (g.fail_idx.isna() | (g.fail_idx > k)))
    return list(g[m].itertuples(index=False))


def scan(P, pair, rules=DEFAULT_RULES, log=None, guard=DEFAULT_GUARDS):
    """P = {'H1','M5': prepare(...)}; M5 must be prepared with full=True. Returns one row per trade.
    pair: PairConfig (its pip_size converts prices to pips). rules: risk.rules.ExecutionRules.
    guard: Guardrails above (the 8 guardrail rules; a field set to None switches that rule off).
    The pullback of a setup runs from its M5 MSS trigger candle to the fill.
    A rejected order is dropped on its own; the setup stays alive. A trade closed by SWINGS / LOWMOM / QUIET
    leaves the setup alive too (like a stop), and the next order may fill from the candle after the exit.
    log: optional list; (time, message) notes are appended to it."""
    pip = pair.pip_size
    df = P["M5"]["df"]
    tm, low, high, close = (df[c].to_numpy() for c in ("time", "low", "high", "close"))
    n, a = len(df), atr(df).to_numpy()
    gs = guard_swings(df, guard.swing_n)
    gs_idx, gs_conf = gs["idx"].to_numpy(int), gs["confirmed_idx"].to_numpy(int)
    rf = P["M5"]["raw_fv"]
    rf_c2, rf_c3 = rf["c2"].to_numpy(int), rf["c3"].to_numpy(int)
    rf_bull, rf_size = (rf["direction"] == "bull").to_numpy(), rf["size"].to_numpy(float)
    d1 = P["H1"]["df"]
    t1 = d1["time"].to_numpy()
    k1 = np.searchsorted(close_times(d1, "H1"), tm, side="right") - 1

    def note(i, msg):
        if log is not None:
            log.append((tm[min(int(i), n - 1)], msg))

    fib = swing_leg_fib(d1, P["H1"]["sw"])
    f_dir = fib["dir"].to_numpy()
    fc = {c: fib[c].to_numpy() for c in ("leg_id", "start", "end", "mid", "ote_lo", "ote_hi",
                                         "start_idx", "end_idx")}
    g1 = {int(k): g for k, g in pois_on_fib(P["H1"], fib, t1, np.arange(len(d1))).groupby("leg")}

    st = dict(legs_followed=0, arms=0, trigger=0, bos_leg=0, opp_mss=0, high_broken=0,
              start_broken=0, zone_failed=0, poi_over_max=0, poi_already_mitigated=0,
              **{"skip_" + w.lower(): 0 for w in PRE_FILL_REASONS}, trades=0)

    # M5 POIs: entry price and the candle on which it is reached (half-way for POIs taller than 40 pips)
    pm = P["M5"]["poi"]
    touch = {}
    for r in pm[pm.status == "touched"].itertuples(index=False):
        tag = f"{r.kind} {r.direction} {r.bottom:.2f}-{r.top:.2f}"
        if EXCLUDE_MITIGATED and bool(r.early_touch):              # touched before it became valid: mitigated
            st["poi_already_mitigated"] += 1
            note(r.touch_idx, f"POI {tag} not traded: already mitigated (touched before it was valid)")
            continue
        bull = r.direction == "bull"
        h_pips, entry, far, mode = poi_entry(r.bottom, r.top, bull, pip, rules)
        if entry is None:                                           # too big: not traded
            st["poi_over_max"] += 1
            note(r.touch_idx, f"POI {tag} not traded: {h_pips:.0f} pips tall (max {rules.max_poi_pips})")
            continue
        j0 = int(r.touch_idx)
        if mode == "half":
            seg = low[j0:int(r.valid_to) + 1] if bull else high[j0:int(r.valid_to) + 1]
            hit = np.where(seg <= entry)[0] if bull else np.where(seg >= entry)[0]
            if not len(hit):
                continue
            j0 += int(hit[0])
        touch.setdefault((int(r.event_idx), j0), []).append((r, entry, far, mode))

    ev = P["M5"]["ev"]
    e_idx, e_dir, e_typ = ev["idx"].to_numpy(), ev["direction"].to_numpy(), ev["type"].to_numpy()
    orig = dict(zip(ev["idx"].astype(int), ev["origin_idx"].astype(int)))

    def leg_tp(i, bull, entry, leg):
        """Take profit = extreme of the M5 leg since its origin, up to the previous candle
        (the recent swing high/low, confirmed or not). Must lie beyond the entry."""
        o = orig[leg]
        if i - o < 1:
            return np.nan
        ext = high[o:i].max() if bull else low[o:i].min()
        return ext if ((ext > entry) if bull else (ext < entry)) else np.nan

    sig, lg, armed, trig, cur, seq, min_i, ep, busy, last_sl, dead = \
        [], None, None, None, None, 0, 0, 0, 0, None, set()
    for i in range(1, n):
        k = k1[i]
        if armed is None:                       # follow the current H1 leg until its zone is touched
            L = fc["leg_id"][k] if k >= 0 else np.nan
            if L != L or int(L) in dead:
                lg = None
            elif lg is None or lg["id"] != int(L):
                cand = dict(id=int(L), dir=f_dir[k], start=fc["start"][k], end=fc["end"][k],
                            mid=fc["mid"][k], lo=fc["ote_lo"][k], hi=fc["ote_hi"][k],
                            s_idx=int(fc["start_idx"][k]), e_idx=int(fc["end_idx"][k]))
                # the end swing is only confirmed several candles after it formed: if price already closed
                # beyond the leg's start in that window, the leg is dead before it even starts
                seg = close[int(np.searchsorted(tm, t1[cand["e_idx"]])):i]
                if len(seg) and ((seg.min() < cand["start"]) if cand["dir"] == "bull" else (seg.max() > cand["start"])):
                    st["start_broken"] += 1
                    dead.add(cand["id"])
                    lg = None
                    note(i, f"{cand['dir']} H1 leg {cand['start']:.2f} -> {cand['end']:.2f} dead on arrival: "
                            f"price had already closed beyond its start")
                else:
                    lg = cand
                    min_i = i
                    st["legs_followed"] += 1
                    note(i, f"follow {cand['dir']} H1 leg {cand['start']:.2f} -> {cand['end']:.2f}")

        while ep < len(e_idx) and e_idx[ep] < i:                               # M5 events already closed
            if armed is not None:
                if trig is None:
                    if e_typ[ep] == "MSS" and e_dir[ep] == lg["dir"] and e_idx[ep] > armed["i"]:
                        trig = cur = int(e_idx[ep]); seq = 0; st["trigger"] += 1
                        note(i, f"M5 MSS trigger (broke on candle {int(e_idx[ep])})")
                elif e_dir[ep] == lg["dir"]:                                   # BOS in bias direction: new leg
                    cur = int(e_idx[ep]); st["bos_leg"] += 1
                    note(i, "new M5 BOS leg in the setup direction")
                else:                                                          # MSS the other way: reset zone
                    armed, trig, cur, min_i = None, None, None, i; st["opp_mss"] += 1
                    note(i, "zone reset: M5 MSS against the setup")
            ep += 1

        if lg is None:
            continue
        bdir, b = lg["dir"], (1 if lg["dir"] == "bull" else -1)

        # price cleared the fib leg (a close beyond its high, or beyond its start): the leg is dead,
        # whether or not its zone was touched yet
        j = i - 1
        beyond_end = close[j] > lg["end"] if b > 0 else close[j] < lg["end"]
        beyond_start = close[j] < lg["start"] if b > 0 else close[j] > lg["start"]
        zone_failed = (ZONE_FAIL_KILLS and armed is not None and
                       ((close[j] < armed["bot"]) if b > 0 else (close[j] > armed["top"])))
        if beyond_end or beyond_start or zone_failed:
            why = "high" if beyond_end else "start" if beyond_start else "zone far edge"
            st["high_broken" if beyond_end else "start_broken" if beyond_start else "zone_failed"] += 1
            note(i, f"{bdir} leg dead ({'armed' if armed else 'not armed'}): M5 close {close[j]:.2f} beyond its {why}")
            dead.add(lg["id"])
            armed = trig = cur = lg = None
            continue

        if armed is None and i >= min_i:
            for r in _active(g1.get(lg["id"]), k, bdir):
                if (low[i] <= r.top) if b > 0 else (high[i] >= r.bottom):
                    armed = dict(i=i, kind=r.kind, idx=int(r.idx), bot=r.bottom, top=r.top, k1=int(k))
                    st["arms"] += 1
                    note(i, f"ARMED: price touched H1 {r.kind} zone {r.bottom:.2f}-{r.top:.2f}")
                    break

        if trig is not None and cur is not None and i >= busy:
            mom = (max(high[i - 1] - low[i - 1], high[i - 2] - low[i - 2]) / a[i - 1]
                   if i >= 2 and a[i - 1] == a[i - 1] else 0.0)
            for r, entry, far, mode in sorted(touch.get((cur, i), []), key=lambda t: -t[1] if b > 0 else t[1]):
                if i == busy and not ((entry > last_sl) if b < 0 else (entry < last_sl)):
                    continue            # same candle as the stop: only POIs price had to pass the stop to reach
                sl, dist = stop_loss(entry, far, b > 0, pip, rules)             # covers the whole POI
                tp = leg_tp(i, b > 0, entry, cur)
                tp_pips = abs(tp - entry) / pip if tp == tp else np.nan
                rr = tp_pips / (dist / pip)
                pb_sw = count_swings(gs_idx, gs_conf, trig, i - 1)              # swings formed in the pullback
                stk = count_stacked_fvgs(rf_c2, rf_c3, rf_bull, rf_size, b > 0, trig, i,
                                         guard.stack_fvg_pips * pip)
                why = pre_fill_reason(guard, dist / pip, rr, pb_sw, stk, mom)
                if why:
                    st["skip_" + why.lower()] += 1
                    note(i, f"{r.kind} entry {entry:.2f} skipped: {why} (SL {dist / pip:.0f} pips, RR {rr:.2f}, "
                            f"pullback swings {pb_sw}, stacked FVGs {stk}, approach {mom:.2f} ATR)")
                    continue
                x, out, px = managed_exit(low, high, close, i, b > 0, entry, sl, tp, a[i - 1], gs_idx, gs_conf, guard)
                seq += 1
                st["trades"] += 1
                note(i, f"TRADE {bdir} {r.kind} entry {entry:.2f} SL {sl:.2f} TP {tp:.2f} -> {out}")
                sig.append(dict(time=tm[i], idx=i, direction=bdir, entry=entry, sl=sl, tp=tp,
                                sl_pips=dist / pip, tp_pips=tp_pips, rr=rr,
                                pb_swings=pb_sw, stacked_fvgs=stk, atr=a[i - 1], exit_price=px,
                                r=((px - entry) if b > 0 else (entry - px)) / dist,
                                kind=r.kind, entry_mode=mode, ote=r.ote, M5_leg=cur, seq=seq,
                                zone_kind=armed["kind"], zone_idx=armed["idx"], fib_leg=lg["id"],
                                fib_start=lg["start"], fib_end=lg["end"], fib_mid=lg["mid"],
                                fib_lo=lg["lo"], fib_hi=lg["hi"], fib_start_idx=lg["s_idx"],
                                fib_end_idx=lg["e_idx"], poi_idx=int(r.idx), armed_idx=armed["i"],
                                armed_k1=armed["k1"], trig=trig, zone_bottom=armed["bot"],
                                zone_top=armed["top"], approach_rng_atr=mom,
                                touch_rng_atr=(high[i] - low[i]) / a[i - 1] if a[i - 1] == a[i - 1] else np.nan,
                                exit_idx=x, outcome=out))
                busy, last_sl = (n if out is None else x + 1 if out in EARLY_EXITS else x), sl
                if out == "TP":                                                 # setup complete
                    dead.add(lg["id"])
                    armed = trig = cur = lg = None
                    break
                if busy != i:                                                   # still open / stopped later
                    break
                # stopped out inside this same candle: keep scanning POIs that lie beyond the stop
    out = pd.DataFrame(sig)
    out.attrs["stats"] = st
    return out