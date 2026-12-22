"""
pullback.py - H1 BOS/MSS expansion fib -> H1 POI in discount -> M5 MSS -> M5 FVG entry.
Written as the buy scenario. Sells run the same code on mirrored (negated) prices.
Structure comes from the structure folder: myswings, bos_mss.find_structure, fib_zones.provisional_fib.
Causal: an H1 candle counts only once closed.
"""
import numpy as np
import pandas as pd

from risk.rules import simulate, stop_loss
from structure.bos_mss import find_structure
from structure.fib_zones import provisional_fib
from structure.fvg import find_fvgs
from structure.order_blocks import find_order_blocks
from structure.myswings import find_swings, alternate

MIN_SL_PIPS = 10
MAX_SL_PIPS = 30
RR = 3.0
MID_ENTRY_PIPS = 30          # an M5 FVG taller than this is entered at its midpoint
ALLOW_OVERLAP = True         # a new trade may fill while an earlier one is still open
FVG_MIN_ATR = 0.3            # H1 POIs only; every M5 FVG counts
SWING_N = 4          # fractal width of myswings, both timeframes
#HTF_DUR = np.timedelta64(4, "h")
#LTF_DUR = np.timedelta64(15, "m")


def _marks(df):
    """myswings fractals, alternated. final_idx = close at which the NEXT swing is known (NA for the newest)."""
    sw = alternate(find_swings(df, SWING_N)).sort_values("idx").reset_index(drop=True)
    sw["final_idx"] = sw["confirmed_idx"].shift(-1).astype("Int64")
    return sw


def prepare(df):
    df = df.reset_index(drop=True)
    marks = _marks(df)
    ev = find_structure(df, marks)
    return dict(df=df, marks=marks, ev=ev, fib=provisional_fib(df, ev, marks),
                fvg=find_fvgs(df, FVG_MIN_ATR), ob=find_order_blocks(df, ev))


def _mirror(low, high, sign):
    """(low, high) as seen by the buy logic."""
    return (low, high) if sign > 0 else (-high, -low)


def _zones(fvg, ob, sign):
    """FVGs and OBs of one direction, mirrored for sells."""
    direction = "bull" if sign > 0 else "bear"
    f = fvg[fvg.direction == direction]
    fz = dict(c1=f.c1.to_numpy(int), c3=f.c3.to_numpy(int))
    fz["bottom"], fz["top"] = _mirror(f.bottom.to_numpy(float), f.top.to_numpy(float), sign)
    o = ob[ob.direction == direction]
    oz = dict(idx=o.idx.to_numpy(int), known=o.known_idx.to_numpy(int))
    oz["bottom"], oz["top"] = _mirror(o.low.to_numpy(float), o.high.to_numpy(float), sign)
    return fz, oz


def _pois(fz, oz, origin, k, mid, lows):
    """H1 POIs of the expansion: known at H1 candle k, entirely in discount, and not yet
    fully covered by price (a zone price has traded right through is mitigated)."""
    live = lambda formed, bot: formed >= k or lows[formed + 1:k + 1].min() > bot
    out = []
    for c1, c3, bot, top in zip(fz["c1"], fz["c3"], fz["bottom"], fz["top"]):
        if c1 >= origin and c3 <= k and top <= mid and live(c3, bot):
            out.append(dict(kind="FVG", idx=int(c1), bottom=bot, top=top))
    for idx, known, bot, top in zip(oz["idx"], oz["known"], oz["bottom"], oz["top"]):
        if idx >= origin and known <= k and top <= mid and live(idx, bot):
            out.append(dict(kind="OB", idx=int(idx), bottom=bot, top=top))
    return out


def _entry_fvg(fz, fib, m, j, lows, price, pip, qual, cost):
    """Entry FVG from the move that caused the M5 MSS (fib: previous swing -> current extreme, its 0.5 moves
    with price). Most of the FVG must sit below the 0.5 (its middle below it); once it has, it stays qualified
    (qual). If several qualify, the one price reaches first."""
    mid = fib["mid"]
    best = None
    for i in range(np.searchsorted(fz["c1"], fib["sidx"] - 1), len(fz["c1"])):   # c2 may be the swing candle
        c1, c3 = fz["c1"][i], fz["c3"][i]
        if c3 > j or c1 + 1 > fib["eidx"]:
            break
        bot, top = fz["bottom"][i], fz["top"][i]
        entry = (top + bot) / 2 if (top - bot) > MID_ENTRY_PIPS * pip + 1e-9 else top
        if (bot + top) / 2 < mid:
            qual.add(int(c1))
        if int(c1) not in qual or entry >= price:
            continue
        if c3 < m and lows[c3 + 1:m + 1].min() <= bot:
            continue                                        # fully covered before the MSS: mitigated
        since = max(c3, m) + 1
        if since <= j and (lows[since:j + 1] + cost[since:j + 1]).min() <= entry:
            continue                                        # already tapped after the MSS
        _, dist = stop_loss(entry, bot, True, pip)          # multiple of 5 pips covering the FVG
        dist = max(dist, MIN_SL_PIPS * pip)
        if dist > MAX_SL_PIPS * pip + 1e-9:
            continue
        if best is None or entry > best["entry"]:
            best = dict(entry=entry, bottom=bot, top=top, dist=dist, c1=int(c1))
    return best


def scan(H, M, pair, rr=RR):
    """H, M = prepare(H1 candles), prepare(M5 candles). Returns one row per trade.
    attrs: "stats" (funnel) and "setups" (fib and POI bands of each setup that traded)."""
    pip = pair.pip_size
    h1, m5 = H["df"], M["df"]
    th, tm = h1["time"].to_numpy(), m5["time"].to_numpy()
    htf_dur = h1["time"].diff().median().to_timedelta64()    # candle lengths come from the data, so any pair of timeframes works
    ltf_dur = m5["time"].diff().median().to_timedelta64()
    h_close_at = th + htf_dur
    k_closed = np.searchsorted(h_close_at, tm + ltf_dur, side="right") - 1
    low, high, close = (m5[c].to_numpy(float) for c in ("low", "high", "close"))
    h_low, h_high, h_close = (h1[c].to_numpy(float) for c in ("low", "high", "close"))
    n = len(m5)
    spread = m5["spread"].to_numpy(float) * pip / 10         # points -> price

    m_fvgs = find_fvgs(m5, 0.0)
    zones = {s: (_zones(H["fvg"], H["ob"], s), _zones(m_fvgs, M["ob"], s)[0]) for s in (1, -1)}
    mirrored = {s: (*_mirror(low, high, s), s * close) for s in (1, -1)}
    m_ev = {}
    for e in M["ev"][M["ev"]["type"] == "MSS"].itertuples(index=False):
        m_ev[(int(e.idx), e.direction)] = int(e.origin_idx)

    # M5 swing number s exists from the close at which swing s-1 became final
    marks = M["marks"]
    sw_at = marks["final_idx"].shift(1)
    sw_idx = marks["idx"].to_numpy()[sw_at.notna().to_numpy()]
    sw_at = sw_at.dropna().to_numpy(int)
    h_sw = H["marks"].dropna(subset=["final_idx"])
    hf = H["fib"]
    hf_s, hf_e, hf_si, hf_ei = (hf[c].to_numpy(float) for c in ("start", "end", "start_idx", "end_idx"))
    mf = M["fib"]
    mf_dir = mf["dir"].to_numpy(object)
    mf_leg = mf["leg_event_idx"].to_numpy(float)
    mf_si, mf_ei, mf_mid = (mf[c].to_numpy(float) for c in ("start_idx", "end_idx", "mid"))
    st = dict(expansions=0, no_fib=0, no_retrace=0, no_poi=0, poi_touched=0, poi_broken=0,
              beyond_fib=0, mss=0, no_m5_fvg=0,
              expired=0, trades=0)
    trades, setups, busy = [], {}, -1
    events = list(H["ev"].itertuples(index=False))

    for q, e in enumerate(events):
        st["expansions"] += 1
        sign = 1 if e.direction == "bull" else -1
        lo_, hi_, cl_ = mirrored[sign]
        cost = spread if sign > 0 else np.zeros(n)            # only buy entries fill at the ask
        h_lo, h_hi = _mirror(h_low, h_high, sign)
        (h_fvg, h_ob), m_fvg = zones[sign]
        e_idx, origin = int(e.idx), int(e.origin_idx)
        vt = int(events[q + 1].idx) - 1 if q + 1 < len(events) else len(h1) - 1
        if not (np.isfinite(hf_s[e_idx]) and np.isfinite(hf_e[e_idx])):
            st["no_fib"] += 1
            continue
        fib_lo, top = sign * hf_s[e_idx], sign * hf_e[e_idx]       # structure fib of this BOS/MSS leg
        lo_idx, top_idx = int(hf_si[e_idx]), int(hf_ei[e_idx])
        start = int(np.searchsorted(tm, h_close_at[e_idx]))
        stop = n                     # runs until it ends itself; a later BOS/MSS starts its own setup alongside

        # the swing that ends the breaking move: the fib may not reach past it
        end_sw = h_sw[(h_sw.kind == ("high" if sign > 0 else "low")) & (h_sw.idx >= e_idx)]
        sw = None if end_sw.empty else end_sw.iloc[0]

        locked, fixed, pois, active, mss, order = False, False, [], None, None, None
        for j in range(start, stop):
            if not locked and not fixed:                           # the fib follows the leg until it locks
                kk = min(int(k_closed[j]), vt)
                if np.isfinite(hf_s[kk]) and np.isfinite(hf_e[kk]):
                    fib_lo, lo_idx = sign * hf_s[kk], int(hf_si[kk])
                    if sign * hf_e[kk] > top:
                        top, top_idx = sign * hf_e[kk], int(hf_ei[kk])
            if not locked and not fixed and sw is not None and k_closed[j] >= sw.final_idx:
                if top > sign * sw.price + 1e-9:                   # already past that swing, no retrace
                    st["no_retrace"] += 1
                    break
                fixed, top, top_idx = True, sign * sw.price, int(sw.idx)
            if (locked or fixed) and hi_[j] > top:                 # wick beyond the fib swing: setup gone
                st["beyond_fib" if locked else "no_retrace"] += 1
                break
            if not locked:
                if lo_[j] <= (fib_lo + top) / 2:                   # first retrace into discount: fib locks
                    locked, lock_j = True, j
                    pois = _pois(h_fvg, h_ob, origin, int(k_closed[j]), (fib_lo + top) / 2, h_lo)
                    if not pois:
                        st["no_poi"] += 1
                        break
                    bands = [dict(kind=p["kind"], idx=p["idx"],
                                  bottom=min(sign * p["bottom"], sign * p["top"]),
                                  top=max(sign * p["bottom"], sign * p["top"])) for p in pois]
                elif hi_[j] > top:
                    top = hi_[j]
                    top_idx = max(int(np.searchsorted(th, tm[j], side="right")) - 1, 0)

            # fill the order placed at the previous close
            if order and lo_[j] + cost[j] <= order["entry"]:
                if j > busy or ALLOW_OVERLAP:
                    entry, dist = order["entry"], order["dist"]
                    target = entry + rr * dist
                    sl, tp = sign * (entry - dist), sign * target
                    x, out = simulate(low, high, j, sign > 0, sl, tp, spread)
                    exit_price = sl if out == "SL" else tp if out == "TP" else np.nan
                    st["trades"] += 1
                    trades.append(dict(
                        time=tm[j], idx=j, direction=e.direction, entry=sign * entry, sl=sl, tp=tp,
                        sl_pips=dist / pip, tp_pips=rr * dist / pip, rr=rr,
                        exit_idx=x, outcome=out, exit_price=exit_price,
                        r=sign * (exit_price - sign * entry) / dist,
                        setup=q, poi_kind=active["kind"], poi_idx=active["idx"],
                        poi_bottom=min(sign * active["bottom"], sign * active["top"]),
                        poi_top=max(sign * active["bottom"], sign * active["top"]),
                        touch_idx=active["touch"],
                        fvg_c1=order["c1"], fvg_bottom=min(sign * order["bottom"], sign * order["top"]),
                        fvg_top=max(sign * order["bottom"], sign * order["top"]),
                        mss_idx=order["mss_idx"]))
                    setups[q] = dict(event=e, fib_lo=sign * fib_lo, fib_hi=sign * top, top_idx=top_idx,
                                     lo_idx=lo_idx, pois=bands)
                    busy = n if out is None else x
                    pois.remove(active)                            # one attempt per POI
                    active, mss = None, None
                    if out == "TP":
                        break
                order = None

            if not locked:
                if j + 1 == n or k_closed[j] >= 0 and h_close[k_closed[j]] * sign < fib_lo:
                    break
                continue

            for p in pois:                                         # newest touch becomes the active POI
                if "touch" not in p and lo_[j] <= p["top"]:
                    p["touch"] = j
                    st["poi_touched"] += 1
                    if active is None or p["top"] < active["top"]:
                        active, mss = p, None

            # H1 closes (only on the M5 candle that completes an H1 candle)
            if j > 0 and k_closed[j] != k_closed[j - 1]:
                c = h_close[k_closed[j]] * sign
                if c < fib_lo:
                    break
                broken = [p for p in pois if c < p["bottom"]]      # a close below a POI discards it, even the only one
                if broken:
                    st["poi_broken"] += len(broken)
                    pois = [p for p in pois if c >= p["bottom"]]
                    if active in broken:
                        active, mss = None, None
            if not pois:
                break
            if active is None:
                order = None
                continue

            if mss is None:                                        # first MSS after the touch
                if (j, e.direction) in m_ev and j >= active["touch"]:
                    mss = dict(idx=j, has_fvg=False, fib=None, qual=set())
                    st["mss"] += 1

            order = None
            if mss:
                if mf_dir[j] == e.direction and mf_leg[j] == mss["idx"]:   # fib of the MSS leg; frozen once the next M5 BOS/MSS replaces it
                    mss["fib"] = dict(sidx=int(mf_si[j]), eidx=int(mf_ei[j]), mid=sign * mf_mid[j])
                if mss["fib"]:
                    order = _entry_fvg(m_fvg, mss["fib"], mss["idx"], j, lo_, cl_[j], pip, mss["qual"], cost)
                    if order:
                        order["mss_idx"], mss["has_fvg"] = mss["idx"], True
                swings = np.searchsorted(sw_at, j, side="right") - np.searchsorted(sw_idx, mss["idx"])
                if swings >= 2:                                    # two swings and no entry: drop this H1 POI
                    st["expired" if mss["has_fvg"] else "no_m5_fvg"] += 1
                    pois.remove(active)
                    active, mss, order = None, None, None
        else:
            if not locked:
                st["no_retrace"] += 1

    out = pd.DataFrame(trades)
    if trades:
        out = out.sort_values("idx", kind="stable").reset_index(drop=True)   # setups now overlap in time
    out.attrs["stats"] = st
    out.attrs["setups"] = setups
    return out