"""
Institutional AMT + Order Flow Playbook Strategy Generator (Zero Lookahead Bias).

Three Core Institutional Setups:
1. `80P_VA_ROTATION`          : Authentic Steidlmayer 80% Rule (RTH Open Outside Prior VA +
                                Multi-Bar Value Acceptance + Aligned Order Flow Delta & CVD)
2. `FAILED_AUCTION_ABSORPTION`: VAH/VAL/IBH/IBL/VWAP±2SD Liquidity Sweep + High-Volume Passive
                                Limit Absorption / CVD Exhaustion Divergence (Filtered against runaway trends)
3. `IMBALANCE_BREAKOUT_DRIVE` : Initiative Volume + Delta Z Breakout or Broken-VA/IB Pullback Hold

Every signal is evaluated STRICTLY using information closed at bar `i`.
Execution occurs at the OPEN of bar `i + 1` plus adverse slippage.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class TradeSignal:
    bar_idx: int
    signal_time_ny: pd.Timestamp
    session_date: str
    symbol: str
    setup: str
    direction: int           # +1 = LONG, -1 = SHORT
    ref_level_name: str
    ref_level_price: float
    stop_price_raw: float
    tp1_r: float
    tp2_r: float
    custom_tp1_price: Optional[float]
    custom_tp2_price: Optional[float]
    quality_score: float
    delta_z: float
    delta_pct: float
    rel_vol: float
    absorption_score: float
    prior_vah: float
    prior_poc: float
    prior_val: float
    rth_vwap: float


def _add_minutes_hhmm(hhmm: str, delta_minutes: int) -> str:
    h, m = map(int, hhmm.split(":"))
    total = h * 60 + m + delta_minutes
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"


def generate_amt_orderflow_signals(
    df: pd.DataFrame,
    symbol: str,
    rth_start: str,
    rth_end: str,
    cooldown_bars: int = 5,
    skip_ny_lunch: bool = True,
) -> List[TradeSignal]:
    """
    Scan enriched 5-minute intraday dataframe and emit high-conviction causal AMT + Order Flow signals.
    """
    signals: List[TradeSignal] = []
    if len(df) < 40:
        return signals

    warmup_mins = 15 if symbol == "MGC" else 25
    entry_start = _add_minutes_hhmm(rth_start, warmup_mins)
    entry_cutoff = _add_minutes_hhmm(rth_end, -40)

    ny_ts = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert("America/New_York")
    hhmm = ny_ts.dt.strftime("%H:%M").to_numpy()
    s_dates = df["session_date"].to_numpy()

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    atr = df["atr_14"].to_numpy(dtype=float)

    p_vah = df["prior_vah"].to_numpy(dtype=float)
    p_poc = df["prior_poc"].to_numpy(dtype=float)
    p_val = df["prior_val"].to_numpy(dtype=float)
    p_hi = df["prior_high"].to_numpy(dtype=float)
    p_lo = df["prior_low"].to_numpy(dtype=float)
    p_vaw = df["prior_va_width"].to_numpy(dtype=float)
    rth_open = df["rth_open"].to_numpy(dtype=float)

    vwap = df["rth_vwap"].to_numpy(dtype=float)
    vwap_sd = df["rth_vwap_sd"].to_numpy(dtype=float)
    ib_h = df["ib_high"].to_numpy(dtype=float)
    ib_l = df["ib_low"].to_numpy(dtype=float)

    delta = df["delta"].to_numpy(dtype=float)
    delta_pct = df["delta_pct"].to_numpy(dtype=float)
    delta_z = df["delta_z"].to_numpy(dtype=float)
    delta_sum_3 = df["delta_sum_3"].to_numpy(dtype=float)
    rel_vol = df["rel_vol"].to_numpy(dtype=float)
    abs_score = df["absorption_score"].to_numpy(dtype=float)
    up_wick = df["upper_wick_ratio"].to_numpy(dtype=float)
    lo_wick = df["lower_wick_ratio"].to_numpy(dtype=float)
    clv = df["clv"].to_numpy(dtype=float)
    bull_div = df["bull_cvd_div"].to_numpy(dtype=bool)
    bear_div = df["bear_cvd_div"].to_numpy(dtype=bool)

    cur_session = ""
    session_hi_so_far = -np.inf
    session_lo_so_far = np.inf
    used_80p_long = False
    used_80p_short = False
    last_sig_bar = -999

    for i in range(6, len(df) - 2):
        sd_str = str(s_dates[i])
        if sd_str != cur_session:
            cur_session = sd_str
            session_hi_so_far = h[i]
            session_lo_so_far = l[i]
            used_80p_long = False
            used_80p_short = False
        else:
            session_hi_so_far = max(session_hi_so_far, h[i])
            session_lo_so_far = min(session_lo_so_far, l[i])

        if not (entry_start <= hhmm[i] <= entry_cutoff):
            continue
        # Filter low-liquidity NY lunch chop (12:00-13:10 ET) on US Equity Index Futures
        if skip_ny_lunch and symbol in ("MES", "MNQ", "MYM", "M2K") and ("12:00" <= hhmm[i] <= "13:10"):
            continue
        if np.isnan(p_vah[i]) or np.isnan(vwap[i]) or atr[i] <= 0:
            continue
        if i - last_sig_bar < cooldown_bars:
            continue

        cur_atr = atr[i]
        vwap_slope_4 = vwap[i] - vwap[i - 4] if not np.isnan(vwap[i - 4]) else 0.0

        # =====================================================================
        # SETUP 1: Authentic Steidlmayer 80% Value Area Acceptance & Edge Retest
        # Market traded outside Prior VA early, accepted back inside VA (2+ bars),
        # and retests/holds near Prior VAH/VAL edge (within 0.85 ATR) with Order Flow rejection,
        # ensuring unobstructed >=1.2R runway to Prior POC magnet (never chasing middle of VA!).
        # =====================================================================
        if p_vaw[i] >= 2.5 * cur_atr and not np.isnan(rth_open[i]):
            opened_or_probed_above = (rth_open[i] > p_vah[i]) or (
                session_hi_so_far > p_vah[i] + 0.30 * cur_atr
            )
            near_vah_inside = (p_vah[i] - 0.85 * cur_atr) <= c[i] < p_vah[i]
            room_to_poc_short = (c[i] - p_poc[i]) >= 1.15 * cur_atr
            if (
                not used_80p_short
                and opened_or_probed_above
                and near_vah_inside
                and room_to_poc_short
                and c[i - 1] < p_vah[i]
                and h[i] >= p_vah[i] - 0.25 * cur_atr
                and delta[i] < 0
                and c[i] < o[i]
                and (delta_pct[i] <= -0.12 or delta_z[i] <= -0.65)
                and vwap_slope_4 <= 0.45 * cur_atr
            ):
                raw_stop = max(h[i], h[i - 1], p_vah[i]) + 0.38 * cur_atr
                risk_est = np.clip(raw_stop - c[i], 1.00 * cur_atr, 2.10 * cur_atr)
                stop_px = c[i] + risk_est
                tp1_px = min(p_poc[i], c[i] - 1.20 * risk_est)
                tp1_px = max(tp1_px, c[i] - 1.65 * risk_est)
                tp2_px = np.clip(p_val[i], c[i] - 3.00 * risk_est, c[i] - 2.20 * risk_est)
                signals.append(
                    TradeSignal(
                        bar_idx=i,
                        signal_time_ny=ny_ts.iloc[i],
                        session_date=sd_str,
                        symbol=symbol,
                        setup="80P_VA_ROTATION",
                        direction=-1,
                        ref_level_name="PRIOR_VAH",
                        ref_level_price=p_vah[i],
                        stop_price_raw=stop_px,
                        tp1_r=1.30,
                        tp2_r=2.45,
                        custom_tp1_price=tp1_px,
                        custom_tp2_price=tp2_px,
                        quality_score=float(abs(delta_z[i]) + rel_vol[i] + 0.4 * abs_score[i]),
                        delta_z=delta_z[i],
                        delta_pct=delta_pct[i],
                        rel_vol=rel_vol[i],
                        absorption_score=abs_score[i],
                        prior_vah=p_vah[i],
                        prior_poc=p_poc[i],
                        prior_val=p_val[i],
                        rth_vwap=vwap[i],
                    )
                )
                used_80p_short = True
                last_sig_bar = i
                continue

            opened_or_probed_below = (rth_open[i] < p_val[i]) or (
                session_lo_so_far < p_val[i] - 0.30 * cur_atr
            )
            near_val_inside = p_val[i] < c[i] <= (p_val[i] + 0.85 * cur_atr)
            room_to_poc_long = (p_poc[i] - c[i]) >= 1.15 * cur_atr
            if (
                not used_80p_long
                and opened_or_probed_below
                and near_val_inside
                and room_to_poc_long
                and c[i - 1] > p_val[i]
                and l[i] <= p_val[i] + 0.25 * cur_atr
                and delta[i] > 0
                and c[i] > o[i]
                and (delta_pct[i] >= 0.12 or delta_z[i] >= 0.65)
                and vwap_slope_4 >= -0.45 * cur_atr
            ):
                raw_stop = min(l[i], l[i - 1], p_val[i]) - 0.38 * cur_atr
                risk_est = np.clip(c[i] - raw_stop, 1.00 * cur_atr, 2.10 * cur_atr)
                stop_px = c[i] - risk_est
                tp1_px = max(p_poc[i], c[i] + 1.20 * risk_est)
                tp1_px = min(tp1_px, c[i] + 1.65 * risk_est)
                tp2_px = np.clip(p_vah[i], c[i] + 2.20 * risk_est, c[i] + 3.00 * risk_est)
                signals.append(
                    TradeSignal(
                        bar_idx=i,
                        signal_time_ny=ny_ts.iloc[i],
                        session_date=sd_str,
                        symbol=symbol,
                        setup="80P_VA_ROTATION",
                        direction=1,
                        ref_level_name="PRIOR_VAL",
                        ref_level_price=p_val[i],
                        stop_price_raw=stop_px,
                        tp1_r=1.30,
                        tp2_r=2.45,
                        custom_tp1_price=tp1_px,
                        custom_tp2_price=tp2_px,
                        quality_score=float(abs(delta_z[i]) + rel_vol[i] + 0.4 * abs_score[i]),
                        delta_z=delta_z[i],
                        delta_pct=delta_pct[i],
                        rel_vol=rel_vol[i],
                        absorption_score=abs_score[i],
                        prior_vah=p_vah[i],
                        prior_poc=p_poc[i],
                        prior_val=p_val[i],
                        rth_vwap=vwap[i],
                    )
                )
                used_80p_long = True
                last_sig_bar = i
                continue

        # =====================================================================
        # SETUP 2: Failed Auction Liquidity Sweep + High-Conviction Absorption Fade
        # Trade ONLY true resting stop-liquidity pools: Prior High/Low & Initial Balance High/Low!
        # (Never fade expanding VWAP±2SD trend bands; Prior VAH/VAL belong to Setups 1 & 3.)
        # =====================================================================
        res_candidates = [("PRIOR_HIGH", p_hi[i])]
        sup_candidates = [("PRIOR_LOW", p_lo[i])]
        if not np.isnan(ib_h[i]):
            res_candidates.append(("IB_HIGH", ib_h[i]))
            sup_candidates.append(("IB_LOW", ib_l[i]))

        fired_fade = False
        recent_hi = max(h[i], h[i - 1])
        not_runaway_bull = vwap_slope_4 <= 0.50 * cur_atr
        bear_absorption = (
            not_runaway_bull
            and delta[i] < 0
            and c[i] < o[i]
            and clv[i] <= -0.10
            and (delta_pct[i] <= -0.10 or delta_z[i] <= -0.55)
            and (
                (rel_vol[i] >= 1.10 and (up_wick[i] >= 0.26 or up_wick[i - 1] >= 0.30 or abs_score[i] >= 1.30))
                or bear_div[i]
            )
        )
        if bear_absorption:
            for lvl_name, lvl_px in res_candidates:
                if recent_hi >= lvl_px - 0.05 * cur_atr and (lvl_px - 0.90 * cur_atr) <= c[i] < lvl_px:
                    raw_stop = max(recent_hi, lvl_px) + 0.38 * cur_atr
                    risk_est = np.clip(raw_stop - c[i], 1.00 * cur_atr, 2.25 * cur_atr)
                    signals.append(
                        TradeSignal(
                            bar_idx=i,
                            signal_time_ny=ny_ts.iloc[i],
                            session_date=sd_str,
                            symbol=symbol,
                            setup="FAILED_AUCTION_ABSORPTION",
                            direction=-1,
                            ref_level_name=lvl_name,
                            ref_level_price=lvl_px,
                            stop_price_raw=c[i] + risk_est,
                            tp1_r=1.30,
                            tp2_r=2.50,
                            custom_tp1_price=None,
                            custom_tp2_price=None,
                            quality_score=float(abs(delta_z[i]) + rel_vol[i] + 0.5 * abs_score[i]),
                            delta_z=delta_z[i],
                            delta_pct=delta_pct[i],
                            rel_vol=rel_vol[i],
                            absorption_score=abs_score[i],
                            prior_vah=p_vah[i],
                            prior_poc=p_poc[i],
                            prior_val=p_val[i],
                            rth_vwap=vwap[i],
                        )
                    )
                    last_sig_bar = i
                    fired_fade = True
                    break
        if fired_fade:
            continue

        recent_lo = min(l[i], l[i - 1])
        not_runaway_bear = vwap_slope_4 >= -0.50 * cur_atr
        bull_absorption = (
            not_runaway_bear
            and delta[i] > 0
            and c[i] > o[i]
            and clv[i] >= 0.10
            and (delta_pct[i] >= 0.10 or delta_z[i] >= 0.55)
            and (
                (rel_vol[i] >= 1.10 and (lo_wick[i] >= 0.26 or lo_wick[i - 1] >= 0.30 or abs_score[i] >= 1.30))
                or bull_div[i]
            )
        )
        if bull_absorption:
            for lvl_name, lvl_px in sup_candidates:
                if recent_lo <= lvl_px + 0.05 * cur_atr and lvl_px < c[i] <= (lvl_px + 0.90 * cur_atr):
                    raw_stop = min(recent_lo, lvl_px) - 0.38 * cur_atr
                    risk_est = np.clip(c[i] - raw_stop, 1.00 * cur_atr, 2.25 * cur_atr)
                    signals.append(
                        TradeSignal(
                            bar_idx=i,
                            signal_time_ny=ny_ts.iloc[i],
                            session_date=sd_str,
                            symbol=symbol,
                            setup="FAILED_AUCTION_ABSORPTION",
                            direction=1,
                            ref_level_name=lvl_name,
                            ref_level_price=lvl_px,
                            stop_price_raw=c[i] - risk_est,
                            tp1_r=1.30,
                            tp2_r=2.50,
                            custom_tp1_price=None,
                            custom_tp2_price=None,
                            quality_score=float(abs(delta_z[i]) + rel_vol[i] + 0.5 * abs_score[i]),
                            delta_z=delta_z[i],
                            delta_pct=delta_pct[i],
                            rel_vol=rel_vol[i],
                            absorption_score=abs_score[i],
                            prior_vah=p_vah[i],
                            prior_poc=p_poc[i],
                            prior_val=p_val[i],
                            rth_vwap=vwap[i],
                        )
                    )
                    last_sig_bar = i
                    fired_fade = True
                    break
        if fired_fade:
            continue

        # =====================================================================
        # SETUP 3: Initiative Imbalance Breakout & Broken-Boundary Retest Drive
        # =====================================================================
        upper_b_name = "IB_HIGH" if (not np.isnan(ib_h[i]) and ib_h[i] >= p_vah[i]) else "PRIOR_VAH"
        upper_b = ib_h[i] if upper_b_name == "IB_HIGH" else p_vah[i]

        lower_b_name = "IB_LOW" if (not np.isnan(ib_l[i]) and ib_l[i] <= p_val[i]) else "PRIOR_VAL"
        lower_b = ib_l[i] if lower_b_name == "IB_LOW" else p_val[i]

        strong_bull_flow = (
            (delta_z[i] >= 1.10 or (delta_pct[i] >= 0.20 and rel_vol[i] >= 1.20))
            and delta_sum_3[i] > 0
            and clv[i] >= 0.30
            and c[i] > o[i]
            and c[i] > vwap[i]
            and vwap_slope_4 >= -0.05 * cur_atr
        )
        if strong_bull_flow and c[i] > upper_b:
            is_fresh_break = c[i - 1] <= upper_b and (c[i] - upper_b) <= 1.20 * cur_atr
            is_retest_hold = (
                c[i - 1] > upper_b
                and l[i] <= upper_b + 0.30 * cur_atr
                and (c[i] - upper_b) <= 1.10 * cur_atr
            )
            if is_fresh_break or is_retest_hold:
                raw_stop = min(l[i], upper_b) - 0.42 * cur_atr
                risk_est = np.clip(c[i] - raw_stop, 1.10 * cur_atr, 2.25 * cur_atr)
                signals.append(
                    TradeSignal(
                        bar_idx=i,
                        signal_time_ny=ny_ts.iloc[i],
                        session_date=sd_str,
                        symbol=symbol,
                        setup="IMBALANCE_BREAKOUT_DRIVE",
                        direction=1,
                        ref_level_name=upper_b_name,
                        ref_level_price=upper_b,
                        stop_price_raw=c[i] - risk_est,
                        tp1_r=1.30,
                        tp2_r=2.70,
                        custom_tp1_price=None,
                        custom_tp2_price=None,
                        quality_score=float(abs(delta_z[i]) + rel_vol[i]),
                        delta_z=delta_z[i],
                        delta_pct=delta_pct[i],
                        rel_vol=rel_vol[i],
                        absorption_score=abs_score[i],
                        prior_vah=p_vah[i],
                        prior_poc=p_poc[i],
                        prior_val=p_val[i],
                        rth_vwap=vwap[i],
                    )
                )
                last_sig_bar = i
                continue

        strong_bear_flow = (
            (delta_z[i] <= -1.10 or (delta_pct[i] <= -0.20 and rel_vol[i] >= 1.20))
            and delta_sum_3[i] < 0
            and clv[i] <= -0.30
            and c[i] < o[i]
            and c[i] < vwap[i]
            and vwap_slope_4 <= 0.05 * cur_atr
        )
        if strong_bear_flow and c[i] < lower_b:
            is_fresh_break = c[i - 1] >= lower_b and (lower_b - c[i]) <= 1.20 * cur_atr
            is_retest_hold = (
                c[i - 1] < lower_b
                and h[i] >= lower_b - 0.30 * cur_atr
                and (lower_b - c[i]) <= 1.10 * cur_atr
            )
            if is_fresh_break or is_retest_hold:
                raw_stop = max(h[i], lower_b) + 0.42 * cur_atr
                risk_est = np.clip(raw_stop - c[i], 1.10 * cur_atr, 2.25 * cur_atr)
                signals.append(
                    TradeSignal(
                        bar_idx=i,
                        signal_time_ny=ny_ts.iloc[i],
                        session_date=sd_str,
                        symbol=symbol,
                        setup="IMBALANCE_BREAKOUT_DRIVE",
                        direction=-1,
                        ref_level_name=lower_b_name,
                        ref_level_price=lower_b,
                        stop_price_raw=c[i] + risk_est,
                        tp1_r=1.30,
                        tp2_r=2.70,
                        custom_tp1_price=None,
                        custom_tp2_price=None,
                        quality_score=float(abs(delta_z[i]) + rel_vol[i]),
                        delta_z=delta_z[i],
                        delta_pct=delta_pct[i],
                        rel_vol=rel_vol[i],
                        absorption_score=abs_score[i],
                        prior_vah=p_vah[i],
                        prior_poc=p_poc[i],
                        prior_val=p_val[i],
                        rth_vwap=vwap[i],
                    )
                )
                last_sig_bar = i
                continue

    return signals
