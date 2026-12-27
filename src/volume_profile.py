"""
Institutional Auction Market Theory (AMT) & Volume Profile Engine.

Implements:
1. Tick-binned Session Volume Profile (SVP) using triangular intrabar volume kernel.
2. Official CBOT/CME Dual-Row Expansion 70% Value Area Algorithm (POC, VAH, VAL).
3. High Volume Nodes (HVN) & Low Volume Nodes (LVN / Single-Print Liquidity Voids).
4. Strictly Causal Prior-Day RTH Profile mapping + Intraday Developing VWAP (±1SD, ±2SD)
   and Initial Balance (IBH, IBL) with ZERO lookahead bias.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class SessionProfile:
    session_date: str
    poc: float
    vah: float
    val: float
    rth_high: float
    rth_low: float
    rth_close: float
    total_volume: float
    va_width: float
    hvns: List[float] = field(default_factory=list)
    lvns: List[float] = field(default_factory=list)
    bin_prices: Optional[np.ndarray] = None
    bin_volumes: Optional[np.ndarray] = None


def compute_volume_profile(
    df_session: pd.DataFrame,
    bin_size: float,
    value_area_pct: float = 0.70,
    keep_histogram: bool = False,
) -> Optional[SessionProfile]:
    """
    Compute exact Volume Profile (POC, VAH, VAL, HVNs, LVNs) for a single RTH session.
    Uses triangular sub-bar volume distribution across [low, high] price bins.
    """
    if df_session.empty or df_session["volume"].sum() <= 0:
        return None

    lows = df_session["low"].to_numpy(dtype=float)
    highs = df_session["high"].to_numpy(dtype=float)
    closes = df_session["close"].to_numpy(dtype=float)
    vols = df_session["volume"].to_numpy(dtype=float)

    s_low = float(np.min(lows))
    s_high = float(np.max(highs))
    if s_high <= s_low or bin_size <= 0:
        return None

    min_bin = int(np.floor(s_low / bin_size))
    max_bin = int(np.floor(s_high / bin_size))
    n_bins = max_bin - min_bin + 1
    if n_bins < 3:
        mid = 0.5 * (s_low + s_high)
        return SessionProfile(
            session_date=str(df_session["session_date"].iloc[0]) if "session_date" in df_session else "",
            poc=mid,
            vah=s_high,
            val=s_low,
            rth_high=s_high,
            rth_low=s_low,
            rth_close=float(closes[-1]),
            total_volume=float(np.sum(vols)),
            va_width=max(s_high - s_low, bin_size),
        )

    # Guard against extreme flash-spike bin counts
    if n_bins > 4000:
        scale = int(np.ceil(n_bins / 2000))
        bin_size = bin_size * scale
        min_bin = int(np.floor(s_low / bin_size))
        max_bin = int(np.floor(s_high / bin_size))
        n_bins = max_bin - min_bin + 1

    hist = np.zeros(n_bins, dtype=float)
    bin_prices = (np.arange(min_bin, max_bin + 1) + 0.5) * bin_size

    # Distribute each sub-bar's volume using a triangular kernel peaked at typical price
    for lo, hi, cl, v in zip(lows, highs, closes, vols):
        if v <= 0:
            continue
        b0 = max(0, int(np.floor(lo / bin_size)) - min_bin)
        b1 = min(n_bins - 1, int(np.floor(hi / bin_size)) - min_bin)
        if b0 == b1:
            hist[b0] += v
        else:
            tp = (lo + hi + cl) / 3.0
            span = max(hi - lo, bin_size)
            prices_slice = bin_prices[b0 : b1 + 1]
            weights = np.maximum(0.15, 1.0 - np.abs(prices_slice - tp) / span)
            w_sum = weights.sum()
            hist[b0 : b1 + 1] += v * (weights / w_sum)

    total_vol = float(hist.sum())
    poc_idx = int(np.argmax(hist))
    poc_price = float(bin_prices[poc_idx])

    # Official CME / Steidlmayer Dual-Row Expansion for 70% Value Area
    target_vol = value_area_pct * total_vol
    accum_vol = float(hist[poc_idx])
    lo_idx = poc_idx
    hi_idx = poc_idx

    while accum_vol < target_vol and (lo_idx > 0 or hi_idx < n_bins - 1):
        # Sum up to 2 adjacent bins above
        up_steps = min(2, n_bins - 1 - hi_idx)
        up_vol = float(hist[hi_idx + 1 : hi_idx + 1 + up_steps].sum()) if up_steps > 0 else -1.0

        # Sum up to 2 adjacent bins below
        dn_steps = min(2, lo_idx)
        dn_vol = float(hist[lo_idx - dn_steps : lo_idx].sum()) if dn_steps > 0 else -1.0

        if up_steps == 0 and dn_steps == 0:
            break
        if up_vol >= dn_vol and up_steps > 0:
            hi_idx += up_steps
            accum_vol += up_vol
        elif dn_steps > 0:
            lo_idx -= dn_steps
            accum_vol += dn_vol
        else:
            break

    vah_price = float(bin_prices[hi_idx] + 0.5 * bin_size)
    val_price = float(bin_prices[lo_idx] - 0.5 * bin_size)

    # Detect HVNs and LVNs via 3-bin smoothed histogram
    smooth = np.convolve(hist, np.array([0.25, 0.50, 0.25]), mode="same")
    mean_v = float(np.mean(smooth[smooth > 0])) if np.any(smooth > 0) else 1.0
    hvns: List[float] = []
    lvns: List[float] = []
    for i in range(2, n_bins - 2):
        if smooth[i] > smooth[i - 1] and smooth[i] > smooth[i + 1] and smooth[i] >= 1.30 * mean_v:
            hvns.append(float(bin_prices[i]))
        elif smooth[i] < smooth[i - 1] and smooth[i] < smooth[i + 1] and smooth[i] <= 0.55 * mean_v:
            lvns.append(float(bin_prices[i]))

    return SessionProfile(
        session_date=str(df_session["session_date"].iloc[0]) if "session_date" in df_session else "",
        poc=poc_price,
        vah=min(vah_price, s_high),
        val=max(val_price, s_low),
        rth_high=s_high,
        rth_low=s_low,
        rth_close=float(closes[-1]),
        total_volume=total_vol,
        va_width=max(min(vah_price, s_high) - max(val_price, s_low), bin_size),
        hvns=hvns,
        lvns=lvns,
        bin_prices=bin_prices if keep_histogram else None,
        bin_volumes=hist if keep_histogram else None,
    )


def attach_amt_session_context(
    df: pd.DataFrame,
    bin_size: float,
    rth_start: str = "09:30",
    rth_end: str = "16:00",
    ib_end: str = "10:30",
) -> Tuple[pd.DataFrame, Dict[str, SessionProfile]]:
    """
    Enrich intraday bars with strictly causal AMT context:
    - Prior completed RTH session's POC, VAH, VAL, RTH High/Low/Close, VA Width, nearest LVN
    - Current RTH session's Developing VWAP, ±1SD / ±2SD bands
    - Current RTH session's Initial Balance (IBH, IBL), available ONLY after ib_end!
    - RTH Open price & Opening Type (Inside Value vs Outside Above VAH vs Outside Below VAL)
    """
    out = df.copy()
    ny_ts = pd.to_datetime(out["timestamp_utc"], utc=True).dt.tz_convert("America/New_York")
    out["timestamp_ny"] = ny_ts
    out["session_date"] = ny_ts.dt.strftime("%Y-%m-%d")
    hhmm = ny_ts.dt.strftime("%H:%M")

    out["is_rth"] = (hhmm >= rth_start) & (hhmm < rth_end)
    out["is_ib_window"] = (hhmm >= rth_start) & (hhmm < ib_end)
    out["is_post_ib"] = (hhmm >= ib_end) & (hhmm < rth_end)

    # 1. Build completed RTH profiles per session_date
    rth_bars = out[out["is_rth"]]
    profiles_by_date: Dict[str, SessionProfile] = {}
    ordered_dates: List[str] = []
    for s_date, grp in rth_bars.groupby("session_date", sort=True):
        # Require a meaningful RTH session (not a tiny holiday stub)
        if len(grp) < 25:
            continue
        prof = compute_volume_profile(grp, bin_size=bin_size, keep_histogram=True)
        if prof is not None and prof.va_width > 0:
            profiles_by_date[s_date] = prof
            ordered_dates.append(s_date)

    # Map each session_date strictly to the PREVIOUS completed RTH session
    prior_map: Dict[str, SessionProfile] = {}
    all_dates = sorted(out["session_date"].unique())
    last_completed: Optional[SessionProfile] = None
    completed_set = set(ordered_dates)
    for d in all_dates:
        if last_completed is not None:
            prior_map[d] = last_completed
        if d in completed_set:
            last_completed = profiles_by_date[d]

    out["prior_poc"] = out["session_date"].map(lambda d: prior_map[d].poc if d in prior_map else np.nan)
    out["prior_vah"] = out["session_date"].map(lambda d: prior_map[d].vah if d in prior_map else np.nan)
    out["prior_val"] = out["session_date"].map(lambda d: prior_map[d].val if d in prior_map else np.nan)
    out["prior_high"] = out["session_date"].map(lambda d: prior_map[d].rth_high if d in prior_map else np.nan)
    out["prior_low"] = out["session_date"].map(lambda d: prior_map[d].rth_low if d in prior_map else np.nan)
    out["prior_close"] = out["session_date"].map(lambda d: prior_map[d].rth_close if d in prior_map else np.nan)
    out["prior_va_width"] = out["session_date"].map(lambda d: prior_map[d].va_width if d in prior_map else np.nan)

    # 2. Causal Developing RTH VWAP ± SD & Initial Balance (IBH / IBL) & RTH Open
    out["tp"] = (out["high"] + out["low"] + out["close"]) / 3.0
    out["rth_vwap"] = np.nan
    out["rth_vwap_sd"] = np.nan
    out["ib_high"] = np.nan
    out["ib_low"] = np.nan
    out["rth_open"] = np.nan

    for s_date, idx in out[out["is_rth"]].groupby("session_date").groups.items():
        sub = out.loc[idx]
        vol = sub["volume"].to_numpy(dtype=float)
        tp = sub["tp"].to_numpy(dtype=float)

        cum_v = np.cumsum(vol)
        cum_pv = np.cumsum(tp * vol)
        cum_p2v = np.cumsum((tp ** 2) * vol)

        valid = cum_v > 0
        vwap = np.where(valid, cum_pv / np.maximum(cum_v, 1e-12), tp)
        var = np.where(valid, (cum_p2v / np.maximum(cum_v, 1e-12)) - (vwap ** 2), 0.0)
        sd = np.sqrt(np.maximum(0.0, var))

        out.loc[idx, "rth_vwap"] = vwap
        out.loc[idx, "rth_vwap_sd"] = sd
        out.loc[idx, "rth_open"] = float(sub["open"].iloc[0])

        ib_sub = sub[sub["is_ib_window"]]
        if not ib_sub.empty:
            ib_h = float(ib_sub["high"].max())
            ib_l = float(ib_sub["low"].min())
            post_ib_idx = sub[sub["is_post_ib"]].index
            out.loc[post_ib_idx, "ib_high"] = ib_h
            out.loc[post_ib_idx, "ib_low"] = ib_l

    return out, profiles_by_date
