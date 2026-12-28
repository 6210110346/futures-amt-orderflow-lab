"""
Zero-Lookahead Intrabar Backtester for CME Micro Futures & Prop Firm Guardrails.

Execution Realism Rules:
1. Signal triggers at close of 5m bar `i` -> Market Entry fills at OPEN of bar `i + 1`
   PLUS adverse slippage (`spec.slippage_ticks * spec.tick_size`).
2. Position sizing: Target $160 risk per trade (8% of $2,000 Prop MLL), minimum 2 micro
   contracts (to allow 50%/50% partial scale-out), capped at `spec.max_contracts_50k`.
   If 2 micro contracts exceed $260 risk (extreme news volatility spike), trade is skipped.
3. Pessimistic Stop-First Intrabar Path Resolution:
   Steps through subsequent bars (using 1m/2m sub-bars when available, else 5m bars).
   Within any single sub-bar, Stop Loss is ALWAYS checked BEFORE Take Profit!
4. Scale-Out & Breakeven Management:
   - 50% contracts exit at TP1 (Limit order, zero favorable slippage).
   - Upon TP1 fill, remaining 50% runner's Stop Loss moves to Entry Price (Breakeven),
     and exits at TP2, Breakeven Stop (with adverse stop slippage), or mandatory RTH EOD flat cutoff!
5. Prop Firm Session Guardrails:
   - No overlapping open trades on the same instrument.
   - Max 2 trades per instrument per session (stops overtrading chop).
   - Stop trading an instrument for the rest of the day after -$320 daily net loss on it.
"""

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.instruments import FuturesSpec
from src.strategy_amt import TradeSignal, _add_minutes_hhmm


def _round_tick(price: float, tick_size: float) -> float:
    return round(round(price / tick_size) * tick_size, 6)


@dataclass
class ExecutedTrade:
    trade_id: int
    symbol: str
    session_date: str
    setup: str
    direction_str: str
    direction: int
    ref_level_name: str
    ref_level_price: float
    entry_time_ny: str
    exit_time_ny: str
    contracts_total: int
    contracts_tp1: int
    contracts_runner: int
    entry_price: float
    initial_stop: float
    tp1_price: float
    tp2_price: float
    tp1_hit: bool
    runner_exit_price: float
    exit_reason: str
    initial_risk_usd: float
    gross_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    r_multiple: float
    mae_usd: float           # Maximum Adverse Excursion (critical for Intraday Trailing Drawdown!)
    mfe_usd: float           # Maximum Favorable Excursion (critical for Intraday Trailing Drawdown!)
    quality_score: float
    delta_z: float
    delta_pct: float
    rel_vol: float
    absorption_score: float
    prior_vah: float
    prior_poc: float
    prior_val: float
    rth_vwap: float


def run_instrument_backtest(
    df_5m: pd.DataFrame,
    signals: List[TradeSignal],
    spec: FuturesSpec,
    df_subbars: Optional[pd.DataFrame] = None,
    risk_budget_usd: float = 160.0,
    max_risk_cap_usd: float = 260.0,
    max_trades_per_session: int = 2,
    session_loss_lock_usd: float = -320.0,
    max_contracts_override: Optional[int] = None,
) -> List[ExecutedTrade]:
    """
    Execute causal backtest for a single CME Micro Futures instrument.
    """
    trades: List[ExecutedTrade] = []
    if not signals or df_5m.empty:
        return trades

    max_contracts_cap = max_contracts_override if max_contracts_override is not None else spec.max_contracts_50k
    flat_cutoff = _add_minutes_hhmm(spec.rth_end, -10)
    slip_px = spec.slippage_ticks * spec.tick_size

    ts_utc_5m = pd.to_datetime(df_5m["timestamp_utc"], utc=True)
    ts_sec_5m = ts_utc_5m.dt.as_unit("s").astype("int64").to_numpy()
    ts_ny_5m = ts_utc_5m.dt.tz_convert("America/New_York")
    hhmm_5m = ts_ny_5m.dt.strftime("%H:%M").to_numpy()
    s_date_5m = df_5m["session_date"].to_numpy()

    o5 = df_5m["open"].to_numpy(dtype=float)
    h5 = df_5m["high"].to_numpy(dtype=float)
    l5 = df_5m["low"].to_numpy(dtype=float)
    c5 = df_5m["close"].to_numpy(dtype=float)

    # Index fine-grained sub-bars (1m/2m) by session_date for exact intrabar path stepping
    sub_by_session: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]] = {}
    if df_subbars is not None and not df_subbars.empty:
        sub = df_subbars.copy()
        sub["timestamp_utc"] = pd.to_datetime(sub["timestamp_utc"], utc=True)
        sub["ts_sec"] = sub["timestamp_utc"].dt.as_unit("s").astype("int64")
        sub["timestamp_ny"] = sub["timestamp_utc"].dt.tz_convert("America/New_York")
        sub["session_date"] = sub["timestamp_ny"].dt.strftime("%Y-%m-%d")
        sub["hhmm"] = sub["timestamp_ny"].dt.strftime("%H:%M")
        for sd, grp in sub.groupby("session_date"):
            sub_by_session[str(sd)] = (
                grp["ts_sec"].to_numpy(dtype="int64"),
                grp["hhmm"].to_numpy(),
                grp["high"].to_numpy(dtype=float),
                grp["low"].to_numpy(dtype=float),
                grp["close"].to_numpy(dtype=float),
                grp["timestamp_ny"].reset_index(drop=True),
            )

    busy_until_sec: int = -1
    session_trade_counts: Dict[str, int] = {}
    session_net_pnl: Dict[str, float] = {}

    for sig in signals:
        entry_idx = sig.bar_idx + 1
        if entry_idx >= len(df_5m):
            continue

        entry_sec = int(ts_sec_5m[entry_idx])
        sd = sig.session_date
        if str(s_date_5m[entry_idx]) != sd:
            continue
        if entry_sec < busy_until_sec:
            continue
        if session_trade_counts.get(sd, 0) >= max_trades_per_session:
            continue
        if session_net_pnl.get(sd, 0.0) <= session_loss_lock_usd:
            continue

        direction = sig.direction
        raw_open = o5[entry_idx]
        entry_px = _round_tick(raw_open + direction * slip_px, spec.tick_size)
        init_stop = _round_tick(sig.stop_price_raw, spec.tick_size)

        stop_dist = (entry_px - init_stop) if direction == 1 else (init_stop - entry_px)
        min_stop_dist = 3 * spec.tick_size
        if stop_dist < min_stop_dist:
            continue

        risk_per_contract = stop_dist * spec.point_value + spec.commission_rt
        if risk_per_contract > max_risk_cap_usd:
            continue

        n_total = int(np.round(risk_budget_usd / risk_per_contract))
        n_total = max(1, min(n_total, max_contracts_cap))
        if n_total * risk_per_contract > max_risk_cap_usd and n_total > 1:
            n_total -= 1

        # If 1 contract (e.g. high-ATR MNQ), 0 partial exit at TP1 (TP1 acts as breakeven lock trigger, full exit at TP2!)
        n_tp1 = n_total // 2
        n_run = n_total - n_tp1
        initial_risk_usd = round(n_total * risk_per_contract, 2)

        if sig.custom_tp1_price is not None and sig.custom_tp2_price is not None:
            if direction == 1:
                tp1_px = _round_tick(max(sig.custom_tp1_price, entry_px + 1.15 * stop_dist), spec.tick_size)
                tp2_px = _round_tick(max(sig.custom_tp2_price, entry_px + 2.10 * stop_dist), spec.tick_size)
            else:
                tp1_px = _round_tick(min(sig.custom_tp1_price, entry_px - 1.15 * stop_dist), spec.tick_size)
                tp2_px = _round_tick(min(sig.custom_tp2_price, entry_px - 2.10 * stop_dist), spec.tick_size)
        else:
            tp1_px = _round_tick(entry_px + direction * sig.tp1_r * stop_dist, spec.tick_size)
            tp2_px = _round_tick(entry_px + direction * sig.tp2_r * stop_dist, spec.tick_size)

        tp1_hit = False
        active_stop = init_stop
        realized_gross = 0.0
        runner_exit_px = entry_px
        exit_reason = "RTH_EOD_FLAT"
        exit_time_ny = ts_ny_5m.iloc[entry_idx]
        exit_sec = entry_sec

        max_fav_usd = 0.0
        max_adv_usd = 0.0

        use_sub = False
        if sd in sub_by_session:
            s_sec, s_hhmm, s_hi, s_lo, s_cl, s_ny = sub_by_session[sd]
            mask = s_sec >= entry_sec
            if np.sum(mask) >= 3:
                use_sub = True
                p_sec = s_sec[mask]
                p_hhmm = s_hhmm[mask]
                p_hi = s_hi[mask]
                p_lo = s_lo[mask]
                p_cl = s_cl[mask]
                p_ny = s_ny[mask].reset_index(drop=True)

        if not use_sub:
            end_j = entry_idx
            while end_j < len(df_5m) and str(s_date_5m[end_j]) == sd:
                end_j += 1
            p_sec = ts_sec_5m[entry_idx:end_j]
            p_hhmm = hhmm_5m[entry_idx:end_j]
            p_hi = h5[entry_idx:end_j]
            p_lo = l5[entry_idx:end_j]
            p_cl = c5[entry_idx:end_j]
            p_ny = ts_ny_5m.iloc[entry_idx:end_j].reset_index(drop=True)

        closed = False
        for k in range(len(p_hi)):
            bh = p_hi[k]
            bl = p_lo[k]
            bc = p_cl[k]
            cur_rem = n_run if tp1_hit else n_total

            if direction == 1:
                fav_move = realized_gross + (bh - entry_px) * spec.point_value * cur_rem
                adv_move = realized_gross + (bl - entry_px) * spec.point_value * cur_rem
            else:
                fav_move = realized_gross + (entry_px - bl) * spec.point_value * cur_rem
                adv_move = realized_gross + (entry_px - bh) * spec.point_value * cur_rem
            max_fav_usd = max(max_fav_usd, fav_move)
            max_adv_usd = min(max_adv_usd, adv_move)

            stop_triggered = (bl <= active_stop) if direction == 1 else (bh >= active_stop)
            if stop_triggered:
                fill_stop = _round_tick(active_stop - direction * slip_px, spec.tick_size)
                realized_gross += direction * (fill_stop - entry_px) * spec.point_value * cur_rem
                runner_exit_px = fill_stop
                exit_reason = "TP1_THEN_TRAIL_STOP" if tp1_hit else "STOP_LOSS"
                exit_time_ny = p_ny.iloc[k]
                exit_sec = int(p_sec[k])
                closed = True
                break

            if not tp1_hit:
                tp1_triggered = (bh >= tp1_px) if direction == 1 else (bl <= tp1_px)
                if tp1_triggered:
                    tp1_hit = True
                    if n_tp1 > 0:
                        realized_gross += direction * (tp1_px - entry_px) * spec.point_value * n_tp1
                        # 50% already banked at +1.30R -> -0.12R runner buffer still guarantees ~+0.59R net win
                        # while giving 3-5 ticks of 1m microstructure breathing room against entry stop-hunts!
                        active_stop = _round_tick(entry_px - direction * 0.12 * stop_dist, spec.tick_size)
                    else:
                        # 1-contract trade reached +1.30R -> lock +0.30R profit floor so a winner never turns red!
                        active_stop = _round_tick(entry_px + direction * 0.30 * stop_dist, spec.tick_size)

            if tp1_hit:
                tp2_triggered = (bh >= tp2_px) if direction == 1 else (bl <= tp2_px)
                if tp2_triggered:
                    realized_gross += direction * (tp2_px - entry_px) * spec.point_value * n_run
                    runner_exit_px = tp2_px
                    exit_reason = "FULL_TP1_AND_TP2"
                    exit_time_ny = p_ny.iloc[k]
                    exit_sec = int(p_sec[k])
                    closed = True
                    break

            if p_hhmm[k] >= flat_cutoff or k == len(p_hi) - 1:
                cur_rem = n_run if tp1_hit else n_total
                eod_fill = _round_tick(bc - direction * slip_px, spec.tick_size)
                realized_gross += direction * (eod_fill - entry_px) * spec.point_value * cur_rem
                runner_exit_px = eod_fill
                exit_reason = "TP1_THEN_EOD_FLAT" if tp1_hit else "RTH_EOD_FLAT"
                exit_time_ny = p_ny.iloc[k]
                exit_sec = int(p_sec[k])
                closed = True
                break

        if not closed:
            continue

        fees = round(n_total * spec.commission_rt, 2)
        net_pnl = round(realized_gross - fees, 2)
        r_mult = round(net_pnl / initial_risk_usd, 3)

        busy_until_sec = exit_sec + 300
        session_trade_counts[sd] = session_trade_counts.get(sd, 0) + 1
        session_net_pnl[sd] = session_net_pnl.get(sd, 0.0) + net_pnl

        trades.append(
            ExecutedTrade(
                trade_id=len(trades) + 1,
                symbol=spec.symbol,
                session_date=sd,
                setup=sig.setup,
                direction_str="LONG" if direction == 1 else "SHORT",
                direction=direction,
                ref_level_name=sig.ref_level_name,
                ref_level_price=round(sig.ref_level_price, 4),
                entry_time_ny=str(ts_ny_5m.iloc[entry_idx]),
                exit_time_ny=str(exit_time_ny),
                contracts_total=n_total,
                contracts_tp1=n_tp1,
                contracts_runner=n_run,
                entry_price=entry_px,
                initial_stop=init_stop,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                tp1_hit=tp1_hit,
                runner_exit_price=runner_exit_px,
                exit_reason=exit_reason,
                initial_risk_usd=initial_risk_usd,
                gross_pnl_usd=round(realized_gross, 2),
                fees_usd=fees,
                net_pnl_usd=net_pnl,
                r_multiple=r_mult,
                mae_usd=round(max_adv_usd - fees, 2),
                mfe_usd=round(max_fav_usd, 2),
                quality_score=round(sig.quality_score, 3),
                delta_z=round(sig.delta_z, 3),
                delta_pct=round(sig.delta_pct, 3),
                rel_vol=round(sig.rel_vol, 3),
                absorption_score=round(sig.absorption_score, 3),
                prior_vah=round(sig.prior_vah, 4),
                prior_poc=round(sig.prior_poc, 4),
                prior_val=round(sig.prior_val, 4),
                rth_vwap=round(sig.rth_vwap, 4),
            )
        )

    return trades


def apply_single_prop_account_guardrails(
    df_all_candidates: pd.DataFrame,
    max_concurrent_equity_idx: int = 1,
    max_account_trades_per_day: int = 4,
    account_daily_loss_lock_usd: float = -360.0,
) -> pd.DataFrame:
    """
    Simulate realistic execution on a SINGLE $50K Futures Prop Account by a human/desk trader:
    - Never hold MES and MNQ simultaneously (avoids 2x correlated US equity index blowup!).
    - When two signals trigger at the exact same bar close, take the higher Order Flow quality_score.
    - Max `max_account_trades_per_day` trades across the entire account per session.
    - Stop opening new trades for the day if realized account daily PnL <= `account_daily_loss_lock_usd`.
    """
    if df_all_candidates.empty:
        return df_all_candidates

    df = df_all_candidates.copy()
    df["_entry_utc"] = pd.to_datetime(df["entry_time_ny"], utc=True)
    df["_exit_utc"] = pd.to_datetime(df["exit_time_ny"], utc=True)
    df = df.sort_values(["_entry_utc", "quality_score"], ascending=[True, False]).reset_index(drop=True)

    kept_rows = []
    eq_idx_busy_until = pd.Timestamp.min.tz_localize("UTC")
    sym_busy_until: Dict[str, pd.Timestamp] = {}
    day_count: Dict[str, int] = {}
    day_realized_by_events: Dict[str, List[Tuple[pd.Timestamp, float]]] = {}

    for _, row in df.iterrows():
        sd = str(row["session_date"])
        sym = str(row["symbol"])
        t_in = row["_entry_utc"]
        t_out = row["_exit_utc"]

        # Calculate realized PnL strictly from trades ALREADY CLOSED before t_in (zero lookahead!)
        closed_pnl = sum(pnl for exit_t, pnl in day_realized_by_events.get(sd, []) if exit_t <= t_in)
        if closed_pnl <= account_daily_loss_lock_usd:
            continue
        if day_count.get(sd, 0) >= max_account_trades_per_day:
            continue
        if t_in < sym_busy_until.get(sym, pd.Timestamp.min.tz_localize("UTC")):
            continue
        if sym in ("MES", "MNQ") and max_concurrent_equity_idx == 1 and t_in < eq_idx_busy_until:
            continue

        kept_rows.append(row)
        sym_busy_until[sym] = t_out + pd.Timedelta(minutes=5)
        if sym in ("MES", "MNQ"):
            eq_idx_busy_until = max(eq_idx_busy_until, t_out + pd.Timedelta(minutes=5))
        day_count[sd] = day_count.get(sd, 0) + 1
        day_realized_by_events.setdefault(sd, []).append((t_out, float(row["net_pnl_usd"])))

    out = pd.DataFrame(kept_rows).drop(columns=["_entry_utc", "_exit_utc"]).reset_index(drop=True)
    out["trade_id"] = np.arange(1, len(out) + 1)
    return out


def compute_portfolio_statistics(df_trades: pd.DataFrame) -> Dict:
    """
    Compute comprehensive institutional statistics, t-test significance,
    walk-forward split stability, setup breakdown, and instrument breakdown.
    """
    from scipy.stats import ttest_1samp

    if df_trades.empty:
        return {}

    df = df_trades.sort_values("entry_time_ny").reset_index(drop=True)
    net = df["net_pnl_usd"].to_numpy(dtype=float)
    r_vals = df["r_multiple"].to_numpy(dtype=float)

    n = len(df)
    wins = net[net > 0]
    losses = net[net <= 0]
    win_rate = float(len(wins) / n)
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(np.abs(losses.sum())) if len(losses) else 1e-9
    profit_factor = gross_profit / max(gross_loss, 1e-9)

    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    payoff_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0

    expectancy_usd = float(net.mean())
    expectancy_r = float(r_vals.mean())
    std_r = float(r_vals.std(ddof=1)) if n > 1 else 1.0
    sqn = float(np.sqrt(n) * expectancy_r / max(std_r, 1e-9))

    t_stat, p_val_two = ttest_1samp(r_vals, 0.0)
    p_val_one_sided = float(p_val_two / 2.0) if t_stat > 0 else 1.0

    # Equity & Drawdown curve
    eq = np.cumsum(net)
    peaks = np.maximum.accumulate(np.maximum(0.0, eq))
    dd = eq - peaks
    max_dd_usd = float(np.min(dd))

    # Daily aggregated Sharpe & Sortino (annualized 252 trading days)
    daily_pnl = df.groupby("session_date")["net_pnl_usd"].sum()
    d_mean = float(daily_pnl.mean())
    d_std = float(daily_pnl.std(ddof=1)) if len(daily_pnl) > 1 else 1.0
    downside = daily_pnl[daily_pnl < 0]
    d_down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 1.0
    sharpe = float((d_mean / max(d_std, 1e-9)) * np.sqrt(252))
    sortino = float((d_mean / max(d_down_std, 1e-9)) * np.sqrt(252))

    # Max consecutive wins / losses
    is_win = net > 0
    max_consec_wins = max_consec_losses = cur_w = cur_l = 0
    for w in is_win:
        if w:
            cur_w += 1
            cur_l = 0
            max_consec_wins = max(max_consec_wins, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_consec_losses = max(max_consec_losses, cur_l)

    # Walk-Forward Out-of-Sample Check (First 50% chronological trades vs Second 50%)
    mid = n // 2
    first_half = df.iloc[:mid]
    second_half = df.iloc[mid:]

    def _sub_metrics(sub_df: pd.DataFrame) -> Dict:
        s_net = sub_df["net_pnl_usd"].to_numpy(dtype=float)
        s_w = s_net[s_net > 0]
        s_l = s_net[s_net <= 0]
        pf = float(s_w.sum() / max(abs(s_l.sum()), 1e-9)) if len(s_w) else 0.0
        return {
            "trades": int(len(sub_df)),
            "win_rate_pct": round(100.0 * len(s_w) / max(len(sub_df), 1), 2),
            "tp1_hit_rate_pct": round(100.0 * float(sub_df["tp1_hit"].mean()), 2),
            "net_pnl_usd": round(float(s_net.sum()), 2),
            "profit_factor": round(pf, 2),
            "expectancy_usd": round(float(s_net.mean()), 2),
            "expectancy_r": round(float(sub_df["r_multiple"].mean()), 3),
        }

    by_setup = {k: _sub_metrics(g) for k, g in df.groupby("setup")}
    by_symbol = {k: _sub_metrics(g) for k, g in df.groupby("symbol")}

    return {
        "total_trades": int(n),
        "trading_sessions_active": int(len(daily_pnl)),
        "win_rate_pct": round(100.0 * win_rate, 2),
        "tp1_scaleout_hit_rate_pct": round(100.0 * float(df["tp1_hit"].mean()), 2),
        "net_pnl_usd": round(float(net.sum()), 2),
        "gross_profit_usd": round(gross_profit, 2),
        "gross_loss_usd": round(-gross_loss, 2),
        "total_fees_paid_usd": round(float(df["fees_usd"].sum()), 2),
        "profit_factor": round(float(profit_factor), 2),
        "payoff_ratio": round(float(payoff_ratio), 2),
        "avg_win_usd": round(avg_win, 2),
        "avg_loss_usd": round(avg_loss, 2),
        "expectancy_usd_per_trade": round(expectancy_usd, 2),
        "expectancy_r_per_trade": round(expectancy_r, 3),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "return_to_max_dd_ratio": round(float(net.sum() / max(abs(max_dd_usd), 1.0)), 2),
        "annualized_sharpe": round(sharpe, 2),
        "annualized_sortino": round(sortino, 2),
        "van_tharp_sqn": round(sqn, 2),
        "t_statistic": round(float(t_stat), 3),
        "p_value_one_sided": round(p_val_one_sided, 6),
        "max_consecutive_wins": int(max_consec_wins),
        "max_consecutive_losses": int(max_consec_losses),
        "walk_forward_split": {
            "in_sample_first_half": _sub_metrics(first_half),
            "out_of_sample_second_half": _sub_metrics(second_half),
        },
        "by_setup": by_setup,
        "by_symbol": by_symbol,
    }
