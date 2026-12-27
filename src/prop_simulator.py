"""
2026 Futures Prop Firm Evaluation & Funded Account Simulator + Fast 10,000-Path Monte Carlo.

Accurately models EVERY subtle prop firm failure & target-expansion mechanic:
1. EOD Trailing Drawdown (Topstep $50K / MFFU Rapid EOD $50K / Tradeify Growth $50K):
   - Starts at `account_size - max_loss_limit` ($48,000 on $50K).
   - Watched in REAL TIME intraday (if `balance_before_trade + trade_mae_usd <= mll_line`, account breaches!).
   - Updates upward ONLY at End-of-Day based on closed EOD high-water mark, and LOCKS at
     starting balance ($50,000) so profits above $52,000 build pure buffer!
2. Intraday Trailing Drawdown (Apex $50K Intraday):
   - Trails highest UNREALIZED open equity (`balance_before_trade + trade_mfe_usd`) in real time!
   - Even if a winning trade reaches +$450 unrealized (MFE) and closes at +$150, the drawdown floor
     ratcheted up by +$450! Locks at `account_size + $100` ($50,100).
3. Consistency Target Rule (Topstep 55% / MFFU 50%):
   - Not an account failure, but if `max_daily_profit > consistency_cap_pct * current_total_profit`,
     the effective profit target expands to `max_daily_profit / consistency_cap_pct`!
"""

from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.instruments import PROP_FIRM_PLANS, PropFirmPlan

DayArray = List[Tuple[float, float, float]]  # List of (net_pnl, mae_usd, mfe_usd) tuples per day


def _to_fast_days(days_input: Sequence[Union[pd.DataFrame, DayArray]]) -> List[DayArray]:
    fast: List[DayArray] = []
    for d in days_input:
        if isinstance(d, pd.DataFrame):
            rows = list(
                zip(
                    d["net_pnl_usd"].to_numpy(dtype=float).tolist(),
                    d["mae_usd"].to_numpy(dtype=float).tolist(),
                    d["mfe_usd"].to_numpy(dtype=float).tolist(),
                )
            )
            fast.append(rows)
        else:
            fast.append(d)
    return fast


def simulate_single_prop_evaluation(
    sampled_days: Sequence[Union[pd.DataFrame, DayArray]],
    plan: PropFirmPlan,
    risk_scale: float = 1.0,
) -> Dict:
    """
    Simulate one complete Prop Firm Evaluation trajectory day-by-day and trade-by-trade.
    Accepts either DataFrames or pre-extracted fast tuple lists.
    """
    fast_days = _to_fast_days(sampled_days)
    start_bal = plan.account_size
    balance = start_bal
    eod_high_water = start_bal
    intraday_high_water = start_bal
    mll_floor = start_bal - plan.max_loss_limit
    is_eod = plan.drawdown_type == "EOD_TRAILING"
    lock_ceiling = start_bal if is_eod else (start_bal + 100.0)
    dll = plan.daily_loss_limit
    cons_cap = plan.consistency_cap_pct

    best_day = 0.0
    trades_count = 0
    days_count = 0

    for day_trades in fast_days:
        days_count += 1
        day_pnl = 0.0

        for net_raw, mae_raw, mfe_raw in day_trades:
            if dll > 0 and day_pnl <= -dll:
                break

            trades_count += 1
            net_pnl = net_raw * risk_scale
            mae_pnl = mae_raw * risk_scale
            mfe_pnl = mfe_raw * risk_scale

            if balance + mae_pnl <= mll_floor:
                return {
                    "passed": False,
                    "breached": True,
                    "days": days_count,
                    "trades": trades_count,
                    "final_profit": round(balance + mae_pnl - start_bal, 2),
                }

            if not is_eod:
                peak_open_eq = balance + max(mfe_pnl, net_pnl, 0.0)
                if peak_open_eq > intraday_high_water:
                    intraday_high_water = peak_open_eq
                    new_floor = intraday_high_water - plan.max_loss_limit
                    if new_floor > lock_ceiling:
                        new_floor = lock_ceiling
                    if new_floor > mll_floor:
                        mll_floor = new_floor

                if balance + net_pnl <= mll_floor:
                    return {
                        "passed": False,
                        "breached": True,
                        "days": days_count,
                        "trades": trades_count,
                        "final_profit": round(balance + net_pnl - start_bal, 2),
                    }

            balance += net_pnl
            day_pnl += net_pnl

        if day_pnl > best_day:
            best_day = day_pnl

        if is_eod and balance > eod_high_water:
            eod_high_water = balance
            new_floor = eod_high_water - plan.max_loss_limit
            if new_floor > lock_ceiling:
                new_floor = lock_ceiling
            if new_floor > mll_floor:
                mll_floor = new_floor

        total_profit = balance - start_bal
        required_target = plan.profit_target
        if cons_cap < 1.0 and best_day > 0:
            expanded = best_day / cons_cap
            if expanded > required_target:
                required_target = expanded

        if total_profit >= required_target and days_count >= 2:
            return {
                "passed": True,
                "breached": False,
                "days": days_count,
                "trades": trades_count,
                "final_profit": round(total_profit, 2),
            }

    return {
        "passed": False,
        "breached": False,
        "days": days_count,
        "trades": trades_count,
        "final_profit": round(balance - start_bal, 2),
    }


def run_prop_firm_monte_carlo(
    df_trades: pd.DataFrame,
    n_simulations: int = 10_000,
    max_eval_days: int = 60,
    seed: int = 42,
) -> Dict:
    """
    Run ultra-fast 10,000-path Bootstrap Block-by-Day Monte Carlo across all 2026 Prop Firm plans
    and across multiple risk-scaling multipliers.
    """
    rng = np.random.default_rng(seed)
    df_sorted = df_trades.sort_values("entry_time_ny").reset_index(drop=True)
    raw_day_groups = [grp for _, grp in df_sorted.groupby("session_date", sort=True)]
    fast_day_groups = _to_fast_days(raw_day_groups)
    day_sums = [sum(t[0] for t in d) for d in fast_day_groups]
    n_unique_days = len(fast_day_groups)

    results: Dict[str, Dict] = {}

    for plan_id, plan in PROP_FIRM_PLANS.items():
        chron_res = simulate_single_prop_evaluation(fast_day_groups, plan, risk_scale=1.0)

        passed_days: List[int] = []
        passed_trades: List[int] = []
        pass_count = 0
        breach_count = 0
        sample_equity_paths: List[List[float]] = []

        all_choices = rng.integers(0, n_unique_days, size=(n_simulations, max_eval_days))
        for sim in range(n_simulations):
            chosen_indices = all_choices[sim]
            sampled_days = [fast_day_groups[idx] for idx in chosen_indices]
            res = simulate_single_prop_evaluation(sampled_days, plan, risk_scale=1.0)
            if res["passed"]:
                pass_count += 1
                passed_days.append(res["days"])
                passed_trades.append(res["trades"])
            elif res["breached"]:
                breach_count += 1

            if plan_id == "Topstep_50K_EOD" and sim < 50:
                eq_curve = [0.0]
                cum = 0.0
                for d_idx in chosen_indices[:35]:
                    cum += day_sums[d_idx]
                    eq_curve.append(round(cum, 2))
                sample_equity_paths.append(eq_curve)

        results[plan_id] = {
            "firm_name": plan.firm_name,
            "drawdown_type": plan.drawdown_type,
            "profit_target_usd": plan.profit_target,
            "max_loss_limit_usd": plan.max_loss_limit,
            "consistency_cap_pct": plan.consistency_cap_pct,
            "historical_chronological_result": chron_res,
            "monte_carlo_simulations": n_simulations,
            "pass_rate_pct": round(100.0 * pass_count / n_simulations, 2),
            "breach_rate_pct": round(100.0 * breach_count / n_simulations, 2),
            "timeout_rate_pct": round(100.0 * (n_simulations - pass_count - breach_count) / n_simulations, 2),
            "median_days_to_pass": int(np.median(passed_days)) if passed_days else None,
            "median_trades_to_pass": int(np.median(passed_trades)) if passed_trades else None,
            "sample_equity_paths": sample_equity_paths if plan_id == "Topstep_50K_EOD" else [],
        }

    topstep_plan = PROP_FIRM_PLANS["Topstep_50K_EOD"]
    sizing_study = {}
    for label, scale, risk_usd in [
        ("Conservative ($120/trade = 6% of MLL)", 0.75, 120),
        ("Optimal Standard ($160/trade = 8% of MLL)", 1.00, 160),
        ("Aggressive ($240/trade = 12% of MLL)", 1.50, 240),
        ("Over-leveraged Retail Trap ($480/trade = 24% of MLL)", 3.00, 480),
    ]:
        p_cnt = b_cnt = 0
        med_d: List[int] = []
        choices = rng.integers(0, n_unique_days, size=(5000, max_eval_days))
        for sim in range(5000):
            sampled_days = [fast_day_groups[idx] for idx in choices[sim]]
            r = simulate_single_prop_evaluation(sampled_days, topstep_plan, risk_scale=scale)
            if r["passed"]:
                p_cnt += 1
                med_d.append(r["days"])
            elif r["breached"]:
                b_cnt += 1
        sizing_study[label] = {
            "risk_per_trade_usd": risk_usd,
            "pass_rate_pct": round(100.0 * p_cnt / 5000, 2),
            "breach_rate_pct": round(100.0 * b_cnt / 5000, 2),
            "median_days_to_pass": int(np.median(med_d)) if med_d else None,
        }

    return {
        "plans_comparison": results,
        "risk_sizing_sensitivity_topstep_50k": sizing_study,
    }
