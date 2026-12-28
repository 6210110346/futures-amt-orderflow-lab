"""
LucidDaily (Lucid Trading) 50K vs 100K vs 150K Multi-Account Backtest & Cohort Study.

Accurately models December 2026 LucidDaily rules across all 3 tiers:
- 50K : Target $3,000 | MLL $2,000 (1.50x hurdle) | Soft DLL $1,200 | 50% Eval Consistency | Fee $99.71
- 100K: Target $6,000 | MLL $3,000 (2.00x hurdle) | Soft DLL $1,800 | 50% Eval Consistency | Fee $162.74
- 150K: Target $9,000 | MLL $4,500 (2.00x hurdle) | Soft DLL $2,700 | 50% Eval Consistency | Fee $235.87

Key methodological rigor:
1. Re-runs REAL CME Micro contract sizing (`MES`, `MNQ`, `MGC`, `MCL`) independently for each tier's
   8.0% MLL risk budget ($160 / $240 / $360) so authentic Micro contract granularity & 50%/50%
   scale-out unlocking on 100K/150K are captured (NOT naive linear scaling!).
2. Tests a Paired 20-Account Cohort per Tier (20 x 50K, 20 x 100K, 20 x 150K = 60 accounts per
   drawdown mode -> 120 accounts total across EOD Eval and Intraday Eval!), where Account #k sees
   the EXACT same underlying CME calendar-day sequence across all three tiers.
3. Validates with 10,000-Path Monte Carlo (Evaluation Pass Rate + Funded Stage First Payout Rate)
   across BOTH the High-Res 1m/2m Order Flow regime and Full 60-Day CME dataset.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtester import (
    apply_single_prop_account_guardrails,
    compute_portfolio_statistics,
    run_instrument_backtest,
)
from src.instruments import CME_MICRO_SPECS, LUCID_DAILY_TIERS, LucidDailyTierSpec
from src.orderflow import compute_orderflow_features, fuse_subbar_orderflow
from src.strategy_amt import generate_amt_orderflow_signals
from src.volume_profile import attach_amt_session_context

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

BG_DARK = "#0b0f17"
PANEL_BG = "#111827"
GRID_COL = "#1f2937"
TEXT_MAIN = "#f3f4f6"
TEXT_MUTED = "#9ca3af"
ACCENT_CYAN = "#22d3ee"
ACCENT_GREEN = "#10b981"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
ACCENT_PURPLE = "#a855f7"

DayTuples = List[Tuple[float, float, float]]  # (net_pnl_usd, mae_usd, mfe_usd)


def build_per_tier_cme_trade_logs() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Dict]]:
    """
    Re-run the real zero-lookahead CME Micro Futures backtest independently at each
    LucidDaily tier's true risk budget (50K=$160, 100K=$240, 150K=$360) and contract limits.
    Returns (full_60d_by_tier, highres_orderflow_by_tier, tier_micro_stats).
    """
    # Step 1: Precompute causal AMT + Order Flow signals once per CME instrument
    prepared = {}
    earliest_subbar_date = "9999-99-99"
    for sym, spec in CME_MICRO_SPECS.items():
        df_5m = pd.read_csv(RAW_DIR / f"{sym}_5m_60d.csv.gz")
        df_2m = pd.read_csv(RAW_DIR / f"{sym}_2m_60d.csv.gz")
        df_1m = pd.read_csv(RAW_DIR / f"{sym}_1m_28d.csv.gz")

        df_fused = fuse_subbar_orderflow(df_5m, df_2m=df_2m, df_1m=df_1m)
        df_amt, _ = attach_amt_session_context(
            df_fused,
            bin_size=spec.tick_size * spec.profile_bin_ticks,
            rth_start=spec.rth_start,
            rth_end=spec.rth_end,
            ib_end=spec.ib_end,
        )
        df_feat = compute_orderflow_features(df_amt)
        sub_rows = df_feat[df_feat["orderflow_source"].astype(str).str.startswith("SUBBAR_")]
        if not sub_rows.empty:
            earliest_subbar_date = min(earliest_subbar_date, str(sub_rows["session_date"].min()))

        sigs = generate_amt_orderflow_signals(
            df_feat, symbol=sym, rth_start=spec.rth_start, rth_end=spec.rth_end
        )
        t1_min = pd.to_datetime(df_1m["timestamp_utc"], utc=True).min()
        df_sub = pd.concat(
            [df_2m[pd.to_datetime(df_2m["timestamp_utc"], utc=True) < t1_min], df_1m],
            ignore_index=True,
        ).sort_values("timestamp_utc")
        prepared[sym] = (spec, df_feat, sigs, df_sub)

    full_by_tier: Dict[str, pd.DataFrame] = {}
    highres_by_tier: Dict[str, pd.DataFrame] = {}
    tier_micro_stats: Dict[str, Dict] = {}

    for tier_name, tier in LUCID_DAILY_TIERS.items():
        all_candidates = []
        # Safe per-instrument cap scaled by tier (well inside LucidDaily 40/60/100 max micros)
        per_inst_cap = min(tier.max_micros, int(round(tier.max_loss_limit / 200.0)))

        for sym, (spec, df_feat, sigs, df_sub) in prepared.items():
            inst_trades = run_instrument_backtest(
                df_feat,
                sigs,
                spec,
                df_subbars=df_sub,
                risk_budget_usd=tier.risk_budget_per_trade,
                max_risk_cap_usd=tier.max_risk_cap_per_trade,
                max_trades_per_session=2,
                session_loss_lock_usd=-tier.personal_dll_usd,
                max_contracts_override=per_inst_cap,
            )
            all_candidates.extend([asdict(t) for t in inst_trades])

        df_full = apply_single_prop_account_guardrails(
            pd.DataFrame(all_candidates),
            max_concurrent_equity_idx=1,
            max_account_trades_per_day=6,
            account_daily_loss_lock_usd=-tier.personal_dll_usd,
        )
        df_hr = df_full[df_full["session_date"] > earliest_subbar_date].copy().reset_index(drop=True)

        full_by_tier[tier_name] = df_full
        highres_by_tier[tier_name] = df_hr

        st_full = compute_portfolio_statistics(df_full)
        st_hr = compute_portfolio_statistics(df_hr)
        mnq_hr = df_hr[df_hr["symbol"] == "MNQ"]
        tier_micro_stats[tier_name] = {
            "risk_budget_usd": tier.risk_budget_per_trade,
            "target_to_mll_ratio": round(tier.profit_target / tier.max_loss_limit, 2),
            "eval_fee_usd": tier.eval_fee_onetime_usd,
            "full_60d_trades": st_full["total_trades"],
            "full_60d_win_rate_pct": st_full["win_rate_pct"],
            "full_60d_profit_factor": st_full["profit_factor"],
            "full_60d_net_pnl_usd": st_full["net_pnl_usd"],
            "full_60d_max_dd_usd": st_full["max_drawdown_usd"],
            "full_60d_max_dd_pct_mll": round(100.0 * abs(st_full["max_drawdown_usd"]) / tier.max_loss_limit, 1),
            "highres_trades": st_hr["total_trades"],
            "highres_win_rate_pct": st_hr["win_rate_pct"],
            "highres_profit_factor": st_hr["profit_factor"],
            "highres_net_pnl_usd": st_hr["net_pnl_usd"],
            "highres_expectancy_r": st_hr["expectancy_r_per_trade"],
            "highres_max_dd_usd": st_hr["max_drawdown_usd"],
            "highres_max_dd_pct_mll": round(100.0 * abs(st_hr["max_drawdown_usd"]) / tier.max_loss_limit, 1),
            "highres_sharpe": st_hr["annualized_sharpe"],
            "pct_trades_with_50_50_scaleout": round(100.0 * float((df_hr["contracts_total"] >= 2).mean()), 1),
            "avg_micros_all": round(float(df_hr["contracts_total"].mean()), 2),
            "avg_micros_mnq": round(float(mnq_hr["contracts_total"].mean()), 2) if not mnq_hr.empty else 0.0,
        }

    return full_by_tier, highres_by_tier, tier_micro_stats


def _group_by_common_dates(df_by_tier: Dict[str, pd.DataFrame]) -> Tuple[List[str], Dict[str, List[DayTuples]]]:
    """Align session calendar dates identically across 50K, 100K, and 150K for paired comparison."""
    all_dates = sorted(
        set().union(*[set(df["session_date"].astype(str).unique()) for df in df_by_tier.values()])
    )
    aligned: Dict[str, List[DayTuples]] = {}
    for tier_name, df in df_by_tier.items():
        by_d = {
            str(sd): list(
                zip(
                    grp["net_pnl_usd"].to_numpy(dtype=float).tolist(),
                    grp["mae_usd"].to_numpy(dtype=float).tolist(),
                    grp["mfe_usd"].to_numpy(dtype=float).tolist(),
                )
            )
            for sd, grp in df.sort_values("entry_time_ny").groupby("session_date")
        }
        aligned[tier_name] = [by_d.get(d, []) for d in all_dates]
    return all_dates, aligned


def simulate_lucid_daily_eval(
    day_sequence: Sequence[DayTuples],
    tier: LucidDailyTierSpec,
    drawdown_mode: str = "EOD_TRAILING",  # "EOD_TRAILING" or "INTRADAY_TRAILING"
    record_curve: bool = False,
) -> Dict:
    """
    Simulate one complete LucidDaily evaluation account following exact Dec 2026 rules:
    - MLL starts at `account_size - max_loss_limit`, locks at `account_size + $100`.
    - Soft DLL (`$1,200 / $1,800 / $2,700`) pauses session (does NOT breach account!).
    - Personal desk guardrail (`-$360 / -$540 / -$810`) locks out remaining trades of that day.
    - 50% Consistency Rule: best_day / total_profit <= 0.50 (expands target if exceeded, never breaches).
    - No time limit (runs until pass/breach or max sequence length).
    """
    start_bal = tier.account_size
    balance = start_bal
    eod_hwm = start_bal
    intra_hwm = start_bal
    mll_floor = start_bal - tier.max_loss_limit
    lock_ceiling = start_bal + tier.lock_offset_usd
    is_eod = drawdown_mode == "EOD_TRAILING"

    best_day = 0.0
    max_dd_from_peak = 0.0
    peak_profit = 0.0
    trades_count = 0
    days_count = 0
    soft_dll_locks = 0
    curve = [0.0] if record_curve else []

    for day_trades in day_sequence:
        if not day_trades:
            continue
        days_count += 1
        day_pnl = 0.0

        for net_pnl, mae_pnl, mfe_pnl in day_trades:
            # Stop opening new trades if Lucid Soft DLL or personal desk DLL reached
            if day_pnl <= -tier.soft_dll_usd:
                soft_dll_locks += 1
                break
            if day_pnl <= -tier.personal_dll_usd:
                break

            trades_count += 1

            # 1. Real-time MAE check vs MLL floor (Hard Breach in both EOD & Intraday!)
            if balance + mae_pnl <= mll_floor:
                breach_profit = round(balance + mae_pnl - start_bal, 2)
                if record_curve:
                    curve.append(breach_profit)
                max_dd_from_peak = min(max_dd_from_peak, breach_profit - peak_profit)
                return {
                    "passed": False,
                    "breached": True,
                    "outcome": "BREACHED",
                    "days": days_count,
                    "trades": trades_count,
                    "final_pnl_usd": breach_profit,
                    "max_dd_usd": round(max_dd_from_peak, 2),
                    "max_dd_pct_mll": round(100.0 * abs(max_dd_from_peak) / tier.max_loss_limit, 1),
                    "best_day_usd": round(best_day, 2),
                    "consistency_pct": 0.0,
                    "soft_dll_locks": soft_dll_locks,
                    "curve": curve,
                }

            # 2. If Intraday Trailing Mode, MFE ratchets unrealized HWM immediately!
            if not is_eod:
                peak_open = balance + max(mfe_pnl, net_pnl, 0.0)
                if peak_open > intra_hwm:
                    intra_hwm = peak_open
                    cand_floor = min(intra_hwm - tier.max_loss_limit, lock_ceiling)
                    if cand_floor > mll_floor:
                        mll_floor = cand_floor

                if balance + net_pnl <= mll_floor:
                    breach_profit = round(balance + net_pnl - start_bal, 2)
                    if record_curve:
                        curve.append(breach_profit)
                    max_dd_from_peak = min(max_dd_from_peak, breach_profit - peak_profit)
                    return {
                        "passed": False,
                        "breached": True,
                        "outcome": "BREACHED",
                        "days": days_count,
                        "trades": trades_count,
                        "final_pnl_usd": breach_profit,
                        "max_dd_usd": round(max_dd_from_peak, 2),
                        "max_dd_pct_mll": round(100.0 * abs(max_dd_from_peak) / tier.max_loss_limit, 1),
                        "best_day_usd": round(best_day, 2),
                        "consistency_pct": 0.0,
                        "soft_dll_locks": soft_dll_locks,
                        "curve": curve,
                    }

            balance += net_pnl
            day_pnl += net_pnl

            cur_profit = balance - start_bal
            if cur_profit > peak_profit:
                peak_profit = cur_profit
            if cur_profit - peak_profit < max_dd_from_peak:
                max_dd_from_peak = cur_profit - peak_profit

        if day_pnl > best_day:
            best_day = day_pnl

        # End-of-Day Trailing MLL update
        if is_eod and balance > eod_hwm:
            eod_hwm = balance
            cand_floor = min(eod_hwm - tier.max_loss_limit, lock_ceiling)
            if cand_floor > mll_floor:
                mll_floor = cand_floor

        total_profit = balance - start_bal
        if record_curve:
            curve.append(round(total_profit, 2))

        # LucidDaily 50% Consistency Target Check
        req_target = tier.profit_target
        if best_day > 0:
            req_target = max(tier.profit_target, best_day / tier.consistency_cap_pct)

        if total_profit >= req_target and days_count >= 2:
            cons_pct = round(100.0 * best_day / max(total_profit, 1.0), 1)
            return {
                "passed": True,
                "breached": False,
                "outcome": "PASSED",
                "days": days_count,
                "trades": trades_count,
                "final_pnl_usd": round(total_profit, 2),
                "max_dd_usd": round(max_dd_from_peak, 2),
                "max_dd_pct_mll": round(100.0 * abs(max_dd_from_peak) / tier.max_loss_limit, 1),
                "best_day_usd": round(best_day, 2),
                "consistency_pct": cons_pct,
                "soft_dll_locks": soft_dll_locks,
                "curve": curve,
            }

    total_profit = balance - start_bal
    return {
        "passed": False,
        "breached": False,
        "outcome": "IN_PROGRESS",
        "days": days_count,
        "trades": trades_count,
        "final_pnl_usd": round(total_profit, 2),
        "max_dd_usd": round(max_dd_from_peak, 2),
        "max_dd_pct_mll": round(100.0 * abs(max_dd_from_peak) / tier.max_loss_limit, 1),
        "best_day_usd": round(best_day, 2),
        "consistency_pct": round(100.0 * best_day / max(total_profit, 1.0), 1) if total_profit > 0 else 0.0,
        "soft_dll_locks": soft_dll_locks,
        "curve": curve,
    }


def simulate_lucid_funded_first_payout(
    day_sequence: Sequence[DayTuples],
    tier: LucidDailyTierSpec,
) -> Dict:
    """
    Simulate LucidDaily Funded Stage (mandatory INTRADAY trailing drawdown, 0% consistency!):
    First Payout Milestone = Reaching `payout_buffer_usd + $500` ($2,600 / $3,600 / $5,100)
    so the trader can withdraw their first $500+ at 90% split ($450 net) without dipping into buffer!
    """
    funded_tier = LucidDailyTierSpec(
        tier_name=tier.tier_name,
        account_size=tier.account_size,
        profit_target=tier.payout_buffer_usd + 500.0,
        max_loss_limit=tier.max_loss_limit,
        soft_dll_usd=tier.soft_dll_usd,
        personal_dll_usd=tier.personal_dll_usd,
        consistency_cap_pct=1.00,  # LucidDaily Funded has NO consistency rule!
        lock_offset_usd=100.0,
        max_micros=tier.max_micros,
        eval_fee_onetime_usd=tier.eval_fee_onetime_usd,
        payout_buffer_usd=tier.payout_buffer_usd,
        risk_budget_per_trade=tier.risk_budget_per_trade,
        max_risk_cap_per_trade=tier.max_risk_cap_per_trade,
    )
    return simulate_lucid_daily_eval(day_sequence, funded_tier, drawdown_mode="INTRADAY_TRAILING", record_curve=False)


def run_paired_20_account_cohort_and_mc(
    df_by_tier: Dict[str, pd.DataFrame],
    regime_label: str,
    n_accounts: int = 20,
    n_mc: int = 10_000,
    max_days: int = 100,
    seed: int = 2026,
) -> Dict:
    """
    Run:
    1) Paired 20-Account Cohort per Tier (`Account #01 .. #20`) under EOD and Intraday modes.
    2) 10,000-Path Monte Carlo per Tier (Eval Pass Rate + Funded First Payout Rate + ROI Economics).
    """
    _, aligned_days = _group_by_common_dates(df_by_tier)
    n_unique_days = len(aligned_days["50K"])
    rng = np.random.default_rng(seed)

    # Identical 20 market-day trajectories shared across 50K, 100K, 150K (Paired Design!)
    cohort_indices = rng.integers(0, n_unique_days, size=(n_accounts, max_days))
    mc_indices = rng.integers(0, n_unique_days, size=(n_mc, max_days))
    funded_indices = rng.integers(0, n_unique_days, size=(n_mc, max_days))

    cohort_rows_by_mode: Dict[str, List[Dict]] = {"EOD_TRAILING": [], "INTRADAY_TRAILING": []}
    cohort_curves: Dict[str, Dict[str, List[Dict]]] = {
        "EOD_TRAILING": {"50K": [], "100K": [], "150K": []},
        "INTRADAY_TRAILING": {"50K": [], "100K": [], "150K": []},
    }
    summary_by_mode: Dict[str, Dict[str, Dict]] = {"EOD_TRAILING": {}, "INTRADAY_TRAILING": {}}

    for mode in ("EOD_TRAILING", "INTRADAY_TRAILING"):
        for tier_name, tier in LUCID_DAILY_TIERS.items():
            tier_days = aligned_days[tier_name]

            # --- A. 20 Individual Tracked Accounts ---
            c_passed = 0
            c_breached = 0
            c_days_pass = []
            c_trades_pass = []

            for acct_i in range(n_accounts):
                seq = [tier_days[idx] for idx in cohort_indices[acct_i]]
                res = simulate_lucid_daily_eval(seq, tier, drawdown_mode=mode, record_curve=True)
                if res["passed"]:
                    c_passed += 1
                    c_days_pass.append(res["days"])
                    c_trades_pass.append(res["trades"])
                elif res["breached"]:
                    c_breached += 1

                cohort_rows_by_mode[mode].append(
                    {
                        "regime": regime_label,
                        "drawdown_mode": mode,
                        "tier": tier_name,
                        "account_id": f"{tier_name}-#{acct_i + 1:02d}",
                        "market_path_id": acct_i + 1,
                        "outcome": res["outcome"],
                        "days_taken": res["days"],
                        "trades_taken": res["trades"],
                        "final_pnl_usd": res["final_pnl_usd"],
                        "max_dd_usd": res["max_dd_usd"],
                        "max_dd_pct_mll": res["max_dd_pct_mll"],
                        "best_day_usd": res["best_day_usd"],
                        "consistency_pct": res["consistency_pct"],
                        "eval_fee_usd": tier.eval_fee_onetime_usd,
                        "funded_mll_unlocked_usd": tier.max_loss_limit if res["passed"] else 0.0,
                    }
                )
                cohort_curves[mode][tier_name].append(
                    {
                        "account_id": f"{tier_name}-#{acct_i + 1:02d}",
                        "passed": res["passed"],
                        "breached": res["breached"],
                        "curve": res["curve"],
                    }
                )

            # --- B. 10,000-Path Evaluation Monte Carlo ---
            mc_pass = 0
            mc_breach = 0
            mc_days = []
            mc_trades = []
            for sim in range(n_mc):
                seq = [tier_days[idx] for idx in mc_indices[sim]]
                r = simulate_lucid_daily_eval(seq, tier, drawdown_mode=mode, record_curve=False)
                if r["passed"]:
                    mc_pass += 1
                    mc_days.append(r["days"])
                    mc_trades.append(r["trades"])
                elif r["breached"]:
                    mc_breach += 1

            # --- C. Stage 2 Funded First Payout Monte Carlo (Mandatory Intraday Trail!) ---
            funded_payout_hit = 0
            funded_days = []
            for sim in range(n_mc):
                seq = [tier_days[idx] for idx in funded_indices[sim]]
                rf = simulate_lucid_funded_first_payout(seq, tier)
                if rf["passed"]:
                    funded_payout_hit += 1
                    funded_days.append(rf["days"])

            pass_prob = mc_pass / n_mc
            payout_prob_given_funded = funded_payout_hit / n_mc
            end_to_end_payout_prob = pass_prob * payout_prob_given_funded

            total_20_fees = round(n_accounts * tier.eval_fee_onetime_usd, 2)
            cohort_cost_per_pass = round(total_20_fees / max(c_passed, 1), 2) if c_passed > 0 else None
            mc_expected_cost_per_pass = round(tier.eval_fee_onetime_usd / max(pass_prob, 1e-6), 2)
            mc_cost_per_1k_funded_mll = round(
                mc_expected_cost_per_pass / (tier.max_loss_limit / 1000.0), 2
            )

            summary_by_mode[mode][tier_name] = {
                "account_size_usd": tier.account_size,
                "profit_target_usd": tier.profit_target,
                "max_loss_limit_usd": tier.max_loss_limit,
                "target_to_mll_ratio": round(tier.profit_target / tier.max_loss_limit, 2),
                "soft_dll_usd": tier.soft_dll_usd,
                "eval_fee_onetime_usd": tier.eval_fee_onetime_usd,
                "cohort_20_accounts": {
                    "passed_count": c_passed,
                    "breached_count": c_breached,
                    "in_progress_count": n_accounts - c_passed - c_breached,
                    "pass_rate_pct": round(100.0 * c_passed / n_accounts, 1),
                    "median_days_to_pass": int(np.median(c_days_pass)) if c_days_pass else None,
                    "median_trades_to_pass": int(np.median(c_trades_pass)) if c_trades_pass else None,
                    "total_fees_20_accounts_usd": total_20_fees,
                    "total_funded_mll_unlocked_usd": round(c_passed * tier.max_loss_limit, 2),
                    "effective_cost_per_passed_account_usd": cohort_cost_per_pass,
                },
                "monte_carlo_10k": {
                    "eval_pass_rate_pct": round(100.0 * pass_prob, 2),
                    "eval_breach_rate_pct": round(100.0 * mc_breach / n_mc, 2),
                    "median_days_to_pass": int(np.median(mc_days)) if mc_days else None,
                    "median_trades_to_pass": int(np.median(mc_trades)) if mc_trades else None,
                    "expected_eval_cost_per_funded_account_usd": mc_expected_cost_per_pass,
                    "expected_cost_per_1k_funded_mll_usd": mc_cost_per_1k_funded_mll,
                    "funded_stage_first_payout_prob_pct": round(100.0 * payout_prob_given_funded, 2),
                    "funded_median_days_to_first_payout": int(np.median(funded_days)) if funded_days else None,
                    "end_to_end_eval_to_payout_prob_pct": round(100.0 * end_to_end_payout_prob, 2),
                },
            }

    return {
        "regime": regime_label,
        "summary_by_mode": summary_by_mode,
        "cohort_rows_by_mode": cohort_rows_by_mode,
        "cohort_curves": cohort_curves,
    }


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": "#374151",
            "axes.labelcolor": TEXT_MAIN,
            "text.color": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COL,
            "grid.alpha": 0.65,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "text.parse_math": False,
        }
    )


def plot_lucid_tier_comparison(hr_res: Dict, full_res: Dict, out_path: Path) -> None:
    _apply_dark_style()
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 9.2))
    fig.subplots_adjust(hspace=0.32, wspace=0.22)
    fig.suptitle(
        "LucidDaily (Lucid Trading) 50K vs 100K vs 150K: Order Flow AMT Backtest & 10,000-Path Monte Carlo",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    tiers = ["50K", "100K", "150K"]
    x = np.arange(len(tiers))
    w = 0.25

    # Panel 1: 10,000-Path MC Pass Rate (High-Res Order Flow EOD vs Intraday vs Full 60d EOD)
    hr_eod_pr = [hr_res["summary_by_mode"]["EOD_TRAILING"][t]["monte_carlo_10k"]["eval_pass_rate_pct"] for t in tiers]
    hr_int_pr = [hr_res["summary_by_mode"]["INTRADAY_TRAILING"][t]["monte_carlo_10k"]["eval_pass_rate_pct"] for t in tiers]
    f60_eod_pr = [full_res["summary_by_mode"]["EOD_TRAILING"][t]["monte_carlo_10k"]["eval_pass_rate_pct"] for t in tiers]

    b1 = ax1.bar(x - w, hr_eod_pr, width=w, color=ACCENT_GREEN, label="High-Res OrderFlow (EOD Eval)")
    b2 = ax1.bar(x, hr_int_pr, width=w, color=ACCENT_CYAN, label="High-Res OrderFlow (Intraday Eval)")
    b3 = ax1.bar(x + w, f60_eod_pr, width=w, color=ACCENT_PURPLE, alpha=0.85, label="Full 60d All-Regime (EOD Eval)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["50K\n(1.50x Target/MLL)", "100K\n(2.00x Target/MLL)", "150K\n(2.00x Target/MLL)"])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Evaluation Pass Rate (%)")
    ax1.set_title("1. Evaluation Pass Rate: Impact of 1.50x vs 2.00x Hurdle")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=8)
    for bars, col in [(b1, ACCENT_GREEN), (b2, ACCENT_CYAN), (b3, ACCENT_PURPLE)]:
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8, color=col)

    # Panel 2: Paired 20-Account Cohort Pass Count (out of 20 Accounts Bought per Tier)
    c_eod = [hr_res["summary_by_mode"]["EOD_TRAILING"][t]["cohort_20_accounts"]["passed_count"] for t in tiers]
    c_int = [hr_res["summary_by_mode"]["INTRADAY_TRAILING"][t]["cohort_20_accounts"]["passed_count"] for t in tiers]
    b4 = ax2.bar(x - 0.18, c_eod, width=0.34, color=ACCENT_GREEN, label="LucidDaily EOD Eval (of 20)")
    b5 = ax2.bar(x + 0.18, c_int, width=0.34, color=ACCENT_AMBER, label="LucidDaily Intraday Eval (of 20)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers)
    ax2.set_ylim(0, 23.5)
    ax2.set_ylabel("Accounts Passed (out of 20)")
    ax2.set_title("2. Paired 20-Account Cohort Test (Same 20 Market Paths)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)
    for bars, col in [(b4, ACCENT_GREEN), (b5, ACCENT_AMBER)]:
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{int(b.get_height())}/20", ha="center", fontsize=9, fontweight="bold", color=col)

    # Panel 3: Median Trading Days to Pass (Eval) + Days to First Payout (Funded)
    d_eval = [hr_res["summary_by_mode"]["EOD_TRAILING"][t]["monte_carlo_10k"]["median_days_to_pass"] or 0 for t in tiers]
    d_fund = [hr_res["summary_by_mode"]["EOD_TRAILING"][t]["monte_carlo_10k"]["funded_median_days_to_first_payout"] or 0 for t in tiers]
    b6 = ax3.bar(x - 0.18, d_eval, width=0.34, color=ACCENT_CYAN, label="Median Days to Pass Eval")
    b7 = ax3.bar(x + 0.18, d_fund, width=0.34, color=ACCENT_PURPLE, label="Median Days to 1st Funded Payout")
    ax3.set_xticks(x)
    ax3.set_xticklabels(tiers)
    ax3.set_ylim(0, max(max(d_eval), max(d_fund)) * 1.28)
    ax3.set_ylabel("Active Trading Days")
    ax3.set_title("3. Time Efficiency: Days to Pass Eval vs First Funded Payout")
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)
    for bars, col in [(b6, ACCENT_CYAN), (b7, ACCENT_PURPLE)]:
        for b in bars:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{int(b.get_height())}d", ha="center", fontsize=9, color=col)

    # Panel 4: Capital Efficiency — Expected Eval Fee Cost per $1,000 of Funded Drawdown (MLL) Unlocked
    cost_eod = [hr_res["summary_by_mode"]["EOD_TRAILING"][t]["monte_carlo_10k"]["expected_cost_per_1k_funded_mll_usd"] for t in tiers]
    cost_int = [hr_res["summary_by_mode"]["INTRADAY_TRAILING"][t]["monte_carlo_10k"]["expected_cost_per_1k_funded_mll_usd"] for t in tiers]
    b8 = ax4.bar(x - 0.18, cost_eod, width=0.34, color=ACCENT_GREEN, label="EOD Eval: Cost / $1K Funded MLL")
    b9 = ax4.bar(x + 0.18, cost_int, width=0.34, color=ACCENT_RED, alpha=0.85, label="Intraday Eval: Cost / $1K Funded MLL")
    ax4.set_xticks(x)
    ax4.set_xticklabels(["50K ($99.71 fee)\n$2K MLL", "100K ($162.74 fee)\n$3K MLL", "150K ($235.87 fee)\n$4.5K MLL"])
    ax4.set_ylim(0, max(max(cost_eod), max(cost_int)) * 1.28)
    ax4.set_ylabel("Expected Eval Cost per $1,000 MLL ($)")
    ax4.set_title("4. Capital Efficiency (Lower = Better Value per $1 Fee!)")
    ax4.grid(True, axis="y")
    ax4.legend(loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)
    for bars, col in [(b8, ACCENT_GREEN), (b9, ACCENT_RED)]:
        for b in bars:
            ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"${b.get_height():.1f}", ha="center", fontsize=8.8, fontweight="bold", color=col)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_20_accounts_equity_grid(hr_res: Dict, out_path: Path) -> None:
    _apply_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    fig.subplots_adjust(wspace=0.28, top=0.81)
    fig.suptitle(
        "Paired 20-Account Cohort Trajectories (LucidDaily EOD Eval | High-Res 1m/2m Order Flow | Identical 20 Market Paths)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )

    for ax, tier_name in zip(axes, ["50K", "100K", "150K"]):
        tier = LUCID_DAILY_TIERS[tier_name]
        curves = hr_res["cohort_curves"]["EOD_TRAILING"][tier_name]
        c_sum = hr_res["summary_by_mode"]["EOD_TRAILING"][tier_name]["cohort_20_accounts"]

        for item in curves:
            y = item["curve"]
            col = ACCENT_GREEN if item["passed"] else (ACCENT_RED if item["breached"] else ACCENT_AMBER)
            alpha = 0.72 if item["passed"] else 0.88
            lw = 1.4 if item["passed"] else 1.8
            ax.plot(range(len(y)), y, color=col, alpha=alpha, lw=lw)

        ax.axhline(tier.profit_target, color=ACCENT_GREEN, ls="--", lw=1.8, label=f"Target (+${tier.profit_target:,.0f})")
        ax.axhline(-tier.max_loss_limit, color=ACCENT_RED, ls="--", lw=1.8, label=f"Initial MLL (-${tier.max_loss_limit:,.0f})")
        ax.axhline(0, color=TEXT_MUTED, lw=0.8, alpha=0.6)
        ax.set_title(
            f"LucidDaily {tier_name} ({tier.profit_target/tier.max_loss_limit:.2f}x Hurdle)\n"
            f"Pass: {c_sum['passed_count']}/20 ({c_sum['pass_rate_pct']:.0f}%) | Med: {c_sum['median_days_to_pass']}d | ${c_sum['effective_cost_per_passed_account_usd']:.0f}/Pass",
            fontsize=9.8,
            pad=10,
        )
        ax.set_xlabel("Active Trading Days")
        ax.set_ylabel("Account Net Profit ($ USD)")
        ax.grid(True)
        ax.legend(loc="lower right", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.2)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Re-running real CME Micro Futures Backtest independently for LucidDaily 50K, 100K, 150K...")
    full_by_tier, highres_by_tier, tier_micro_stats = build_per_tier_cme_trade_logs()
    for t, st in tier_micro_stats.items():
        print(
            f"      {t} (${st['risk_budget_usd']:.0f}/trade): "
            f"HighRes {st['highres_trades']}t | WR {st['highres_win_rate_pct']}% | PF {st['highres_profit_factor']} | "
            f"50/50 Scale-Out: {st['pct_trades_with_50_50_scaleout']}% (MNQ avg {st['avg_micros_mnq']} micros)"
        )

    print("[2/4] Running Paired 20-Account Cohort (60 Accounts x 2 Modes) & 10,000-Path MC (High-Res Order Flow)...")
    hr_res = run_paired_20_account_cohort_and_mc(highres_by_tier, regime_label="HIGHRES_1M_2M_ORDERFLOW", n_accounts=20, n_mc=10_000)

    print("[3/4] Running Paired 20-Account Cohort & 10,000-Path MC (Full 60-Day All-Regime Stress Test)...")
    full_res = run_paired_20_account_cohort_and_mc(full_by_tier, regime_label="FULL_60D_ALL_REGIME", n_accounts=20, n_mc=10_000)

    # Save 20-account CSV ledgers
    pd.DataFrame(hr_res["cohort_rows_by_mode"]["EOD_TRAILING"]).to_csv(
        RESULTS_DIR / "lucid_daily_20_accounts_eod.csv", index=False
    )
    pd.DataFrame(hr_res["cohort_rows_by_mode"]["INTRADAY_TRAILING"]).to_csv(
        RESULTS_DIR / "lucid_daily_20_accounts_intraday.csv", index=False
    )
    pd.DataFrame(full_res["cohort_rows_by_mode"]["EOD_TRAILING"]).to_csv(
        RESULTS_DIR / "lucid_daily_20_accounts_full60d_eod.csv", index=False
    )

    summary = {
        "lucid_daily_verified_rules_dec2026": {k: asdict(v) for k, v in LUCID_DAILY_TIERS.items()},
        "per_tier_real_micro_backtest_stats": tier_micro_stats,
        "highres_orderflow_study": hr_res["summary_by_mode"],
        "full_60d_stress_test_study": full_res["summary_by_mode"],
    }
    with open(RESULTS_DIR / "lucid_daily_study_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("[4/4] Generating LucidDaily 50K vs 100K vs 150K Charts...")
    plot_lucid_tier_comparison(hr_res, full_res, FIG_DIR / "07_lucid_daily_50k_100k_150k_comparison.png")
    plot_20_accounts_equity_grid(hr_res, FIG_DIR / "08_lucid_20_accounts_equity_grid.png")
    print("[DONE] LucidDaily 50K / 100K / 150K study complete!")


if __name__ == "__main__":
    main()
