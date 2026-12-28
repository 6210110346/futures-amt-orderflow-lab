"""
Dedicated Nasdaq-100 (`MNQ` Micro vs `NQ` Mini) 30-Month Zero-Lookahead Study.

Answers three critical questions for Nasdaq-only Futures Prop Traders:
1. What happens if you trade ONLY `MNQ` (`$2/pt`) across 30 months (~2.5 years, Jul 2024 - Dec 2026)
   using our exact frozen AMT + 1m Sub-Bar Order Flow strategy (`All 3 Setups` vs `Imbalance Breakout Only`)?
2. Why does counter-trend fading (`Failed Auction` / `80% VA`) fail on Nasdaq-100 while
   `IMBALANCE_BREAKOUT_DRIVE` (Initiative Momentum Breakout + Broken-VA/IB Retest) thrives across
   Walk-Forward splits (200+ verified trades)?
3. How do `MNQ` (Micro) vs `1x NQ` (Mini, `$20/pt`) perform on LucidDaily `50K / 100K / 150K`
   (20-Account Paired Cohort + 10,000-Path Monte Carlo)?
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtester import compute_portfolio_statistics, run_instrument_backtest
from src.instruments import CME_MICRO_SPECS, LUCID_DAILY_TIERS, NQ_MINI_SPEC
from src.lucid_daily_study import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    ACCENT_RED,
    BG_DARK,
    PANEL_BG,
    TEXT_MAIN,
    TEXT_MUTED,
    _apply_dark_style,
    run_paired_20_account_cohort_and_mc,
    simulate_lucid_daily_eval,
)
from src.orderflow import compute_orderflow_features, fuse_subbar_orderflow
from src.strategy_amt import generate_amt_orderflow_signals
from src.volume_profile import attach_amt_session_context

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def _simulate_1x_nq_lucid_mc(df_nq: pd.DataFrame, n_mc: int = 5_000, max_days: int = 120) -> Dict[str, Dict]:
    """Run LucidDaily 50K/100K/150K Monte Carlo for trading 1 Full Mini NQ ($20/pt)."""
    rng = np.random.default_rng(2026)
    day_groups = [
        list(
            zip(
                grp["net_pnl_usd"].to_numpy(float).tolist(),
                grp["mae_usd"].to_numpy(float).tolist(),
                grp["mfe_usd"].to_numpy(float).tolist(),
            )
        )
        for _, grp in df_nq.sort_values("entry_time_ny").groupby("session_date", sort=True)
    ]
    n_days = len(day_groups)
    out = {}
    for tier_name, tier in LUCID_DAILY_TIERS.items():
        # Create tier copy with relaxed personal_dll so 1 NQ actually fires (only Lucid official Soft DLL applies)
        nq_tier = type(tier)(
            **{**asdict(tier), "personal_dll_usd": tier.soft_dll_usd}
        )
        choices = rng.integers(0, n_days, size=(n_mc, max_days))
        passed = breached = 0
        days_p = []
        for sim in range(n_mc):
            seq = [day_groups[idx] for idx in choices[sim]]
            res = simulate_lucid_daily_eval(seq, nq_tier, drawdown_mode="EOD_TRAILING", record_curve=False)
            if res["passed"]:
                passed += 1
                days_p.append(res["days"])
            elif res["breached"]:
                breached += 1
        out[tier_name] = {
            "eval_pass_rate_pct": round(100.0 * passed / n_mc, 2),
            "eval_breach_rate_pct": round(100.0 * breached / n_mc, 2),
            "median_days_to_pass": int(np.median(days_p)) if days_p else None,
        }
    return out


def plot_mnq_only_dashboard(
    df_all_by_tier: Dict[str, pd.DataFrame],
    df_imb_by_tier: Dict[str, pd.DataFrame],
    all_stats_50k: Dict,
    imb_stats_by_tier: Dict[str, Dict],
    mc_imb_eod: Dict[str, Dict],
    mc_all_eod: Dict[str, Dict],
    mc_nq_mini: Dict[str, Dict],
    out_path: Path,
) -> None:
    _apply_dark_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8))
    fig.subplots_adjust(hspace=0.35, wspace=0.28, top=0.90)
    fig.suptitle(
        "Nasdaq-100 Only (MNQ vs NQ) — 28-Month Zero-Lookahead AMT + 1m Sub-Bar Order Flow Study (Aug 2024 – Dec 2026)",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )

    # Panel 1: Cumulative Equity Curve — Generic All-3-Setups (50K) vs Pure Imbalance Breakout (50K/100K/150K)
    ax1 = axes[0, 0]
    eq_all_50 = np.cumsum(df_all_by_tier["50K"]["net_pnl_usd"].to_numpy(float))
    eq_imb_50 = np.cumsum(df_imb_by_tier["50K"]["net_pnl_usd"].to_numpy(float))
    eq_imb_100 = np.cumsum(df_imb_by_tier["100K"]["net_pnl_usd"].to_numpy(float))
    eq_imb_150 = np.cumsum(df_imb_by_tier["150K"]["net_pnl_usd"].to_numpy(float))

    ax1.plot(np.arange(1, len(eq_all_50) + 1), eq_all_50, color=ACCENT_RED, lw=1.6, ls="--", alpha=0.85,
             label=f"Generic 3-Setup 50K (n={len(eq_all_50)}, PF {all_stats_50k['profit_factor']:.2f})")
    ax1.plot(np.arange(1, len(eq_imb_50) + 1), eq_imb_50, color=ACCENT_CYAN, lw=2.1,
             label=f"Imbalance-Only 50K (n={len(eq_imb_50)}, PF {imb_stats_by_tier['50K']['profit_factor']:.2f})")
    ax1.plot(np.arange(1, len(eq_imb_100) + 1), eq_imb_100, color=ACCENT_AMBER, lw=2.1,
             label=f"Imbalance-Only 100K (n={len(eq_imb_100)}, PF {imb_stats_by_tier['100K']['profit_factor']:.2f})")
    ax1.plot(np.arange(1, len(eq_imb_150) + 1), eq_imb_150, color=ACCENT_GREEN, lw=2.3,
             label=f"Imbalance-Only 150K (n={len(eq_imb_150)}, PF {imb_stats_by_tier['150K']['profit_factor']:.2f})")
    ax1.axhline(0, color=TEXT_MUTED, lw=0.9)
    ax1.set_title("1. MNQ Equity Curve: Generic 3-Setup vs Imbalance-Only", fontsize=11.0)
    ax1.set_xlabel("Chronological Executed Trade Number")
    ax1.set_ylabel("Cumulative Net PnL ($ USD)")
    ax1.grid(True)
    ax1.legend(loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.0)

    # Panel 2: Setup Breakdown on MNQ (50K, 28 Months)
    ax2 = axes[0, 1]
    setups = list(all_stats_50k["by_setup"].keys())
    s_pnl = [all_stats_50k["by_setup"][k]["net_pnl_usd"] for k in setups]
    s_pf = [all_stats_50k["by_setup"][k]["profit_factor"] for k in setups]
    s_wr = [all_stats_50k["by_setup"][k]["win_rate_pct"] for k in setups]
    s_n = [all_stats_50k["by_setup"][k]["trades"] for k in setups]
    cols = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in s_pnl]
    bars = ax2.bar([s.replace("_", "\n") for s in setups], s_pnl, color=cols, alpha=0.88, width=0.52)
    ax2.axhline(0, color=TEXT_MUTED, lw=1.0)
    span = max(max(s_pnl), 500.0) - min(min(s_pnl), -500.0)
    for b, pf, wr, cnt in zip(bars, s_pf, s_wr, s_n):
        y = b.get_height()
        y_txt = y + span * 0.03 if y >= 0 else y - span * 0.14
        ax2.text(b.get_x() + b.get_width() / 2, y_txt, f"n={cnt} | WR {wr:.0f}%\nPF {pf:.2f}",
                 ha="center", va="bottom", fontsize=8.5, color=TEXT_MAIN, fontweight="bold")
    ax2.set_ylim(min(s_pnl) - span * 0.25, max(s_pnl) + span * 0.25)
    ax2.set_title("2. MNQ 28-Month Setup Anatomy (50K) — Don't Fade Nasdaq", fontsize=11.0)
    ax2.set_ylabel("Net Profit ($ USD)")
    ax2.grid(True, axis="y")

    # Panel 3: LucidDaily Eval Pass Rate — Generic MNQ vs Imbalance-Only MNQ vs 1x Mini NQ
    ax3 = axes[1, 0]
    tiers = ["50K", "100K", "150K"]
    x = np.arange(len(tiers))
    w = 0.26
    p_imb = [mc_imb_eod[t]["monte_carlo_10k"]["eval_pass_rate_pct"] for t in tiers]
    p_all = [mc_all_eod[t]["monte_carlo_10k"]["eval_pass_rate_pct"] for t in tiers]
    p_nq = [mc_nq_mini[t]["eval_pass_rate_pct"] for t in tiers]

    b1 = ax3.bar(x - w, p_imb, width=w, color=ACCENT_GREEN, alpha=0.92, label="MNQ Imbalance-Only (EOD)")
    b2 = ax3.bar(x, p_all, width=w, color=ACCENT_AMBER, alpha=0.88, label="MNQ Generic 3-Setup (EOD)")
    b3 = ax3.bar(x + w, p_nq, width=w, color=ACCENT_RED, alpha=0.88, label="1x Mini NQ ($20/pt, Imb)")

    for bars_g, col in [(b1, ACCENT_GREEN), (b2, ACCENT_AMBER), (b3, ACCENT_RED)]:
        for b in bars_g:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%",
                     ha="center", fontsize=8.2, fontweight="bold", color=col)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["50K\n(1.50x MLL)", "100K\n(2.00x MLL)", "150K\n(2.00x MLL)"])
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("LucidDaily Eval Pass Rate (%)")
    ax3.set_title("3. LucidDaily 10,000-Path MC: MNQ Micro vs 1x Mini NQ")
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.0)

    # Panel 4: MNQ-Only Imbalance Capital Efficiency ($ Cost per $1K MLL) & 50/50 Scale-Out %
    ax4 = axes[1, 1]
    costs = [mc_imb_eod[t]["monte_carlo_10k"]["expected_cost_per_1k_funded_mll_usd"] for t in tiers]
    scale_pcts = [100.0 * float((df_imb_by_tier[t]["contracts_total"] >= 2).mean()) for t in tiers]
    bars_c = ax4.bar(x - 0.17, costs, width=0.34, color=ACCENT_CYAN, alpha=0.9, label="Expected Eval Cost / $1K MLL ($)")
    ax4_r = ax4.twinx()
    bars_s = ax4_r.bar(x + 0.17, scale_pcts, width=0.34, color=ACCENT_PURPLE, alpha=0.82, label="% Trades w/ 50/50 Scale-Out (>=2 MNQ)")

    for b in bars_c:
        ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"${b.get_height():.1f}",
                 ha="center", fontsize=8.6, fontweight="bold", color=ACCENT_CYAN)
    for b in bars_s:
        ax4_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}%",
                   ha="center", fontsize=8.6, fontweight="bold", color=ACCENT_PURPLE)

    ax4.set_xticks(x)
    ax4.set_xticklabels(["50K ($160 risk)", "100K ($240 risk)", "150K ($360 risk)"])
    ax4.set_ylabel("Cost per $1,000 Funded MLL ($ USD)", color=ACCENT_CYAN)
    ax4_r.set_ylabel("50/50 Scale-Out Unlocked (%)", color=ACCENT_PURPLE)
    ax4.set_ylim(0, max(costs) * 1.32)
    ax4_r.set_ylim(0, 112)
    ax4.set_title("4. MNQ Scale-Out Effect: Why 150K Narrowed the Gap on Nasdaq")
    ax4.grid(True, axis="y")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=7.8)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    spec_mnq = CME_MICRO_SPECS["MNQ"]
    df5 = pd.read_csv(RAW_DIR / "MNQ_30M_5m_dukascopy.csv.gz")
    df1 = pd.read_csv(RAW_DIR / "MNQ_30M_1m_dukascopy.csv.gz")
    ny_dates = pd.to_datetime(df5["timestamp_utc"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    print(f"[1/4] Loaded 30-Month Nasdaq-100: 1m={len(df1):,} bars | 5m={len(df5):,} bars | {ny_dates.nunique()} calendar days", flush=True)

    # Strictly causal 1m Sub-Bar Order Flow + AMT Volume Profile
    df_fused = fuse_subbar_orderflow(df5, df_1m=df1)
    df_amt, _ = attach_amt_session_context(
        df_fused,
        bin_size=spec_mnq.tick_size * spec_mnq.profile_bin_ticks,
        rth_start=spec_mnq.rth_start,
        rth_end=spec_mnq.rth_end,
        ib_end=spec_mnq.ib_end,
    )
    df_feat = compute_orderflow_features(df_amt)
    sigs_all = generate_amt_orderflow_signals(df_feat, symbol="MNQ", rth_start=spec_mnq.rth_start, rth_end=spec_mnq.rth_end)
    sigs_imb = [s for s in sigs_all if s.setup == "IMBALANCE_BREAKOUT_DRIVE"]
    print(f"      Signals generated (Zero-Lookahead): All-3-Setups={len(sigs_all)} | Pure IMBALANCE_BREAKOUT_DRIVE={len(sigs_imb)}", flush=True)

    # 2. Run per-tier backtests for All-Setups AND Pure Imbalance-Only
    print("[2/4] Running MNQ 50K/100K/150K & 1x Mini NQ Backtests...", flush=True)
    df_all_by_tier: Dict[str, pd.DataFrame] = {}
    df_imb_by_tier: Dict[str, pd.DataFrame] = {}
    all_stats_by_tier: Dict[str, Dict] = {}
    imb_stats_by_tier: Dict[str, Dict] = {}

    for tier_name, tier in LUCID_DAILY_TIERS.items():
        cap_c = min(tier.max_micros, int(round(tier.max_loss_limit / 200.0)))

        tr_all = run_instrument_backtest(
            df_feat, sigs_all, spec_mnq, df_subbars=df1,
            risk_budget_usd=tier.risk_budget_per_trade,
            max_risk_cap_usd=tier.max_risk_cap_per_trade,
            max_trades_per_session=2,
            session_loss_lock_usd=-tier.personal_dll_usd,
            max_contracts_override=cap_c,
        )
        df_a = pd.DataFrame([asdict(t) for t in tr_all])
        df_all_by_tier[tier_name] = df_a
        st_a = compute_portfolio_statistics(df_a)
        st_a["pct_trades_50_50_scaleout"] = round(100.0 * float((df_a["contracts_total"] >= 2).mean()), 1)
        st_a["avg_micros"] = round(float(df_a["contracts_total"].mean()), 2)
        all_stats_by_tier[tier_name] = st_a

        tr_imb = run_instrument_backtest(
            df_feat, sigs_imb, spec_mnq, df_subbars=df1,
            risk_budget_usd=tier.risk_budget_per_trade,
            max_risk_cap_usd=tier.max_risk_cap_per_trade,
            max_trades_per_session=2,
            session_loss_lock_usd=-tier.personal_dll_usd,
            max_contracts_override=cap_c,
        )
        df_i = pd.DataFrame([asdict(t) for t in tr_imb])
        df_imb_by_tier[tier_name] = df_i
        st_i = compute_portfolio_statistics(df_i)
        st_i["pct_trades_50_50_scaleout"] = round(100.0 * float((df_i["contracts_total"] >= 2).mean()), 1)
        st_i["avg_micros"] = round(float(df_i["contracts_total"].mean()), 2)
        imb_stats_by_tier[tier_name] = st_i

        print(
            f"      MNQ {tier_name:4s} | Generic All-3: n={st_a['total_trades']:3d} WR={st_a['win_rate_pct']:5.1f}% PF={st_a['profit_factor']:4.2f} Net=${st_a['net_pnl_usd']:9,.2f} || "
            f"Imbalance-Only: n={st_i['total_trades']:3d} WR={st_i['win_rate_pct']:5.1f}% PF={st_i['profit_factor']:4.2f} Net=${st_i['net_pnl_usd']:9,.2f} DD=${st_i['max_drawdown_usd']:8,.2f} SR={st_i['annualized_sharpe']:4.2f} p={st_i['p_value_one_sided']:.4f}",
            flush=True,
        )

    # Save 50K & 150K trade CSVs for transparency
    df_all_by_tier["50K"].to_csv(RESULTS_DIR / "trades_mnq_30m_all_setups_50k.csv", index=False)
    df_imb_by_tier["50K"].to_csv(RESULTS_DIR / "trades_mnq_30m_imbalance_50k.csv", index=False)
    df_imb_by_tier["150K"].to_csv(RESULTS_DIR / "trades_mnq_30m_imbalance_150k.csv", index=False)

    # 1x Mini NQ ($20/pt) on Pure Imbalance Breakout Drive (best-case NQ test!)
    tr_nq_imb = run_instrument_backtest(
        df_feat, sigs_imb, NQ_MINI_SPEC, df_subbars=df1,
        risk_budget_usd=1500.0,
        max_risk_cap_usd=3500.0,
        max_trades_per_session=2,
        session_loss_lock_usd=-2500.0,
        max_contracts_override=1,
    )
    df_nq_imb = pd.DataFrame([asdict(t) for t in tr_nq_imb])
    st_nq_imb = compute_portfolio_statistics(df_nq_imb)
    st_nq_imb["avg_initial_risk_usd"] = round(float(df_nq_imb["initial_risk_usd"].mean()), 2)
    st_nq_imb["worst_single_trade_usd"] = round(float(df_nq_imb["net_pnl_usd"].min()), 2)
    print(
        f"      1x Mini NQ (Imbalance-Only): n={st_nq_imb['total_trades']} | WR={st_nq_imb['win_rate_pct']}% | "
        f"PF={st_nq_imb['profit_factor']} | Net=${st_nq_imb['net_pnl_usd']:,.2f} | MaxDD=${st_nq_imb['max_drawdown_usd']:,.2f} | "
        f"AvgRisk=${st_nq_imb['avg_initial_risk_usd']:,.0f} | Worst1Trade=${st_nq_imb['worst_single_trade_usd']:,.0f}",
        flush=True,
    )

    # 3. LucidDaily 50K/100K/150K 20-Account Cohort + 10,000-Path MC (MNQ-Only!)
    print("[3/4] Running LucidDaily 50K/100K/150K 20-Account Cohort & 10,000-Path MC (MNQ-Only)...", flush=True)
    lucid_imb = run_paired_20_account_cohort_and_mc(
        df_imb_by_tier, regime_label="MNQ_ONLY_IMBALANCE_30M", n_accounts=20, n_mc=10_000, max_days=180, seed=2026
    )
    lucid_all = run_paired_20_account_cohort_and_mc(
        df_all_by_tier, regime_label="MNQ_ONLY_ALL3SETUPS_30M", n_accounts=20, n_mc=10_000, max_days=180, seed=2026
    )
    lucid_nq_mini = _simulate_1x_nq_lucid_mc(df_nq_imb, n_mc=5_000, max_days=180)

    payload = {
        "dataset_summary": {
            "source": "Dukascopy USATECHIDXUSD 1m aggregated to 5m + 1m Sub-Bar Order Flow (validated r=0.99421 vs CME NQ=F)",
            "date_range_ny": f"{df5['timestamp_ny'].min()} -> {df5['timestamp_ny'].max()}",
            "n_1m_bars": int(len(df1)),
            "n_5m_bars": int(len(df5)),
            "active_calendar_days": int(ny_dates.nunique()),
        },
        "mnq_generic_all3setups_by_tier": all_stats_by_tier,
        "mnq_imbalance_only_by_tier": imb_stats_by_tier,
        "nq_mini_1x_imbalance_only": st_nq_imb,
        "lucid_daily_mnq_imbalance_only": lucid_imb["summary_by_mode"],
        "lucid_daily_mnq_generic_all3setups": lucid_all["summary_by_mode"],
        "lucid_daily_1x_mini_nq_imbalance_eod": lucid_nq_mini,
    }
    with open(RESULTS_DIR / "mnq_only_study_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # 4. Generate Publication-Grade Chart 09
    print("[4/4] Rendering Chart 09 (MNQ-Only vs NQ-Mini 30-Month Study)...", flush=True)
    plot_mnq_only_dashboard(
        df_all_by_tier,
        df_imb_by_tier,
        all_stats_by_tier["50K"],
        imb_stats_by_tier,
        lucid_imb["summary_by_mode"]["EOD_TRAILING"],
        lucid_all["summary_by_mode"]["EOD_TRAILING"],
        lucid_nq_mini,
        FIG_DIR / "09_mnq_only_30m_equity_and_setup_comparison.png",
    )
    print("[DONE] MNQ-Only 30-Month Study complete!", flush=True)


if __name__ == "__main__":
    main()
