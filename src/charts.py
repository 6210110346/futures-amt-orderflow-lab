"""
Publication-Grade Institutional Visualization Suite for Futures AMT & Order Flow Lab.

Generates 6 high-DPI analytical charts in `results/figures/` for README & Thai Masterclass:
01_equity_and_drawdown.png
02_amt_volume_profile_anatomy.png
03_setup_and_instrument_breakdown.png
04_prop_firm_monte_carlo.png
05_orderflow_ablation_and_calibration.png
06_r_distribution_and_mae_mfe.png
"""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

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
            "text.parse_math": False,  # Prevent literal '$' currency symbols from triggering italic mathtext!
        }
    )


def plot_equity_and_drawdown(df_trades: pd.DataFrame, stats: Dict, out_path: Path) -> None:
    _apply_dark_style()
    df = df_trades.sort_values("entry_time_ny").reset_index(drop=True)
    x = np.arange(1, len(df) + 1)
    eq = np.cumsum(df["net_pnl_usd"].to_numpy(dtype=float))
    peaks = np.maximum.accumulate(np.maximum(0.0, eq))
    dd = eq - peaks

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [2.4, 1]}, sharex=True)
    fig.subplots_adjust(hspace=0.14)

    ax1.plot(x, eq, color=ACCENT_CYAN, lw=2.4, label="Cumulative Net PnL (After Commissions & Slippage)")
    ax1.plot(x, peaks, color=ACCENT_GREEN, lw=1.0, ls="--", alpha=0.65, label="Equity High-Water Mark")
    ax1.fill_between(x, 0, eq, where=(eq >= 0), color=ACCENT_CYAN, alpha=0.14)
    ax1.axhline(3000, color=ACCENT_AMBER, ls=":", lw=1.6, label="Topstep $50K Combine Profit Target (+$3,000)")

    mid = len(df) // 2
    ax1.axvline(mid, color=ACCENT_PURPLE, ls="--", lw=1.3, alpha=0.85, label=f"50/50 Walk-Forward Out-of-Sample Split (Trade #{mid})")

    title_str = (
        f"CME Micro Futures AMT + Sub-Bar Order Flow Backtest ({stats['total_trades']} Verified Trades | "
        f"WR: {stats['win_rate_pct']:.1f}% | Net: +${stats['net_pnl_usd']:,.0f} | PF: {stats['profit_factor']:.2f} | Sharpe: {stats['annualized_sharpe']:.2f})"
    )
    ax1.set_title(title_str, pad=12)
    ax1.set_ylabel("Cumulative Net Profit ($ USD)")
    ax1.grid(True)
    ax1.legend(loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=9)

    ax2.fill_between(x, dd, 0, color=ACCENT_RED, alpha=0.35)
    ax2.plot(x, dd, color=ACCENT_RED, lw=1.5, label=f"Underwater Drawdown (Max DD: ${stats['max_drawdown_usd']:,.0f})")
    ax2.axhline(-2000, color=ACCENT_AMBER, ls="--", lw=1.5, label="Prop Firm $50K Max Loss Limit (-$2,000)")
    ax2.set_ylabel("Drawdown ($)")
    ax2.set_xlabel("Chronological Executed Trade Number")
    ax2.set_ylim(min(-2250.0, float(dd.min()) * 1.18), 120.0)
    ax2.grid(True)
    ax2.legend(loc="lower left", facecolor=BG_DARK, edgecolor="#374151", fontsize=9)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_amt_volume_profile_anatomy(
    df_session: pd.DataFrame,
    prior_profile,
    trade_row: pd.Series,
    out_path: Path,
) -> None:
    _apply_dark_style()
    fig = plt.figure(figsize=(13.5, 7.8))
    fig.suptitle(
        f"Institutional Trade Anatomy: {trade_row['symbol']} ({trade_row['session_date']}) | "
        f"Setup: {trade_row['setup']} | Net PnL: +${trade_row['net_pnl_usd']:.2f} (+{trade_row['r_multiple']:.2f}R)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 4.1], height_ratios=[2.65, 1.0], wspace=0.14, hspace=0.15)

    ax_vp = fig.add_subplot(gs[0, 0])
    ax_px = fig.add_subplot(gs[0, 1], sharey=ax_vp)
    ax_of = fig.add_subplot(gs[1, 1], sharex=ax_px)
    ax_leg = fig.add_subplot(gs[1, 0])
    ax_leg.axis("off")

    bp = prior_profile.bin_prices
    bv = prior_profile.bin_volumes
    va_mask = (bp >= prior_profile.val) & (bp <= prior_profile.vah)
    colors_vp = [ACCENT_CYAN if m else "#4b5563" for m in va_mask]
    bar_h = (bp[1] - bp[0]) * 0.88 if len(bp) > 1 else 0.5
    ax_vp.barh(bp, bv, height=bar_h, color=colors_vp, alpha=0.82)
    ax_vp.axhline(prior_profile.vah, color=ACCENT_AMBER, ls="--", lw=1.4)
    ax_vp.axhline(prior_profile.poc, color=ACCENT_PURPLE, ls="-", lw=1.8)
    ax_vp.axhline(prior_profile.val, color=ACCENT_AMBER, ls=":", lw=1.4)
    ax_vp.set_title("Prior RTH Profile (70% VA)", fontsize=10)
    ax_vp.set_xlabel("Volume")
    ax_vp.set_ylabel(f"{trade_row['symbol']} Price")
    ax_vp.invert_xaxis()
    ax_vp.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val/1000:.0f}k" if abs(val) >= 1000 else f"{val:.0f}"))
    ax_vp.grid(True, alpha=0.4)

    sub = df_session.reset_index(drop=True)
    idx = np.arange(len(sub))
    o = sub["open"].to_numpy(dtype=float)
    h = sub["high"].to_numpy(dtype=float)
    l = sub["low"].to_numpy(dtype=float)
    c = sub["close"].to_numpy(dtype=float)

    up = c >= o
    ax_px.vlines(idx[up], l[up], h[up], color=ACCENT_GREEN, lw=1.0)
    ax_px.vlines(idx[~up], l[~up], h[~up], color=ACCENT_RED, lw=1.0)
    body_h = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.003)
    ax_px.bar(idx[up], body_h[up], bottom=o[up], width=0.62, color=ACCENT_GREEN, alpha=0.9)
    ax_px.bar(idx[~up], body_h[~up], bottom=c[~up], width=0.62, color=ACCENT_RED, alpha=0.9)

    fmt_p = ".4f" if trade_row["symbol"] == "M6E" else ".2f"
    ax_px.plot(idx, sub["rth_vwap"], color="#38bdf8", lw=1.8, label="Developing RTH VWAP")
    ax_px.axhline(prior_profile.vah, color=ACCENT_AMBER, ls="--", lw=1.4, label=f"Prior VAH ({prior_profile.vah:{fmt_p}})")
    ax_px.axhline(prior_profile.poc, color=ACCENT_PURPLE, ls="-", lw=1.7, label=f"Prior POC ({prior_profile.poc:{fmt_p}})")
    ax_px.axhline(prior_profile.val, color=ACCENT_AMBER, ls=":", lw=1.4, label=f"Prior VAL ({prior_profile.val:{fmt_p}})")

    t_ny = pd.to_datetime(sub["timestamp_utc"], utc=True).dt.tz_convert("America/New_York")
    t_in = pd.to_datetime(trade_row["entry_time_ny"], utc=True).tz_convert("America/New_York")
    t_out = pd.to_datetime(trade_row["exit_time_ny"], utc=True).tz_convert("America/New_York")
    in_i = int(np.argmin(np.abs((t_ny - t_in).dt.total_seconds())))
    out_i = int(np.argmin(np.abs((t_ny - t_out).dt.total_seconds())))

    ax_px.scatter([in_i], [trade_row["entry_price"]], color="#ffffff", edgecolor=ACCENT_CYAN, s=115, zorder=8, label=f"Entry ({trade_row['direction_str']} @ {trade_row['entry_price']:{fmt_p}})")
    ax_px.hlines(trade_row["initial_stop"], in_i, max(out_i, in_i + 4), colors=ACCENT_RED, linestyles="--", lw=1.7, label=f"Stop ({trade_row['initial_stop']:{fmt_p}})")
    ax_px.hlines(trade_row["tp1_price"], in_i, max(out_i, in_i + 4), colors=ACCENT_GREEN, linestyles=":", lw=1.7, label=f"TP1 ({trade_row['tp1_price']:{fmt_p}})")
    ax_px.hlines(trade_row["tp2_price"], in_i, max(out_i, in_i + 4), colors=ACCENT_CYAN, linestyles="-.", lw=1.7, label=f"TP2 ({trade_row['tp2_price']:{fmt_p}})")

    ax_px.set_title("5-Minute RTH Price Action + AMT Value Levels + Developing VWAP", fontsize=10.5)
    plt.setp(ax_px.get_xticklabels(), visible=False)
    ax_px.grid(True)
    ax_px.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.3, ncol=2)

    d_vals = sub["delta"].to_numpy(dtype=float)
    d_cols = [ACCENT_GREEN if d >= 0 else ACCENT_RED for d in d_vals]
    ax_of.bar(idx, d_vals, color=d_cols, alpha=0.78, width=0.65)
    ax_of.axhline(0, color=TEXT_MUTED, lw=0.8)
    ax_of.axvline(in_i, color=ACCENT_CYAN, ls="--", lw=1.3)
    ax_of.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val/1000:.0f}k" if abs(val) >= 1000 else f"{val:.0f}"))

    ax_cvd = ax_of.twinx()
    ax_cvd.plot(idx, sub["session_cvd"], color=ACCENT_AMBER, lw=1.8)
    ax_cvd.set_ylabel("Session CVD", color=ACCENT_AMBER, fontsize=9)
    ax_cvd.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val/1000:.0f}k" if abs(val) >= 1000 else f"{val:.0f}"))

    tick_pos = np.linspace(0, len(sub) - 1, min(9, len(sub)), dtype=int)
    ax_of.set_xticks(tick_pos)
    ax_of.set_xticklabels(t_ny.iloc[tick_pos].dt.strftime("%H:%M"), fontsize=8.5)
    ax_of.set_xlabel("New York RTH Session Clock (EST/EDT)")
    ax_of.set_ylabel("Bar Delta", fontsize=9)
    ax_of.grid(True)

    summary_box = (
        f"Order Flow Telemetry\n"
        f"--------------------\n"
        f"Level : {trade_row['ref_level_name']}\n"
        f"Size  : {trade_row['contracts_total']} Micro(s)\n"
        f"DeltaZ: {trade_row['delta_z']:+.2f}\n"
        f"RelVol: {trade_row['rel_vol']:.2f}x\n"
        f"Risk  : ${trade_row['initial_risk_usd']:.0f}\n"
        f"NetPnL: +${trade_row['net_pnl_usd']:.2f}"
    )
    ax_leg.text(0.0, 0.95, summary_box, va="top", ha="left", fontsize=8.8, family="monospace", color=TEXT_MAIN)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_setup_and_instrument_breakdown(stats: Dict, out_path: Path) -> None:
    _apply_dark_style()
    n_syms = len(stats["by_symbol"])
    fig_w = 15.8 if n_syms > 5 else 13.5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.8), gridspec_kw={"width_ratios": [1.0, 1.35 if n_syms > 5 else 1.0]})

    setups = list(stats["by_setup"].keys())
    s_pnl = [stats["by_setup"][k]["net_pnl_usd"] for k in setups]
    s_pf = [stats["by_setup"][k]["profit_factor"] for k in setups]
    s_wr = [stats["by_setup"][k]["win_rate_pct"] for k in setups]
    s_cnt = [stats["by_setup"][k]["trades"] for k in setups]

    short_names = [s.replace("_", "\n") for s in setups]
    s_cols = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in s_pnl]
    bars1 = ax1.bar(short_names, s_pnl, color=s_cols, alpha=0.88, width=0.52)
    ax1.axhline(0, color=TEXT_MUTED, lw=1.0)
    ax1.set_title("Net Profit & Metrics by AMT + Order Flow Setup")
    ax1.set_ylabel("Net Profit ($ USD)")
    ax1.grid(True, axis="y")
    span1 = max(max(s_pnl), 100.0) - min(min(s_pnl), 0.0)
    for b, pf, wr, cnt in zip(bars1, s_pf, s_wr, s_cnt):
        y = b.get_height()
        y_txt = y + span1 * 0.03 if y >= 0 else y - span1 * 0.13
        ax1.text(
            b.get_x() + b.get_width() / 2,
            y_txt,
            f"n={cnt} | WR {wr:.0f}%\nPF {pf:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT_MAIN,
        )
    ax1.set_ylim(min(0.0, min(s_pnl) - span1 * 0.24), max(s_pnl) + span1 * 0.26)

    syms = sorted(stats["by_symbol"].keys(), key=lambda k: stats["by_symbol"][k]["net_pnl_usd"], reverse=True)
    m_pnl = [stats["by_symbol"][k]["net_pnl_usd"] for k in syms]
    m_pf = [stats["by_symbol"][k]["profit_factor"] for k in syms]
    m_wr = [stats["by_symbol"][k]["win_rate_pct"] for k in syms]
    m_cnt = [stats["by_symbol"][k]["trades"] for k in syms]

    cols2 = [ACCENT_CYAN if v >= 0 else ACCENT_RED for v in m_pnl]
    bars2 = ax2.bar(syms, m_pnl, color=cols2, alpha=0.88, width=0.58)
    ax2.axhline(0, color=TEXT_MUTED, lw=1.0)
    ax2.set_title(f"Net Profit & Metrics by CME Futures Contract ({n_syms} Markets)")
    ax2.set_ylabel("Net Profit ($ USD)")
    ax2.grid(True, axis="y")
    span2 = max(max(m_pnl), 100.0) - min(min(m_pnl), 0.0)
    for b, pf, wr, cnt in zip(bars2, m_pf, m_wr, m_cnt):
        y = b.get_height()
        y_txt = y + span2 * 0.025 if y >= 0 else y - span2 * 0.14
        lbl = f"n={cnt}\nPF {pf:.2f}" if n_syms > 5 else f"n={cnt} | WR {wr:.0f}%\nPF {pf:.2f}"
        ax2.text(
            b.get_x() + b.get_width() / 2,
            y_txt,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.6 if n_syms > 5 else 8.2,
            color=TEXT_MAIN,
        )
    ax2.set_ylim(min(0.0, min(m_pnl) - span2 * 0.25), max(m_pnl) + span2 * 0.24)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_prop_firm_monte_carlo(mc_data: Dict, out_path: Path) -> None:
    _apply_dark_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    topstep = mc_data["plans_comparison"]["Topstep_50K_EOD"]
    paths = topstep.get("sample_equity_paths", [])
    for p in paths:
        ax1.plot(range(len(p)), p, color=ACCENT_CYAN, alpha=0.22, lw=1.1)
    if paths:
        arr = np.array(paths)
        med_path = np.median(arr, axis=0)
        ax1.plot(range(len(med_path)), med_path, color="#ffffff", lw=2.4, label="Median Monte Carlo Trajectory")

    ax1.axhline(3000, color=ACCENT_GREEN, ls="--", lw=1.8, label="+$3,000 Profit Target")
    ax1.axhline(-2000, color=ACCENT_RED, ls="--", lw=1.8, label="-$2,000 Max Loss Limit")
    ax1.set_title(f"Topstep $50K Combine: 10,000-Path Monte Carlo\n(Pass Rate: {topstep['pass_rate_pct']:.1f}% | Median Days: {topstep['median_days_to_pass']})")
    ax1.set_xlabel("Simulated Active Trading Days")
    ax1.set_ylabel("Account Net Profit ($ USD)")
    ax1.grid(True)
    ax1.legend(loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)

    plans = list(mc_data["plans_comparison"].keys())
    labels = ["Topstep 50K\n(EOD + 55% Cons)", "MFFU 50K\n(EOD + 50% Cons)", "Tradeify 50K\n(EOD, No Cons)", "Apex 50K\n(Intraday Trail)"]
    pass_rates = [mc_data["plans_comparison"][p]["pass_rate_pct"] for p in plans]
    breach_rates = [mc_data["plans_comparison"][p]["breach_rate_pct"] for p in plans]

    x = np.arange(len(plans))
    w = 0.36
    b1 = ax2.bar(x - w / 2, pass_rates, width=w, color=ACCENT_GREEN, alpha=0.9, label="Evaluation Pass Rate (%)")
    b2 = ax2.bar(x + w / 2, breach_rates, width=w, color=ACCENT_RED, alpha=0.85, label="Drawdown Breach Rate (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Probability (%) across 10,000 Runs")
    ax2.set_title("Prop Firm Evaluation Pass vs Breach Probability (60-Day Window)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)

    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.5, color=ACCENT_GREEN)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.5, color=ACCENT_RED)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_orderflow_ablation_and_calibration(
    df_1m_calib: pd.DataFrame,
    calib_report: Dict,
    ablation_coarse_stats: Dict,
    ablation_subbar_stats: Dict,
    out_path: Path,
) -> None:
    from src.orderflow import compute_orderflow_features

    _apply_dark_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3))

    sample = df_1m_calib.iloc[:1800].copy().reset_index(drop=True)
    blind = sample[["timestamp_utc", "timestamp_ny", "open", "high", "low", "close", "volume"]].copy()
    est = compute_orderflow_features(blind)
    true_cvd = np.cumsum(sample["true_delta"].to_numpy(dtype=float))
    est_cvd = np.cumsum(est["delta"].to_numpy(dtype=float))

    true_z = (true_cvd - true_cvd.mean()) / max(true_cvd.std(), 1e-9)
    est_z = (est_cvd - est_cvd.mean()) / max(est_cvd.std(), 1e-9)

    ax1.plot(true_z, color=ACCENT_GREEN, lw=1.9, label="True Exchange L1 Taker CVD (Ground Truth)")
    ax1.plot(est_z, color=ACCENT_CYAN, lw=1.5, ls="--", alpha=0.9, label="Sub-Bar BVC+CLV Estimated CVD")
    ax1.set_title(
        f"L1 Taker Order Flow Calibration ({calib_report['n_1m_bars_tested']:,} Real 1m Bars)\n"
        f"5m Fused Pearson r = {calib_report['pearson_r_5m_subbar_fused']:.3f} | "
        f"Sign Accuracy = {100*calib_report['directional_sign_accuracy_5m_subbar_fused']:.1f}%"
    )
    ax1.set_xlabel("1-Minute Futures Bars (Sample Window)")
    ax1.set_ylabel("Normalized Cumulative Volume Delta (CVD)")
    ax1.grid(True)
    ax1.legend(loc="best", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)

    # Right: Empirical Ablation Bar Comparison (Why Intrabar Order Flow Matters!)
    metrics_labels = ["Win Rate (%)", "Profit Factor (x25)", "Annual Sharpe (x10)"]
    c_vals = [
        ablation_coarse_stats["win_rate_pct"],
        ablation_coarse_stats["profit_factor"] * 25.0,
        max(0.0, ablation_coarse_stats["annualized_sharpe"] * 10.0),
    ]
    s_vals = [
        ablation_subbar_stats["win_rate_pct"],
        ablation_subbar_stats["profit_factor"] * 25.0,
        max(0.0, ablation_subbar_stats["annualized_sharpe"] * 10.0),
    ]
    raw_c = [
        f"{ablation_coarse_stats['win_rate_pct']:.1f}%",
        f"PF {ablation_coarse_stats['profit_factor']:.2f}",
        f"SR {ablation_coarse_stats['annualized_sharpe']:.2f}",
    ]
    raw_s = [
        f"{ablation_subbar_stats['win_rate_pct']:.1f}%",
        f"PF {ablation_subbar_stats['profit_factor']:.2f}",
        f"SR {ablation_subbar_stats['annualized_sharpe']:.2f}",
    ]

    x = np.arange(len(metrics_labels))
    w = 0.35
    b_c = ax2.bar(x - w / 2, c_vals, width=w, color="#6b7280", alpha=0.88, label=f"AMT + Plain 5m Candle Only (n={ablation_coarse_stats['total_trades']})")
    b_s = ax2.bar(x + w / 2, s_vals, width=w, color=ACCENT_CYAN, alpha=0.92, label=f"AMT + 1m/2m Sub-Bar Order Flow (n={ablation_subbar_stats['total_trades']})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Win Rate", "Profit Factor", "Annualized Sharpe"], fontsize=9.5)
    ax2.set_ylabel("Scaled Score")
    ax2.set_ylim(0, max(max(s_vals), max(c_vals)) * 1.25)
    ax2.set_title("Ablation Proof: Why Intrabar Order Flow Transforms AMT Edge")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", facecolor=BG_DARK, edgecolor="#374151", fontsize=8.5)

    for b, lbl in zip(b_c, raw_c):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, lbl, ha="center", fontsize=8.8, color=TEXT_MUTED)
    for b, lbl in zip(b_s, raw_s):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, lbl, ha="center", fontsize=9.0, fontweight="bold", color=ACCENT_CYAN)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_r_distribution_and_mae_mfe(df_trades: pd.DataFrame, out_path: Path) -> None:
    _apply_dark_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    r_vals = df_trades["r_multiple"].to_numpy(dtype=float)
    bins = np.linspace(min(-1.4, r_vals.min()), max(2.8, r_vals.max()), 22)
    _, b_edges, patches = ax1.hist(r_vals, bins=bins, edgecolor=BG_DARK, alpha=0.9)
    for p, left_edge in zip(patches, b_edges[:-1]):
        p.set_facecolor(ACCENT_GREEN if left_edge >= -0.02 else ACCENT_RED)
    ax1.axvline(0, color="#ffffff", ls="--", lw=1.2)
    ax1.axvline(r_vals.mean(), color=ACCENT_AMBER, ls="-", lw=1.8, label=f"Mean Expectancy: {r_vals.mean():+.3f}R")
    ax1.set_title("Trade R-Multiple Distribution (Asymmetric Right-Tail Payoff)")
    ax1.set_xlabel("Realized R-Multiple (Net of Commissions & Slippage)")
    ax1.set_ylabel("Trade Frequency")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=9)

    wins = df_trades[df_trades["net_pnl_usd"] > 0]
    losses = df_trades[df_trades["net_pnl_usd"] <= 0]
    ax2.scatter(np.abs(losses["mae_usd"]), losses["mfe_usd"], color=ACCENT_RED, alpha=0.65, s=38, label="Losing Trades")
    ax2.scatter(np.abs(wins["mae_usd"]), wins["mfe_usd"], color=ACCENT_GREEN, alpha=0.78, s=42, label="Winning Trades")
    ax2.set_title("Intraday MAE vs MFE Excursion ($ USD per Trade)")
    ax2.set_xlabel("Max Adverse Excursion |MAE| ($ Intraday Heat)")
    ax2.set_ylabel("Max Favorable Excursion MFE ($ Peak Open Profit)")
    ax2.grid(True)
    ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor="#374151", fontsize=9)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
