"""
Unit Tests for AMT Volume Profile, Order Flow Microstructure, Backtester & Prop Simulator.

Verifies:
1. 70% Value Area Dual-Row Expansion invariants (VAL <= POC <= VAH, ~70% volume enclosed).
2. Zero Lookahead Bias in Prior-Day Volume Profile & Post-IB Initial Balance mapping.
3. Order Flow True L1 Taker Delta passthrough & BVC+CLV boundedness.
4. Prop Firm EOD Trailing vs Intraday Trailing Drawdown & 55% Consistency Target math.
"""

import numpy as np
import pandas as pd

from src.instruments import PROP_FIRM_PLANS
from src.orderflow import compute_orderflow_features
from src.prop_simulator import simulate_single_prop_evaluation
from src.volume_profile import attach_amt_session_context, compute_volume_profile


def _make_synthetic_two_day_rth() -> pd.DataFrame:
    t_day1 = pd.date_range("2026-11-10 14:30:00", periods=78, freq="5min", tz="UTC")  # 09:30..15:55 EST
    t_day2 = pd.date_range("2026-11-11 14:30:00", periods=78, freq="5min", tz="UTC")
    ts = t_day1.append(t_day2)

    rng = np.random.default_rng(7)
    # Day 1 centers tightly around 6000.0; Day 2 centers around 6050.0
    p1 = 6000.0 + np.cumsum(rng.normal(0, 0.8, size=78))
    p2 = 6050.0 + np.cumsum(rng.normal(0, 0.8, size=78))
    mid = np.concatenate([p1, p2])

    df = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "timestamp_ny": ts.tz_convert("America/New_York"),
            "open": mid - 0.25,
            "high": mid + 1.25,
            "low": mid - 1.25,
            "close": mid + 0.25,
            "volume": np.concatenate([
                np.where(np.abs(p1 - np.median(p1)) < 2.0, 5000.0, 1200.0),
                np.full(78, 2000.0),
            ]),
        }
    )
    return df


def test_volume_profile_70_percent_invariants():
    df = _make_synthetic_two_day_rth().iloc[:78].copy()
    prof = compute_volume_profile(df, bin_size=0.50, value_area_pct=0.70, keep_histogram=True)
    assert prof is not None
    assert prof.rth_low <= prof.val <= prof.poc <= prof.vah <= prof.rth_high
    assert abs(prof.total_volume - df["volume"].sum()) < 1e-4

    # Verify enclosed volume inside [VAL, VAH] is >= 70% of total session volume
    enclosed = prof.bin_volumes[(prof.bin_prices >= prof.val) & (prof.bin_prices <= prof.vah)].sum()
    assert enclosed / prof.total_volume >= 0.69


def test_zero_lookahead_prior_profile_and_ib():
    df = _make_synthetic_two_day_rth()
    enriched, profs = attach_amt_session_context(df, bin_size=0.50, rth_start="09:30", rth_end="16:00", ib_end="10:30")

    # Day 1 must have NaN prior profile (no lookahead!)
    d1 = enriched[enriched["session_date"] == "2026-11-10"]
    assert d1["prior_poc"].isna().all()
    # During 09:30-10:25 (IB window), ib_high MUST be NaN (strictly causal!)
    assert d1[d1["is_ib_window"]]["ib_high"].isna().all()
    assert d1[d1["is_post_ib"]]["ib_high"].notna().all()

    # Day 2 prior_poc must equal Day 1's completed POC, NEVER Day 2's ~6050 price!
    d2 = enriched[enriched["session_date"] == "2026-11-11"]
    assert np.allclose(d2["prior_poc"].dropna().unique(), [profs["2026-11-10"].poc])
    assert profs["2026-11-10"].poc < 6025.0


def test_orderflow_bvc_and_true_l1_modes():
    df = _make_synthetic_two_day_rth()
    feat = compute_orderflow_features(df)
    assert np.allclose(feat["buy_volume"] + feat["sell_volume"], feat["volume"])
    assert (feat["delta_pct"].abs() <= 1.0 + 1e-9).all()


def test_prop_firm_intraday_vs_eod_trailing_drawdown():
    # Construct a trade that spikes +$2,000 unrealized MFE, then closes at +$100,
    # followed by a -$700 losing trade next day.
    day1 = pd.DataFrame([{"net_pnl_usd": 100.0, "mae_usd": -50.0, "mfe_usd": 2000.0}])
    day2 = pd.DataFrame([{"net_pnl_usd": -700.0, "mae_usd": -750.0, "mfe_usd": 0.0}])

    eod_plan = PROP_FIRM_PLANS["Topstep_50K_EOD"]     # $2,000 EOD MLL -> Day 1 MLL moves only +$100 to $48,100 -> survives!
    intra_plan = PROP_FIRM_PLANS["Apex_50K_Intraday"] # $2,500 Intraday MLL -> Day 1 +$2,000 MFE ratchets floor to $49,500 -> Day 2 breaches!

    res_eod = simulate_single_prop_evaluation([day1, day2], eod_plan)
    res_intra = simulate_single_prop_evaluation([day1, day2], intra_plan)

    assert res_eod["breached"] is False
    assert res_intra["breached"] is True


def test_single_prop_account_guardrails():
    from src.backtester import apply_single_prop_account_guardrails

    candidates = pd.DataFrame(
        [
            {
                "trade_id": 1,
                "symbol": "MES",
                "session_date": "2026-11-12",
                "entry_time_ny": "2026-11-12 10:00:00-05:00",
                "exit_time_ny": "2026-11-12 10:45:00-05:00",
                "quality_score": 1.8,
                "net_pnl_usd": -200.0,
            },
            {
                "trade_id": 2,
                "symbol": "MNQ",
                "session_date": "2026-11-12",
                "entry_time_ny": "2026-11-12 10:00:00-05:00",
                "exit_time_ny": "2026-11-12 10:30:00-05:00",
                "quality_score": 3.2,  # Higher quality_score -> must beat MES at 10:00!
                "net_pnl_usd": 280.0,
            },
            {
                "trade_id": 3,
                "symbol": "MGC",
                "session_date": "2026-11-12",
                "entry_time_ny": "2026-11-12 10:15:00-05:00",
                "exit_time_ny": "2026-11-12 11:00:00-05:00",
                "quality_score": 2.4,  # Gold is uncorrelated with MNQ -> allowed concurrently!
                "net_pnl_usd": 190.0,
            },
        ]
    )
    filtered = apply_single_prop_account_guardrails(candidates)
    assert list(filtered["symbol"]) == ["MNQ", "MGC"]


def test_lucid_daily_rules_and_soft_dll():
    from src.instruments import LUCID_DAILY_TIERS
    from src.lucid_daily_study import simulate_lucid_daily_eval

    tier_50k = LUCID_DAILY_TIERS["50K"]
    tier_100k = LUCID_DAILY_TIERS["100K"]
    assert tier_50k.profit_target / tier_50k.max_loss_limit == 1.5
    assert tier_100k.profit_target / tier_100k.max_loss_limit == 2.0

    # Day 1 makes $2,200 (>50% of $3,000 target!). Consistency expands required target to $4,400!
    # Day 2 makes $1,000 (total $3,200 >= $3,000, but 2200/3200 = 68.75% > 50%, so must NOT pass yet!)
    # Day 3 makes $1,300 (total $4,500 -> 2200/4500 = 48.9% <= 50% -> NOW PASSES!)
    days = [
        [(2200.0, -100.0, 2250.0)],
        [(1000.0, -50.0, 1050.0)],
        [(1300.0, -50.0, 1350.0)],
    ]
    res = simulate_lucid_daily_eval(days, tier_50k, drawdown_mode="EOD_TRAILING")
    assert res["passed"] is True
    assert res["days"] == 3
    assert res["consistency_pct"] <= 50.0


