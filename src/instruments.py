"""
Exact CME Micro Futures & Prop Firm Account Specifications (2026).

Why Micro Futures (MES, MNQ, MGC, MCL) are mandatory for $50K Prop Accounts:
A "$50,000" prop account has a $2,000 Maximum Loss Limit (MLL).
Your REAL capital is $2,000, NOT $50,000!
Micro contracts allow granular position sizing ($150-$200 risk per trade = 7.5%-10% of MLL)
and 50%/50% partial scale-outs at Point of Control (POC) + opposite Value Area boundary.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class FuturesSpec:
    symbol: str              # Trading contract code (e.g., MES)
    yahoo_ticker: str        # Data feed ticker (e.g., ES=F)
    name: str                # Human-readable name
    exchange: str            # CME / COMEX / NYMEX
    tick_size: float         # Minimum price fluctuation
    tick_value: float        # USD value per 1 tick per contract
    point_value: float       # USD value per 1.0 full point per contract
    commission_rt: float     # All-in round-turn commission & exchange fees (USD/contract)
    slippage_ticks: int      # Pessimistic adverse slippage per market order (in ticks)
    profile_bin_ticks: int   # Tick aggregation per Volume Profile row
    rth_start: str           # Primary liquid session start (America/New_York HH:MM)
    rth_end: str             # Primary liquid session end (America/New_York HH:MM)
    ib_end: str              # Initial Balance end (60 mins after RTH open)
    max_contracts_50k: int   # Safe max micro contracts on a $50K Prop Account ($2,000 MLL)


CME_MICRO_SPECS: Dict[str, FuturesSpec] = {
    "MES": FuturesSpec(
        symbol="MES",
        yahoo_ticker="ES=F",
        name="Micro E-mini S&P 500",
        exchange="CME",
        tick_size=0.25,
        tick_value=1.25,
        point_value=5.00,
        commission_rt=1.24,
        slippage_ticks=1,
        profile_bin_ticks=2,      # 0.50 pt Volume Profile rows
        rth_start="09:30",
        rth_end="16:00",
        ib_end="10:30",
        max_contracts_50k=8,
    ),
    "MNQ": FuturesSpec(
        symbol="MNQ",
        yahoo_ticker="NQ=F",
        name="Micro E-mini Nasdaq-100",
        exchange="CME",
        tick_size=0.25,
        tick_value=0.50,
        point_value=2.00,
        commission_rt=1.24,
        slippage_ticks=2,        # NQ moves faster -> 2 ticks ($1.00) conservative slippage
        profile_bin_ticks=8,      # 2.00 pt Volume Profile rows
        rth_start="09:30",
        rth_end="16:00",
        ib_end="10:30",
        max_contracts_50k=6,
    ),
    "MGC": FuturesSpec(
        symbol="MGC",
        yahoo_ticker="GC=F",
        name="Micro Gold Futures",
        exchange="COMEX",
        tick_size=0.10,
        tick_value=1.00,
        point_value=10.00,
        commission_rt=1.64,
        slippage_ticks=1,
        profile_bin_ticks=5,      # $0.50 Volume Profile rows
        rth_start="08:30",        # COMEX pit/NY liquid macro open
        rth_end="15:30",
        ib_end="09:30",
        max_contracts_50k=6,
    ),
    "MCL": FuturesSpec(
        symbol="MCL",
        yahoo_ticker="CL=F",
        name="Micro WTI Crude Oil",
        exchange="NYMEX",
        tick_size=0.01,
        tick_value=1.00,
        point_value=100.00,
        commission_rt=1.54,
        slippage_ticks=1,
        profile_bin_ticks=5,      # $0.05 Volume Profile rows
        rth_start="09:00",        # NYMEX Crude core US session
        rth_end="14:30",
        ib_end="10:00",
        max_contracts_50k=6,
    ),
    "MYM": FuturesSpec(
        symbol="MYM",
        yahoo_ticker="YM=F",
        name="Micro E-mini Dow Jones",
        exchange="CBOT",
        tick_size=1.00,
        tick_value=0.50,
        point_value=0.50,
        commission_rt=1.24,
        slippage_ticks=1,
        profile_bin_ticks=5,      # 5 pt Volume Profile rows
        rth_start="09:30",
        rth_end="16:00",
        ib_end="10:30",
        max_contracts_50k=10,
    ),
    "M2K": FuturesSpec(
        symbol="M2K",
        yahoo_ticker="RTY=F",
        name="Micro E-mini Russell 2000",
        exchange="CME",
        tick_size=0.10,
        tick_value=0.50,
        point_value=5.00,
        commission_rt=1.24,
        slippage_ticks=1,
        profile_bin_ticks=5,      # 0.50 pt Volume Profile rows
        rth_start="09:30",
        rth_end="16:00",
        ib_end="10:30",
        max_contracts_50k=8,
    ),
    "SIL": FuturesSpec(
        symbol="SIL",
        yahoo_ticker="SI=F",
        name="Micro Silver (1,000 oz)",
        exchange="COMEX",
        tick_size=0.005,
        tick_value=5.00,
        point_value=1000.00,
        commission_rt=2.24,
        slippage_ticks=1,
        profile_bin_ticks=4,      # $0.02 Volume Profile rows
        rth_start="08:30",
        rth_end="15:30",
        ib_end="09:30",
        max_contracts_50k=6,
    ),
    "MHG": FuturesSpec(
        symbol="MHG",
        yahoo_ticker="HG=F",
        name="Micro Copper (2,500 lbs)",
        exchange="COMEX",
        tick_size=0.0005,
        tick_value=1.25,
        point_value=2500.00,
        commission_rt=1.64,
        slippage_ticks=1,
        profile_bin_ticks=4,      # $0.0020 Volume Profile rows
        rth_start="08:30",
        rth_end="15:30",
        ib_end="09:30",
        max_contracts_50k=8,
    ),
    "NKD": FuturesSpec(
        symbol="NKD",
        yahoo_ticker="NKD=F",
        name="CME Nikkei 225 USD (Micro-Eq)",
        exchange="CME",
        tick_size=5.00,
        tick_value=2.50,
        point_value=0.50,
        commission_rt=1.64,
        slippage_ticks=1,
        profile_bin_ticks=4,      # 20 pt Volume Profile rows
        rth_start="09:30",
        rth_end="16:00",
        ib_end="10:30",
        max_contracts_50k=6,
    ),
}

CME_CORE4_SYMBOLS = ("MES", "MNQ", "MGC", "MCL")

# Official CME E-mini Nasdaq-100 (NQ = 10x MNQ) for head-to-head MNQ vs NQ prop-sizing study
NQ_MINI_SPEC = FuturesSpec(
    symbol="NQ",
    yahoo_ticker="NQ=F",
    name="E-mini Nasdaq-100 (Full Mini = 10x MNQ)",
    exchange="CME",
    tick_size=0.25,
    tick_value=5.00,
    point_value=20.00,
    commission_rt=4.04,
    slippage_ticks=2,         # 2 ticks ($10.00) conservative market-order slippage on fast NQ
    profile_bin_ticks=8,      # 2.00 pt Volume Profile rows
    rth_start="09:30",
    rth_end="16:00",
    ib_end="10:30",
    max_contracts_50k=1,      # Even 1 Mini NQ risks ~$1,400+ on typical 5m ATR!
)



@dataclass(frozen=True)
class PropFirmPlan:
    plan_id: str
    firm_name: str
    account_size: float
    profit_target: float
    max_loss_limit: float
    drawdown_type: str        # "EOD_TRAILING" or "INTRADAY_TRAILING"
    locks_at_start_balance: bool
    consistency_cap_pct: float  # e.g. 0.55 for 55% (1.0 = no consistency cap)
    daily_loss_limit: float   # Soft or hard daily stop (0 = none)
    monthly_fee_usd: float


PROP_FIRM_PLANS: Dict[str, PropFirmPlan] = {
    "Topstep_50K_EOD": PropFirmPlan(
        plan_id="Topstep_50K_EOD",
        firm_name="Topstep $50K Trading Combine",
        account_size=50_000.0,
        profit_target=3_000.0,
        max_loss_limit=2_000.0,
        drawdown_type="EOD_TRAILING",
        locks_at_start_balance=True,
        consistency_cap_pct=0.55,   # Best single day <= 55% ($1,650), else target expands
        daily_loss_limit=500.0,     # Personal / session safety lock
        monthly_fee_usd=49.0,
    ),
    "MFFU_Rapid_EOD_50K": PropFirmPlan(
        plan_id="MFFU_Rapid_EOD_50K",
        firm_name="MyFundedFutures $50K Rapid EOD",
        account_size=50_000.0,
        profit_target=3_000.0,
        max_loss_limit=2_000.0,
        drawdown_type="EOD_TRAILING",
        locks_at_start_balance=True,
        consistency_cap_pct=0.50,
        daily_loss_limit=500.0,
        monthly_fee_usd=97.0,
    ),
    "Tradeify_Growth_50K": PropFirmPlan(
        plan_id="Tradeify_Growth_50K",
        firm_name="Tradeify $50K Growth (EOD, No Eval Consistency)",
        account_size=50_000.0,
        profit_target=3_000.0,
        max_loss_limit=2_000.0,
        drawdown_type="EOD_TRAILING",
        locks_at_start_balance=True,
        consistency_cap_pct=1.00,   # No evaluation consistency rule
        daily_loss_limit=500.0,
        monthly_fee_usd=139.0,
    ),
    "Apex_50K_Intraday": PropFirmPlan(
        plan_id="Apex_50K_Intraday",
        firm_name="Apex $50K Intraday Trailing",
        account_size=50_000.0,
        profit_target=3_000.0,
        max_loss_limit=2_500.0,
        drawdown_type="INTRADAY_TRAILING",
        locks_at_start_balance=True,
        consistency_cap_pct=1.00,   # No eval consistency, 30% on PA payout
        daily_loss_limit=500.0,
        monthly_fee_usd=167.0,
    ),
}


@dataclass(frozen=True)
class LucidDailyTierSpec:
    tier_name: str              # "50K", "100K", "150K"
    account_size: float
    profit_target: float        # $3,000 / $6,000 / $9,000
    max_loss_limit: float       # $2,000 / $3,000 / $4,500
    soft_dll_usd: float         # LucidDaily Soft DLL: $1,200 / $1,800 / $2,700 (pauses session, not breach)
    personal_dll_usd: float     # Desk safety stop (~18% of MLL)
    consistency_cap_pct: float  # 0.50 (50% Best Day / Total Profit on Eval; 0% on Funded!)
    lock_offset_usd: float      # Trailing floor locks at Starting Balance + $100
    max_micros: int             # 40 / 60 / 100 Micros (4 / 6 / 10 Minis)
    eval_fee_onetime_usd: float # One-time fee, $0 activation fee (Dec 2026 verified)
    payout_buffer_usd: float    # Profit above start needed before daily payout ($2,100 / $3,100 / $4,600)
    risk_budget_per_trade: float  # 8.0% of each tier's real MLL ($160 / $240 / $360)
    max_risk_cap_per_trade: float # 13.0% of MLL cap for wide-ATR bars ($260 / $390 / $585)


# Official Lucid Trading — LucidDaily Rules (Verified Dec 2026)
# Notice the structural asymmetry:
#   50K  -> Target/MLL = $3,000 / $2,000 = 1.50x
#   100K -> Target/MLL = $6,000 / $3,000 = 2.00x (33.3% harder hurdle!)
#   150K -> Target/MLL = $9,000 / $4,500 = 2.00x (33.3% harder hurdle, but best micro granularity!)
LUCID_DAILY_TIERS: Dict[str, LucidDailyTierSpec] = {
    "50K": LucidDailyTierSpec(
        tier_name="50K",
        account_size=50_000.0,
        profit_target=3_000.0,
        max_loss_limit=2_000.0,
        soft_dll_usd=1_200.0,
        personal_dll_usd=360.0,
        consistency_cap_pct=0.50,
        lock_offset_usd=100.0,
        max_micros=40,
        eval_fee_onetime_usd=99.71,
        payout_buffer_usd=2_100.0,
        risk_budget_per_trade=160.0,
        max_risk_cap_per_trade=260.0,
    ),
    "100K": LucidDailyTierSpec(
        tier_name="100K",
        account_size=100_000.0,
        profit_target=6_000.0,
        max_loss_limit=3_000.0,
        soft_dll_usd=1_800.0,
        personal_dll_usd=540.0,
        consistency_cap_pct=0.50,
        lock_offset_usd=100.0,
        max_micros=60,
        eval_fee_onetime_usd=162.74,
        payout_buffer_usd=3_100.0,
        risk_budget_per_trade=240.0,
        max_risk_cap_per_trade=390.0,
    ),
    "150K": LucidDailyTierSpec(
        tier_name="150K",
        account_size=150_000.0,
        profit_target=9_000.0,
        max_loss_limit=4_500.0,
        soft_dll_usd=2_700.0,
        personal_dll_usd=810.0,
        consistency_cap_pct=0.50,
        lock_offset_usd=100.0,
        max_micros=100,
        eval_fee_onetime_usd=235.87,
        payout_buffer_usd=4_600.0,
        risk_budget_per_trade=360.0,
        max_risk_cap_per_trade=585.0,
    ),
}

