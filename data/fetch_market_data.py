"""
Real Futures Market Data Pipeline & L1 Order Flow Calibration Dataset Fetcher.

Fetches and caches:
1. CME Futures Intraday 2-minute bars (60 calendar days) + 1-minute bars (28 days)
   for ES=F (MES), NQ=F (MNQ), GC=F (MGC), CL=F (MCL) from Yahoo Finance Chart v8 API.
2. 6 Months (2026-06 to 2026-11) of True Exchange-Recorded Taker Buy/Sell Order Flow
   5-minute USD-M Perpetual Futures bars (BTCUSDT) + 1-minute sub-bars (2026-11)
   from Binance Vision Public Archive for L1 Taker Delta calibration & long-horizon validation.
"""

import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import List

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.instruments import CME_MICRO_SPECS

RAW_DIR = ROOT_DIR / "data" / "raw"


def fetch_yahoo_intraday(ticker: str, interval: str = "2m", range_str: str = "60d") -> pd.DataFrame:
    """Fetch intraday OHLCV bars for a CME Futures ticker via Yahoo Finance v8 API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval={interval}&range={range_str}&includePrePost=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    df = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(timestamps, unit="s", utc=True),
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote["volume"],
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    df["volume"] = df["volume"].fillna(0.0).astype(float)
    df = df[df["volume"] > 0].sort_values("timestamp_utc").drop_duplicates("timestamp_utc").reset_index(drop=True)
    df["timestamp_ny"] = df["timestamp_utc"].dt.tz_convert("America/New_York")
    return df


def fetch_yahoo_1m_28d(ticker: str) -> pd.DataFrame:
    """Fetch ~28 days of 1-minute CME Futures bars in four 7-day windows."""
    now = int(time.time())
    chunks: List[pd.DataFrame] = []
    for week in range(4, 0, -1):
        p1 = now - week * 7 * 86400
        p2 = now - (week - 1) * 7 * 86400
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1m&period1={p1}&period2={p2}&includePrePost=true"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload["chart"]["result"][0]
            ts = res.get("timestamp", [])
            if not ts:
                continue
            q = res["indicators"]["quote"][0]
            sub = pd.DataFrame(
                {
                    "timestamp_utc": pd.to_datetime(ts, unit="s", utc=True),
                    "open": q["open"],
                    "high": q["high"],
                    "low": q["low"],
                    "close": q["close"],
                    "volume": q["volume"],
                }
            )
            chunks.append(sub)
        except Exception as exc:
            print(f"[WARN] 1m chunk week={week} for {ticker}: {exc}")
        time.sleep(0.25)

    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    df["volume"] = df["volume"].fillna(0.0).astype(float)
    df = df[df["volume"] > 0].sort_values("timestamp_utc").drop_duplicates("timestamp_utc").reset_index(drop=True)
    df["timestamp_ny"] = df["timestamp_utc"].dt.tz_convert("America/New_York")
    return df


def fetch_binance_futures_monthly(symbol: str, interval: str, months: List[str]) -> pd.DataFrame:
    """
    Download official Binance USD-M Futures monthly kline archives containing
    exact exchange-matched Taker Buy Volume, Taker Sell Volume, and Trade Count.
    """
    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trade_count",
        "taker_buy_volume",
        "taker_buy_quote_volume",
        "ignore",
    ]
    frames: List[pd.DataFrame] = []
    for ym in months:
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zbytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as f:
                first_line = f.readline().decode("utf-8")
                f.seek(0)
                has_header = "open_time" in first_line or "open" in first_line.lower()
                df_m = pd.read_csv(f, names=None if has_header else cols)
                if has_header:
                    df_m.columns = cols
                frames.append(df_m)

    df = pd.concat(frames, ignore_index=True)
    for c in ["open", "high", "low", "close", "volume", "taker_buy_volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["trade_count"] = pd.to_numeric(df["trade_count"], errors="coerce").fillna(0).astype(int)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time", "open", "high", "low", "close", "volume"]).copy()

    # Handle ms timestamps cleanly
    df["timestamp_utc"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df["taker_sell_volume"] = (df["volume"] - df["taker_buy_volume"]).clip(lower=0.0)
    df["true_delta"] = df["taker_buy_volume"] - df["taker_sell_volume"]
    df = df.sort_values("timestamp_utc").drop_duplicates("timestamp_utc").reset_index(drop=True)
    df["timestamp_ny"] = df["timestamp_utc"].dt.tz_convert("America/New_York")
    return df[
        [
            "timestamp_utc",
            "timestamp_ny",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "taker_buy_volume",
            "taker_sell_volume",
            "true_delta",
            "trade_count",
        ]
    ]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Fetching Real CME Futures Intraday Datasets (5m 60d + 2m + 1m) ===")
    for sym, spec in CME_MICRO_SPECS.items():
        df_5m = fetch_yahoo_intraday(spec.yahoo_ticker, interval="5m", range_str="60d")
        out_5m = RAW_DIR / f"{sym}_5m_60d.csv.gz"
        df_5m.to_csv(out_5m, index=False, compression="gzip")
        print(
            f"  [OK] {sym} ({spec.yahoo_ticker}) 5m: {len(df_5m):,} bars | "
            f"{df_5m['timestamp_ny'].min()} -> {df_5m['timestamp_ny'].max()}"
        )

        df_2m = fetch_yahoo_intraday(spec.yahoo_ticker, interval="2m", range_str="60d")
        out_2m = RAW_DIR / f"{sym}_2m_60d.csv.gz"
        df_2m.to_csv(out_2m, index=False, compression="gzip")
        print(
            f"  [OK] {sym} ({spec.yahoo_ticker}) 2m: {len(df_2m):,} bars | "
            f"{df_2m['timestamp_ny'].min()} -> {df_2m['timestamp_ny'].max()}"
        )

        df_1m = fetch_yahoo_1m_28d(spec.yahoo_ticker)
        if not df_1m.empty:
            out_1m = RAW_DIR / f"{sym}_1m_28d.csv.gz"
            df_1m.to_csv(out_1m, index=False, compression="gzip")
            print(
                f"  [OK] {sym} ({spec.yahoo_ticker}) 1m: {len(df_1m):,} bars | "
                f"{df_1m['timestamp_ny'].min()} -> {df_1m['timestamp_ny'].max()}"
            )

    print("\n=== Fetching True Exchange L1 Taker-Delta 1m Calibration Archive (87,840 Bars) ===")
    df_btc_1m = fetch_binance_futures_monthly("BTCUSDT", "1m", ["2026-10", "2026-11"])
    df_btc_1m.to_csv(RAW_DIR / "BTCUSDT_PERP_1m_2m_calib_true_l1.csv.gz", index=False, compression="gzip")
    print(
        f"  [OK] BTCUSDT_PERP 1m True-L1-Delta Calibration Set: {len(df_btc_1m):,} bars"
    )


if __name__ == "__main__":
    main()
