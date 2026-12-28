"""
Fetch 12 Full Months (2026-01-02 to 2026-12-24) of Real 1-Minute Nasdaq-100 (`USATECHIDXUSD`)
Intraday Bars from Dukascopy Public Historical Datafeed (`Connection: close`, 12 parallel workers).

Produces:
- `data/raw/MNQ_12M_1m_dukascopy.csv.gz` (~250,000+ real 1-minute Nasdaq-100 bars)
- `data/raw/MNQ_12M_5m_dukascopy.csv.gz` (~50,000+ real 5-minute Nasdaq-100 bars)
- Cross-validates 5-minute return correlation against real CME `NQ=F` (`MNQ_5m_60d.csv.gz`).
"""

import concurrent.futures
import lzma
import struct
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
POINT_DIVISOR = 1000.0


def _fetch_single_day(d: date, max_retries: int = 3) -> Tuple[date, Optional[List[Tuple]], str]:
    url = (
        f"http://datafeed.dukascopy.com/datafeed/USATECHIDXUSD/"
        f"{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5"
    )
    base_epoch = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                    "Accept": "*/*",
                    "Connection": "close",
                },
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read()
            if not raw:
                return d, [], "EMPTY"
            dec = lzma.decompress(raw)
            n = len(dec) // 24
            if n == 0:
                return d, [], "EMPTY"

            rows = []
            for i in range(n):
                sec_off, o_i, c_i, l_i, h_i, vol = struct.unpack_from(">IIIIIf", dec, i * 24)
                if vol <= 0:
                    continue
                o = round(o_i / POINT_DIVISOR, 2)
                c = round(c_i / POINT_DIVISOR, 2)
                lo = round(l_i / POINT_DIVISOR, 2)
                hi = round(h_i / POINT_DIVISOR, 2)
                if hi < lo or o <= 0 or c <= 0:
                    continue
                rows.append((base_epoch + sec_off, o, hi, lo, c, round(float(vol) * 100_000.0, 2)))
            return d, rows, "OK"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return d, [], "404"
            time.sleep(0.3 * attempt)
        except Exception:
            time.sleep(0.3 * attempt)

    return d, None, "FAILED"


def fetch_nasdaq_12m(start_date: date = date(2026, 1, 2), end_date: date = date(2026, 12, 24)) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    days: List[date] = []
    cur = start_date
    while cur <= end_date:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    print(f"Fetching {len(days)} weekdays of 1-minute Nasdaq-100 ({start_date} -> {end_date})...", flush=True)
    t0 = time.time()

    all_rows: List[Tuple] = []
    ok_days = 0
    empty_days = 0
    failed_days: List[date] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_fetch_single_day, d): d for d in days}
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            d, rows, status = fut.result()
            done_cnt += 1
            if status == "OK" and rows:
                all_rows.extend(rows)
                ok_days += 1
            elif status in ("EMPTY", "404"):
                empty_days += 1
            else:
                failed_days.append(d)
            if done_cnt % 25 == 0 or done_cnt == len(days):
                print(
                    f"  [{time.time()-t0:4.1f}s] {done_cnt}/{len(days)} days | OK={ok_days} | Empty/Hol={empty_days} | Retry={len(failed_days)}",
                    flush=True,
                )

    if failed_days:
        print(f"  Retry pass on {len(failed_days)} days...", flush=True)
        still_failed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for d, rows, status in ex.map(lambda dt: _fetch_single_day(dt, max_retries=4), failed_days):
                if status == "OK" and rows:
                    all_rows.extend(rows)
                    ok_days += 1
                elif status in ("EMPTY", "404"):
                    empty_days += 1
                else:
                    still_failed += 1
        print(f"  After retry pass: OK={ok_days}, StillFailed={still_failed}", flush=True)

    if not all_rows:
        raise RuntimeError("No 1-minute Nasdaq-100 rows downloaded!")

    df = pd.DataFrame(all_rows, columns=["epoch_s", "open", "high", "low", "close", "volume"])
    df = df.sort_values("epoch_s").drop_duplicates("epoch_s").reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["epoch_s"], unit="s", utc=True)
    df["timestamp_ny"] = df["timestamp_utc"].dt.tz_convert("America/New_York")
    df = df[["timestamp_utc", "timestamp_ny", "open", "high", "low", "close", "volume"]]

    out_1m = RAW_DIR / "MNQ_12M_1m_dukascopy.csv.gz"
    df.to_csv(out_1m, index=False, compression="gzip")

    df_tmp = df.copy()
    df_tmp["bucket_5m"] = df_tmp["timestamp_utc"].dt.floor("5min")
    df_5m = (
        df_tmp.groupby("bucket_5m", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
        .rename(columns={"bucket_5m": "timestamp_utc"})
    )
    df_5m["timestamp_ny"] = df_5m["timestamp_utc"].dt.tz_convert("America/New_York")
    df_5m = df_5m[["timestamp_utc", "timestamp_ny", "open", "high", "low", "close", "volume"]]

    out_5m = RAW_DIR / "MNQ_12M_5m_dukascopy.csv.gz"
    df_5m.to_csv(out_5m, index=False, compression="gzip")

    print(
        f"\n[SAVED] 1m: {len(df):,} bars | 5m: {len(df_5m):,} bars | "
        f"Range: {df['timestamp_ny'].min()} -> {df['timestamp_ny'].max()} | "
        f"Active days: {df['timestamp_ny'].dt.strftime('%Y-%m-%d').nunique()}",
        flush=True,
    )

    cme_path = RAW_DIR / "MNQ_5m_60d.csv.gz"
    if cme_path.exists():
        cme = pd.read_csv(cme_path)
        cme["timestamp_utc"] = pd.to_datetime(cme["timestamp_utc"], utc=True)
        merged = pd.merge(
            df_5m[["timestamp_utc", "close"]],
            cme[["timestamp_utc", "close"]],
            on="timestamp_utc",
            suffixes=("_duka", "_cme"),
        )
        if len(merged) > 100:
            r_duka = np.log(merged["close_duka"]).diff().dropna()
            r_cme = np.log(merged["close_cme"]).diff().dropna()
            common = r_duka.index.intersection(r_cme.index)
            corr = float(np.corrcoef(r_duka.loc[common], r_cme.loc[common])[0, 1])
            print(f"[VALIDATION] Overlapping 5m bars vs CME NQ=F: {len(merged):,} | Return Pearson r = {corr:.5f}", flush=True)

    return df_5m


if __name__ == "__main__":
    fetch_nasdaq_12m()
