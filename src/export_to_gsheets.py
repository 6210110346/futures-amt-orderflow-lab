"""
Export LucidDaily 50K/100K/150K Study & Expanded 410-Trade CME Backtest Journal to Google Sheets.

Uses `gsheets` CLI with batched requests (`raw-batch` + `batch`) to minimize API calls,
populate dynamic Google Sheets formulas (`COUNTIFS`, `SUMIF`, `AVERAGEIF`), apply
institutional dark-header formatting and conditional rules, and maintain an embedded column chart
idempotently across re-runs.

Usage:
    python3 src/export_to_gsheets.py --spreadsheet-id <SPREADSHEET_ID>
"""

import argparse
import csv
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TRADES_TAB_NAME = "CME_Trades_400Plus"


def col_letter(idx_zero: int) -> str:
    """Convert 0-based column index to A1 column letter."""
    res = ""
    n = idx_zero + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        res = chr(65 + rem) + res
    return res


def rgb(hex_color: str) -> Dict[str, float]:
    """Convert #RRGGBB hex string to Google Sheets Color dict (0..1 floats)."""
    h = hex_color.lstrip("#")
    return {
        "red": int(h[0:2], 16) / 255.0,
        "green": int(h[2:4], 16) / 255.0,
        "blue": int(h[4:6], 16) / 255.0,
    }


def run_gsheets(args: List[str], max_retries: int = 5) -> str:
    """Run a `gsheets` CLI command with automatic backoff on HTTP 429 quota limits."""
    cmd = ["gsheets"] + args
    for attempt in range(1, max_retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return proc.stdout
        err = (proc.stderr or "") + (proc.stdout or "")
        if "429" in err or "RATE_LIMIT_EXCEEDED" in err or "rateLimitExceeded" in err:
            wait_s = min(65, 15 * attempt)
            print(f"  [retry {attempt}/{max_retries}] Sheets API 429 rate limit; waiting {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"gsheets command failed ({' '.join(cmd)}):\n{err}")
    raise RuntimeError(f"gsheets command exceeded {max_retries} retries due to rate limits: {' '.join(cmd)}")


def load_csv_typed(path: Path) -> List[List[Any]]:
    """Read a CSV file, converting numeric fields to int/float so Sheets treats them as numbers."""
    rows: List[List[Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows.append(header)
        for raw in reader:
            typed_row: List[Any] = []
            for val in raw:
                if val == "":
                    typed_row.append("")
                elif val in ("True", "False"):
                    typed_row.append(val == "True")
                else:
                    try:
                        if "." in val:
                            typed_row.append(float(val))
                        else:
                            typed_row.append(int(val))
                    except ValueError:
                        typed_row.append(val)
            rows.append(typed_row)
    return rows


def build_summary_sheet_rows(
    summary: Dict[str, Any],
    trades_header: List[str],
    trades_data: List[List[Any]],
) -> tuple[List[List[Any]], List[str], int]:
    """Construct the LucidDaily_Summary dashboard rows with live cross-sheet formulas."""
    rules = summary["lucid_daily_verified_rules_dec2026"]
    micro = summary["per_tier_real_micro_backtest_stats"]
    hr_eod = summary["highres_orderflow_study"]["EOD_TRAILING"]
    hr_intra = summary["highres_orderflow_study"]["INTRADAY_TRAILING"]
    full_eod = summary["full_60d_stress_test_study"]["EOD_TRAILING"]

    sym_idx = trades_header.index("symbol")
    net_idx = trades_header.index("net_pnl_usd")
    sym_col = col_letter(sym_idx)
    gross_col = col_letter(trades_header.index("gross_pnl_usd"))
    fees_col = col_letter(trades_header.index("fees_usd"))
    net_col = col_letter(net_idx)
    rmult_col = col_letter(trades_header.index("r_multiple"))
    n_trades = len(trades_data)
    last_t_row = n_trades + 1

    # Order symbols by total net PnL descending so top performers sit at top of Section 3
    pnl_by_sym: Dict[str, float] = {}
    for row in trades_data:
        s = str(row[sym_idx])
        pnl_by_sym[s] = pnl_by_sym.get(s, 0.0) + float(row[net_idx])
    symbols_ordered = sorted(pnl_by_sym.keys(), key=lambda k: pnl_by_sym[k], reverse=True)

    rows: List[List[Any]] = []
    # Row 1 (idx 0): Title Banner
    rows.append([
        f"FUTURES AMT & ORDER FLOW LAB — LUCIDDAILY 50K / 100K / 150K & {n_trades}-TRADE CME JOURNAL (9 MARKETS)"
    ] + [""] * 13)
    # Row 2 (idx 1): Subtitle
    rows.append([
        f"Zero-Lookahead CME Futures ({', '.join(symbols_ordered)}) | Paired 20-Account Cohort (120 Accounts) + 10,000-Path MC | Live Cross-Sheet Formulas"
    ] + [""] * 13)
    # Row 3 (idx 2): Spacer
    rows.append([""] * 14)

    # Row 4 (idx 3): Section 1 Banner
    rows.append(["1. LUCIDDAILY 50K vs 100K vs 150K — OFFICIAL RULES & HIGH-RES ORDER FLOW COMPARISON (EOD EVAL MODE)"] + [""] * 13)
    # Row 5 (idx 4): Table 1 Header
    rows.append([
        "Tier",
        "Account Size ($)",
        "Profit Target ($)",
        "Max Loss Limit ($)",
        "Target / MLL",
        "One-Time Fee ($)",
        "Soft DLL ($)",
        "50/50 Scale-Out %",
        "20-Acct EOD Passed",
        "20-Acct EOD Pass %",
        "10k MC Pass % (EOD)",
        "Expected Cost / Pass ($)",
        "Expected Cost / $1K MLL ($)",
        "End-to-End Eval->Payout %",
    ])
    # Rows 6..8 (idx 5..7)
    for idx, t in enumerate(["50K", "100K", "150K"]):
        r_num = 6 + idx
        r = rules[t]
        m = micro[t]
        mc = hr_eod[t]["monte_carlo_10k"]
        rows.append([
            t,
            r["account_size"],
            r["profit_target"],
            r["max_loss_limit"],
            f"=C{r_num}/D{r_num}",
            r["eval_fee_onetime_usd"],
            r["soft_dll_usd"],
            m["pct_trades_with_50_50_scaleout"] / 100.0,
            f'=COUNTIFS(LucidDaily_20Accts_EOD!$C$2:$C$61, A{r_num}, LucidDaily_20Accts_EOD!$F$2:$F$61, "PASSED")',
            f"=I{r_num}/COUNTIF(LucidDaily_20Accts_EOD!$C$2:$C$61, A{r_num})",
            mc["eval_pass_rate_pct"] / 100.0,
            f"=F{r_num}/K{r_num}",
            f"=L{r_num}/(D{r_num}/1000)",
            mc["end_to_end_eval_to_payout_prob_pct"] / 100.0,
        ])

    # Row 9 (idx 8): Spacer
    rows.append([""] * 14)

    # Row 10 (idx 9): Section 2 Banner
    rows.append(["2. DRAWDOWN MODE & REGIME SENSITIVITY (EOD vs INTRADAY EVAL + FULL 60D ALL-REGIME STRESS TEST)"] + [""] * 13)
    # Row 11 (idx 10): Table 2 Header
    rows.append([
        "Tier",
        "EOD 20-Acct Pass %",
        "Intraday 20-Acct Pass %",
        "High-Res EOD 10k MC %",
        "High-Res Intra 10k MC %",
        "EOD Edge vs Intra",
        "Funded 1st Payout %",
        "Funded Med. Days",
        "Full 60d EOD MC %",
        "Full 60d Cost/$1K MLL ($)",
        "Avg Micros (All)",
        "Avg Micros (MNQ)",
        "High-Res Sharpe",
        "Strategic Verdict",
    ])
    verdicts = {
        "50K": "WINNER: Build 5x50K Core First",
        "100K": "SKIP: 2.0x Dead Zone (Worst $/MLL)",
        "150K": "SCALE UP: Upgrade Only After 5x50K",
    }
    # Rows 12..14 (idx 11..13)
    for idx, t in enumerate(["50K", "100K", "150K"]):
        r_num = 12 + idx
        mc_e = hr_eod[t]["monte_carlo_10k"]
        mc_i = hr_intra[t]["monte_carlo_10k"]
        mc_f = full_eod[t]["monte_carlo_10k"]
        m = micro[t]
        rows.append([
            t,
            f'=COUNTIFS(LucidDaily_20Accts_EOD!$C$2:$C$61, A{r_num}, LucidDaily_20Accts_EOD!$F$2:$F$61, "PASSED")/20',
            f'=COUNTIFS(LucidDaily_20Accts_Intraday!$C$2:$C$61, A{r_num}, LucidDaily_20Accts_Intraday!$F$2:$F$61, "PASSED")/20',
            mc_e["eval_pass_rate_pct"] / 100.0,
            mc_i["eval_pass_rate_pct"] / 100.0,
            f"=D{r_num}-E{r_num}",
            mc_e["funded_stage_first_payout_prob_pct"] / 100.0,
            mc_e["funded_median_days_to_first_payout"],
            mc_f["eval_pass_rate_pct"] / 100.0,
            mc_f["expected_cost_per_1k_funded_mll_usd"],
            m["avg_micros_all"],
            m["avg_micros_mnq"],
            m["highres_sharpe"],
            verdicts[t],
        ])

    # Row 15 (idx 14): Spacer
    rows.append([""] * 14)

    # Row 16 (idx 15): Section 3 Banner
    rows.append([
        f"3. LIVE {n_trades}-TRADE CME FUTURES BACKTEST JOURNAL KPIs ({len(symbols_ordered)} MARKETS — DYNAMICALLY COMPUTED FROM {TRADES_TAB_NAME})"
    ] + [""] * 13)
    # Row 17 (idx 16): Table 3 Header
    rows.append([
        "Instrument / Scope",
        "Trades",
        "Wins",
        "Win Rate %",
        "Gross PnL ($)",
        "Fees ($)",
        "Net PnL ($)",
        "Profit Factor",
        "Avg R-Multiple",
        "Avg Net / Trade ($)",
        "",
        "",
        "",
        "",
    ])
    # Row 18 (idx 17): ALL CME
    sym_rng = f"{TRADES_TAB_NAME}!${sym_col}$2:${sym_col}${last_t_row}"
    gross_rng = f"{TRADES_TAB_NAME}!${gross_col}$2:${gross_col}${last_t_row}"
    fees_rng = f"{TRADES_TAB_NAME}!${fees_col}$2:${fees_col}${last_t_row}"
    net_rng = f"{TRADES_TAB_NAME}!${net_col}$2:${net_col}${last_t_row}"
    rmult_rng = f"{TRADES_TAB_NAME}!${rmult_col}$2:${rmult_col}${last_t_row}"

    rows.append([
        f"ALL CME ({len(symbols_ordered)} MARKETS)",
        f"=COUNTA({sym_rng})",
        f'=COUNTIF({net_rng}, ">0")',
        "=C18/B18",
        f"=SUM({gross_rng})",
        f"=SUM({fees_rng})",
        f"=SUM({net_rng})",
        f'=SUMIF({net_rng}, ">0")/ABS(SUMIF({net_rng}, "<0"))',
        f"=AVERAGE({rmult_rng})",
        "=G18/B18",
        "",
        "",
        "",
        "",
    ])
    # Rows 19..18+len(symbols)
    for idx, sym in enumerate(symbols_ordered):
        r_num = 19 + idx
        rows.append([
            sym,
            f"=COUNTIF({sym_rng}, A{r_num})",
            f'=COUNTIFS({sym_rng}, A{r_num}, {net_rng}, ">0")',
            f"=C{r_num}/B{r_num}",
            f"=SUMIF({sym_rng}, A{r_num}, {gross_rng})",
            f"=SUMIF({sym_rng}, A{r_num}, {fees_rng})",
            f"=SUMIF({sym_rng}, A{r_num}, {net_rng})",
            f'=SUMIFS({net_rng}, {sym_rng}, A{r_num}, {net_rng}, ">0")/ABS(SUMIFS({net_rng}, {sym_rng}, A{r_num}, {net_rng}, "<0"))',
            f"=AVERAGEIF({sym_rng}, A{r_num}, {rmult_rng})",
            f"=G{r_num}/B{r_num}",
            "",
            "",
            "",
            "",
        ])

    # Spacer
    rows.append([""] * 14)

    # Section 4: Chart Data Helper Table (0-based row index = sec4_banner_idx)
    sec4_banner_idx = len(rows)
    rows.append(["4. CHART SERIES — LUCIDDAILY PASS & PAYOUT PROBABILITIES (HIGH-RES 1M/2M ORDER FLOW)"] + [""] * 13)
    rows.append([
        "Account Tier",
        "EOD Eval Pass % (10k MC)",
        "Intraday Eval Pass % (10k MC)",
        "End-to-End Eval->Payout %",
    ] + [""] * 10)
    for idx, t in enumerate(["50K", "100K", "150K"]):
        r1 = 6 + idx
        r2 = 12 + idx
        rows.append([
            t,
            f"=D{r2}",
            f"=E{r2}",
            f"=N{r1}",
        ] + [""] * 10)

    return rows, symbols_ordered, sec4_banner_idx


def cell_format_req(
    sheet_id: int,
    start_row: int,
    end_row: int,
    start_col: int,
    end_col: int,
    bg_hex: str | None = None,
    fg_hex: str | None = None,
    bold: bool | None = None,
    font_size: int | None = None,
    h_align: str | None = None,
    num_type: str | None = None,
    num_pattern: str | None = None,
    wrap: bool | None = None,
) -> Dict[str, Any]:
    """Create a Google Sheets repeatCell request."""
    user_fmt: Dict[str, Any] = {}
    fields: List[str] = []

    if bg_hex is not None:
        user_fmt["backgroundColor"] = rgb(bg_hex)
        fields.append("userEnteredFormat.backgroundColor")

    text_fmt: Dict[str, Any] = {}
    if fg_hex is not None:
        text_fmt["foregroundColor"] = rgb(fg_hex)
        fields.append("userEnteredFormat.textFormat.foregroundColor")
    if bold is not None:
        text_fmt["bold"] = bold
        fields.append("userEnteredFormat.textFormat.bold")
    if font_size is not None:
        text_fmt["fontSize"] = font_size
        fields.append("userEnteredFormat.textFormat.fontSize")
    if text_fmt:
        user_fmt["textFormat"] = text_fmt

    if h_align is not None:
        user_fmt["horizontalAlignment"] = h_align
        fields.append("userEnteredFormat.horizontalAlignment")

    if num_type is not None and num_pattern is not None:
        user_fmt["numberFormat"] = {"type": num_type, "pattern": num_pattern}
        fields.append("userEnteredFormat.numberFormat")

    if wrap is not None:
        user_fmt["wrapStrategy"] = "WRAP" if wrap else "OVERFLOW_CELL"
        fields.append("userEnteredFormat.wrapStrategy")

    return {
        "repeatCell": {
            "range": {
                "sheetId": sheet_id,
                "startRowIndex": start_row,
                "endRowIndex": end_row,
                "startColumnIndex": start_col,
                "endColumnIndex": end_col,
            },
            "cell": {"userEnteredFormat": user_fmt},
            "fields": ",".join(fields),
        }
    }


def borders_req(
    sheet_id: int,
    start_row: int,
    end_row: int,
    start_col: int,
    end_col: int,
    color_hex: str = "#CBD5E1",
) -> Dict[str, Any]:
    border = {"style": "SOLID", "width": 1, "color": rgb(color_hex)}
    return {
        "updateBorders": {
            "range": {
                "sheetId": sheet_id,
                "startRowIndex": start_row,
                "endRowIndex": end_row,
                "startColumnIndex": start_col,
                "endColumnIndex": end_col,
            },
            "top": border,
            "bottom": border,
            "left": border,
            "right": border,
            "innerHorizontal": border,
            "innerVertical": border,
        }
    }


def cond_text_rule(
    sheet_id: int,
    start_row: int,
    end_row: int,
    start_col: int,
    end_col: int,
    match_text: str,
    bg_hex: str,
    fg_hex: str,
) -> Dict[str, Any]:
    return {
        "addConditionalFormatRule": {
            "rule": {
                "ranges": [{
                    "sheetId": sheet_id,
                    "startRowIndex": start_row,
                    "endRowIndex": end_row,
                    "startColumnIndex": start_col,
                    "endColumnIndex": end_col,
                }],
                "booleanRule": {
                    "condition": {
                        "type": "TEXT_EQ",
                        "values": [{"userEnteredValue": match_text}],
                    },
                    "format": {
                        "backgroundColor": rgb(bg_hex),
                        "textFormat": {"foregroundColor": rgb(fg_hex), "bold": True},
                    },
                },
            },
            "index": 0,
        }
    }


def cond_num_rule(
    sheet_id: int,
    start_row: int,
    end_row: int,
    start_col: int,
    end_col: int,
    cond_type: str,
    val: str,
    bg_hex: str,
    fg_hex: str,
) -> Dict[str, Any]:
    return {
        "addConditionalFormatRule": {
            "rule": {
                "ranges": [{
                    "sheetId": sheet_id,
                    "startRowIndex": start_row,
                    "endRowIndex": end_row,
                    "startColumnIndex": start_col,
                    "endColumnIndex": end_col,
                }],
                "booleanRule": {
                    "condition": {
                        "type": cond_type,
                        "values": [{"userEnteredValue": val}],
                    },
                    "format": {
                        "backgroundColor": rgb(bg_hex),
                        "textFormat": {"foregroundColor": rgb(fg_hex), "bold": True},
                    },
                },
            },
            "index": 0,
        }
    }


def export_workbook(spreadsheet_id: str) -> None:
    # 1. Load local research artifacts
    with open(RESULTS_DIR / "lucid_daily_study_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    eod_rows = load_csv_typed(RESULTS_DIR / "lucid_daily_20_accounts_eod.csv")
    intra_rows = load_csv_typed(RESULTS_DIR / "lucid_daily_20_accounts_intraday.csv")
    trades_rows = load_csv_typed(RESULTS_DIR / "trades_cme_backtest.csv")

    summary_rows, symbols_ordered, sec4_banner_idx = build_summary_sheet_rows(
        summary, trades_rows[0], trades_rows[1:]
    )
    sec3_end_row = 18 + len(symbols_ordered)  # exclusive 0-based end index
    chart_hdr_idx = sec4_banner_idx + 1
    chart_end_idx = chart_hdr_idx + 4  # header + 3 tiers
    chart_anchor_idx = chart_end_idx + 1

    # 2. Discover current tabs & existing charts via readonly info
    print("[1/4] Inspecting existing spreadsheet tabs & charts...", flush=True)
    info_raw = run_gsheets(["readonly", "info", spreadsheet_id, "--json"])
    info_doc = json.loads(info_raw)
    existing_sheets = info_doc.get("sheets", [])
    if not existing_sheets:
        existing_raw = run_gsheets(["readonly", "list-sheets", spreadsheet_id, "--json"])
        existing_sheets = json.loads(existing_raw)
        if isinstance(existing_sheets, dict) and "sheets" in existing_sheets:
            existing_sheets = existing_sheets["sheets"]

    by_title: Dict[str, int] = {}
    existing_chart_ids: List[int] = []
    first_sheet_id = 0
    for idx, sh in enumerate(existing_sheets):
        props = sh.get("properties", sh)
        sid = props.get("sheetId", props.get("id", 0))
        title = props.get("title", props.get("name", ""))
        if idx == 0:
            first_sheet_id = sid
        by_title[title] = sid
        for ch in sh.get("charts", []):
            cid = ch.get("chartId")
            if cid is not None:
                existing_chart_ids.append(cid)

    summary_sid = by_title.get("LucidDaily_Summary", first_sheet_id)
    eod_sid = by_title.get("LucidDaily_20Accts_EOD", 101)
    intra_sid = by_title.get("LucidDaily_20Accts_Intraday", 102)
    trades_sid = by_title.get(TRADES_TAB_NAME, by_title.get("CME_Trades_165", 103))

    struct_reqs: List[Dict[str, Any]] = []
    struct_reqs.append({
        "updateSheetProperties": {
            "properties": {
                "sheetId": summary_sid,
                "title": "LucidDaily_Summary",
                "gridProperties": {"rowCount": max(65, chart_anchor_idx + 25), "columnCount": 16, "frozenRowCount": 2},
                "tabColor": rgb("#0EA5E9"),
            },
            "fields": "title,gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount,tabColor",
        }
    })
    # Unmerge any stale merges on Summary before rewriting
    struct_reqs.append({
        "unmergeCells": {
            "range": {
                "sheetId": summary_sid,
                "startRowIndex": 0,
                "endRowIndex": 45,
                "startColumnIndex": 0,
                "endColumnIndex": 15,
            }
        }
    })

    for title, old_alias, sid, nrows, ncols, color_hex in [
        ("LucidDaily_20Accts_EOD", None, eod_sid, max(80, len(eod_rows) + 10), len(eod_rows[0]) + 2, "#10B981"),
        ("LucidDaily_20Accts_Intraday", None, intra_sid, max(80, len(intra_rows) + 10), len(intra_rows[0]) + 2, "#F59E0B"),
        (TRADES_TAB_NAME, "CME_Trades_165", trades_sid, max(500, len(trades_rows) + 25), len(trades_rows[0]) + 2, "#6366F1"),
    ]:
        exists = title in by_title or (old_alias is not None and old_alias in by_title)
        if not exists:
            struct_reqs.append({
                "addSheet": {
                    "properties": {
                        "sheetId": sid,
                        "title": title,
                        "gridProperties": {"rowCount": nrows, "columnCount": ncols, "frozenRowCount": 1},
                        "tabColor": rgb(color_hex),
                    }
                }
            })
        else:
            struct_reqs.append({
                "updateSheetProperties": {
                    "properties": {
                        "sheetId": sid,
                        "title": title,
                        "gridProperties": {"rowCount": nrows, "columnCount": ncols, "frozenRowCount": 1},
                        "tabColor": rgb(color_hex),
                    },
                    "fields": "title,gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount,tabColor",
                }
            })

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        print("[2/4] Configuring 4 workbook tabs via single raw-batch...", flush=True)
        struct_file = tmp / "struct.json"
        struct_file.write_text(json.dumps({"requests": struct_reqs}), encoding="utf-8")
        run_gsheets(["mutate", "raw-batch", spreadsheet_id, "-f", str(struct_file)])

        print(f"[3/4] Writing all data ({len(trades_rows)-1} CME trades + 120 Lucid accounts) & live formulas...", flush=True)
        batch_ops = [
            {"op": "write", "range": "LucidDaily_Summary!A1", "data": summary_rows},
            {"op": "write", "range": "LucidDaily_20Accts_EOD!A1", "data": eod_rows},
            {"op": "write", "range": "LucidDaily_20Accts_Intraday!A1", "data": intra_rows},
            {"op": "write", "range": f"{TRADES_TAB_NAME}!A1", "data": trades_rows},
        ]
        batch_file = tmp / "values_batch.json"
        batch_file.write_text(json.dumps(batch_ops), encoding="utf-8")
        run_gsheets(["mutate", "batch", spreadsheet_id, "-f", str(batch_file)])

        print("[4/4] Applying institutional styling, number formats, conditional rules & chart...", flush=True)
        style_reqs: List[Dict[str, Any]] = []

        # Reset summary body background cleanly before re-applying highlights
        style_reqs.append(cell_format_req(summary_sid, 0, chart_end_idx + 2, 0, 14, bg_hex="#FFFFFF", fg_hex="#0F172A", bold=False, font_size=10))

        # Merge title/subtitle/section banners
        for row_idx, end_col in [(0, 14), (1, 14), (3, 14), (9, 14), (15, 10), (sec4_banner_idx, 6)]:
            style_reqs.append({
                "mergeCells": {
                    "range": {
                        "sheetId": summary_sid,
                        "startRowIndex": row_idx,
                        "endRowIndex": row_idx + 1,
                        "startColumnIndex": 0,
                        "endColumnIndex": end_col,
                    },
                    "mergeType": "MERGE_ALL",
                }
            })

        # Title Banner & Subtitle
        style_reqs.append(cell_format_req(summary_sid, 0, 1, 0, 14, bg_hex="#0F172A", fg_hex="#FFFFFF", bold=True, font_size=13, h_align="LEFT"))
        style_reqs.append(cell_format_req(summary_sid, 1, 2, 0, 14, bg_hex="#1E293B", fg_hex="#CBD5E1", bold=False, font_size=10, h_align="LEFT"))

        # Section headers
        for s_row, e_col in [(3, 14), (9, 14), (15, 10), (sec4_banner_idx, 6)]:
            style_reqs.append(cell_format_req(summary_sid, s_row, s_row + 1, 0, e_col, bg_hex="#E0F2FE", fg_hex="#0C4A6E", bold=True, font_size=10, h_align="LEFT"))

        # Table headers (dark slate)
        for h_row, e_col in [(4, 14), (10, 14), (16, 10), (chart_hdr_idx, 4)]:
            style_reqs.append(cell_format_req(summary_sid, h_row, h_row + 1, 0, e_col, bg_hex="#1E293B", fg_hex="#F8FAFC", bold=True, font_size=9, h_align="CENTER", wrap=True))

        # Highlight 50K Winner row & 100K Dead Zone
        style_reqs.append(cell_format_req(summary_sid, 5, 6, 0, 14, bg_hex="#ECFDF5", bold=True))
        style_reqs.append(cell_format_req(summary_sid, 6, 7, 0, 14, bg_hex="#FEF2F2"))
        style_reqs.append(cell_format_req(summary_sid, 7, 8, 0, 14, bg_hex="#F8FAFC"))

        style_reqs.append(cell_format_req(summary_sid, 11, 12, 0, 14, bg_hex="#ECFDF5", bold=True))
        style_reqs.append(cell_format_req(summary_sid, 12, 13, 0, 14, bg_hex="#FEF2F2"))
        style_reqs.append(cell_format_req(summary_sid, 13, 14, 0, 14, bg_hex="#F8FAFC"))

        # Highlight ALL CME summary row (row 17)
        style_reqs.append(cell_format_req(summary_sid, 17, 18, 0, 10, bg_hex="#EFF6FF", bold=True))

        # Number formatting for Table 1 (rows 5..8)
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 1, 4, num_type="CURRENCY", num_pattern="$#,##0", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 4, 5, num_type="NUMBER", num_pattern='0.00"x"', h_align="CENTER"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 5, 7, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 7, 8, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 8, 9, num_type="NUMBER", num_pattern="#,##0", h_align="CENTER"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 9, 11, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 11, 13, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 5, 8, 13, 14, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))

        # Number formatting for Table 2 (rows 11..14)
        style_reqs.append(cell_format_req(summary_sid, 11, 14, 1, 7, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 11, 14, 7, 8, num_type="NUMBER", num_pattern='#,##0" d"', h_align="CENTER"))
        style_reqs.append(cell_format_req(summary_sid, 11, 14, 8, 9, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 11, 14, 9, 10, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 11, 14, 10, 13, num_type="NUMBER", num_pattern="0.00", h_align="RIGHT"))

        # Number formatting for Table 3 (rows 17..sec3_end_row)
        style_reqs.append(cell_format_req(summary_sid, 17, sec3_end_row, 1, 3, num_type="NUMBER", num_pattern="#,##0", h_align="CENTER"))
        style_reqs.append(cell_format_req(summary_sid, 17, sec3_end_row, 3, 4, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 17, sec3_end_row, 4, 7, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 17, sec3_end_row, 7, 9, num_type="NUMBER", num_pattern="0.00", h_align="RIGHT"))
        style_reqs.append(cell_format_req(summary_sid, 17, sec3_end_row, 9, 10, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))

        # Number formatting for Table 4 chart source
        style_reqs.append(cell_format_req(summary_sid, chart_hdr_idx + 1, chart_end_idx, 1, 4, num_type="PERCENT", num_pattern="0.0%", h_align="RIGHT"))

        # Borders around all 4 summary tables
        style_reqs.append(borders_req(summary_sid, 4, 8, 0, 14))
        style_reqs.append(borders_req(summary_sid, 10, 14, 0, 14))
        style_reqs.append(borders_req(summary_sid, 16, sec3_end_row, 0, 10))
        style_reqs.append(borders_req(summary_sid, chart_hdr_idx, chart_end_idx, 0, 4))

        # Chart spec (update existing chart in-place if present, else add new)
        chart_spec = {
            "title": "LucidDaily 50K vs 100K vs 150K — Eval Pass & End-to-End Payout Probability (10,000-Path MC)",
            "basicChart": {
                "chartType": "COLUMN",
                "legendPosition": "BOTTOM_LEGEND",
                "headerCount": 1,
                "axis": [
                    {"position": "BOTTOM_AXIS", "title": "LucidDaily Account Tier"},
                    {"position": "LEFT_AXIS", "title": "Probability (%)"},
                ],
                "domains": [{
                    "domain": {
                        "sourceRange": {
                            "sources": [{
                                "sheetId": summary_sid,
                                "startRowIndex": chart_hdr_idx,
                                "endRowIndex": chart_end_idx,
                                "startColumnIndex": 0,
                                "endColumnIndex": 1,
                            }]
                        }
                    }
                }],
                "series": [
                    {
                        "series": {
                            "sourceRange": {
                                "sources": [{
                                    "sheetId": summary_sid,
                                    "startRowIndex": chart_hdr_idx,
                                    "endRowIndex": chart_end_idx,
                                    "startColumnIndex": 1,
                                    "endColumnIndex": 2,
                                }]
                            }
                        },
                        "targetAxis": "LEFT_AXIS",
                        "color": rgb("#10B981"),
                    },
                    {
                        "series": {
                            "sourceRange": {
                                "sources": [{
                                    "sheetId": summary_sid,
                                    "startRowIndex": chart_hdr_idx,
                                    "endRowIndex": chart_end_idx,
                                    "startColumnIndex": 2,
                                    "endColumnIndex": 3,
                                }]
                            }
                        },
                        "targetAxis": "LEFT_AXIS",
                        "color": rgb("#F59E0B"),
                    },
                    {
                        "series": {
                            "sourceRange": {
                                "sources": [{
                                    "sheetId": summary_sid,
                                    "startRowIndex": chart_hdr_idx,
                                    "endRowIndex": chart_end_idx,
                                    "startColumnIndex": 3,
                                    "endColumnIndex": 4,
                                }]
                            }
                        },
                        "targetAxis": "LEFT_AXIS",
                        "color": rgb("#0EA5E9"),
                    },
                ],
            },
        }
        chart_pos = {
            "overlayPosition": {
                "anchorCell": {"sheetId": summary_sid, "rowIndex": chart_anchor_idx, "columnIndex": 0},
                "widthPixels": 760,
                "heightPixels": 340,
            }
        }
        if existing_chart_ids:
            cid = existing_chart_ids[0]
            style_reqs.append({"updateChartSpec": {"chartId": cid, "spec": chart_spec}})
            style_reqs.append({"updateEmbeddedObjectPosition": {"objectId": cid, "newPosition": chart_pos, "fields": "*"}})
        else:
            style_reqs.append({"addChart": {"chart": {"spec": chart_spec, "position": chart_pos}}})

        # --- Tabs 2 & 3: LucidDaily_20Accts_EOD & Intraday ---
        for sid, n_rows in [(eod_sid, len(eod_rows)), (intra_sid, len(intra_rows))]:
            style_reqs.append(cell_format_req(sid, 0, 1, 0, 15, bg_hex="#0F172A", fg_hex="#FFFFFF", bold=True, font_size=9, h_align="CENTER", wrap=True))
            style_reqs.append(cell_format_req(sid, 1, n_rows, 8, 10, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
            style_reqs.append(cell_format_req(sid, 1, n_rows, 11, 12, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
            style_reqs.append(cell_format_req(sid, 1, n_rows, 13, 15, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
            style_reqs.append(cond_text_rule(sid, 1, n_rows, 5, 6, "PASSED", "#D1FAE5", "#065F46"))
            style_reqs.append(cond_text_rule(sid, 1, n_rows, 5, 6, "BREACHED", "#FEE2E2", "#991B1B"))
            style_reqs.append(cond_text_rule(sid, 1, n_rows, 5, 6, "IN_PROGRESS", "#FEF3C7", "#92400E"))
            style_reqs.append(cond_num_rule(sid, 1, n_rows, 8, 9, "NUMBER_GREATER", "0", "#ECFDF5", "#065F46"))
            style_reqs.append(cond_num_rule(sid, 1, n_rows, 8, 9, "NUMBER_LESS", "0", "#FEF2F2", "#991B1B"))
            style_reqs.append(borders_req(sid, 0, n_rows, 0, 15))
            style_reqs.append({
                "autoResizeDimensions": {
                    "dimensions": {"sheetId": sid, "dimension": "COLUMNS", "startIndex": 0, "endIndex": 15}
                }
            })

        # --- Tab 4: CME_Trades_400Plus ---
        n_t = len(trades_rows)
        n_tc = len(trades_rows[0])
        net_idx = trades_rows[0].index("net_pnl_usd")
        risk_idx = trades_rows[0].index("initial_risk_usd")
        mae_idx = trades_rows[0].index("mae_usd")
        mfe_idx = trades_rows[0].index("mfe_usd")
        style_reqs.append(cell_format_req(trades_sid, 0, 1, 0, n_tc, bg_hex="#0F172A", fg_hex="#FFFFFF", bold=True, font_size=9, h_align="CENTER", wrap=True))
        style_reqs.append(cell_format_req(trades_sid, 1, n_t, risk_idx, net_idx + 1, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
        style_reqs.append(cell_format_req(trades_sid, 1, n_t, mae_idx, mfe_idx + 1, num_type="CURRENCY", num_pattern="$#,##0.00", h_align="RIGHT"))
        style_reqs.append(cond_num_rule(trades_sid, 1, n_t, net_idx, net_idx + 1, "NUMBER_GREATER", "0", "#D1FAE5", "#065F46"))
        style_reqs.append(cond_num_rule(trades_sid, 1, n_t, net_idx, net_idx + 1, "NUMBER_LESS", "0", "#FEE2E2", "#991B1B"))
        style_reqs.append(borders_req(trades_sid, 0, n_t, 0, n_tc))
        style_reqs.append({
            "autoResizeDimensions": {
                "dimensions": {"sheetId": trades_sid, "dimension": "COLUMNS", "startIndex": 0, "endIndex": n_tc}
            }
        })

        # Auto-resize summary columns + give header rows breathing height
        style_reqs.append({
            "autoResizeDimensions": {
                "dimensions": {"sheetId": summary_sid, "dimension": "COLUMNS", "startIndex": 0, "endIndex": 14}
            }
        })
        for r_idx, px in [(0, 34), (1, 24), (4, 34), (10, 34), (16, 30)]:
            style_reqs.append({
                "updateDimensionProperties": {
                    "range": {"sheetId": summary_sid, "dimension": "ROWS", "startIndex": r_idx, "endIndex": r_idx + 1},
                    "properties": {"pixelSize": px},
                    "fields": "pixelSize",
                }
            })

        style_file = tmp / "style.json"
        style_file.write_text(json.dumps({"requests": style_reqs}), encoding="utf-8")
        run_gsheets(["mutate", "raw-batch", spreadsheet_id, "-f", str(style_file)])

    print(f"SUCCESS: Populated & formatted Google Sheet https://docs.google.com/spreadsheets/d/{spreadsheet_id}/edit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Futures AMT & LucidDaily study to Google Sheets.")
    parser.add_argument("--spreadsheet-id", required=True, help="Target Google Sheets Spreadsheet ID")
    args = parser.parse_args()
    export_workbook(args.spreadsheet_id)


if __name__ == "__main__":
    main()
