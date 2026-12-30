# 📋 Project Summary & Extension Runbook — Futures AMT & OrderFlow Lab

> **เอกสารสรุปสถานะโปรเจกต์ฉบับสมบูรณ์ (อัปเดตล่าสุด: 28 ธันวาคม 2026)**
> จัดทำขึ้นเพื่อให้เห็นภาพรวมทั้งหมดว่าสร้างอะไรไปแล้วบ้าง ผล Backtest ล่าสุด **`410 ไม้ (9 ตลาด CME Futures)`** และผลสอบ **LucidDaily `50K / 100K / 150K`** เป็นอย่างไร รวมถึงคู่มือคำสั่งและแนวทางสำหรับนำไปรันต่อหรือพัฒนาเพิ่มเติมในอนาคต

---

## 1. สินทรัพย์และลิงก์หลักของโปรเจกต์ (Project Assets)

| รายการ | ตำแหน่ง / ลิงก์ | สถานะ |
| :--- | :--- | :---: |
| **GitHub Repository** | https://github.com/6210110346/futures-amt-orderflow-lab *(branch `main`)* | ✅ ซิงก์ล่าสุด |
| **Google Sheets Workbook (4 แท็บ + สูตรสด + กราฟ)** | https://docs.google.com/spreadsheets/d/1ptp2up35q5jgWKHCWQTYvcwvROiCx01V1S4_pCGxrG4/edit | ✅ อัปเดตครบ 410 ไม้ |
| **ชุดทดสอบความถูกต้อง (`pytest`)** | `tests/test_engine.py` *(6 unit tests: 70% VA, Zero-Lookahead, L1 BVC, EOD/Intraday, Guardrails, LucidDaily)* | ✅ ผ่าน 6/6 |
| **หลักสูตรสอนภาษาไทย** | `course/01..07_*.md` *(7 บทเรียนตั้งแต่พื้นฐาน AMT ถึงเจาะลึก LucidDaily 20 พอร์ต)* | ✅ สมบูรณ์ |
| **กราฟวิเคราะห์ระดับสถาบัน** | `results/figures/01..11_*.png` *(11 ภาพความละเอียดสูง รวมถึง Chart 11 NY AM 3–5/wk LTF & ML)* | ✅ ตรวจสอบด้วยตาครบ |
| **Antigravity Skills ที่ติดตั้งถาวร** | `quant-backtest-guard`, `futures-position-sizer`, `databento-futures-orderflow`, `futures-amt-research` | ✅ พร้อมเรียกใช้ทุกแชท |

---

## 2. สรุปสิ่งที่ทำไปแล้วทั้งหมด (Work Completed Log)

### 2.1 คลังข้อมูลตลาดจริง (`data/raw/` — 28 ไฟล์บีบอัด พร้อมรัน Offline 100%)
1. **CME Group Futures 9 ตลาดหลัก (3 ความละเอียดทุกตัว: `5m` 60 วัน + `2m` 60 วัน + `1m` 28 วัน):**
   - **US & Global Equity Indices (5 ตลาด):** `MES` (`ES=F`), `MNQ` (`NQ=F`), `MYM` (`YM=F`), `M2K` (`RTY=F`), `NKD` (`NKD=F`)
   - **COMEX Metals (3 ตลาด):** `MGC` (`GC=F`), `SIL` (`SI=F`), `MHG` (`HG=F`)
   - **NYMEX Energy (1 ตลาด):** `MCL` (`CL=F`)
2. **ชุดข้อมูลสอบเทียบ Order Flow แท้ระดับ Exchange L1 (`87,840` แท่ง 1 นาที):**
   - `BTCUSDT_PERP_1m_2m_calib_true_l1.csv.gz` จาก Binance Vision Public Archive ใช้สอบเทียบอัลกอริทึม Sub-Bar `BVC + CLV` กับ True Taker Delta จริง ได้ค่า **`Pearson r = 0.8005`**, **`Directional Sign Accuracy = 81.85%`** (`data/calibration_report.json`)

### 2.2 สถาปัตยกรรมเอนจิน (`src/`) — Zero Lookahead & Zero `.bfill()`
- `src/instruments.py`: สเปกสัญญา CME ครบ 9 ตลาด (`tick_size`, `tick_value`, `point_value`, `commission_rt`, `slippage_ticks`, `RTH/IB`), กฎกองทุน 2026 (`Topstep`, `MFFU`, `Tradeify`, `Apex`), และกฎ **LucidDaily Dec 2026 (`50K / 100K / 150K`)**
- `src/volume_profile.py`: คำนวณ Session Volume Profile ด้วย triangular kernel และ **70% Value Area Dual-Row Expansion** (`POC`, `VAH`, `VAL`, `HVN/LVN`, `IBH/IBL`, `Developing RTH VWAP`) แบบ strictly causal
- `src/orderflow.py`: หลอมรวม `1m`/`2m` Sub-Bar Order Flow (`fuse_subbar_orderflow`), คำนวณ `Delta`, `Delta Z-Score`, `Session CVD`, `Relative Volume`, `Absorption Score`, `CVD Divergence` — ผ่านกฎ `quant-backtest-guard` (ลบ `.bfill()` ทั้งหมดออก เปลี่ยนเป็น causal `.expanding()`)
- `src/strategy_amt.py`: สร้างสัญญาณ 3 ท่าไม้ตาย (`IMBALANCE_BREAKOUT_DRIVE`, `FAILED_AUCTION_ABSORPTION`, `80P_VA_ROTATION`) พร้อมกรอง NY Lunch Chop (`12:00–13:10 ET`) ครบทั้ง 4 ดัชนีหุ้นสหรัฐฯ (`MES`, `MNQ`, `MYM`, `M2K`)
- `src/backtester.py`: จำลองการจับคู่ออเดอร์ระดับแท่งย่อย `1m/2m` แบบ **Pessimistic Stop-First** (เช็ก SL ก่อน TP เสมอ), คิดค่าคอมฯ+Slippage จริง, แบ่งปิด 50%/50% ที่ TP1 พร้อม `-0.12R` runner breathing room, และมี `apply_single_prop_account_guardrails` + `max_contracts_override`
- `src/prop_simulator.py`: จำลอง `EOD Trailing`, `Intraday Trailing (MFE ratchet)`, `Consistency Target Expansion` และ 10,000-Path Bootstrap Monte Carlo
- `src/lucid_daily_study.py`: รัน Backtest แยกจริงตามงบเสี่ยง 8% MLL ของแต่ละขนาดพอร์ต (`$160 / $240 / $360`), จำลอง **Paired 20-Account Cohort** (รวม 120 พอร์ต EOD + Intraday) + 10,000-Path MC ทั้งด่าน Eval และด่าน Funded ถอนเงินก้อนแรก + สร้างกราฟ `07..08.png`
- `src/export_to_gsheets.py`: ส่งออกข้อมูลทั้ง 4 แท็บขึ้น Google Sheets พร้อมสูตรข้ามแท็บ (`COUNTIFS`, `SUMIF`, `AVERAGEIF`), Conditional Formatting และกราฟแท่งแบบ Idempotent

---

## 3. สรุปตัวเลขผลลัพธ์ล่าสุด (Verified Empirical Results)

### 3.1 เปรียบเทียบ 3 โหมด Backtest จริง (Zero-Lookahead, หักค่าคอมฯ & Slippage แล้ว)

| ชุดการทดสอบ | จำนวนไม้ | Win Rate | Profit Factor | กำไรสุทธิ | Max DD | Sharpe | สถิติ `t / p-value` | Walk-Forward (ครึ่งแรก / ครึ่งหลัง) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Expanded 9 CME Markets (`cap 12/วัน, -$540 lock`)** | **`410 ไม้`** | `48.54%` | `1.18` | **`+$6,384.44`** | `-$3,290.98` | `3.22` | `t=1.31` (`p=0.096`) | **`PF 1.13 → 1.24`** *(ดีขึ้น OOS!)* |
| **2. Strict Prop-Desk 9 Markets (`cap 6/วัน, -$360 lock`)** | **`265 ไม้`** | **`52.83%`** | **`1.53`** | **`+$10,967.39`** | **`-$1,897.70`** | **`5.81`** | **`t=2.80` (`p=0.0028` ⭐)** | `PF 1.77 → 1.31` |
| **3. High-Res 1m/2m Order Flow Subset (จากชุด 410 ไม้)** | **`204 ไม้`** | `50.49%` | `1.23` | **`+$3,816.10`** | `-$3,290.98` | `3.55` | — | — |
| **4. Core-4 Big-4 Baseline (`MES, MNQ, MGC, MCL`)** | `165 ไม้` | `50.91%` | `1.30` | `+$3,836.63` | `-$2,310.79` | `3.08` | `t=1.12` (`p=0.132`) | `PF 1.34 → 1.24` |

**ผลรายสินค้า (ชุด 410 ไม้ — กำไรสุทธิบวกครบทั้ง 9/9 ตลาด!):**
- `MGC` (`54 ไม้`, PF **`1.79`**, `+$2,738.64`) | `MYM` (`49 ไม้`, PF **`1.20`**, `+$866.12`) | `NKD` (`41 ไม้`, PF **`1.22`**, `+$811.22`)
- `MHG` (`59 ไม้`, PF **`1.15`**, `+$679.22`) | `MCL` (`52 ไม้`, PF **`1.15`**, `+$587.36`) | `M2K` (`50 ไม้`, PF **`1.09`**, `+$377.36`)
- `SIL` (`38 ไม้`, PF **`1.08`**, `+$292.64`) | `MES` (`38 ไม้`, PF `1.01`, `+$25.78`) | `MNQ` (`29 ไม้`, PF `1.00`, `+$6.10`)

**ผลรายท่าเทรด (ชุด 410 ไม้ / ชุด Strict 265 ไม้):**
- **`IMBALANCE_BREAKOUT_DRIVE` (ตัวทำเงินหลัก):** `156 ไม้`, PF **`1.46`** (`+$5,590.36`) | โหมด Strict: `112 ไม้`, PF **`1.88`** (`+$6,998.83`)
- **`FAILED_AUCTION_ABSORPTION`:** `217 ไม้`, PF `1.05` (`+$1,010.43`) | โหมด Strict: `132 ไม้`, PF **`1.37`** (`+$4,052.07`)
- **`80P_VA_ROTATION`:** `37 ไม้`, PF `0.94` (`-$216.35`) | โหมด Strict: `21 ไม้`, PF `0.95` (`-$83.51`) → *จุดชัดเจนที่สามารถทดลองปิดหรือกรองเพิ่มในรอบถัดไป!*

### 3.2 ผลทดสอบ LucidDaily `50K` vs `100K` vs `150K` (อัปเดตบนจักรวาล 9 ตลาด CME)

| ขนาดพอร์ต | Target / MLL | 50/50 Scale-Out | 20 พอร์ต EOD ผ่าน | 10k MC EOD (High-Res / Full 60d) | 10k MC Intraday | เวลาผ่านมัธยฐาน | ต้นทุนต่อ `$1K MLL` (EOD) | โอกาสถึงถอนเงินแรก (End-to-End) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`50K` 🥇** | `1.50x` (`$3K/$2K`) | `72.7%` | **18/20 (`90%`)** | **`84.83%` / `87.3%`** | `79.40%` | **`14 วัน`** | **`$58.77`** *(ถูกสุด!)* | `67.62%` |
| **`100K` ❌** | `2.00x` (`$6K/$3K`) | `78.9%` | 18/20 (`90%`) | `80.86%` / `77.8%` | `76.75%` | `18 วัน` | `$67.09` *(แพงสุด!)* | `63.18%` |
| **`150K` 🥈** | `2.00x` (`$9K/$4.5K`) | **`90.1%`** | 17/20 (`85%`) | **`84.78%` / `85.8%`** | **`81.37%`** | `18 วัน` | `$61.82` *(คุ้มกว่า 100K)* | **`70.28%`** |

> **ข้อสรุปเชิงกลยุทธ์ที่ยืนยันตรงกันทั้งชุด 4 ตลาดและ 9 ตลาด:** เริ่มสอบ **`5 × 50K` โหมด EOD** ให้เต็มโควตาก่อน ข้าม **`100K` (โซนอับ)** แล้วค่อยอัปเกรดเป็น **`150K`** เมื่อต้องการขยายเพดานงบขาดทุนรวมสู่ `$22,500 MLL`

### 3.3 ผลทดสอบเจาะจง `MNQ` / `NQ` อย่างเดียว 28 เดือน (`536,509` แท่ง 1m, `r = 0.9942` เทียบ CME `NQ=F`)

> ข้อมูล Nasdaq-100 1 นาที (`2024-08-27` ถึง `2026-12-24`, `510` วันทำการ) เชื่อมต่อผ่าน HTTP (`data/fetch_mnq_12m_dukascopy.py`) เพื่อพิสูจน์ว่า **"เล่นแค่ `MNQ` หรือ `NQ` ตัวเดียวได้ไหม และได้มากน้อยแค่ไหน?"**

| โหมดการเทรด (`MNQ` / `NQ` อย่างเดียว 28 เดือน) | จำนวนไม้ | Win Rate | PF | กำไรสุทธิ | Max DD | 50/50 Scale-Out | 10k MC LucidDaily EOD ผ่าน (พอร์ตแตก) | ต้นทุน / `$1K MLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MNQ 50K` — เล่นครบทั้ง 3 ท่า (Generic)** | `418` | `43.5%` | `0.89` | **`-$4,159.12`** | `-$5,268.56` | `45.0%` | **`8.62%`** *(แตก 89.7%)* | `$578.37` ❌ |
| **`MNQ 50K` — เฉพาะท่า `IMBALANCE_BREAKOUT_DRIVE`** | **`199`** | `49.8%` | **`1.20`** | **`+$3,088.70`** | `-$1,818.02` | `40.2%` | **`55.32%`** *(แตก 36.7%, 79 วัน)* | `$90.12` |
| **`MNQ 100K` — เฉพาะท่า `IMBALANCE_BREAKOUT_DRIVE`** | **`208`** | `50.5%` | **`1.24`** | **`+$5,826.30`** | `-$2,875.02` | `69.7%` | **`52.36%`** *(แตก 29.6%, 105 วัน)* | `$103.60` (`p=0.0499`) |
| **`MNQ 150K` — เฉพาะท่า `IMBALANCE_BREAKOUT_DRIVE` 🏆** | **`211`** | `50.2%` | **`1.34`** | **`+$12,372.80`** | `-$3,752.18` | **`90.5%`** | **`71.24%`** *(แตก 18.5%, 97 วัน)* | **`$73.58`** (`p=0.0306` ⭐) |
| **`1x Mini NQ` (`$20/pt`) — เฉพาะ Imbalance (เสี่ยงเกินพอร์ตสอบ!)** | `210` | `50.5%` | `1.37` | `+$49,061.60` *(พอร์ตเงินสด)* | **`-$15,981.00`** | — | **50K: `17.0%` \| 100K: `25.3%` \| 150K: `33.7%`** | แตก `66%–83%`! ❌ |

**ข้อค้นพบสำคัญเฉพาะ Nasdaq (`MNQ/NQ`):**
1. **ห้ามสวนเทรนด์ Nasdaq เด็ดขาด:** ท่า `FAILED_AUCTION_ABSORPTION` (`214 ไม้`, PF `0.74`, `-$5,326`) และ `80P_VA_ROTATION` (`30 ไม้`, PF `0.75`, `-$760`) โดน Nasdaq ลากตายตลอด 28 เดือน แต่พอตัดออกแล้วเล่นเฉพาะ **`IMBALANCE_BREAKOUT_DRIVE`** กลับพลิกเป็นกำไรแท้จริงที่มีนัยสำคัญทางสถิติ (`150K`: `211 ไม้`, PF `1.34`, `+$12,372.80`, Sharpe `2.27`, `p = 0.0306`, กำไรทั้งครึ่งแรก `PF 1.09` และครึ่งหลัง `PF 1.60`!)
2. **ถ้าเทรด `MNQ` ตัวเดียว พอร์ต `150K` ดีกว่า `50K`:** ต่างจากพอร์ต 9 ตลาดที่ `50K` ชนะ เพราะ Stop บน Nasdaq กว้าง ทำให้ `50K` ถูกบังคับเทรดแค่ `1 MNQ` ถึง `59.8%` ของไม้ทั้งหมด (แบ่งปิด 50/50 ไม่ได้) ขณะที่ `150K` ปลดล็อกแบ่งปิด 50/50 ได้ถึง **`90.5%`** ดันโอกาสสอบผ่านถึงถอนเงินแรก (End-to-End) จาก `32.1%` ขึ้นเป็น **`58.2%`**
3. **ห้ามเทรด `1x Mini NQ` (`$20/pt`) สอบกองทุน:** ความเสี่ยงเฉลี่ย **`$1,323/ไม้`** ไม้แย่สุด **`-$3,199`** (แตกทั้ง `50K` และ `100K` ในไม้เดียว!) ทำให้อัตราสอบผ่านร่วงเหลือแค่ `17%–34%`
4. **ข้อจำกัดด้านความเร็ว:** เทรด `MNQ` เฉพาะท่า Imbalance ตัวเดียวมีสัญญาณราว ~`1.7 ไม้/สัปดาห์` จึงใช้เวลาสอบผ่านนาน (`79–97` วันสัญญาณ หรือราว `6–8` เดือนปฏิทิน) เทียบกับพอร์ต 9 ตลาดที่ผ่านใน `14–18` วัน

### 3.4 งานวิจัยปรับจูนเฉพาะช่วง NY Session (`09:30–15:50 ET`) — พิสูจน์เส้น Efficient Frontier (`WR` vs `RR`)

ทดสอบกว่า **130 การทดลองแบบ Zero-Lookahead** แยก **In-Sample (`ส.ค. 2024 – ต.ค. 2025`)** และ **Out-of-Sample (`พ.ย. 2025 – ธ.ค. 2026`)** อย่างเคร่งครัดเพื่อหาสูตรที่ดันทั้ง `Win Rate` และ `RR` ขึ้นสูงสุด:

| ระบบ NY-Session `MNQ` (150K Scale, 28 เดือน) | จำนวนไม้ | WR (`>0.2R` จริง) | Avg RR | PF (IS → OOS) | กำไรสุทธิ (Max DD) | `p-value` | 10k MC LucidDaily 150K (50K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **เดิม: Baseline Imbalance-Only (50/50 TP1/TP2)** | `211` | `50.2%` | `1.32` | `1.34` (`1.09 → 1.60`) | `+$12,373` (`-$3,752`) | `0.0306` | `71.2%` (`55.3%`) |
| **ใหม่ 🏆 Champ A: 2-Setup NY (`ORB15+ON` + `ValMig Imb` → Hold EOD)** | **`146`** | `43.8%` (`41.8%`) | **`2.48`** | **`1.94`** (**`1.74 → 2.15`**) | **`+$25,774`** (**`-$2,344`**) | **`0.0036` ⭐** | **`93.4%`** (**`90.9%`**) |
| **ใหม่ 🥈 Sniper B Pure: `ORB15+ON+ValMig+TightORB+StrongFlow` → EOD** | `46` | **`52.2%`** (`50.0%`) | **`2.53`** | **`2.76`** (**`2.64 → 2.85`**) | `+$13,604` (`-$1,170`) | **`0.0071` ⭐** | *(~20 ไม้/ปี)* |
| **ใหม่ Sniper B + `5m RTH VWAP Trail` หลัง `+0.8R`** | `46` | **`58.7%`** (`52.2%`) | `1.90` | **`2.71`** (`3.61 → 2.22`) | `+$11,027` (`-$1,170`) | `0.0057` | — |
| **ใหม่ Sniper B + `BE@0.8R (+0.05R)` → Hold EOD** | `46` | **`63.0%*`** (`39.1%`) | `1.82` | **`3.10`** (**`3.17 → 3.07`**) | `+$13,026` (`-$1,170`) | `0.0086` | — |

> **ข้อสรุปทางวิทยาศาสตร์ที่ซื่อสัตย์:** การทำ **True WR > 60% พร้อม Avg RR > 2.0 (โดยไม่นับไม้ BE Scratch และไม่ Overfit)** ต้องใช้ `PF > 3.0` ซึ่งไม่เกิดขึ้นจริงบนข้อมูล OOS ของ Nasdaq แต่การอัปเกรดเป็น **Champ A (`PF 1.94`, `RR 2.48`, `OOS PF 2.15`)** สามารถดันอัตราสอบผ่าน LucidDaily `50K` จาก `55.3%` → **`90.9%`** และ `150K` จาก `71.2%` → **`93.4%`** โดยลด Max DD เหลือเพียงครึ่งเดียวของ MLL!

### 3.5 งานวิจัยเฉพาะ NY AM (`09:30–12:00 ET`) ความถี่ `3–5 ไม้/สัปดาห์` — LTF (`1m/3m`) 7 แนวทาง + Walk-Forward ML

ทดสอบ **7 แนวทางเทรดต่างค่าย** (`ICT/SMC Silver Bullet & FVG`, `1m VWAP Pullbacks`, `1m Multi-ORB`, `1m Climax Reversion`, `1m Vol Squeeze`, `Multi-Level Breakouts`, และ `3-Model Expanding-Window Walk-Forward ML Meta-Labeling` บน 30 ตัวแปร / `7,902` candidates) แยก **TRAIN (`205` วัน) | VAL (`101` วัน) | UNTOUCHED TEST (`103` วัน)**:
- **กลุ่มที่ไม่รอด OOS ที่ความถี่สูง:** `1m Vol Squeeze` (`PF 0.59`), `ICT Silver Bullet 10:00–11:00` (`PF 0.89`), `1m VWAP Pullback` (`PF 0.97`), `ICT Sweep+MSS+FVG` (`PF 1.00`)
- **กลุ่มที่ชนะจริงทั้ง VAL และ UNTOUCHED TEST ที่ `3–5 ไม้/สัปดาห์`:**
  - **🏆 Walk-Forward ML Ensemble (`Top 12%` — `3.04 ไม้/สัปดาห์`):** `WR 44.4%`, **`RR 2.24`**, **`PF 1.79`** (`VAL 1.73` / **`TEST 1.87`**!), `+$20,140` (`p = 0.0040`) | `Top 20%` (`4.41 ไม้/สัปดาห์`): `WR 40.6%`, **`RR 2.33`**, **`PF 1.59`** (`VAL 1.47` / **`TEST 1.77`**) | `Top 15%` (`3.75 ไม้/สัปดาห์`): สอบ LucidDaily `50K` ผ่าน **`72.9%` (~10 สัปดาห์)**, `100K` **`85.0%`**, `150K` **`80.5%`**!
  - **🧑‍💻 สูตรคนเทรด 5 ข้อที่ถอดจาก ML (`Human D2 3m Near-VWAP Launch`, `3.6–3.7 ไม้/สัปดาห์`, `n = 296–304`):** `WR 40.1%`, **`RR 2.13–2.22`**, **`PF 1.43–1.49`** (`p = 0.0032`!), สอบ LucidDaily `50K` ผ่าน **`72.8%` (~11 สัปดาห์)** เร็วกว่า `Champ A` เกือบ 2 เท่า!

### 3.6 งานวิจัยมาสเตอร์เฉพาะ `MNQ` NY AM (`09:30–12:00 ET`) บนข้อมูลไร้ช่องโหว่ 577 วันเต็ม (`784,910` แท่ง 1m) — ปลดล็อก `+15–20R/เดือน` & สอบ `LucidDaily / Topstep`

อุดช่องโหว่ปฏิทินทั้งหมดครบ **28 เดือนเต็ม (`577` NY RTH sessions, `784,910` แท่ง 1m, สอบเทียบกับ CME `NQ=F` ได้ `r = 0.99420` บน `12,480` แท่ง 5m)** แยก 3 ช่วงเวลาแบบไม่เคยแตะข้อมูลสอบจริง: **`TRAIN` (`294` วัน = `14.0` เดือน) | `VAL` (`140` วัน = `6.7` เดือน) | `UNTOUCHED TEST` (`143` วัน = `6.8` เดือน, มิ.ย.–ธ.ค. 2026)** ทดสอบข้าม 10 ตระกูลกลยุทธ์หลาย TF (`1m–30m`) แล้วล็อก 4 ระบบเข้าสู่ด่าน `UNTOUCHED TEST` + `10,000-Path Prop MC` (LucidDaily 50% Consistency & Topstep 55% Consistency):

| ระบบ `MNQ` NY AM (`09:30–12:00 ET`, ถือรันเนอร์ถึง `15:50 ET`) | TEST (`6.8m`) n / WR / RR / PF | TEST Mean R/เดือน (Median) | OOS 14m DD / Sharpe / `p` | Optimal 1R (`50K/100K/150K`) | Lucid 50K / Topstep 50K (เวลาผ่าน) | Lucid 100K / 150K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🥇 `M4b`: WF-ML Ensemble (`Top 20%` + Conviction `0.85–1.75R`, 1-Slot)** | `123` / `37.4%` / `2.95` / **`1.76`** | **`+8.8R/m`** (`+8.2R`, max `+22.6R`) | **`-16.5R` / `2.87` / `0.0015` ⭐** | `$150 / $225 / $340` | **`84.6%` / `84.6%`** (`8.2 wks`) | **`79.5%` / `79.4%`** |
| **🥈 `M4a`: WF-ML Ensemble (`Top 15%` + Conviction `0.85–1.75R`, 1-Slot)** | `101` / `34.7%` / `3.54` / **`1.88`** | **`+9.4R/m`** (`+12.6R`, `3/7 >= 15R`) | **`-13.9R` / `2.70` / `0.0023` ⭐** | `$150 / $225 / $340` | **`82.1%` / `82.5%`** (`8.6 wks`) | **`77.7%` / `77.6%`** |
| **🔥 `M3`: Human 4-Engine (`3-Slot + Half-Pyr`, ORB `1.5R`, Lock `-3.5R`)** | `238` / `30.3%` / **`3.82`** / **`1.66`** | **`+18.4R/m`** (**`Med +20.4R`**, `4/7 >= 20R`!) | `-37.6R` / `2.24` / **`0.00055` ⭐** | **`$75 / $110 / $165`** | **`67.7%` / `69.4%`** (`8.0–8.6 wks`) | **`65.9%` / `65.9%`** |
| **⚡ `M2`: Human 4-Engine (`2-Slot + Half-Pyr`, ORB `1.25R`, Lock `-2.5R`)** | `220` / `30.9%` / `3.67` / **`1.64`** | **`+15.3R/m`** (`+12.2R`, `3/7 >= 15R`) | `-34.7R` / `2.20` / `0.0010` | **`$85 / $125 / $190`** | **`69.7%` / `70.9%`** (`8.2 wks`) | **`67.1%` / `67.0%`** |
| **`M1`: Human 4-Engine (`Single-Slot 1U`, Lock `-2.0R`)** | `156` / `35.9%` / `2.54` / `1.42` | `+6.0R/m` (`+7.5R`) | `-24.2R` / `1.91` / `0.0229` | `$150 / $225 / $340` | `66.4%` / `66.4%` (`9.4 wks`) | `57.7%` / `57.8%` |

> **ข้อค้นพบสำคัญ 3 ข้อ:** (1) ระบบคนเทรด 100% ไม่พึ่ง ML (`M3`: `ORB15+ON 3m` + `ORB10+ON 5m` + `3m With-Trend Stop-Hunt Sweep` + `3m Near-VWAP Macro` + `Half-Unit Pyramid 1.0+0.5+0.5`) ทำได้จริง **`+18.4R/เดือน` (`Median +20.4R/เดือน`)** บน `UNTOUCHED TEST` (`p = 0.00055`) (2) ความลับของการสอบกองทุนคือ **Volatility-Matched Sizing** — หากเสี่ยง `$160/R` บน `M3` จะผ่านแค่ `47.1%` แต่พอลดฐานเป็น **`$75/R` (`3.75% MLL`)** โอกาสผ่านพุ่งเป็น **`67.7%–69.4%`**! (3) หากต้องการโอกาสสอบผ่านสูงสุด (`84.6%` บน `50K`, `79.5%` บน `100K/150K`) ระบบ **`M4b` Walk-Forward ML (`VAL AUC 0.5648` → `TEST AUC 0.5545`)** ชนะทุกตัวเพราะ `Max DD` ต่ำเพียง `-16.5R` (`Sharpe 2.87`, กำไร `11/14` เดือน OOS!)

### 3.7 งานวิจัยตรวจสอบตำรา `Orderflow by PPnoFlow` (`1,484` ไม้ Order Flow vs `2,251` ไม้ Level-Only)

แปลงทุกเลเยอร์ที่ทดสอบได้ในตำรา (`68% Volume Profile VAH/POC/VAL/HVN/LVN` + `30m TPO & Initial Balance` + `Naked POC` + `Overnight VP` + `Sub-Bar Absorption / True CVD Divergence / Exhaustion / Stacked Imbalance` + `รอ 1 ชม. หลังเปิดตลาด RTH`) ทดสอบแบบ Zero-Lookahead บน **`MNQ` 28 เดือน (`577` วัน)**, **`MGC` 28 เดือน (`594` วัน)** และ **`BTCUSDT` ข้อมูล True Exchange L1 `true_delta` จริง (`60` วัน)**:
- **ผลลัพธ์ตรงไปตรงมาเมื่อเทรดตามตำราครบทั้ง 4 ท่า (Post-IB + Order Flow):** **`MNQ` (`n=667`, `PF 0.95`, `-19.8R`, Lucid 50K `9.8%`)**, **`MGC` (`n=772`, `PF 0.80`, `-90.9R`, Lucid 50K `2.3%`)**, **`BTC_L1` (`n=45`, `PF 0.50`, `-13.6R`)** — **ขาดทุนสุทธิ** เพราะ `77%` ของสัญญาณในตำราเป็นท่าสวนเทรนด์ (`S1 Accepting Balance` & `S2 Rejecting Balance`) โดยไม่มีตัวกรองเทรนด์ใหญ่ (`Daily EMA-20`) และการรอหลัง `10:30 ET` ทำให้ตกรถคลื่น Breakout ช่วงเปิดตลาด
- **หลักฐาน Order Flow Ablation:** บน `MNQ` การเพิ่มตัวกรอง Order Flow ของตำราช่วยตัดไม้เสียออก `369` ไม้ ลดขาดทุนจาก `-52.4R → -19.8R`, ลด Max DD เกือบครึ่ง (`-68.9R → -37.6R`) และดัน `OOS PF` จาก `0.82 → 1.03` แต่ไม่เพียงพอจะชดเชยการเทรดสวนเทรนด์ใหญ่
- **เพชรเม็ดงามที่ผ่านทั้ง IS และ OOS จริงจากตำรา:** ท่า **`Prior LVN Rejection + Order Flow (CVD Div / Absorption)` บน `MNQ` (`n=98`)** ทำได้ **`WR 50.0%`**, **`RR 1.43`**, **`PF 1.43`**, **`+20.4R`** (`IS PF 1.54 (+11.9R)` → **`OOS PF 1.34 (+8.5R)`**, `p = 0.0583`) และ **`S4 Seeking Balance AM→EOD` บน `MGC` (`n=96`)** ทำได้ `PF 1.12` (`IS 1.13 → OOS 1.09`, `+6.4R`) — สคริปต์รันซ้ำ: `python3 src/ppnoflow_orderflow_backtest.py` (กราฟ 13)

---

## 4. สิ่งที่ทดลองแล้ว "ไม่เวิร์ค" (Do Not Repeat — บันทึกกันเสียเวลา)

1. **ตลาดที่ Friction (Slippage + ค่าคอมฯ) สูงเกินไปเมื่อเทียบกับ 5m ATR บนพอร์ต $50K:**
   - `ZN` (10Y Bond — PF `0.26`), `MZC/MZS/MZW` (Micro Corn/Soy/Wheat — PF `0.19–0.61`), `MNG` (NatGas — PF `0.43`), `MBT/MET` (Yahoo CME Crypto — PF `0.18–0.31`), `M6E` (Micro EUR/USD ช่วงบ่ายสหรัฐฯ — PF `0.35`), `PL/BZ/RB/HO` (PF `0.74–0.87`)
2. **คริปโต 24/7 และ Tokenized Gold บนตลาดคริปโต:**
   - `PAXGUSDT` 12 เดือน (350 ไม้ — PF `0.82`) และ `BTCUSDT` 5m (PF `0.62–0.85`) มีโครงสร้างบอต Arbitrage 24 ชม. ต่างจาก COMEX/CME RTH Auction
3. **กลยุทธ์ที่ทดสอบบน MNQ NY AM 577 วันแล้วไม่รอด OOS:** `S1` Gap-Fill (`PF 0.67`) / Gap-and-Go (`PF 0.86`), `S3` Overextended Fade (`PF 0.25–0.50`), `S5` NR4 Breakout (`PF 0.68–0.99`), `S7` 10AM/11:30AM Flow (`PF 0.70`), `S8` 3-Bar Ignition (`PF 0.99`), `S9` Macro Trap Reversal (`PF 1.01`), `1m ICT Silver Bullet / FVG` (`PF 0.86–1.00`), `1m VWAP Pullbacks` (`PF 0.93–0.97`), `1m Vol Squeeze` (`PF 0.59`), `VWAP_TREND_PULLBACK` (`PF 0.76–0.78`), `Judas ON Sweep Reversal` (`PF 0.49–0.60`), และการบังคับปิดหมดตอน `12:00 ET` (ตัดกำไรต่อเดือนหายไปครึ่งหนึ่งเพราะ Nasdaq วิ่งแรงที่สุดช่วงบ่ายหลังจากเปิดเทรนด์ตอนเช้า)
4. **Dukascopy over HTTPS / Keep-Alive & Stooq:** HTTPS SSL timeout และ `http.client` Keep-Alive ค้าง ต้องดึงผ่าน Plain HTTP (`Connection: close`) ใน `data/fetch_mnq_12m_dukascopy.py` จึงเสถียร

---

## 5. คู่มือรันซ้ำและต่อยอดเพิ่มเติม (Runbook & Extension Cookbook)

### 5.1 คำสั่งรันพื้นฐาน (Reproduce All Results)
```bash
# 0. เข้าโฟลเดอร์โปรเจกต์และติดตั้งไลบรารี
pip install -r requirements.txt

# 1. รันชุดทดสอบ Unit Tests (ยืนยัน Zero-Lookahead และกฎกองทุน)
python3 -m pytest -v tests/test_engine.py

# 2. รัน Backtest 410 ไม้ (9 ตลาด CME) + โหมด Strict 265 ไม้ + Monte Carlo + กราฟ 01–06
python3 run_all_research.py

# 3. รันงานวิจัย LucidDaily 50K / 100K / 150K (20 พอร์ต/ขนาด + 10k MC + กราฟ 07–08)
python3 src/lucid_daily_study.py

# 4. รันงานวิจัยเจาะจง MNQ vs 1x Mini NQ 28 เดือน (211 ไม้ Imbalance / 435 ไม้ Generic + กราฟ 09)
python3 src/mnq_only_study.py

# 5. รันงานวิจัยปรับจูน NY-Session MNQ (Champ A PF 1.94 / Sniper B PF 2.76-3.10 + กราฟ 10)
python3 src/ny_mnq_optimization_study.py

# 6. รันงานวิจัย NY AM 3-5 ไม้/สัปดาห์ (7 แนวทาง LTF + Walk-Forward ML + สูตรคนเทรด D2 + กราฟ 11)
python3 src/ny_am_ltf_ml_study.py

# 7. รันงานวิจัยมาสเตอร์ MNQ NY AM 577 วันไร้ช่องโหว่ (M1–M4b + 10k MC LucidDaily/Topstep + กราฟ 12)
python3 src/mnq_ny_am_prop_master_study.py

# 8. รัน Backtest ตรวจสอบตำรา Orderflow by PPnoFlow (1,484 ไม้ MNQ/MGC/True-L1 BTC + กราฟ 13)
python3 src/ppnoflow_orderflow_backtest.py

# 9. อัปเดตสมุดบันทึกทั้งหมดขึ้น Google Sheets
python3 src/export_to_gsheets.py --spreadsheet-id 1ptp2up35q5jgWKHCWQTYvcwvROiCx01V1S4_pCGxrG4

# 10. (ทางเลือก) ดึงข้อมูลราคา CME ล่าสุด 60 วันใหม่จาก Yahoo Finance + Binance L1 Calibration
python3 data/fetch_market_data.py
```

### 5.2 ไอเดียและทิศทางสำหรับพัฒนาต่อยอด (Next High-Impact Experiments)
1. **อัปเกรดข้อมูลเป็น Tick-Level 1–2 ปีด้วย Databento (`GLBX.MDP3`):**
   - เรียกใช้สกิล `databento-futures-orderflow` ที่ติดตั้งไว้แล้วเพื่อดึงข้อมูล CME Globex แท้ 12–24 เดือน (`ES`, `NQ`, `GC`, `CL`, `YM`, `HG`) จะได้ข้อมูล **True Exchange Tick Delta + Order Book Absorption** ยาวเกิน 500–1,000 ไม้ข้ามหลายวัฏจักรตลาด (Bull/Bear/High-VIX)
2. **ทดสอบตัดท่า `80P_VA_ROTATION` หรือเพิ่มเงื่อนไขเฉพาะ `IMBALANCE_BREAKOUT_DRIVE` + `FAILED_AUCTION_ABSORPTION`:**
   - ในชุด 410 ไม้ ท่า `IMBALANCE_BREAKOUT_DRIVE` ทำกำไรหลักถึง `+$5,590` (`PF 1.46`, โหมด Strict `PF 1.88`) ขณะที่ `80P_VA_ROTATION` ติดลบเล็กน้อย (`-$216`, `PF 0.94`) ลองทำ Ablation Test ปิด `80P_VA_ROTATION` ใน `src/strategy_amt.py` แล้วเทียบ Walk-Forward OOS
3. **ทดลองปรับพารามิเตอร์สำหรับด่าน LucidDaily Funded (Intraday Trailing):**
   - ลดความเสี่ยงด่าน Funded จาก `8% MLL` → `5%–6% MLL` (`$100–$120/ไม้` บน 50K) หรือปรับ TP1 ให้เร็วขึ้น (`1.0R` แทน `1.3R`) เพื่อลดความเสี่ยง MFE ดึง Trailing Floor ขึ้นมาชน
4. **เพิ่ม Filter ความสัมพันธ์ระหว่างกลุ่มสินค้า (`Sector Correlation Guardrail`):**
   - ปัจจุบัน `apply_single_prop_account_guardrails` ล็อกไม่ให้ถือ `MES` กับ `MNQ` พร้อมกัน สามารถขยายล็อกให้ครอบคลุมกลุ่ม `US_EQUITIES` (`MES/MNQ/MYM/M2K`) และ `PRECIOUS_METALS` (`MGC/SIL`) เพื่อลด Drawdown ช่วงข่าวแรงพร้อมกัน
5. **ตรวจสอบการรั่วไหลทุกครั้งหลังแก้โค้ด:**
   - เรียกสกิล `quant-backtest-guard` และรัน `python3 -m pytest -v tests/test_engine.py` ทุกครั้งก่อนเชื่อผล Backtest ใหม่
