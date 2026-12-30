# 🏛️ Futures AMT & Order Flow Quantitative Prop Trading Lab

> **งานวิจัยเชิงปริมาณ ระบบ Backtest แบบ Zero-Lookahead (`410 ไม้เทรดจริง` บน 9 ตลาด CME Futures + โหมด Strict Prop-Desk `265 ไม้` `PF 1.53`, `p = 0.0028`), การจำลองสอบพอร์ต LucidDaily 50K/100K/150K และหลักสูตรสอนเทรด Order Flow + AMT ฉบับสมบูรณ์ภาษาไทย**
>
> 📋 **ต้องการดูภาพรวมทั้งหมดและคำสั่งสำหรับนำไปรันต่อยอด?** อ่านได้ที่ **[PROJECT_SUMMARY_AND_RUNBOOK.md](PROJECT_SUMMARY_AND_RUNBOOK.md)**

---

## 🎯 สรุปผลการวิจัยและสถิติสำคัญ (Executive Summary)

โปรเจกต์นี้ศึกษาและพิสูจน์ประสิทธิภาพของการผสาน **Auction Market Theory (AMT / Volume Profile)** เข้ากับ **Order Flow Microstructure (Sub-Bar Delta, CVD, Passive Absorption & Initiative Imbalance)** บนสัญญา **CME Group Futures จริง 9 ตลาด (`MGC`, `MYM`, `NKD`, `MHG`, `MCL`, `M2K`, `SIL`, `MES`, `MNQ`)** โดยไม่มี Lookahead Bias หักค่าคอมมิชชันและ Adverse Slippage จริงทุกไม้:

| ตัวชี้วัดหลัก (Verified Metrics — 9 CME Markets) | ชุดขยายเต็ม 9 ตลาด (`410 ไม้`) | โหมด Strict Prop-Desk (`265 ไม้`, `6/วัน & -$360 Lock`) | โหมด High-Res 1m/2m Order Flow (`204 ไม้`) |
| :--- | :---: | :---: | :---: |
| **จำนวนไม้เทรดจริง (48 วันทำการ RTH)** | **410 ไม้** *(กำไรสุทธิบวกครบ 9/9 ตลาด!)* | **265 ไม้** *(จำกัดความเสี่ยงต่อวัน)* | **204 ไม้** *(ช่วงมี 1m/2m Sub-Bar)* |
| **อัตราชนะสุทธิ (Win Rate)** | **48.54%** *(OOS ครึ่งหลัง: 50.73%)* | **52.83%** | **50.49%** |
| **กำไรสุทธิหลังหักค่าคอมฯ & Slippage** | **+$6,384.44** | **+$10,967.39** | **+$3,816.10** |
| **Profit Factor** | **1.18** *(Walk-Forward: 1.13 → 1.24)* | **1.53** *(Walk-Forward: 1.77 → 1.31)* | **1.23** |
| **Maximum Drawdown** | -$3,290.98 | **-$1,897.70** *(ต่ำกว่าเพดาน $2,000 MLL!)* | -$3,290.98 |
| **Annualized Sharpe / Sortino Ratio** | **3.22 / 3.98** | **5.81 / 9.99** | **3.55 / 4.21** |
| **นัยสำคัญทางสถิติ (`t-stat / p-value`)** | `t = 1.31` (`p = 0.096`) | **`t = 2.80` (`p = 0.0028` ⭐)** | — |

![กราฟการเติบโตของพอร์ต Equity Curve และ Drawdown จาก 410 ไม้เทรดจริง](results/figures/01_equity_and_drawdown.png)

---

## 🏆 ผลทดสอบเปรียบเทียบ LucidDaily 50K vs 100K vs 150K (20 พอร์ต/ขนาด & 10,000-Path MC)

จำลองตามกฎจริงของ **LucidDaily (Lucid Trading, Dec 2026)** บนจักรวาล **9 ตลาด CME** โดยรัน Backtest ใหม่แยกแต่ละขนาดพอร์ตด้วยสเกลสัญญา Micro จริง (`8% MLL/ไม้` = `$160 / $240 / $360`) และทดสอบแบบ **Paired 20-Account Cohort** (รวม 120 พอร์ตทั้งโหมด `EOD` และ `Intraday`):

| ขนาดพอร์ต | Target / MLL (อัตราส่วน) | ค่าสอบครั้งเดียว | 50/50 Scale-Out ได้ | สอบผ่านจริง (20 พอร์ต EOD) | อัตราสอบผ่าน 10k MC (EOD) | อัตราสอบผ่าน 10k MC (Intraday) | ต้นทุนคาดหวังต่อ `$1K MLL` | โอกาสถึงถอนเงินแรก (End-to-End) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`50K` (ดีที่สุด!)** | `$3,000 / $2,000` (**`1.50x`**) | `$99.71` | 72.7% | **18 / 20 (90%)** | **84.83%** *(14 วัน \| 60d: 87.3%)* | 79.40% | **`$58.77`** *(ถูกสุด!)* | 67.62% |
| **`100K` (โซนอับ)** | `$6,000 / $3,000` (**`2.00x`**) | `$162.74` | 78.9% | 18 / 20 (90%) | 80.86% *(18 วัน \| 60d: 77.8%)* | 76.75% | `$67.09` *(แพงสุด!)* | 63.18% |
| **`150K` (อัปเกรดทีหลัง)** | `$9,000 / $4,500` (**`2.00x`**) | `$235.87` | **90.1%** | 17 / 20 (85%) | **84.78%** *(18 วัน \| 60d: 85.8%)* | **81.37%** | `$61.82` *(คุ้มกว่า 100K)* | **70.28%** |

> **ข้อค้นพบสำคัญ:** พอร์ต **`50K`** ยังคงคุ้มค่าที่สุดต่อทุก `$1,000 MLL` (`$58.77`) และสอบจบเร็วสุด (`14 วัน`) ส่วน **`100K`** เป็นโซนอับที่แพงสุด (`$67.09`) และผ่านต่ำสุด กลยุทธ์ที่ดีที่สุดภายใต้โควตา `5 Funded Accounts` คือ **ปั้น `5 × 50K` (`$10,000 MLL`) ก่อน แล้วค่อยข้าม `100K` ไปอัปเกรดเป็น `150K` (`$22,500 MLL`) ทีหลัง**

![เปรียบเทียบ LucidDaily 50K vs 100K vs 150K](results/figures/07_lucid_daily_50k_100k_150k_comparison.png)

---

## ⚡ ผลวิจัยเจาะจง `MNQ` vs `1x Mini NQ` อย่างเดียว 28 เดือน (`536,509` แท่ง 1m)

ทดสอบย้อนหลัง 28 เดือนเต็ม (`ส.ค. 2024 – ธ.ค. 2026`, `510` วันทำการ, สอบเทียบกับ CME `NQ=F` จริงได้ `Pearson r = 0.9942`) เพื่อตอบคำถามว่า **"เทรดแค่ `MNQ` หรือ `NQ` อย่างเดียวได้ไหม และได้มากน้อยแค่ไหน?"**:

| โหมดการเทรด (`MNQ / NQ` อย่างเดียว 28 เดือน) | จำนวนไม้ | Win Rate | PF | กำไรสุทธิ | Max DD | 10k MC LucidDaily EOD ผ่าน | ต้นทุน / `$1K MLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MNQ 50K` — เล่นครบ 3 ท่า (Generic)** | `418` | `43.5%` | `0.89` | `-$4,159.12` | `-$5,268.56` | `8.62%` *(พอร์ตแตก 89.7%)* | `$578.37` ❌ |
| **`MNQ 50K` — เฉพาะ `IMBALANCE_BREAKOUT_DRIVE`** | **`199`** | `49.8%` | **`1.20`** | **`+$3,088.70`** | `-$1,818.02` | `55.32%` *(79 วันสัญญาณ)* | `$90.12` |
| **`MNQ 100K` — เฉพาะ `IMBALANCE_BREAKOUT_DRIVE`** | **`208`** | `50.5%` | **`1.24`** | **`+$5,826.30`** | `-$2,875.02` | `52.36%` *(105 วันสัญญาณ)* | `$103.60` (`p=0.0499`) |
| **`MNQ 150K` — เฉพาะ `IMBALANCE_BREAKOUT_DRIVE` 🏆** | **`211`** | `50.2%` | **`1.34`** | **`+$12,372.80`** | `-$3,752.18` | **`71.24%`** *(97 วันสัญญาณ)* | **`$73.58`** (`p=0.0306` ⭐) |
| **`1x Mini NQ` (`$20/pt`) — เฉพาะ Imbalance** | `210` | `50.5%` | `1.37` | `+$49,061.60` *(เงินสด)* | **`-$15,981.00`** | **50K: `17.0%` \| 150K: `33.7%`** | แตก `66%–83%`! ❌ |

> **สรุปสั้นสำหรับสาย `MNQ/NQ`:** 1) **ห้ามเล่นท่าสวนเทรนด์บน Nasdaq** (`Failed Auction` PF `0.74`, `80% VA` PF `0.75`) — ให้เล่นเฉพาะท่า **`IMBALANCE_BREAKOUT_DRIVE`** เท่านั้น 2) บน `MNQ` ตัวเดียว พอร์ต **`150K`** แซง `50K` เพราะปลดล็อกแบ่งปิด 50/50 ได้ถึง `90.5%` 3) **ห้ามใช้ `1x Mini NQ` สอบกองทุน** เพราะเสี่ยงเฉลี่ย `$1,323/ไม้` ไม้แย่สุด `-$3,199` แตกพอร์ต `50K/100K` ในไม้เดียว!

![ผลวิจัย MNQ vs 1x Mini NQ 28 เดือน](results/figures/09_mnq_only_30m_equity_and_setup_comparison.png)

### 🚀 อัปเกรดเฉพาะ NY Session (`09:30–15:50 ET`): `ORB15 + ONH/ONL + Value Migration + Hold to EOD`

จากการทดสอบกว่า **130 รูปแบบ** แยก In-Sample / Out-of-Sample บน `MNQ` 28 เดือน:
- **🏆 Champion A (2-Setup NY: `ORB15+ON+ValMig+TightORB` + `ValMig Imbalance` → Hold EOD, `n=146`):** **`RR 2.48`**, **`PF 1.94`** *(IS `1.74` → **OOS `2.15`**)*, กำไร **`+$25,774`** (`p = 0.0036`), ดันอัตราสอบผ่าน LucidDaily 10k MC พุ่งเป็น **`90.9%` (`50K`)** และ **`93.4%` (`150K`)**!
- **🥈 Sniper B (`ORB15+ON+ValMig+TightORB+StrongFlow`, `n=46`):** Pure EOD ได้ **`WR 52.2%`**, **`RR 2.53`**, **`PF 2.76`** *(OOS **`2.85`**)* | แบบ `VWAP Trail` ได้ **`WR 58.7%`**, `RR 1.90`, `PF 2.71` | แบบ `BE@0.8R` ได้ `WR 63.0%*` (`PF 3.10`, OOS `3.07`)

![NY-Session MNQ WR vs RR Efficient Frontier & Champions](results/figures/10_ny_mnq_wr_rr_frontier_and_champions.png)

### 🧠 วิจัยเฉพาะ NY AM (`09:30–12:00 ET`) ความถี่ `3–5 ไม้/สัปดาห์`: LTF (`1m/3m`) 7 แนวทาง + Walk-Forward ML

- **ไม่รอด OOS ที่ `3–8/สัปดาห์`:** `1m Squeeze` (`PF 0.59`), `ICT Silver Bullet` (`PF 0.89`), `1m VWAP Pullback` (`PF 0.97`), `ICT Sweep+FVG` (`PF 1.00`)
- **รอดจริงทั้ง `VAL` และ `UNTOUCHED TEST`:**
  - **Walk-Forward ML Ensemble (`Top 12%`, `3.04/สัปดาห์`):** `WR 44.4%`, **`RR 2.24`**, **`PF 1.79`** (`VAL 1.73` / **`TEST 1.87`**, `p = 0.0040`) | `Top 20%` (`4.41/สัปดาห์`): **`RR 2.33`**, **`PF 1.59`** (`TEST 1.77`)
  - **สูตรคนเทรด 5 ข้อที่ถอดจาก ML (`Human D2 3m Near-VWAP Launch`, `3.7/สัปดาห์`, `n=304`):** `WR 40.1%`, **`RR 2.13–2.22`**, **`PF 1.43–1.49`** (`p = 0.0032`), ลดเวลาสอบ LucidDaily `50K` จาก ~5 เดือนเหลือ **~11 สัปดาห์** (`72.8%` pass)!

![NY AM LTF Paradigms, Walk-Forward ML & LucidDaily](results/figures/11_ny_am_ltf_paradigms_and_ml_frontier.png)

### 🏆 งานวิจัยมาสเตอร์เฉพาะ `MNQ` NY AM (`577` วันไร้ช่องโหว่, `784,910` แท่ง 1m) — ปลดล็อก `+15–20R/เดือน` & สอบ `LucidDaily / Topstep`

อุดช่องโหว่ปฏิทินครบ 28 เดือนเต็ม (`r = 0.99420` vs Real CME `NQ=F`) แยก **`TRAIN` (`14.0m`) | `VAL` (`6.7m`) | `UNTOUCHED TEST` (`6.8m`, มิ.ย.–ธ.ค. 2026)** อย่างเด็ดขาด:
- **🔥 สายคนเทรดล้วนไม่พึ่ง ML (`M3`: 4-Engine `ORB15+ON 3m` + `ORB10+ON 5m` + `3m Sweep` + `3m Near-VWAP` + `Half-Unit Pyramid`, `3 Slots`, Lock `-3.5R`):** ทำได้จริง **`+18.4R/เดือน`** (**`Median +20.4R/เดือน`**, `4/7` เดือน `>= +20R`!) บน `UNTOUCHED TEST` (`PF 1.66`, `RR 3.82`, `OOS p = 0.00055`) และเมื่อใช้ **Volatility-Matched Sizing (`1R = $75 / $110 / $165`)** สอบผ่าน `LucidDaily 50K` **`67.7%`** / `Topstep 50K` **`69.4%`** (`8.0–8.6 สัปดาห์`)! *(รุ่นบาลานซ์ `M2` 2-Slot ทำ `+15.3R/เดือน` TEST และผ่าน `Topstep 50K` ถึง **`70.9%`**!)*
- **🥇 สายอัตราสอบผ่านสูงสุด (`M4b`: Expanding-Window Walk-Forward 3-Model ML `Top 20%` + Conviction `0.85R–1.75R`, 1-Slot):** `VAL AUC 0.5648` → `TEST AUC 0.5545`, `TEST +8.8R/เดือน` (`PF 1.76`, `Sharpe 2.84`, กำไร **`11/14` เดือน OOS** โดยเดือนแย่สุดแค่ `-5.06R`!), สอบผ่าน **`LucidDaily & Topstep 50K` สูงถึง `84.6%`** (`8.2 สัปดาห์`) และ **`100K / 150K` ถึง `79.5%`**!

![MNQ-Only NY AM Prop Master Study & Chart 12](results/figures/12_mnq_ny_am_high_r_and_prop_master.png)

### 📖 งานวิจัยตรวจสอบตำรา `Orderflow by PPnoFlow` (`1,484` ไม้ Order Flow vs `2,251` ไม้ Level-Only)

แปลงกฎใน `orderflow_by_ppnoflow.md` (`68% VP` + `30m TPO/IB` + `Naked POC/LVN` + `Absorption / True CVD Divergence / Exhaustion / Stacked Imbalance`) ทดสอบแบบ Zero-Lookahead บน **`MNQ` 28 เดือน (`n=667`)**, **`MGC` 28 เดือน (`n=772`)** และ **`BTCUSDT` True Exchange L1 (`n=45`)**:
- **เทรดตามตำราตรงๆ ครบ 4 ท่า (หลัง `10:30 ET`):** ขาดทุนสุทธิทุกตลาด (`MNQ PF 0.95 / -19.8R`, `MGC PF 0.80 / -90.9R`, `BTC_L1 PF 0.50 / -13.6R`, ผ่าน Lucid 50K เพียง `2%–10%`) เพราะ `77%` เป็นท่าสวนเทรนด์โดยไม่มีตัวกรองเทรนด์ใหญ่ (`Daily EMA-20`)
- **หลักฐาน Order Flow Ablation:** บน `MNQ` การยืนยันด้วย Order Flow ลดขาดทุนจาก `-52.4R → -19.8R`, ลด Max DD เกือบครึ่ง (`-68.9R → -37.6R`) และดัน `OOS PF` จาก `0.82 → 1.03`
- **เพชรเม็ดงามที่ชนะทั้ง IS & OOS จริง:** ท่า **`Prior LVN Rejection + Order Flow` บน `MNQ` (`n=98`)** ได้ **`WR 50.0%`**, **`RR 1.43`**, **`PF 1.43`**, **`+20.4R`** (`IS PF 1.54` → **`OOS PF 1.34`**, `p = 0.0583`)!

![Orderflow by PPnoFlow 1,484-Trade Audit Dashboard](results/figures/13_ppnoflow_textbook_orderflow_audit.png)

---

## 📚 หลักสูตรสอนเทรดกองทุนฟิวเจอร์สด้วย Order Flow & AMT (7 บทเรียนฉบับจับมือทำ)

เราเรียบเรียงความรู้และข้อค้นพบทั้งหมดจากข้อมูลจริงเป็นบทเรียนภาษาไทยที่ **ละเอียดลึกถึงแก่นสถาบัน แต่อ่านเข้าใจง่ายเหมือนมีพี่เลี้ยงนั่งสอนข้างจอ**:

1. 📘 **[บทที่ 1: รากฐาน Auction Market Theory (AMT) — เข้าใจตลาดแบบสถาบัน](course/01_AMT_Foundation_เข้าใจตลาดแบบสถาบัน.md)**
   - กลไกการประมูลสองทาง (Two-Way Auction), วิธีอ่าน `POC`, `70% Value Area (VAH/VAL)`, `HVN vs LVN`, `Initial Balance (IB)` และ `Developing RTH VWAP` รวมถึงการแยกสภาวะตลาด `Balance` vs `Imbalance`
2. 🔬 **[บทที่ 2: เจาะลึก Order Flow Microstructure — เอ็กซเรย์ไส้ในแท่งเทียน](course/02_OrderFlow_อ่านแรงซื้อขายจริงในแท่งเทียน.md)**
   - ความแตกต่างระหว่าง `Passive Limit Orders` (กำแพงหยุดราคา) กับ `Aggressive Market Orders` (ค้อนขยับราคา), การอ่าน `Volume Delta`, `Delta Z-Score`, `Session CVD`, `Passive Absorption` และหลักฐานวิจัย **Ablation Proof** บนข้อมูลจริง 87,840 แท่ง 1 นาที (`r = 0.8005`, ความแม่นยำทิศทาง `81.9%–82.6%`)
3. ⚔️ **[บทที่ 3: คัมภีร์ 3 ท่าไม้ตาย (The 3 Institutional Playbook Setups)](course/03_The_3_Playbook_Setups_ท่าไม้ตายทำกำไร.md)**
   - กฎครบทุกข้อของท่า `IMBALANCE_BREAKOUT_DRIVE` (`PF 1.51`), `FAILED_AUCTION_ABSORPTION` (`PF 1.25`) และ `80P_VA_ROTATION` พร้อมความลับการบริหารไม้รันเนอร์ด้วย **`-0.12R Breathing Room`**
4. 🛡️ **[บทที่ 4: คณิตศาสตร์การสอบกองทุนฟิวเจอร์ส (Prop Firm Survival Engineering 2026)](course/04_Prop_Firm_Survival_คณิตศาสตร์สอบกองทุนให้ผ่านและถอนเงินจริง.md)**
   - แฉกับดักพอร์ต `$50,000` (เงินจริงคือ `$2,000 MLL`), เปรียบเทียบ `EOD Trailing Drawdown` vs `Intraday Trailing Drawdown`, กฎ `Consistency 50%–55%` และสูตรคำนวณสัญญา Micro Futures
5. 📊 **[บทที่ 5: เจาะลึกสถิติ Backtest จริง 165 ไม้ & บทเรียนจากสิ่งที่ล้มเหลว](course/05_Backtest_Deep_Dive_เจาะลึกสถิติจริงกว่า100ไม้.md)**
   - ผลทดสอบ Walk-Forward Out-of-Sample, การกระจายตัวของ `R-Multiple` & `MAE/MFE`, สถิติรายสินค้า (`MGC`, `MCL`, `MNQ`, `MES`) และข้อห้ามสำคัญจากสิ่งที่ทดสอบแล้วขาดทุนจริง
6. ⏱️ **[บทที่ 6: คู่มือเทรดจริงหน้างานตามเวลาประเทศไทย (Step-by-Step Checklist)](course/06_Step_by_Step_Execution_Checklist_คู่มือเทรดจริงหน้างานเวลาไทย.md)**
   - ตารางเวลาเทรดสำหรับคนไทย (ทั้งฤดูร้อน DST และฤดูหนาว), การตั้งค่ากราฟจริง, **ใบเช็คลิสต์ 7 ข้อก่อนกดเทรด** และแผนปั้นพอร์ต 90 วันสู่การถอนเงินจริง
7. 🏆 **[บทที่ 7: เจาะลึกผลสอบ LucidDaily 50K vs 100K vs 150K (จำลอง 20 พอร์ต/ขนาด & 10,000-Path MC)](course/07_LucidDaily_50K_100K_150K_เจาะลึกผลสอบ20พอร์ต.md)**
   - ผ่าความต่างระหว่าง `50K`, `100K`, `150K` ทั้งกฎ `Target/MLL`, ผลของ Micro Contract Granularity (`50/50 Scale-Out`), กรณีศึกษาพอร์ตคู่เทียบ `#01/#04/#12/#14/#18`, ผลกระทบ `EOD` vs `Intraday` และแผนขยายพอร์ตสูงสุด `5 Funded Accounts`

---

## 📈 ภาพรวมผลการวิเคราะห์เชิงลึก (Visual Research Gallery)

### 1. ผ่าโครงสร้างไม้เทรดจริง: AMT Volume Profile + Developing VWAP + Order Flow CVD
![ผ่าโครงสร้างไม้เทรดจริงบน MES](results/figures/02_amt_volume_profile_anatomy.png)

### 2. ประสิทธิภาพแยกตาม 3 ท่าเทรด และ 4 สัญญา CME Micro Futures
![ประสิทธิภาพแยกตามท่าเทรดและสินค้า](results/figures/03_setup_and_instrument_breakdown.png)

### 3. การจำลอง 10,000-Path Monte Carlo เปรียบเทียบอัตราสอบผ่านกองทุนปี 2026
![ผลจำลอง Monte Carlo กองทุนฟิวเจอร์ส](results/figures/04_prop_firm_monte_carlo.png)

### 4. การสอบเทียบ L1 Taker Order Flow (87,840 แท่ง) & พิสูจน์ความต่างเมื่อใช้ Sub-Bar Order Flow
![การสอบเทียบ L1 Order Flow และ Ablation Proof](results/figures/05_orderflow_ablation_and_calibration.png)

### 5. การกระจายตัวของกำไร/ขาดทุน (R-Multiple) และพฤติกรรม MAE vs MFE
![การกระจายตัว R-Multiple และ MAE vs MFE](results/figures/06_r_distribution_and_mae_mfe.png)

### 6. เส้น Equity Curve พอร์ตจำลอง 20 พอร์ตต่อขนาด: LucidDaily 50K vs 100K vs 150K
![เส้น Equity Curve 20 พอร์ตต่อขนาด LucidDaily](results/figures/08_lucid_20_accounts_equity_grid.png)

---

## 🗂️ โครงสร้างโปรเจกต์ (Repository Architecture)

```text
futures-amt-orderflow-lab/
├── README.md                              # ภาพรวมงานวิจัย สรุปสถิติ และสารบัญหลักสูตร
├── requirements.txt                       # ไลบรารี Python สำหรับรันงานวิจัยและชุดทดสอบ
├── run_all_research.py                    # สคริปต์หลักรัน Backtest 165 ไม้, Monte Carlo และสร้างกราฟ 01–06
├── course/                                # หลักสูตรสอนเทรดภาษาไทยอย่างละเอียด 7 บทเรียน
│   ├── 01_AMT_Foundation_เข้าใจตลาดแบบสถาบัน.md
│   ├── 02_OrderFlow_อ่านแรงซื้อขายจริงในแท่งเทียน.md
│   ├── 03_The_3_Playbook_Setups_ท่าไม้ตายทำกำไร.md
│   ├── 04_Prop_Firm_Survival_คณิตศาสตร์สอบกองทุนให้ผ่านและถอนเงินจริง.md
│   ├── 05_Backtest_Deep_Dive_เจาะลึกสถิติจริงกว่า100ไม้.md
│   ├── 06_Step_by_Step_Execution_Checklist_คู่มือเทรดจริงหน้างานเวลาไทย.md
│   └── 07_LucidDaily_50K_100K_150K_เจาะลึกผลสอบ20พอร์ต.md
├── data/
│   ├── fetch_market_data.py               # สคริปต์ดึงข้อมูล CME Futures (5m/2m/1m) และ L1 Taker Delta Archive
│   ├── calibration_report.json            # ผลสอบเทียบ Sub-Bar BVC+CLV กับ True Exchange L1 Taker Delta
│   └── raw/                               # ข้อมูลราคาฟิวเจอร์สจริงแบบบีบอัด (.csv.gz) สำหรับรันซ้ำแบบ Offline ได้ทันที
├── src/
│   ├── instruments.py                     # สเปกสัญญา CME Micro (MES, MNQ, MGC, MCL) และกฎกองทุน + LucidDaily 50K/100K/150K
│   ├── volume_profile.py                  # เอนจินคำนวณ 70% Value Area (POC, VAH, VAL, HVN/LVN), IB และ RTH VWAP
│   ├── orderflow.py                       # เอนจินสกัด 1m/2m Sub-Bar Order Flow Delta, CVD, Absorption & Divergence (Zero-bfill)
│   ├── strategy_amt.py                    # ลอจิกสัญญาณ 3 ท่าไม้ตาย AMT + Order Flow (Zero Lookahead)
│   ├── backtester.py                      # เอนจินจำลองการจับคู่ออเดอร์ระดับแท่งย่อย 1m/2m (Pessimistic Stop-First)
│   ├── prop_simulator.py                  # เครื่องจำลองกฎ EOD / Intraday Trailing Drawdown & 10,000-Path Monte Carlo
│   ├── lucid_daily_study.py               # ระบบวิจัยเปรียบเทียบ LucidDaily 50K/100K/150K (20 พอร์ต/ขนาด + 10k MC + กราฟ 07–08)
│   ├── export_to_gsheets.py               # สคริปต์ส่งออกสมุดบันทึก Backtest & LucidDaily Study ไปยัง Google Sheets
│   └── charts.py                          # ระบบสร้างกราฟวิเคราะห์ระดับสถาบันทั้ง 6 ภาพหลัก
├── results/
│   ├── trades_cme_backtest.csv            # บันทึกไม้เทรดจริงครบทั้ง 165 ไม้พร้อมค่าพารามิเตอร์ทุกคอลัมน์
│   ├── trades_cme_subbar_highres.csv      # บันทึก 86 ไม้ในช่วงที่มีข้อมูล 1m/2m Sub-Bar Order Flow ความละเอียดสูง
│   ├── lucid_daily_20_accounts_eod.csv    # บันทึกผลสอบรายพอร์ต 60 พอร์ต (20x3 ขนาด) โหมด EOD Trailing
│   ├── lucid_daily_20_accounts_intraday.csv # บันทึกผลสอบรายพอร์ต 60 พอร์ต (20x3 ขนาด) โหมด Intraday Trailing
│   ├── lucid_daily_20_accounts_full60d_eod.csv # บันทึกผลสอบ Stress Test 60 พอร์ตบนข้อมูลเต็ม 60 วัน
│   ├── lucid_daily_study_summary.json     # รายงานสถิติเชิงลึก LucidDaily 50K/100K/150K
│   ├── summary_metrics.json               # รายงานสถิติเชิงลึกหลักในรูปแบบ JSON
│   └── figures/                           # กราฟวิเคราะห์ความละเอียดสูง 01–08 (.png)
└── tests/
    └── test_engine.py                     # ชุดทดสอบ Pytest ยืนยัน Value Area 70%, Zero-Lookahead และกฎ LucidDaily
```

---

## 🚀 วิธีรันทดสอบซ้ำด้วยตัวเอง (Quickstart & Reproducibility)

```bash
# 1. ติดตั้งไลบรารีที่จำเป็น
pip install -r requirements.txt

# 2. รันชุดทดสอบความถูกต้องของคณิตศาสตร์ Volume Profile, Zero-Lookahead และกฎ LucidDaily
python3 -m pytest -v tests/test_engine.py

# 3. รันระบบวิจัยหลัก (สอบเทียบ L1 Order Flow + Backtest 165 ไม้ + Monte Carlo 10,000 รอบ + สร้างกราฟ 01–06)
python3 run_all_research.py

# 4. รันงานวิจัยเปรียบเทียบ LucidDaily 50K vs 100K vs 150K (20 พอร์ต/ขนาด + 10,000 MC + กราฟ 07–08)
python3 src/lucid_daily_study.py

# 5. รันงานวิจัยเจาะจง MNQ vs 1x Mini NQ 28 เดือน (211 ไม้ Imbalance / 435 ไม้ Generic + กราฟ 09)
python3 src/mnq_only_study.py

# (ทางเลือก) ส่งออกผลลัพธ์ไปยัง Google Sheets
python3 src/export_to_gsheets.py --spreadsheet-id <YOUR_SPREADSHEET_ID>
```

---

> **ข้อจำกัดความรับผิดชอบ (Disclaimer):** โปรเจกต์นี้จัดทำขึ้นเพื่อการศึกษาเชิงปริมาณ (Quantitative Market Microstructure Research) และการฝึกฝนทักษะบริหารความเสี่ยงในการสอบกองทุนฟิวเจอร์สเท่านั้น ผลการทดสอบย้อนหลังแม้จะคำนวณอย่างเข้มงวดบนข้อมูลจริงและหักค่าธรรมเนียมแล้ว ไม่ได้การันตีผลตอบแทนในอนาคต ผู้เทรดควรฝึกซ้อมในบัญชีจำลอง (Sim/Replay) จนชำนาญก่อนลงสนามจริงเสมอ
