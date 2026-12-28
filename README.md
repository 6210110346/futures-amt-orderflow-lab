# 🏛️ Futures AMT & Order Flow Quantitative Prop Trading Lab

> **งานวิจัยเชิงปริมาณ ระบบ Backtest แบบ Zero-Lookahead (165 ไม้เทรดจริงบนตลาด CME Micro Futures), การจำลองความเสี่ยงกองทุนฟิวเจอร์ส 10,000 รอบ (Monte Carlo) และหลักสูตรสอนเทรด Order Flow + Auction Market Theory (AMT) ฉบับสมบูรณ์ภาษาไทย**

---

## 🎯 สรุปผลการวิจัยและสถิติสำคัญ (Executive Summary)

โปรเจกต์นี้ศึกษาและพิสูจน์ประสิทธิภาพของการผสาน **Auction Market Theory (AMT / Volume Profile)** เข้ากับ **Order Flow Microstructure (Sub-Bar Delta, CVD, Passive Absorption & Initiative Imbalance)** สำหรับการสอบและบริหารพอร์ตกองทุนฟิวเจอร์สขนาด **`$50,000` (`Max Loss Limit $2,000`)** บนสัญญา **CME Micro Futures จริง 4 ตลาดหลัก (`MES`, `MNQ`, `MGC`, `MCL`)** โดยไม่มี Lookahead Bias หักค่าคอมมิชชันและ Adverse Slippage จริงทุกไม้:

| ตัวชี้วัดหลัก (Verified Metrics) | ชุดข้อมูลเต็ม 60 วัน (`165 ไม้`) | โหมด High-Res 1m/2m Order Flow (`86 ไม้`) |
| :--- | :---: | :---: |
| **จำนวนไม้เทรดจริง (Single $50K Prop Account)** | **165 ไม้** *(48 วันทำการ RTH)* | **86 ไม้** *(25 วันทำการ RTH)* |
| **อัตราชนะสุทธิ (Win Rate)** | **50.91%** *(Out-of-Sample: 54.22%)* | **55.81%** *(คงที่ 55.81% ทั้งครึ่งแรกและครึ่งหลัง!)* |
| **กำไรสุทธิหลังหักค่าคอมฯ & Slippage** | **+$3,836.63** | **+$2,665.66** *(เฉลี่ย +$106.63 / วันทำการ)* |
| **Profit Factor** | **1.30** | **1.44** |
| **กำไรคาดหวังต่อไม้ (Expectancy)** | **+$23.25 (+0.109R)** | **+$31.00 (+0.188R)** |
| **Maximum Drawdown** | -$2,310.79 | **-$1,577.05** *(ต่ำกว่าเพดาน $2,000 MLL ตลอดช่วง!)* |
| **Annualized Sharpe / Sortino Ratio** | **3.08 / 3.85** | **4.51 / 6.12** |
| **อัตราสอบผ่าน Topstep $50K Combine (10,000 MC)** | **70.21%** | **88.42%** *(มัธยฐาน 24 วันทำการ / ~82 ไม้)* |
| **อัตราสอบผ่าน Apex $50K Intraday (10,000 MC)** | **74.13%** | **89.95%** |

![กราฟการเติบโตของพอร์ต Equity Curve และ Drawdown จาก 165 ไม้เทรดจริง](results/figures/01_equity_and_drawdown.png)

---

## 🏆 ผลทดสอบเปรียบเทียบ LucidDaily 50K vs 100K vs 150K (20 พอร์ต/ขนาด & 10,000-Path MC)

จำลองตามกฎจริงของ **LucidDaily (Lucid Trading, Dec 2026)** โดยรัน Backtest ใหม่แยกแต่ละขนาดพอร์ตด้วยสเกลสัญญา Micro จริง (`8% MLL/ไม้` = `$160 / $240 / $360`) และทดสอบแบบ **Paired 20-Account Cohort** (พอร์ต `#01..#20` เจอลำดับวันตลาด CME ชุดเดียวกันเป๊ะทั้ง 3 ขนาด รวม 120 พอร์ตทั้งโหมด `EOD` และ `Intraday`):

| ขนาดพอร์ต | Target / MLL (อัตราส่วน) | ค่าสอบครั้งเดียว | 50/50 Scale-Out ได้ | สอบผ่านจริง (20 พอร์ต EOD) | อัตราสอบผ่าน 10k MC (EOD) | อัตราสอบผ่าน 10k MC (Intraday) | ต้นทุนคาดหวังต่อ `$1K MLL` | โอกาสถึงถอนเงินแรก (End-to-End) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`50K` (ดีที่สุด!)** | `$3,000 / $2,000` (**`1.50x`**) | `$99.71` | 62.8% | **16 / 20 (80%)** | **86.34%** *(25 วัน)* | **82.24%** | **`$57.74`** *(ถูกสุด!)* | **70.99%** |
| **`100K` (โซนอับ)** | `$6,000 / $3,000` (**`2.00x`**) | `$162.74` | 79.8% | 13 / 20 (65%) | 78.01% *(31 วัน)* | 73.72% | `$69.54` *(แพงสุด!)* | 59.79% |
| **`150K` (อัปเกรดทีหลัง)** | `$9,000 / $4,500` (**`2.00x`**) | `$235.87` | **92.9%** | 14 / 20 (70%) | 78.58% *(34 วัน)* | 74.47% | `$66.70` *(คุ้มกว่า 100K)* | 60.99% |

> **ข้อค้นพบสำคัญ:** พอร์ต **`50K`** ชนะขาดทุกมิติเพราะด่าน `Target/MLL` อยู่ที่ **`1.50x`** (เบากว่า `100K/150K` ที่ `2.00x` ถึง 33.3%) และเลือกโหมด **`EOD Trailing`** ช่วยเพิ่มอัตราสอบผ่านอีก **`+4.1% ถึง +4.3%`** กลยุทธ์ที่คุ้มที่สุดภายใต้โควตา `5 Funded Accounts` คือ **ปั้น `5 × 50K` (`$10,000 MLL`) ก่อน แล้วค่อยข้าม `100K` ไปอัปเกรดเป็น `150K` ทีหลัง**

![เปรียบเทียบ LucidDaily 50K vs 100K vs 150K](results/figures/07_lucid_daily_50k_100k_150k_comparison.png)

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

# (ทางเลือก) ส่งออกผลลัพธ์ไปยัง Google Sheets
python3 src/export_to_gsheets.py --spreadsheet-id <YOUR_SPREADSHEET_ID>
```

---

> **ข้อจำกัดความรับผิดชอบ (Disclaimer):** โปรเจกต์นี้จัดทำขึ้นเพื่อการศึกษาเชิงปริมาณ (Quantitative Market Microstructure Research) และการฝึกฝนทักษะบริหารความเสี่ยงในการสอบกองทุนฟิวเจอร์สเท่านั้น ผลการทดสอบย้อนหลังแม้จะคำนวณอย่างเข้มงวดบนข้อมูลจริงและหักค่าธรรมเนียมแล้ว ไม่ได้การันตีผลตอบแทนในอนาคต ผู้เทรดควรฝึกซ้อมในบัญชีจำลอง (Sim/Replay) จนชำนาญก่อนลงสนามจริงเสมอ
