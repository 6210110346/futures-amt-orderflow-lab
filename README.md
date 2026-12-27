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

## 📚 หลักสูตรสอนเทรดกองทุนฟิวเจอร์สด้วย Order Flow & AMT (6 บทเรียนฉบับจับมือทำ)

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

---

## 🗂️ โครงสร้างโปรเจกต์ (Repository Architecture)

```text
futures-amt-orderflow-lab/
├── README.md                         # ภาพรวมงานวิจัย สรุปสถิติ และสารบัญหลักสูตร
├── requirements.txt                  # ไลบรารี Python สำหรับรันงานวิจัยและชุดทดสอบ
├── run_all_research.py               # สคริปต์หลักรัน Backtest, Monte Carlo และสร้างกราฟทั้งหมดในคำสั่งเดียว
├── course/                           # หลักสูตรสอนเทรดภาษาไทยอย่างละเอียด 6 บทเรียน
│   ├── 01_AMT_Foundation_เข้าใจตลาดแบบสถาบัน.md
│   ├── 02_OrderFlow_อ่านแรงซื้อขายจริงในแท่งเทียน.md
│   ├── 03_The_3_Playbook_Setups_ท่าไม้ตายทำกำไร.md
│   ├── 04_Prop_Firm_Survival_คณิตศาสตร์สอบกองทุนให้ผ่านและถอนเงินจริง.md
│   ├── 05_Backtest_Deep_Dive_เจาะลึกสถิติจริงกว่า100ไม้.md
│   └── 06_Step_by_Step_Execution_Checklist_คู่มือเทรดจริงหน้างานเวลาไทย.md
├── data/
│   ├── fetch_market_data.py          # สคริปต์ดึงข้อมูล CME Futures (5m/2m/1m) และ L1 Taker Delta Archive
│   ├── calibration_report.json       # ผลสอบเทียบ Sub-Bar BVC+CLV กับ True Exchange L1 Taker Delta
│   └── raw/                          # ข้อมูลราคาฟิวเจอร์สจริงแบบบีบอัด (.csv.gz) สำหรับรันซ้ำแบบ Offline ได้ทันที
├── src/
│   ├── instruments.py                # สเปกสัญญา CME Micro (MES, MNQ, MGC, MCL) และกฎกองทุนปี 2026
│   ├── volume_profile.py             # เอนจินคำนวณ 70% Value Area (POC, VAH, VAL, HVN/LVN), IB และ RTH VWAP
│   ├── orderflow.py                  # เอนจินสกัด 1m/2m Sub-Bar Order Flow Delta, CVD, Absorption & Divergence
│   ├── strategy_amt.py               # ลอจิกสัญญาณ 3 ท่าไม้ตาย AMT + Order Flow (Zero Lookahead)
│   ├── backtester.py                 # เอนจินจำลองการจับคู่ออเดอร์ระดับแท่งย่อย 1m/2m (Pessimistic Stop-First)
│   ├── prop_simulator.py             # เครื่องจำลองกฎ EOD / Intraday Trailing Drawdown & 10,000-Path Monte Carlo
│   └── charts.py                     # ระบบสร้างกราฟวิเคราะห์ระดับสถาบันทั้ง 6 ภาพ
├── results/
│   ├── trades_cme_backtest.csv       # บันทึกไม้เทรดจริงครบทั้ง 165 ไม้พร้อมค่าพารามิเตอร์ทุกคอลัมน์
│   ├── trades_cme_subbar_highres.csv # บันทึก 86 ไม้ในช่วงที่มีข้อมูล 1m/2m Sub-Bar Order Flow ความละเอียดสูง
│   ├── summary_metrics.json          # รายงานสถิติเชิงลึกทั้งหมดในรูปแบบ JSON
│   └── figures/                      # กราฟวิเคราะห์ความละเอียดสูง (.png)
└── tests/
    └── test_engine.py                # ชุดทดสอบ Pytest ยืนยันความถูกต้องของ Value Area 70% และ Zero Lookahead
```

---

## 🚀 วิธีรันทดสอบซ้ำด้วยตัวเอง (Quickstart & Reproducibility)

```bash
# 1. ติดตั้งไลบรารีที่จำเป็น
pip install -r requirements.txt

# 2. รันชุดทดสอบความถูกต้องของคณิตศาสตร์ Volume Profile, Zero-Lookahead และกฎ Drawdown กองทุน
python3 -m pytest -v tests/test_engine.py

# 3. รันระบบวิจัยเต็มรูปแบบ (สอบเทียบ L1 Order Flow + Backtest 165 ไม้ + Monte Carlo 10,000 รอบ + สร้างกราฟ)
python3 run_all_research.py

# (ทางเลือก) ดึงข้อมูลตลาด CME ล่าสุดใหม่จาก API
python3 data/fetch_market_data.py
```

---

> **ข้อจำกัดความรับผิดชอบ (Disclaimer):** โปรเจกต์นี้จัดทำขึ้นเพื่อการศึกษาเชิงปริมาณ (Quantitative Market Microstructure Research) และการฝึกฝนทักษะบริหารความเสี่ยงในการสอบกองทุนฟิวเจอร์สเท่านั้น ผลการทดสอบย้อนหลังแม้จะคำนวณอย่างเข้มงวดบนข้อมูลจริงและหักค่าธรรมเนียมแล้ว ไม่ได้การันตีผลตอบแทนในอนาคต ผู้เทรดควรฝึกซ้อมในบัญชีจำลอง (Sim/Replay) จนชำนาญก่อนลงสนามจริงเสมอ
