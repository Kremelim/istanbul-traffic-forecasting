# COMP450 Artificial Intelligence — Short-Term Traffic Density Prediction & Road Investment Prioritization in Istanbul

## Two-Stage Architecture & Visual Highlights

```mermaid
flowchart LR
    IBB["36-Month İBB Hourly Traffic (210,432 Rows)"] --> ETL["Leakage-Free ETL + Outage Masking (93.97% Valid)"]
    ERA5["Open-Meteo ERA5 Weather (0 Missing)"] --> ETL
    CAL["9-Regime Turkish Bayram & MEB Calendar"] --> ETL
    ETL --> S1["Stage 1: Direct 1h / 24h Forecasting (GBDT, LSTM/GRU + TreeSHAP)"]
    S1 --> S2["Stage 2: 2026 KGM Road Prioritization Index (11/11 Istanbul Projects)"]
```

<table>
  <tr>
    <td align="center"><img src="report/figures/fig04_corridor_map_istanbul.png" alt="Istanbul Corridors Map" /><br/><b>Core Istanbul Highway Corridors &amp; Sensor Coverage</b></td>
    <td align="center"><img src="report/figures/fig08_acf_autocorrelation_168h.png" alt="168h Autocorrelation" /><br/><b>168h Weekly Lag Beats 24h Lag Across All Corridors</b></td>
  </tr>
  <tr>
    <td align="center"><img src="report/figures/fig10_holiday_bayram_school_comparison.png" alt="Turkish Bayram & School Regimes" /><br/><b>9-Regime Turkish Calendar Impact (-34% Bayram Volume)</b></td>
    <td align="center"><img src="report/figures/fig16_kgm_engineering_and_istanbul_bridge.png" alt="KGM 2026 Istanbul Highway Bridge" /><br/><b>2026 KGM Engineering Audit &amp; 11/11 Istanbul Corridor Mapping</b></td>
  </tr>
</table>

---


**Course:** COMP450 — Artificial Intelligence  
**Team Members:** Kerem Ataç (`042201043`), Muhammed Alperen Özdemir (`042506004`)  
**Current Milestone:** Term Project — Iteration #2 (Submitted December 4, 2026) → Aligned for Iteration #3 Modeling

---

## Project Overview & Unified Two-Stage Architecture

This project combines open Istanbul mobility data, meteorological reanalysis, official Turkish holiday/school calendars, and Istanbul's 2026 public highway investment portfolio into a single, leakage-free **Istanbul-focused two-stage AI system**:

1. **Stage 1 — Core ML/DL Short-Term Traffic Forecasting Engine (COMP450 Benchmark):**
   - **Data:** 36 post-pandemic months (**2022–2024**) of hourly **İBB Open Data Portal** traffic sensor aggregates (`AVERAGE_SPEED`, `MINIMUM_SPEED`, `MAXIMUM_SPEED`, `NUMBER_OF_VEHICLES`) fused with hourly **Open-Meteo ERA5 weather** and a 9-regime **Turkish Bayram & MEB School-Term calendar**.
   - **Iteration #2 Verified Panel:** `210,432` corridor-hours (`26,304` hours × `8` core urban corridors across Bosphorus bridges, D-100, and TEM; `197,746` valid observations, `93.97%` coverage).
   - **Iteration #3 Expansion Panel:** Expanded from `8` → **`14` verified İBB corridors** (adding 6 active outer-Istanbul corridors covering every 2026 Istanbul KGM road project).
   - **Research Questions:**
     - **RQ1 (Forecast Accuracy):** Direct `1h` and `24h` hourly speed (primary) and vehicle-count (secondary) forecasting across Istanbul corridors, plus aggregated daily corridor load.
     - **RQ2 (Explainability):** Ranking lag, calendar/Bayram, MEB school-term, and weather importance via exact **TreeSHAP**, grouped feature ablations, and standardized Lasso coefficients.
     - **RQ3 (Classical ML vs. Deep Learning):** Fair chronological comparison across seasonal baselines, Linear/Ridge/Lasso, Decision Tree/RF/SVR/HistGB/XGBoost/LightGBM, and MLP/LSTM/GRU.

2. **Stage 2 — Downstream Infrastructure Decision Support (11 Istanbul 2026 KGM Road Projects):**
   - **Data:** Narrowed from the national 530-row SBB 2026 Public Investment Program + KGM 2025 traffic file (`kgm_projects_final_with_traffic.csv`) strictly to the **11 verified Istanbul KGM road projects** (`data/kgm_istanbul_2026_projects.csv`), fixing non-road TRT artifacts, Million TL currency units, symbolic `iz ödenek` (`10,000 TL`) flags, and completing `11/11` highway-to-İBB geohash mappings (closing the `5/11` missing raw KGM traffic gap, including *TEM Ümraniye Kavşağı Altgeçit*).
   - **Methodological Guardrail:** All ML/DL training stays strictly on the `200,000+` hourly İBB panel (never training a supervised model on `n = 11` projects). Instead, Stage 1's forecasted daily corridor congestion (`% hours < 50 km/h`), mean/peak speeds, and probe load feed a transparent **Corridor Pressure & Project Urgency Priority Index** alongside total cost and 2026 funding status.

---

## Repository Structure

```text
istanbul-traffic/
├── README.md                                  # This project overview & workflow guide
├── literature/
│   ├── literature-review.md                   # Full-text verified review of 22 peer-reviewed studies
│   ├── pdf-checklist.md                       # Audit checklist for all 22 downloaded PDFs
│   └── pdfs/                                  # Full-text peer-reviewed PDFs (01_ through 22_)
├── data/
│   ├── ibb_corridors_raw.parquet              # 8 core Istanbul corridors (2022–2024, 36 months)
│   ├── ibb_resource_manifest.csv              # Download & row-count audit for 36 monthly İBB CSVs
│   ├── ibb_traffic_index.csv                  # Daily citywide Istanbul Traffic Index (supplementary)
│   ├── ibb_traffic_announcements.csv          # İBB TMC traffic incidents/works feed (supplementary)
│   ├── kgm_projects_final_with_traffic.csv    # Raw 530-row national 2026 KGM + OSM + traffic dataset
│   ├── kgm_istanbul_2026_projects.csv         # Clean 11-project Istanbul KGM table (11/11 İBB mapped)
│   └── kgm_istanbul_2026_highway_links.csv    # Clean exploded 27-row project × highway link table
├── scripts/
│   ├── fetch_ibb_local.py                     # Local Turkish-IP chunked İBB fetcher (core=8, expanded=14)
│   └── prepare_istanbul_kgm.py                # Reproducible builder for Istanbul-only 2026 KGM tables
├── notebooks/
│   └── 01_dataset_descriptive_stats_and_eda.ipynb  # Google Colab EDA, Audit & Visualization notebook
└── report/
    ├── COMP450_Iteration2_Report.pdf          # Primary Blackboard submission PDF (17 pp., 16 figures)
    ├── COMP450_Iteration2_Report.docx         # Editable Word copy of Iteration #2 report
    ├── COMP450_Literature_Review_Appendix.pdf # Optional full-text 22-paper literature appendix PDF
    ├── COMP450_Literature_Review_Appendix.docx
    ├── COMP450_Project_Report.md              # Master Markdown source of Iteration #2 report
    ├── 01_dataset_descriptive_stats_and_eda_executed.ipynb  # Verified executed Colab run (20/20 cells)
    ├── figures/                               # 16 publication-ready 300-DPI PNG figures
    └── tables/                                # 12 summary CSV/JSON audit & descriptive stat tables
```

---

## Key Verified Corridors (8 Core + 6 KGM Expansion = 14 Total)

| Tier | Geohash | Corridor Name | Highway | Linked Istanbul KGM 2026 Projects |
|---|---|---|---|---|
| **Core (Iter #2)** | `sxk9s8` | 15 July Martyrs Bridge | `O1` | `2014E04-2003` (secondary) |
| **Core (Iter #2)** | `sxk9v2` | FSM Bridge | `O2` | `1993E04-335`, `2026E04-281185` (secondary) |
| **Core (Iter #2)** | `sxk9s5` | D-100 Mecidiyeköy | `D100` | Central urban D-100 benchmark |
| **Core (Iter #2)** | `sxk965` | D-100 Haliç / Cevizlibağ | `D100` | Central urban D-100 benchmark |
| **Core (Iter #2)** | `sxk9jr` | D-100 Uzunçayır / Kadıköy | `D100` | Asian-side D-100 benchmark |
| **Core (Iter #2)** | `sxk985` | TEM Mahmutbey / Bağcılar | `O2` | European-side TEM benchmark |
| **Core (Iter #2)** | `sxk9wp` | TEM Kavacık / Ümraniye | `O2` | **`2026E04-281185`** (*TEM Ümraniye Altgeçit*) |
| **Core (Iter #2)** | `sxk9q8` | TEM Ataşehir / Çamlıca | `O2` | `2014E04-2003`, `2026E04-281185` (secondary) |
| **Expansion (Iter #3)** | `sxk9fc` | Hasdal Junction | `O2 / D020` | **`1993E04-335`** (*Hasdal–Kemerburgaz–Yassıören*) |
| **Expansion (Iter #3)** | `sxkc2g` | Çekmeköy / Şile Yolu | `D020` | **`2014E04-2003`**, **`2013E04-208105`** |
| **Expansion (Iter #3)** | `sxk367` | Büyükçekmece | `D100 / D569` | **`2022E04-207854`**, **`2019E04-208262`**, **`2022E04-208301`** |
| **Expansion (Iter #3)** | `sxk1b9` | Kınalı / Silivri Gateway | `O3 / D100` | **`2017E04-207907`**, **`2019E04-208134`** |
| **Expansion (Iter #3)** | `sxk6nt` | Arnavutköy / Kuzey Marmara | `O7 / D020` | **`2013E04-1771`** (*Kanal İstanbul Bağlantı Yolları*) |
| **Expansion (Iter #3)** | `sxkb6g` | Tuzla / Eastern Gateway | `D100 / O4` | **`2022E04-208211`** (*Tuzla Deresi & regional bridges*) |

---

## Quick Commands

```powershell
# 1. Regenerate clean Istanbul-only 2026 KGM tables (11 projects + 27 highway links)
uv run --with pandas python scripts/prepare_istanbul_kgm.py

# 2. Fetch Iteration #2 core 8 corridors (already cached in data/ibb_corridors_raw.parquet)
uv run --with pandas --with pyarrow --with requests python scripts/fetch_ibb_local.py --corridor-set core

# 3. Fetch Iteration #3 expanded 14 corridors (8 core + 6 KGM project corridors -> data/ibb_corridors_expanded_raw.parquet)
uv run --with pandas --with pyarrow --with requests python scripts/fetch_ibb_local.py --corridor-set expanded
```
