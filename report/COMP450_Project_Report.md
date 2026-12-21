# COMP450 Artificial Intelligence — Term Project (Iteration #2)
## Short-Term Traffic Density Prediction in Istanbul: Literature Review, Dataset Preparation, Descriptive Statistics & Exploratory Visualizations

**Course:** COMP450 — Artificial Intelligence  
**Team Members:** Kerem Ataç (042201043), Muhammed Alperen Özdemir (042506004)  
**Submission:** Term Project — Iteration #2  
**Date:** December 4, 2026  
**Scope of This Report:** Related Literature Review (22 Verified Peer-Reviewed References), Multi-Source Dataset Construction & Quality Audit (2022–2024), Descriptive Statistics, Exploratory Visualizations (16 Figures), and Supplementary Audit of KGM 2026 National Road Projects  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Background & Research Questions](#2-project-background--research-questions)
3. [Related Literature Review](#3-related-literature-review)
4. [Datasets & Data Preparation](#4-datasets--data-preparation)
5. [Descriptive Statistics & Visual Analysis (Istanbul, 2022–2024)](#5-descriptive-statistics--visual-analysis-istanbul-20222024)
6. [Supplementary Audit: KGM 2026 National Road Investment Dataset](#6-supplementary-audit-kgm-2026-national-road-investment-dataset)
7. [Modeling Roadmap & Next Steps](#7-modeling-roadmap--next-steps)
8. [References (APA 7th Edition)](#8-references-apa-7th-edition)

---

## 1. Executive Summary

Traffic congestion is one of Istanbul's largest daily urban challenges, affecting commuters, logistics operators, taxis, and public transport planning. This report presents the first two milestones of our COMP450 term project: **(1) a full-text review of 22 peer-reviewed studies** and **(2) the complete dataset preparation, quality audit, descriptive statistics, and visual exploration** of three years of hourly Istanbul traffic data (`2022–2024`).

**Five key takeaways from our work so far:**

1. **Clear Research Gap Confirmed:** Across 22 audited papers, existing Istanbul traffic studies either model only one location, omit weather and Turkish holiday calendars, aggregate data to daily totals, or suffer from data leakage. None cleanly compare classical machine learning against deep learning for **multi-corridor hourly speed forecasting at 1-hour and 24-hour horizons** using weather, Bayram phases, and school calendars.
2. **Clean 3-Year Multi-Corridor Dataset Built:** We assembled a complete hourly panel of **210,432 rows** (`26,304` hours × `8` key Istanbul corridors across Bosphorus bridges, D-100, and TEM), with **197,746 valid traffic observations (93.97% coverage)**, zero duplicate timestamps, zero invalid speeds, and zero missing weather hours from Open-Meteo.
3. **Critical Outages & Strong Spatial Differences Discovered:** Missing traffic hours occur as synchronized citywide İBB outages—most notably **January 2024 (~45% missing)** and **December 2024 (~28% missing)**—which must be masked rather than interpolated during model evaluation. Across corridors, **D-100 Mecidiyeköy** is the most congested (**39.7 km/h** mean; **69.2%** of hours below 50 km/h), **FSM Bridge** is the fastest (**71.9 km/h**), and **TEM Mahmutbey / Bağcılar** carries the heaviest vehicle volume (**496 vehicles/hour** on average).
4. **Weekly Cycles, School Openings, Bayram Phases & Rain Clearly Shape Traffic:** On every single corridor, **"same hour last week" (168h autocorrelation: 0.714–0.794)** predicts current speed better than **"same hour yesterday" (24h: 0.650–0.775)**. Traffic slows noticeably every **September** when MEB schools reopen, speeds up sharply on **Arife (65.3 km/h)** and **Post-Bayram days (64.9 km/h)**, drops **34% in vehicle count** during Bayram, and slows by **4.1–8.5 km/h** during rain depending on weekday vs. weekend.
5. **Istanbul-Focused Alignment With 2026 KGM Road Projects:** We audited our teammate's national **KGM 2026 Road Investment Program dataset** (`530` raw rows → `519` clean road projects), fixed unit and non-road extraction errors, diagnosed route-wide spatial-join leakage, and recovered strong engineering cost predictors (`tunnel length r = 0.76`). Following this audit, the team agreed to **drop all non-Istanbul projects** and unify both workstreams into a single **two-stage Istanbul system**: training all ML/DL traffic models strictly on high-resolution İBB hourly data (expanding from `8` → `14` verified corridors in Phase 2) and applying forecasted daily corridor load downstream to prioritize Istanbul's **11** planned/active 2026 KGM road projects (`11/11` corridor-mapped in `data/kgm_istanbul_2026_projects.csv`).

---

## 2. Project Background & Research Questions

### Motivation and Goal
Knowing in advance **where** and **when** Istanbul traffic will slow down helps drivers, delivery fleets, and municipal planners make better decisions. Using open hourly data from the **Istanbul Metropolitan Municipality (İBB)** combined with historical weather and the official Turkish calendar, our project aims to predict hourly traffic density (measured primarily by **average speed in km/h**, where lower speed means heavier congestion, alongside **distinct vehicle count** as a secondary target) **1 hour ahead** and **24 hours ahead**, as well as aggregated **daily corridor congestion load**. As a practical downstream application, we connect these corridor-level traffic forecasts to Istanbul's **11 active and planned 2026 KGM highway projects** to evaluate which road investments target the most severely strained host corridors.

### Research Questions
- **RQ1 (Forecast Accuracy):** How accurately can hourly traffic speed across key Istanbul corridors be predicted **1 hour** and **24 hours** ahead from recent traffic history, calendar patterns, and weather?
- **RQ2 (Feature Importance):** Which factors—time of day, day of week, recent traffic lags, Turkish holidays/Bayram phases, school terms, rain, temperature, or wind—contribute most to accurate predictions?
- **RQ3 (Classical ML vs. Deep Learning):** Do flexible tree ensembles (Random Forest, Gradient Boosting) and neural networks (MLP, LSTM/GRU) clearly beat regularized linear models (Ridge, Lasso) and simple seasonal baselines across both horizons? In other words, when is classical machine learning enough, and when does deep learning pay off?

---

## 3. Related Literature Review

To ground our methodology in real evidence, we reviewed **22 peer-reviewed publications** in full text (`[1]`–`[22]`) alongside the İBB Open Data Portal documentation (`[23]`). Rather than listing every paper individually, the literature organizes cleanly into **four practical themes**.

### Theme 1: Prior Istanbul Traffic Studies (`[1]`–`[5]`, `[19]`, `[20]`)
Several recent papers use Istanbul's İBB traffic feeds, proving that local prediction is feasible—while also exposing common pitfalls to avoid:
- **Single-location & leakage risks:** Utku (2023) `[1]` modeled one Bağcılar motorway junction (2020) using a 3-hour speed window and reported strong CNN-RNN accuracy (`MAE 4.18 km/h`), but scaled data before train/test splitting and kept 595 duplicate 2020 rows. Subaşı (2025) `[3]` scanned 2,462 geohashes but modeled only one Pendik/Tuzla cell with GWO-XGBoost vs. LSTM without clearly confirming target shifting or exclusion of same-hour speeds. Aydın et al. (2021) `[4]` modeled vehicle counts across 20 geohashes, but opened the CSV in Excel (truncating at 1,048,575 rows) and used *same-hour* neighboring counts (spatial leakage).
- **Strong temporal lags & calendar signals:** Oluğ et al. (2024) `[2]` built a 2,451-node Istanbul traffic graph and showed that adding just two lags (**1 hour ago** and **1 week ago**) pushed simple Logistic Regression classification accuracy from `77.4%` to `95.7%`—nearly matching complex graph embeddings. Kara et al. (2025) `[5]` analyzed 111 Istanbul road segments and found that congested hours (`<50 km/h`) require dedicated evaluation and that **September** is consistently the hardest month due to school reopening and autumn rain.
- **2026 Istanbul benchmarks:** Köksoy & Paşaoğlu (2026) `[19]` predicted daily Asian-side İBB vehicle counts (2017–2024) and proved that **Turkish religious holidays (including *arife* eve)** and **MEB school-term calendars** push holiday forecast errors *below* regular weekdays, while weekends/Sundays remain hardest without weather. Korkmaz et al. (2026) `[20]` predicted incident-driven traffic spikes across 38,430 İBB incidents (2022–2024) with LightGBM and SHAP, confirming time-of-day and baseline traffic dominate over incident type alone, while again noting Sundays as the highest-error day.

### Theme 2: Weather and Holiday Effects (`[6]`–`[8]`, `[21]`)
- **Rain matters most conditionally, not always linearly:** Bi et al. (2022) `[7]` studied four Chinese cities and found that rain slows traffic **1.8× to 38× more strongly on weekends/non-weekdays** than on regular workdays, with higher sensitivity near waterfronts (highly relevant to Istanbul's Bosphorus bridges).
- **Short-term lag mediation & weather auditing:** Lin et al. (2022) `[8]` showed that multi-day holiday phases (before, during, and after a festival) create a clear V-shaped drop-and-rebound, whereas raw weather adds small gains once recent traffic state is known. Similarly, Ahmed et al. (2026) `[21]` found on hourly I-94 highway data that dropping strictly lagged weather caused no significant loss at 1-hour ahead (`p = 0.106`), both because the previous hour's traffic already reflects ongoing rain and because their weather source had 22.5 months of zero-filled rainfall. **Lesson:** Always audit weather feeds year-by-year and test weather's value at **24h ahead** as well as 1h ahead.

### Theme 3: Classical ML vs. Deep Learning (`[6]`, `[9]`–`[12]`, `[21]`)
- **Tree ensembles are formidable baselines on tabular time series:** Grinsztajn et al. (2022) `[12]` showed across 45 tabular datasets that gradient-boosted trees (XGBoost, HistGradientBoosting) and Random Forests outperform standard neural networks on irregular tabular data. On actual hourly traffic forecasting (`1–24h` ahead with weather and calendar), Tsalikidis et al. (2024) `[6]` found tuned tree ensembles (HistGradientBoosting, LightGBM, ExtraTrees, RF) outperformed LSTM/GRU across nearly all horizons (`24h R² ~91–94%` vs. `~86–91%`), and Ahmed et al. (2026) `[21]` found XGBoost/LightGBM beat single-seed GRU and transformer baselines (with a 5-seed GRU ensemble tying XGBoost).
- **When neural models pay off:** Ma et al. (2015) `[10]` and Li et al. (2018) `[11]` showed neural networks shine on very short intervals (`2–5 min`) or full road-network graphs (DCRNN), yet Li et al. also revealed that a plain `FC-LSTM` (`4.37 mph` MAE) *lost* to a simple 1-week Historical Average (`4.16 mph`) on 60-minute METR-LA forecasting. Omar et al. (2024) `[9]` further showed that Direct-SVR beat MIMO-LSTM on noisy urban arterials (19/23 horizons), whereas LSTM edged ahead on smoother freeways.

### Theme 4: Forecasting Methodology, Validation & Explainable AI (`[13]`–`[18]`, `[22]`)
- **Surveys & external-data design:** Major traffic forecasting reviews by Vlahogianni et al. (2014) `[13]` and Shaygan et al. (2022) `[14]` highlight two key lessons: speed, flow, and density are not interchangeable targets, and external data (weather, events, holidays) should be integrated systematically alongside careful missing-data auditing rather than blindly imputed.
- **Forecasting strategy & validation:** Bontempi et al. (2013) `[15]` distinguish **Direct forecasting** (training separate models for `1h` and `24h` ahead, avoiding recursive error blow-up) from recursive rollouts. Cerqueira et al. (2020) `[16]` and Hewamalage et al. (2023) `[17]` emphasize chronological validation splits, fitting scalers strictly inside training folds, purging overlap horizons, and always comparing against strong seasonal baselines.
- **Metrics & Explainability:** Hyndman & Koehler (2006) `[18]` recommend **MAE** and **RMSE** (in native `km/h`) alongside **MASE** (scaled against a seasonal naive baseline) rather than relying solely on MAPE, which explodes near low speeds. Finally, Lundberg et al. (2020) `[22]` introduced exact **TreeSHAP**, proving that traditional Gain/Gini feature importance can be inconsistent and that even Lasso (L1) linear regression misallocates importance when true relationships are nonlinear—justifying pairing **TreeSHAP** with **grouped feature ablations** for RQ2.

### Summary Table of Selected Key Studies

| Study | Location & Data | Task & Horizon | Key Features | Top Model / Key Result | Main Lesson for COMP450 |
|---|---|---|---|---|---|
| **Utku (2023)** `[1]` | Istanbul (1 İBB junction, 2020) | Hourly speed & count, 1h ahead | 3h univariate lags only | CNN-RNN (`MAE 4.18 km/h`, pre-split scaling) | Always deduplicate timestamps; fit scalers inside train folds only |
| **Oluğ et al. (2024)** `[2]` | Istanbul (2,451 İBB nodes) | Binary congestion | `t-1h`, `t-168h` lags + graph | ExtraTrees (`Acc 96.5%`); LR + lags alone `95.7%` | `1h` and `168h` lags capture most baseline predictability |
| **Kara et al. (2025)** `[5]` | Istanbul (111 road segments, 2018) | 5-min speed, 1 week ahead | Historical speed matrix | GRU + Pattern Org (`MAPE 13.0%`); Sep worst | Evaluate rush hours (`<50 km/h`) separately; include school terms |
| **Köksoy & Paşaoğlu (2026)** `[19]` | Istanbul Asian side (daily, 2017–24) | Daily vehicle count, 1d ahead | Lags + TR holidays/arife + MEB | RF (`R² 0.447, MAPE 3.52%`); weekends hardest | Model *arife*, Bayram phases & MEB terms; mask imputed test gaps |
| **Korkmaz et al. (2026)** `[20]` | Istanbul (38,430 incidents, 2022–24) | Incident congestion `%` impact | Time, zone, lanes, type | LightGBM (`R² 0.506`, SHAP); Sundays hardest | Unforeseen accidents create an accuracy ceiling; inspect Sundays |
| **Tsalikidis et al. (2024)** `[6]` | Trondheim, Norway (6 sensors) | Hourly flow, direct 1–24h | Weather + calendar | HGBR/LGBM/ET beat RNNs at 1–24h | Use Direct multi-step tree ensembles as primary strong baselines |
| **Bi et al. (2022)** `[7]` | 4 Chinese cities (Didi + weather) | `ln(TTI)` explanatory | Rain, wind, temp, visibility | Rain effect **1.8×–38×** higher on non-weekdays | Stratify weather impact by weekday vs. weekend and time of day |
| **Ahmed et al. (2026)** `[21]` | I-94, USA (hourly, 2012–18) | Hourly volume, 1h ahead | Strictly lagged weather + lags | XGBoost (`R² 0.988`); 1h weather gain n.s. | Audit weather feeds for zero-fill glitches; test weather at 24h |
| **Lundberg et al. (2020)** `[22]` | Tabular benchmarks (XAI theory) | Exact tree feature attribution | Tabular features | Exact `TreeSHAP` outperforms Gini/Gain & Lasso | Use TreeSHAP + grouped ablations alongside Lasso to answer RQ2 |

> **What the Literature Tells Us in Plain English:**  
> To produce a trustworthy COMP450 study, we must: **(1)** cover multiple distinct Istanbul corridors over multiple years, **(2)** include both `1h` and `24h` horizons using direct models, **(3)** combine lagged traffic (`1h`, `24h`, `168h`), verified hourly weather, and Turkish Bayram/MEB school calendars, **(4)** never leak future data or score imputed outage hours, and **(5)** test linear models, tree ensembles, and neural networks fairly with TreeSHAP explanations.

---

## 4. Datasets & Data Preparation

### 4.1 Primary Dataset: İBB Hourly Traffic Density (2022–2024)
From the İBB Open Data Portal (`[23]`), we evaluated all traffic-related datasets before selecting our core source:
- **Selected Primary Source:** *Hourly Traffic Density Data Set* (`61` monthly CSV files from Jan 2020–Jan 2025, `71–143 MB` each). Every row records one **6-character geohash grid cell** (roughly `1.2 km × 0.6 km`) for one hour, providing `AVERAGE_SPEED`, `MINIMUM_SPEED`, `MAXIMUM_SPEED`, and `NUMBER_OF_VEHICLES`.
- **Time Window Chosen:** **January 1, 2022 – December 31, 2024** (`36` full post-pandemic months, avoiding 2020–2021 COVID lockdown distortions and the documented 71.8% 2021 outage `[19]`).
- **Why 8 Strategic Corridors Instead of All 2,400+ Cells?** Processing all 2,400+ cells across 36 months exceeds 50 million rows and overwhelms Colab RAM. Following our proposal scope, we streamed all 36 monthly files in `250,000`-row chunks and selected **8 verified high-impact corridors** covering both European and Asian sides across Istanbul's three main arterial classes: **Bosphorus Bridges**, **D-100 (E-5)**, and **TEM (O-4)**.

| Geohash | Corridor Name | Road Class | Side | Ref. Lat | Ref. Lon |
|---|---|---|---|---:|---:|
| `sxk9s8` | 15 July Martyrs Bridge | Bridge | Bosphorus | 41.048 | 29.031 |
| `sxk9v2` | FSM Bridge | Bridge | Bosphorus | 41.092 | 29.064 |
| `sxk9s5` | D-100 Mecidiyeköy | D-100 | Europe | 41.064 | 29.009 |
| `sxk965` | D-100 Haliç / Cevizlibağ | D-100 | Europe | 41.020 | 28.922 |
| `sxk9jr` | D-100 Uzunçayır / Kadıköy | D-100 | Asia | 40.998 | 29.064 |
| `sxk985` | TEM Mahmutbey / Bağcılar | TEM | Europe | 41.064 | 28.834 |
| `sxk9wp` | TEM Kavacık / Ümraniye | TEM | Asia | 41.086 | 29.097 |
| `sxk9q8` | TEM Ataşehir / Çamlıca | TEM | Asia | 41.004 | 29.119 |

![Spatial Map of the 8 Selected Istanbul Corridors](figures/fig04_corridor_map_istanbul.png)
*Figure 1 (`fig04`): Geographic locations of the 8 selected İBB geohash corridors across Istanbul's European side, Asian side, and Bosphorus bridges, colored by 2022–2024 mean speed and sized by average vehicle count.*

### 4.2 Weather and Turkish Calendar Integration
We enriched the hourly traffic grid with two fully aligned external sources:
1. **Open-Meteo Historical Weather API `[24]` (Istanbul, `41.015°N, 29.000°E`, `Europe/Istanbul` timezone):** `26,304` hourly records covering `2022–2024` for air temperature (`°C`), precipitation (`mm/h`), rainfall (`mm/h`), wind speed (`km/h`), and relative humidity (`%`).
2. **Official Turkish Calendar (`1,096` days, 2022–2024):** Built with `holidays.country_holidays("TR", language="tr")` plus verified **MEB (Ministry of National Education)** school-term schedules (including semester breaks, mid-term breaks, and the February 20, 2023 post-earthquake opening). Rather than using a single yes/no holiday flag, we separated every day into **9 distinct regimes**, explicitly isolating **Pre-Bayram (`-3..-2d`)**, **Arife (Bayram Eve)**, **During Bayram**, and **Post-Bayram (`+1..+3d`)** for *Ramazan* and *Kurban Bayramı*.

*(Technical note: During Colab testing, we caught and fixed a subtle English-locale bug where `holidays` returned `"Eid al-Fitr"` instead of `"Ramazan Bayramı"`, which initially collapsed Bayram days into National Holidays. Passing `language="tr"` and bilingual keyword matching resolved this cleanly across all 9 regimes.)*

### 4.3 Data Quality & Missingness Audit
Before calculating any statistics, we reindexed every corridor onto a complete continuous hourly grid (`26,304` hours × `8` corridors = **`210,432` rows**) **without interpolating missing targets**, and computed lagged speeds (`1h`, `24h`, `168h`) strictly on the complete timeline so multi-day gaps are never silently bridged.

| Quality Audit Check | Result (2022–2024) | Interpretation |
|---|---:|---|
| Expected hourly grid rows (`8 × 26,304`) | `210,432` | Complete 3-year hourly panel |
| Observed valid traffic rows | `197,746` (`93.97%`) | High overall coverage |
| Missing traffic rows | `12,686` (`6.03%`) | Concentrated in citywide İBB outages |
| Invalid timestamps or duplicate `(GEOHASH, DATE_TIME)` keys | `0` | Clean post-2021 İBB records (unlike 2020 `[1]`) |
| `MIN_SPEED <= AVG_SPEED <= MAX_SPEED` violations | `0` | 100% internally consistent speed bounds |
| Non-positive speeds (`<=0`) or extreme speeds (`>180 km/h`) | `0` | No corrupt sensor speed values |
| Exact `60 km/h` share (check for sensor-default spike `[5]`) | `1.87%` | **No** artificial 60 km/h default spike |
| Open-Meteo missing weather hours or `>100 mm/h` rain errors | `0` | Clean rain across 2022 (`12.7%`), 2023 (`14.8%`), 2024 (`13.4%`) |

![Missingness Heatmap Across All 8 Corridors and 36 Months](figures/fig03_missingness_heatmap.png)
*Figure 2 (`fig03`): Monthly percentage of missing hours per corridor (2022–2024). Missingness happens simultaneously across all 8 corridors, proving these are citywide İBB feed outages rather than isolated single-sensor failures.*

> **Key Data Quality Takeaway:**  
> Our dataset is remarkably clean on observed hours (zero duplicates, zero speed-order errors, zero missing weather). However, `fig03` exposes two major citywide İBB outages—**January 2024 (~45% missing)** and **December 2024 (~28% missing)**—plus smaller outages in **June 2022 (~15%)** and late **2023 (~10–15%)**. In our upcoming modeling phase, we will **never impute targets across multi-day outages** or evaluate test accuracy on artificially filled hours.

---

## 5. Descriptive Statistics & Visual Analysis (Istanbul, 2022–2024)

All statistics and charts below come directly from our executed Google Colab pipeline (`01_dataset_descriptive_stats_and_eda.ipynb`, saved in hierarchical Drive folders).

### 5.1 Overall Distributions & Congestion Regimes

| Variable | Valid Hours | Mean | Std. Dev. | Min | 25th Pct | Median | 75th Pct | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Average Speed (`km/h`)** | 197,746 | **57.18** | 19.53 | 7.0 | 43.0 | **56.0** | 71.0 | 121.0 |
| Minimum Speed (`km/h`) | 197,746 | 6.47 | 7.52 | 1.0 | 2.0 | 4.0 | 8.0 | 121.0 |
| Maximum Speed (`km/h`) | 197,746 | 119.73 | 21.94 | 11.0 | 104.0 | 119.0 | 134.0 | 239.0 |
| **Distinct Vehicles (`/h`)** | 197,746 | **270.35** | 174.47 | 1.0 | 158.0 | **233.0** | 332.0 | 1,950.0 |
| Temperature (`°C`) | 210,432 | 15.56 | 7.63 | -6.6 | 9.6 | 15.1 | 21.6 | 38.7 |
| Precipitation (`mm/h`) | 210,432 | 0.088 | 0.45 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 |
| Wind Speed (`km/h`) | 210,432 | 14.54 | 7.53 | 0.0 | 8.5 | 13.5 | 19.6 | 52.9 |
| Relative Humidity (`%`) | 210,432 | 75.51 | 15.28 | 19.0 | 65.0 | 78.0 | 88.0 | 100.0 |

Across all 8 corridors combined, hourly traffic falls into four practical operating regimes:
- **Severe Congestion (`< 30 km/h`):** `7.72%` of hours
- **Congested (`30–50 km/h`):** `30.12%` of hours *(total `<50 km/h` = **37.84%**)*
- **Moderate Flow (`50–80 km/h`):** `46.78%` of hours
- **Free-Flow (`>= 80 km/h`):** `15.37%` of hours

![Distribution of Hourly Average Speed and Distinct Vehicle Count](figures/fig01_target_distributions.png)
*Figure 3 (`fig01`): Overall distributions of hourly average speed (left) and distinct vehicle count (right). Average speed shows multiple overlapping modes corresponding to D-100 urban congestion (~35–55 km/h) and overnight motorway free-flow (~85–95 km/h), while vehicle counts are strongly right-skewed (`skew = 1.89`).*

### 5.2 Spatial Differences Across the 8 Corridors

Traffic conditions vary dramatically from one corridor to another, proving why modeling a single junction is not representative of Istanbul.

| Corridor | Class | Side | Mean Speed (`km/h`) | Median (`km/h`) | `% < 30 km/h` | `% < 50 km/h` | Mean Vehicles (`/h`) | Max Vehicles (`/h`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **D-100 Mecidiyeköy** (`sxk9s5`) | D-100 | Europe | **39.73** | 39.0 | **26.35%** | **69.20%** | 241.6 | 1,181 |
| D-100 Haliç / Cevizlibağ (`sxk965`) | D-100 | Europe | 51.44 | 56.0 | 7.11% | 37.68% | 234.2 | 1,053 |
| 15 July Martyrs Bridge (`sxk9s8`) | Bridge | Bosphorus | 52.26 | 50.0 | 0.53% | 48.60% | 174.7 | 871 |
| D-100 Uzunçayır / Kadıköy (`sxk9jr`) | D-100 | Asia | 52.93 | 56.0 | 11.35% | 38.22% | 181.5 | 794 |
| **TEM Mahmutbey / Bağcılar** (`sxk985`) | TEM | Europe | 54.35 | 56.0 | 10.20% | 41.26% | **496.3** | **1,950** |
| TEM Kavacık / Ümraniye (`sxk9wp`) | TEM | Asia | 66.39 | 73.0 | 5.02% | 35.51% | 271.6 | 1,203 |
| TEM Ataşehir / Çamlıca (`sxk9q8`) | TEM | Asia | 68.42 | 75.0 | 1.05% | 23.55% | 295.9 | 1,147 |
| **FSM Bridge** (`sxk9v2`) | Bridge | Bosphorus | **71.87** | 69.0 | **0.17%** | **8.74%** | 266.8 | 1,242 |

![Corridor Speed and Vehicle Count Boxplots](figures/fig02_corridor_speed_boxplots.png)
*Figure 4 (`fig02`): Side-by-side comparison of speed (left) and vehicle counts (right) ordered from slowest to fastest corridor.*

> **What this shows:** **D-100 Mecidiyeköy** is a chronic urban bottleneck—slowed below `50 km/h` for nearly **7 out of 10 hours**—whereas **FSM Bridge** maintains an average of `71.9 km/h` with very rare severe gridlock. Meanwhile, **TEM Mahmutbey / Bağcılar** carries **nearly twice the vehicle volume** of most other corridors (`496 veh/h` mean; up to `1,950 veh/h`).

### 5.3 Daily, Weekly & Seasonal Traffic Cycles

| Day of Week | Valid Hours | Mean Speed (`km/h`) | Median (`km/h`) | `% < 50 km/h` | Mean Vehicles (`/h`) |
|---|---:|---:|---:|---:|---:|
| Monday | 27,974 | 57.70 | 56.0 | 35.69% | 281.7 |
| Tuesday | 28,033 | 55.75 | 54.0 | 41.77% | 284.0 |
| Wednesday | 28,256 | 55.53 | 54.0 | 42.23% | 281.4 |
| **Thursday** | 28,133 | **55.30** | **53.0** | **42.41%** | **293.3** |
| **Friday** | 28,334 | 55.39 | 54.0 | 41.85% | 290.0 |
| Saturday | 28,470 | 57.94 | 57.0 | 35.98% | 256.7 |
| **Sunday** | 28,546 | **62.55** | **62.0** | **25.13%** | **206.4** |

![Diurnal Speed Profiles Across All 8 Corridors: Weekday vs Saturday vs Sunday](figures/fig05_diurnal_profiles_weekday_vs_weekend.png)
*Figure 5 (`fig05`): Hourly speed profiles (mean with interquartile bands) comparing Weekdays (Mon–Fri), Saturdays, and Sundays across every corridor.*

![Hour-of-Day by Day-of-Week Speed Heatmaps](figures/fig06_hour_by_dayofweek_heatmap.png)
*Figure 6 (`fig06`): Hour × Day-of-Week speed heatmaps grouped by corridor type (Bridges, D-100, and TEM).*

![Monthly Seasonality and Annual August-to-September School Opening Drop](figures/fig07_monthly_seasonality_school_shock.png)
*Figure 7 (`fig07`): Monthly mean speed (left) and severe/moderate congestion share (right) from January 2022 to December 2024, with dashed lines marking MEB school reopening every September.*

> **Key Temporal Takeaways:**
> - **Strong evening rush across the whole city:** Every corridor slows sharply between **16:00 and 19:00** on weekdays, with **Thursday and Friday** being the slowest and busiest days overall (`55.3–55.4 km/h`, `~42%` of hours congested).
> - **Saturday is NOT like Sunday:** Unlike quiet Sundays (`62.5 km/h`), **Saturdays (`57.9 km/h`)** show heavy midday-to-evening congestion (`13:00–18:00`), especially on D-100. Therefore, models should distinguish **Saturday** and **Sunday** separately rather than using only a single binary `is_weekend` flag.
> - **Repeatable September school-opening shock (`fig07`):** Every single year (2022, 2023, and 2024), average speed drops sharply from **July–August (~59–60 km/h)** down to **September–December (~55–56 km/h)** right when schools reopen—independently confirming Kara et al. (2025) `[5]` on three newer years of İBB data.

### 5.4 How Strongly Past Traffic Predicts Future Traffic (Autocorrelation)

Autocorrelation (ACF) measures how closely traffic speed right now matches traffic speed `k` hours earlier (from `-1` to `+1`). Higher values mean stronger predictability from historical lags.

| Lag (`hours`) | Meaning | Pooled Pearson `r` | Corridor ACF Range (Min – Max across 8 sites) |
|---|---|---:|---|
| **1 hour** (`speed_lag_1h`) | One hour ago | **0.886** | `0.773` (15 July Bridge) – `0.887` (TEM Mahmutbey) |
| **12 hours** | Opposite half of day (day vs. night) | — | `-0.557` – `-0.344` *(strong day–night inversion)* |
| **24 hours** (`speed_lag_24h`) | Same hour yesterday | `0.800` | `0.650` (TEM Kavacık) – `0.775` (D-100 Mecidiyeköy) |
| **168 hours** (`speed_lag_168h`) | **Same hour last week** | **0.849** | **`0.714`** (15 July Bridge) – **`0.794`** (D-100 Mecidiyeköy) |

![168-Hour Autocorrelation Functions Across All 8 Corridors](figures/fig08_acf_autocorrelation_168h.png)
*Figure 8 (`fig08`): Autocorrelation of hourly average speed up to 168 hours (7 full days) on each corridor. Notice the recurring 24-hour peaks and the tallest multi-day peak at 168 hours (1 week).*

> **What this shows:** On **all 8 corridors without exception**, the **168-hour weekly lag (`0.714–0.794`) beats the 24-hour daily lag (`0.650–0.775`)**. Why? Because Mondays look more like last Monday than like Sunday, and Saturdays look more like last Saturday than like Friday. This directly validates our COMP450 proposal's choice of **"same hour last week"** as our primary seasonal baseline.

### 5.5 Turkish Holidays, Bayram Phases & MEB School Terms

Separating official holidays into specific Turkish calendar phases reveals clear, intuitive traffic patterns that a single binary holiday flag would hide:

| Calendar / Bayram / School Regime | Valid Hours | Mean Speed (`km/h`) | Median (`km/h`) | `% < 50 km/h` | Mean Vehicles (`/h`) |
|---|---:|---:|---:|---:|---:|
| **School Workday** | 92,134 | **55.00** | 53.0 | **43.42%** | **292.2** |
| School-Break Workday | 39,133 | 56.54 | 55.0 | 38.40% | 282.6 |
| Pre-Bayram (`-3..-2d`) | 1,984 | 59.00 | 60.0 | 31.35% | 273.7 |
| **Arife (Bayram Eve)** | 1,144 | **65.35** | **65.0** | **16.87%** | 242.4 |
| **During Bayram** | 3,984 | 61.74 | 63.0 | 28.39% | **192.9** *(−34%)* |
| **Post-Bayram (`+1..+3d`)** | 3,207 | **64.93** | **64.0** | **18.52%** | 246.5 |
| National Holiday (Secular) | 3,438 | 62.92 | 62.0 | 24.75% | 241.3 |
| Regular Saturday | 26,208 | 57.58 | 56.0 | 36.86% | 259.0 |
| Regular Sunday | 26,514 | 62.41 | 62.0 | 25.46% | 206.8 |

![Turkish Holiday Phases, MEB School Calendar and Weekend Regimes](figures/fig10_holiday_bayram_school_comparison.png)
*Figure 9 (`fig10`): Mean hourly speed (left) and mean vehicle count (right) across all 9 Turkish calendar regimes.*

> **What this shows:**
> - **School Workdays** are the slowest and busiest regime (`55.0 km/h`, `43.4%` congested, `292 veh/h`). Simply being on a **School-Break Workday** raises mean speed by `+1.5 km/h` and cuts congestion by `5.0` percentage points.
> - **Arife (`65.3 km/h`)** and **Post-Bayram (`64.9 km/h`)** are the **fastest** regimes in Istanbul as commuters take extended 9-day administrative leave and leave the city early.
> - **During Bayram** cuts distinct vehicles by **34%** (`292 → 193 veh/h`)—the lowest volume of any regime—while still seeing localized visiting traffic (`61.7 km/h`).

### 5.6 Weather Effects & Avoiding Misleading Raw Correlations

| Day Type | Rainfall Regime | Valid Hours | Mean Speed (`km/h`) | `% < 50 km/h` | Mean Vehicles (`/h`) |
|---|---|---:|---:|---:|---:|
| **Weekday** | Dry (`0 mm`) | 121,264 | **56.50** | 39.68% | 284.4 |
| Weekday | Drizzle (`0–1 mm`) | 16,186 | **52.37** *(−4.1)* | 47.81% | 299.6 |
| Weekday | Light (`1–2 mm`) | 2,024 | **51.94** *(−4.6)* | 48.57% | 285.5 |
| Weekday | Moderate (`2–4 mm`) | 848 | **51.31** *(−5.2)* | **49.88%** | 290.7 |
| Weekday | Heavy (`>= 4 mm`) | 408 | 56.63* | 38.97% | 249.8 |
| **Weekend** | Dry (`0 mm`) | 50,039 | **60.50** | 30.19% | 230.8 |
| Weekend | Drizzle (`0–1 mm`) | 5,601 | 58.49 *(−2.0)* | 33.03% | 240.2 |
| Weekend | Light (`1–2 mm`) | 712 | 57.75 *(−2.8)* | 33.01% | 223.6 |
| Weekend | Moderate (`2–4 mm`) | 472 | 60.76 | 25.85% | 195.8 |
| Weekend | **Heavy (`>= 4 mm`)** | 192 | **51.96** *(−8.5)* | **54.69%** | 260.1 |

*\*Small-sample/timing note: Weekday heavy rain (`n=408`) happened more often during off-peak hours, illustrating why weather must always be modeled jointly with hour-of-day.*

![Rainfall Intensity Effects on Speed Stratified by Weekday vs Weekend](figures/fig09_weather_rain_by_daytype.png)
*Figure 10 (`fig09`): Mean speed (left) and share of congested hours `<50 km/h` (right) across five rainfall levels, separated by Weekday vs. Weekend.*

![Temperature and Wind Speed Associations With Traffic Speed](figures/fig11_temperature_wind_speed_relationship.png)
*Figure 11 (`fig11`): Mean speed across temperature bins (left) and wind-speed bins (right) with 95% confidence bands.*

![Pearson and Spearman Correlation Matrices](figures/fig12_correlation_heatmaps.png)
*Figure 12 (`fig12`): Side-by-side Pearson (linear, left) and Spearman (rank, right) correlation matrices across traffic, lags, weather, and calendar indicators.*

> **Important Methodological Insight — Diurnal (Day–Night) Confounding:**  
> Look closely at `fig11` and `fig12`: raw `relative_humidity_2m` has a **positive** correlation with speed (`r = +0.293`), and `temperature_2m` has a **negative** correlation (`r = -0.118`). Does humidity magically make Istanbul cars drive faster? **No!** Nights in Istanbul are naturally cooler and more humid *and* have empty roads (`80–95 km/h`), whereas warm, drier afternoons coincide with peak rush hour. Recognizing this day–night confounding prevents naive misinterpretation of raw weather correlations before controlling for time of day in multivariate models.

### 5.7 Speed vs. Distinct Vehicle Count

![Empirical Speed vs Distinct Vehicle Count Relationship](figures/fig13_speed_vs_vehicles_fundamental.png)
*Figure 13 (`fig13`): Hexbin density plots of hourly average speed versus distinct vehicle count across Bridges (left), D-100 (center), and TEM (right).*

> **What this shows:** Speed and vehicle count have only a modest linear correlation (`r = -0.304`, Spearman `-0.331`). In traffic engineering, the same vehicle count (for example, `200 vehicles/hour` on D-100 or a Bosphorus bridge) can appear both during **free-flowing traffic (`~75 km/h`)** and during **heavy stop-and-go congestion (`~25 km/h`)** when throughput breaks down. This confirms our proposal's decision to treat **average speed** as the primary congestion target and **vehicle count** as a separate secondary target.

---

## 6. Supplementary Audit: KGM 2026 National Road Investment Dataset

In addition to our primary Istanbul hourly traffic dataset, team member Muhammed Alperen Özdemir compiled a separate national dataset—`kgm_projects_final_with_traffic.csv` (`530` rows)—combining the **2026 SBB Public Investment Program** (*Kamu Yatırım Programı*) `[25]`, **OpenStreetMap/Geofabrik** highway links `[27]`, and **KGM 2025 Traffic Volume Maps** `[26]`, and proposed exploring whether traffic predictions could help evaluate the importance of new road projects.

To give the team an objective, evidence-based assessment, we added a modular **Part 5** to our Colab notebook that audited, cleaned, and cross-referenced this dataset separately (without altering our core Istanbul hourly panel).

### 6.1 Data Quality Audit & Key Corrections (`530` → `519` Clean Road Projects)

Our forensic audit uncovered five important issues in the raw KGM file and initial exploration notebook (`main.ipynb`):

| Audit Dimension | Finding in Raw KGM File | Correction Applied in Part 5 |
|---|---|---|
| **Non-road & PDF artifacts** | `6` communication-sector `TRT KUR.` projects (`E11-`, e.g., TV-radio towers & snow vehicles) + `5` continuation footnote rows leaked into the 530 rows | Removed all `11` artifact rows → **`519` valid KGM road projects** |
| **Currency unit scale (`1,000×`)** | SBB figures like `19.808.686.000` (*Hasdal–Kemerburgaz*) and `10.000` are in **raw TL**, not *Bin TL* (dividing by `1e6` yields **Million TL**, not Billion TL) | Standardized all budgets cleanly to **Million TL** (median cost: **1,651M TL = 1.65B TL**) |
| **Symbolic `"iz ödenek"` signal** | `133` road projects (**26.5%**) received exactly `10,000 TL` (`0.01M TL`)—Turkey's symbolic placeholder budget for deferred/stalled projects (shifted into `YATIRIM_2026_DIS_KREDI` by PDF column alignment) | Created explicit `is_iz_odenek` indicator to distinguish active vs. standby projects |
| **Target meaning (`SPEND / COST`)** | `HARCAMA_2025_TOPLAM / PROJE_TUTARI_TOPLAM` was initially interpreted as "budget overrun / failure (smaller is better)", yet **`0` rows exceed `1.0`** (`max = 0.9999`) | Correctly reframed as **Cumulative Spend Progress** (`0` = unstarted/stalled; `1` = nearly finished). Measuring real overrun requires multi-year SBB cost revisions adjusted for inflation |
| **Dropped engineering features** | `KARAKTERISTIGI` (road km, tunnels, bridges) was dropped before correlation checks | Parsed `road_km`, `tunnel_m`, `bridge_viaduct_m`, and `planned_duration_yr`, recovering strong cost predictors |

![KGM 2026 Road Investment Portfolio Audit](figures/fig14_kgm_portfolio_and_budget_audit.png)
*Figure 14 (`fig14`): Start-year cohorts (left), cumulative spend progress split by Active 2026 Funding vs. Symbolic İz Ödenek (center), and log-log Total Cost vs. 2026 Allocation colored by tunnel scope (right).*

### 6.2 Traffic Context & Spatial-Join Leakage Diagnosis

A critical finding emerged when we audited the KGM traffic columns (`AVG_DAILY_VEHICLES`, `MAX_DAILY_VEHICLES`, `AVG_CAR_SPEED_KMH`, available for `351/519` projects; `32.4%` missing):
- Because KGM traffic was joined by **national highway code** (`D010`, `D100`, `D400`, `D300`, `D200`) rather than local KGM control section (`KKNO`), projects hundreds of kilometers apart inherited the exact same route-wide peak traffic.
- For example, **44 projects across 28 different province groups**—including rural roads in **Ağrı/Erzurum** and **Tokat**—all received Istanbul's peak **`D100` count (`185,300 vehicles/day`)**. Similarly, **51 projects** share `D010`'s `92,532`, **41** share `D400`'s `73,079`, and **33** share `D300`'s `109,900`.
- This route-wide averaging explains why raw KGM traffic showed almost zero correlation with project budgets (`r = -0.05` to `+0.09`).

![KGM Traffic Context and Spatial-Join Leakage Diagnostics](figures/fig15_kgm_traffic_context_and_join_audit.png)
*Figure 15 (`fig15`): KGM average daily traffic (left), KGM intercity speeds vs. Istanbul's real urban İBB mean of 57.2 km/h (center), and the top 8 route-level repeated `MAX_DAILY_VEHICLES` groups (right).*

### 6.3 Recovered Engineering Predictors & Istanbul Corridor Bridge

Once we extracted physical scope from `KARAKTERISTIGI`, clear relationships appeared immediately: **tunnel length (`r = +0.76`)**, **bridge/viaduct length (`r = +0.65`)**, and **road length (`r = +0.37`)** strongly explain project cost, and tunnel length correlates strongly with 2026 funding allocation (`r = +0.54`).

Furthermore, isolating Istanbul reveals only **11 actual KGM road projects** (after removing 2 non-road TRT items), of which only **6** have KGM traffic values attached:

| Project No | Istanbul KGM Road Project | Total Cost (`M TL`) | 2026 Funding | KGM Route Speed (`km/h`) | Closest İBB Study Corridor & Measured Speed (2022–24) |
|---|---|---:|---|---:|---|
| `2026E04-281185` | **TEM Ümraniye Kavşağı Bağlantı Yolu Altgeçit** | 1,500 | Active (`150M`) | *Missing (`NaN`)* | **TEM Kavacık / Ümraniye (`sxk9wp`): `66.4 km/h` (`35.5% <50`)** |
| `2022E04-207854` | Büyükçekmece–Çatalca Yolu (`D100, O3`) | 376 | Active (`100M`) | `91.8` | D-100 Study Corridors Avg: **`48.0 km/h`** (`48.4% <50`) |
| `1993E04-335` | Hasdal–Kemerburgaz–Yassıören (`D020, O2, O7`) | 19,809 | İz Ödenek | `83.2` | TEM & Bridges (`O1/O2`): **`62.6 km/h`** |
| `2014E04-2003` | İstanbul–Şile Yolu (`D020, O1, O2, O7`) | 2,169 | Active (`155M`) | `83.2` | TEM & Bridges (`O1/O2`): **`62.6 km/h`** |
| `2013E04-208105` | Şile–Ağva–Kandıra–Kaynarca Yolu | 31,881 | Active (`800M`) | `83.6` | Outer Istanbul / Suburban |
| `2013E04-1771` | Kanal İstanbul Bağlantı Yolları (`150 km`) | 29,875 | İz Ödenek | *Missing (`NaN`)* | Outer Istanbul / Suburban |
| *(5 other projects)* | Kınalı–Çorlu, Kınalı–Çerkezköy, Kınalı–Büyükçekmece, Bridges | 222–13,046 | 4 Active / 1 İz Öd. | `84.6–89.7` or `NaN` | Outer Istanbul / Suburban |

![Recovered KGM Engineering Correlations and Istanbul KGM vs IBB Speed Reality Check](figures/fig16_kgm_engineering_and_istanbul_bridge.png)
*Figure 16 (`fig16`): KGM correlation matrix after parsing `KARAKTERISTIGI` (left) and direct comparison between KGM's static route-level speeds (`83.2–91.8 km/h`) and İBB's measured 2022–2024 urban speeds (`39.7–71.9 km/h`) in Istanbul (right).*

### 6.4 Agreed Team Alignment: Istanbul-Focused Two-Stage Integration
Following this empirical audit, the team agreed to **discard all 508 non-Istanbul KGM projects** and unify both workstreams into a single, methodologically rigorous **Istanbul-focused two-stage architecture** for Phase 2 (Modeling & Evaluation):

- **Stage 1 — Core ML/DL Traffic Forecasting (Strictly on İBB Sensor Data):** Because Istanbul has only **11** KGM road projects (and duplicating them by highway link yields only 23–27 non-independent rows), training a standalone supervised ML model directly on the KGM project table would severely overfit. All classical ML and Deep Learning training therefore remains strictly on our high-resolution **2022–2024 İBB hourly panel** (`200,000+` rows), expanded in Phase 2 from our `8` core urban corridors to **`14` verified active İBB corridors** by adding `6` verified project-linked cells (`sxk9fc` Hasdal `O2/D020`, `sxkc2g` Çekmeköy–Şile `D020`, `sxk367` Büyükçekmece `D100`, `sxk1b9` Kınalı `O3/D100`, `sxk6nt` Arnavutköy/Kuzey Marmara `O7`, and `sxkb6g` Tuzla `D100`, each confirmed at `743/744` hours coverage in Oct 2024).
- **Stage 2 — Downstream Infrastructure Prioritization (`11/11` Istanbul KGM Coverage):** Using our clean, manually verified Istanbul project catalog (`data/kgm_istanbul_2026_projects.csv`), we closed the `5/11` missing raw KGM highway gap—including directly linking **`TEM Ümraniye Kavşağı Altgeçit` (`2026E04-281185`)** to our core `TEM Kavacık / Ümraniye` (`sxk9wp`) corridor—achieving **`11/11` (100%)** project-to-İBB corridor coverage. Rather than inventing an arbitrary supervised "importance" label or overclaiming unobservable 2029 induced demand, Stage 1's forecasted **daily host-highway congestion severity (`% hours < 50 km/h`), peak/mean speed, and daily probe vehicle load** are combined downstream with project cost and 2026 funding status (`Active` vs. `İz Ödenek`) to produce an objective, evidence-based **Istanbul Corridor Pressure & Project Priority Ranking** (while keeping İBB probe counts clearly distinct from KGM physical AADT).

---

## 7. Modeling Roadmap & Next Steps

With our literature review, clean 3-year master dataset (`istanbul_corridors_clean.parquet`), and exploratory audit complete, Phase 2 (Modeling & Evaluation) follows six clear rules directly supported by our findings:

1. **Strict Chronological Validation & Gap Masking:** Split chronologically by unique timestamps across all corridors simultaneously, reserve the most recent clean months as an untouched test set, **mask missing İBB outage hours** (especially Jan & Dec 2024—never scoring imputed targets), and fit all scalers strictly inside training folds.
2. **Direct Multi-Horizon Forecasting (`1h` and `24h`):** Train separate direct models for `t + 1h` and `t + 24h` using strictly causal features (`speed_lag_1h`, `24h`, `168h`, rolling means, hour, weekday/Saturday/Sunday indicators, Turkish Bayram phases, MEB school terms, and weather).
3. **Fair Multi-Tier Model Comparison (Answering RQ1 & RQ3):**
   - **Baselines:** *Same hour last week* (`t + h - 168`) and *same hour yesterday* (`t + h - 24`).
   - **Linear Course Models:** Linear Regression, Ridge, and Lasso.
   - **Classical Tree & Kernel Models:** Decision Tree, Random Forest, RBF-SVR, HistGradientBoosting, XGBoost, and LightGBM.
   - **Deep Learning Models:** Multilayer Perceptron (MLP) on tabular features, plus LSTM and GRU on multi-hour historical sequences (`24–168h`).
4. **Explainability & Feature Ablation (Answering RQ2):** Rank feature groups using **exact TreeSHAP**, **grouped leave-one-out ablations**, and **standardized Lasso coefficients**—specifically checking whether weather gains grow at `24h` ahead (where `lag_1h` no longer masks tomorrow's rain).
5. **Regime-Stratified Error Analysis:** Report **MAE**, **RMSE** (in `km/h`), **R²**, and **MASE** overall *and* broken down across **rush hours (`<50 km/h`)**, **rainy weekdays/weekends**, **Sundays**, **Bayram phases**, and **September school reopening**.
6. **Expanded 14-Corridor Panel & Istanbul KGM Priority Integration:** Fetch the 6 verified KGM-linked expansion corridors via `scripts/fetch_ibb_local.py --corridor-set expanded`, aggregate our best model's hourly forecasts into **predicted daily host-highway traffic load & congestion duration** across all **11** mapped Istanbul 2026 KGM road projects (`data/kgm_istanbul_2026_projects.csv`), and evaluate how predicted corridor pressure aligns with total cost and 2026 budget allocation (`Active` vs. `İz Ödenek`).

---

## 8. References (APA 7th Edition)

1. Utku, A. (2023). Deep learning based an efficient hybrid model for urban traffic prediction. *Bilişim Teknolojileri Dergisi*, *16*(2), 107–117. https://doi.org/10.17671/gazibtd.1167140
2. Oluğ, E., Kaya, K., Tugay, R., & Gündüz Öğüdücü, Ş. (2024). IBB traffic graph data: Benchmarking and road traffic prediction model. *2024 IEEE 29th International Workshop on Computer Aided Modeling and Design of Communication Links and Networks (CAMAD)*. https://doi.org/10.1109/CAMAD62243.2024.10943048
3. Subaşı, N. (2025). Optimization of Istanbul urban traffic data with grey wolf optimization-assisted machine learning techniques: Comparative analysis of long short-term memory and eXtreme gradient boosting. *Electrica*, *25*, 1–15. https://doi.org/10.5152/electrica.2025.25196
4. Aydın, S., Taşyürek, M., & Öztürk, C. (2021). Traffic density estimation using machine learning methods. *Journal of Artificial Intelligence and Data Science (JAIDA)*, *1*(2), 136–143. https://dergipark.org.tr/en/pub/jaida/article/1060205
5. Kara, M. M., Türkmen, H. İ., & Güvensan, M. A. (2025). Smart organization of imbalanced traffic datasets for long-term traffic forecasting. *Sensors*, *25*(4), 1225. https://doi.org/10.3390/s25041225
6. Tsalikidis, N., Mystakidis, A., Koukaras, P., Ivaškevičius, M., Morkūnaitė, L., Ioannidis, D., Fokaides, P. A., Tjortjis, C., & Tzovaras, D. (2024). Urban traffic congestion prediction: A multi-step approach utilizing sensor data and weather information. *Smart Cities*, *7*(1), 233–253. https://doi.org/10.3390/smartcities7010010
7. Bi, H., Ye, Z., & Zhu, H. (2022). Data-driven analysis of weather impacts on urban traffic conditions at the city level. *Urban Climate*, *41*, 101065. https://doi.org/10.1016/j.uclim.2021.101065
8. Lin, P., He, Y., Pei, M., & Yang, R. (2022). Data-driven spatial-temporal analysis of highway traffic volume considering weather and festival impacts. *Travel Behaviour and Society*, *29*, 95–112. https://doi.org/10.1016/j.tbs.2022.06.001
9. Omar, M., Yakub, F., Abdullah, S. S., Abd Rahim, M. S., Zuhairi, A. H., & Govindan, N. (2024). One-step vs horizon-step training strategies for multi-step traffic flow forecasting with direct particle swarm optimization grid search support vector regression and long short-term memory. *Expert Systems With Applications*, *252*, 124154. https://doi.org/10.1016/j.eswa.2024.124154
10. Ma, X., Tao, Z., Wang, Y., Yu, H., & Wang, Y. (2015). Long short-term memory neural network for traffic speed prediction using remote microwave sensor data. *Transportation Research Part C: Emerging Technologies*, *54*, 187–197. https://doi.org/10.1016/j.trc.2015.03.014
11. Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. *International Conference on Learning Representations (ICLR 2018)*. https://arxiv.org/pdf/1707.01926
12. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems*, *35*, 1–14. https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf
13. Vlahogianni, E. I., Karlaftis, M. G., & Golias, J. C. (2014). Short-term traffic forecasting: Where we are and where we're going. *Transportation Research Part C: Emerging Technologies*, *43*(Part 1), 3–19. https://doi.org/10.1016/j.trc.2014.01.005
14. Shaygan, M., Meese, C., Li, W., Zhao, X. (G.), & Nejad, M. (2022). Traffic prediction using artificial intelligence: Review of recent advances and emerging opportunities. *Transportation Research Part C: Emerging Technologies*, *145*, 103921. https://doi.org/10.1016/j.trc.2022.103921
15. Bontempi, G., Ben Taieb, S., & Le Borgne, Y.-A. (2013). Machine learning strategies for time series forecasting. In M.-A. Aufaure & E. Zimányi (Eds.), *Business Intelligence* (LNBIP, Vol. 138, pp. 62–77). Springer. https://doi.org/10.1007/978-3-642-36318-4_3
16. Cerqueira, V., Torgo, L., & Mozetič, I. (2020). Evaluating time series forecasting models: An empirical study on performance estimation methods. *Machine Learning*, *109*(11), 1997–2028. https://doi.org/10.1007/s10994-020-05910-7
17. Hewamalage, H., Ackermann, K., & Bergmeir, C. (2023). Forecast evaluation for data scientists: Common pitfalls and best practices. *Data Mining and Knowledge Discovery*, *37*(2), 788–832. https://doi.org/10.1007/s10618-022-00894-5
18. Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, *22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
19. Köksoy, B., & Paşaoğlu, A. (2026). Machine learning-based daily traffic density forecasting for Istanbul's Asian side: Holiday, school and pandemic effects (2017–2024). *2026 10th International Artificial Intelligence and Data Processing Symposium (IDAP)*, pp. 1–9. https://doi.org/10.1109/IDAP71869.2026.11728051
20. Korkmaz, A., Çelik, U., & Tümen, V. (2026). Traffic incident impact prediction using machine learning and explainable AI: Evidence from Istanbul. *Electronics*, *15*(6), 1162. https://doi.org/10.3390/electronics15061162
21. Ahmed, F., Ahmed, N., Apurbo, T. H., Asif, M. H. N., & Islam, M. S. (2026). Explainable hour-ahead traffic-volume forecasting with condition-stratified evaluation: An interstate I-94 case study. *Frontiers in Future Transportation*, *7*, 1942649. https://doi.org/10.3389/ffutr.2026.1942649
22. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, *2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
23. Istanbul Metropolitan Municipality (İBB). *Hourly Traffic Density Data Set*. İBB Open Data Portal. https://data.ibb.gov.tr/en/dataset/hourly-traffic-density-data-set
24. Open-Meteo. *Historical Weather API (ERA5 Reanalysis)*. https://open-meteo.com/en/docs/historical-weather-api
25. Türkiye Cumhuriyeti Cumhurbaşkanlığı Strateji ve Bütçe Başkanlığı (SBB). (2026). *2026 Yılı Kamu Yatırım Programı* (Official Gazette No. 33138). https://www.sbb.gov.tr
26. Karayolları Genel Müdürlüğü (KGM). *2025 Yılı Trafik Hacim Haritaları*. T.C. Ulaştırma ve Altyapı Bakanlığı. https://www.kgm.gov.tr/Sayfalar/KGM/SiteTr/Trafik/TrafikHacimHaritasi.aspx
27. OpenStreetMap Contributors & Geofabrik GmbH. (2026). *OpenStreetMap Data for Turkey*. https://download.geofabrik.de/europe/turkey/index.html
