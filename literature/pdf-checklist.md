# COMP450 Literature PDF Verification Checklist

All **22 / 22 PDFs** are uploaded in [`literature/pdfs/`](./pdfs/), verified as readable full-text papers matching their target citations, and forensically audited directly into [`literature-review.md`](./literature-review.md).

- **Full-text verified literature review (22 references):** [`literature-review.md`](./literature-review.md)
- **Original Parallel Deep Research run metadata & 30 citations:** [`run-metadata.json`](./run-metadata.json)
- **Follow-up research command (reuses context with `core`, ~$0.025/call):**
  ```powershell
  uv run python research.py --previous-interaction-id trun_074e740e04424b1b883ef8da51424965 "Your follow-up question"
  ```

## 22 Verified PDFs (Minimum Required: 10)

### Theme 1: Istanbul & İBB Open Data Studies (7 Papers)

| Verified | Ref | Local PDF | Pages | Citation & Audit Version Notes |
|---|---|---|---|---|
| [x] | 1 | [`01_utku_2023_istanbul_hybrid.pdf`](./pdfs/01_utku_2023_istanbul_hybrid.pdf) | 11 | Utku, A. (2023). *Bilişim Teknolojileri Dergisi*, 16(2), 107–117. Published journal PDF (English body + Turkish abstract); confirmed univariate 3-step window & pre-split `MinMaxScaler` leakage. |
| [x] | 2 | [`02_olug_2024_ibb_traffic_graph.pdf`](./pdfs/02_olug_2024_ibb_traffic_graph.pdf) | 6 | Oluğ, E., Kaya, K., Tugay, R., & Gündüz Öğüdücü, Ş. (2024). *IEEE CAMAD 2024*. Local PDF is `arXiv:2408.01016v1` preprint; Tables I–II verified (`N_test = 491` spatial split; lags alone lift LR to 0.9572 Acc). |
| [x] | 3 | [`03_subasi_2025_istanbul_gwo_xgboost_lstm.pdf`](./pdfs/03_subasi_2025_istanbul_gwo_xgboost_lstm.pdf) | 15 | Subaşı, N. (2025). *Electrica*, 25, 1–15. Published journal PDF; confirmed single-geohash modeling (Pendik/Tuzla), chronological test (Nov 22, 2024–Jan 1, 2025), and Table II vs. V MSE conflict. |
| [x] | 4 | [`04_aydin_2021_istanbul_traffic_density.pdf`](./pdfs/04_aydin_2021_istanbul_traffic_density.pdf) | 8 | Aydın, S., Taşyürek, M., & Öztürk, C. (2021). *JAIDA*, 1(2), 136–143. Published journal PDF; confirmed 20 stations, 1,048,575-row Excel truncation, same-hour 4-neighbor spatial leakage, and Fig. 4 RMSEs. |
| [x] | 5 | [`05_kara_2025_istanbul_imbalanced_traffic.pdf`](./pdfs/05_kara_2025_istanbul_imbalanced_traffic.pdf) | 27 | Kara, M. M., Türkmen, H. İ., & Güvensan, M. A. (2025). *Sensors*, 25(4), 1225. Published MDPI PDF; extracted Fig. 16 combined PO MAPEs (GRU `13.00%`, LSTM `13.08%`), leakage-free input-mean test routing, and September peak difficulty. |
| [x] | 19 | [`19_koksoy_pasaoglu_2026_istanbul_daily_traffic.pdf`](./pdfs/19_koksoy_pasaoglu_2026_istanbul_daily_traffic.pdf) | 9 | Köksoy, B., & Paşaoğlu, A. (2026). *2026 10th IEEE IDAP*, pp. 1–9. Published IEEE PDF; confirmed daily Asian-side İBB counts (2017–2024), Turkish holiday/*arife* + MEB calendar gains, Sunday/weekend error spike, 7.9% imputed test days, and mathematically impossible SARIMA R². |
| [x] | 20 | [`20_korkmaz_2026_istanbul_incident_xai.pdf`](./pdfs/20_korkmaz_2026_istanbul_incident_xai.pdf) | 27 | Korkmaz, A., Çelik, U., & Tümen, V. (2026). *Electronics*, 15(6), 1162. Published MDPI PDF; confirmed 38,430 Istanbul incidents, 2-fold rolling CV + Wilcoxon/Holm–Bonferroni + TreeSHAP, Sunday/night error spike, start-hour input–target overlap, mislabeled Figs. 4–5, and inverted `hour_cos` interpretation. |

### Theme 2: Weather, Holidays & Calendar Interactions (3 Papers)

| Verified | Ref | Local PDF | Pages | Citation & Audit Version Notes |
|---|---|---|---|---|
| [x] | 6 | [`06_tsalikidis_2024_multistep_sensor_weather.pdf`](./pdfs/06_tsalikidis_2024_multistep_sensor_weather.pdf) | 21 | Tsalikidis, N., Mystakidis, A., Koukaras, P., Ivaškevičius, M., Morkūnaitė, L., Ioannidis, D., Fokaides, P. A., Tjortjis, C., & Tzovaras, D. (2024). *Smart Cities*, 7(1), 233–253. Published MDPI PDF; extracted full Table 4 (1h), Table 5 (top-5 counts), and Figs. 6–7 (24h). |
| [x] | 7 | [`07_bi_2022_weather_impacts_urban_traffic.pdf`](./pdfs/07_bi_2022_weather_impacts_urban_traffic.pdf) | 16 | Bi, H., Ye, Z., & Zhu, H. (2022). *Urban Climate*, 41, 101065. Published Elsevier PDF; confirmed stratified day-type/time-window regressions with weather×weather interactions, no $R^2$, and copy-pasted AIC rows. |
| [x] | 8 | [`08_lin_2022_highway_weather_festival.pdf`](./pdfs/08_lin_2022_highway_weather_festival.pdf) | 18 | Lin, P., He, Y., Pei, M., & Yang, R. (2022). *Travel Behaviour and Society*, 29, 95–112. Published Elsevier PDF; extracted Models 1–8 (`RF-7 76.79%`), Ridge-fusion test tables, 3-phase Spring Festival V-curve, and `h = 0` random-split caveats. |

### Theme 3: Classical ML vs. Deep Learning & Hourly Benchmarks (5 Papers)

| Verified | Ref | Local PDF | Pages | Citation & Audit Version Notes |
|---|---|---|---|---|
| [x] | 9 | [`09_omar_2024_svr_vs_lstm_multistep.pdf`](./pdfs/09_omar_2024_svr_vs_lstm_multistep.pdf) | 15 | Omar, M., Yakub, F., Abdullah, S. S., Abd Rahim, M. S., Zuhairi, A. H., & Govindan, N. (2024). *Expert Systems With Applications*, 252, 124154. Published Elsevier PDF; extracted Tables 3–8 showing LSTM wins 14/23 on CA freeway while Direct-PSOGS-SVR wins 19/23 on KL urban arterial. |
| [x] | 10 | [`10_ma_2015_lstm_traffic_speed.pdf`](./pdfs/10_ma_2015_lstm_traffic_speed.pdf) | 11 | Ma, X., Tao, Z., Wang, Y., Yu, H., & Wang, Y. (2015). *Transportation Research Part C*, 54, 187–197. Published Elsevier PDF; confirmed 2-min 1-step horizon, speed vs. speed+volume Tables 1–4, and Elman lag-1 MAPE/MSE anomaly. |
| [x] | 11 | [`11_li_2018_dcrnn_traffic_forecasting.pdf`](./pdfs/11_li_2018_dcrnn_traffic_forecasting.pdf) | 16 | Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). *ICLR 2018*. Camera-ready arXiv v3 PDF; confirmed mph units, PEMS-BAY & METR-LA Table 1 scores, and that weekly `HA` beats `FC-LSTM` at 60 min on METR-LA. |
| [x] | 12 | [`12_grinsztajn_2022_trees_vs_dl_tabular.pdf`](./pdfs/12_grinsztajn_2022_trees_vs_dl_tabular.pdf) | 14 | Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *NeurIPS 2022*, 35. Published NeurIPS PDF; confirmed 45-dataset counts, 20,000h tuning protocol, 3 inductive-bias tests, and explicit exclusion of time-series datasets. |
| [x] | 21 | [`21_ahmed_2026_explainable_hour_ahead_traffic.pdf`](./pdfs/21_ahmed_2026_explainable_hour_ahead_traffic.pdf) | 19 | Ahmed, F., Ahmed, N., Apurbo, T. H., Asif, M. H. N., & Islam, M. S. (2026). *Frontiers in Future Transportation*, 7, 1942649. Published Open Access PDF; confirmed gap-aware 28,855 sequences, 22.5-month zero-filled rain audit, 5-seed DM tests (weather removal `p = 0.106` n.s.), TreeSHAP, and suspected 3h/6h seasonal-naive indexing quirk. |

### Theme 4: Surveys, Strategy, Validation, Metrics & Explainable AI (7 Papers)

| Verified | Ref | Local PDF | Pages | Citation & Audit Version Notes |
|---|---|---|---|---|
| [x] | 13 | [`13_vlahogianni_2014_short_term_traffic_review.pdf`](./pdfs/13_vlahogianni_2014_short_term_traffic_review.pdf) | 17 | Vlahogianni, E. I., Karlaftis, M. G., & Golias, J. C. (2014). *Transportation Research Part C*, 43(Part 1), 3–19. Published Elsevier PDF; verified 10 Challenges & ~130 tabulated 2004–2013 studies. |
| [x] | 14 | [`14_shaygan_2022_ai_traffic_prediction_review.pdf`](./pdfs/14_shaygan_2022_ai_traffic_prediction_review.pdf) | 50 | Shaygan, M., Meese, C., Li, W., Zhao, X. (G.), & Nejad, M. (2022). *Transportation Research Part C*, 145, 103921. Published Elsevier PDF; verified 26 surveys, 40 datasets, 11/41 external-data share, and anomaly-retention guidance. |
| [x] | 15 | [`15_bontempi_2013_ml_strategies_time_series.pdf`](./pdfs/15_bontempi_2013_ml_strategies_time_series.pdf) | 16 | Bontempi, G., Ben Taieb, S., & Le Borgne, Y.-A. (2013). *LNBIP*, Vol. 138, pp. 62–77. Published Springer PDF; verified univariate NAR framing and all 5 multi-step strategies (Recursive, Direct, DirRec, MIMO, DIRMO). |
| [x] | 16 | [`16_cerqueira_2020_evaluating_time_series.pdf`](./pdfs/16_cerqueira_2020_evaluating_time_series.pdf) | 28 | Cerqueira, V., Torgo, L., & Mozetič, I. (2020). *Machine Learning*, 109(11), 1997–2028. **Note:** Local PDF is the May 2019 `arXiv:1905.11744v1` preprint (62 real + 3 synthetic series; published 2020 journal version expanded to 174 real + 3 synthetic). |
| [x] | 17 | [`17_hewamalage_2023_forecast_evaluation_pitfalls.pdf`](./pdfs/17_hewamalage_2023_forecast_evaluation_pitfalls.pdf) | 45 | Hewamalage, H., Ackermann, K., & Bergmeir, C. (2023). *Data Mining and Knowledge Discovery*, 37(2), 788–832. Published Open Access Springer PDF; verified Autoformer, hourly DHR-ARIMA vs. Informer, EMD leakage, cross-series panel alignment, and DM/Friedman tests. |
| [x] | 18 | [`18_hyndman_koehler_2006_forecast_accuracy.pdf`](./pdfs/18_hyndman_koehler_2006_forecast_accuracy.pdf) | 10 | Hyndman, R. J., & Koehler, A. B. (2006). *International Journal of Forecasting*, 22(4), 679–688. Published Elsevier PDF; verified MAE endorsement for same-scale series, MASE for cross-scale series, and MAPE/sMAPE zero pathologies. |
| [x] | 22 | [`22_lundberg_2020_treeshap.pdf`](./pdfs/22_lundberg_2020_treeshap.pdf) | 27 | Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). *Nature Machine Intelligence*, 2(1), 56–67. **Note:** Local PDF is the 27-page HHS/PMC Author Manuscript (without bundled supplementary material); verified $O(TLD^2)$ TreeSHAP, interventional TreeSHAP, SHAP interactions, Gain/Gini inconsistency, and L1/Lasso nonlinear failure. |
