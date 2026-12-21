Conduct a comprehensive academic literature review for a university Artificial Intelligence term project (COMP450) titled "Short-Term Traffic Density Prediction in Istanbul".

Project Context:
- Dataset: Istanbul Metropolitan Municipality (İBB) Open Data Portal "Hourly Traffic Density Data Set" (monthly CSV files from 2020 onward with hourly 6-character geohash areas, average/min/max speed in km/h, and distinct vehicle counts), focusing on key Istanbul corridors (e.g., 15 July Martyrs Bridge, FSM Bridge, D-100, TEM), joined with historical hourly Istanbul weather data (temperature, precipitation, wind) and official Turkish public/religious holidays and school terms.
- Target variable: Hourly average speed (km/h) per geohash area (lower speed = denser traffic); secondary target: distinct vehicle count.
- Forecast horizons: 1 hour ahead and 24 hours ahead.
- Feature engineering: Calendar features (hour, day of week, holiday flag), lagged traffic features (1h, 24h, 168h), rolling means, and weather features.
- Models & baselines: Persistence baselines ("same hour yesterday", "same hour last week"), Linear/Ridge/Lasso regression, Decision Tree, Random Forest, Support Vector Regression (SVR), Gradient Boosting (HistGradientBoosting, XGBoost, LightGBM), Multilayer Perceptron (MLP), and sequence models (LSTM, GRU).
- Evaluation: TimeSeriesSplit cross-validation with chronological holdout test set; MAE, RMSE, MAPE, R²; feature importance and Lasso coefficients for factor ranking.
- Core Research Questions:
  1. How accurately can hourly traffic density (average speed) of an area in Istanbul be predicted from calendar, weather, and recent traffic lags?
  2. Which factors (time of day, day of week, holidays, rain/temperature, recent traffic) contribute most to prediction accuracy?
  3. Do flexible classical ML models (Random Forest, Gradient Boosting, SVR) and neural models (MLP, LSTM/GRU) meaningfully outperform regularized linear models and simple baselines, how does performance change across 1-hour vs. 24-hour horizons, and when is classical ML enough versus when does deep learning pay off for tabular time-series traffic prediction?

Deliverable Requirements:
Find and summarize at least 15 real, verified, peer-reviewed academic papers (journal articles, IEEE/ACM/TRB/Springer/Elsevier conference papers, or authoritative arXiv/university studies) — aiming for 15 to 18 strong references so the student exceeds a minimum 10-reference requirement. Cover all four themes:
1. Studies specifically predicting traffic speed/density in Istanbul, especially papers using the İBB Open Data Portal Hourly Traffic Density Dataset (geohash speed/vehicle data) or Istanbul highway/bridge traffic data.
2. Studies analyzing the impact and feature importance of weather (rain/precipitation, temperature, wind) and calendar/holiday variables on short-term urban traffic speed or density prediction.
3. Comparative benchmarks evaluating classical ML (Linear/Ridge/Lasso, SVR, Random Forest, XGBoost/LightGBM/CatBoost) versus deep learning (MLP, LSTM, GRU) for short-term traffic forecasting and tabular time-series across multiple horizons (e.g., short 1h vs. multi-step/24h ahead).
4. Key survey/review papers on short-term traffic forecasting methodology, lag feature engineering, temporal validation (avoiding leakage), and evaluation metrics (MAE, RMSE, MAPE, R²).

Strictly verify every single reference against real published sources:
- Do NOT invent or guess authors, titles, years, venues, or DOIs.
- For every paper, provide the exact title, full author list, publication year, venue (journal/conference), DOI and/or direct verifiable URL (preferring open-access PDF, arXiv, IEEE Xplore, ScienceDirect, SpringerLink, MDPI, DergiPark, or Semantic Scholar links so the student can download the PDF).

Required Report Structure (Markdown):
1. Executive Synthesis of the Literature (mapped directly to the 3 research questions above).
2. Comparative Summary Table of all included references (Ref #, Short Citation, Dataset/Location, Target & Horizon, Exogenous Features, Models Compared, Top Performer & Reported Metrics, Primary Link/DOI).
3. Thematic Detailed Summaries (organized into the 4 themes above). For each paper include: full citation + URL/DOI, dataset & geographic scope, features & horizons, models & metrics, key findings, and specific relevance/lessons for the COMP450 Istanbul project.
4. Methodological Implications & Research Gaps for Our COMP450 Project (concrete takeaways for preprocessing İBB geohash data, leakage-free time-series splitting, feature importance analysis, and interpreting classical ML vs. LSTM/GRU across 1h vs. 24h horizons).
5. Reference List (APA 7th edition format) with direct PDF/publisher links so the student can collect and upload the PDFs.
