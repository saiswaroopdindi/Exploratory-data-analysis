# EDA Assignment — Parts 1 and 2

This repository contains a reproducible submission for both parts of the assignment.

## Part 1

- [NYC Airbnb tabular notebook](part1_airbnb_nyc.ipynb): a detailed, self-contained Colab workflow covering schema and missingness checks, multiple EDA plots, documented range rules, leakage-safe preprocessing, anomaly sensitivity, KMeans silhouette analysis, five-model comparison, residual plots, and permutation importance.
- [Household power time-series notebook](part1_household_power_timeseries.ipynb): a detailed Colab workflow covering UCI-format loading, timestamp validation, hourly resampling, gap analysis, seasonality and STL decomposition, lag/rolling features, anomaly review, chronological holdout, seasonal-naive baseline, four forecasting models, and residual diagnostics.

Both notebooks include deterministic fallback data and source-mode disclosure. Fallback results are for execution demonstrations only; use uploaded real datasets for assignment findings.

## Part 2

- [Agentic EDA notebook](part2_agentic_eda.ipynb): a self-contained, Colab-ready 21-cell workflow using an Airbnb CSV or clearly labeled synthetic fallback. A profiler, data-dependent planner, registered analysis tools, executor, and evidence reviewer produce visualizations, quality recommendations, findings with caveats, and `agentic_eda_report.json`. This demonstrates a transparent rule-based agent pattern; it does not claim to call an external LLM or course tool.

## Run

```bash
pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in Colab or run them locally. They remain runnable without Kaggle credentials because a clearly labeled deterministic fixture is used when a remote file is unavailable.

## YouTube walkthroughs and user journeys

- [Tabular EDA, Airbnb cleaning, visualization, and modeling](https://www.youtube.com/results?search_query=Python+EDA+Airbnb+NYC+data+cleaning+visualization+machine+learning)
- [Time-series EDA, lag features, and forecasting](https://www.youtube.com/results?search_query=Python+time+series+EDA+forecasting+lag+features+rolling+window)
- [KMeans clustering and Isolation Forest anomalies](https://www.youtube.com/results?search_query=Python+KMeans+clustering+Isolation+Forest+anomaly+detection+tutorial)
- [Agentic data analysis with Python](https://www.youtube.com/results?search_query=AI+agent+data+analysis+Python+EDA+PandasAI+tutorial)

### User journeys

Tabular: load listings → inspect schema/missingness → visualize prices and categories → clean/impute/transform → remove anomalies → cluster listings → train and compare models → export evidence.

Time series: load readings → parse/resample → inspect trend and seasonality → impute short gaps → create lags/rolling features → split chronologically → detect anomalies → forecast → inspect residual/error.

Agentic EDA: provide a dataframe → profiler inventories risks → planner proposes questions → executor runs approved tests/plots → reviewer checks evidence and caveats → analyst accepts, edits, or rejects findings.
