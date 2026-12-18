# Grid Forecast Lab — model card

Independent research project by Joe B. Williams, PhD. Source: U.S. Energy Information Administration, JEA workbook, retrieved 2026-12-18T02:18:39.031388Z.

## Task and status

Forecast 24 future hourly demand intervals for JEA in Jacksonville, Florida. Target is reported demand in **MWh per hour-long interval**, with **UTC hour-ending timestamps**. Public delivery uses daily batch training/inference and a static dashboard. The repository includes a runnable FastAPI service; no always-on Python API is claimed for GitHub Pages.

Current selected model: **Gradient boosting · compact**, version `551ff5abdef0ec79`. Selection used validation MAE only. Original benchmark and selection are frozen after the first experiment; scheduled refreshes do not retune on the holdout.

## Data and availability

Source: https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx

Source definitions: https://www.eia.gov/electricity/930-content/about.html

Latest reported actual: 2026-12-17T05:00:00Z. Records: 43,494; reported observations: 43,445. Internal missing targets: 25; trailing forecast-only rows: 24; offset flags: 601.

All features use target lags 48/72/168/336 or rolling statistics ending at target−48h. At issuance O, all 24 predictions use data no later than O−24h. Input-only forward fill is capped at 6h and missingness indicators are retained. Targets are never filled. Published operator forecasts and future weather are excluded. Calendar features describe the operating interval start in America/New_York.

New live issuance additionally requires at least 75% raw observed inputs in each 24/72/168-hour rolling window for every forecast target. This conservative operational check was added after the initial benchmark and does not retrospectively change that frozen benchmark cohort or its model selection.

## Frozen evaluation

Training: 2022–2024 (24-hour label purge); validation: January–June 2025; calibration: July–December 2025 (24-hour label purge); test: 2026-01-01T01:00:00+00:00 through 2026-12-17T05:00:00+00:00. Exact split timestamps/counts and excluded rows are in evaluation.json. Availability purges apply to training, selection and calibration labels.

| Candidate | MAE (MWh) | RMSE (MWh) | WAPE | Skill vs weekly |
|---|---:|---:|---:|---:|
| Repeat 48 hours earlier | 172.38 | 250.54 | 10.78% | 15.42% |
| Repeat previous week | 203.81 | 292.28 | 12.74% | 0.00% |
| Two-week seasonal average | 182.26 | 260.05 | 11.40% | 10.58% |
| Ridge regression | 141.09 | 206.54 | 8.82% | 30.77% |
| Gradient boosting · compact | 139.71 | 206.59 | 8.74% | 31.45% |
| Gradient boosting · flexible | 139.93 | 208.29 | 8.75% | 31.34% |

## Current production fit

Training labels end 2026-10-17T00:00:00+00:00; calibration labels span 2026-10-18T01:00:00+00:00 through 2026-12-17T03:00:00+00:00. The latest60days are reserved for calibration, separated from training by24h. The chosen model configuration is retrained daily; this production fit differs from the frozen historical benchmark fit.

Prediction bands use a finite-sample adjusted 90th percentile of absolute residuals from a separate calibration block. They are empirical bands, not a guaranteed coverage claim for a dependent changing time series. The frozen selected-model band covered **86.28%** of test observations against a 90% target, with a mean width of **521.31 MWh**. Coverage fell below its target and needs continued monitoring.

## Monitoring and limitations

Each issued forecast is appended to state/forecast_ledger.csv before its target intervals begin. Future refreshes attach newly available actuals without changing the stored predictions. Source failure/staleness publishes a visible failure state and keeps the last successful result for inspection.

- Historical EIA records may be revised. This is chronological retrospective evaluation, not an as-published data-vintage replay.
- The public dashboard refreshes daily from a delayed EIA workbook. It is not a real-time grid telemetry feed.
- Features use only calendar information and demand at least 48 hours before each target. No future weather or operator forecast is used.
- A 24-hour source-availability buffer is assumed. Original publication timestamps for every historical value are not available.
- Prediction bands are calibrated on past residuals. Ninety percent is a target, not a coverage guarantee under changing conditions.
- One balancing authority, a small fixed candidate set and one 2026 holdout do not establish general performance across regions.
- UTC-offset flags are retained and separately evaluated; published UTC timestamps are used without inventing timestamp corrections.

Not affiliated with or endorsed by JEA or EIA. Not an operational dispatch tool.
