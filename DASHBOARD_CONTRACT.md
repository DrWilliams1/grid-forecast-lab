# Grid Forecast Lab — dashboard data contract

Build a polished, responsive, accessible static dashboard from REAL pipeline outputs only. Root writes data. `web/dashboard.template.html` must be one complete HTML document with exactly one `__GRID_DATA__` token inside a JSON script element. No external libraries/assets, invented observations, placeholders that look like successful results, or nonfunctional controls. Root replaces that token and writes `site/index.html`. Separate `site/dashboard.json` is also published.

Product: **Grid Forecast Lab**. Subtitle: **JEA electricity demand · Jacksonville, Florida**. Author: **Joe B. Williams, PhD**. The site is a real daily batch ML forecast, not a real-time grid control system. Units are **MWh per hourly interval**; all data timestamps are **UTC hour ending**. Offer an Eastern / UTC display toggle using native Intl, and make timezone clear. The datasource is the official EIA JEA workbook.

Top-level JSON (missing/optional values must be handled gracefully):

```json
{
  "project": {"title":"Grid Forecast Lab","series":"JEA","region":"Jacksonville, Florida","author":"Joe B. Williams, PhD","source_url":"https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx","about_url":"https://www.eia.gov/electricity/930-content/about.html","repo_url":"https://github.com/DrWilliams1/grid-forecast-lab","workflow_url":"https://github.com/DrWilliams1/grid-forecast-lab/actions"},
  "run": {"id":"...","created_at_utc":"ISO","status":"success","schedule_utc":"18:37 UTC daily","last_success_utc":"ISO","model_version":"...","data_sha256":"...","source_sha256":"...","source_last_modified":"ISO","source_retrieved_at":"ISO","status_note":"..."},
  "data": {"start_utc":"ISO","end_utc":"ISO","latest_actual_utc":"ISO","rows":43494,"reported_observations":43445,"internal_missing":25,"trailing_forecast_only":24,"offset_flags":601,"source_age_hours":20.0,"feature_delay_hours":24,"source_note":"..."},
  "forecast": {"status":"ready","reason":null,"origin_utc":"ISO","available_through_utc":"ISO","model":"hgb","model_label":"Gradient boosting","band_label":"90% empirical prediction band","peak_mwh":2500,"peak_time_utc":"ISO","total_mwh":50000,"points":[{"t":"ISO","prediction":1500,"lower":1300,"upper":1700,"weekly_baseline":1600,"horizon":1}]},
  "evaluation": {
    "train_period":"2022–2024","validation_period":"Jan–Jun 2025","calibration_period":"Jul–Dec 2025","test_period":"2026 held-out hours","test_start_utc":"ISO","test_end_utc":"ISO","selected_model":"hgb","selected_label":"Gradient boosting","selection_note":"Selected on validation MAE; held-out results did not change selection.",
    "metrics":[{"model":"hgb","label":"Gradient boosting","mae_mwh":120,"rmse_mwh":150,"wape_pct":7.0,"skill_pct":14.0,"n":8300,"coverage_pct":89.0,"band_width_mwh":400}],
    "validation_metrics":[{"model":"hgb","label":"Gradient boosting","mae_mwh":120}],
    "series":[{"t":"ISO","actual":1500,"predictions":{"hgb":1475,"ridge":1480,"weekly":1600,"lag48":1550,"weekly_blend":1580},"lower":1300,"upper":1700,"offset_flag":false}],
    "by_month":[{"month":"2026-01","mae_mwh":100,"wape_pct":6,"n":744}],
    "by_hour":[{"hour":0,"mae_mwh":100,"n":350}],
    "peak_metrics":{"peak_hour_mae_mwh":150,"daily_peak_mae_mwh":120,"threshold_mwh":2400,"n":830},
    "quality_slice":{"flagged_n":96,"flagged_mae_mwh":130,"unflagged_mae_mwh":120},
    "limitations":["..."],
    "feature_importance":[{"feature":"...","mae_increase_mwh":10}]
  },
  "monitoring": {"issued_forecasts":1,"scored_hours":0,"mae_mwh":null,"wape_pct":null,"note":"Future forecasts are stored before actuals arrive.","daily_runs":[{"run_id":"...","created_at_utc":"ISO","status":"success","latest_actual_utc":"ISO","forecast_origin_utc":"ISO","model":"hgb","source_changed":true}]},
  "downloads":{"forecast_csv":"forecast.csv","evaluation_csv":"holdout_predictions.csv","model_card":"model_card.md","data_quality":"data_quality.json","manifest":"run_manifest.json"}
}
```

Numbers in this schema only illustrate types: DO NOT embed them into the UI. Real values will arrive from root. If forecast.status != ready, visibly show the reason and previous forecast's issued timestamp if present. Calculate freshness in browser against run/data dates; never keep a permanent green badge on stale data. Don't claim operational proof from historical evaluation. The public site publishes batch forecasts; included FastAPI code is a runnable local service, not a hosted public API.

UI priorities: distinctive polished energy/research aesthetic; clear forecast and peak; visible freshness and uncertainty; model comparison; held-out historical actual-vs-predicted exploration with functional date/model controls; useful data/method details; mobile accommodation and accessibility. Download buttons must point to actual files or generate CSV for selected data. No menu items or controls that do nothing. Avoid card-grid generic boilerplate.
