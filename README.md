# Grid Forecast Lab

### Real electricity data. A daily forecast. An inspectable ML system.

Grid Forecast Lab forecasts **24 future hourly electricity-demand intervals for JEA in Jacksonville, Florida**. It combines official U.S. Energy Information Administration data, chronological model selection, calibrated prediction bands, a durable forecast ledger, and an accessible public dashboard.

**Built by Joe B. Williams, PhD.** This is a daily batch ML engineering project with real source data and visible operating status. Its task is demand forecasting; it does not predict outages or control the electric grid.

[Dashboard](https://drwilliams1.github.io/grid-forecast-lab/) · [Automation and run history](https://github.com/DrWilliams1/grid-forecast-lab/actions) · [Methodology](docs/METHODOLOGY.md) · [Current model card](https://drwilliams1.github.io/grid-forecast-lab/model_card.md) · [Source data](https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx)

## The result, with the evidence attached

The initial frozen benchmark selected **compact histogram gradient boosting** using January–June 2025 validation MAE. On **8,405 held-out hourly observations** from January 1 through December 17, 2026, it achieved:

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Mean absolute error | **139.71 MWh** | Average absolute error per hourly interval |
| Weighted absolute percentage error | **8.74%** | Total absolute error divided by total reported energy |
| MAE reduction versus repeating the previous week | **31.45%** | Previous-week baseline MAE was 203.81 MWh |
| Empirical coverage of the nominal 90% band | **86.28%** | Coverage fell short of the target; the band is not a guarantee |

These are historical evaluation results, not a claim about deployed performance. Daily production forecasts use a separately retrained model. Their predictions are saved before the target intervals begin and scored only after reported actuals become available. The forward-monitoring panel remains unscored until those outcomes arrive.

The exact values, split boundaries, counts, and candidate results are preserved in [evaluation.json](artifacts/evaluation/evaluation.json), [selection.json](artifacts/evaluation/selection.json), and [holdout_predictions.csv](site/holdout_predictions.csv). The benchmark is frozen; scheduled runs do not keep tuning against its 2026 test results.

## Explore the dashboard

The dashboard has three views:

- **Forecast:** the next 24 whole hourly intervals, predicted peak and peak time, total forecast energy, an empirical uncertainty band, and an optional previous-week comparison.
- **Model check:** actual versus predicted demand, selectable models, date and window controls, a comparison table, monthly errors, peak metrics, feature importance, and the chronological evaluation design.
- **Data & operations:** latest reported actual, last successful refresh, source quality counts, model metadata, issued-forecast monitoring, recent runs, and downloadable records.

Eastern and UTC display modes keep the time convention explicit. Charts support keyboard inspection and include data-table alternatives; the layout adapts to mobile screens. Freshness indicators update while the page is open. Reload the page to load a newly published forecast.

**Read the units carefully:** each value is energy in **MWh during a one-hour interval**, identified by its **UTC ending timestamp**. The interface does not present it as instantaneous power. The 24-hour total adds the 24 interval-energy predictions. A high predicted peak is a demand estimate, not an outage warning.

## What runs each day

The automation schedule is **18:37 UTC daily**: **1:37 p.m. Eastern Standard Time** or **2:37 p.m. Eastern Daylight Time**. The UTC schedule stays fixed through daylight saving time. It is a scheduled start, not a guaranteed publication deadline; source availability, job queues, processing, and deployment affect when the update appears. GitHub documents possible delays and dropped scheduled jobs, and public scheduled workflows may be disabled after prolonged repository inactivity. See the [GitHub scheduling documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) and check the actual [Actions history](https://github.com/DrWilliams1/grid-forecast-lab/actions).

**Automatic source recovery:** two additional checks run at **22:37 and 02:37 UTC** (5:37 p.m. and 9:37 p.m. EST; one hour later in EDT). Each can request one normal production refresh only when a verified live source check in the preceding 24 hours was blocked by missing reported demand. Its run ID and attempt must match the newest main-branch refresh, which must have completed with failure. A healthy run, another failure type, an obsolete or unverified/cached receipt, or an already active production refresh causes a skip. There is no recursive retry loop. The ordinary freshness, feature-coverage, immutable-ledger, and frozen-benchmark checks still govern every requested refresh.

When upstream observations are unavailable, the dashboard distinguishes the **latest source check** from the **source vintage used for the retained forecast**. The waiting banner and `latest_source_check.json` show the actual retrieval time, required cutoff, latest valid actual, missing/imputed interval counts, and source fingerprints. Estimated or adjusted source values are not relabeled as reported demand. A successful deployment of that waiting page does not mean that a new forecast was issued.

A refresh performs this sequence:

1. Fetch or conditionally revalidate the official EIA JEA workbook, recording retrieval metadata and SHA-256 hashes.
2. Extract reported hourly demand and quality flags into a verified canonical snapshot. Validate schema, timestamps, duplicate hours, values, and provenance.
3. Load the frozen model choice. Retrain that configuration using the eligible historical labels available at the new forecast origin, reserving about 60 recent days for interval calibration.
4. Require sufficient source freshness and feature coverage, then forecast 24 genuinely future whole hourly intervals.
5. Append the new issuance to the ledger and attach newly available actuals to older unscored predictions.
6. Generate the dashboard, CSV downloads, model card, manifests, and monitoring state for publication.

```mermaid
flowchart TD
    E["Official EIA workbook"] --> D["Verified hourly snapshot"]
    S["Frozen validation selection"] --> M["Daily fit and calibration"]
    D --> M
    M --> F["24 future hourly predictions"]
    F --> L["Issued forecast ledger"]
    D --> A["Later actuals and scoring"]
    L --> A
    F --> P["Static dashboard and downloads"]
    A --> P
    M --> I["Runnable local prediction API"]
```

The source is a delayed workbook export. The public site shows the **latest successful batch**, not a real-time telemetry stream. A failed refresh records an error and marks the previous result as stale when a saved dashboard exists. The browser also flags old source data, old successful runs, and expired forecast intervals instead of retaining a permanent green status.

The [production workflow](.github/workflows/refresh.yml) reads reviewed source and the frozen benchmark from `main`. It restores and persists canonical data, the issuance ledger, run history, current model metadata, and the published site on the separate [`data` branch](https://github.com/DrWilliams1/grid-forecast-lab/tree/data). The `site/` directory on `main` is an initial seed; **the public Pages URL and `data` branch hold the latest production state**. Successful model binaries and run evidence are retained as Actions artifacts for 14 days. The [CI workflow](.github/workflows/ci.yml) checks proposed changes, while production also gates each refresh on contract tests and verifies that frozen evaluation and already recorded ledger values stay intact.

### Does the dataset grow?

Usually, as EIA publishes additional hourly timestamps. The dashboard's **row count is the number of distinct hourly source records since January 2022**, not a document count and not the number of refreshes. A refresh reconstructs the canonical snapshot from the current workbook; it does not append duplicate copies of yesterday's rows. Corrections to previously published values can also change the snapshot.

The initial audited snapshot contained **43,494 source rows**, including **43,445 reported observations**, **25 internal missing demand values**, and **24 trailing forecast-only rows**. Those last 24 rows contained operator forecasts, not observed demand. There were **601 source UTC-offset flags**, retained for inspection and separate evaluation. See the published [data_quality.json](https://drwilliams1.github.io/grid-forecast-lab/data_quality.json) for the current counts and the source receipt.

The forecast ledger grows separately: each new forecast identity contributes 24 prediction rows. The monitored scored-hour count increases when later source refreshes supply actuals. Repeated requests for the same stored forecast identity do not duplicate that issuance. A distinct rerun can overlap target hours, so scored forecast-hour rows need not equal unique observed hours.

## Why this is an ML engineering project

| Engineering concern | Implementation and evidence |
| --- | --- |
| Real acquisition and provenance | Official workbook, conditional HTTP requests, bounded retries, strict parser, source/canonical hashes, and validated cached reads in [data.py](src/grid_forecast/data.py) |
| Availability-aware features | One shared builder for training and inference; 24-hour availability assumption, demand lags of 48 hours or more, Eastern calendar features, and missingness signals in [features.py](src/grid_forecast/features.py) |
| Honest model selection | Six fixed candidates, chronological validation selection, separate calibration, and an untouched test period in [evaluation.py](src/grid_forecast/evaluation.py) |
| Uncertainty that can be checked | Residual-calibrated bands with observed coverage and width reported alongside point error |
| Artifact traceability | Model metadata records feature/source-code hashes, software versions, training/calibration cutoffs, and a model version |
| Durable monitoring | Stored predictions retain their original values; later observations are attached with observation timestamps in [pipeline.py](src/grid_forecast/pipeline.py) |
| Two delivery surfaces | A responsive static dashboard plus a locally runnable [FastAPI service](src/grid_forecast/api.py) using the same forecasting function |
| Behavior-focused checks | Provenance-backed source fixtures, causal cutoff mutation checks, daylight-saving checks, and serialized-model round trips in [tests](tests) |

### Availability and quality rules

At origin `O`, the model predicts interval endings `O+1h` through `O+24h` using source observations ending no later than `O−24h`. Demand lags begin at **48 hours**, so even the final prediction respects that boundary. The origin is the next whole UTC hour at or after the actual run time, rather than a historical timestamp chosen to make an old dataset appear fresh.

Missing labels are never filled. Feature inputs may carry a prior valid value forward for at most six hours; missingness indicators remain available. **New production issuance additionally requires at least 75% raw observed inputs in each 24-, 72-, and 168-hour rolling window for every future target.** This operational gate was added after the benchmark and does not retrospectively filter its cohorts or change the selected model. The [methodology](docs/METHODOLOGY.md#missing-data-and-the-production-coverage-gate) explains the distinction and the 29 affected historical validation rows.

Historical source records can be revised, and per-value historical publication timestamps are unavailable. The benchmark is a chronological retrospective experiment under an explicit availability assumption. It is not an exact replay of everything a forecaster could have downloaded on each historical day.

## Run it locally

Use **Python 3.12**, the tested automation version, and the pinned dependency set below. The package declares Python 3.11 or newer, but matching the tested interpreter and pins makes reproduction more reliable. The first source download was approximately 61 MB in the audited snapshot. The core pipeline needs **no paid service and no EIA API key**: it downloads EIA's public workbook directly.

```bash
git clone https://github.com/DrWilliams1/grid-forecast-lab.git
cd grid-forecast-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -v
grid-forecast refresh
python -m http.server 8000 --directory site
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open [http://localhost:8000](http://localhost:8000) after the refresh completes. Keep commands in the repository root, or supply the CLI's `--root` argument.

| Command | Purpose |
| --- | --- |
| `grid-forecast refresh` | Acquire data, reuse the frozen selection or create the initial experiment, retrain, issue, update monitoring, and build the site |
| `grid-forecast refresh --cached` | Run the same pipeline against a verified existing snapshot; freshness and input-quality rules still apply |
| `grid-forecast ingest` | Refresh and validate the source snapshot only |
| `grid-forecast evaluate` | Run the initial chronological experiment on cached data; refuses to overwrite an existing frozen benchmark |
| `grid-forecast forecast` | Print a future forecast from the saved model and cached data without retraining or adding a ledger issuance |

For additional research, use a separate experiment copy and declare a new evaluation design. Preserve the original benchmark rather than deleting it to repeatedly retest changes on the same 2026 outcomes. Re-fetching the workbook later can change historical values; source hashes identify the vintage used for a recorded result.

### Run the local API

After a successful `grid-forecast refresh`, start a separate terminal in the repository:

```bash
uvicorn grid_forecast.api:app --host 127.0.0.1 --port 8001
```

Interactive API documentation is at [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs).

| Endpoint | Response |
| --- | --- |
| `GET /health` | Whether a local model artifact exists; this is not a source-freshness assertion |
| `GET /model` | Saved model metadata, feature contract, software versions, and training/calibration boundaries |
| `GET /forecast` | The next eligible 24-hour forecast using the saved artifact and verified cached data |

`GET /forecast?origin=...` accepts a whole-hour UTC origin at or after actual request time. Invalid or stale forecasting conditions return HTTP 409; a missing model returns HTTP 503 for prediction requests. `GRID_PROJECT_DIR` can point the API at a different project directory. Use a model artifact created by a trusted local training run. API inference does not refresh EIA data or append to the production ledger; the scheduled `refresh` pipeline owns those actions.

**GitHub Pages serves the HTML/JSON/CSV batch outputs. It does not run this Python API.** Pages supports public repositories on GitHub Free; see [GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages). An always-on external API deployment would be a separate hosting choice.

## Repository guide

| Location | Contents |
| --- | --- |
| `src/grid_forecast/` | Acquisition, features, candidates, evaluation, training, inference, CLI, and API |
| `web/dashboard.template.html` | Self-contained dashboard template with no external chart or font dependencies |
| `site/` | Dashboard, forecast/evaluation CSVs, model card, metadata, and manifests; initial seed on `main`, latest publication on `data` and Pages |
| `data/` | Locally acquired workbook, canonical hourly CSV, and source manifest |
| `artifacts/evaluation/` | Frozen selection, evaluation report, predictions, and benchmark source receipt |
| `artifacts/production_model.*` | Locally generated current model artifact and readable metadata |
| `state/` | Durable issued-forecast ledger and recent run records |
| `tests/` | Contract tests and small fixtures extracted from real EIA observations |
| `docs/METHODOLOGY.md` | Detailed research design, equations, limitations, and engineering decisions |
| `.github/workflows/` | Scheduled production refresh/publication and pull-request contract checks |
| `requirements-lock.txt` | Exact tested dependency versions used by automation and the local setup above |

## Explain it to someone

> I built an automated electricity-demand forecasting system using real federal energy data. Each day it checks the data, trains the selected model, publishes the next 24 hourly predictions with uncertainty, and saves those predictions so they can be evaluated when the actual demand arrives. The dashboard shows both the forecast and the evidence behind it, including data freshness, historical model comparisons, and live operating history.

For a technical audience, add that selection uses a chronological validation block, the 2026 benchmark stays frozen, production uses an explicit source-availability cutoff, and uncertainty coverage is measured rather than assumed.

## Attribution and license

Original project code and documentation are provided under the [MIT License](LICENSE). EIA source data are separately attributed government data; the MIT license does not replace EIA's data terms or claim ownership of those observations. See [EIA Copyrights and Reuse](https://www.eia.gov/about/copyrights_reuse.php).

Source: **U.S. Energy Information Administration, Form EIA-930, JEA workbook**. The initial audited workbook reported a last-modified time of **December 17, 2026, 17:19:52 UTC** and was retrieved **December 18, 2026, 01:53:39 UTC** (December 17 in Eastern time). Subsequent receipts are recorded in the published source manifest. Definitions and source caveats are in [About the EIA-930 data](https://www.eia.gov/electricity/930-content/about.html).

This independent research project is not affiliated with or endorsed by EIA or JEA and is not an operational dispatch system.
