# Methodology and operating contract

Grid Forecast Lab is an independent, reproducible electricity-demand forecasting project by **Joe B. Williams, PhD**. This document explains the actual implementation, the initial frozen experiment, and the daily production pipeline. Numerical benchmark results below come from the committed [evaluation report](../artifacts/evaluation/evaluation.json); live run metadata and forecasts change on subsequent refreshes.

## 1. Forecasting question and units

The target is reported electricity demand for the **JEA balancing authority**, serving the Jacksonville, Florida area. For each issuance, the system predicts energy for **24 future one-hour intervals**. It also reports the largest predicted interval, its ending time, and the sum of the 24 interval predictions.

Values are **MWh per one-hour interval**, and the canonical timestamp is the **UTC hour ending**. For example, `2026-12-18T04:00:00Z` identifies the interval from 03:00 to 04:00 UTC. It is not an instantaneous measurement at 04:00. Although the numerical value of one hour's MWh equals its average MW over that hour, this project keeps the source energy unit throughout. A 24-hour total is therefore expressed in MWh as well.

The dashboard can display ending timestamps in UTC or `America/New_York`. Features describing an operating hour use its **start**, one hour before its ending timestamp. This matters at midnight and during daylight saving transitions. UTC remains the unique storage key when Eastern clock labels repeat.

The research question concerns demand levels and forecast errors. There are no outage labels, outage probabilities, grid-dispatch decisions, customer billing predictions, or claims of grid-wide coverage.

## 2. Source and canonical data

### Acquisition and provenance

The source is EIA's public [JEA workbook](https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx), with definitions in [About the EIA-930 data](https://www.eia.gov/electricity/930-content/about.html). The project reads the workbook's `Published Hourly Data` and `Known Data Issues` sheets. This route needs no API key or paid data subscription.

[data.py](../src/grid_forecast/data.py) downloads with conditional HTTP headers when available, bounds transient retries, checks size and workbook structure, and records the URL, retrieval time, response metadata, and SHA-256. The canonical CSV receives its own hash. Cached reads verify that hash and recheck schema and summary fields; a cached file is not accepted simply because it exists.

Source extraction starts at `2022-01-01T00:00:00Z`. It requires JEA rows, unique whole-hour UTC timestamps, the expected columns, and corresponding quality records. The parser reports gaps in the source index instead of silently creating canonical observations. The feature builder can reindex internally to a regular grid while retaining missingness.

The initial audited workbook was last modified on **December 17, 2026, at 17:19:52 UTC**, and retrieved on **December 18 at 01:53:39 UTC**—the evening of December 17 in Eastern time. Its source receipt is preserved in [the benchmark source manifest](../artifacts/evaluation/source_manifest.json). Current quality and retrieval metadata are published in [data_quality.json](https://drwilliams1.github.io/grid-forecast-lab/data_quality.json).

### What counts as observed ground truth

The target comes from the reported `Demand` column. A valid target must be finite, positive, not marked as imputed, and free of a demand-range error. Missing reported demand is never replaced with EIA's adjusted/imputed series or the operator's forecast. Operator forecasts are retained as a reference column but are excluded from model features and target scoring.

An offset warning or a broad source issue does not automatically erase demand. The canonical EIA UTC timestamp is retained. Broad issues can concern other variables, while an offset flag alone does not prove that the canonical demand timestamp is incorrect. The report includes a separate offset-flagged error slice rather than inventing timestamp corrections.

| Initial snapshot measure | Value |
| --- | ---: |
| Distinct source hour rows | 43,494 |
| Reported finite demand observations | 43,445 |
| Valid targets under the stated rules | 43,445 |
| Internal missing reported targets | 25 |
| Source imputed-demand flags | 25 |
| Trailing rows containing forecasts but no actual | 24 |
| UTC-offset flags | 601 |
| Broad source issues | 476 |
| Demand-range flags | 0 |
| Missing timestamps in the source's hourly grid | 0 |

The source file extends through `2026-12-18T05:00:00Z`, but the latest valid actual is **`2026-12-17T05:00:00Z`**. The remaining 24 timestamps are forecast-only. Using the final row as the actual-data cutoff would falsely imply another day of observations.

The canonical dataset is a refreshed, unique-hour snapshot. Its row count generally grows with newly published timestamps, while past values and flags can be revised. Neither a second download nor a second successful run creates another copy of the historical rows.

## 3. Information availability and forecast origins

Let `O` be a whole-hour UTC origin and `h` be one of the horizons 1 through 24. The target ending timestamp is:

`t = O + h hours`

The declared information boundary is:

`available_through = O − 24 hours`

The live origin is the next whole UTC hour at or after actual pipeline execution time. It is determined after ingestion and any initial benchmark work, and checked again after fitting. If processing crosses the origin, the pipeline advances it and refits against the corresponding cutoff. The first target is the hour ending `O+1h`, so every forecasted interval starts after issuance; the system does not backdate a live origin to accommodate an old source.

The **24-hour availability buffer is a modeling assumption**, not a claim that all EIA products have exactly that publication delay. Historical per-observation publication timestamps are unavailable in this workbook. EIA may later revise historical observations. The experiment therefore evaluates chronological forecasting on one retrieved vintage under the stated lag assumption, rather than reconstructing an exact archive of what was public at every past origin.

### Why demand lags start at 48 hours

For any future target, the freshest demand feature is at `t−48h`. Because `h ≤ 24`:

`t−48h = O+h−48h ≤ O−24h`

Thus the last target uses the boundary exactly; earlier targets use older data. Rolling demand statistics also end at `t−48h`. A 24-hour demand lag would violate the stated availability boundary at later horizons, so it is not used.

At live inference, the raw series is explicitly truncated at `available_through` before feature construction. The source must contain a valid actual through that boundary. All 24 target feature vectors must be finite and match the saved feature schema. A failure raises an error instead of generating a substitute forecast.

The frozen experiment assigns origins at **00:00 UTC**, with hour endings 01:00 through the following 00:00 belonging to that origin. This supplies reproducible horizon and complete-day groupings. Scheduled production normally uses the next whole hour after the 18:37 UTC job starts. The historical experiment is not a replay of that exact operating schedule or of daily production retraining.

## 4. Features and missing inputs

[features.py](../src/grid_forecast/features.py) is shared by offline evaluation, daily training, CLI inference, and the API. The current contract contains **38 features**:

| Family | Variables and purpose |
| --- | --- |
| Demand lags | Demand 48, 72, 168, and 336 hours before the target |
| Lag missingness | Whether each lag's original observation was missing or invalid |
| Rolling summaries | Mean and population standard deviation over 24, 72, and 168 hours, all ending at target minus 48 hours |
| Observation coverage | Raw valid-observation fraction in each rolling window |
| Recent change | 48-hour lag minus 168-hour lag |
| Calendar | Eastern interval-start hour, weekday, weekend, UTC offset, weekday indicators, and federal-holiday indicator |
| Cyclical calendar | First and second sine/cosine harmonics for local hour and day of year |

There are no future observed weather features, operator-forecast features, or features that consume target-period demand. Calendar values are knowable in advance. Missingness flags distinguish a carried input from an original reported value.

### Missing data and the production coverage gate

The target series is immutable during feature construction. For inputs only, valid demand can be carried forward for **at most six consecutive hours**. Longer gaps stay missing. Each rolling mean/standard deviation requires at least 75% of its window's entries to be nonmissing **after this bounded input fill**. Raw observation fractions are computed separately, before fill.

The initial frozen experiment admitted positive valid labels whose full feature vectors were finite. That criterion can admit a row with less than 75% *raw* coverage when short gaps are filled. A later conservative operating rule requires **at least 75% raw observed coverage in every 24-, 72-, and 168-hour window for every newly issued target**. It is checked in `build_forecast`, and model metadata records it as `live_quality_gate`.

This distinction is deliberate and disclosed. The operating gate was added **after the initial benchmark**, and it does not change shared feature values, retrospectively filter the experiment, or rerun model selection. In the audited snapshot, **29 eligible historical rows** fell below the new raw-coverage rule. All were in the 2025 validation block and consequently the subsequent refit block; there were zero in the original training, calibration, or 2026 test blocks. The published validation result and all reported cohort counts retain those rows.

Any future experiment that uses a different cohort rule should be declared as a separate experiment with its own artifacts. The existing test result should not be silently restated on an easier subset.

## 5. Chronological selection, calibration, and testing

The experiment in [evaluation.py](../src/grid_forecast/evaluation.py) uses explicit calendar boundaries. Rows also need valid labels and finite features, so counts differ from simple calendar-hour totals. Lag warm-up excludes the beginning of 2022.

| Block | Exact boundaries or final eligible label, UTC | Eligible rows | Purpose |
| --- | --- | ---: | --- |
| Initial training | Through `2024-12-31T00:00:00Z` | 25,944 | Fit each fixed candidate for validation |
| Validation | `2025-01-01T01:00:00Z` through `2025-06-30T00:00:00Z` | 4,237 | Select minimum validation MAE |
| Refit | All eligible history through `2025-06-30T00:00:00Z` | 30,186 | Fit candidates for independent calibration and test |
| Calibration | `2025-07-01T01:00:00Z` through `2025-12-31T00:00:00Z` | 4,392 | Estimate an interval radius for each candidate |
| Frozen test | `2026-01-01T01:00:00Z` through `2026-12-17T05:00:00Z` | 8,405 | Report performance without changing selection |

Training labels end at least 24 hours before the first validation origin. Validation/refit labels and calibration labels likewise stop at the relevant availability boundary before the next stage. These purges apply to labels as well as to feature inputs. The refit block includes all eligible earlier history, including observations omitted by the first training boundary's purge; its count is not simply the sum of the training and validation counts.

The candidate with the lowest validation MAE wins. Ties resolve in the declared candidate order. The selection file is written **before** calibration and test metrics are computed. Subsequent scheduled runs load that stored selection and report, rather than allowing new test results to choose a different configuration.

The test source region contains 8,429 source rows: 8,405 eligible observed targets and 24 unobserved forecast-only rows. No valid 2026 test target was excluded for missing features in this snapshot.

### Fixed candidate set

| Candidate | Definition |
| --- | --- |
| `lag48` | Repeat demand from 48 hours earlier |
| `weekly` | Repeat demand from 168 hours earlier |
| `weekly_blend` | Average the 168- and 336-hour lags |
| `ridge` | Standardize features, then ridge regression with `alpha=100` |
| `hgb_small` | Histogram gradient boosting: learning rate 0.06, 160 iterations, 15 maximum leaves, 40 minimum samples per leaf, L2 regularization 5 |
| `hgb_wide` | Histogram gradient boosting: learning rate 0.05, 220 iterations, 31 maximum leaves, 50 minimum samples per leaf, L2 regularization 10 |

Both boosting candidates use squared-error loss, `random_state=42`, and `early_stopping=False`; there is no hidden random early-stopping validation split. All predictions are clipped at zero. Candidate settings are defined in [models.py](../src/grid_forecast/models.py).

### Initial recorded results

| Candidate | Validation MAE | Test MAE | Test RMSE | Test WAPE | Test band coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeat 48 hours earlier | 162.46 | 172.38 | 250.54 | 10.78% | 85.37% |
| Repeat previous week | 225.00 | 203.81 | 292.28 | 12.74% | 84.05% |
| Two-week seasonal average | 208.83 | 182.26 | 260.05 | 11.40% | 84.60% |
| Ridge regression | 197.60 | 141.09 | 206.54 | 8.82% | 86.00% |
| **Gradient boosting · compact** | **143.74** | **139.71** | **206.59** | **8.74%** | **86.28%** |
| Gradient boosting · flexible | 144.78 | 139.93 | 208.29 | 8.75% | 85.18% |

MAE and RMSE are in MWh per hourly target. The small differences among the three learned models on the test set are descriptive. No significance test establishes that one is universally superior, and the selected model remains the validation winner even where another metric favors a different candidate.

## 6. Metrics and uncertainty

For valid targets `y`, predictions `p`, and `n` scored rows:

- **MAE:** `sum(abs(y−p)) / n`.
- **RMSE:** `sqrt(sum((y−p)^2) / n)`; larger errors receive more weight.
- **WAPE:** `100 × sum(abs(y−p)) / sum(abs(y))`.
- **Skill versus weekly:** `100 × (1 − model_MAE / weekly_MAE)`.
- **Coverage:** percentage of scored targets lying inclusively between their lower and upper band limits.
- **Mean band width:** average `upper−lower`, in MWh.

The selected model's **31.45% skill** is a reduction in MAE relative to the previous-week baseline. It is not “31.45% accuracy,” and `100−WAPE` is not a calibrated probability of a correct prediction.

### Residual-calibrated intervals

For each candidate, the refitted estimator predicts the separate calibration block. The absolute residuals determine one common radius for its hourly predictions. With `n` calibration residuals and target level `0.90`, the implementation calculates:

`q = min(1, ceil((n+1) × 0.90) / n)`

It then uses NumPy's `quantile(..., q, method="higher")` and forms `[max(0, p−radius), p+radius]`. This describes the exact interpolation convention in the implementation. The historical compact model's radius was **260.65 MWh**, and mean test width was **521.31 MWh**.

The nominal 90% band covered **86.28%** of test targets, **3.72 percentage points below** its intended level. Temporal dependence, changing conditions, and calibration/test distribution differences mean the nominal level is not a finite-sample coverage guarantee for this use case. The system reports achieved coverage openly. These are individual hourly bands; they are not a joint 90% band for all 24 future hours or a calibrated band for daily total energy.

### Additional diagnostics

The high-demand threshold is the 90th percentile of refit-period targets: **2,126 MWh**. Across **1,148** test targets at or above that threshold, selected-model MAE was **256.52 MWh**. The absolute difference between predicted and actual daily maxima averaged **193.10 MWh** over **350 complete UTC forecast-origin days**. This measures peak magnitude error; it is not peak-timing accuracy.

For the **96** offset-flagged test hours, MAE was **82.32 MWh**, versus **140.37 MWh** for **8,309** unflagged hours. The unequal populations and conditions prevent a causal conclusion that flags improve accuracy or prove timestamp correctness.

The report also groups selected-model errors by month, local operating hour, and assigned horizon. Permutation importance uses a model fitted only on the original training block, every fourth validation row, two shuffles, and seed 42. It reports the increase in validation MAE when a feature is shuffled. Correlated lag and rolling features can share information, so this is a limited predictive diagnostic rather than a causal explanation.

## 7. Daily production fit and future accountability

Production reuses the selected **configuration**, not the frozen benchmark estimator. For the new origin, eligible labels are restricted to the availability cutoff. About the latest 60 days are reserved for calibration, with a 24-hour gap between the last fitting label and the calibration-origin boundary. The estimator is fitted on earlier eligible history, and its new radius comes from the reserved recent block. Minimum sample checks require at least 1,000 fitting rows and 500 calibration rows.

The published [model_metadata.json](https://drwilliams1.github.io/grid-forecast-lab/model_metadata.json) records the actual boundaries and row counts, feature order and contract, current radius, operating quality gate, data/code hashes, Python/package versions, and model version. Daily production can learn from 2026 outcomes once they are available without changing the original historical benchmark. Its future performance must be judged through the issued ledger.

### Issuance ledger semantics

[pipeline.py](../src/grid_forecast/pipeline.py) appends 24 rows for a new identity formed from the origin and model version. Each row records issuance time, target ending timestamp, point prediction, lower/upper limits, source hash, model identity, and initially empty actual fields. Duplicate `(forecast_id, timestamp_utc)` pairs are rejected, and an existing identity is not appended twice.

On a later successful refresh, valid observed outcomes are attached to previously unscored rows. The ledger preserves both the original prediction and the first attached actual, together with `actual_observed_at_utc`. It does not silently revise a stored prediction or overwrite an already attached outcome when a later source vintage changes. A future analysis of revised outcomes would require a separately declared reconciliation view.

Consequently, historical benchmark metrics and forward-monitoring metrics answer different questions. Zero scored rows means no issued forecast has yet received its actual outcome. It does not mean zero error. Counts measure forecast-hour rows; reruns with distinct forecast identities can cover overlapping target hours.

Recent execution records are retained separately, with the most recent 90 runs in `state/runs.json`. The current pipeline publishes the ledger alongside the latest batch outputs. CLI/API prediction requests outside `refresh` do not themselves create a monitored issuance.

## 8. Automation, freshness, and delivery

The scheduled target is **18:37 UTC daily** (`37 18 * * *`), equivalent to **1:37 p.m. EST / 2:37 p.m. EDT**. The run is best effort. GitHub's [schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) describes queue delays, possible dropped jobs, default-branch behavior, and inactivity-related disabling. A manual workflow run can recover an interrupted schedule. The latest successful-run timestamp is evidence of execution; a cron expression alone is not.

Two source-recovery opportunities at **22:37 and 02:37 UTC** inspect the last published status. Each dispatches at most one ordinary main-branch refresh only for a verified live `source_not_ready` receipt checked within the preceding 24 hours, with an actual cutoff gap and no queued/running production refresh. The published status must match the newest main refresh's run ID and attempt, whose GitHub outcome must be completed/failure. Other errors, successful state, obsolete or incomplete metadata, cached-only checks, and unverified source candidates do not trigger automatic retry. These checks are independent scheduled executions; they do not recursively dispatch themselves, weaken the source cutoff, or change model selection. The same GitHub scheduling limitations apply.

A failed source-dependent issuance now records `latest_source_check` separately from the retained forecast's original provenance. It includes receipt timestamps and hashes, the attempted future origin/cutoff, the latest reported/valid hour, and missing/imputed counts over the explicitly recorded interval from the last valid hour +1h through the required cutoff. Missing and imputed counts may overlap. Only a source that was actually checked in the attempt, matched the durable snapshot, and passed workflow verification is marked verified for automated recovery. A failure before acquisition or a verification rollback cannot relabel an old receipt as a fresh source check.

The public delivery artifact is a static HTML dashboard with embedded JSON and real CSV/report downloads. [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages) serves those files. The included FastAPI application runs separately against a local model and cached data; it is not a hosted Python process behind the Pages URL.

The [production workflow](../.github/workflows/refresh.yml) keeps reviewed source and frozen evaluation on `main`, while the [`data` branch](https://github.com/DrWilliams1/grid-forecast-lab/tree/data) stores canonical data, the forecast ledger, run history, current model metadata, and latest site outputs. The `main` branch's `site/` is the initial seed rather than an automatically updated production view. Runs are serialized; state is persisted with a non-force push before Pages publication. Tests and post-run checks protect benchmark hashes and previously recorded ledger values. Model binaries and run evidence have 14-day Actions artifact retention. [CI](../.github/workflows/ci.yml) separately validates proposed source changes.

The browser calculates ages from the supplied UTC instants and its current clock. It checks for a source age above **24 hours**, last successful-run age above **36 hours**, incomplete data, failed refresh status, expired forecast windows, and clock inconsistency. These display rules complement the stricter inference cutoff and input-coverage gates. The `source_age_hours` captured in a manifest is an audit value from that run, not a permanently current age.

For example, at **December 18, 2026, 02:04 UTC**, an actual ending **December 17 at 05:00 UTC** is about **21 hours 4 minutes old**. Switching between Eastern and UTC must not change that elapsed duration. Formatting changes the clock label, not the underlying instant.

A source or inference failure raises an error and preserves usable saved data. When a previous dashboard exists, the pipeline marks its saved forecast stale and records the failure reason. The old issuance remains available for inspection. The page must be successfully deployed for the new failure message to appear publicly; if no deployment occurs, its client-side age/expiry checks still identify an aging snapshot. A first-ever failed run cannot manufacture a successful dashboard.

## 9. Verification, reproducibility, and limits

The [tests](../tests/test_contracts.py) use small, provenance-backed extracts of the real EIA source. Behavioral checks cover reported-versus-imputed targets, future forecast-only rows, quality flags, missing schemas and duplicate times, exact 24-hour horizon semantics, and model serialization. A causal mutation check changes every source value after the declared cutoff and requires identical feature values for all horizons. Eastern daylight-saving transitions and bounded input fill have dedicated checks.

Use Python 3.12 and install [requirements-lock.txt](../requirements-lock.txt), then install the project with `python -m pip install --no-deps --no-build-isolation -e .`, matching automation. Run the suite with `python -m unittest discover -s tests -v`. Test success verifies these contracts; it does not establish future forecast quality. Source data, software versions, and code hashes matter for reproduction. A later workbook can contain revisions even if requested from the same URL. The frozen report, source receipt, and prediction CSV preserve what was evaluated, but a hash by itself cannot reconstruct an unavailable old source file.

Material limits remain:

- One balancing authority, six fixed candidates, and one 2026 held-out period do not establish broad regional or long-term superiority.
- The frozen benchmark uses one revised source vintage and an assumed 24-hour availability boundary; it is not a historical publication-vintage replay.
- No weather forecasts, outages, special-event calendars, or external economic drivers are included. These would require new data contracts and an independently declared evaluation.
- Hourly errors are dependent. Nominal interval levels do not guarantee coverage, and the observed historical band undercovered.
- The frozen estimator and midnight benchmark origins differ from daily production retraining and issuance timing. Forward results need time to accumulate.
- Current monitoring exposes source freshness, execution history, and forecast error. It is not a comprehensive alerting, drift-detection, or automatic rollback service.
- Free static hosting and scheduled automation provide a useful public deployment, not an operational service-level guarantee.

Useful next experiments include archived weather forecasts known at issuance, expanding-window evaluation across multiple years and authorities, origin/horizon-aware calibration, and explicit drift thresholds. Those are research directions, not features claimed by the current release. Each should preserve the existing benchmark and be evaluated in a new, declared experiment.

## Sources and implementation references

- [EIA JEA workbook](https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx) and [EIA-930 definitions](https://www.eia.gov/electricity/930-content/about.html).
- [EIA Copyrights and Reuse](https://www.eia.gov/about/copyrights_reuse.php); source observations are separately attributed from the project's MIT-licensed code.
- [Acquisition and target policy](../src/grid_forecast/data.py), [shared feature builder](../src/grid_forecast/features.py), [fixed candidates and metric definitions](../src/grid_forecast/models.py), and [chronological experiment](../src/grid_forecast/evaluation.py).
- [Frozen selection](../artifacts/evaluation/selection.json), [full evaluation](../artifacts/evaluation/evaluation.json), [benchmark source receipt](../artifacts/evaluation/source_manifest.json), and [per-hour held-out predictions](../site/holdout_predictions.csv).
- [Production pipeline and ledger](../src/grid_forecast/pipeline.py), [local API](../src/grid_forecast/api.py), and [current run manifest](https://drwilliams1.github.io/grid-forecast-lab/run_manifest.json).

The project is independent of EIA and JEA. Forecasts, transformations, and interpretations are this project's work and do not imply source-provider endorsement.
