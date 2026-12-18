"""One shared causal feature builder for offline evaluation and live inference.

For issuance O, predict hour endings O+1 ... O+24. Source observations must
end no later than O-24. Every feature's most recent source is target-48,
which satisfies that contract even at the final horizon. EIA historical
revisions are not historical publication-time evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

FEATURE_DELAY_HOURS = 24
HORIZON_HOURS = 24
LAGS = (48, 72, 168, 336)
INPUT_FORWARD_FILL_LIMIT = 6


def utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def origin_for_target(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Daily UTC origins; a midnight hour-ending belongs to the prior origin."""
    return (index - pd.Timedelta(hours=1)).floor("D")


def build_features(data: pd.DataFrame, targets=None, available_through=None) -> pd.DataFrame:
    required = {"timestamp_utc", "demand_mwh", "valid_target"}
    if not required <= set(data.columns):
        raise ValueError(f"Missing canonical columns: {sorted(required - set(data.columns))}")
    stamps = pd.DatetimeIndex(pd.to_datetime(data.timestamp_utc, utc=True))
    if stamps.has_duplicates:
        raise ValueError("Duplicate hour-ending UTC timestamps")
    if not stamps.is_monotonic_increasing:
        raise ValueError("Canonical timestamps must be sorted")
    requested = stamps if targets is None else pd.DatetimeIndex(pd.to_datetime(targets, utc=True))
    if requested.empty:
        raise ValueError("No requested target hours")
    if requested.has_duplicates or any(t != t.floor("h") for t in requested):
        raise ValueError("Target timestamps must be unique whole UTC hours")
    y = pd.Series(data.demand_mwh.to_numpy(dtype=float), index=stamps)
    valid = pd.Series(data.valid_target.to_numpy(dtype=bool), index=stamps)
    y = y.where(valid & np.isfinite(y) & (y > 0))
    if available_through is not None:
        cutoff = utc(available_through)
        y = y.loc[y.index <= cutoff]
    if y.empty:
        raise ValueError("No observations at or before the availability cutoff")
    full_index = pd.date_range(min(y.index.min(), requested.min()), max(y.index.max(), requested.max()), freq="h", tz="UTC")
    raw = y.reindex(full_index)
    # Input-only causal carry-forward; targets remain the untouched reported series.
    filled = raw.ffill(limit=INPUT_FORWARD_FILL_LIMIT)
    x = pd.DataFrame(index=full_index)
    for lag in LAGS:
        x[f"lag_{lag}"] = filled.shift(lag)
        x[f"lag_{lag}_was_missing"] = raw.isna().shift(lag, fill_value=True).astype(float)
    shifted = filled.shift(48)
    original_shifted = raw.shift(48)
    for window in (24, 72, 168):
        r = shifted.rolling(window, min_periods=max(2, int(window * .75)))
        x[f"mean_{window}_ending_lag48"] = r.mean()
        x[f"std_{window}_ending_lag48"] = r.std(ddof=0)
        x[f"observed_fraction_{window}"] = original_shifted.notna().astype(float).rolling(window, min_periods=window).mean()
    x["recent_week_change"] = x.lag_48 - x.lag_168
    local_start = (full_index - pd.Timedelta(hours=1)).tz_convert("America/New_York")
    hour = local_start.hour.to_numpy()
    weekday = local_start.dayofweek.to_numpy()
    day_of_year = local_start.dayofyear.to_numpy()
    x["hour_local"] = hour
    x["weekday_local"] = weekday
    x["weekend"] = (weekday >= 5).astype(float)
    x["utc_offset_hours"] = [t.utcoffset().total_seconds() / 3600 for t in local_start]
    for harmonic in (1, 2):
        x[f"hour_sin_{harmonic}"] = np.sin(2 * np.pi * harmonic * hour / 24)
        x[f"hour_cos_{harmonic}"] = np.cos(2 * np.pi * harmonic * hour / 24)
        x[f"year_sin_{harmonic}"] = np.sin(2 * np.pi * harmonic * day_of_year / 365.2425)
        x[f"year_cos_{harmonic}"] = np.cos(2 * np.pi * harmonic * day_of_year / 365.2425)
    for day in range(7):
        x[f"weekday_{day}"] = (weekday == day).astype(float)
    local_dates = local_start.tz_localize(None).normalize()
    holidays = USFederalHolidayCalendar().holidays(local_dates.min() - pd.Timedelta(days=1), local_dates.max() + pd.Timedelta(days=1))
    x["federal_holiday"] = local_dates.isin(holidays).astype(float)
    return x.reindex(requested).astype(float)


def feature_contract() -> dict:
    return {
        "timestamp_semantics": "UTC hour ending; source demand is MWh during that hourly interval",
        "forecast_horizons_hours": list(range(1, HORIZON_HOURS + 1)),
        "source_availability_delay_hours": FEATURE_DELAY_HOURS,
        "latest_feature_source": "target hour ending minus 48 hours",
        "lags_hours": list(LAGS),
        "rolling_windows_hours": [24, 72, 168],
        "rolling_windows_end": "target minus 48 hours, inclusive",
        "calendar_timezone": "America/New_York",
        "calendar_semantics": "Operating interval start, one hour before its ending timestamp",
        "input_only_forward_fill_limit_hours": INPUT_FORWARD_FILL_LIMIT,
        "target_imputation": "Never: missing/imputed/range-invalid labels are excluded",
        "operator_forecast_feature": False,
        "future_observed_weather_feature": False,
    }
