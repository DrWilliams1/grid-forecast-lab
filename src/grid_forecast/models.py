"""Fixed, auditable candidates selected only on chronological validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = {
    "lag48": "Repeat 48 hours earlier",
    "weekly": "Repeat previous week",
    "weekly_blend": "Two-week seasonal average",
    "ridge": "Ridge regression",
    "hgb_small": "Gradient boosting · compact",
    "hgb_wide": "Gradient boosting · flexible",
}
CANDIDATES = tuple(LABELS)


def make_estimator(name: str):
    if name in ("lag48", "weekly", "weekly_blend"):
        return None
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    params = dict(loss="squared_error", random_state=42, early_stopping=False)
    if name == "hgb_small":
        return HistGradientBoostingRegressor(**params, learning_rate=.06, max_iter=160, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.)
    if name == "hgb_wide":
        return HistGradientBoostingRegressor(**params, learning_rate=.05, max_iter=220, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=10.)
    raise ValueError(f"Unknown candidate: {name}")


def fit_estimator(name: str, x: pd.DataFrame, y: pd.Series):
    estimator = make_estimator(name)
    if estimator is not None:
        estimator.fit(x, y)
    return estimator


def predict(name: str, estimator, x: pd.DataFrame) -> np.ndarray:
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Forecast inputs contain missing or nonfinite values")
    if name == "lag48":
        values = x.lag_48.to_numpy()
    elif name == "weekly":
        values = x.lag_168.to_numpy()
    elif name == "weekly_blend":
        values = (x.lag_168.to_numpy() + x.lag_336.to_numpy()) / 2
    else:
        if estimator is None:
            raise ValueError("Trained estimator missing")
        values = estimator.predict(x)
    return np.maximum(np.asarray(values, dtype=float), 0.)


def regression_metrics(y, p, *, baseline=None, lower=None, upper=None) -> dict:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.size == 0 or y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metrics require matching nonempty finite arrays")
    err = y - p
    mae = float(np.mean(np.abs(err)))
    result = {"n": int(y.size), "mae_mwh": mae, "rmse_mwh": float(np.sqrt(np.mean(err**2))), "wape_pct": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(y)))}
    if baseline is not None:
        base_mae = float(np.mean(np.abs(y - np.asarray(baseline))))
        result["skill_pct"] = float(100 * (1 - mae / base_mae)) if base_mae else None
    if lower is not None and upper is not None:
        low, high = np.asarray(lower), np.asarray(upper)
        result.update(coverage_pct=float(100 * np.mean((y >= low) & (y <= high))), band_width_mwh=float(np.mean(high - low)))
    return result


def residual_radius(y, p, level=.9) -> float:
    residuals = np.abs(np.asarray(y) - np.asarray(p))
    if len(residuals) < 100:
        raise ValueError("At least 100 calibration labels are required")
    q = min(1., np.ceil((len(residuals) + 1) * level) / len(residuals))
    return float(np.quantile(residuals, q, method="higher"))
