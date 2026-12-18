"""Runnable local prediction API. GitHub Pages serves the batch dashboard."""
from pathlib import Path
import os
import joblib
from fastapi import FastAPI, HTTPException
from .data import load_cached
from .pipeline import build_forecast, now_utc


def create_app(project_dir: Path | None = None) -> FastAPI:
    root = Path(project_dir or os.getenv("GRID_PROJECT_DIR", ".")).resolve()
    app = FastAPI(title="Grid Forecast Lab", version="0.1.0", description="Predictions from a locally trained and trusted JEA model artifact.")

    def resources():
        artifact = root / "artifacts/production_model.joblib"
        if not artifact.exists():
            raise HTTPException(503, "Run grid-forecast refresh before starting prediction requests")
        data, _ = load_cached(root / "data")
        # Only load the artifact created by this repository's local training job.
        bundle = joblib.load(artifact)
        return data, bundle

    @app.get("/health")
    def health():
        return {"status": "ready" if (root / "artifacts/production_model.joblib").exists() else "model_missing", "service": "grid-forecast-lab"}

    @app.get("/model")
    def model():
        _, bundle = resources()
        return {k: v for k, v in bundle.items() if k != "estimator"}

    @app.get("/forecast")
    def forecast(origin: str | None = None):
        try:
            data, bundle = resources()
            return build_forecast(data, bundle, origin or now_utc().ceil("h"), issued_at=now_utc())
        except (ValueError, TypeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    return app


app = create_app()
