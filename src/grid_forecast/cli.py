from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Real EIA data, chronological ML evaluation and daily future forecasts")
    parser.add_argument("command", choices=("refresh", "ingest", "evaluate", "forecast"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cached", action="store_true", help="Use the verified existing source snapshot")
    parser.add_argument("--origin", help="Whole-hour UTC future origin for forecast command")
    args = parser.parse_args()
    from .data import acquire, load_cached
    from .pipeline import refresh, build_forecast, now_utc
    from .evaluation import experiment
    if args.command == "refresh":
        payload = refresh(args.root, acquire_source=not args.cached)
        print(json.dumps({"status": payload["run"]["status"], "model": payload["forecast"]["model_label"], "forecast_origin_utc": payload["forecast"]["origin_utc"], "points": len(payload["forecast"]["points"])}))
    elif args.command == "ingest":
        _, metadata = acquire(args.root / "data", refresh=not args.cached)
        print(json.dumps(metadata, indent=2))
    elif args.command == "evaluate":
        folder = args.root / "artifacts/evaluation"
        if (folder / "evaluation.json").exists():
            raise SystemExit("Frozen benchmark already exists. Preserve it; use a separate project copy and declare a new experiment for additional research.")
        data, _ = load_cached(args.root / "data")
        report, _, _ = experiment(data, folder)
        print(json.dumps({"selected_model": report["selected_model"], "metrics": report["metrics"]}, indent=2))
    else:
        import joblib
        data, _ = load_cached(args.root / "data")
        model = joblib.load(args.root / "artifacts/production_model.joblib")
        result = build_forecast(data, model, args.origin or now_utc().ceil("h"))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
