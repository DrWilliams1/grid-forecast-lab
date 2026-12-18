# syntax=docker/dockerfile:1
FROM python:3.12.16-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRID_PROJECT_DIR=/app \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements-lock.txt pyproject.toml README.md ./
RUN python -m pip install --no-cache-dir -r requirements-lock.txt
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation .

COPY web ./web
COPY artifacts/evaluation ./artifacts/evaluation
RUN useradd --uid 10001 --user-group --create-home grid \
    && mkdir -p data state site \
    && chown -R grid:grid /app

USER 10001:10001
EXPOSE 8000

# The image contains code and the frozen benchmark, but no fabricated live
# result or executable model downloaded from another party. Run
# `grid-forecast refresh` with persistent /app/data, /app/state, /app/site,
# and /app/artifacts volumes before serving predictions. A named artifacts
# volume is initialized with the image's frozen evaluation files.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import json,urllib.request; data=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)); raise SystemExit(0 if data.get('status')=='ready' else 1)"

CMD ["python", "-m", "uvicorn", "grid_forecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
