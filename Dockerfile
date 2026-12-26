# Multi-stage: wheels are built once and copied, so the runtime image carries no
# compiler and no build cache.
FROM python:3.12-slim AS build
WORKDIR /w
RUN apt-get update && apt-get install -y --no-install-recommends gcc \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# Dev/bench dependencies are not installed into the runtime image.
RUN grep -vE '^(pytest|locust)' requirements.txt > runtime.txt \
 && pip wheel --no-cache-dir --wheel-dir /wheels -r runtime.txt

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home --uid 10001 gateway
WORKDIR /app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels /wheels/* \
 && rm -rf /wheels
COPY gateway/ ./gateway/
COPY sql/ ./sql/
USER gateway
EXPOSE 8080
# Liveness only; readiness is /readyz and is checked by the orchestrator.
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).status==200 else 1)"
CMD ["python", "-m", "uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
