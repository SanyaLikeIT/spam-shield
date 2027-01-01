FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS base
WORKDIR /app
RUN useradd --uid 10001 --system --create-home spamshield \
    && install -d -o 10001 -g 0 /models /tracking
FROM base AS dependencies
RUN echo 'uv==0.14.0 --hash=sha256:db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66' \
    | python -m pip install --no-cache-dir --disable-pip-version-check --require-hashes -r /dev/stdin
COPY pyproject.toml uv.lock ./
ARG DEVICE=cpu
ENV UV_HTTP_TIMEOUT=180 UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra "$DEVICE" --no-dev --no-install-project --python /usr/local/bin/python \
    && uv pip check --python .venv/bin/python

FROM base AS app
COPY --from=dependencies /app/.venv .venv
COPY --chmod=u=rwX,go=rX configs/ configs/
COPY --chmod=u=rwX,go=rX src/ src/
COPY --chmod=0555 deployment/server.py deployment/fixture.py deployment/
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 \
    SPAMSHIELD_STORE=/models MLFLOW_ENABLE_TELEMETRY=false DO_NOT_TRACK=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
    PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
USER 10001
RUN test -r deployment/server.py && test -r deployment/fixture.py && test -r configs/runtime.toml \
    && test -z "$(find src -type f ! -name '*.py' -print -quit)" \
    && test -z "$(find /models -mindepth 1 -print -quit)"
CMD ["python", "deployment/server.py"]
