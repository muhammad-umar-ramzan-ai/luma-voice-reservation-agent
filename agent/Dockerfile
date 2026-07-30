# syntax=docker/dockerfile:1
#
# Container for the voice agent worker, built by LiveKit Cloud on `lk agent deploy`.
#
# Notes that are not obvious:
#   * glibc base, not Alpine — the LiveKit SDK ships a native Rust core.
#   * Runs as a non-root user.
#   * No .env is copied and LIVEKIT_* is never set here; LiveKit Cloud injects
#     credentials at runtime and everything else comes from deployment secrets.
#   * seed_data.json is copied in because it defines the bookable calendar and a
#     build context cannot reach outside itself. It is the client's fixture and is
#     copied, never modified. `infra/stage_build.sh` places it here.

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim AS base

# Unbuffered so a crash still emits its logs.
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# --- build stage: compilers live here and are not shipped -------------------
FROM base AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc g++ python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so source edits do not invalidate the install layer.
COPY requirements.txt ./
RUN python -m venv .venv
ENV PATH="/app/.venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# --- production stage ------------------------------------------------------
FROM base

ARG UID=10001
RUN adduser --disabled-password --gecos "" --home /app --shell /sbin/nologin --uid ${UID} appuser

WORKDIR /app
COPY --from=build --chown=appuser:appuser /app /app
ENV PATH="/app/.venv/bin:$PATH"

USER appuser

# `start` registers the worker and waits for jobs. No wrapper script, so signals
# reach the process directly and shutdown callbacks actually run.
CMD ["python", "main.py", "start"]
