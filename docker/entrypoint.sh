#!/usr/bin/env bash
set -euo pipefail

# Engine defaults (leave DOTS_MODEL unset so Settings picks the per-build default)
: "${DOTS_DEVICE:=auto}"
: "${DOTS_DTYPE:=bfloat16}"

# Service-level defaults
: "${VOICES_DIR:=/voices}"
: "${HOST:=0.0.0.0}"
: "${PORT:=8000}"
: "${LOG_LEVEL:=info}"
: "${CORS_ENABLED:=false}"
: "${PYTHONPATH:=/opt/api}"

export DOTS_DEVICE DOTS_DTYPE \
       VOICES_DIR HOST PORT LOG_LEVEL CORS_ENABLED PYTHONPATH

if [ "$#" -eq 0 ]; then
  exec uvicorn app.server:app --host "$HOST" --port "$PORT" --log-level "$LOG_LEVEL"
fi
exec "$@"
