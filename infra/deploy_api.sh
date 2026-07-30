#!/usr/bin/env bash
# Deploy the client's mock reservation API to Google Cloud Run.
#
#   ./infra/deploy_api.sh PROJECT_ID [REGION]
#
# The image is built from the client's own Dockerfile, unmodified.
#
# Why the instance count is pinned to exactly one
# -----------------------------------------------
# app.py keeps `capacity`, `reservations`, and `idempotency` in plain Python
# dicts — process memory, no database. That has two consequences that make the
# usual Cloud Run defaults wrong:
#
#   * Scale to zero would discard every reservation between calls.
#   * Two instances would hold *divergent* state, so a table booked on one is
#     still free on the other, and consecutive availability checks in a single
#     conversation could contradict each other.
#
# --min-instances=1 --max-instances=1 makes it a single long-lived process,
# which is the only configuration in which the seeded fixtures behave as the
# assessment intends.

set -euo pipefail

PROJECT="${1:?usage: deploy_api.sh PROJECT_ID [REGION]}"
REGION="${2:-us-central1}"
SERVICE="luma-reservation-api"
STARTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/parse_voice_assessment_starter"

echo "Deploying ${SERVICE} to ${PROJECT} (${REGION}) from ${STARTER_DIR}"

gcloud run deploy "${SERVICE}" \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --source "${STARTER_DIR}" \
  --port 8000 \
  --min-instances 1 \
  --max-instances 1 \
  --cpu 1 --memory 512Mi \
  --timeout 60 \
  --allow-unauthenticated \
  --quiet

URL="$(gcloud run services describe "${SERVICE}" \
        --project "${PROJECT}" --region "${REGION}" \
        --format 'value(status.url)')"

echo
echo "API URL: ${URL}"
curl -fsS "${URL}/health" && echo " <- health OK"
echo
echo "Next: deploy the agent pointing at it"
echo "  cd agent && lk agent create --secrets LUMA_API_BASE_URL=${URL}"
