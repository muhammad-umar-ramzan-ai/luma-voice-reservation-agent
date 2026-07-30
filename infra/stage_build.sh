#!/usr/bin/env bash
# Copy the client's seed_data.json into agent/ so the container build can see it.
#
#   ./infra/stage_build.sh
#
# The agent reads the bookable calendar from seed_data.json rather than
# hardcoding it, so the prompt and the argument validation can never drift apart.
# A Docker build context cannot reach outside itself, so the fixture has to be
# copied next to the code before `lk agent deploy` uploads it.
#
# The file is copied, never modified, and agent/seed_data.json is gitignored so
# there is only one committed copy — the client's.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/parse_voice_assessment_starter/seed_data.json"
DEST="${ROOT}/agent/seed_data.json"

[[ -f "${SRC}" ]] || { echo "missing ${SRC}" >&2; exit 1; }
cp "${SRC}" "${DEST}"
echo "staged $(basename "${SRC}") -> agent/"
