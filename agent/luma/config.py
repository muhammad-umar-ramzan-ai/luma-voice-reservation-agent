"""Runtime configuration, read once from the environment.

Every value has a working default so the agent runs with nothing but LiveKit
credentials set. See `.env.example` at the repository root for the full list.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
AGENT_DIR = PACKAGE_DIR.parent
REPO_ROOT = AGENT_DIR.parent

# ---------------------------------------------------------------------------
# Reservation API
# ---------------------------------------------------------------------------

API_BASE_URL = os.getenv("LUMA_API_BASE_URL", "http://localhost:8000").rstrip("/")
API_TIMEOUT_S = float(os.getenv("LUMA_API_TIMEOUT_S", "8.0"))

# Transient-failure retries. Deliberately 1, not the conventional 3: a caller is
# waiting in real time, and scenario T6 requires retrying at most once.
API_MAX_RETRIES = int(os.getenv("LUMA_API_MAX_RETRIES", "1"))

# Ceiling on how long a server-supplied retry_after_ms is honoured, so a
# misbehaving upstream cannot stall the conversation past the caller's patience.
API_MAX_RETRY_DELAY_S = float(os.getenv("LUMA_API_MAX_RETRY_DELAY_S", "1.5"))

# ---------------------------------------------------------------------------
# Models — all served through LiveKit Inference, so LIVEKIT_API_KEY and
# LIVEKIT_API_SECRET are the only credentials required.
#
#   STT — nova-3 is Deepgram's streaming model: interim results arrive while the
#         caller is still speaking, which is what makes barge-in feel immediate.
#   LLM — gpt-4.1-mini is the reliability choice here. Tool calling is the thing
#         that must not drift, and a larger model buys accuracy we do not need
#         while costing latency we do.
#   TTS — sonic-3 streams audio from the first phoneme rather than synthesising a
#         whole sentence, which dominates time-to-first-audio.
# ---------------------------------------------------------------------------

STT_MODEL = os.getenv("LUMA_STT_MODEL", "deepgram/nova-3")
LLM_MODEL = os.getenv("LUMA_LLM_MODEL", "openai/gpt-4.1-mini")
TTS_MODEL = os.getenv("LUMA_TTS_MODEL", "cartesia/sonic-3")
TTS_VOICE = os.getenv("LUMA_TTS_VOICE", "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc")

# auto | bvc | bvc_telephony | nc | off
NOISE_CANCELLATION = os.getenv("LUMA_NOISE_CANCELLATION", "auto").lower()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

LOG_DIR = Path(os.getenv("LUMA_LOG_DIR", AGENT_DIR / "logs"))


def _resolve_seed_data() -> Path:
    """Locate the fixed seed data that defines the bookable calendar.

    The file belongs to the client's starter package and is never modified. Two
    layouts have to work: the repository, where it sits in a sibling directory,
    and the container, where the Dockerfile copies it next to the code because a
    build context cannot reach outside itself.
    """
    if override := os.getenv("LUMA_SEED_DATA_PATH"):
        return Path(override)

    candidates = [
        REPO_ROOT / "parse_voice_assessment_starter" / "seed_data.json",  # repo
        AGENT_DIR / "seed_data.json",                                    # container
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Return the repo path so the eventual error names the expected location.
    return candidates[0]


SEED_DATA_PATH = _resolve_seed_data()
