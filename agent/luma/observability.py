"""Structured per-call logging and latency measurement.

One JSONL file per call, plus a roll-up written at teardown. JSONL because a call
is an append-only event stream and a partially-written file from a crashed session
is still fully parseable up to the last line.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from livekit.agents import MetricsCollectedEvent

from . import config
from .reservation_client import ApiCall
from .state import SessionState


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(round((pct / 100) * (len(ordered) - 1)), len(ordered) - 1)
    return round(ordered[index], 1)


class SessionLog:
    """Append-only JSONL log of one call, plus the latency roll-up at the end."""

    def __init__(self, session_id: str, log_dir: Path | None = None) -> None:
        directory = log_dir or config.LOG_DIR
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"session-{session_id}.jsonl"
        self.response_latencies_ms: list[float] = []
        self.api_latencies_ms: list[float] = []
        self.stage_ms: dict[str, list[float]] = {
            "eou": [], "transcription": [], "llm_ttft": [], "tts_ttfb": []
        }
        self.started = time.perf_counter()

    def write(self, event: str, **fields: object) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "elapsed_s": round(time.perf_counter() - self.started, 3),
            "event": event,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def record_api_call(self, call: ApiCall) -> None:
        self.api_latencies_ms.append(call.duration_ms)
        self.write(
            "api_call",
            method=call.method, path=call.path, status=call.status,
            attempts=call.attempts, retried=call.retried,
            duration_ms=round(call.duration_ms, 1), error_code=call.error_code,
        )

    def record_metrics(self, collected: MetricsCollectedEvent) -> None:
        """Capture per-stage timings and assemble the number callers actually feel.

        A cascading pipeline reports each stage separately, so end-of-speech to
        first audio is not measured directly — it is the sum of three delays:

            end_of_utterance_delay   silence -> "the caller is done" decision
          + llm ttft                 prompt -> first token
          + tts ttfb                 first token -> first audio byte

        Each stage is kept on its own as well, so a regression can be attributed
        to a specific model rather than guessed at. This is exactly how the 3s
        endpointing stall was found: eou sat at the max_delay ceiling every turn.
        """
        payload = collected.metrics
        kind = getattr(payload, "type", None)

        if kind == "eou_metrics":
            self.stage_ms["eou"].append(payload.end_of_utterance_delay * 1000)
            self.stage_ms["transcription"].append(payload.transcription_delay * 1000)
        elif kind == "llm_metrics" and not payload.cancelled:
            self.stage_ms["llm_ttft"].append(payload.ttft * 1000)
        elif kind == "tts_metrics" and not payload.cancelled:
            self.stage_ms["tts_ttfb"].append(payload.ttfb * 1000)
            # A TTS first byte closes the loop opened by the caller's last word.
            self.response_latencies_ms.append(self._assemble_response_latency())

        self.write("model_metrics", metric_type=kind, **self._metric_fields(payload))

    def _assemble_response_latency(self) -> float:
        """Sum the most recent value of each stage into one felt latency."""
        return sum(
            self.stage_ms[stage][-1] if self.stage_ms[stage] else 0.0
            for stage in ("eou", "llm_ttft", "tts_ttfb")
        )

    @staticmethod
    def _metric_fields(payload: object) -> dict[str, object]:
        keep = ("ttft", "ttfb", "duration", "end_of_utterance_delay",
                "transcription_delay", "audio_duration", "total_tokens")
        fields: dict[str, object] = {}
        for name in keep:
            value = getattr(payload, name, None)
            if isinstance(value, (int, float)) and value:
                fields[f"{name}_ms" if value < 100 else name] = round(
                    value * 1000 if value < 100 else value, 1
                )
        return fields

    def finish(self, state: SessionState) -> dict[str, object]:
        summary: dict[str, object] = {
            "reservations_created": [r.confirmation_code for r in state.bookings.values()],
            "handoff_id": state.handoff_id,
            "api_calls": len(state.api_calls),
            "api_retries": sum(1 for c in state.api_calls if c.retried),
            "turns": len(state.transcript),
            # End of speech -> first audio, the number the caller feels.
            "response_ms_p50": percentile(self.response_latencies_ms, 50),
            "response_ms_p95": percentile(self.response_latencies_ms, 95),
            "api_ms_p50": percentile(self.api_latencies_ms, 50),
            "api_ms_p95": percentile(self.api_latencies_ms, 95),
        }
        # Per-stage medians make a regression attributable to one model.
        for stage, values in self.stage_ms.items():
            summary[f"{stage}_ms_p50"] = percentile(values, 50)
        self.write("session_summary", **summary)
        return summary
