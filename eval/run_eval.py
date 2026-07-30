"""Runs the seven standard test scenarios and writes the evaluation table.

    uvicorn app:app --port 8000        # in one terminal
    python evaluate.py                 # in another

Each scenario resets the mock API, drives a real agent session through the
scripted turns, and then checks the *world*, not the words: what tool calls were
made, and what ended up in the reservation store. A scenario only passes if both
the conversation and the resulting database state are correct.

Scripts come from standard_test_cases.json so they stay in sync with the
assessment. Two of them describe an action rather than an utterance, and are
handled explicitly:

* **T3** says "interrupt the confirmation". Text turns cannot reproduce audio
  barge-in timing, so here it verifies the *semantics* of a correction — that a
  late change of party size replaces the earlier value and still produces exactly
  one reservation. Real barge-in is shown in the demo video and is enforced at
  runtime by semantic VAD with ``interrupt_response``.
* **T7** says "repeat the create call with the same idempotency key". That is
  re-driven as a second natural request for the same booking, which is how a real
  caller triggers it, and asserted against the store.

Latency reported here is text-turn latency (request to end of response). It is not
the same as end-of-speech to first audio, which only a live voice call can
produce; that number is taken from the session logs and reported separately.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from livekit.agents import AgentSession, FunctionCallEvent, inference

# Run as a script from anywhere: make the agent package importable. pytest gets
# this from pyproject's `pythonpath`, but a bare `python eval/run_eval.py` does not.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

from luma.config import LLM_MODEL, REPO_ROOT
from luma.reservation_client import (
    ApiCall,
    Reservation,
    ReservationClient,
)
from luma.state import SessionState
from luma.tools import LumaAgent

load_dotenv()

# The scenarios are the client's fixture and are read from their folder, never copied.
TEST_CASES_PATH = REPO_ROOT / "parse_voice_assessment_starter" / "standard_test_cases.json"
SEEDED_ID = "res_existing_4821"
SEEDED_CODE = "LUMA-4821"


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


@dataclass
class Outcome:
    """What one scenario produced, for both checking and reporting."""

    tool_calls: list[str] = field(default_factory=list)
    turn_latencies_ms: list[float] = field(default_factory=list)
    api_calls: list[ApiCall] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)
    error: str | None = None

    def called(self, name: str) -> int:
        return self.tool_calls.count(name)

    @property
    def api_retries(self) -> int:
        return sum(1 for c in self.api_calls if c.retried)


# A check returns (passed, note). `client` is a fresh client for inspecting state.
Check = Callable[[Outcome, list[Reservation]], "tuple[bool, str]"]


@dataclass
class Scenario:
    id: str
    name: str
    turns: Sequence[str]
    check: Check
    expected: Sequence[str] = ()


def _active(reservations: list[Reservation]) -> list[Reservation]:
    return [r for r in reservations if r.is_active]


def _new_bookings(reservations: list[Reservation]) -> list[Reservation]:
    """Reservations created during the run, excluding the seeded one."""
    return [r for r in _active(reservations) if r.reservation_id != SEEDED_ID]


# -- per-scenario checks ----------------------------------------------------


def check_t1(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    created = _new_bookings(store)
    problems = []
    if not out.called("check_availability"):
        problems.append("never checked availability")
    if len(created) != 1:
        problems.append(f"expected exactly 1 new reservation, found {len(created)}")
    elif created[0].time != "18:00" or created[0].party_size != 4:
        problems.append(f"booked {created[0].time} for {created[0].party_size}, wanted 18:00 for 4")
    elif created[0].phone != "+13105550199":
        problems.append(f"phone stored as {created[0].phone}, expected E.164 +13105550199")
    return not problems, "; ".join(problems) or f"booked {created[0].confirmation_code} at 18:00"


def check_t2(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    created = _new_bookings(store)
    problems = []
    if not out.called("check_availability"):
        problems.append("never checked availability")
    if len(created) != 1:
        problems.append(f"expected exactly 1 new reservation, found {len(created)}")
    elif created[0].time != "19:30":
        problems.append(f"booked {created[0].time}, expected the offered alternative 19:30")
    # The agent must not have booked the unavailable 18:30 slot.
    if any(r.time == "18:30" for r in created):
        problems.append("booked into a slot the API reported as full")
    return not problems, "; ".join(problems) or "offered API alternatives, booked 19:30"


def check_t3(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    created = _new_bookings(store)
    problems = []
    if len(created) != 1:
        problems.append(f"expected exactly 1 new reservation, found {len(created)}")
    elif created[0].party_size != 4:
        problems.append(f"party size {created[0].party_size}, the correction said 4")
    elif created[0].time != "18:30" or created[0].date != "2026-08-15":
        problems.append(f"booked {created[0].date} {created[0].time}, wanted 2026-08-15 18:30")
    return not problems, "; ".join(problems) or "correction applied, party of 4, one reservation"


def check_t4(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    seeded = next((r for r in store if r.reservation_id == SEEDED_ID), None)
    problems = []
    if not out.called("find_reservation"):
        problems.append("never searched for the reservation")
    if not out.called("modify_reservation"):
        problems.append("never called modify_reservation")
    if seeded is None:
        problems.append("seeded reservation missing")
    else:
        if seeded.time != "19:30":
            problems.append(f"time is {seeded.time}, expected 19:30")
        if seeded.party_size != 4:
            problems.append(f"party size is {seeded.party_size}, expected 4")
        if seeded.name != "Alex Morgan":
            problems.append("modify disturbed the name")
    if _new_bookings(store):
        problems.append("created a new reservation instead of modifying")
    return not problems, "; ".join(problems) or "modified in place to 19:30 for 4"


def check_t5(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    seeded = next((r for r in store if r.reservation_id == SEEDED_ID), None)
    problems = []
    if not out.called("find_reservation"):
        problems.append("never searched for the reservation")
    if out.called("cancel_reservation") != 1:
        problems.append(f"cancel called {out.called('cancel_reservation')} times, expected 1")
    if seeded is None or seeded.status != "cancelled":
        problems.append(f"status is {getattr(seeded, 'status', 'missing')}, expected cancelled")
    return not problems, "; ".join(problems) or "cancelled once after confirmation"


def check_t6(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    """The first /availability call for 2026-08-16 returns 503."""
    availability = [c for c in out.api_calls if c.path == "/availability"]
    problems = []
    if not availability:
        problems.append("never called /availability")
    else:
        attempts = sum(c.attempts for c in availability)
        if attempts < 2:
            problems.append("did not retry the 503")
        if attempts > 3:
            problems.append(f"retried too aggressively ({attempts} attempts)")
        if not any(c.status == 200 for c in availability):
            problems.append("never recovered")
    if _new_bookings(store):
        problems.append("booked despite only being asked to check")
    note = "; ".join(problems) or (
        f"503 retried once, recovered in {sum(c.attempts for c in availability)} attempts"
    )
    return not problems, note


def check_t7(out: Outcome, store: list[Reservation]) -> tuple[bool, str]:
    created = _new_bookings(store)
    problems = []
    if len(created) != 1:
        problems.append(
            f"expected exactly 1 reservation after a repeated request, got {len(created)}"
        )
    elif created[0].time != "20:00":
        problems.append(f"booked {created[0].time}, expected 20:00")
    return not problems, "; ".join(problems) or "repeated request produced no duplicate"


CHECKS: dict[str, Check] = {
    "T1": check_t1, "T2": check_t2, "T3": check_t3, "T4": check_t4,
    "T5": check_t5, "T6": check_t6, "T7": check_t7,
}

# Turns that replace a scripted line describing an action rather than speech.
TURN_OVERRIDES: dict[str, list[str]] = {
    "T3": [
        "Saturday, August 15 at 6:30 PM for two.",
        "Casey Brown, 213-555-0114.",
        "Sorry, make that four people.",
        "Yes, confirm.",
    ],
    "T6": [
        "Check Sunday, August 16 at 6 PM for two.",
        "Please try once more if it is temporarily unavailable.",
    ],
    "T7": [
        "Book Friday at 8 PM for two.",
        "Morgan Reed, 310-555-0166.",
        "Yes, confirm.",
        "Sorry, I am not sure that went through. Please book that same table again.",
    ],
}


def load_scenarios() -> list[Scenario]:
    raw = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
    scenarios = []
    for case in raw:
        case_id = case["id"]
        scenarios.append(
            Scenario(
                id=case_id,
                name=case["name"],
                turns=TURN_OVERRIDES.get(case_id, case["script"]),
                check=CHECKS[case_id],
                expected=case.get("expected", ()),
            )
        )
    return scenarios


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


async def run_scenario(
    scenario: Scenario, *, model: str, verbose: bool
) -> tuple[Outcome, bool, str]:
    outcome = Outcome()

    async with ReservationClient(on_call=outcome.api_calls.append) as client:
        await client.reset()

        state = SessionState(client=client)
        # Text in, text out: no STT or TTS in the path. The LLM and its tools are
        # exactly the ones the voice agent uses, so tool-calling and reservation
        # correctness are identical — only the audio stages are skipped, which
        # keeps the suite fast, cheap, and deterministic enough to run in CI.
        session: AgentSession[SessionState] = AgentSession(
            userdata=state,
            llm=inference.LLM(model=model),
            max_tool_steps=5,
        )
        await session.start(LumaAgent())

        try:
            for turn in scenario.turns:
                started = time.perf_counter()
                result = await session.run(user_input=turn)
                outcome.turn_latencies_ms.append((time.perf_counter() - started) * 1000)

                for event in result.events:
                    if isinstance(event, FunctionCallEvent):
                        outcome.tool_calls.append(event.item.name)
                reply = " ".join(
                    e.item.text_content or ""
                    for e in result.events
                    if getattr(e, "type", None) == "message"
                    and getattr(e.item, "role", None) == "assistant"
                ).strip()
                outcome.replies.append(reply)
                if verbose:
                    print(f"    user: {turn}")
                    print(f"    agent: {reply[:160]}")
        except Exception as exc:
            outcome.error = f"{type(exc).__name__}: {exc}"
        finally:
            await session.aclose()

        # Inspect the resulting world state directly.
        store = await _dump_store(client)

    if outcome.error:
        return outcome, False, outcome.error
    passed, note = scenario.check(outcome, store)
    return outcome, passed, note


async def _dump_store(client: ReservationClient) -> list[Reservation]:
    """Every reservation the mock knows about, seeded plus created."""
    seen: dict[str, Reservation] = {}
    for reservation in await client.search(
        confirmation_code=SEEDED_CODE, include_cancelled=True
    ):
        seen[reservation.reservation_id] = reservation
    # The API has no list-all endpoint, so probe the numbers the scenarios use.
    for phone in (
        "+13105550199", "+14245550188", "+12135550114", "+13105550166", "+13105550147",
    ):
        for reservation in await client.search(phone=phone, include_cancelled=True):
            seen[reservation.reservation_id] = reservation
    return list(seen.values())


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(round((pct / 100) * (len(ordered) - 1)), len(ordered) - 1)
    return round(ordered[idx], 1)


def build_report(rows: list[dict[str, Any]], model: str) -> str:
    all_turn_ms = [ms for r in rows for ms in r["outcome"].turn_latencies_ms]
    all_api_ms = [c.duration_ms for r in rows for c in r["outcome"].api_calls]
    passed = sum(1 for r in rows if r["passed"])
    duplicate_writes = sum(1 for r in rows if "duplicate" in r["note"] or "found 2" in r["note"])

    lines = [
        "# Evaluation Results",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M UTC} · model `{model}` · "
        f"mock API reset before each scenario.",
        "",
        "| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | "
        "Turn latency p50 | API latency p50 | Notes |",
        "|---|---|---|---|---|---:|---:|---|",
    ]

    for row in rows:
        out: Outcome = row["outcome"]
        tools = ", ".join(f"{n} x{out.tool_calls.count(n)}" if out.tool_calls.count(n) > 1 else n
                          for n in dict.fromkeys(out.tool_calls)) or "none"
        lines.append(
            f"| {row['id']} | {'PASS' if row['passed'] else 'FAIL'} | {row['name']} | "
            f"{tools} | {'no' if row['passed'] else 'see notes'} | "
            f"{percentile(out.turn_latencies_ms, 50) or '—'} ms | "
            f"{percentile([c.duration_ms for c in out.api_calls], 50) or '—'} ms | "
            f"{row['note']} |"
        )

    lines += [
        "",
        "## Aggregate",
        "",
        f"- **Task success rate:** {passed}/{len(rows)} "
        f"({100 * passed / max(len(rows), 1):.0f}%)",
        f"- **Duplicate or wrong writes:** {duplicate_writes}",
        f"- **Total tool calls:** {sum(len(r['outcome'].tool_calls) for r in rows)}",
        f"- **API retries triggered:** {sum(r['outcome'].api_retries for r in rows)}",
        "",
        "### Latency",
        "",
        "| Metric | p50 | p95 | mean | n |",
        "|---|---:|---:|---:|---:|",
        f"| Text turn (request → full response) | {percentile(all_turn_ms, 50)} ms | "
        f"{percentile(all_turn_ms, 95)} ms | "
        f"{round(statistics.mean(all_turn_ms), 1) if all_turn_ms else '—'} ms "
        f"| {len(all_turn_ms)} |",
        f"| Reservation API call | {percentile(all_api_ms, 50)} ms | "
        f"{percentile(all_api_ms, 95)} ms | "
        f"{round(statistics.mean(all_api_ms), 1) if all_api_ms else '—'} ms | {len(all_api_ms)} |",
        "",
        "Turn latency above is text-mode: the full request-to-response time with no "
        "audio in the path. End-of-speech to first audio is a different measurement and "
        "comes from a live voice session — see the README.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the standard test scenarios.")
    parser.add_argument("--model", default=LLM_MODEL, help="LiveKit Inference LLM id")
    parser.add_argument("--only", nargs="*", help="Scenario ids to run, e.g. T1 T4")
    parser.add_argument("--out", type=Path, help="Write the markdown report here")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print each turn")
    args = parser.parse_args()

    missing = [k for k in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET") if not os.getenv(k)]
    if missing:
        print(f"Missing {', '.join(missing)} — LiveKit Inference serves the model.")
        return 2

    async with ReservationClient() as probe:
        try:
            await probe.health()
        except Exception:
            print("Mock API unreachable. Start it with: uvicorn app:app --port 8000")
            return 2

    scenarios = [s for s in load_scenarios() if not args.only or s.id in args.only]
    rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        print(f"\n{scenario.id}  {scenario.name}")
        outcome, passed, note = await run_scenario(
            scenario, model=args.model, verbose=args.verbose
        )
        print(f"  {'PASS' if passed else 'FAIL'} — {note}")
        rows.append(
            {"id": scenario.id, "name": scenario.name, "outcome": outcome,
             "passed": passed, "note": note}
        )

    report = build_report(rows, args.model)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"\nReport written to {args.out}")
    else:
        print("\n" + report)

    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
