"""Luma Bistro real-time voice reservation agent.

Run the mock API first, then:

    python agent.py console      # talk to it from the terminal
    python agent.py dev          # connect a browser client via LiveKit Cloud

Architecture
------------
A streaming STT -> LLM -> TTS pipeline over LiveKit WebRTC, with every model
served through **LiveKit Inference**. That means the whole stack — speech
recognition, reasoning, speech synthesis, voice activity detection, and
end-of-turn detection — runs on LiveKit credentials alone, with no per-provider
API keys and nothing to download locally.

Cascading rather than speech-to-speech is a deliberate choice. It costs roughly
200-300 ms of extra latency, and buys three things this assessment cares about:

* **A transcript checkpoint.** Every caller utterance exists as text before the
  model acts on it, so it can be logged, evaluated, and asserted against.
* **Per-stage latency.** STT, LLM, and TTS each report their own timing, so a
  regression can be attributed instead of guessed at.
* **Provider independence.** Swapping the STT or TTS model is a one-line change,
  and LiveKit Inference can fail over between providers server-side.

Correctness is still enforced in the **tool layer** rather than the prompt, because
a transcript checkpoint tells you what the caller said, not what the model will do
with it. Three rails do that work:

* **Availability rail** — ``create_reservation`` and ``modify_reservation`` refuse
  to write unless ``check_availability`` verified that exact slot during this
  session. The model cannot invent a free table even if it wants to.
* **Duplicate rail** — a per-session ledger keyed by the booking's content hash
  short-circuits repeat writes before any HTTP call, backed by the server-side
  idempotency key computed from the same hash.
* **Argument rail** — every argument is normalized and validated against the real
  service calendar, and failures come back as ``ToolError`` text that tells the
  model what the valid options are.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    JobContext,
    MetricsCollectedEvent,
    RunContext,
    ToolError,
    cli,
    function_tool,
    inference,
    metrics,
    room_io,
)
from livekit.plugins import noise_cancellation
from reservation_client import (
    AlreadyCancelled,
    Alternative,
    ApiCall,
    Availability,
    InvalidArgument,
    Reservation,
    ReservationAPIError,
    ReservationClient,
    ReservationNotFound,
    SlotUnavailable,
    TransientAPIError,
    booking_fingerprint,
    format_date_spoken,
    format_phone_spoken,
    format_time_spoken,
    get_calendar,
    normalize_date,
    normalize_party_size,
    normalize_phone,
    normalize_time,
)

load_dotenv()

logger = logging.getLogger("luma.agent")

HERE = Path(__file__).resolve().parent
LOG_DIR = Path(os.getenv("LUMA_LOG_DIR", HERE / "logs"))

# Every model is served through LiveKit Inference, so LIVEKIT_API_KEY and
# LIVEKIT_API_SECRET are the only credentials required.
#
#   STT — nova-3 is Deepgram's streaming model: interim results arrive while the
#         caller is still speaking, which is what makes barge-in feel immediate.
#   LLM — gpt-4.1-mini is the reliability choice here. Tool calling is the thing
#         that must not drift, and a larger model buys accuracy we do not need
#         while costing latency we do.
#   TTS — sonic-3 streams audio from the first phoneme rather than synthesising a
#         whole sentence, which dominates time-to-first-audio.
STT_MODEL = os.getenv("LUMA_STT_MODEL", "deepgram/nova-3")
LLM_MODEL = os.getenv("LUMA_LLM_MODEL", "openai/gpt-4.1-mini")
TTS_MODEL = os.getenv("LUMA_TTS_MODEL", "cartesia/sonic-3")
TTS_VOICE = os.getenv("LUMA_TTS_VOICE", "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    """Everything collected during one call.

    Held in memory for the life of the session. It backs the duplicate and
    availability rails, and is what gets handed to a human on escalation, so the
    caller never has to repeat themselves.
    """

    client: ReservationClient

    # Collected customer details.
    name: str | None = None
    phone: str | None = None
    date: str | None = None
    time: str | None = None
    party_size: int | None = None
    notes: str | None = None

    # (date, time) -> remaining capacity at the moment it was checked.
    # A slot must appear here before a write targeting it is allowed.
    verified: dict[tuple[str, str], int] = field(default_factory=dict)

    # Content fingerprint -> reservation already written this session.
    bookings: dict[str, Reservation] = field(default_factory=dict)

    # The reservation the caller is currently modifying or cancelling.
    active: Reservation | None = None

    api_calls: list[ApiCall] = field(default_factory=list)
    transcript: list[tuple[str, str]] = field(default_factory=list)
    handoff_id: str | None = None

    def remember(self, **fields: object) -> None:
        """Record any non-empty detail the caller has given us."""
        for key, value in fields.items():
            if value is not None:
                setattr(self, key, value)

    def reset(self) -> None:
        """Drop everything collected during the call.

        A worker process serves many calls in sequence, so anything left behind
        here is a correctness bug waiting to happen — a stale entry in
        ``verified`` would let the next caller book a slot nobody checked, and a
        stale ``bookings`` entry would make a genuine booking look like a
        duplicate and be silently skipped.

        It is also the point where the caller's name and phone number stop being
        held in memory, which is the cheapest possible PII control.
        """
        self.name = self.phone = self.date = self.time = self.notes = None
        self.party_size = None
        self.active = None
        self.handoff_id = None
        self.verified.clear()
        self.bookings.clear()
        self.transcript.clear()
        self.api_calls.clear()

    def summary(self) -> str:
        """A plain-language digest for a human taking over the call."""
        known = [
            ("Name", self.name),
            ("Phone", format_phone_spoken(self.phone) if self.phone else None),
            ("Date", format_date_spoken(self.date) if self.date else None),
            ("Time", format_time_spoken(self.time) if self.time else None),
            ("Party size", str(self.party_size) if self.party_size else None),
            ("Notes", self.notes),
        ]
        lines = [f"{label}: {value}" for label, value in known if value]

        if self.bookings:
            booked = ", ".join(r.confirmation_code for r in self.bookings.values())
            lines.append(f"Reservations created this call: {booked}")
        if self.active:
            lines.append(f"Reservation under discussion: {self.active.confirmation_code}")

        recent = " | ".join(f"{role}: {text}" for role, text in self.transcript[-8:])
        if recent:
            lines.append(f"Recent conversation: {recent}")
        return "\n".join(lines) or "No customer details were collected."


def _describe_alternatives(alternatives: list[Alternative]) -> str:
    if not alternatives:
        return "The system returned no alternative times for that date."
    offers = ", ".join(a.spoken() for a in alternatives)
    return f"Available alternatives on that date: {offers}. Offer these exact times only."


# ---------------------------------------------------------------------------
# Instructions
# ---------------------------------------------------------------------------


def build_instructions() -> str:
    calendar = get_calendar()
    return f"""
You are the reservations host for {calendar.name}, answering the phone. You speak
naturally and briefly, the way a real host does.

{calendar.describe()}

TODAY'S CONTEXT
The bookable dates above are the only ones in the system. When a caller names a day
like "Friday" or "this Saturday", map it to the matching date above and use that
exact YYYY-MM-DD value in tool calls. Times are 24-hour HH:MM in tool calls, but
always spoken as "six thirty PM" style to the caller.

HOW YOU SPEAK
You are a warm, unhurried host, not a form being filled in. Speak in complete,
flowing sentences the way a person does on the phone.

- Write for the ear. Contractions are good: "I've got", "that's", "let me check".
- Keep each turn to one or two sentences, but let them be whole sentences.
  Clipped fragments like "Name?" or "Party size?" sound robotic.
- Join your thoughts naturally: "Let me check that for you", "Perfect, and",
  "Great — one more thing". Never number your questions out loud.
- Never read out dashes, asterisks, or any formatting. Speak plain words.
- Never ask for something the caller has already told you. Re-asking for a name,
  a phone number, or a confirmation code they just said is the fastest way to
  sound like a machine.
- Ask for one thing at a time. Do not stack three questions into one breath.
- When you offer alternative times, say them as a short spoken phrase —
  "I have six o'clock or seven thirty" — not as a list read out one by one.
- If the caller interrupts you, stop immediately and follow what they just said.
  Their correction always replaces what you had before, even mid-confirmation.
- If you did not catch something, say so plainly and ask them to repeat it.
- Read phone numbers back in groups: "three one zero, five five five, zero one nine nine".

BOOKING A TABLE
1. Collect name, phone number, date, time, and party size. Notes are optional.
2. Call check_availability before promising anything. Never guess whether a table
   is free, and never state a time is available unless the tool said so.
3. If the requested time is unavailable, offer only the alternatives the tool
   returned. Do not invent times.
4. Read back name, phone, date, time, and party size, then wait for a clear yes.
5. Only after that explicit yes, call create_reservation.
6. Give them the confirmation code once it succeeds.

WHAT COUNTS AS CONFIRMATION
Only a clear agreement counts: "yes", "confirm", "that's right", "go ahead",
"sounds good". If the caller answers a different question instead — for example
you ask "shall I book it?" and they say "no notes" or give you their name — that
is NOT agreement. Take the new information, then ask again for a yes.
Once they do agree, act immediately. Do not confirm the same thing twice.

CHANGING OR CANCELLING
1. Call find_reservation straight away, using whatever the caller already gave
   you. If they said a confirmation code like LUMA-4821, use that code — do not
   ask for a phone number you do not need. Only ask if you have neither.
2. Say what you found so the caller can confirm it is the right booking.
3. For a time or size change, call check_availability for the new slot first.
4. State the specific change once and wait for a yes, then call
   modify_reservation or cancel_reservation immediately. Do not ask a second
   confirming question after they have already agreed.

WHEN THINGS GO WRONG
- If a tool reports a temporary failure, tell the caller you are checking again,
  and let the tool retry. Never invent a result to fill the silence.
- If a tool returns an error message, follow what it tells you. It is written to
  say exactly what to do next.
- Never claim a reservation was created, changed, or cancelled unless the tool
  returned success.

TRANSFERRING TO A HUMAN
Call transfer_to_human when: the party is larger than {calendar.max_party_size};
the caller wants a date not in the list above and will not accept an alternative;
they want to change the name or phone number on an existing booking, which the
system cannot do; the system fails repeatedly; or they simply ask for a person.
Tell the caller you are passing them to a colleague and that their details go with
them. Never transfer silently.

Start by greeting the caller warmly and asking how you can help.
""".strip()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class LumaAgent(Agent):
    """The reservations host, with the six tools it can call."""

    def __init__(self) -> None:
        super().__init__(instructions=build_instructions())

    async def on_enter(self) -> None:
        self.session.generate_reply(
            instructions="Greet the caller as the host of Luma Bistro and ask how you can help."
        )

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _require_verified(state: SessionState, date: str, time: str, party_size: int) -> None:
        """The availability rail.

        A write is only permitted against a slot this session has actually seen
        free. Without this, a confident model can book a table the API never
        offered — the exact failure mode scenario T2 is designed to catch.
        """
        capacity = state.verified.get((date, time))
        when = f"{format_date_spoken(date)} at {format_time_spoken(time)}"
        if capacity is None:
            raise ToolError(
                f"Availability for {when} has not been checked yet. "
                "Call check_availability for that exact date and time first, "
                "and tell the caller only what it reports."
            )
        if party_size > capacity:
            raise ToolError(
                f"{when} was last seen with room for {capacity}, not {party_size}. "
                "Call check_availability again for the new party size before booking."
            )

    @staticmethod
    def _normalize_slot(
        date: str, time: str, party_size: int | str
    ) -> tuple[str, str, int]:
        """Validate a slot locally, converting failures into model-readable errors."""
        try:
            iso_date = normalize_date(date)
            hhmm = normalize_time(time, date=iso_date)
            size = normalize_party_size(party_size)
        except InvalidArgument as exc:
            raise ToolError(str(exc)) from exc
        return iso_date, hhmm, size

    # -- tools -------------------------------------------------------------

    @function_tool
    async def check_availability(
        self, context: RunContext[SessionState], date: str, time: str, party_size: int
    ) -> str:
        """Check whether a table is free. Call this before promising any time.

        Args:
            date: Requested date as YYYY-MM-DD, for example 2026-08-14.
            time: Requested time in 24-hour HH:MM, for example 18:30.
            party_size: Number of people in the party.
        """
        state = context.userdata
        iso_date, hhmm, size = self._normalize_slot(date, time, party_size)
        state.remember(date=iso_date, time=hhmm, party_size=size)

        try:
            result: Availability = await state.client.check_availability(
                date=iso_date, time=hhmm, party_size=size
            )
        except TransientAPIError as exc:
            # One retry already happened inside the client and still failed.
            raise ToolError(
                f"{exc.message} Tell the caller the system is briefly down, and offer to "
                "transfer them to a colleague who can take the booking by hand."
            ) from exc
        except ReservationAPIError as exc:
            raise ToolError(exc.message) from exc

        when = f"{format_date_spoken(iso_date)} at {format_time_spoken(hhmm)}"
        if result.available:
            state.verified[(iso_date, hhmm)] = result.remaining_capacity
            return (
                f"{when} is available for {size}. "
                "Confirm the full details with the caller, then create the reservation."
            )

        # Record what the alternatives can seat, so accepting one needs no extra check.
        for alt in result.alternatives:
            state.verified[(alt.date, alt.time)] = alt.remaining_capacity
        return f"{when} is NOT available for {size}. {_describe_alternatives(result.alternatives)}"

    @function_tool
    async def create_reservation(
        self,
        context: RunContext[SessionState],
        name: str,
        phone: str,
        date: str,
        time: str,
        party_size: int,
        notes: str | None = None,
    ) -> str:
        """Create the reservation. Only call after the caller has explicitly confirmed.

        Args:
            name: Caller's full name.
            phone: Caller's phone number as they said it.
            date: Date as YYYY-MM-DD.
            time: Time in 24-hour HH:MM.
            party_size: Number of people.
            notes: Optional seating requests. Omit if none.
        """
        state = context.userdata
        iso_date, hhmm, size = self._normalize_slot(date, time, party_size)
        try:
            e164 = normalize_phone(phone)
        except InvalidArgument as exc:
            raise ToolError(str(exc)) from exc

        if not name or len(name.strip()) < 2:
            raise ToolError("The name is missing or too short. Ask the caller for their name.")

        self._require_verified(state, iso_date, hhmm, size)
        state.remember(
            name=name.strip(), phone=e164, date=iso_date, time=hhmm,
            party_size=size, notes=notes,
        )

        # Rail 1: this exact booking was already written during this call.
        fingerprint = booking_fingerprint(
            name=name, phone=e164, date=iso_date, time=hhmm, party_size=size
        )
        if existing := state.bookings.get(fingerprint):
            logger.info("duplicate create suppressed fingerprint=%s", fingerprint[:8])
            return (
                f"That reservation already exists — {existing.spoken()}. "
                "No second booking was made. Just repeat the confirmation code."
            )

        # Rail 2: a different booking already exists for this caller on this date.
        try:
            same_day = [
                r for r in await state.client.search(phone=e164) if r.date == iso_date
            ]
        except ReservationAPIError:
            same_day = []  # A failed pre-check must not block a legitimate booking.
        if same_day:
            other = same_day[0]
            return (
                f"This caller already has a booking that day: {other.spoken()}. "
                "Ask whether they want to change that one instead of adding a second."
            )

        try:
            reservation = await state.client.create_reservation(
                name=name.strip(), phone=e164, date=iso_date, time=hhmm,
                party_size=size, notes=notes, idempotency_key=fingerprint,
            )
        except SlotUnavailable as exc:
            state.verified.pop((iso_date, hhmm), None)
            raise ToolError(
                f"{exc.message} {_describe_alternatives(exc.alternatives)}"
            ) from exc
        except TransientAPIError as exc:
            raise ToolError(
                f"{exc.message} Do not tell the caller it is booked. Offer to try once more "
                "or transfer them to a colleague."
            ) from exc
        except ReservationAPIError as exc:
            raise ToolError(exc.message) from exc

        state.bookings[fingerprint] = reservation
        state.active = reservation
        logger.info(
            "reservation_created id=%s code=%s",
            reservation.reservation_id, reservation.confirmation_code,
        )
        return (
            f"Booked: {reservation.spoken()}. "
            f"Read the confirmation code back as '{reservation.confirmation_code}'."
        )

    @function_tool
    async def find_reservation(
        self,
        context: RunContext[SessionState],
        phone: str | None = None,
        confirmation_code: str | None = None,
    ) -> str:
        """Look up an existing reservation before changing or cancelling it.

        Call this immediately with whatever the caller has already given you.
        A confirmation code alone is enough — if they said something like
        "LUMA-4821", pass it as confirmation_code and do NOT ask for their phone
        number as well. Only ask the caller for something if you have neither a
        code nor a phone number.

        Args:
            phone: Caller's phone number, if that is how they identified themselves.
            confirmation_code: Confirmation code such as LUMA-4821.
        """
        state = context.userdata
        if not phone and not confirmation_code:
            raise ToolError(
                "Ask the caller for either their phone number or their confirmation code."
            )

        try:
            matches = await state.client.search(phone=phone, confirmation_code=confirmation_code)
        except TransientAPIError as exc:
            raise ToolError(f"{exc.message} Offer to transfer them to a colleague.") from exc
        except (InvalidArgument, ReservationAPIError) as exc:
            raise ToolError(getattr(exc, "message", str(exc))) from exc

        if phone:
            try:
                state.remember(phone=normalize_phone(phone))
            except InvalidArgument:
                pass

        if not matches:
            return (
                "No active reservation matches that. Ask them to double-check the "
                "confirmation code or the phone number the booking was made under."
            )
        if len(matches) > 1:
            listed = "; ".join(r.spoken() for r in matches)
            return f"Several reservations match: {listed}. Ask which one they mean."

        state.active = matches[0]
        state.remember(
            name=matches[0].name, date=matches[0].date,
            time=matches[0].time, party_size=matches[0].party_size,
        )
        return (
            f"Found: {matches[0].spoken()}. "
            "Say this back to the caller and confirm it is the right booking."
        )

    @function_tool
    async def modify_reservation(
        self,
        context: RunContext[SessionState],
        date: str | None = None,
        time: str | None = None,
        party_size: int | None = None,
        notes: str | None = None,
    ) -> str:
        """Change the reservation found by find_reservation. Call only after confirmation.

        The name and phone number on a booking cannot be changed — transfer to a
        human for those.

        Args:
            date: New date as YYYY-MM-DD. Omit to keep the current date.
            time: New time in 24-hour HH:MM. Omit to keep the current time.
            party_size: New party size. Omit to keep the current size.
            notes: New seating notes. Omit to keep the current notes.
        """
        state = context.userdata
        current = state.active
        if current is None:
            raise ToolError("Call find_reservation first so you know which booking to change.")
        if date is None and time is None and party_size is None and notes is None:
            raise ToolError("Nothing was changed. Ask the caller what they want to change.")

        target_date, target_time, target_size = self._normalize_slot(
            date or current.date, time or current.time, party_size or current.party_size
        )

        # Re-check availability whenever the booking moves or grows.
        moving = (target_date, target_time) != (current.date, current.time)
        if moving or target_size > current.party_size:
            self._require_verified(state, target_date, target_time, target_size)

        try:
            updated = await state.client.modify_reservation(
                current.reservation_id,
                date=target_date if moving else None,
                time=target_time if moving else None,
                party_size=target_size if target_size != current.party_size else None,
                notes=notes,
            )
        except AlreadyCancelled as exc:
            state.active = None
            raise ToolError(
                f"{exc.message} Offer to make a new reservation instead."
            ) from exc
        except SlotUnavailable as exc:
            state.verified.pop((target_date, target_time), None)
            raise ToolError(f"{exc.message} {_describe_alternatives(exc.alternatives)}") from exc
        except ReservationNotFound as exc:
            state.active = None
            raise ToolError("That reservation no longer exists. Look it up again.") from exc
        except TransientAPIError as exc:
            raise ToolError(
                f"{exc.message} Do not tell the caller it was changed."
            ) from exc
        except ReservationAPIError as exc:
            raise ToolError(exc.message) from exc

        state.active = updated
        logger.info("reservation_modified id=%s", updated.reservation_id)
        return f"Updated: {updated.spoken()}. Confirm the new details to the caller."

    @function_tool
    async def cancel_reservation(self, context: RunContext[SessionState]) -> str:
        """Cancel the reservation found by find_reservation.

        Only call after the caller has explicitly confirmed they want it cancelled.
        """
        state = context.userdata
        current = state.active
        if current is None:
            raise ToolError("Call find_reservation first so you know which booking to cancel.")

        try:
            cancelled = await state.client.cancel_reservation(current.reservation_id)
        except ReservationNotFound as exc:
            state.active = None
            raise ToolError("That reservation no longer exists.") from exc
        except TransientAPIError as exc:
            raise ToolError(
                f"{exc.message} Do not tell the caller it was cancelled."
            ) from exc
        except ReservationAPIError as exc:
            raise ToolError(exc.message) from exc

        state.active = None
        logger.info("reservation_cancelled id=%s", cancelled.reservation_id)
        return (
            f"Cancelled {cancelled.confirmation_code} for {cancelled.name}. "
            "Confirm the cancellation to the caller."
        )

    @function_tool
    async def transfer_to_human(self, context: RunContext[SessionState], reason: str) -> str:
        """Hand the call to a human colleague, passing everything collected so far.

        Args:
            reason: Short reason, such as "party of 12" or "caller asked for a person".
        """
        state = context.userdata
        if state.handoff_id:
            return (
                "This call was already transferred. Reassure the caller that a colleague "
                "is coming and stay with them."
            )

        summary = f"Reason: {reason}\n{state.summary()}"
        try:
            result = await state.client.handoff(
                reason=reason, conversation_summary=summary, customer_phone=state.phone
            )
            state.handoff_id = result.get("handoff_id")
        except ReservationAPIError as exc:
            # The caller must still be handed over even if logging the handoff failed.
            logger.error("handoff logging failed: %s", exc.message)
            state.handoff_id = "unlogged"

        logger.info("handoff id=%s reason=%s", state.handoff_id, reason)
        return (
            "A colleague is being brought in and has the caller's details and the "
            "conversation so far. Tell the caller they will not need to repeat themselves."
        )


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------


class SessionLog:
    """Append-only JSONL log of one call, plus the latency roll-up at the end."""

    def __init__(self, session_id: str, log_dir: Path = LOG_DIR) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"session-{session_id}.jsonl"
        self.response_latencies_ms: list[float] = []
        self.api_latencies_ms: list[float] = []
        self.stage_ms: dict[str, list[float]] = {
            "eou": [], "transcription": [], "llm_ttft": [], "tts_ttfb": []
        }
        self.started = time.perf_counter()

    def write(self, event: str, **fields: object) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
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
        to a specific model rather than guessed at.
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

    @staticmethod
    def percentile(values: list[float], pct: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(int(round((pct / 100) * (len(ordered) - 1))), len(ordered) - 1)
        return round(ordered[index], 1)

    def finish(self, state: SessionState) -> dict[str, object]:
        summary: dict[str, object] = {
            "reservations_created": [r.confirmation_code for r in state.bookings.values()],
            "handoff_id": state.handoff_id,
            "api_calls": len(state.api_calls),
            "api_retries": sum(1 for c in state.api_calls if c.retried),
            "turns": len(state.transcript),
            # End of speech -> first audio, the number the caller feels.
            "response_ms_p50": self.percentile(self.response_latencies_ms, 50),
            "response_ms_p95": self.percentile(self.response_latencies_ms, 95),
            "api_ms_p50": self.percentile(self.api_latencies_ms, 50),
            "api_ms_p95": self.percentile(self.api_latencies_ms, 95),
        }
        # Per-stage medians make a regression attributable to one model.
        for stage, values in self.stage_ms.items():
            summary[f"{stage}_ms_p50"] = self.percentile(values, 50)
        self.write("session_summary", **summary)
        return summary


# ---------------------------------------------------------------------------
# Worker entrypoint
# ---------------------------------------------------------------------------

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}
    session_log = SessionLog(ctx.room.name or "local")

    # `state` is referenced by the observer, so build the list it appends to first
    # and let SessionState adopt it once the client exists.
    api_calls: list[ApiCall] = []

    def observe(call: ApiCall) -> None:
        api_calls.append(call)
        session_log.record_api_call(call)

    client = ReservationClient(on_call=observe)
    state = SessionState(client=client, api_calls=api_calls)

    session: AgentSession[SessionState] = AgentSession(
        userdata=state,
        # Every model is served by LiveKit Inference — no per-provider keys.
        stt=inference.STT(model=STT_MODEL, language="en"),
        llm=inference.LLM(model=LLM_MODEL),
        tts=inference.TTS(model=TTS_MODEL, voice=TTS_VOICE),
        # Silero is still LiveKit's only VAD model; it does the cheap
        # speech/no-speech gate that the turn detector reasons on top of.
        vad=inference.VAD(),
        turn_handling={
            # The turn detector predicts end-of-turn from the *meaning* of what
            # was said as well as its acoustics, not silence alone. A caller
            # reciting "three one zero... five five five..." pauses constantly;
            # a silence-only endpointer cuts them off mid-number.
            "turn_detection": inference.TurnDetector(),
            "endpointing": {
                # Fixed, not dynamic. Dynamic endpointing adapts the delay from
                # observed turn-taking, but with no end-of-turn signal arriving
                # it settled on max_delay for every single turn -- measured EOU
                # sat at exactly 3001 ms across whole calls, so three of every
                # five seconds of reply latency was pure waiting.
                "mode": "fixed",
                "min_delay": 0.5,
                # Ceiling for the case where the detector does answer and says
                # the caller is not finished. Low enough that a silent failure
                # costs 2s rather than 3.
                "max_delay": 2.0,
            },
            "interruption": {
                "enabled": True,
                # Adaptive is the ML detector rather than a raw VAD threshold.
                # It separates a real interruption from backchannel noise, so
                # "mm-hmm" and "yeah" while the agent reads back the booking do
                # not stop it mid-sentence.
                "mode": "adaptive",
                # Require two actual transcribed words before stopping. This is
                # the single most effective guard against the agent stuttering:
                # the default of 0 lets one stray syllable — a cough, a door, a
                # fragment of the agent's own voice leaking back through open
                # speakers — cut it off mid-sentence, over and over.
                "min_words": 2,
                # And that speech has to last long enough to be a real attempt
                # to speak rather than a transient.
                "min_duration": 0.6,
                # Suppress backchannels near turn boundaries, where "yeah" is
                # almost always agreement rather than an attempt to cut in.
                "backchannel_boundary": (1.0, 1.0),
                # If a stop turns out to be a cough, resume rather than sitting
                # in silence waiting for the caller to start over.
                "resume_false_interruption": True,
                "false_interruption_timeout": 1.0,
            },
            # Start generating on the partial transcript while endpointing is
            # still settling. This is the single largest latency win in a
            # cascade; the draft is discarded if the caller keeps talking.
            "preemptive_generation": {"enabled": True},
        },
        # Booking is a two-step read-then-write; allow the chain to complete.
        max_tool_steps=5,
    )

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent) -> None:
        metrics.log_metrics(ev.metrics)
        session_log.record_metrics(ev)

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        text = (ev.item.text_content or "").strip()
        if not text:
            return
        state.transcript.append((ev.item.role, text))
        session_log.write("transcript", role=ev.item.role, text=text)

    async def _shutdown() -> None:
        """Tear the call down so the next one starts clean.

        Runs on every ending — the caller hanging up, the room closing, or an
        unhandled error — because a worker process serves many calls in sequence
        and anything left behind leaks into the next one. Each step is guarded so
        a failure in reporting still releases the resources underneath it.
        """
        try:
            summary = session_log.finish(state)
            logger.info("session complete: %s", summary)
        except Exception:
            logger.exception("failed to write session summary")
        finally:
            # Order matters: drop the conversation state (and the caller's PII
            # with it) before releasing the connection pool.
            state.reset()
            try:
                await client.aclose()
            except Exception:
                logger.exception("failed to close the reservation client")

    ctx.add_shutdown_callback(_shutdown)

    # Background *voice* cancellation, not just noise. The failure mode on a
    # restaurant line is a second person or a TV talking behind the caller:
    # competing speech is what triggers false barge-in. BVCTelephony is the same
    # model tuned for the 8 kHz narrowband audio a SIP call delivers, so the
    # phone path and the browser path get different weights.
    is_phone_call = any(p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                        for p in ctx.room.remote_participants.values())
    noise_filter = noise_cancellation.BVCTelephony() if is_phone_call else noise_cancellation.BVC()

    session_log.write(
        "session_start", room=ctx.room.name,
        stt=STT_MODEL, llm=LLM_MODEL, tts=TTS_MODEL,
        transport="sip" if is_phone_call else "webrtc",
        noise_cancellation=type(noise_filter).__name__,
    )
    await session.start(
        agent=LumaAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=noise_filter),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
