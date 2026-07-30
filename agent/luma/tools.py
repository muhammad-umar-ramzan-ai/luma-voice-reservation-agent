"""The reservations agent and its six tools.

Correctness lives here rather than in the prompt, because a prompt is advisory
and a tool is not. Three rails do the work:

* **Availability rail** — ``create_reservation`` and ``modify_reservation`` refuse
  to write unless ``check_availability`` verified that exact slot during this
  session, so the model cannot invent a free table.
* **Duplicate rail** — a per-session ledger keyed by the booking's content hash
  short-circuits repeat writes before any HTTP call, and a pre-create search
  surfaces an existing same-day booking instead of silently adding a second.
* **Argument rail** — arguments are validated against the real service calendar,
  and failures return ``ToolError`` text naming the valid options.

``ToolError`` messages are written as instructions to the model, not diagnostics
for a log: they say what was wrong *and* what to do next. That is why the agent
recovers from a bad argument in one turn. For transient failures the message
explicitly forbids claiming success — the dangerous outcome is not the outage, it
is confirming a reservation that was never created.
"""

from __future__ import annotations

import logging

from livekit.agents import Agent, RunContext, ToolError, function_tool

from .domain import (
    InvalidArgument,
    booking_fingerprint,
    format_date_spoken,
    format_time_spoken,
    normalize_date,
    normalize_party_size,
    normalize_phone,
    normalize_time,
)
from .prompt import GREETING, build_instructions
from .reservation_client import (
    AlreadyCancelled,
    Alternative,
    Availability,
    ReservationAPIError,
    ReservationNotFound,
    SlotUnavailable,
    TransientAPIError,
)
from .state import SessionState

logger = logging.getLogger("luma.agent")


def describe_alternatives(alternatives: list[Alternative]) -> str:
    if not alternatives:
        return "The system returned no alternative times for that date."
    offers = ", ".join(a.spoken() for a in alternatives)
    return f"Available alternatives on that date: {offers}. Offer these exact times only."


class LumaAgent(Agent):
    """The reservations host, with the six tools it can call."""

    def __init__(self) -> None:
        super().__init__(instructions=build_instructions())

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions=GREETING)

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
    def _normalize_slot(date: str, time: str, party_size: int | str) -> tuple[str, str, int]:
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
        return f"{when} is NOT available for {size}. {describe_alternatives(result.alternatives)}"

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
            same_day = [r for r in await state.client.search(phone=e164) if r.date == iso_date]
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
            raise ToolError(f"{exc.message} {describe_alternatives(exc.alternatives)}") from exc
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
            raise ToolError(f"{exc.message} Offer to make a new reservation instead.") from exc
        except SlotUnavailable as exc:
            state.verified.pop((target_date, target_time), None)
            raise ToolError(f"{exc.message} {describe_alternatives(exc.alternatives)}") from exc
        except ReservationNotFound as exc:
            state.active = None
            raise ToolError("That reservation no longer exists. Look it up again.") from exc
        except TransientAPIError as exc:
            raise ToolError(f"{exc.message} Do not tell the caller it was changed.") from exc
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
            raise ToolError(f"{exc.message} Do not tell the caller it was cancelled.") from exc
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
