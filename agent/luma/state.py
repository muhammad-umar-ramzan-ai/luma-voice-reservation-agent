"""Per-call session state, held as the AgentSession's userdata."""

from __future__ import annotations

from dataclasses import dataclass, field

from .domain import format_date_spoken, format_phone_spoken, format_time_spoken
from .reservation_client import ApiCall, Reservation, ReservationClient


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
