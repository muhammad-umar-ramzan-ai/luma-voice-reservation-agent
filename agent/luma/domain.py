"""Restaurant facts, argument normalization, and value formatting.

This module is the single place that knows how to turn what a caller *says* into
what the reservation API *accepts*. Two conversions here are load-bearing:

* **Phone numbers.** The mock API's ``phone()`` helper (app.py:20) strips
  everything except digits and ``+``, then compares the result byte-for-byte.
  Its seed record stores ``+13105550147``, so a caller saying "310-555-0147"
  normalizes to ``3105550147`` and matches *nothing*. Every phone number
  crossing the API boundary is forced to E.164 here so that create and search
  agree on one representation.

* **Slots.** The restaurant advertises 17:00-22:00, but ``slot()`` (app.py:21)
  only accepts the six seeded times per date and returns 422 for anything else.
  Arguments are validated against the real calendar before spending a network
  round trip.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date as date_cls
from datetime import datetime
from functools import lru_cache

from . import config


class InvalidArgument(ValueError):
    """A tool argument is unusable and cannot be repaired locally.

    Messages are written to be handed straight back to the model: they state what
    was wrong *and* what the valid options are, so it can self-correct without
    spending an API round trip.
    """


# ---------------------------------------------------------------------------
# Service calendar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServiceCalendar:
    """The dates and times the reservation API will actually accept."""

    name: str
    timezone: str
    hours: str
    max_party_size: int
    slots: dict[str, tuple[str, ...]]

    @property
    def dates(self) -> tuple[str, ...]:
        return tuple(sorted(self.slots))

    def times_for(self, date: str) -> tuple[str, ...]:
        return self.slots.get(date, ())

    def describe(self) -> str:
        """A compact, speakable summary for the agent's system prompt."""
        lines = [
            f"{self.name} — {self.hours} ({self.timezone}).",
            f"Largest party bookable by phone: {self.max_party_size}.",
            "Bookable slots (nothing outside this list exists in the system):",
        ]
        for day in self.dates:
            times = ", ".join(format_time_spoken(t) for t in self.times_for(day))
            lines.append(f"  {format_date_spoken(day)} ({day}): {times}")
        return "\n".join(lines)


@lru_cache(maxsize=1)
def get_calendar() -> ServiceCalendar:
    """Load the calendar from seed_data.json rather than hardcoding it.

    One source of truth: if the fixed data changes, both the agent's prompt and
    its argument validation follow automatically.
    """
    path = config.SEED_DATA_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:  # pragma: no cover - configuration error
        raise RuntimeError(
            f"Seed data not found at {path}. Set LUMA_SEED_DATA_PATH to the "
            "starter package's seed_data.json."
        ) from exc

    restaurant = raw["restaurant"]
    return ServiceCalendar(
        name=restaurant["name"],
        timezone=restaurant["timezone"],
        hours=restaurant["hours"],
        max_party_size=int(restaurant["max_standard_party_size"]),
        slots={day: tuple(sorted(times)) for day, times in sorted(raw["availability"].items())},
    )


# ---------------------------------------------------------------------------
# Argument normalization
# ---------------------------------------------------------------------------

_DIGITS = re.compile(r"\d")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")

# Spoken numbers arrive as words often enough to be worth handling.
_SPOKEN_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}


def normalize_phone(raw: str) -> str:
    """Return `raw` as E.164 (``+1XXXXXXXXXX`` for North America)."""
    if not raw or not raw.strip():
        raise InvalidArgument("No phone number was provided. Ask the caller for it.")

    text = raw.strip().lower()
    for word, digit in _SPOKEN_DIGITS.items():
        text = re.sub(rf"\b{word}\b", digit, text)

    explicit_intl = text.startswith("+")
    digits = "".join(_DIGITS.findall(text))
    if not digits:
        raise InvalidArgument(
            f"'{raw}' contains no digits. Ask the caller to repeat their phone number."
        )

    if explicit_intl:
        candidate = digits
    elif len(digits) == 10:
        candidate = f"1{digits}"
    elif len(digits) == 11 and digits.startswith("1"):
        candidate = digits
    else:
        raise InvalidArgument(
            f"'{raw}' is not a valid 10-digit US phone number (got {len(digits)} digits). "
            "Ask the caller to repeat it."
        )

    if not 11 <= len(candidate) <= 15:
        raise InvalidArgument(f"'{raw}' is not a valid phone number. Ask the caller to repeat it.")
    return f"+{candidate}"


def normalize_date(raw: str) -> str:
    """Validate an ISO ``YYYY-MM-DD`` date against the bookable calendar."""
    calendar = get_calendar()
    if not raw or not _DATE_RE.match(raw.strip()):
        raise InvalidArgument(
            f"'{raw}' is not a valid date. Use YYYY-MM-DD, for example {calendar.dates[0]}."
        )
    value = raw.strip()
    try:
        date_cls.fromisoformat(value)
    except ValueError as exc:
        raise InvalidArgument(f"'{raw}' is not a real calendar date.") from exc

    if value not in calendar.slots:
        available = ", ".join(f"{format_date_spoken(d)} ({d})" for d in calendar.dates)
        raise InvalidArgument(
            f"{format_date_spoken(value)} is not open for booking. Luma Bistro currently has "
            f"availability on: {available}. Offer the caller one of these dates."
        )
    return value


def normalize_time(raw: str, *, date: str | None = None) -> str:
    """Validate a 24-hour ``HH:MM`` time, optionally against a specific date."""
    if not raw:
        raise InvalidArgument("No time was provided. Ask the caller what time they want.")

    text = raw.strip().upper()
    # Accept "6:30 PM" as well as "18:30".
    meridiem = re.match(r"^(\d{1,2})(?::([0-5]\d))?\s*(AM|PM)$", text)
    if meridiem:
        hour = int(meridiem.group(1)) % 12
        if meridiem.group(3) == "PM":
            hour += 12
        text = f"{hour:02d}:{meridiem.group(2) or '00'}"

    match = _TIME_RE.match(text)
    if not match:
        raise InvalidArgument(f"'{raw}' is not a valid time. Use 24-hour HH:MM, for example 18:30.")
    value = f"{int(match.group(1)):02d}:{match.group(2)}"

    if date is not None:
        times = get_calendar().times_for(date)
        if times and value not in times:
            spoken = ", ".join(format_time_spoken(t) for t in times)
            raise InvalidArgument(
                f"{format_time_spoken(value)} is not a seating time on "
                f"{format_date_spoken(date)}. Seating times are: {spoken}. "
                "Offer the caller one of these instead."
            )
    return value


def normalize_party_size(raw: int | str) -> int:
    """Validate party size against the phone-bookable maximum."""
    try:
        size = int(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(
            f"'{raw}' is not a number. Ask how many people are in the party."
        ) from exc

    if size < 1:
        raise InvalidArgument("Party size must be at least 1.")

    maximum = get_calendar().max_party_size
    if size > maximum:
        # app.py caps party_size at 8 via Pydantic, so this must never reach it.
        raise InvalidArgument(
            f"A party of {size} is larger than the {maximum} that can be booked by phone. "
            "Large parties need the events team — transfer to a human."
        )
    return size


# ---------------------------------------------------------------------------
# Formatting for speech
# ---------------------------------------------------------------------------


def format_date_spoken(iso_date: str) -> str:
    """``2026-08-14`` -> ``Friday, August 14``."""
    try:
        parsed = datetime.strptime(iso_date, "%Y-%m-%d")
    except ValueError:
        return iso_date
    return f"{parsed:%A}, {parsed:%B} {parsed.day}"


def format_time_spoken(hhmm: str) -> str:
    """``18:30`` -> ``6:30 PM``."""
    match = _TIME_RE.match(hhmm or "")
    if not match:
        return hhmm
    hour, minute = int(match.group(1)), match.group(2)
    suffix = "AM" if hour < 12 else "PM"
    return f"{hour % 12 or 12}:{minute} {suffix}"


def format_phone_spoken(e164: str) -> str:
    """``+13105550147`` -> ``310-555-0147`` for reading back to the caller."""
    digits = "".join(_DIGITS.findall(e164))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}" if len(digits) == 10 else e164


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def booking_fingerprint(*, name: str, phone: str, date: str, time: str, party_size: int) -> str:
    """A stable idempotency key derived from the booking's own identity.

    Hashing the content gives both properties at once: retries of the same booking
    collapse server-side, and two genuinely different bookings never collide.
    Name is case- and whitespace-normalized so "Jordan Lee" and "jordan  lee" are
    treated as one booking.
    """
    canonical = "|".join([
        " ".join(name.split()).casefold(),
        normalize_phone(phone),
        date,
        time,
        str(int(party_size)),
    ])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
