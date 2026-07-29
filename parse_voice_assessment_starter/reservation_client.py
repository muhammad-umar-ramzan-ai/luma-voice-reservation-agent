"""Async client for the Luma Bistro reservation API (app.py).

Everything the voice agent needs in order to talk to the reservation API
*correctly* lives here: argument normalization, retry policy, idempotency, and
error translation. The agent layer above deals only in typed exceptions.

Three behaviours of app.py drive this design, and each one silently breaks a
naive client:

1. ``phone()`` (app.py:20) keeps digits **and** ``+``, then compares the result
   byte-for-byte. The seeded reservation stores ``+13105550147``, so a caller
   saying "310-555-0147" normalizes to ``3105550147`` and matches nothing.
   Every number crossing the boundary is forced to E.164 here so that create
   and search agree on one representation.

2. ``POST /reservations`` caches by ``Idempotency-Key`` *without* comparing the
   request body (app.py:47). A random key per attempt duplicates on retry; a
   constant key returns somebody else's reservation. The key is therefore a hash
   of the booking's own identity.

3. ``slot()`` (app.py:21) accepts only the seeded dates and times, though the
   restaurant advertises 17:00-22:00. Arguments are validated against the real
   calendar before spending a network round trip.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date as date_cls
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger("luma.api")

HERE = Path(__file__).resolve().parent
SEED_DATA_PATH = HERE / "seed_data.json"

API_BASE_URL = os.getenv("LUMA_API_BASE_URL", "http://localhost:8000").rstrip("/")
API_TIMEOUT_S = float(os.getenv("LUMA_API_TIMEOUT_S", "8.0"))

# Transient-failure retries. Deliberately 1, not the conventional 3: a caller is
# waiting in real time, and scenario T6 requires retrying at most once.
API_MAX_RETRIES = int(os.getenv("LUMA_API_MAX_RETRIES", "1"))

# Ceiling on how long a server-supplied retry_after_ms is honoured, so a
# misbehaving upstream cannot stall the conversation past the caller's patience.
API_MAX_RETRY_DELAY_S = float(os.getenv("LUMA_API_MAX_RETRY_DELAY_S", "1.5"))

RETRYABLE_STATUS = frozenset({502, 503, 504})


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class InvalidArgument(ValueError):
    """A tool argument is unusable and cannot be repaired locally.

    Messages are written to be handed straight back to the model: they state what
    was wrong *and* what the valid options are, so it can self-correct without
    spending an API round trip.
    """


class ReservationAPIError(Exception):
    """Base class for failures reported by the reservation API."""

    def __init__(self, message: str, *, code: str = "API_ERROR", status: int | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


class TransientAPIError(ReservationAPIError):
    """Upstream was temporarily unavailable and the retry budget is spent."""


class SlotUnavailable(ReservationAPIError):
    """The slot cannot seat the party. Carries the API's own alternatives."""

    def __init__(self, message: str, alternatives: Sequence[Alternative] = ()):
        super().__init__(message, code="SLOT_UNAVAILABLE", status=409)
        self.alternatives = list(alternatives)


class ReservationNotFound(ReservationAPIError):
    def __init__(self, message: str = "No reservation found."):
        super().__init__(message, code="NOT_FOUND", status=404)


class AlreadyCancelled(ReservationAPIError):
    def __init__(self, message: str = "That reservation is already cancelled."):
        super().__init__(message, code="ALREADY_CANCELLED", status=409)


class InvalidRequest(ReservationAPIError):
    """The API rejected the arguments (422)."""

    def __init__(self, message: str, code: str = "INVALID_REQUEST"):
        super().__init__(message, code=code, status=422)


# ---------------------------------------------------------------------------
# Service calendar — loaded from the fixed seed data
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
    raw = json.loads(SEED_DATA_PATH.read_text(encoding="utf-8"))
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


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class Alternative(BaseModel):
    date: str
    time: str
    remaining_capacity: int

    def spoken(self) -> str:
        return format_time_spoken(self.time)


class Availability(BaseModel):
    available: bool
    date: str
    time: str
    party_size: int
    remaining_capacity: int = 0
    alternatives: list[Alternative] = Field(default_factory=list)


class Reservation(BaseModel):
    reservation_id: str
    confirmation_code: str
    name: str
    phone: str
    date: str
    time: str
    party_size: int
    notes: str | None = None
    status: str = "confirmed"

    @property
    def is_active(self) -> bool:
        return self.status != "cancelled"

    def spoken(self) -> str:
        return (
            f"{self.name}, party of {self.party_size}, "
            f"{format_date_spoken(self.date)} at {format_time_spoken(self.time)}, "
            f"confirmation code {self.confirmation_code}"
        )


# ---------------------------------------------------------------------------
# Call telemetry
# ---------------------------------------------------------------------------


@dataclass
class ApiCall:
    """One logical API call, including any retry, for latency reporting."""

    method: str
    path: str
    duration_ms: float
    attempts: int = 1
    status: int | None = None
    error_code: str | None = None

    @property
    def retried(self) -> bool:
        return self.attempts > 1


CallObserver = Callable[[ApiCall], None]


@dataclass
class _Attempt:
    response: httpx.Response | None = None
    error: Exception | None = None
    retry_after_s: float = 0.0
    detail: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class ReservationClient:
    """Async wrapper over the reservation API.

    Args:
        base_url: API root. Defaults to ``LUMA_API_BASE_URL``.
        on_call: Invoked once per logical call with an :class:`ApiCall` record.
        max_retries: Transient-failure retry budget. Defaults to ``LUMA_API_MAX_RETRIES``.
        transport: Injected httpx transport, for tests that force failures.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        on_call: CallObserver | None = None,
        max_retries: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._on_call = on_call
        self._max_retries = API_MAX_RETRIES if max_retries is None else max_retries
        self._client = httpx.AsyncClient(
            base_url=(base_url or API_BASE_URL).rstrip("/"),
            timeout=API_TIMEOUT_S,
            transport=transport,
            headers={"User-Agent": "luma-voice-agent/1.0"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> ReservationClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    # -- transport ---------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """Issue a request, retrying only transient failures.

        Retried: 502/503/504, connection errors, timeouts — safe to repeat, and
        writes carry a stable idempotency key so a repeat cannot double-book.
        Never retried: every 4xx. A 409 or 422 is the server stating a fact; a
        repeat returns the same answer and wastes the caller's time.
        """
        budget = max(0, self._max_retries)
        started = time.perf_counter()
        attempts = 0
        last = _Attempt()

        while attempts <= budget:
            attempts += 1
            last = await self._attempt(method, path, params=params, json=json, headers=headers)

            transient = last.error is not None or (
                last.response is not None and last.response.status_code in RETRYABLE_STATUS
            )
            if not transient:
                break
            if attempts <= budget:
                delay = min(last.retry_after_s, API_MAX_RETRY_DELAY_S)
                logger.warning(
                    "transient failure on %s %s (attempt %d of %d), retrying in %.0fms",
                    method, path, attempts, budget + 1, delay * 1000,
                )
                if delay:
                    await asyncio.sleep(delay)

        detail = last.detail or {}
        status = last.response.status_code if last.response is not None else None
        self._emit(
            ApiCall(
                method=method,
                path=path,
                duration_ms=(time.perf_counter() - started) * 1000,
                attempts=attempts,
                status=status,
                error_code=str(detail.get("code")) if status and status >= 400 else None,
            )
        )

        if last.error is not None:
            raise TransientAPIError(
                "The reservation system is not responding right now.",
                code="UPSTREAM_UNREACHABLE",
            ) from last.error

        assert last.response is not None
        if last.response.status_code >= 400:
            raise self._translate(last.response.status_code, detail)
        return last.response.json()

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None,
        json: dict[str, Any] | None,
        headers: dict[str, str] | None,
    ) -> _Attempt:
        try:
            response = await self._client.request(
                method, path, params=params, json=json, headers=headers
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            return _Attempt(error=exc, retry_after_s=0.25)

        detail = self._detail(response)
        retry_after_s = 0.0
        if response.status_code in RETRYABLE_STATUS:
            retry_after_s = float(detail.get("retry_after_ms", 250)) / 1000
        return _Attempt(response=response, retry_after_s=retry_after_s, detail=detail)

    @staticmethod
    def _detail(response: httpx.Response) -> dict[str, Any]:
        """Pull the error envelope out of a FastAPI response.

        ``HTTPException`` with a dict detail yields ``{"detail": {...}}``; Pydantic
        request-validation failures yield ``{"detail": [...]}`` instead.
        """
        if response.status_code < 400:
            return {}
        try:
            body = response.json()
        except ValueError:
            return {}
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, dict):
            return detail
        if isinstance(detail, list):
            return {"code": "VALIDATION_ERROR", "errors": detail}
        return {"code": "API_ERROR" if detail is None else str(detail)}

    def _translate(self, status: int, detail: dict[str, Any]) -> ReservationAPIError:
        code = str(detail.get("code", "API_ERROR"))

        if status == 404:
            return ReservationNotFound()
        if status == 409:
            if code == "ALREADY_CANCELLED":
                return AlreadyCancelled()
            return SlotUnavailable(
                "That slot can no longer seat the party.",
                alternatives=[Alternative(**a) for a in detail.get("alternatives", [])],
            )
        if status == 422:
            if code == "INVALID_SLOT":
                return InvalidRequest(
                    "That date and time is not a bookable seating slot.", code="INVALID_SLOT"
                )
            if code == "SEARCH_CRITERIA_REQUIRED":
                return InvalidRequest(
                    "A phone number or confirmation code is required to look up a reservation.",
                    code="SEARCH_CRITERIA_REQUIRED",
                )
            return InvalidRequest(self._describe_validation(detail), code="VALIDATION_ERROR")
        if status in RETRYABLE_STATUS:
            return TransientAPIError(
                "The reservation system is temporarily unavailable.",
                code=code or "TEMPORARY_UPSTREAM_FAILURE",
                status=status,
            )
        return ReservationAPIError(
            f"Reservation system error ({status}).", code=code, status=status
        )

    @staticmethod
    def _describe_validation(detail: dict[str, Any]) -> str:
        """Turn Pydantic's error list into one sentence the model can act on."""
        parts: list[str] = []
        for err in (detail.get("errors") or [])[:3]:
            if not isinstance(err, dict):
                continue
            loc = ".".join(str(p) for p in err.get("loc", []) if p not in ("body", "query"))
            parts.append(f"{loc or 'input'}: {err.get('msg', 'invalid')}")
        return "The reservation system rejected the request — " + (
            "; ".join(parts) if parts else "invalid arguments."
        )

    def _emit(self, call: ApiCall) -> None:
        logger.info(
            "api_call method=%s path=%s status=%s attempts=%d duration_ms=%.1f",
            call.method, call.path, call.status, call.attempts, call.duration_ms,
        )
        if self._on_call is not None:
            self._on_call(call)

    # -- endpoints ---------------------------------------------------------

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/health")

    async def check_availability(self, *, date: str, time: str, party_size: int) -> Availability:
        payload = await self._request(
            "GET", "/availability", params={"date": date, "time": time, "party_size": party_size}
        )
        return Availability(**payload)

    async def create_reservation(
        self,
        *,
        name: str,
        phone: str,
        date: str,
        time: str,
        party_size: int,
        notes: str | None = None,
        idempotency_key: str | None = None,
    ) -> Reservation:
        """Create a reservation, deduplicated by a content-derived idempotency key."""
        e164 = normalize_phone(phone)
        key = idempotency_key or booking_fingerprint(
            name=name, phone=e164, date=date, time=time, party_size=party_size
        )
        payload = await self._request(
            "POST",
            "/reservations",
            json={
                "name": name,
                "phone": e164,
                "date": date,
                "time": time,
                "party_size": party_size,
                "notes": notes,
            },
            headers={"Idempotency-Key": key},
        )
        return Reservation(**payload)

    async def search(
        self,
        *,
        phone: str | None = None,
        confirmation_code: str | None = None,
        include_cancelled: bool = False,
    ) -> list[Reservation]:
        """Find reservations by phone or confirmation code.

        The phone number is normalized to E.164 first, because the API compares the
        stored string byte-for-byte. Cancelled rows are filtered out by default —
        the API returns them, and acting on one produces a confusing 409 later.
        """
        if not phone and not confirmation_code:
            raise InvalidRequest(
                "Ask the caller for either their phone number or confirmation code.",
                code="SEARCH_CRITERIA_REQUIRED",
            )
        params: dict[str, Any] = {}
        if phone:
            params["phone"] = normalize_phone(phone)
        if confirmation_code:
            params["confirmation_code"] = confirmation_code.strip().upper()

        payload = await self._request("GET", "/reservations/search", params=params)
        found = [Reservation(**r) for r in payload.get("results", [])]
        return found if include_cancelled else [r for r in found if r.is_active]

    async def modify_reservation(
        self,
        reservation_id: str,
        *,
        date: str | None = None,
        time: str | None = None,
        party_size: int | None = None,
        notes: str | None = None,
    ) -> Reservation:
        changes = {
            k: v
            for k, v in (
                ("date", date), ("time", time), ("party_size", party_size), ("notes", notes)
            )
            if v is not None
        }
        if not changes:
            raise InvalidRequest("No changes were requested.", code="NO_CHANGES")
        payload = await self._request("PATCH", f"/reservations/{reservation_id}", json=changes)
        return Reservation(**payload)

    async def cancel_reservation(self, reservation_id: str) -> Reservation:
        payload = await self._request("POST", f"/reservations/{reservation_id}/cancel")
        return Reservation(**payload)

    async def handoff(
        self, *, reason: str, conversation_summary: str, customer_phone: str | None = None
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/handoff",
            json={
                "reason": reason,
                "conversation_summary": conversation_summary,
                "customer_phone": customer_phone,
            },
        )

    async def reset(self) -> dict[str, Any]:
        """Reset the mock to its seeded state. Used by the evaluation harness."""
        return await self._request("POST", "/admin/reset")
