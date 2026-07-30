"""Async HTTP client for the Luma Bistro reservation API (app.py).

The only module that speaks HTTP. It owns retry policy, idempotency, and error
translation; everything above it deals in typed exceptions and domain objects.

Retry policy is deliberately narrow:

* **Retried** — 502/503/504, connection errors, and timeouts. These are transient
  and the request can safely be repeated. Writes carry a content-derived
  idempotency key, so repeating a POST cannot double-book.
* **Never retried** — every 4xx. A 409 or 422 is the server stating a fact about
  the world; repeating it produces the same answer and burns the caller's time.

The default budget is 1, not the conventional 3: a voice caller is waiting in
real time, and the assessment's T6 scenario requires retrying at most once.

One behaviour of ``app.py`` drives the idempotency design: ``POST /reservations``
caches by ``Idempotency-Key`` *without* comparing the request body (app.py:47).
A random key per attempt duplicates on retry; a constant key returns somebody
else's reservation. The key is therefore a hash of the booking's own identity.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, Field

from . import config
from .domain import (
    booking_fingerprint,
    format_date_spoken,
    format_time_spoken,
    normalize_phone,
)

logger = logging.getLogger("luma.api")

RETRYABLE_STATUS = frozenset({502, 503, 504})


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ReservationAPIError(Exception):
    """Base class for failures reported by the reservation API."""

    def __init__(self, message: str, *, code: str = "API_ERROR", status: int | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


class TransientAPIError(ReservationAPIError):
    """Upstream was temporarily unavailable and the retry budget is spent."""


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


class SlotUnavailable(ReservationAPIError):
    """The slot cannot seat the party. Carries the API's own alternatives."""

    def __init__(self, message: str, alternatives: Sequence[Alternative] = ()):
        super().__init__(message, code="SLOT_UNAVAILABLE", status=409)
        self.alternatives = list(alternatives)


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
        self._max_retries = config.API_MAX_RETRIES if max_retries is None else max_retries
        self._client = httpx.AsyncClient(
            base_url=(base_url or config.API_BASE_URL).rstrip("/"),
            timeout=config.API_TIMEOUT_S,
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
        """Issue a request, retrying only transient failures."""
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
                delay = min(last.retry_after_s, config.API_MAX_RETRY_DELAY_S)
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
