"""Deterministic tests for reservation_client.py.

These run against a live mock API and use no LLM, so they are fast and
repeatable. They pin the guarantees the voice agent depends on but cannot
demonstrate reliably through conversation: idempotency, retry budget, phone
normalization, and error mapping.

    cd parse_voice_assessment_starter && uvicorn app:app --port 8000
    pytest tests/ --asyncio-mode=auto -v
"""

from __future__ import annotations

import httpx
import pytest

from luma.config import API_BASE_URL
from luma.domain import (
    InvalidArgument,
    booking_fingerprint,
    format_time_spoken,
    get_calendar,
    normalize_party_size,
    normalize_phone,
    normalize_time,
)
from luma.reservation_client import (
    AlreadyCancelled,
    InvalidRequest,
    ReservationClient,
    ReservationNotFound,
)

SEEDED_CODE = "LUMA-4821"
SEEDED_PHONE = "+13105550147"
SEEDED_ID = "res_existing_4821"

FRIDAY = "2026-08-14"
SATURDAY = "2026-08-15"
SUNDAY = "2026-08-16"  # the date whose first /availability call returns 503


@pytest.fixture
async def client():
    """A client against a freshly reset mock API."""
    async with ReservationClient() as c:
        await c.reset()
        yield c


# ---------------------------------------------------------------------------
# Argument normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("310-555-0199", "+13105550199"),
        ("(310) 555 0199", "+13105550199"),
        ("3105550199", "+13105550199"),
        ("13105550199", "+13105550199"),
        ("+1 310 555 0199", "+13105550199"),
        ("310.555.0199", "+13105550199"),
        ("three one zero 555 0199", "+13105550199"),
    ],
)
def test_phone_normalizes_to_e164(spoken, expected):
    assert normalize_phone(spoken) == expected


@pytest.mark.parametrize("bad", ["", "   ", "abc", "555-0199", "1234567890123456789"])
def test_phone_rejects_unusable_input(bad):
    with pytest.raises(InvalidArgument):
        normalize_phone(bad)


def test_time_accepts_spoken_and_24h_forms():
    assert normalize_time("6:30 PM") == "18:30"
    assert normalize_time("18:30") == "18:30"
    assert normalize_time("7 PM") == "19:00"


def test_time_rejects_slot_not_on_that_date():
    """21:00 is inside the advertised hours but does not exist in the API."""
    with pytest.raises(InvalidArgument) as exc:
        normalize_time("21:00", date=FRIDAY)
    # The error must tell the model what *is* bookable so it can self-correct.
    assert "5:30 PM" in str(exc.value)


def test_party_size_over_maximum_is_rejected_locally():
    """app.py caps party_size at 8 via Pydantic; we must never send 9."""
    maximum = get_calendar().max_party_size
    with pytest.raises(InvalidArgument) as exc:
        normalize_party_size(maximum + 1)
    assert "transfer to a human" in str(exc.value)


def test_format_time_spoken():
    assert format_time_spoken("18:30") == "6:30 PM"
    assert format_time_spoken("17:30") == "5:30 PM"


# ---------------------------------------------------------------------------
# Idempotency / duplicate prevention  (scenario T7)
# ---------------------------------------------------------------------------


def test_fingerprint_is_stable_and_content_addressed():
    args = dict(name="Jordan Lee", phone="310-555-0199", date=FRIDAY, time="18:00", party_size=4)
    # Same booking, cosmetically different input -> same key.
    assert booking_fingerprint(**args) == booking_fingerprint(**{**args, "name": "jordan  lee"})
    assert booking_fingerprint(**args) == booking_fingerprint(**{**args, "phone": "+13105550199"})
    # Any material change -> different key.
    assert booking_fingerprint(**args) != booking_fingerprint(**{**args, "party_size": 2})
    assert booking_fingerprint(**args) != booking_fingerprint(**{**args, "time": "19:30"})


async def test_repeated_create_returns_same_reservation(client):
    """The core duplicate-prevention guarantee behind T7."""
    args = dict(name="Morgan Reed", phone="310-555-0166", date=FRIDAY, time="20:00", party_size=2)

    first = await client.create_reservation(**args)
    second = await client.create_reservation(**args)

    assert first.reservation_id == second.reservation_id
    assert first.confirmation_code == second.confirmation_code

    matches = await client.search(phone="310-555-0166")
    assert len(matches) == 1, "a repeated create must not produce a second record"


async def test_repeated_create_does_not_consume_capacity_twice(client):
    before = await client.check_availability(date=FRIDAY, time="20:00", party_size=1)
    args = dict(name="Morgan Reed", phone="310-555-0166", date=FRIDAY, time="20:00", party_size=2)
    await client.create_reservation(**args)
    await client.create_reservation(**args)
    after = await client.check_availability(date=FRIDAY, time="20:00", party_size=1)

    assert before.remaining_capacity - after.remaining_capacity == 2


async def test_distinct_bookings_are_not_collapsed(client):
    """Content-addressed keys must not merge two different customers."""
    a = await client.create_reservation(
        name="Morgan Reed", phone="310-555-0166", date=FRIDAY, time="20:00", party_size=2
    )
    b = await client.create_reservation(
        name="Taylor Kim", phone="424-555-0188", date=FRIDAY, time="20:00", party_size=2
    )
    assert a.reservation_id != b.reservation_id


# ---------------------------------------------------------------------------
# Phone normalization across the API boundary
# ---------------------------------------------------------------------------


async def test_search_by_spoken_phone_finds_seeded_reservation(client):
    """The trap: app.py stores '+13105550147' and compares byte-for-byte."""
    found = await client.search(phone="310-555-0147")
    assert [r.confirmation_code for r in found] == [SEEDED_CODE]


async def test_unnormalized_phone_would_have_missed_it():
    """Demonstrates *why* normalization is required, by bypassing the client."""
    async with httpx.AsyncClient(base_url=API_BASE_URL) as raw:
        missed = await raw.get("/reservations/search", params={"phone": "310-555-0147"})
        hit = await raw.get("/reservations/search", params={"phone": SEEDED_PHONE})

    assert missed.json()["results"] == [], "raw digits should match nothing"
    assert len(hit.json()["results"]) == 1


async def test_created_reservation_is_findable_by_the_number_the_caller_said(client):
    """Create and search must agree on one representation."""
    await client.create_reservation(
        name="Jordan Lee", phone="310-555-0199", date=FRIDAY, time="17:30", party_size=4
    )
    assert len(await client.search(phone="310-555-0199")) == 1
    assert len(await client.search(phone="+13105550199")) == 1


async def test_search_by_confirmation_code_is_case_insensitive(client):
    found = await client.search(confirmation_code="luma-4821")
    assert [r.reservation_id for r in found] == [SEEDED_ID]


async def test_search_requires_a_criterion(client):
    with pytest.raises(InvalidRequest) as exc:
        await client.search()
    assert exc.value.code == "SEARCH_CRITERIA_REQUIRED"


# ---------------------------------------------------------------------------
# Transient failure handling  (scenario T6)
# ---------------------------------------------------------------------------


async def test_injected_503_is_retried_exactly_once_and_succeeds(client):
    """app.py returns 503 on the first /availability call for 2026-08-16."""
    calls: list = []
    async with ReservationClient(on_call=calls.append) as c:
        await c.reset()
        result = await c.check_availability(date=SUNDAY, time="18:00", party_size=2)

    assert result.available is True
    availability = [c for c in calls if c.path == "/availability"]
    assert len(availability) == 1, "the retry must stay inside one logical call"
    assert availability[0].attempts == 2, "one original attempt plus exactly one retry"
    assert availability[0].status == 200, "the retry recovered without inventing a result"


async def test_retry_budget_is_not_exceeded():
    """With retries disabled the 503 surfaces instead of being masked."""
    from luma.reservation_client import TransientAPIError

    async with ReservationClient(max_retries=0) as c:
        await c.reset()
        with pytest.raises(TransientAPIError) as exc:
            await c.check_availability(date=SUNDAY, time="18:00", party_size=2)

    assert exc.value.status == 503


async def test_client_errors_are_never_retried(client):
    """A 422 must cost exactly one attempt — repeating it changes nothing."""
    calls: list = []
    async with ReservationClient(on_call=calls.append) as c:
        with pytest.raises(InvalidRequest):
            await c.check_availability(date=FRIDAY, time="21:00", party_size=2)

    assert calls[-1].attempts == 1
    assert calls[-1].error_code == "INVALID_SLOT"


# ---------------------------------------------------------------------------
# Availability and alternatives  (scenario T2)
# ---------------------------------------------------------------------------


async def test_unavailable_slot_returns_api_alternatives(client):
    """18:30 on Friday has 0 capacity; alternatives must come from the API."""
    result = await client.check_availability(date=FRIDAY, time="18:30", party_size=4)

    assert result.available is False
    assert result.alternatives, "the agent must have real alternatives to offer"
    assert all(a.remaining_capacity >= 4 for a in result.alternatives)
    # 19:30 is the alternative scenario T2 expects the caller to accept.
    assert "19:30" in [a.time for a in result.alternatives]


async def test_creating_into_a_full_slot_raises_with_alternatives(client):
    from luma.reservation_client import SlotUnavailable

    with pytest.raises(SlotUnavailable) as exc:
        await client.create_reservation(
            name="Taylor Kim", phone="424-555-0188", date=FRIDAY, time="18:30", party_size=4
        )
    assert exc.value.alternatives


# ---------------------------------------------------------------------------
# Modify and cancel  (scenarios T4, T5)
# ---------------------------------------------------------------------------


async def test_modify_seeded_reservation(client):
    updated = await client.modify_reservation(SEEDED_ID, time="19:30", party_size=4)
    assert updated.time == "19:30"
    assert updated.party_size == 4
    assert updated.name == "Alex Morgan", "modify must not disturb identity fields"


async def test_modify_releases_the_original_slot(client):
    before = await client.check_availability(date=FRIDAY, time="18:00", party_size=1)
    await client.modify_reservation(SEEDED_ID, time="19:30")
    after = await client.check_availability(date=FRIDAY, time="18:00", party_size=1)
    assert after.remaining_capacity == before.remaining_capacity + 2


async def test_cancel_then_search_hides_the_reservation(client):
    """The API keeps returning cancelled rows; the client must filter them."""
    await client.cancel_reservation(SEEDED_ID)

    assert await client.search(confirmation_code=SEEDED_CODE) == []
    including = await client.search(confirmation_code=SEEDED_CODE, include_cancelled=True)
    assert [r.status for r in including] == ["cancelled"]


async def test_modifying_a_cancelled_reservation_is_rejected(client):
    await client.cancel_reservation(SEEDED_ID)
    with pytest.raises(AlreadyCancelled):
        await client.modify_reservation(SEEDED_ID, time="19:30")


async def test_unknown_reservation_raises_not_found(client):
    with pytest.raises(ReservationNotFound):
        await client.cancel_reservation("res_does_not_exist")


# ---------------------------------------------------------------------------
# Handoff
# ---------------------------------------------------------------------------


async def test_handoff_preserves_customer_context(client):
    result = await client.handoff(
        reason="party_too_large",
        conversation_summary="Caller wants a table for 12 on Saturday.",
        customer_phone="+13105550199",
    )
    assert result["status"] == "queued"
    assert result["customer_phone"] == "+13105550199"
    assert "12" in result["conversation_summary"]
