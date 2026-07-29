# Luma Bistro Voice Agent — Design

**Date:** 2026-07-29
**Status:** Approved, in implementation

## Goal

A real-time browser voice agent that books, modifies, and cancels reservations at Luma
Bistro through the client-supplied mock API, handling interruptions, transient API
failures, and human handoff.

## Stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | LiveKit Agents 1.6.7 (Python) | Handles WebRTC transport, turn-taking, barge-in truncation, and tool dispatch. Ships a first-class test harness (`session.run` + `RunAssert`) that turns the seven required scenarios into real assertions. |
| Transport | LiveKit Cloud (WebRTC) | Sub-100 ms media path, no SIP/PSTN cost, works in-browser. Adaptive jitter buffer and Opus DTX for free. |
| Speech + reasoning | OpenAI `gpt-realtime` (speech-to-speech) | Single round trip from user audio to agent audio, ~300–600 ms end-of-utterance to first audio versus ~700–900 ms for a cascade. Preserves prosody and handles disfluent corrections ("no wait, make it four") without a transcription bottleneck. |
| Reservation backend | Client's FastAPI mock, committed unmodified | The assessment fixes this contract. |

**Tradeoff accepted:** speech-to-speech removes the discrete STT and TTS stages, so
per-stage latency is not separately measurable and text-level guardrails cannot inspect a
transcript before it reaches the model. Mitigation: correctness is enforced in the *tool
layer* rather than the text layer (see Guardrails), and `input_audio_transcription` is
enabled so transcripts still exist for logging and evaluation.

## Layout

```
mock_api/            Client starter, unmodified (vendor drop, commit 1)
src/luma/
  config.py          Settings from env
  domain.py          Slot grid, E.164 phone normalization, spoken date/time formatting
  reservation_client.py  Async httpx client: retry, idempotency, typed errors
  state.py           Session userdata: collected fields, verified slots, booking ledger
  tools.py           Six function tools
  agent.py           LumaAgent — instructions + tool bindings
  observability.py   JSONL structured logs, latency capture
  worker.py          AgentServer entrypoint
web/                 Browser client + token endpoint
tests/               Deterministic client tests
eval/                T1–T7 scenario harness → EVALUATION_RESULTS.md
```

## Mock API constraints that drive the design

Read from `mock_api/app.py`; each one silently breaks a naive agent.

1. **`phone()` (line 20) keeps digits *and* `+`.** Seed data stores `+13105550147`. A
   caller saying "310-555-0147" normalizes to `3105550147`, which does not match — so
   search returns empty. **The client must force E.164 on both create and search.**
2. **`slot()` (line 21) accepts only the three seeded dates × six times** (17:30–20:00),
   though the prose advertises 17:00–22:00. Anything else is a 422. The agent's
   instructions carry the *real* grid, not the prose.
3. **Idempotency is content-blind** (line 47): a repeated key returns the cached record
   without comparing the body. The key must therefore be derived from booking content —
   a random key duplicates on retry, a fixed key returns the wrong reservation.
4. **`/reservations/search` does not filter by status** (line 56), so it returns
   cancelled rows. The client filters them.
5. **`Update` (line 29) has no `name` or `phone` field.** Changing the name on a booking
   is impossible through the API and must route to handoff.
6. **`party_size` is capped at 8 by Pydantic** on both endpoints, so a party of 9 fails
   with a framework 422 before any handler runs. Caught client-side and routed to handoff.
7. **The injected 503 is one-shot, date-specific, and fires after slot validation**
   (line 40). Retry budget is exactly 1.

## Guardrails

**Duplicate prevention — three independent layers:**

1. `Idempotency-Key = sha256(name|phone|date|time|party_size)[:32]`. Identical bookings
   collapse server-side; genuinely different bookings get different keys.
2. **Session booking ledger.** If the same key was already written this session, the tool
   returns the stored result without an HTTP call. Defends against the model re-issuing a
   tool call after a timeout.
3. **Pre-create search** on phone + date surfaces an existing active booking instead of
   silently creating a second one.

**Never invent availability.** `check_availability` records the verified slot in session
state. `create_reservation` and `modify_reservation` raise `ToolError` if the target slot
was not verified available during this session. Instructions are advisory; this is
enforced.

**Retry policy.** Exactly one retry on 502/503/504, connect errors, and timeouts,
honoring `retry_after_ms`. Never retry 4xx — those are semantic and return to the model as
actionable `ToolError` text so it can repair its own arguments or escalate. POST retries
are safe because the idempotency key is stable.

**Confirmation.** The model is instructed to read back name, phone, date, time, and party
size and get an explicit yes before any write. Verified by the evaluation harness's LLM
judge rather than assumed.

**Handoff.** `transfer_to_human` posts the accumulated customer fields plus a conversation
summary to `/handoff`, preserving collected information as the assessment requires.

## Tools

| Tool | Notes |
|---|---|
| `check_availability(date, time, party_size)` | Records verified slot; surfaces API alternatives verbatim |
| `create_reservation(name, phone, date, time, party_size, notes?)` | Requires verified slot; three-layer dedupe |
| `find_reservation(phone?, confirmation_code?)` | E.164 normalization; filters cancelled |
| `modify_reservation(reservation_id, date?, time?, party_size?, notes?)` | Requires verified slot when moving |
| `cancel_reservation(reservation_id)` | Idempotent |
| `transfer_to_human(reason)` | Preserves summary + collected fields |

## Testing

**Tier 1 — deterministic** (`tests/`, no LLM): runs against the live mock and proves the
hard guarantees — idempotent dedupe, retry-exactly-once against the injected 503, E.164
normalization enabling search, cancelled filtering, party-size rejection, error mapping.
Fast and reproducible.

**Tier 2 — behavioural** (`eval/`): drives T1–T7 through `session.run(user_input=...)` in
text mode against the real model, asserting tool-call sequences with `RunAssert` and
judging conversational requirements ("offered alternatives", "asked for confirmation")
with `.judge()`. Resets the mock before each case. Emits the filled evaluation table plus
p50/p95 latency.

Text mode keeps the scenario suite cheap and deterministic enough to run repeatedly; audio
behaviour (barge-in) is demonstrated in the recorded video, since interruption timing
cannot be asserted from text input.

## Known limitations (carried into the README)

- Session state is in-process; a worker restart loses an in-flight conversation.
- Only the three seeded dates are bookable, so date parsing is validated against a fixed grid.
- Handoff is simulated — it posts to `/handoff` and tells the caller, with no live queue.
- Barge-in quality depends on client-side echo cancellation; headphones recommended.
