# Luma Bistro — Real-Time Voice Reservation Agent

A voice agent that takes, changes, and cancels restaurant reservations over a live
audio call, built against the supplied Luma Bistro mock API.

Everything runs from the client's original starter folder,
[`parse_voice_assessment_starter/`](parse_voice_assessment_starter/). The starter's
own files are committed unmodified as the first commit, so `git diff` shows exactly
what was added.

| | |
|---|---|
| **Framework** | LiveKit Agents 1.6.7 (Python) |
| **Speech + reasoning** | OpenAI `gpt-realtime` (speech-to-speech) |
| **Transport** | LiveKit Cloud (WebRTC) |
| **Added files** | `agent.py`, `reservation_client.py`, `evaluate.py`, `test_reservation_client.py`, `requirements-agent.txt` |

---

## Setup

Requires Python 3.11+ and a LiveKit Cloud project (free tier is enough).

```bash
cd parse_voice_assessment_starter
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-agent.txt
```

Create `.env` in the repository root:

```ini
LIVEKIT_URL=wss://<your-project>.livekit.cloud
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...
OPENAI_API_KEY=...
```

Start the mock API, then the agent:

```bash
uvicorn app:app --port 8000     # terminal 1
python agent.py console         # terminal 2 — talk using your own mic
```

`console` mode needs nothing but a microphone. For the browser experience, run
`python agent.py dev` and open the
[LiveKit Agents Playground](https://agents-playground.livekit.io), selecting the
same LiveKit project. No custom web client is needed, which keeps the moving
parts down.

### Tests

```bash
pytest test_reservation_client.py --asyncio-mode=auto -v   # 36 tests, no LLM, ~12s
python evaluate.py --out ../EVALUATION_RESULTS.md          # the 7 standard scenarios
```

---

## Architecture

```
Browser mic ──WebRTC──> LiveKit Cloud ──> agent.py (worker)
                                            │
                                    OpenAI gpt-realtime
                                    (speech in, speech out,
                                     tool calls in the middle)
                                            │
                                     reservation_client.py
                                            │
                                    Luma Bistro API (app.py)
```

Three modules, each with one job:

- **`reservation_client.py`** — the only code that speaks HTTP. Owns argument
  normalization, retry policy, idempotency, and error translation. Returns typed
  exceptions.
- **`agent.py`** — the six tools, the session state, the prompt, and the worker
  entrypoint. Deals only in domain objects.
- **`evaluate.py`** — drives the seven standard scenarios and writes the results
  table.

### Why speech-to-speech rather than a cascade

A cascading pipeline (Deepgram → GPT → Cartesia) gives you a transcript checkpoint
and per-stage latency numbers. `gpt-realtime` gives up both, and buys two things
that matter more for a restaurant phone line:

1. **Latency.** One round trip instead of three serial hops — roughly 300–600 ms
   from end of speech to first audio, against 700–900 ms for a well-tuned cascade.
2. **Disfluent corrections.** "Two people — no wait, four" arrives as *speech*.
   A cascade flattens the prosody that marks the self-correction, and the LLM sees
   a sentence that has to be re-parsed.

The cost is real and worth stating plainly: there is no transcript to inspect
before the model acts, so a text-level guardrail has nowhere to sit. The response
is to enforce correctness where it can still be enforced — the tool layer.

### The three rails

Prompts are advisory. These are not.

**Availability rail.** `create_reservation` and `modify_reservation` refuse to
write unless `check_availability` verified that exact slot during this session:

```python
capacity = state.verified.get((date, time))
if capacity is None:
    raise ToolError("Availability for … has not been checked yet. Call check_availability first…")
```

The model physically cannot invent a free table. This is the failure mode
scenario T2 exists to catch.

**Duplicate rail.** Three independent layers:

1. The `Idempotency-Key` is `sha256(name|phone|date|time|party_size)`. This matters
   more than it looks — the mock caches by key *without comparing the request
   body*, so a random key duplicates on every retry and a constant key returns
   somebody else's reservation. Hashing the content gives both properties at once.
2. A per-session ledger keyed by the same hash short-circuits a repeated write
   before any HTTP call happens.
3. A pre-create search surfaces an existing same-day booking for that number
   instead of silently adding a second.

**Argument rail.** Every argument is normalized and validated against the real
service calendar before a round trip, and failures come back as `ToolError` text
that names the valid options, so the model repairs itself instead of retrying
blindly.

### Retry policy

Retried: 502/503/504, connection errors, timeouts — budget of **1**, honouring
`retry_after_ms`. Never retried: any 4xx. A 409 or 422 is the server stating a
fact about the world; repeating it returns the same answer and spends the
caller's patience. Writes are safe to retry because the idempotency key is stable.

The budget is 1 rather than the conventional 3 because a caller is waiting in real
time — a second failure should become a human handoff, not a third attempt.

### Barge-in

Semantic VAD with `interrupt_response`, so the model stops generating on the
caller's first word rather than at the next silence boundary. LiveKit then
truncates the spoken message in the model's context to what was *actually heard*,
which is the part that matters: without it the model believes it said a whole
sentence the caller never received, and confirms details that were never spoken.
`resume_false_interruption` lets it pick back up if a cough — rather than a
sentence — caused the stop.

---

## What the mock API taught us

Reading `app.py` closely changed the design more than any framework decision.
Each of these silently breaks a naive agent:

| Behaviour | Consequence |
|---|---|
| `phone()` (`app.py:20`) keeps digits **and `+`**, then compares byte-for-byte. Seed data stores `+13105550147` | A caller saying "310-555-0147" normalizes to `3105550147` and **matches nothing**. Lookup appears to be an agent failure but is a format mismatch. Every number is forced to E.164 |
| `slot()` (`app.py:21`) accepts only the seeded dates and six times, though hours advertise 17:00–22:00 | An agent trusting the prose books 21:00 and gets a 422. The prompt carries the *real* grid, generated from `seed_data.json` |
| Idempotency cache never compares the body (`app.py:47`) | Key choice is the entire duplicate story — see above |
| `/reservations/search` never filters by status (`app.py:56`) | Returns cancelled rows; acting on one produces a confusing 409 later. Filtered client-side |
| `Update` has no `name`/`phone` field (`app.py:29`) | Changing the name on a booking is impossible → routed to handoff |
| `party_size` capped at 8 by Pydantic on both endpoints | A party of 9 fails with a framework 422 before any handler runs → caught locally, routed to handoff |
| The injected 503 is one-shot, date-specific, and fires *after* slot validation (`app.py:40`) | Retry budget must be exactly 1 |

`test_reservation_client.py::test_unnormalized_phone_would_have_missed_it` pins
the first one against the live API, so the reasoning is checked rather than
asserted.

---

## Results

See [`EVALUATION_RESULTS.md`](EVALUATION_RESULTS.md), regenerated by
`python evaluate.py --out ../EVALUATION_RESULTS.md`.

Two independent tiers:

- **`test_reservation_client.py`** — 36 tests, no LLM, ~12 s. Pins the guarantees
  the agent depends on but cannot demonstrate reliably through conversation:
  idempotent dedupe, retry-exactly-once against the injected 503, E.164
  normalization, cancelled filtering, error mapping.
- **`evaluate.py`** — the seven standard scenarios end to end. Each resets the
  mock, drives a real session, then inspects the reservation store. A scenario
  passes only if the tool calls *and* the resulting records are both correct, so a
  confidently-worded reply that booked nothing still fails.

---

## Known limitations

- **Session state is in-process.** A worker restart loses an in-flight conversation.
  Fine for one worker; see scaling below.
- **Only the three seeded dates are bookable.** Date handling validates against a
  fixed grid rather than a real calendar, because that is what the API accepts.
- **Handoff is simulated.** It posts to `/handoff` with the summary and collected
  fields, then tells the caller. There is no live queue to join.
- **Barge-in quality depends on client-side echo cancellation.** Headphones give a
  noticeably better result than laptop speakers.
- **`evaluate.py` measures text-turn latency**, not end-of-speech to first audio.
  The two are different numbers and are reported separately.
- **No authentication anywhere**, because the mock API has none — including
  `/admin/reset`.

---

## Scaling

**10 concurrent calls.** One worker process handles this comfortably; the agent is
I/O-bound. Add a health check and run two replicas so a deploy is not an outage.

**100.** Horizontal workers behind LiveKit Cloud's dispatcher, which already
handles room assignment. Move session state to Redis keyed by room, so a crashed
worker's call can be resumed rather than dropped. Pool the reservation API
connections and add a circuit breaker — at this volume the mock's non-atomic
capacity mutation becomes a genuine race.

**1,000.** The reservation API is now the constraint, not the agents. It needs real
transactions with row-level locking on capacity, read replicas for availability
checks, and idempotency keys persisted rather than held in a dict. Agent workers
autoscale on active-session count. Regional worker pools cut the media path.
Model spend dominates the bill, so route simple lookups to a cheaper model and
reserve `gpt-realtime` for live conversation.

---

## AI assistance disclosure

Claude (Anthropic) was used as a coding assistant throughout: exploring the
LiveKit Agents 1.6.7 API surface, drafting the modules, and writing tests and
documentation. Every design decision recorded here — the speech-to-speech
tradeoff, the three rails, the retry budget of one, the content-derived
idempotency key — was reviewed and is explainable in detail. The seven mock API
behaviours in the table above were found by reading `app.py`, and each is pinned
by a test rather than taken on trust.
