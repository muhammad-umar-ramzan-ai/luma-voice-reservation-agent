# Luma Bistro — Real-Time Voice Reservation Agent

A voice agent that takes, changes, and cancels restaurant reservations over a live
audio call, reachable from a browser or a phone number, built against the supplied
Luma Bistro mock reservation API.

The client's starter package is committed **unmodified** as the first commit
(`10b9918`), so `git diff 10b9918..HEAD -- parse_voice_assessment_starter/` is
empty and every line we added is visible in the diff.

| | |
|---|---|
| **Framework** | LiveKit Agents 1.6.7 (Python) |
| **Pipeline** | Streaming STT → LLM → TTS, all via **LiveKit Inference** |
| **Models** | Deepgram Nova-3 · OpenAI GPT-4.1 mini · Cartesia Sonic-3 |
| **Transport** | LiveKit Cloud WebRTC (browser) + Twilio SIP trunk (phone) |
| **Credentials needed** | **LiveKit only** — no per-provider API keys |

---

## Layout

```
parse_voice_assessment_starter/   the client's package, byte-identical
  app.py  seed_data.json  standard_test_cases.json  ...

agent/                    the deployable unit
  luma/
    config.py             env, model ids, path resolution
    domain.py             service calendar, normalization, idempotency key
    reservation_client.py the only module that speaks HTTP
    state.py              per-call state and its teardown
    prompt.py             system prompt
    tools.py              the agent and its six function tools
    telephony.py          transport-aware noise cancellation
    observability.py      JSONL session log and latency roll-up
  main.py                 worker entrypoint
  Dockerfile              built by LiveKit Cloud on deploy

web/     server.py  index.html      browser test client + token endpoint
tests/   36 deterministic tests, no LLM
eval/    run_eval.py — the 7 standard scenarios
infra/   setup_sip.py  deploy_api.sh  stage_build.sh
```

---

## Setup

Requires Python 3.11+ and a LiveKit Cloud project (the free **Build** plan is enough).

```bash
python -m venv .venv && .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -r agent/requirements.txt -r parse_voice_assessment_starter/requirements.txt
cp .env.example .env                                # then fill in the three LIVEKIT_* values
```

Three processes, three terminals:

```bash
# 1. the client's mock reservation API
cd parse_voice_assessment_starter && uvicorn app:app --port 8000

# 2. the agent worker
cd agent && python main.py start

# 3. the browser client            → http://localhost:3100
cd web && python server.py
```

`cd agent && python main.py console` talks to it from the terminal with no browser
at all, which is the fastest way to sanity-check a change.

> **Note:** the command is `start`, not `dev`. In-process auto-reload was removed
> from the Python CLI in 1.6.x; `dev` now exits with a message pointing at
> `lk agent dev`.

### Tests

```bash
pytest -q                                     # 36 tests, no LLM, ~12s
python eval/run_eval.py --out EVALUATION_RESULTS.md   # the 7 standard scenarios
python eval/run_eval.py --only T2 T6 -v       # one or two scenarios, printing each turn
```

Both need the mock API running. `eval/` additionally needs LiveKit credentials,
since it drives the real model.

---

## Architecture

```
browser mic ──WebRTC──┐
                      ├──> LiveKit Cloud ──> agent worker (main.py)
phone ──Twilio SIP────┘                        │
                                    LiveKit Inference
                                 (Nova-3 · GPT-4.1 mini · Sonic-3)
                                               │
                                     reservation_client.py
                                               │
                                     mock API (app.py)
```

### Why a cascade rather than speech-to-speech

Speech-to-speech (`gpt-realtime`) is ~200-300 ms faster and was the first thing
built here. It was replaced, for three reasons that matter more than that margin:

1. **A transcript checkpoint.** Every caller utterance exists as text *before* the
   model acts on it, so it can be logged, evaluated, and asserted against. The
   entire `eval/` suite depends on this.
2. **Per-stage latency.** STT, LLM, and TTS each report their own timing. This is
   not a nice-to-have — it is how the endpointing bug below was found. A
   speech-to-speech model reports one opaque number and the bug would have been
   invisible.
3. **One credential.** Every model is served through LiveKit Inference, so the
   whole system runs on `LIVEKIT_API_KEY` alone.

Swapping any stage is a one-line change in `agent/luma/config.py`.

### The three rails

Prompts are advisory. These are enforced in `agent/luma/tools.py`.

**Availability rail.** `create_reservation` and `modify_reservation` refuse to
write unless `check_availability` verified that exact slot during this session:

```python
capacity = state.verified.get((date, time))
if capacity is None:
    raise ToolError("Availability for … has not been checked yet. Call check_availability first…")
```

The model cannot invent a free table. This is the failure mode scenario T2 exists
to catch.

**Duplicate rail.** Three independent layers:

1. `Idempotency-Key = sha256(name|phone|date|time|party_size)`. This matters more
   than it looks: `app.py:47` returns the cached reservation *without comparing the
   request body*, so a random key duplicates on every retry and a constant key
   returns somebody else's booking. Hashing the content gives both properties at once.
2. A per-session ledger keyed by the same hash short-circuits a repeated write
   before any HTTP call happens.
3. A pre-create search surfaces an existing same-day booking for that number
   instead of silently adding a second.

**Argument rail.** Every argument is normalized and validated against the real
service calendar before a round trip, and failures come back as `ToolError` text
naming the valid options, so the model repairs itself in one turn:

> "7:00 PM is not a seating time on Friday, August 14. Seating times are: 5:30 PM,
> 6:00 PM… Offer the caller one of these instead."

Tool errors are written as **instructions to the model**, not diagnostics for a
log. For transient failures the message explicitly forbids claiming success — the
dangerous outcome is not the outage, it is confirming a reservation that was never
created.

### Retry policy

| Class | Retried? | Why |
|---|---|---|
| 502 / 503 / 504 | Yes, **once** | Transient. Honours `retry_after_ms` |
| Connect error / timeout | Yes, once | The request may never have arrived |
| 409 / 422 / 404 | **Never** | The server is stating a fact; a repeat returns the same answer |

The budget is **1**, not the conventional 3, because a caller is waiting in real
time — a second failure should become a human handoff, not a third attempt. Writes
are safe to retry because the idempotency key is stable.

### Turn-taking and barge-in

- **`inference.TurnDetector()`** predicts end-of-turn from the *meaning* of what
  was said as well as its acoustics. A caller reciting "three one zero… five five
  five…" pauses constantly; a silence-only endpointer cuts them off mid-number.
- **Adaptive interruption** (`mode: "adaptive"`) is an ML detector rather than a
  raw VAD threshold, with `backchannel_boundary` so "mm-hmm" during a read-back
  doesn't stop the agent.
- **`min_words: 2`.** The default is `0`, which means a single stray syllable — a
  cough, a keyboard tap, a fragment of the agent's own voice through open
  speakers — registers as an interruption. In testing this made the agent stutter
  continuously. Requiring two transcribed words fixed it without harming genuine
  barge-in.
- **Krisp background *voice* cancellation** — `BVCTelephony` on the SIP leg,
  `BVC` in the browser. Competing *speakers*, not hiss, are what cause false
  barge-in on a restaurant line.

Silero remains the underlying VAD; it is still LiveKit's only VAD model, and the
turn detector reasons on top of it.

### End-of-call cleanup

`SessionState.reset()` runs on every ending — hangup, room close, or error. A
worker serves many calls in sequence, so leftovers are correctness bugs rather
than untidiness: a stale `verified` entry would let the *next* caller book a slot
nobody checked, and a stale `bookings` entry would make a genuine booking look
like a duplicate and be silently skipped. It is also where the caller's name and
phone number stop being held in memory.

---

## Telephony

`infra/setup_sip.py` configures both sides as code, idempotently, and is dry-run
by default because it mutates two external accounts:

```bash
python infra/setup_sip.py            # report current state, change nothing
python infra/setup_sip.py --apply    # create what's missing
```

```
caller → Twilio PSTN → Twilio Elastic SIP Trunk (Origination)
       → sip:<project>.sip.livekit.cloud;transport=tcp
       → LiveKit inbound trunk (matches the dialled number)
       → dispatch rule (one room per caller)
       → agent worker answers
```

Only Twilio **Origination** is configured — that is the direction which sends
calls *to* our SIP infrastructure. Termination is the reverse (LiveKit placing
outbound calls) and is not needed to receive calls.

The dispatch rule is `individual`, giving one room per caller; a shared room would
put two callers into the same conversation with one agent.

Inbound works with a **locally running** worker, because the worker dials *out* to
LiveKit Cloud — no port forwarding, no public IP.

---

## What the mock API taught us

Reading `app.py` closely shaped this design more than any framework choice. Each
of these silently breaks a naive agent:

| Behaviour | Consequence |
|---|---|
| `phone()` (`app.py:20`) keeps digits **and `+`**, then compares byte-for-byte. Seed data stores `+13105550147` | A caller saying "310-555-0147" normalizes to `3105550147` and **matches nothing**. Lookup looks like an agent failure but is a format mismatch. Every number is forced to E.164 |
| `slot()` (`app.py:21`) accepts only the seeded dates and six times, though hours advertise 17:00–22:00 | An agent trusting the prose books 21:00 and gets a 422. The prompt carries the *real* grid, generated from `seed_data.json` |
| Idempotency cache never compares the body (`app.py:47`) | Key choice is the entire duplicate story — see above |
| `/reservations/search` never filters by status (`app.py:56`) | Returns cancelled rows; acting on one produces a confusing 409 later. Filtered client-side |
| `Update` has no `name`/`phone` field (`app.py:29`) | Changing the name on a booking is impossible → routed to handoff |
| `party_size` capped at 8 by Pydantic on both endpoints | A party of 9 fails with a framework 422 before any handler runs → caught locally, routed to handoff |
| The injected 503 is one-shot, date-specific, and fires *after* slot validation (`app.py:40`) | Retry budget must be exactly 1 |

`tests/test_reservation_client.py::test_unnormalized_phone_would_have_missed_it`
pins the first one against the live API by bypassing our own client, so the
reasoning is checked rather than asserted.

---

## Results

See [`EVALUATION_RESULTS.md`](EVALUATION_RESULTS.md).

**Two independent tiers:**

- **`tests/`** — 36 tests, no LLM, ~12 s. Pins the guarantees the agent depends on
  but cannot demonstrate reliably through conversation: idempotent dedupe,
  retry-exactly-once against the injected 503, E.164 normalization, cancelled
  filtering, error mapping.
- **`eval/run_eval.py`** — the seven standard scenarios end to end. Each resets the
  mock, drives a real session, then inspects the reservation store. A scenario
  passes only if the tool calls *and* the resulting records are both correct, so a
  confidently-worded reply that booked nothing still fails.

**Scenario results: 7/7 passing.**

**Honest caveat on reliability.** T4 (modify) failed once and passed twice on
byte-identical input during development. That is LLM non-determinism in tool
calling, not a code defect — but "reliable tool calling" is a scored criterion and
a single clean run would overstate it. Two prompt defects found by running the
suite have since been fixed:

- It treated *"No notes."* as consent after asking "shall I book it?" — an answer
  to a different question read as agreement.
- Given *"Change reservation LUMA-4821"* it asked for a phone number it did not
  need, which shifted every later turn so T4 never reached the write. Fixed in the
  **tool docstring**, which the model reads at call time; the system prompt alone
  was not winning.

### Latency

Measured from live browser calls, assembled from real per-stage metrics
(`eou + llm_ttft + tts_ttfb`):

| Stage | p50 |
|---|---:|
| End-of-utterance decision | **3001 ms** ← the bug |
| STT transcription | 660 ms |
| LLM time-to-first-token | 1790 ms |
| TTS time-to-first-byte | 360 ms |
| **End of speech → first audio** | **~4900 ms** |

**End-of-utterance sat at exactly 3001 ms across two independent calls** — the
`max_delay` ceiling, hit on every single turn. The logs contained no
`eot_inference_metrics` at all, meaning the turn detector was not producing a
signal, so dynamic endpointing settled on the ceiling by default. Three of every
five seconds of reply latency was pure waiting.

Fixed by switching to fixed 0.5 s endpointing and lowering the ceiling to 2.0 s.
**These numbers have not yet been re-measured after that fix** and are quoted here
as the pre-fix baseline rather than as the system's current performance. Per-stage
attribution is what made a one-line fix findable at all.

API latency against the local mock is p50 ~5 ms, p95 ~320 ms.

---

## Known limitations

- **The mock API is stateful in memory.** `capacity` and `reservations` are plain
  Python dicts, so every booking is lost when the process restarts. This bounds
  how it can be deployed — see below.
- **Session state is in-process.** A worker restart loses an in-flight conversation.
- **Session logs contain plaintext PII.** `agent/logs/*.jsonl` holds full
  transcripts including caller names and phone numbers, unencrypted, with no
  retention limit. Gitignored, so nothing reaches the repository, but this would
  need the treatment in `ARCHITECTURE_ANSWERS.md` Q11 before production.
- **Only three dates are bookable**, so date handling validates against a fixed
  grid rather than a real calendar. That is what the API accepts.
- **Handoff is simulated** — it posts to `/handoff` with the summary and collected
  fields, then tells the caller. There is no live queue to join.
- **Barge-in quality depends on client-side echo cancellation.** Headphones give a
  noticeably better result than laptop speakers.
- **`eval/` measures text-turn latency**, not end-of-speech to first audio. They
  are different numbers and are reported separately.
- **No authentication anywhere**, because the mock API has none — including
  `/admin/reset`.
- **Latency figures above predate the endpointing fix** and need re-measuring.
- **Free-tier limits apply.** Running on LiveKit's Build plan means ~50 minutes of
  inference credit, 5 concurrent sessions, 100 minutes of Krisp voice isolation,
  and **no cold-start prevention** — so the first call after an idle period waits a
  few seconds on a cold worker before greeting. See "Running on the free tier"
  above for what a paid plan changes and what it doesn't.

---

## Deployment

Not yet deployed; the scripts are written and committed.

```bash
./infra/deploy_api.sh PROJECT_ID              # mock API → Cloud Run
./infra/stage_build.sh                        # copy seed_data.json into agent/
cd agent && lk agent create --secrets LUMA_API_BASE_URL=<cloud-run-url>
```

**`deploy_api.sh` pins Cloud Run to `--min-instances=1 --max-instances=1`.** That
is not a cost decision. Because the API holds state in process memory,
scale-to-zero would discard every booking, and two instances would serve divergent
state — consecutive availability checks inside a single conversation could
contradict each other.

The agent goes to **LiveKit Cloud Agents** rather than GCP: it needs worker
registration, and LiveKit already handles dispatch, autoscaling, and log
collection. `Cloud Run`/`Lambda` are wrong for the agent specifically — a worker
holds a long-lived WebSocket and serverless request models fight that.

---

## Scaling

**10 concurrent calls.** Unchanged. One worker, I/O-bound. Add a health check and
a second replica so a deploy is not an outage.

**100.** Horizontal workers; LiveKit Cloud already dispatches rooms across them.
Session state moves to Redis keyed by room so a crashed worker's call resumes
rather than drops. Connection pooling and a circuit breaker on the reservation
API. At this concurrency `app.py`'s non-atomic `capacity[date][time] -= n` is a
genuine lost-update race.

**1,000.** The reservation API is the bottleneck, not the agents. It needs real
transactions with row-level locking on capacity, read replicas for availability
checks, and persisted idempotency keys. Agents autoscale on active-session count;
regional worker pools shorten the media path. TTS now dominates the bill (see
below), so that is where the cost engineering goes.

---

## Cost per five-minute call

Computed from LiveKit's published per-model rates on the **Build** plan, using
their calculator assumptions (3,000 input + 175 output LLM tokens/min, 600 TTS
characters/min).

| Component | Per min | 5-min call |
|---|---:|---:|
| TTS — Cartesia Sonic-3 ($50/1M chars) | $0.0300 | $0.150 |
| Agent session | $0.0100 | $0.050 |
| STT — Deepgram Nova-3 | $0.0048 | $0.024 |
| LLM — GPT-4.1 mini | $0.0015 | $0.007 |
| Krisp voice isolation | $0.0012 | $0.006 |
| WebRTC connection + transfer | $0.0010 | $0.005 |
| **Browser call total** | **$0.049** | **≈ $0.24** |
| Phone instead of browser (LiveKit SIP $0.004 + Twilio ~$0.008) | +$0.011 | **≈ $0.30** |

**TTS is 61% of the browser-call cost** — six times the LLM. That is the only lever
worth pulling: Deepgram Aura-2 at $30/1M would cut ~$0.06 per call, and shorter
agent turns cut the bill *and* improve the experience, which is why the prompt caps
replies at one or two sentences. It is a cost decision as much as a conversational one.

For comparison, `gpt-realtime` is $0.0676/min for the model alone, so the same call
lands near **$0.39** — the cascade is both cheaper and more debuggable here.

Prices move; re-check against current rate cards before quoting these to anyone.

---

## Running on the free tier

This build runs entirely on LiveKit's **Build** plan — $0/month, no card. That is a
deliberate choice for an assessment: routing every model through LiveKit Inference
means one credential and no per-provider billing relationship, so the whole system
is reproducible by a reviewer who has nothing but a free LiveKit account.

It also sets a ceiling that is worth being explicit about, because some of what you
would see in production is a plan limit rather than a design limit.

**What the free tier gives us:**

| | Build (free) |
|---|---|
| Agent session minutes | 1,000 |
| LiveKit Inference credits | $2.50 (~50 min of conversation) |
| Concurrent agent sessions | 5 |
| Krisp voice isolation (BVC) | 100 minutes |
| Telephony | 1 number, 50 inbound minutes |
| WebRTC participant minutes | 5,000 |

The binding constraint is **~50 minutes of inference credit**. Enough to develop
against, run the scenario suite repeatedly, and record a demo — not enough for
sustained use.

**What a paid plan would actually change.** Being specific matters here, because
"pay more, get faster" is not quite true — the models themselves cost the same:

- **Cold-start prevention** (Ship, $50/mo) — the single most visible improvement.
  On Build there is none, which is exactly why the first call after an idle period
  takes a few seconds before the agent greets you. That delay is a cold worker, not
  the pipeline, and it disappears on Ship. Worth knowing before reading anything
  into a slow first turn.
- **Region pinning** (Scale, $500/mo) — this project's worker registers in
  *India West*. Every media packet from a caller elsewhere crosses that distance.
  Pinning agents to regions near callers is a real round-trip reduction that no
  amount of model tuning substitutes for.
- **Inference discounts** (Scale) — Nova-3 $0.0048 → $0.0042/min, Sonic-3 $50 →
  $37.50/1M chars. Roughly a 20% cut on the two largest line items.
- **Concurrency** — 5 → 20 → up to 600 concurrent sessions. A capacity limit, not
  a latency one, but it is what makes the Q9 scaling story executable rather than
  theoretical.
- **Custom voices** (Ship) and **metrics export APIs** (Scale) — the latter is what
  turns the JSONL logs here into a real dashboard.

So the honest summary: the *architecture* is production-shaped, and the remaining
latency headroom is roughly one part cold-start (a plan setting), one part region
placement (a plan setting), and one part the endpointing re-measurement still
outstanding below. None of it requires rewriting the pipeline.

---

## AI assistance disclosure

Claude (Anthropic) was used as a coding assistant throughout: exploring the
LiveKit Agents 1.6.7 API surface, drafting the modules, writing the tests and this
documentation, and configuring the SIP trunks.

Every decision recorded here was reviewed and is explainable in detail — the
cascade-over-speech-to-speech trade, the three rails, the retry budget of one, the
content-derived idempotency key, the `min_words` fix, and the endpointing
diagnosis. The seven mock-API behaviours in the table above were found by reading
`app.py`, and each is pinned by a test rather than taken on trust. Where a
measurement is stale or a scenario is flaky, this README says so.
