# Architecture Questions — Answers

Answers to `parse_voice_assessment_starter/ARCHITECTURE_QUESTIONS.md`.

---

### 1. Why this voice framework, STT, LLM, TTS, and transport?

**LiveKit Agents 1.6.7**, because it owns the parts that are tedious and easy to
get wrong — WebRTC transport, turn-taking, interruption truncation, tool dispatch,
SIP — and because it ships a real test harness (`session.run()` + `RunResult`)
that turns the seven required scenarios into assertions instead of a hand-written
table.

**A cascade, served entirely through LiveKit Inference:**

| Stage | Model | Why |
|---|---|---|
| STT | `deepgram/nova-3` | Streaming with interim results, which is what makes barge-in feel immediate. $0.0048/min |
| LLM | `openai/gpt-4.1-mini` | Tool calling is the thing that must not drift. A larger model buys accuracy we don't need at latency we can't afford |
| TTS | `cartesia/sonic-3` | Streams from the first phoneme rather than synthesising a whole sentence; that dominates time-to-first-audio |

Because everything routes through LiveKit Inference, `LIVEKIT_API_KEY` is the only
credential the system needs. Swapping a stage is one line in `luma/config.py`, and
Inference can fail over between providers server-side.

**This runs on the free Build plan**, deliberately: one credential, no per-provider
billing relationship, and a reviewer with nothing but a free LiveKit account can
reproduce the whole thing. The trade is a ceiling — ~50 minutes of inference credit,
5 concurrent sessions, and **no cold-start prevention**, which is why a first call
after idle waits on a cold worker. See Q9 and Q12 for what upgrading changes.

**This project started on speech-to-speech (`gpt-realtime`) and moved off it.**
That is worth stating plainly since it's the central trade. Speech-to-speech is
~200-300 ms faster and handles disfluent corrections with prosody intact. It was
replaced because a cascade gives a **transcript checkpoint** (the entire eval suite
depends on caller utterances existing as text before the model acts) and
**per-stage latency attribution** — which is not academic: it is how the 3-second
endpointing stall in Q8 was found. A speech-to-speech model reports one opaque
number and that bug would have stayed invisible. It is also ~40% cheaper (Q12).

**LiveKit Cloud WebRTC for browser, Twilio Elastic SIP for phone.** Both terminate
at the same agent, so the transport is a configuration detail rather than a second
implementation. WebRTC avoids the ~200 ms PSTN leg and the per-minute cost.

---

### 2. How is session and reservation state stored?

`SessionState` (`luma/state.py`) lives in the worker process for the life of one
call. It holds collected customer fields, verified slots, a ledger of reservations
written this call, the reservation currently under discussion, API call records,
and a rolling transcript.

Reservation state itself is **never cached** — it lives in the API and is re-read
when needed. The only thing held locally is what the *conversation* knows.

`SessionState.reset()` runs on every ending. This is a correctness mechanism, not
housekeeping: a worker serves many calls in sequence, and a stale `verified` entry
would let the next caller book a slot nobody checked, while a stale `bookings`
entry would make a genuine booking look like a duplicate and be silently skipped.

In-process is correct at this scale and wrong above it — see Q9.

---

### 3. How do you cancel generation during barge-in?

Adaptive interruption detection (`mode: "adaptive"`), an ML detector rather than a
raw VAD threshold, so a genuine interruption is distinguished from conversational
backchannel. `backchannel_boundary: (1.0, 1.0)` suppresses "mm-hmm" near turn
boundaries, where it almost always means agreement.

The part that actually matters is what happens *after* the stop: LiveKit truncates
the assistant message in the model's context to what was **actually played**.
Without that, the model believes it finished a sentence the caller never heard, and
will confidently reference details that were never spoken aloud.
`resume_false_interruption` with a 1 s timeout distinguishes a cough from a
sentence, so background noise doesn't permanently silence the agent mid-confirmation.

**The setting that mattered most was `min_words: 2`.** The default is `0`, meaning
one stray syllable counts as an interruption. In live testing the agent stuttered
continuously — a cough, a keyboard tap, or its own voice through open speakers cut
it off mid-sentence, repeatedly. Requiring two actual transcribed words fixed it
with no cost to real barge-in.

---

### 4. How are tool arguments validated?

Three layers, cheapest first:

1. **Schema** — LiveKit generates JSON Schema from type hints, so the model cannot
   pass a string where an int belongs.
2. **Domain validation, before any network call** (`luma/domain.py`) — checked
   against the real service calendar loaded from `seed_data.json`, not the prose
   hours. A party of 9 is rejected locally because `app.py` caps at 8 via Pydantic
   and would otherwise fail with an opaque framework 422.
3. **The API's own answer**, translated into typed exceptions.

Failures return `ToolError` text written as an *instruction*, not a diagnostic:

> "7:00 PM is not a seating time on Friday, August 14. Seating times are: 5:30 PM,
> 6:00 PM… Offer the caller one of these instead."

The model repairs itself in one turn rather than retrying blindly.

---

### 5. How are duplicate writes prevented?

Three independent layers, because any one can be defeated:

1. **Content-derived idempotency key** —
   `sha256(name|phone|date|time|party_size)`. This is the whole story, because
   `app.py:47` returns the cached record *without comparing the request body*: a
   random key per attempt duplicates on retry, and a fixed key returns somebody
   else's reservation. Hashing the booking's own identity gives retry-safety and
   collision-safety simultaneously.
2. **Session ledger** — the same hash keys a dict of reservations already written
   this call. A repeat tool call returns the stored result with **no HTTP request
   at all**, which also covers the model re-issuing after a timeout.
3. **Pre-create search** — an existing active booking for that number on that date
   is surfaced so the agent asks "did you mean to change that one?" rather than
   silently creating a second.

`test_repeated_create_returns_same_reservation` and
`test_repeated_create_does_not_consume_capacity_twice` pin layers 1 and 2 against
the live API.

---

### 6. Which failures are retried?

| Class | Retried? | Why |
|---|---|---|
| 502 / 503 / 504 | Yes, once | Transient by definition. Honours `retry_after_ms` |
| Connection error / timeout | Yes, once | The request may never have arrived |
| 409 `SLOT_UNAVAILABLE` | No | A fact about the world. Return alternatives instead |
| 422 (any) | No | The arguments are wrong; repeating changes nothing |
| 404 | No | It does not exist |

The budget is **1**, not 3. A caller is waiting in real time; a second failure
should become a human handoff, not a third attempt. Writes are safe to retry
because the idempotency key is stable.

Critically, a spent budget surfaces to the model as *"do not tell the caller it is
booked."* The failure mode to avoid is not the outage — it is the agent cheerfully
confirming a reservation that does not exist.

---

### 7. How is context preserved during handoff?

`transfer_to_human` posts to `/handoff` with `SessionState.summary()`: name, phone,
date, time, party size, notes, any confirmation codes created during the call, the
reservation under discussion, and the last eight conversation turns.

Two deliberate details:

- If the handoff POST itself fails, the caller is **still** transferred — the
  failure is logged and the state marked `unlogged`. Losing the audit trail beats
  trapping a caller.
- `handoff_id` makes it idempotent; a second call reassures rather than filing a
  duplicate ticket.

---

### 8. Which production metrics and logs matter?

Written per session as JSONL by `luma/observability.py`.

**End-of-speech → first audio, p50 and p95.** The number callers actually feel. In
a cascade it isn't measured directly — it's assembled:

```
end_of_utterance_delay + llm_ttft + tts_ttfb
```

Keeping the three stages separately is what makes a regression attributable, and
it earned its keep immediately. Measured on live calls:

| Stage | p50 |
|---|---:|
| End-of-utterance decision | **3001 ms** |
| LLM time-to-first-token | 1790 ms |
| TTS time-to-first-byte | 360 ms |

3001 ms is the `max_delay` ceiling, hit on **every single turn** across two
independent calls — and the logs contained no `eot_inference_metrics`, so the turn
detector was producing no signal and dynamic endpointing was defaulting to the
ceiling. Three of every five seconds of reply latency was dead waiting. A single
aggregate latency number would have shown "5 seconds, too slow" with no route to
the cause.

Also tracked:

- **Tool-call accuracy** — which calls errored, and which arguments were rejected.
  Rising argument rejections mean the prompt has drifted from the API.
- **API latency and retry rate**, per endpoint. A rising retry rate is the earliest
  warning of upstream trouble.
- **Duplicate-write rate.** Should be zero; anything else is a correctness bug.
- **Task success and handoff rate, with reasons.** Handoff reasons are the product
  backlog — a spike in "date not available" means the calendar, not the agent, is
  the problem.
- **Interruption rate.** A high rate usually means the agent is too verbose.

Transcripts and per-turn timings are logged for replay. In production these are PII
and need Q11's treatment.

---

### 9. How would the system change at 10, 100, and 1,000 concurrent calls?

**10.** Unchanged. One worker, I/O-bound. Add a health check and a second replica
so deploying is not an outage.

**100.** Horizontal workers; LiveKit Cloud already dispatches rooms across them.
Session state moves to Redis keyed by room so a crashed worker's call resumes
instead of dropping. Connection pooling and a circuit breaker on the reservation
API. At this concurrency `app.py`'s non-atomic `capacity[date][time] -= n` is a
genuine lost-update race.

**1,000.** The reservation API is the bottleneck, not the agents. It needs real
transactions with row-level locking on capacity, read replicas for availability
checks, and persisted idempotency keys. Agents autoscale on active-session count;
regional worker pools shorten the media path. TTS dominates the bill at this
volume (Q12), so that is where cost engineering goes — a cheaper voice model and
shorter agent turns, not smaller LLMs.

**The plan tier is part of the answer, not a footnote.** This build runs on the free
Build plan, and several things that read as engineering limits are actually plan
settings:

| Need | Build (free) | Ship $50 | Scale $500 |
|---|---|---|---|
| Concurrent agent sessions | **5** | 20 | up to 600 |
| Cold-start prevention | **No** | Yes | Yes |
| Region pinning | No | No | **Yes** |
| Inference discounts | No | No | ~20% |
| Metrics export API | No | No | Yes |

So the honest progression is: **10 calls** needs Ship, mostly for cold-start
prevention — a caller should never wait on a worker waking up. **100** needs Scale
for the concurrency headroom and, more importantly, **region pinning**: this
project's worker registers in *India West*, and placing agents near callers is a
round-trip reduction nothing in the pipeline can substitute for. **1,000** is an
Enterprise conversation rather than a config change.

Worth separating clearly: upgrading does **not** make the models faster — per-minute
model rates are identical on Build and Ship. What it buys is warm workers, closer
placement, headroom, and a metrics export API that turns the JSONL logs here into a
real dashboard.

---

### 10. What would you improve in the supplied API?

1. **Make phone matching canonical.** Store and compare E.164. Today `phone()`
   keeps `+`, so `3105550147` and `+13105550147` are different customers. This is
   the single most likely cause of a "the agent can't find my booking" bug, and it
   is invisible until you test it.
2. **Compare the body on idempotency-key reuse.** Returning a cached reservation
   for a *different* payload is a silent correctness failure; it should be a 409.
3. **Filter cancelled rows from search**, or accept a `status` parameter.
   Returning them by default invites acting on a dead booking.
4. **Add a list endpoint.** With only search-by-key, verifying "exactly one
   reservation exists" means probing known phone numbers — awkward for tests, and
   the eval harness has to do exactly that.
5. **Allow `name`/`phone` in PATCH.** A misheard name currently cannot be fixed
   without cancel-and-rebook, which loses the slot.
6. **Make capacity mutation atomic.** `-=` after a check is a lost-update race.
7. **Persist state.** Everything is in process memory, so a restart loses every
   booking — which also constrains how it can be deployed (single pinned instance).
8. **Reconcile hours with reality.** The API advertises 17:00–22:00 but only
   accepts 17:30–20:00; an agent trusting the metadata gets 422s.
9. **Authenticate** — especially `/admin/reset`, which any caller can hit.
10. Replace deprecated `datetime.utcnow()` with `datetime.now(timezone.utc)`.

---

### 11. How would you protect PII, recordings, transcripts, and secrets?

**Current state, stated honestly:** `agent/logs/*.jsonl` contains full transcripts
including caller names and phone numbers, in plaintext, with no retention limit.
They are gitignored and excluded from the container image, so nothing leaves the
machine — but this is the largest gap between this build and something
production-ready.

**What production needs:**

- **Secrets** — environment only, never in the repo. In production, a managed
  secret store with short-lived credentials and scheduled rotation. LiveKit Cloud
  injects `LIVEKIT_*` at runtime, so those never enter the image at all.
- **In flight** — WebRTC media is DTLS-SRTP encrypted; API calls are TLS. LiveKit
  tokens are short-lived, room-scoped JWTs (15 minutes here).
- **At rest** — transcripts and recordings encrypted, retention measured in days.
  Logs should carry a hashed customer id and redact the number itself, keeping at
  most the last four digits.
- **Consent** — recording disclosure at the start of the call, genuinely refusable.
- **Access** — recordings behind audited, role-scoped access. In the EU this is
  GDPR data with deletion rights, which means the retention job has to actually
  work, not merely exist.
- **Model providers** — LiveKit Inference implements zero data retention by
  default, which is a real advantage of routing through it rather than holding
  direct provider accounts. Krisp's models run locally, so no audio is sent to
  Krisp.

---

### 12. Estimate cost per five-minute call.

From LiveKit's published per-model rates on the **Build** plan, using their
calculator assumptions (3,000 input + 175 output LLM tokens/min, 600 TTS
characters/min).

| Component | Per min | 5-min call |
|---|---:|---:|
| TTS — Cartesia Sonic-3 ($50/1M chars) | $0.0300 | $0.150 |
| Agent session | $0.0100 | $0.050 |
| STT — Deepgram Nova-3 | $0.0048 | $0.024 |
| LLM — GPT-4.1 mini | $0.0015 | $0.007 |
| Krisp voice isolation | $0.0012 | $0.006 |
| WebRTC connection + data | $0.0010 | $0.005 |
| **Browser call** | **$0.049/min** | **≈ $0.24** |
| Phone instead (LiveKit SIP $0.004 + Twilio ~$0.008) | +$0.011 | **≈ $0.30** |

Sanity check: a restaurant taking 200 five-minute calls a month spends about **$48**
on the web path, **$60** by phone.

**TTS is 61% of the cost — six times the LLM.** That inverts the usual intuition
and it is the only lever worth pulling. Deepgram Aura-2 at $30/1M chars would save
~$0.06 per call at some voice-quality cost; Inworld Mini at $15/1M would save
~$0.09. Shorter agent turns cut the bill *and* improve the experience, which is
why the prompt caps replies at one or two sentences — as much a cost decision as a
conversational one.

For comparison, `gpt-realtime` is $0.0676/min for the model alone, putting the same
call near **$0.39**. So the cascade is roughly 40% cheaper here as well as more
debuggable — the latency premium is the only thing it costs.

**What is actually being spent today: nothing.** The free Build plan bundles $2.50
of inference credit — about 50 minutes of conversation at the rates above — plus
1,000 agent-session minutes and one phone number. That covers development, repeated
runs of the scenario suite, and a demo recording. The figures in the table are what
it *would* cost past that allowance, which is the number that matters for a
restaurant actually running this.

On Scale, the two largest line items are discounted about 20% (Nova-3 $0.0048 →
$0.0042/min, Sonic-3 $50 → $37.50/1M chars), taking a browser call to roughly
**$0.20**. Worth noting the shape of that: the discount is smaller than what a
cheaper TTS voice would save, so model choice beats plan tier as a cost lever.

Prices move; re-check against current rate cards before quoting these.
