# Architecture Questions — Answers

Answers to `parse_voice_assessment_starter/ARCHITECTURE_QUESTIONS.md`.

---

### 1. Why this voice framework, STT, LLM, TTS, and transport?

**LiveKit Agents** because it owns the parts that are tedious and easy to get
wrong — WebRTC transport, turn-taking, interruption truncation, tool dispatch —
and because 1.6.7 ships a real test harness (`session.run()` + `RunResult`) that
turns the seven required scenarios into assertions instead of a hand-written
table.

**OpenAI `gpt-realtime`** for speech-to-speech rather than a cascade. One round
trip instead of three serial hops, and mid-sentence corrections arrive as speech
with their prosody intact. The cost: no transcript checkpoint before the model
acts, and no per-stage latency breakdown. That trade is only defensible because
correctness moved into the tool layer (Q4, Q5).

**LiveKit Cloud WebRTC** rather than SIP/PSTN. A browser call has no telephony
leg, so there is ~200 ms less latency and no per-minute cost. SIP would be a
config change, not a rewrite — LiveKit fronts both with the same agent.

If the requirement changed to "must be explainable turn by turn", I would switch
to Deepgram Nova-3 + GPT-4.1 + Cartesia Sonic. The code is structured so that is
one constructor change in `entrypoint()`.

---

### 2. How is session and reservation state stored?

`SessionState` (a dataclass in `agent.py`) lives in the worker process for the
life of the call. It holds collected customer fields, verified slots, a ledger of
reservations written this call, the reservation currently under discussion, API
call records, and a rolling transcript.

Reservation state itself is never cached — it lives in the API and is re-read
when needed. The only thing held locally is what the *conversation* knows.

In-process is correct at this scale and wrong above it. See Q9.

---

### 3. How do you cancel generation during barge-in?

Semantic VAD with `interrupt_response: true`. The model stops generating at the
caller's first word rather than at the next silence boundary.

The part that actually matters is what happens next: LiveKit truncates the
assistant message in the model's context to what was *actually played*. Without
that, the model believes it finished a sentence the caller never heard, and will
happily confirm details that were never spoken aloud. `resume_false_interruption`
with a 1 s timeout distinguishes a cough from a sentence — background noise
should not permanently silence the agent mid-confirmation.

---

### 4. How are tool arguments validated?

In three places, in order of cost:

1. **Schema** — LiveKit generates JSON Schema from type hints, so the model
   cannot pass a string where an int belongs.
2. **Domain validation, before any network call** — `normalize_date`,
   `normalize_time`, `normalize_party_size`, `normalize_phone`. These check
   against the real service calendar loaded from `seed_data.json`, not the prose
   hours, and reject a party of 9 locally because `app.py` caps at 8 via Pydantic
   and would otherwise fail with an opaque framework 422.
3. **The API's own answer** — translated into typed exceptions.

Failures come back as `ToolError` text written as an *instruction*, not a
diagnostic: "7:00 PM is not a seating time on Friday, August 14. Seating times
are: 5:30 PM, 6:00 PM… Offer the caller one of these instead." The model repairs
itself in one turn rather than retrying blindly.

---

### 5. How are duplicate writes prevented?

Three independent layers, because any one of them can be defeated:

1. **Content-derived idempotency key** —
   `sha256(name|phone|date|time|party_size)`. This is the whole story, because
   `app.py:47` returns the cached record *without comparing the request body*: a
   random key per attempt duplicates on retry, and a fixed key returns somebody
   else's reservation. Hashing the booking's own identity gives retry-safety and
   collision-safety simultaneously.
2. **Session ledger** — the same hash keys a dict of reservations already written
   this call. A repeat tool call returns the stored result with no HTTP request at
   all, which also covers the model re-issuing after a timeout.
3. **Pre-create search** — an existing active booking for that number on that date
   is surfaced to the model so it asks "did you mean to change that one?" rather
   than silently creating a second.

`test_repeated_create_returns_same_reservation` and
`test_repeated_create_does_not_consume_capacity_twice` pin layers 1 and 2.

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

Critically, a spent retry budget surfaces to the model as "do not tell the caller
it is booked" — the failure mode to avoid is not the outage, it is the agent
cheerfully confirming a reservation that does not exist.

---

### 7. How is context preserved during handoff?

`transfer_to_human` posts to `/handoff` with `SessionState.summary()`: name,
phone, date, time, party size, notes, any confirmation codes created during the
call, the reservation under discussion, and the last eight conversation turns.

Two deliberate details:

- If the handoff POST itself fails, the caller is **still** transferred — the
  failure is logged and the state marked `unlogged`. Losing the audit trail is
  better than trapping a caller.
- `handoff_id` makes it idempotent; a second call reassures rather than filing a
  duplicate ticket.

---

### 8. Which production metrics and logs matter?

Per session, written as JSONL (`SessionLog` in `agent.py`):

- **End-of-speech → first audio**, p50 and p95. The number callers actually feel.
- **Tool-call accuracy** — calls that errored vs. succeeded, and which arguments
  were rejected. Rising argument rejections mean the prompt has drifted from the
  API.
- **API latency and retry rate**, per endpoint. A rising retry rate is the
  earliest warning of upstream trouble.
- **Duplicate-write rate.** Should be zero; anything else is a correctness bug.
- **Task success and handoff rate, with reasons.** Handoff reasons are the product
  backlog — a spike in "date not available" means the calendar, not the agent, is
  the problem.
- **Interruption rate.** A high rate usually means the agent is too verbose.

Transcripts and per-turn timings are logged for replay. In production these are
PII and need the treatment in Q11.

---

### 9. How would the system change at 10, 100, and 1,000 concurrent calls?

**10.** Unchanged. One worker, I/O-bound. Add a health check and a second replica
so deploying is not an outage.

**100.** Horizontal workers; LiveKit Cloud already dispatches rooms across them.
Session state moves to Redis keyed by room so a crashed worker's call resumes
instead of dropping. Connection pooling and a circuit breaker on the reservation
API. At this concurrency `app.py`'s non-atomic `capacity[date][time] -= n` is a
genuine race.

**1,000.** The reservation API is the bottleneck, not the agents. It needs real
transactions with row-level locking on capacity, read replicas for availability,
and persisted idempotency keys. Agents autoscale on active-session count;
regional worker pools shorten the media path. Model spend now dominates the bill,
so cheap deterministic lookups route to a smaller model and `gpt-realtime` is
reserved for live conversation.

---

### 10. What would you improve in the supplied API?

1. **Make phone matching canonical.** Store and compare E.164. Today `phone()`
   keeps `+`, so `3105550147` and `+13105550147` are different customers. This is
   the single most likely cause of a "the agent can't find my booking" bug.
2. **Compare the body on idempotency-key reuse.** Returning a cached reservation
   for a *different* payload is a silent correctness failure; it should be a 409.
3. **Filter cancelled rows from search**, or take a `status` parameter. Returning
   them by default invites acting on a dead booking.
4. **Add a list endpoint.** With only search-by-key, verifying "exactly one
   reservation exists" requires probing known phone numbers — awkward for tests.
5. **Allow `name`/`phone` in PATCH.** A misheard name currently cannot be fixed
   without cancel-and-rebook, which loses the slot.
6. **Make capacity mutation atomic.** `-=` after a check is a lost-update race.
7. **Reconcile hours with reality.** The API advertises 17:00–22:00 but only
   accepts 17:30–20:00; an agent trusting the metadata gets 422s.
8. **Authenticate** — especially `/admin/reset`, which any caller can hit.
9. Replace deprecated `datetime.utcnow()` with `datetime.now(timezone.utc)`.

---

### 11. How would you protect PII, recordings, transcripts, and secrets?

**Secrets** — environment only, never in the repo (`.env` is gitignored). In
production, a managed secret store with short-lived credentials, and rotation on
a schedule rather than after an incident.

**In flight** — WebRTC media is DTLS-SRTP encrypted; API calls are TLS. LiveKit
tokens are short-lived, room-scoped JWTs.

**At rest** — transcripts and recordings encrypted, with a retention window
measured in days. Phone numbers and names are the sensitive fields here; logs
should carry a hashed customer id and redact the number itself, keeping the last
four digits at most.

**Consent** — recording disclosure at the start of the call, and it must be
genuinely refusable.

**Access** — recordings behind audited, role-scoped access. In the EU this is
GDPR data with deletion rights, which means the retention job has to actually
work, not just exist.

**Model providers** — a zero-retention agreement with OpenAI, since raw caller
audio leaves the perimeter. That is a real consequence of choosing
speech-to-speech and belongs in the decision, not as a footnote.

---

### 12. Estimate cost per five-minute call.

`gpt-realtime` dominates; everything else is rounding error.

A five-minute call is roughly 2.5 minutes of caller audio and 2.5 minutes of
agent audio, and the model re-reads its context each turn.

| Component | Estimate |
|---|---|
| Audio input | ~$0.20 |
| Audio output | ~$0.60 |
| Cached text context across turns | ~$0.05 |
| LiveKit Cloud bandwidth/minutes | ~$0.01 |
| Reservation API + compute | negligible |
| **Total** | **≈ $0.85 per 5-minute call** |

Sanity check: ~$0.17/minute, so a restaurant taking 200 calls a month spends
about $170.

The obvious lever is output audio, which is three times the input cost. Shorter
agent turns cut the bill *and* improve the experience — the prompt already
enforces one-to-two-sentence replies, which is as much a cost decision as a
conversational one. A cascade would land nearer $0.25–0.35 for the same call,
which is the strongest argument against the speech-to-speech choice at volume.
Prices move; these should be re-checked against current rate cards before being
quoted to anyone.
