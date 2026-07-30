# Decision log

What was chosen, what was rejected, and what was reversed. Written after the fact,
including the reversals — a design doc that hides them is less useful than one that
explains why the first answer was wrong.

---

## 1. Cascade over speech-to-speech — **reversed once**

**First built:** OpenAI `gpt-realtime` speech-to-speech. Chosen for latency
(~300-600 ms end-of-speech to first audio versus ~700-900 ms for a cascade) and
because a mid-sentence correction arrives as speech with its prosody intact.

**Reversed to:** streaming STT → LLM → TTS via LiveKit Inference.

**Why the reversal:**

1. **Credentials.** Realtime needs an OpenAI key. LiveKit Inference serves STT, LLM,
   TTS, VAD, and end-of-turn detection on LiveKit credentials alone, which was the
   only key actually available.
2. **A transcript checkpoint.** Every caller utterance exists as text before the
   model acts on it. The whole `eval/` suite depends on that; with
   speech-to-speech there is nothing to assert against.
3. **Per-stage latency.** This turned out to be decisive rather than nice-to-have —
   see decision 6. A speech-to-speech model reports one opaque number.
4. **Cost.** ~$0.049/min versus ~$0.078/min, about 40% cheaper.

**Cost of the reversal:** 200-300 ms of added latency, accepted deliberately.

---

## 2. Correctness in the tool layer, not the prompt

A prompt is advisory; a tool is not. Three rails in `luma/tools.py`:

- **Availability rail** — writes are refused unless `check_availability` verified
  that exact slot this session. The model cannot invent a free table.
- **Duplicate rail** — a content-hash ledger short-circuits repeat writes before
  any HTTP call, backed by the same hash as the server-side idempotency key.
- **Argument rail** — arguments validated against the real calendar, with errors
  phrased as instructions naming the valid options.

**Rejected:** a full two-phase `stage_reservation` / `commit_reservation` protocol.
Maximum auditability, but it doubles turn count and risks the model stalling
mid-booking. The availability rail achieves the anti-hallucination property at a
fraction of the conversational cost.

---

## 3. Idempotency key = hash of booking content

**Rejected:** a random UUID per attempt (duplicates on every retry) and a fixed
per-session key (returns somebody else's reservation).

Forced by `app.py:47`, which returns the cached record *without comparing the
request body*. Hashing `name|phone|date|time|party_size` makes retries collapse and
distinct bookings never collide, from one mechanism.

---

## 4. Retry budget of 1

Conventionally 3. Set to 1 because a voice caller is waiting in real time and a
second failure should escalate to a human rather than a third attempt. Only
502/503/504 and transport errors qualify; every 4xx is the server stating a fact
and is returned to the model as actionable text instead.

---

## 5. `min_words: 2` for interruptions — **found by testing, not reasoning**

The default is `0`, which means a single stray syllable registers as an
interruption. In live testing the agent stuttered continuously: a cough, a keyboard
tap, or its own voice through open speakers cut it off mid-sentence, over and over.

Requiring two actual transcribed words plus 0.6 s of speech fixed it with no cost
to genuine barge-in. Not something that would have been predicted from the docs.

---

## 6. Fixed endpointing, not dynamic — **the most valuable finding**

Session summaries showed end-of-utterance delay pinned at **exactly 3001 ms** across
two independent calls: the `max_delay` ceiling, hit on every single turn. Reply p50
was ~5.1 s, of which 3 s was pure waiting.

The logs contained **no `eot_inference_metrics` at all**, meaning
`inference.TurnDetector()` was producing no signal, so dynamic endpointing was
defaulting to the ceiling.

Switched to fixed 0.5 s endpointing with the ceiling lowered to 2.0 s, so a silent
detector failure costs 2 s rather than 3.

This is the concrete payoff of decision 1. Per-stage attribution turned "the agent
feels slow" into a one-line fix. **Still to do:** re-measure after the fix; the
numbers in the README are the pre-fix baseline.

---

## 7. Krisp BVC for voice, not just noise — **one wrong diagnosis along the way**

`BVCTelephony` on the SIP leg, `BVC` in the browser. Background *voice*
cancellation removes competing speakers, and competing speech — not hiss — is what
causes false barge-in on a restaurant line.

**A wrong turn worth recording:** inbound audio went silent once — Deepgram
receiving continuous 3-5 s chunks while returning zero transcription events. BVC was
blamed, plausibly: it has to decide which voice is the caller, and a wrong choice
suppresses the human while audio keeps streaming. The actual cause was the operating
system's microphone set to a different input device. The signature is identical from
the server side, which is why `LUMA_NOISE_CANCELLATION=off` exists as a first
diagnostic step.

---

## 8. Two testing tiers, deliberately separate

- **`tests/`** — no LLM, ~12 s, deterministic. Pins idempotency, retry budget,
  E.164 normalization, cancelled filtering, error mapping.
- **`eval/`** — drives real sessions, then inspects the reservation store. Checks
  the world, not the words: a scenario passes only if the tool calls *and* the
  resulting records are correct, so a confidently-worded reply that booked nothing
  still fails.

`eval/` runs in text mode to stay cheap. Two scenarios have `TURN_OVERRIDES`
because their scripted lines describe an action rather than an utterance; the
reasoning is in the module docstring.

**Known gap:** T4 failed once and passed twice on identical input. LLM
non-determinism, not a code defect, but unquantified — it should be run ~5× and
reported as a rate.

---

## 9. Client's package stays byte-identical

The starter is committed unmodified as commit `10b9918`. Our code lives in
`agent/`, `web/`, `tests/`, `eval/`, `infra/`.

Reversed once: an initial pass put our modules *inside* the client's folder. That
was undone, both because it muddied what we authored versus what was given, and
because `lk agent create` uses whatever `Dockerfile` it finds in the working
directory — and the one in the client's folder builds the mock API, so deploying
from there would have shipped the wrong service.

An early `ruff --fix` with a `*.py` glob did modify the client's `app.py` (a blank
line between import groups). Restored, and ruff now excludes that directory.

---

## 10. Free tier, deliberately

Everything runs on LiveKit's **Build** plan — $0/month. Not just thrift: routing all
five model roles through LiveKit Inference means one credential and no per-provider
billing relationship, so a reviewer with a free account can reproduce the entire
system. That reproducibility was worth more here than the headroom a paid plan buys.

The ceiling is real and documented rather than hidden: ~50 minutes of inference
credit ($2.50), 5 concurrent sessions, 100 minutes of Krisp voice isolation, 50
inbound telephony minutes.

**One free-tier limit is visible in the product and should not be mistaken for a
design flaw:** Build has no cold-start prevention, so the first call after an idle
period waits a few seconds on a cold worker before the agent greets. That was
observed during testing and initially looked like pipeline latency. It is a plan
setting, and it disappears on Ship.

Upgrading does **not** make the models faster — per-minute rates are identical on
Build and Ship. What it buys is warm workers (Ship), region pinning (Scale — this
project's worker sits in *India West*, which is a real round-trip cost for callers
elsewhere), ~20% inference discounts (Scale), and concurrency headroom. Useful
framing for the walkthrough: the remaining latency headroom is mostly
*infrastructure placement*, not pipeline design.

---

## 11. Mock API pinned to one Cloud Run instance

Not a cost decision. `app.py` holds `capacity` and `reservations` in process
memory, so scale-to-zero discards every booking and two instances serve divergent
state — consecutive availability checks inside one conversation could contradict
each other. `--min-instances=1 --max-instances=1` is the only configuration in
which the seeded fixtures behave as the assessment intends.

The agent goes to LiveKit Cloud Agents instead: it needs worker registration, and
serverless request models fight a long-lived WebSocket.
