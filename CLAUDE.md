# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository shape

A technical assessment submission. The client's starter package lives in
`parse_voice_assessment_starter/` and is committed **unmodified** as commit
`10b9918`. Verify that invariant before and after any wide-reaching change:

```bash
git diff --stat 10b9918..HEAD -- parse_voice_assessment_starter/   # must be empty
```

It has silently broken once, from a `ruff --fix` run with a `*.py` glob. Ruff now
excludes that directory via `pyproject.toml`; do not remove that exclusion.

| Path | Owner | Notes |
|---|---|---|
| `parse_voice_assessment_starter/` | Client | Mock API + fixtures + their 3 docs. **Never edit** |
| `agent/luma/` | Ours | The agent package |
| `agent/main.py` | Ours | Worker entrypoint, `AgentServer` |
| `web/`, `tests/`, `eval/`, `infra/` | Ours | |
| `README.md`, `ARCHITECTURE_ANSWERS.md`, `docs/DECISIONS.md` | Ours | Root only |

`seed_data.json` and `standard_test_cases.json` are read **from the client's
folder**, never copied — except into the container, where `infra/stage_build.sh`
stages `seed_data.json` because a Docker build context cannot reach outside itself.

## Commands

```bash
# The mock API — required by tests, eval, and the agent
cd parse_voice_assessment_starter && uvicorn app:app --port 8000

# Agent. Note: `start`, not `dev` — in-process reload was removed in 1.6.x
cd agent && python main.py start
cd agent && python main.py console      # terminal-only, fastest sanity check

# Browser client → http://localhost:3100 (not 3000; see below)
cd web && python server.py

# Tests — pythonpath comes from pyproject, so run from the repo root
pytest -q
pytest -q -k idempotency

# Scenarios (needs LiveKit credentials; drives the real model)
python eval/run_eval.py --out EVALUATION_RESULTS.md
python eval/run_eval.py --only T2 T6 -v

# Telephony — dry run by default, mutates two external accounts with --apply
python infra/setup_sip.py
```

Credentials come from `.env` at the repo root (gitignored). See `.env.example`.
**LiveKit credentials are the only ones required** — every model is served through
LiveKit Inference.

Port 3100, not 3000: on Windows another process can hold the IPv6 socket while
this one binds IPv4, so `localhost:3000` silently serves a different app. That
happened here.

## Framework version pinning

Built against **livekit-agents 1.6.7**, whose API differs from older 1.x tutorials
in ways that fail confusingly:

- Worker registration is `AgentServer()` + `@server.rtc_session()` +
  `cli.run_app(server)` — **not** `WorkerOptions(entrypoint_fnc=...)`.
- Turn-taking, endpointing, interruption, and preemptive generation are configured
  through `turn_handling={...}`. The old loose `AgentSession` kwargs still exist but
  are deprecated and warn.
- `session.run(user_input=...)` returns a `RunResult`; `result.events` yields
  `FunctionCallEvent` etc., where the payload is on `event.item`.
- `session.start(agent)` works with **no room**, which is what makes the headless
  scenario harness possible.
- `inference.STT/LLM/TTS/VAD/TurnDetector` route through LiveKit Inference.
  `VADModels` is still only `"silero"` — there is no newer LiveKit VAD model.

Prefer the `livekit-docs` MCP server or the installed package source over recalled
examples; this API moves fast.

## Architectural invariants

Load-bearing. Changing these changes correctness, not style.

**The availability rail.** `create_reservation` and `modify_reservation` raise
`ToolError` unless `check_availability` recorded that exact `(date, time)` in
`SessionState.verified` this session. This is what makes "never invent
availability" enforceable rather than aspirational. Do not relax it to a prompt
instruction.

**Idempotency keys are content hashes.** `booking_fingerprint()` hashes
`name|phone|date|time|party_size`. `app.py:47` returns a cached reservation
*without comparing the request body*, so a random key duplicates on retry and a
constant key returns the wrong record. Both properties depend on the hash.

**Phone numbers are E.164 at the boundary.** `app.py:20` keeps `+` and compares
byte-for-byte against seeded `+13105550147`. Any un-normalized number silently
matches nothing. `test_unnormalized_phone_would_have_missed_it` pins this — if it
starts failing, the API's matching changed.

**Retry budget is 1**, only for 502/503/504 plus transport errors. Scenario T6
asserts it. 4xx is never retried.

**`SessionState.reset()` must run on every call ending.** A worker serves many
calls in sequence; a stale `verified` entry lets the next caller book an unchecked
slot, and a stale `bookings` entry makes a real booking look like a duplicate and
be skipped.

**The bookable calendar comes from `seed_data.json`**, not the advertised hours.
The API accepts only 17:30–20:00 on three dates while advertising 17:00–22:00.

**`min_words: 2` on interruptions.** The default of 0 makes the agent stutter on
any stray syllable, including its own echo. Do not remove it while chasing
barge-in latency.

## Tool error convention

`ToolError` messages are instructions to the model, not diagnostics for a log —
they say what was wrong *and* what to do next, including the valid options. That is
why the agent recovers from a bad argument in one turn. Keep new tool errors in the
same voice.

For transient failures the message must explicitly tell the model not to claim
success. The dangerous failure is not the outage; it is the agent confirming a
reservation that was never created.

## Testing philosophy

Two tiers, deliberately separate:

- `tests/` — no LLM, fast, deterministic. Pins the hard guarantees. Add tests here
  for anything about idempotency, retries, normalization, or error mapping.
- `eval/run_eval.py` — drives real sessions, then inspects the reservation store.
  Checks the world, not the words.

`eval/` runs in text mode to stay cheap. Two scenarios have `TURN_OVERRIDES`
because their scripted lines describe an action rather than an utterance; the
justification is in the module docstring. If you change an override, update that
docstring.

**T4 is known-flaky** (passed twice, failed once on identical input). Do not treat a
single green run as proof; if you touch the prompt or tools, run the suite several
times.

## Measuring latency

`SessionLog.record_metrics` assembles end-of-speech → first audio from
`eou + llm_ttft + tts_ttfb` and retains each stage. Keep the per-stage values: an
aggregate alone would have hidden the endpointing bug documented in
`docs/DECISIONS.md` §6.

The latency table in the README is the **pre-fix baseline** and still needs
re-measuring after the endpointing change.

## Debugging silent inbound audio

If the agent greets but never responds, and the log shows STT receiving audio while
emitting no transcription events, the audio is arriving silent. In order of
likelihood: wrong OS input device, then `LUMA_NOISE_CANCELLATION=off` to rule out
background *voice* cancellation suppressing the caller. Both produce an identical
server-side signature.
