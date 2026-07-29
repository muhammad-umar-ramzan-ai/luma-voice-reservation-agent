# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository shape

This is a technical assessment submission. The client's starter package lives in
`parse_voice_assessment_starter/` and is committed **unmodified** as the first
commit (`10b9918`). All implementation work goes *inside* that folder; all
authored documentation stays at the repository root.

Do not restructure the starter folder or move the client's files — the value of
the layout is that `git diff 10b9918..HEAD` shows exactly what was added.

| Path | Owner | Notes |
|---|---|---|
| `parse_voice_assessment_starter/app.py` | Client | Mock reservation API. **Never edit** |
| `parse_voice_assessment_starter/seed_data.json` | Client | Fixed data. Source of truth for the bookable calendar |
| `parse_voice_assessment_starter/standard_test_cases.json` | Client | The 7 scenarios. `evaluate.py` reads this |
| `parse_voice_assessment_starter/{README,ARCHITECTURE_QUESTIONS,EVALUATION_TEMPLATE}.md` | Client | Leave as-is |
| `parse_voice_assessment_starter/reservation_client.py` | Ours | All HTTP + normalization |
| `parse_voice_assessment_starter/agent.py` | Ours | Tools, state, prompt, worker |
| `parse_voice_assessment_starter/evaluate.py` | Ours | Scenario harness |
| `README.md`, `ARCHITECTURE_ANSWERS.md`, `EVALUATION_RESULTS.md` | Ours | Root only |

## Commands

The virtualenv is at the repo root (`.venv`), but code runs from inside the
starter folder because modules import each other by bare name.

```bash
cd parse_voice_assessment_starter

# Mock API — required by everything below
uvicorn app:app --port 8000

# Deterministic tests (no LLM, ~12s). --asyncio-mode=auto is required:
# there is deliberately no pytest config file inside the client's folder.
../.venv/Scripts/python.exe -m pytest test_reservation_client.py --asyncio-mode=auto -v

# A single test
../.venv/Scripts/python.exe -m pytest test_reservation_client.py -k idempotency --asyncio-mode=auto

# Scenario evaluation (needs OPENAI_API_KEY)
../.venv/Scripts/python.exe evaluate.py --out ../EVALUATION_RESULTS.md
../.venv/Scripts/python.exe evaluate.py --only T2 T6 -v      # subset, print each turn

# Run the agent
../.venv/Scripts/python.exe agent.py console    # local mic
../.venv/Scripts/python.exe agent.py dev        # LiveKit room, use the hosted Agents Playground
```

Credentials come from `.env` at the repo root (gitignored):
`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `OPENAI_API_KEY`.

## Framework version pinning

Built against **livekit-agents 1.6.7**, whose API differs from older 1.x
tutorials in ways that break silently:

- Worker registration is `AgentServer()` + `@server.rtc_session()` +
  `cli.run_app(server)`, **not** `WorkerOptions(entrypoint_fnc=...)`.
- Turn-taking and barge-in are configured through `turn_handling={...}`
  (a `TurnHandlingOptions` dict), not loose `AgentSession` kwargs. The old
  kwargs still exist but are deprecated and warn.
- `session.run(user_input=...)` returns a `RunResult`; `result.events` yields
  `FunctionCallEvent` etc., where the payload is on `event.item`.
- `session.start(agent)` works with **no room**, which is what makes the headless
  scenario harness possible.

When checking API details, prefer the `livekit-docs` MCP server or the installed
package source over recalled examples.

## Architectural invariants

These are load-bearing. Changing them changes correctness, not style.

**The availability rail.** `create_reservation` and `modify_reservation` raise
`ToolError` unless `check_availability` recorded that exact `(date, time)` in
`SessionState.verified` during this session. This is what makes "never invent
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

**Retry budget is 1, and only for 502/503/504 plus transport errors.** Scenario
T6 asserts it. 4xx is never retried.

**The bookable calendar comes from `seed_data.json`**, not from the restaurant's
advertised hours. The API accepts only 17:30–20:00 on three dates while
advertising 17:00–22:00; trusting the prose produces 422s.

## Tool error convention

`ToolError` messages are written as instructions to the model, not diagnostics
for a log — they say what was wrong *and* what to do next, including the valid
options. This is why the agent recovers from a bad argument in one turn. Keep new
tool errors in the same voice.

For transient failures the message must explicitly tell the model not to claim
success. The dangerous failure is not the outage; it is the agent confirming a
reservation that was never created.

## Testing philosophy

Two tiers, deliberately separate:

- `test_reservation_client.py` — no LLM, fast, deterministic. Pins the hard
  guarantees. Add tests here for anything about idempotency, retries,
  normalization, or error mapping.
- `evaluate.py` — drives real sessions and then inspects the reservation store.
  Checks the world, not the words: a scenario passes only if the tool calls *and*
  the resulting records are both correct.

`evaluate.py` runs in `modalities=["text"]` to stay cheap. Two scenarios have
`TURN_OVERRIDES` because their scripted lines describe an action rather than an
utterance; the reasoning is in the module docstring. If you change an override,
update that docstring — it is the justification for deviating from the client's
script.
