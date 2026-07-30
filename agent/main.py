"""Luma Bistro real-time voice reservation agent — worker entrypoint.

Run the mock reservation API first, then:

    python main.py console    # talk to it from the terminal
    python main.py start      # register as a worker; serves browser and phone calls

Architecture
------------
A streaming STT -> LLM -> TTS pipeline over LiveKit WebRTC, with every model
served through **LiveKit Inference**. Speech recognition, reasoning, speech
synthesis, voice activity detection, and end-of-turn detection all run on LiveKit
credentials alone — no per-provider API keys, nothing to download locally.

Cascading rather than speech-to-speech is deliberate. It costs roughly 200-300 ms
of latency and buys three things this assessment cares about:

* **A transcript checkpoint.** Every caller utterance exists as text before the
  model acts on it, so it can be logged, evaluated, and asserted against.
* **Per-stage latency.** STT, LLM, and TTS each report their own timing, so a
  regression can be attributed instead of guessed at.
* **Provider independence.** Swapping a model is one line, and LiveKit Inference
  can fail over between providers server-side.

Correctness is enforced in the tool layer rather than the prompt — see
``luma/tools.py`` for the three rails that do it.
"""

from __future__ import annotations

import logging

from dotenv import load_dotenv
from livekit.agents import (
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    JobContext,
    MetricsCollectedEvent,
    UserInputTranscribedEvent,
    cli,
    inference,
    metrics,
    room_io,
)

from luma import config
from luma.observability import SessionLog
from luma.reservation_client import ApiCall, ReservationClient
from luma.state import SessionState
from luma.telephony import build_noise_filter, is_phone_call
from luma.tools import LumaAgent

load_dotenv()

logger = logging.getLogger("luma.agent")

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}
    session_log = SessionLog(ctx.room.name or "local")

    # The observer is referenced by the client, and the state holds the same list,
    # so build the list first and let both share it.
    api_calls: list[ApiCall] = []

    def observe(call: ApiCall) -> None:
        api_calls.append(call)
        session_log.record_api_call(call)

    client = ReservationClient(on_call=observe)
    state = SessionState(client=client, api_calls=api_calls)

    session: AgentSession[SessionState] = AgentSession(
        userdata=state,
        # Every model is served by LiveKit Inference — no per-provider keys.
        stt=inference.STT(model=config.STT_MODEL, language="en"),
        llm=inference.LLM(model=config.LLM_MODEL),
        tts=inference.TTS(model=config.TTS_MODEL, voice=config.TTS_VOICE),
        # Silero is still LiveKit's only VAD model; it does the cheap
        # speech/no-speech gate that the turn detector reasons on top of.
        vad=inference.VAD(),
        turn_handling={
            # The turn detector predicts end-of-turn from the *meaning* of what
            # was said as well as its acoustics, not silence alone. A caller
            # reciting "three one zero... five five five..." pauses constantly;
            # a silence-only endpointer cuts them off mid-number.
            "turn_detection": inference.TurnDetector(),
            "endpointing": {
                # Fixed, not dynamic. Dynamic endpointing adapts the delay from
                # observed turn-taking, but with no end-of-turn signal arriving
                # it settled on max_delay for every single turn -- measured EOU
                # sat at exactly 3001 ms across whole calls, so three of every
                # five seconds of reply latency was pure waiting.
                "mode": "fixed",
                "min_delay": 0.5,
                # Ceiling for the case where the detector does answer and says
                # the caller is not finished. Low enough that a silent failure
                # costs 2s rather than 3.
                "max_delay": 2.0,
            },
            "interruption": {
                "enabled": True,
                # Adaptive is the ML detector rather than a raw VAD threshold.
                # It separates a real interruption from backchannel noise, so
                # "mm-hmm" and "yeah" while the agent reads back the booking do
                # not stop it mid-sentence.
                "mode": "adaptive",
                # Require two actual transcribed words before stopping. This is
                # the single most effective guard against the agent stuttering:
                # the default of 0 lets one stray syllable — a cough, a door, a
                # fragment of the agent's own voice leaking back through open
                # speakers — cut it off mid-sentence, over and over.
                "min_words": 2,
                # And that speech has to last long enough to be a real attempt
                # to speak rather than a transient.
                "min_duration": 0.6,
                # Suppress backchannels near turn boundaries, where "yeah" is
                # almost always agreement rather than an attempt to cut in.
                "backchannel_boundary": (1.0, 1.0),
                # If a stop turns out to be a cough, resume rather than sitting
                # in silence waiting for the caller to start over.
                "resume_false_interruption": True,
                "false_interruption_timeout": 1.0,
            },
            # Start generating on the partial transcript while endpointing is
            # still settling. This is the single largest latency win in a
            # cascade; the draft is discarded if the caller keeps talking.
            "preemptive_generation": {"enabled": True},
        },
        # Booking is a two-step read-then-write; allow the chain to complete.
        max_tool_steps=5,
    )

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent) -> None:
        metrics.log_metrics(ev.metrics)
        session_log.record_metrics(ev)

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        text = (ev.item.text_content or "").strip()
        if not text:
            return
        state.transcript.append((ev.item.role, text))
        session_log.write("transcript", role=ev.item.role, text=text)

    @session.on("user_input_transcribed")
    def _on_user_text(ev: UserInputTranscribedEvent) -> None:
        # Log what the caller actually said, so a silent-audio problem shows up
        # here rather than only as an agent that never replies.
        if ev.is_final:
            logger.info("heard: %r", ev.transcript)

    async def _shutdown() -> None:
        """Tear the call down so the next one starts clean.

        Runs on every ending — the caller hanging up, the room closing, or an
        unhandled error — because a worker process serves many calls in sequence
        and anything left behind leaks into the next one. Each step is guarded so
        a failure in reporting still releases the resources underneath it.
        """
        try:
            summary = session_log.finish(state)
            logger.info("session complete: %s", summary)
        except Exception:
            logger.exception("failed to write session summary")
        finally:
            # Order matters: drop the conversation state (and the caller's PII
            # with it) before releasing the connection pool.
            state.reset()
            try:
                await client.aclose()
            except Exception:
                logger.exception("failed to close the reservation client")

    ctx.add_shutdown_callback(_shutdown)

    phone_call = is_phone_call(ctx.room)
    noise_filter = build_noise_filter(phone_call=phone_call)

    session_log.write(
        "session_start",
        room=ctx.room.name,
        stt=config.STT_MODEL, llm=config.LLM_MODEL, tts=config.TTS_MODEL,
        transport="sip" if phone_call else "webrtc",
        noise_cancellation=type(noise_filter).__name__ if noise_filter else "off",
        api_base_url=config.API_BASE_URL,
    )

    await session.start(
        agent=LumaAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=noise_filter),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
