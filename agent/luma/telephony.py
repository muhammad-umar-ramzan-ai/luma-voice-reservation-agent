"""Transport-aware audio input configuration.

A browser caller and a phone caller arrive through very different audio paths —
48 kHz WebRTC with client-side echo cancellation versus 8 kHz narrowband from a
SIP trunk — and the right noise model differs accordingly.
"""

from __future__ import annotations

import logging

from livekit import rtc
from livekit.plugins import noise_cancellation

from . import config

logger = logging.getLogger("luma.telephony")


def is_phone_call(room: rtc.Room) -> bool:
    """True when a SIP participant is in the room, i.e. this is a real phone call."""
    return any(
        p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
        for p in room.remote_participants.values()
    )


def build_noise_filter(*, phone_call: bool):
    """Pick a Krisp model for the transport the caller arrived on.

    The two families solve different problems and the wrong one is worse than none:

    * **NC** removes non-speech noise only — keyboards, traffic, fans.
    * **BVC** additionally removes *other human voices*, keeping one speaker.

    BVC is the better model on a phone line, where background chatter is common
    and competing speech is what causes false barge-in. ``BVCTelephony`` is BVC
    tuned for the narrowband audio a SIP call delivers.

    Set ``LUMA_NOISE_CANCELLATION=off`` to bypass this entirely, which is the
    first thing to try if inbound audio ever goes silent: background *voice*
    cancellation has to decide which voice is the caller, and a wrong choice
    suppresses the human while audio keeps streaming.
    """
    choice = config.NOISE_CANCELLATION
    if choice == "auto":
        choice = "bvc_telephony" if phone_call else "bvc"

    filters = {
        "off": lambda: None,
        "nc": noise_cancellation.NC,
        "bvc": noise_cancellation.BVC,
        "bvc_telephony": noise_cancellation.BVCTelephony,
    }
    if choice not in filters:
        raise ValueError(
            f"LUMA_NOISE_CANCELLATION={config.NOISE_CANCELLATION!r} is not one of "
            f"{sorted(filters)} or 'auto'"
        )

    logger.info("noise cancellation: %s (phone_call=%s)", choice, phone_call)
    return filters[choice]()
