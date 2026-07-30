"""Luma Bistro voice reservation agent.

Module layout, roughly in dependency order:

    config              environment: API URL, model ids, paths
    domain              service calendar, argument normalization, idempotency key
    reservation_client  the only module that speaks HTTP
    state               per-call session state and its teardown
    prompt              the system prompt
    tools               the agent and its six function tools
    telephony           transport-aware noise cancellation
    observability       JSONL session log and latency roll-up
"""

__version__ = "1.0.0"
