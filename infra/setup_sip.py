"""One-shot setup for inbound phone calls: Twilio number -> LiveKit -> agent.

    python setup_sip.py            # show current state, change nothing
    python setup_sip.py --apply    # create/update both sides

Infrastructure as code rather than console clicks, so a reviewer can reproduce
the telephony path — and tear it down — without screenshots.

Call path
---------
    caller -> Twilio PSTN -> Twilio Elastic SIP Trunk (Origination)
           -> sip:<project>.sip.livekit.cloud;transport=tcp
           -> LiveKit inbound trunk (matches the dialled number)
           -> dispatch rule (creates a room per caller)
           -> agent worker joins and answers

Only Twilio **Origination** is configured. Origination is the direction that
sends calls *to* your SIP infrastructure, which is what inbound means here.
Termination is the reverse — LiveKit placing outbound calls through Twilio — and
is not needed to receive calls.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import sys
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from livekit import api

load_dotenv()

# Deliberately no default: a real callable number committed to a public
# repository gets scraped and dialled. Set LUMA_PHONE_NUMBER in .env.
PHONE_NUMBER = os.getenv("LUMA_PHONE_NUMBER", "")
TWILIO_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TRUNK_NAME = "Luma Bistro inbound"
ROOM_PREFIX = "luma-call"

TWILIO_API = "https://api.twilio.com/2010-04-01"
TWILIO_TRUNKING = "https://trunking.twilio.com/v1"


def livekit_sip_host() -> str:
    """Derive the project's SIP hostname from LIVEKIT_URL.

    wss://my-project.livekit.cloud -> my-project.sip.livekit.cloud
    """
    url = os.getenv("LIVEKIT_URL", "")
    host = urlparse(url).hostname or ""
    if not host.endswith(".livekit.cloud"):
        raise SystemExit(
            f"LIVEKIT_URL={url!r} is not a LiveKit Cloud URL; set LUMA_SIP_HOST manually."
        )
    return os.getenv("LUMA_SIP_HOST") or host.replace(".livekit.cloud", ".sip.livekit.cloud")


def require_phone_number() -> str:
    if not PHONE_NUMBER:
        raise SystemExit(
            "Set LUMA_PHONE_NUMBER in .env to the E.164 number to route, e.g. +15551234567"
        )
    return PHONE_NUMBER


def twilio_auth() -> dict[str, str]:
    if not TWILIO_SID or not TWILIO_TOKEN:
        raise SystemExit("Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN in .env")
    token = base64.b64encode(f"{TWILIO_SID}:{TWILIO_TOKEN}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


# ---------------------------------------------------------------------------
# LiveKit side
# ---------------------------------------------------------------------------


async def setup_livekit(*, apply: bool) -> None:
    lk = api.LiveKitAPI()
    try:
        trunks = (await lk.sip.list_inbound_trunk(api.ListSIPInboundTrunkRequest())).items
        existing = next((t for t in trunks if PHONE_NUMBER in t.numbers), None)

        if existing:
            print(f"  inbound trunk  : {existing.sip_trunk_id} (exists)")
            trunk_id = existing.sip_trunk_id
        elif not apply:
            print("  inbound trunk  : MISSING (would create)")
            trunk_id = None
        else:
            created = await lk.sip.create_inbound_trunk(
                api.CreateSIPInboundTrunkRequest(
                    trunk=api.SIPInboundTrunkInfo(
                        name=TRUNK_NAME,
                        numbers=[PHONE_NUMBER],
                        # Twilio's signalling IPs are not fixed per account, and
                        # the number itself is the match key, so address
                        # allow-listing is left off deliberately. For production
                        # this should be tightened to Twilio's published ranges.
                        krisp_enabled=True,
                    )
                )
            )
            trunk_id = created.sip_trunk_id
            print(f"  inbound trunk  : {trunk_id} (created)")

        rules = (await lk.sip.list_dispatch_rule(api.ListSIPDispatchRuleRequest())).items
        rule = next((r for r in rules if trunk_id and trunk_id in r.trunk_ids), None)

        if rule:
            print(f"  dispatch rule  : {rule.sip_dispatch_rule_id} (exists)")
        elif not apply or trunk_id is None:
            print("  dispatch rule  : MISSING (would create)")
        else:
            created_rule = await lk.sip.create_dispatch_rule(
                api.CreateSIPDispatchRuleRequest(
                    name="Luma Bistro caller rooms",
                    trunk_ids=[trunk_id],
                    # One room per caller. A shared room would put two callers
                    # in the same conversation with one agent.
                    rule=api.SIPDispatchRule(
                        dispatch_rule_individual=api.SIPDispatchRuleIndividual(
                            room_prefix=ROOM_PREFIX
                        )
                    ),
                )
            )
            print(f"  dispatch rule  : {created_rule.sip_dispatch_rule_id} (created)")
    finally:
        await lk.aclose()


# ---------------------------------------------------------------------------
# Twilio side
# ---------------------------------------------------------------------------


async def setup_twilio(*, apply: bool, sip_host: str) -> None:
    headers = twilio_auth()
    origination_uri = f"sip:{sip_host};transport=tcp"

    async with httpx.AsyncClient(headers=headers, timeout=20) as http:
        trunks = (await http.get(f"{TWILIO_TRUNKING}/Trunks")).json().get("trunks", [])
        trunk = next((t for t in trunks if t["friendly_name"] == TRUNK_NAME), None)

        if trunk:
            print(f"  twilio trunk   : {trunk['sid']} (exists)")
        elif not apply:
            print("  twilio trunk   : MISSING (would create)")
            return
        else:
            resp = await http.post(
                f"{TWILIO_TRUNKING}/Trunks",
                data={"FriendlyName": TRUNK_NAME, "DomainName": _domain_for(sip_host)},
            )
            if resp.status_code >= 400:
                raise SystemExit(f"Twilio trunk create failed: {resp.text}")
            trunk = resp.json()
            print(f"  twilio trunk   : {trunk['sid']} (created)")

        trunk_sid = trunk["sid"]

        # Origination URL: where Twilio sends calls arriving on the number.
        urls = (
            await http.get(f"{TWILIO_TRUNKING}/Trunks/{trunk_sid}/OriginationUrls")
        ).json().get("origination_urls", [])
        match = next((u for u in urls if u["sip_url"] == origination_uri), None)

        if match:
            print(f"  origination    : {origination_uri} (exists)")
        elif not apply:
            print(f"  origination    : MISSING (would set {origination_uri})")
        else:
            resp = await http.post(
                f"{TWILIO_TRUNKING}/Trunks/{trunk_sid}/OriginationUrls",
                data={
                    "FriendlyName": "LiveKit SIP",
                    "SipUrl": origination_uri,
                    "Weight": 1,
                    "Priority": 1,
                    "Enabled": "true",
                },
            )
            if resp.status_code >= 400:
                raise SystemExit(f"Origination URL create failed: {resp.text}")
            print(f"  origination    : {origination_uri} (created)")

        # Attach the phone number to the trunk. This is what actually routes it.
        numbers = (
            await http.get(f"{TWILIO_API}/Accounts/{TWILIO_SID}/IncomingPhoneNumbers.json")
        ).json().get("incoming_phone_numbers", [])
        number = next((n for n in numbers if n["phone_number"] == PHONE_NUMBER), None)
        if number is None:
            raise SystemExit(f"{PHONE_NUMBER} is not on this Twilio account.")

        if number.get("trunk_sid") == trunk_sid:
            print(f"  number routing : {PHONE_NUMBER} -> trunk (exists)")
        elif not apply:
            print(f"  number routing : MISSING (would attach {PHONE_NUMBER})")
        else:
            resp = await http.post(
                f"{TWILIO_TRUNKING}/Trunks/{trunk_sid}/PhoneNumbers",
                data={"PhoneNumberSid": number["sid"]},
            )
            if resp.status_code >= 400:
                raise SystemExit(f"Attaching number failed: {resp.text}")
            print(f"  number routing : {PHONE_NUMBER} -> trunk (created)")


def _domain_for(sip_host: str) -> str:
    """Twilio requires a unique *.pstn.twilio.com termination domain per trunk.

    It is mandatory even when only origination is used, so derive a stable one
    from the LiveKit project id.
    """
    project = sip_host.split(".")[0].replace("_", "-")
    return f"{project}-luma.pstn.twilio.com"


# ---------------------------------------------------------------------------


async def main() -> int:
    parser = argparse.ArgumentParser(description="Configure inbound telephony.")
    parser.add_argument("--apply", action="store_true", help="Create resources (default: dry run)")
    args = parser.parse_args()

    require_phone_number()
    sip_host = livekit_sip_host()
    mode = "APPLY" if args.apply else "DRY RUN (pass --apply to make changes)"
    print(f"{mode}\n  number         : {PHONE_NUMBER}\n  livekit sip    : {sip_host}\n")

    print("LiveKit:")
    await setup_livekit(apply=args.apply)
    print("\nTwilio:")
    await setup_twilio(apply=args.apply, sip_host=sip_host)

    if args.apply:
        print(f"\nDone. Start the agent with `python agent.py dev`, then call {PHONE_NUMBER}.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

