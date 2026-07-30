"""Token server and static host for the browser test client.

    python web_server.py          # http://localhost:3000

Mints a short-lived, room-scoped LiveKit access token and serves index.html.
Kept deliberately small: the browser needs exactly one thing from a backend —
a token it cannot mint itself, because doing so would mean shipping the API
secret to the client.

Tokens are scoped to a single freshly-named room and expire in 15 minutes, so a
leaked one grants a dead room rather than the project.
"""

from __future__ import annotations

import os
import secrets
from datetime import timedelta
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from livekit import api

load_dotenv()

HERE = Path(__file__).resolve().parent
INDEX = HERE / "index.html"
# 3000 is avoided by default: it is the most commonly occupied dev port, and a
# collision there is confusing to diagnose on Windows, where another process can
# hold the IPv6 socket while this one binds IPv4 and `localhost` silently
# resolves to the wrong server.
PORT = int(os.getenv("LUMA_WEB_PORT", "3100"))
TOKEN_TTL = timedelta(minutes=15)

app = FastAPI(title="Luma Bistro voice test client")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX)


@app.get("/token")
def token() -> JSONResponse:
    """Mint a token for a new room. One caller per room, same as the phone path."""
    url = os.getenv("LIVEKIT_URL")
    key = os.getenv("LIVEKIT_API_KEY")
    secret = os.getenv("LIVEKIT_API_SECRET")
    if not (url and key and secret):
        raise HTTPException(500, "LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set")

    room = f"luma-web-{secrets.token_hex(4)}"
    identity = f"caller-{secrets.token_hex(3)}"

    jwt = (
        api.AccessToken(key, secret)
        .with_identity(identity)
        .with_name("Web caller")
        .with_ttl(TOKEN_TTL)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
                can_publish=True,
                can_subscribe=True,
                # The client needs to receive the agent's transcription streams.
                can_publish_data=True,
            )
        )
        .to_jwt()
    )
    return JSONResponse({"url": url, "token": jwt, "room": room, "identity": identity})


if __name__ == "__main__":
    print(f"\n  Luma Bistro test client -> http://localhost:{PORT}\n")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
