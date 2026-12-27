"""Cloud server authentication: Bearer token (constant-time), optional HMAC signature with
timestamp+nonce replay guard, and a per-token rate limit."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from fastapi import HTTPException

TOKEN = secrets.token_urlsafe(32)
PAIR_CODE = f"{secrets.randbelow(1000000):06d}"
NONCES: set[str] = set()
RATE: dict[str, list[float]] = {"req": []}


def set_token(token: str) -> None:
    """Replace the bearer token (used by tests)."""
    global TOKEN
    TOKEN = token


def authenticate(
    authorization: str | None,
    x_sig: str | None,
    x_ts: str | None,
    x_nonce: str | None,
    method: str,
    path: str,
    body: bytes,
) -> None:
    """Reject the request with HTTPException(401/429) on bad auth; nothing returned on success."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    if not hmac.compare_digest(authorization[7:], TOKEN):
        raise HTTPException(401, "bad token")
    if x_sig:
        if not x_ts or not x_nonce or abs(time.time() - float(x_ts)) > 120 or x_nonce in NONCES:
            raise HTTPException(401, "replayed or stale signature")
        msg = f"{method}\n{path}\n{hashlib.sha256(body).hexdigest()}\n{x_ts}\n{x_nonce}".encode()
        if not hmac.compare_digest(x_sig, hmac.new(TOKEN.encode(), msg, hashlib.sha256).hexdigest()):
            raise HTTPException(401, "bad signature")
        NONCES.add(x_nonce)
    now = time.time()
    bucket = RATE.setdefault("req", [])
    bucket[:] = [t for t in bucket if now - t < 60]
    if len(bucket) >= 240:
        raise HTTPException(429, "rate limit")
    bucket.append(now)
