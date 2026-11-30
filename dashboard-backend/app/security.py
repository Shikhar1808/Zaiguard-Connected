"""
Authentication: argon2 password hashes, signed session cookie (JWT),
role-based dependencies and a small login rate limiter.

Roles
  admin     everything, incl. engine thresholds, rules, users
  operator  monitor + confirm / dismiss alerts
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request, WebSocket, status

from app.settings import Settings, get_settings

_hasher = PasswordHasher()
ROLES = ("admin", "operator")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


@dataclass(frozen=True)
class CurrentUser:
    id: int
    username: str
    role: str
    display_name: str = ""

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def issue_token(user: CurrentUser, s: Settings) -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": user.username, "uid": user.id, "role": user.role, "name": user.display_name,
              "iat": now, "exp": now + timedelta(hours=s.session_hours)}
    return jwt.encode(claims, s.signing_key(), algorithm="HS256")


def decode_token(token: str, s: Settings) -> CurrentUser | None:
    try:
        c = jwt.decode(token, s.signing_key(), algorithms=["HS256"])
        return CurrentUser(id=int(c["uid"]), username=c["sub"], role=c["role"], display_name=c.get("name", ""))
    except (jwt.PyJWTError, KeyError, ValueError):
        return None


def _user_from_cookies(cookies, s: Settings) -> CurrentUser | None:
    token = cookies.get(s.cookie_name)
    return decode_token(token, s) if token else None


async def current_user(request: Request, s: Settings = Depends(get_settings)) -> CurrentUser:
    user = _user_from_cookies(request.cookies, s)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in")
    return user


async def require_admin(user: CurrentUser = Depends(current_user)) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrator role required")
    return user


def websocket_user(ws: WebSocket, s: Settings) -> CurrentUser | None:
    return _user_from_cookies(ws.cookies, s)


class LoginRateLimiter:
    """At most `limit` failed attempts per key within `window_s` seconds."""

    def __init__(self, limit: int = 5, window_s: float = 300.0) -> None:
        self.limit, self.window_s = limit, window_s
        self._fails: dict[str, deque] = defaultdict(deque)

    def _prune(self, key: str) -> deque:
        q, cutoff = self._fails[key], time.monotonic() - self.window_s
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def blocked(self, key: str) -> bool:
        return len(self._prune(key)) >= self.limit

    def fail(self, key: str) -> None:
        self._prune(key).append(time.monotonic())

    def reset(self, key: str) -> None:
        self._fails.pop(key, None)
