"""Sign-in / sign-out / current user, and admin user management."""

from __future__ import annotations

from typing import Literal

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.db import audit, get_pool, row, rows
from app.security import (
    CurrentUser,
    LoginRateLimiter,
    current_user,
    hash_password,
    issue_token,
    require_admin,
    verify_password,
)
from app.settings import Settings, get_settings

router = APIRouter(tags=["auth"])
limiter = LoginRateLimiter()

USER_COLUMNS = "id, username, display_name, role, active, created_at, last_login_at"


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class UserIn(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_.-]{3,32}$")
    display_name: str = Field(default="", max_length=80)
    password: str = Field(min_length=8, max_length=256)
    role: Literal["admin", "operator"] = "operator"


class UserPatch(BaseModel):
    display_name: str | None = Field(default=None, max_length=80)
    password: str | None = Field(default=None, min_length=8, max_length=256)
    role: Literal["admin", "operator"] | None = None
    active: bool | None = None


async def seed_admin(pool: asyncpg.Pool, s: Settings) -> None:
    if await pool.fetchval("SELECT COUNT(*) FROM dashboard.users") == 0:
        await pool.execute(
            "INSERT INTO dashboard.users (username, display_name, password_hash, role) VALUES ($1,$2,$3,'admin')",
            s.admin_username, "Administrator", hash_password(s.admin_password))


@router.post("/auth/login")
async def login(body: LoginIn, request: Request, response: Response,
                pool: asyncpg.Pool = Depends(get_pool), s: Settings = Depends(get_settings)):
    key = f"{body.username.lower()}|{request.client.host if request.client else '-'}"
    if limiter.blocked(key):
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")
    rec = await pool.fetchrow(
        "SELECT id, username, display_name, role, active, password_hash FROM dashboard.users "
        "WHERE lower(username) = lower($1)", body.username)
    if rec is None or not rec["active"] or not verify_password(rec["password_hash"], body.password):
        limiter.fail(key)
        raise HTTPException(401, "Incorrect username or password")
    limiter.reset(key)
    user = CurrentUser(rec["id"], rec["username"], rec["role"], rec["display_name"])
    await pool.execute("UPDATE dashboard.users SET last_login_at = NOW() WHERE id = $1", user.id)
    response.set_cookie(s.cookie_name, issue_token(user, s), httponly=True, samesite="lax",
                        secure=s.cookie_secure, max_age=s.session_hours * 3600, path="/")
    await audit(pool, user.username, "login")
    return {"username": user.username, "display_name": user.display_name, "role": user.role}


@router.post("/auth/logout")
async def logout(response: Response, s: Settings = Depends(get_settings)):
    response.delete_cookie(s.cookie_name, path="/")
    return {"ok": True}


@router.get("/auth/me")
async def me(user: CurrentUser = Depends(current_user)):
    return {"username": user.username, "display_name": user.display_name, "role": user.role}


# ── users (admin) ─────────────────────────────────────────────────────────────

@router.get("/users")
async def list_users(_: CurrentUser = Depends(require_admin), pool: asyncpg.Pool = Depends(get_pool)):
    return rows(await pool.fetch(f"SELECT {USER_COLUMNS} FROM dashboard.users ORDER BY id"))


@router.post("/users", status_code=201)
async def create_user(body: UserIn, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    try:
        rec = await pool.fetchrow(
            f"INSERT INTO dashboard.users (username, display_name, password_hash, role) "
            f"VALUES ($1,$2,$3,$4) RETURNING {USER_COLUMNS}",
            body.username, body.display_name, hash_password(body.password), body.role)
    except asyncpg.UniqueViolationError as exc:
        raise HTTPException(409, "Username already exists") from exc
    await audit(pool, admin.username, "user.create", body.username, {"role": body.role})
    return row(rec)


@router.patch("/users/{user_id}")
async def update_user(user_id: int, body: UserPatch, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    target = await pool.fetchrow("SELECT id, username, role FROM dashboard.users WHERE id=$1", user_id)
    if target is None:
        raise HTTPException(404, "User not found")
    if user_id == admin.id and (body.role == "operator" or body.active is False):
        raise HTTPException(400, "You cannot demote or deactivate your own account")
    sets, args = [], []
    for col, val in (("display_name", body.display_name), ("role", body.role), ("active", body.active)):
        if val is not None:
            args.append(val)
            sets.append(f"{col} = ${len(args)}")
    if body.password:
        args.append(hash_password(body.password))
        sets.append(f"password_hash = ${len(args)}")
    if not sets:
        raise HTTPException(422, "Nothing to update")
    args.append(user_id)
    rec = await pool.fetchrow(
        f"UPDATE dashboard.users SET {', '.join(sets)} WHERE id = ${len(args)} RETURNING {USER_COLUMNS}", *args)
    await audit(pool, admin.username, "user.update", target["username"],
                {k: v for k, v in body.model_dump().items() if v is not None and k != "password"})
    return row(rec)


@router.delete("/users/{user_id}", status_code=204)
async def delete_user(user_id: int, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    if user_id == admin.id:
        raise HTTPException(400, "You cannot delete your own account")
    name = await pool.fetchval("DELETE FROM dashboard.users WHERE id=$1 RETURNING username", user_id)
    if name is None:
        raise HTTPException(404, "User not found")
    await audit(pool, admin.username, "user.delete", name)
