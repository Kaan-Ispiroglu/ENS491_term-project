"""Sign-in: verifies the provider's JWT (any provider that publishes a JWKS,
e.g. Supabase Auth or Clerk). Without AUTH_JWKS_URL every request is the
single local user "dev", which keeps development and demos working.
"""

from __future__ import annotations

from functools import lru_cache

import jwt
from fastapi import Depends, HTTPException, Request

from backend.config import get_settings

DEV_USER = "dev"


@lru_cache
def _jwks_client(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(url, cache_keys=True)


def current_user(request: Request) -> str:
    s = get_settings()
    if not s.auth_jwks_url:
        return DEV_USER
    header = request.headers.get("authorization", "")
    token = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
    # EventSource cannot send headers; the SSE endpoint accepts ?token=.
    token = token or request.query_params.get("token", "")
    if not token:
        raise HTTPException(401, "Sign in to continue.")
    try:
        key = _jwks_client(s.auth_jwks_url).get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256", "ES256"],
            audience=s.auth_audience or None,
            issuer=s.auth_issuer or None,
            options={"verify_aud": bool(s.auth_audience)},
        )
    except jwt.PyJWTError as e:
        raise HTTPException(401, "Your session has expired. Sign in again.") from e
    return str(claims["sub"])


User = Depends(current_user)
