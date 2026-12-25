from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt


@dataclass(slots=True)
class TokenClaims:
    user_id: int
    tenant_id: int
    username: str
    role: str


class JWTManager:
    def __init__(self, secret: str, expire_hours: int = 72) -> None:
        self._secret = secret
        self._expire_hours = expire_hours

    def create_token(self, claims: TokenClaims) -> str:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": str(claims.user_id),
            "tenant_id": str(claims.tenant_id),
            "username": claims.username,
            "role": claims.role,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(hours=self._expire_hours)).timestamp()),
        }
        return jwt.encode(payload, self._secret, algorithm="HS256")

    def parse_token(self, token: str) -> TokenClaims:
        payload = jwt.decode(token, self._secret, algorithms=["HS256"])
        return TokenClaims(
            user_id=int(payload["sub"]),
            tenant_id=int(payload["tenant_id"]),
            username=str(payload["username"]),
            role=str(payload["role"]),
        )
