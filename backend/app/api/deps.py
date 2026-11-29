"""Authentication dependencies.

AUTH_REQUIRED=false (default): requests without a token are allowed (the model can be evaluated freely).
AUTH_REQUIRED=true: every protected route needs a valid token. A token that is present but invalid is always rejected.
"""
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import settings
from app.core import security
from app.database.connection import get_db
from app.services import auth_service

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)
_UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}


def current_user(token: Optional[str] = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    if not token:
        return None
    try:
        claims = security.decode_access_token(token, settings.secret_key)
        user = auth_service.get_user(db, int(claims["sub"]))
    except (ValueError, KeyError):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token", headers=_UNAUTHORIZED)
    if user is None or not auth_service.is_active(user):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown or inactive user", headers=_UNAUTHORIZED)
    return user


def require_login(user=Depends(current_user)):
    if settings.auth_required and user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Login required", headers=_UNAUTHORIZED)
    return user


def require_admin(user=Depends(current_user)):
    if user is None or not auth_service.is_admin(user):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrator access required")
    return user
