"""Login and account endpoints.

The first account ever created becomes the administrator; after that only an administrator can add accounts.
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.config import settings
from app.core import security
from app.database.connection import get_db
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    login: str = Field(min_length=3, max_length=200, description="email address or username")
    password: str = Field(min_length=auth_service.MIN_PASSWORD_LENGTH, max_length=200)
    full_name: Optional[str] = Field(default=None, max_length=200)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


@router.post("/register", status_code=201)
def register(body: RegisterRequest, db: Session = Depends(get_db), user=Depends(current_user)):
    first_account = auth_service.count_users(db) == 0
    if not first_account and (user is None or not auth_service.is_admin(user)):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only an administrator can create accounts.")
    try:
        created = auth_service.create_user(
            db, body.login, body.password, full_name=body.full_name,
            role=auth_service.ADMIN_ROLE if first_account else None)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc))
    return auth_service.public_view(created)


@router.post("/login", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = auth_service.authenticate(db, form.username, form.password)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong login or password",
                            headers={"WWW-Authenticate": "Bearer"})
    token = security.create_access_token(user.id, settings.secret_key, settings.access_token_minutes)
    return TokenResponse(access_token=token, expires_in_minutes=settings.access_token_minutes)


@router.get("/me")
def me(user=Depends(current_user)):
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not logged in", headers={"WWW-Authenticate": "Bearer"})
    return auth_service.public_view(user)
