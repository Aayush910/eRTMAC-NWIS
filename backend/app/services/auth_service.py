"""User accounts on top of the existing User table.

models.py was not visible when this was written, so the column names are DETECTED instead of assumed:
  login      : "email" and/or "username"
  password   : "hashed_password", "password_hash" or "password"
  role       : "role" (optional)      active flag: "is_active" (optional)      display name: "full_name" or "name"
Run  python -m app.services.auth_service  to see what was detected.
"""
from typing import Optional

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core import security
from app.database import models

User = models.User
ADMIN_ROLE = "admin"
DEFAULT_ROLE = "engineer"
MIN_PASSWORD_LENGTH = 8


def _columns() -> set:
    return {c.key for c in User.__table__.columns}


def _first(*names: str) -> Optional[str]:
    cols = _columns()
    return next((n for n in names if n in cols), None)


def detected_fields() -> dict:
    return {
        "email": _first("email"), "username": _first("username"),
        "password": _first("hashed_password", "password_hash", "password"),
        "role": _first("role"), "active": _first("is_active"), "name": _first("full_name", "name"),
    }


def _login_columns():
    fields = detected_fields()
    return [getattr(User, fields[k]) for k in ("email", "username") if fields[k]]


def count_users(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(User)) or 0


def get_user(db: Session, user_id: int):
    return db.get(User, user_id)


def find_user(db: Session, identifier: str):
    identifier = identifier.strip()
    columns = _login_columns()
    if not columns:
        raise RuntimeError("The User model has neither an email nor a username column.")
    return db.scalars(select(User).where(or_(*[func.lower(c) == identifier.lower() for c in columns]))).first()


def is_active(user) -> bool:
    field = detected_fields()["active"]
    return True if field is None else bool(getattr(user, field))


def role_of(user) -> Optional[str]:
    field = detected_fields()["role"]
    return getattr(user, field) if field else None


def is_admin(user) -> bool:
    return role_of(user) == ADMIN_ROLE


def create_user(db: Session, identifier: str, password: str, *, full_name: Optional[str] = None,
                role: Optional[str] = None):
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"The password must have at least {MIN_PASSWORD_LENGTH} characters.")
    f = detected_fields()
    if f["password"] is None or not (f["email"] or f["username"]):
        raise RuntimeError(f"The User model is missing a login or password column. Detected: {f}")
    if find_user(db, identifier) is not None:
        raise ValueError("This user already exists.")

    values = {f["password"]: security.hash_password(password)}
    if f["email"] and f["username"]:   # both columns exist: fill both
        values[f["email"]] = identifier if "@" in identifier else f"{identifier}@example.local"
        values[f["username"]] = identifier.split("@")[0]
    else:
        values[f["email"] or f["username"]] = identifier
    if f["role"]:
        values[f["role"]] = role or DEFAULT_ROLE
    if f["active"]:
        values[f["active"]] = True
    if f["name"] and full_name:
        values[f["name"]] = full_name

    user = User(**values)
    missing = [c.key for c in User.__table__.columns
               if not c.nullable and not c.primary_key and c.default is None and c.server_default is None
               and getattr(user, c.key, None) is None]
    if missing:
        raise RuntimeError(f"The User table needs values for {missing}, which this code does not know how to fill.")
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, identifier: str, password: str):
    """The user if the credentials are right and the account is active, else None."""
    user = find_user(db, identifier)
    if user is None:
        security.verify_password(password, "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")  # constant-ish time
        return None
    stored = getattr(user, detected_fields()["password"])
    if not security.verify_password(password, stored or "") or not is_active(user):
        return None
    return user


def public_view(user) -> dict:
    f = detected_fields()
    return {
        "id": user.id,
        "login": getattr(user, f["email"] or f["username"]),
        "role": role_of(user),
        "full_name": getattr(user, f["name"]) if f["name"] else None,
    }


if __name__ == "__main__":
    print("Detected User fields:", detected_fields())
    print("All columns:", sorted(_columns()))
