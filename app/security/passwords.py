"""Shared validation for credentials created by browser and CLI workflows."""

from __future__ import annotations

import re

import secrets
from werkzeug.security import check_password_hash, generate_password_hash


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DUMMY_PASSWORD_HASH = generate_password_hash(secrets.token_urlsafe(32))


def normalize_email(value: str) -> str:
    return value.strip().casefold()


def valid_email(value: str) -> bool:
    return bool(EMAIL_PATTERN.fullmatch(normalize_email(value)))


def password_hash_matches(password_hash: str | None, candidate: str) -> bool:
    """Verify credentials without a fast path that reveals missing accounts."""

    effective_hash = password_hash or _DUMMY_PASSWORD_HASH
    try:
        matches = check_password_hash(effective_hash, candidate)
    except (TypeError, ValueError):
        check_password_hash(_DUMMY_PASSWORD_HASH, candidate)
        return False
    return bool(password_hash) and matches


def password_policy_errors(password: str) -> list[str]:
    """Return user-safe password-policy errors without echoing the password."""

    errors: list[str] = []
    if len(password) < 12:
        errors.append("Password must contain at least 12 characters.")
    if len(password) > 256:
        errors.append("Password must contain no more than 256 characters.")
    if not any(character.islower() for character in password):
        errors.append("Password must include a lowercase letter.")
    if not any(character.isupper() for character in password):
        errors.append("Password must include an uppercase letter.")
    if not any(character.isdigit() for character in password):
        errors.append("Password must include a number.")
    if not any(not character.isalnum() and not character.isspace() for character in password):
        errors.append("Password must include a symbol.")
    return errors
