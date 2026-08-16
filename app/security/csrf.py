"""Small session-bound CSRF layer for HTML form posts.

API-key authenticated JSON endpoints deliberately do not use this browser-session
control. They retain their credential authentication boundary instead.
"""

from __future__ import annotations

import secrets
from functools import wraps

from flask import abort, current_app, request, session


CSRF_SESSION_KEY = "_csrf_token"


def csrf_token() -> str:
    token = session.get(CSRF_SESSION_KEY)
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_urlsafe(32)
        session[CSRF_SESSION_KEY] = token
    return token


def csrf_protected(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and current_app.config.get(
            "WTF_CSRF_ENABLED", True
        ):
            expected = session.get(CSRF_SESSION_KEY, "")
            supplied = request.form.get("_csrf_token", "") or request.headers.get("X-CSRF-Token", "")
            if not expected or not supplied or not secrets.compare_digest(str(expected), str(supplied)):
                abort(400)
        return view(*args, **kwargs)

    return wrapped
