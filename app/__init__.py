from pathlib import Path

from flask import Flask, jsonify, render_template, request

from app.config import config_by_name
from app.extensions import db, migrate
from app.logging_config import configure_logging


def create_app(config_name: str | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
        instance_relative_config=True,
    )
    app.config.from_object(config_by_name(config_name))
    secret_key = str(app.config.get("SECRET_KEY") or "")
    insecure_secret_keys = {
        "dev-secret-key",
        "change-me-in-production",
        "replace-with-at-least-32-random-characters",
    }
    if app.config.get("REQUIRE_SECURE_SECRET") and (
        secret_key in insecure_secret_keys or len(secret_key) < 32
    ):
        raise RuntimeError("Production requires a non-default SECRET_KEY of at least 32 characters.")

    configure_logging(app)
    ensure_runtime_directories(app)

    db.init_app(app)
    migrate.init_app(app, db)

    register_blueprints(app)
    register_commands(app)
    register_error_handlers(app)

    from app.security.csrf import csrf_token
    from app.security.rbac import current_principal

    app.jinja_env.globals["csrf_token"] = csrf_token
    app.jinja_env.globals["can"] = lambda permission: bool(
        current_principal() and current_principal().can(permission)
    )

    @app.context_processor
    def security_context():
        principal = current_principal()
        return {
            "current_principal": principal.to_template_dict() if principal is not None else None
        }

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'",
        )
        if app.config.get("ENV") == "production" or not app.debug:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if request.path.startswith(("/security-center", "/admin")):
            response.headers.setdefault("Cache-Control", "no-store, max-age=0")
            response.headers.setdefault("Pragma", "no-cache")
            response.headers.setdefault("Vary", "Cookie")
        return response

    return app


def ensure_runtime_directories(app: Flask) -> None:
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    for key in ("UPLOAD_FOLDER", "PROCESSED_UPLOAD_FOLDER", "COMMERCIAL_TEMP_FOLDER", "DATASET_FOLDER", "LOG_DIR"):
        app.config[key].mkdir(parents=True, exist_ok=True)


def register_blueprints(app: Flask) -> None:
    from app.blueprints.detection.routes import detection_bp
    from app.blueprints.main.routes import main_bp
    from app.blueprints.admin.routes import admin_bp
    from app.blueprints.api_v1.routes import api_v1_bp
    from app.blueprints.commercial.routes import commercial_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(detection_bp, url_prefix="/detect")
    app.register_blueprint(admin_bp, url_prefix="/admin")
    app.register_blueprint(api_v1_bp, url_prefix="/api/v1")
    app.register_blueprint(commercial_bp, url_prefix="/security-center")


def register_commands(app: Flask) -> None:
    @app.cli.command("init-db")
    def init_db() -> None:
        """Create database tables."""
        from app import models  # noqa: F401

        db.create_all()
        app.logger.info("Database initialized at %s", app.config["SQLALCHEMY_DATABASE_URI"])
        print("Database initialized.")

    @app.cli.command("create-admin")
    def create_admin() -> None:
        """Interactively create the initial administrator account."""
        import click
        from app.models import AdminUser
        from app.security.passwords import normalize_email, password_policy_errors
        username = click.prompt("Username").strip()
        email = normalize_email(click.prompt("Email"))
        password = click.prompt("Password", hide_input=True, confirmation_prompt=True)
        if not username or not email or not password:
            raise click.ClickException("Username, email, and password must not be empty.")
        password_errors = password_policy_errors(password)
        if password_errors:
            raise click.ClickException(" ".join(password_errors))
        if AdminUser.query.filter((AdminUser.username == username) | (AdminUser.email == email)).first():
            raise click.ClickException("An administrator with that username or email already exists.")
        user = AdminUser(username=username, email=email, role="platform_admin")
        user.set_password(password)
        db.session.add(user); db.session.commit()
        click.echo("Administrator created.")


def register_error_handlers(app: Flask) -> None:
    """Return consistent, non-sensitive errors for browser and API clients."""

    error_content = {
        400: ("Request could not be processed", "Check the submitted fields and try again."),
        401: ("Authentication required", "Sign in with an authorized account to continue."),
        403: ("Permission denied", "Your account is not authorized to perform this action."),
        404: ("Page not found", "The requested resource does not exist or is no longer available."),
        405: ("Method not allowed", "This operation is not available for the requested resource."),
        409: ("Request conflict", "The submitted change conflicts with existing application state."),
        413: ("Upload too large", "The submitted media exceeds the configured size limit."),
        415: ("Unsupported media type", "Submit a media format supported by this endpoint."),
        422: ("Media could not be validated", "The file content could not be accepted for analysis."),
        429: ("Too many requests", "Wait before trying this operation again."),
        500: ("Service error", "DeepShield could not complete the request. No diagnostic details were exposed."),
        503: ("Service temporarily unavailable", "A required service or approved model is not available."),
    }

    def handle_error(error):
        status_code = getattr(error, "code", 500) or 500
        title, message = error_content.get(status_code, error_content[500])
        if request.path.startswith("/api/"):
            return jsonify(
                error=title.upper().replace(" ", "_"),
                detail=message,
            ), status_code
        return render_template(
            "errors/error.html",
            status_code=status_code,
            error_title=title,
            error_message=message,
        ), status_code

    for status_code in error_content:
        app.register_error_handler(status_code, handle_error)
