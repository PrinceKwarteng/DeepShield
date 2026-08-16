from pathlib import Path

from flask import Flask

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

    configure_logging(app)
    ensure_runtime_directories(app)

    db.init_app(app)
    migrate.init_app(app, db)

    register_blueprints(app)
    register_commands(app)

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; script-src 'self'; style-src 'self' 'unsafe-inline'")
        if app.config.get("ENV") == "production" or not app.debug:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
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
        username = click.prompt("Username").strip()
        email = click.prompt("Email").strip()
        password = click.prompt("Password", hide_input=True, confirmation_prompt=True)
        if not username or not email or not password:
            raise click.ClickException("Username, email, and password must not be empty.")
        if AdminUser.query.filter((AdminUser.username == username) | (AdminUser.email == email)).first():
            raise click.ClickException("An administrator with that username or email already exists.")
        user = AdminUser(username=username, email=email)
        user.set_password(password)
        db.session.add(user); db.session.commit()
        click.echo("Administrator created.")
