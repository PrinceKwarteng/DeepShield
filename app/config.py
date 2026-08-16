import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def path_from_env(name: str, default: Path) -> Path:
    raw_value = os.getenv(name)
    path = Path(raw_value) if raw_value else default
    return path if path.is_absolute() else BASE_DIR / path


class BaseConfig:
    APP_NAME = "DeepShield"
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{BASE_DIR / 'instance' / 'deepshield.sqlite'}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "32")) * 1024 * 1024
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    PROCESSED_UPLOAD_FOLDER = BASE_DIR / "uploads" / "processed"
    COMMERCIAL_TEMP_FOLDER = BASE_DIR / "instance" / "commercial-media"
    DATASET_FOLDER = BASE_DIR / "dataset"
    MODEL_PATH = path_from_env("MODEL_PATH", BASE_DIR / "model" / "deepfake_detector.joblib")
    LOG_DIR = BASE_DIR / "logs"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    ALLOWED_AUDIO_EXTENSIONS = {"wav"}
    AUDIO_MAX_CONTENT_LENGTH = int(os.getenv("AUDIO_MAX_CONTENT_LENGTH_MB", "32")) * 1024 * 1024
    ALLOWED_VIDEO_EXTENSIONS = {"mp4"}
    VIDEO_MAX_CONTENT_LENGTH = int(os.getenv("VIDEO_MAX_CONTENT_LENGTH_MB", "100")) * 1024 * 1024
    VIDEO_MAX_DURATION_SECONDS = int(os.getenv("VIDEO_MAX_DURATION_SECONDS", "120"))
    API_KEY_HEADER = "X-API-Key"
    RISK_STRATEGY_VERSION = "rules-v1"
    REQUIRE_SECURE_SECRET = False
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_REFRESH_EACH_REQUEST = True
    PERMANENT_SESSION_LIFETIME = timedelta(
        minutes=int(os.getenv("SESSION_LIFETIME_MINUTES", "30"))
    )
    WTF_CSRF_ENABLED = True


class DevelopmentConfig(BaseConfig):
    DEBUG = True
    TESTING = False


class TestingConfig(BaseConfig):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False


class ProductionConfig(BaseConfig):
    DEBUG = False
    TESTING = False
    REQUIRE_SECURE_SECRET = True
    SESSION_COOKIE_SECURE = True


def config_by_name(config_name: str | None = None) -> type[BaseConfig]:
    env = config_name or os.getenv("FLASK_ENV") or os.getenv("FLASK_CONFIG", "development")
    configs = {
        "development": DevelopmentConfig,
        "testing": TestingConfig,
        "production": ProductionConfig,
    }
    try:
        return configs[env.strip().casefold()]
    except (AttributeError, KeyError) as error:
        raise ValueError(f"Unknown Flask configuration profile: {env!r}") from error
