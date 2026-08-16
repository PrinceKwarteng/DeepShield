import csv
from pathlib import Path

from flask import Blueprint, current_app, redirect, render_template, url_for

main_bp = Blueprint("main", __name__)


@main_bp.get("/")
def index():
    return render_template(
        "index.html",
        model_available=Path(current_app.config["MODEL_PATH"]).is_file(),
    )


@main_bp.get("/about")
def about():
    return render_template("about.html")


@main_bp.get("/contact")
def contact():
    return render_template("contact.html")


@main_bp.get("/commercial/")
def commercial_entry():
    """Preserve the historical commercial entry point."""

    return redirect(url_for("commercial.security_center"), code=308)


@main_bp.get("/health")
def health_check():
    return {"status": "ok", "service": "DeepShield"}


@main_bp.get("/ml-experiment-status")
def ml_experiment_status():
    """Read-only progress for the local resumable ML experiment."""
    status_file = Path(current_app.root_path).parent / "dataset" / "manifests" / "feature_cache" / "asvspoof2019_la_feature_extraction_progress.csv"
    counts = {"train_real": 0, "train_fake": 0, "validation_real": 0, "validation_fake": 0, "failures": 0}
    if status_file.exists():
        with status_file.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                if row.get("status") == "failed": counts["failures"] += 1
                elif row.get("status") == "ok":
                    key = f"{row.get('split')}_{row.get('label')}"
                    if key in counts: counts[key] += 1
    completed = sum(value for key, value in counts.items() if key != "failures")
    return {"active_task": "Extracting validation feature vectors" if completed < 50_224 else "Feature extraction complete", "completed": completed, "total": 50_224, "remaining": 50_224 - completed, "failures": counts["failures"], "splits": counts}
