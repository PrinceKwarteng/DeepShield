from flask import Blueprint, render_template

commercial_bp = Blueprint("commercial", __name__)


@commercial_bp.get("/")
def security_center():
    return render_template("commercial/security_center.html")
