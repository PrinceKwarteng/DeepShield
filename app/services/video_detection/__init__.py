from app.services.contracts import ModuleResult, unavailable_result


class VideoDetectionService:
    """Boundary for future validated frame and temporal inference."""

    def analyze(self, media_path=None) -> ModuleResult:
        return unavailable_result()
