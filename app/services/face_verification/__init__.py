from app.services.contracts import ModuleResult, unavailable_result


class FaceVerificationService:
    """Strictly 1:1 verification; identification is intentionally unsupported."""

    def verify(self, reference=None, capture=None) -> ModuleResult:
        return unavailable_result()
