from app.services.contracts import ModuleResult, unavailable_result


class LivenessService:
    def check(self, capture=None) -> ModuleResult:
        return unavailable_result()
