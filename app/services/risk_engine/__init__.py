from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RiskResult:
    level: str | None
    score: float | None
    strategy_version: str
    status: str


class RuleBasedRiskEngine:
    """Versioned, conservative strategy without unvalidated production weights."""

    version = "rules-v1"

    def evaluate(self, evidence: dict[str, Any]) -> RiskResult:
        available = [value for value in evidence.values() if value.get("available")]
        if not available:
            return RiskResult(None, None, self.version, "INSUFFICIENT_EVIDENCE")
        adverse = {"deepfake", "no_match", "possible_spoof"}
        outcomes = {str(item.get("outcome", "")).lower() for item in available}
        level = "HIGH" if outcomes & adverse else "REVIEW_REQUIRED"
        return RiskResult(level, None, self.version, "EVALUATED")
