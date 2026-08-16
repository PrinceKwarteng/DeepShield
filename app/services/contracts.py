from dataclasses import asdict, dataclass, field
from typing import Any


MODEL_NOT_AVAILABLE = "MODEL_NOT_AVAILABLE"


@dataclass(frozen=True)
class ModuleResult:
    available: bool
    status: str
    model_version: str | None = None
    outcome: str | None = None
    confidence: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def unavailable_result() -> ModuleResult:
    return ModuleResult(available=False, status=MODEL_NOT_AVAILABLE)
