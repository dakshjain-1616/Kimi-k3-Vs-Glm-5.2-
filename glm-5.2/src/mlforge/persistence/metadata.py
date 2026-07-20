"""Model metadata for mlforge — serializable metadata about a trained model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..utils import get_logger

logger = get_logger("persistence.metadata")

# Bump when the on-disk metadata format changes.
METADATA_VERSION = "1.0"


@dataclass
class ModelMetadata:
    """Serializable metadata describing a persisted model.

    Stored alongside the joblib pipeline as a JSON file.
    """

    model_name: str
    task_type: str
    metrics: Dict[str, float] = field(default_factory=dict)
    feature_info: Dict[str, Any] = field(default_factory=dict)
    training_stats: Dict[str, Any] = field(default_factory=dict)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str = METADATA_VERSION
    model_id: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    target: Optional[str] = None
    feature_names: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetadata":
        """Construct from a plain dict (ignores unknown keys)."""
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def generate_model_id(self) -> str:
        """Generate a deterministic model ID from name + timestamp."""
        safe_name = self.model_name.replace(" ", "_").lower()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.model_id = f"{safe_name}_{ts}"
        return self.model_id


__all__ = ["ModelMetadata", "METADATA_VERSION"]
