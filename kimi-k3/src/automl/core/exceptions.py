"""Custom exceptions for the AutoML framework."""


class AutoMLError(Exception):
    """Base exception for all framework errors."""


class ConfigError(AutoMLError):
    """Raised when configuration is invalid or cannot be loaded."""


class ValidationError(AutoMLError):
    """Raised when dataset validation fails."""


class DetectionError(AutoMLError):
    """Raised when automatic dataset detection fails."""


class PipelineError(AutoMLError):
    """Raised when a pipeline stage fails."""


class ModelError(AutoMLError):
    """Raised for model training/loading errors."""


class InferenceError(AutoMLError):
    """Raised during inference (schema mismatch, missing model, etc.)."""
