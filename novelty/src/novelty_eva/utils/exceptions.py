"""Custom exceptions for the novelty graph system."""


class NoveltyGraphError(Exception):
    """Base exception for the novelty graph system."""


class JsonStorageError(NoveltyGraphError):
    """Raised when JSON storage cannot be read or written."""


class JsonValidationError(NoveltyGraphError):
    """Raised when a JSON document fails schema validation."""


class DuplicateEntityError(NoveltyGraphError):
    """Raised when an entity ID already exists."""


class EntityNotFoundError(NoveltyGraphError):
    """Raised when an entity cannot be found."""


class GraphIntegrityError(NoveltyGraphError):
    """Raised when graph integrity checks fail."""


class LLMConfigurationError(NoveltyGraphError):
    """Raised when LLM configuration is incomplete."""


class LLMOutputParseError(NoveltyGraphError):
    """Raised when an LLM response cannot be parsed."""


class MatchingError(NoveltyGraphError):
    """Raised when matching cannot be completed."""
