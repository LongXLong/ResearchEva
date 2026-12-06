"""Shared schemas and enums."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictBaseModel(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class Evidence(StrictBaseModel):
    """Paper-level evidence for a node."""

    paper_id: str
    title: Optional[str] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    source_location: Optional[str] = None
    quote: Optional[str] = None

    @field_validator("paper_id")
    @classmethod
    def id_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("paper_id cannot be empty")
        return value

    @field_validator("title", "venue", "source_location", "quote")
    @classmethod
    def trim_optional(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() if isinstance(value, str) else value

    @field_validator("year")
    @classmethod
    def year_reasonable(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and not 1800 <= value <= 2100:
            raise ValueError("year must be between 1800 and 2100")
        return value


class EvidenceInstance(Evidence):
    """Evidence tied to a specific contribution unit."""

    contribution_id: str

    @field_validator("contribution_id")
    @classmethod
    def contribution_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("contribution_id cannot be empty")
        return value


def ensure_not_empty(value: str, field_name: str) -> str:
    """Trim a required string and reject emptiness."""
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} cannot be empty")
    return value


def ensure_updated_after_created(created_at: datetime, updated_at: datetime) -> None:
    """Validate timestamp ordering."""
    if updated_at < created_at:
        raise ValueError("updated_at cannot be earlier than created_at")
