"""Input schema for taxonomy-based novelty evaluation."""

from typing import Optional

from pydantic import field_validator

from novelty_eva.schemas.common import StrictBaseModel, ensure_not_empty


class IdeaInput(StrictBaseModel):
    """Text input for evaluating a research idea."""

    idea_id: str
    title: Optional[str] = None
    problem_text: str
    solution_text: str

    @field_validator("idea_id", "problem_text", "solution_text")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)
