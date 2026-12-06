"""LLM JSON output parser."""

import json
import re

from pydantic import BaseModel, ValidationError

from novelty_eva.utils.exceptions import LLMOutputParseError


class LLMJsonParser:
    """Parse the first complete pure or fenced JSON document into Pydantic models."""

    def load_json(self, content: str) -> object:
        """Return the first complete JSON value from a model response."""
        candidate = self._extract_json(content)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise LLMOutputParseError(f"Cannot parse LLM JSON: {exc}; output={content[:300]!r}") from exc

    def parse_model(self, content: str, model_type: type[BaseModel]) -> BaseModel:
        data = self.load_json(content)
        try:
            return model_type.model_validate(data)
        except ValidationError as exc:
            raise LLMOutputParseError(f"LLM JSON failed {model_type.__name__} validation: {exc}; output={content[:300]!r}") from exc

    def _extract_json(self, content: str) -> str:
        text = content.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
        candidate = fenced.group(1).strip() if fenced else text
        start = next((index for index, char in enumerate(candidate) if char in "[{"), -1)
        if start >= 0:
            try:
                _, end = json.JSONDecoder().raw_decode(candidate, start)
                return candidate[start:end]
            except json.JSONDecodeError:
                pass
        raise LLMOutputParseError(f"No JSON object found in LLM output: {content[:300]!r}")
