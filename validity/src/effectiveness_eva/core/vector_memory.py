"""Retrieve validation facets from the public, pooled evaluation vectors."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct

from .contracts import EVALUATION_DIMENSIONS
from .domain_names import DOMAIN_PATHS


VERSION = "aggregate-facets-v1"
GENERAL_DOMAIN_ID = "cs_general_evaluation"
# Row order is fixed for this format. No original record IDs are distributed.
DOMAINS = tuple(sorted(DOMAIN_PATHS))
TYPES = ("method", "learning", "system", "architecture", "compiler_pl", "se_tool",
         "attack", "defense", "measurement", "dataset", "hci_system", "hci_study", "formal", "graphics")
FACETS = tuple(subtype for _, subtype in EVALUATION_DIMENSIONS)
_ROOT = Path(__file__).resolve().parents[1]
LTM_DIR = _ROOT / "long_term_memory"  # wheel
if not LTM_DIR.is_dir():
    LTM_DIR = _ROOT.parents[1] / "long_term_memory"  # source tree


def _matrix(path: Path, keys: tuple[str, ...]) -> dict[str, tuple[float, ...]]:
    """Read headerless little-endian float32 rows and fail early on invalid vectors."""
    row = struct.Struct(f"<{len(FACETS)}f")
    if not path.is_file() or path.stat().st_size != len(keys) * row.size:
        raise ValueError(f"Missing or incorrectly sized vector file {path.name}. Restore the release files.")
    result = {}
    for key, values in zip(keys, row.iter_unpack(path.read_bytes()), strict=True):
        if not all(0 <= v <= 1 for v in values) or not math.isclose(math.hypot(*values), 1, abs_tol=1e-5):
            raise ValueError(f"Invalid vector in {path.name}")
        result[key] = values
    return result


# Only the query is tokenized at runtime. These are broad English cues for
# the public plan schema. They contain no extracted terms from individual records.
_CUES = {
    "task_success": r"success\w*|complete\w*|task\w*|solv\w*|reward\w*",
    "correctness": r"correct\w*|valid\w*|equivalen\w*|sound\w*|proof\w*|verif\w*",
    "case_study": r"case\w*|example\w*|qualitative|visuali\w*",
    "characterization": r"measurement\w*|characteri\w*|distribution\w*|failure\w*|diagnos\w*",
    "accuracy": r"accura\w*|error\w*|precision|recall|rank\w*|classif\w*|f1|auc|ndcg",
    "performance": r"speed\w*|faster|latenc\w*|delay\w*|throughput|runtime|efficien\w*",
    "cost": r"overhead\w*|cost\w*|energy|budget\w*|memor\w*|resources?",
    "robustness": r"robust\w*|perturb\w*|noise|noisy|corrupt\w*|stabil\w*|resilien\w*",
    "generalization": r"generaliz\w*|transfer\w*|unseen|zero.shot|out.of.distribution",
    "scalability": r"scal\w*|capacity|large.scale|concurren\w*",
    "usability": r"users?|participants?|usabil\w*|human\w*|interaction\w*",
    "security_privacy": r"privacy|secur\w*|safety|leakage|confidential\w*",
    "data_quality": r"annotations?|label\w*|duplicates?|curation|data quality",
    "module_contribution": r"ablat\w*|modules?|components?|mechanisms?",
    "parameter_sensitivity": r"sensitiv\w*|hyperparameters?|parameters?|thresholds?",
}


def _query(text: str) -> tuple[float, ...]:
    text = text.lower().replace("_", " ")
    values = [math.log1p(len(re.findall(r"\b(?:" + _CUES[key] + r")\b", text))) for key in FACETS]
    norm = math.hypot(*values) or 1
    return tuple(value / norm for value in values)


def _rank(values, limit):
    """Order positive facets by weight, breaking ties in schema order."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    return [FACETS[i] for i in order if values[i] > 0][:limit]


@dataclass(frozen=True)
class VectorMemory:
    claims: dict[str, tuple[float, ...]]
    profiles: dict[str, tuple[float, ...]]
    patterns: dict[str, tuple[float, ...]]
    facets: dict[str, tuple[float, ...]]

    def taxonomy(self) -> list[dict]:
        return [{"domain_id": domain, "domain_path": DOMAIN_PATHS[domain]} for domain in DOMAINS]

    def candidates(self, text: str, domain: str, limit: int = 8) -> list[dict]:
        """Combine query relevance with the routed domain and a general prior."""
        query = _query(text)
        weights = []
        for i, facet in enumerate(FACETS):
            affinity = sum(a * b for a, b in zip(query, self.facets[facet]))
            prior = 0.75 * self.claims[domain][i] + 0.25 * self.claims[GENERAL_DOMAIN_ID][i]
            weights.append(0.5 * query[i] + 0.25 * affinity + 0.25 * prior)
        return [{"claim_id": "facet_" + facet, "domain_id": domain, "facet": facet}
                for facet in _rank(weights, limit)]

    def contribution_patterns(self) -> list[dict]:
        return [{"type_id": key, "facets": _rank(row, 6)} for key, row in self.patterns.items()]

    def domain_profile(self, domain: str) -> dict:
        return {"domain": DOMAIN_PATHS[domain], "facets": _rank(self.profiles[domain], 5)}

    def selected_schemas(self, dimensions: list[dict]) -> list[dict]:
        selected = {(d.get("dimension_type"), d.get("dimension_subtype")) for d in dimensions}
        return [{"schema_id": "facet_" + key, "dimension_type": kind, "dimension_subtype": key}
                for kind, key in EVALUATION_DIMENSIONS if (kind, key) in selected and key in self.facets]


def resolve_memory(directory: Path = LTM_DIR) -> VectorMemory:
    return VectorMemory(
        _matrix(directory / "claims.f32", DOMAINS),
        _matrix(directory / "profiles.f32", DOMAINS),
        _matrix(directory / "patterns.f32", TYPES),
        _matrix(directory / "facets.f32", FACETS),
    )
