"""Validate and consume the final, immutable output of a paper-only run."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from fidelity_eva.run_manifest import file_sha256
from fidelity_eva.system_behavior import behavior_review_scope
from fidelity_eva.system_ir import SystemFidelityResult, system_result_from_dict


@dataclass(frozen=True)
class PaperArtifact:
    path: str
    sha256: str
    paper_raw_sha256: str
    paper_extracted_sha256: str
    result: SystemFidelityResult
    metadata: dict[str, Any]


def load_paper_artifact(path: Path | str, paper: Path | str) -> PaperArtifact:
    target = Path(path).resolve()
    if target.is_dir():
        target = target / "paper_extraction.json"
    raw = target.read_bytes()
    value = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(value, dict) or value.get("analysis_mode") != "paper_only":
        raise ValueError("paper-artifact must be a final paper-only extraction artifact")
    if value.get("schema_version") != "1.0":
        raise ValueError("Unsupported paper-artifact schema version")
    if value.get("execution_complete") is not True or value.get("block_coverage_complete") is not True:
        raise ValueError("paper-artifact extraction and block coverage must be complete")
    paper_hash = file_sha256(Path(paper))
    if value.get("paper_sha256") != paper_hash:
        raise ValueError("paper-artifact belongs to different raw paper bytes")
    text_hash = value.get("extracted_text_sha256")
    if not isinstance(text_hash, str) or len(text_hash) != 64:
        raise ValueError("paper-artifact has no valid extracted-text fingerprint")
    if not isinstance(value.get("paper_system"), dict) or not isinstance(value.get("blocks"), list):
        raise ValueError("paper-artifact is missing its final paper system or blocks")
    result = system_result_from_dict(value)
    functions = {f.function_id: f for f in result.paper_system.functions}
    evidence = {e.evidence_id for e in result.paper_system.evidence}
    if len(functions) != len(result.paper_system.functions):
        raise ValueError("paper-artifact has duplicate function IDs")
    eligible = {identifier for identifier, function in functions.items()
                if behavior_review_scope(function)[0] != "excluded"}
    members: list[str] = []
    block_ids: set[str] = set()
    for block in result.blocks:
        if not block.block_id or block.block_id in block_ids:
            raise ValueError("paper-artifact has invalid or duplicate block IDs")
        block_ids.add(block.block_id)
        members.extend(block.function_ids)
        if not block.commitments:
            raise ValueError("paper-artifact has a block with no final commitments")
        commitment_ids: set[str] = set()
        for commitment in block.commitments:
            if not commitment.commitment_id or commitment.commitment_id in commitment_ids or not commitment.statement:
                raise ValueError("paper-artifact has invalid or duplicate commitment IDs")
            commitment_ids.add(commitment.commitment_id)
            if not commitment.evidence_ids or not set(commitment.evidence_ids) <= evidence:
                raise ValueError("paper-artifact commitment has missing paper evidence")
    if set(members) != eligible or len(members) != len(set(members)):
        raise ValueError("paper-artifact final blocks do not cover applicable functions exactly once")
    metadata = {key: value.get(key) for key in (
        "quality_status", "grounding_complete", "pending_function_ids", "unreviewed_function_ids",
        "unsupported_commitments", "pdf_page_limit", "text_backend", "issues", "evaluator",
    )}
    return PaperArtifact(str(target), hashlib.sha256(raw).hexdigest(), paper_hash,
                         text_hash, result, metadata)
