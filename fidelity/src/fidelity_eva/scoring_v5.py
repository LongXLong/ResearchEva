"""V5 function-to-block fidelity aggregation, promoted from the approved offline policy.

Pure saved-evidence scoring: no model, repository scan, call-graph traversal or
experiment/archive dependency. Frozen offline modules remain the parity oracle.
Semantic dispositions must be explicitly supplied and bound to the exact input;
production never loads the experiment-specific audit by block ID.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from typing import Any

POLICY_VERSION = "2026-11-05.equal-weight-absence-share.v5.2"
SCOPE_WEIGHTS = {"core": 1, "experimental": 1, "uncertain": 1}
BASE_SCORES = {"implemented": 1.0, "partially_implemented": 0.5,
               "insufficient_evidence": 0.25, "not_found": 0.0}
BLACK_THRESHOLD = 0.8
WHITE_THRESHOLD = 0.4



def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(item) for item in value)
    return value


def _rows(value: Any, label: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{label} must be a list of objects")
    return value


def _index(rows: list[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        identifier = row.get(key)
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{label} requires a nonempty {key}")
        if identifier in result:
            raise ValueError(f"duplicate {label} {identifier}")
        result[identifier] = row
    return result


class SavedFacts:
    """Only saved evidence packets are used; execution graph facts are not scored."""

    def __init__(self, data: dict[str, Any]):
        self.packets = _rows((data.get("run_metadata") or {}).get("source_evidence_packets"),
                             "source_evidence_packets")

    def evidence_issues(self, block_id: str, judgment: dict[str, Any],
                        uncertainties: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Penalize recorded necessary gaps, not the mere existence of a cut window.

        Candidate retrieval coverage does not certify that a missing range was
        necessary for the accepted judgment. Keep such uncertainty separate from
        penalties; never infer a new implementation gap from it.
        """
        evidence = judgment.get("execution_evidence") or {}
        issues = []
        notes = uncertainties if uncertainties is not None else []

        def uncertain(code: str, reason: str, **context: Any) -> None:
            note = {"type": "uncertainty", "code": code, "reason": reason,
                    "affects_score": False, **context}
            if note not in notes:
                notes.append(note)

        validation = evidence.get("validation_status")
        missing_validation = validation is None or (isinstance(validation, str) and not validation.strip())
        if missing_validation:
            uncertain("validation_record_missing", "saved evidence validation status is missing; no validation penalty and no accepted verdict inferred")
        elif validation == "pending":
            uncertain("validation_pending", "validation is pending, not failed; no validation penalty and no accepted verdict inferred")
        elif validation != "accepted":
            issues.append({"type": "evidence", "factor": 0.5,
                           "reason": f"validation_status {validation}"})
        cut = False
        short = (evidence.get("evidence_range_insufficient") is True
                 or evidence.get("evidence_range_sufficient") is False)
        if evidence.get("source_truncated") is True or evidence.get("truncated") is True:
            uncertain("truncation_without_required_gap", "truncation flag alone does not establish a necessary evidence gap")
        refs = [*_rows(judgment.get("code_references"), "code_references"),
                *_rows(evidence.get("code_references"), "execution_evidence.code_references")]
        call_roles = {"call", "caller", "entry", "entry_point", "reachability"}
        cited_roles: dict[tuple[str, str], set[str]] = defaultdict(set)
        for ref in refs:
            if ref.get("component_id") and ref.get("evidence_id"):
                key = (ref["component_id"], ref["evidence_id"])
                roles = cited_roles[key]  # Untyped duplicates do not override explicit roles.
                if ref.get("role"):
                    roles.add(ref["role"])
        call_cited = {key for key, roles in cited_roles.items() if roles and roles <= call_roles}
        cited = set(cited_roles) - call_cited
        function_components = {cid for cid, _ in cited}
        call_components = {cid for cid, _ in call_cited} - function_components
        owner, batch = judgment["commitment_id"], evidence.get("review_batch_id")
        required_gaps = []
        for packet in self.packets:
            if packet.get("subject_id") != block_id:
                continue
            if batch and packet.get("review_batch_id") != batch:
                continue
            targets = packet.get("target_commitment_ids")
            if targets is not None and owner not in targets:
                continue
            if not batch and packet.get("review_batch_id"):
                uncertain("review_batch_unknown", "cannot associate a saved review batch with the current judgment",
                          review_batch_id=packet["review_batch_id"])
                continue
            for row in _rows(packet.get("offered"), "packet.offered"):
                bindings = _rows(row.get("evidence_bindings"), "evidence_bindings")
                owned_bindings = [b for b in bindings if b.get("block_id") == block_id
                                  and b.get("commitment_id") == owner]
                owned = bool(owned_bindings)
                if bindings and not owned:
                    continue
                used = (row.get("component_id"), row.get("code_evidence_id")) in cited
                if row.get("truncated") is not True or not (used or owned):
                    continue
                row_key = (row.get("component_id"), row.get("code_evidence_id"))
                binding_roles = {b["role"] for b in owned_bindings if b.get("role")}
                call_bound = binding_roles and binding_roles <= call_roles
                explicit_function_role = any(role not in call_roles for role in cited_roles.get(row_key, set()))
                if row_key in call_cited or (call_bound and not explicit_function_role):
                    uncertain("call_evidence_not_scored", "call-only evidence does not participate in fidelity scoring",
                              component_id=row.get("component_id"), evidence_id=row.get("code_evidence_id"))
                    continue
                required_binding = any(b.get("candidate_only") is False
                                       and b.get("role") not in call_roles for b in owned_bindings)
                if row.get("complete_source_required") is True and (used or required_binding):
                    cut = True
                    required_gaps.append({"component_id": row.get("component_id"),
                                          "evidence_id": row.get("code_evidence_id"),
                                          "basis": "complete source explicitly required for used evidence"})
                else:
                    uncertain("truncation_without_required_gap", "cut evidence window has no confirmed necessary gap",
                              component_id=row.get("component_id"), evidence_id=row.get("code_evidence_id"),
                              source_role=row.get("source_role"), source_unit_kind=row.get("source_unit_kind"),
                              complete_source_required=row.get("complete_source_required"), cited=used)
            for coverage in _rows(packet.get("commitment_coverage"), "commitment_coverage"):
                if coverage.get("block_id") != block_id or coverage.get("commitment_id") != owner:
                    continue
                if coverage.get("truncated_component_ids"):
                    uncertain("coverage_truncation_only", "coverage truncation alone does not establish a necessary evidence gap",
                              component_ids=sorted(coverage["truncated_component_ids"]))
                for question in _rows(coverage.get("question_delivery"), "question_delivery"):
                    if (question.get("block_id", block_id) != block_id
                            or question.get("commitment_id", owner) != owner):
                        continue
                    if not (question.get("has_required_evidence") is True
                            and question.get("delivery_complete") is False):
                        continue
                    candidate = question.get("candidate_only", coverage.get("candidate_only")) is True
                    missing = {cid for cid, ranges in (question.get("missing_line_ranges") or {}).items() if ranges}
                    for key in ("unavailable_component_ids", "incomplete_component_ids", "deferred_component_ids"):
                        missing.update(question.get(key) or [])
                    required_ids = set(question.get("required_component_ids") or [])
                    if required_ids:
                        missing.intersection_update(required_ids)
                    roles = question.get("required_roles") or {}
                    missing = {cid for cid in missing if cid not in call_components
                               and (not roles.get(cid) or not set(roles[cid]) <= call_roles)}
                    if not candidate and missing:
                        short = True
                        required_gaps.append({"question_id": question.get("question_id"),
                                              "component_ids": sorted(missing),
                                              "basis": "non-candidate required evidence has recorded missing material"})
                    else:
                        uncertain("candidate_delivery_gap" if candidate else "required_delivery_unconfirmed",
                                  "delivery metadata does not confirm a necessary gap for the current judgment",
                                  question_id=question.get("question_id"), component_ids=sorted(missing))
        if cut:
            issues.append({"type": "evidence", "factor": 0.7, "reason": "required evidence source truncated",
                           "required_gaps": required_gaps})
        if short:
            issues.append({"type": "evidence", "factor": 0.7, "reason": "required evidence range insufficient",
                           "required_gaps": required_gaps})
        return issues


def _conflicts(data: dict[str, Any], mapping: dict[str, Any], function_ids: set[str]) -> list[dict[str, str]]:
    conflicts = []
    if mapping.get("semantic_status") == "inconsistent":
        conflicts.append({"source": "block.semantic_status", "reason": "recorded paper-code inconsistency"})
    for check in _rows(mapping.get("core_gap_checks"), "core_gap_checks"):
        if check.get("kind") == "contradiction" and check.get("validation_status") == "accepted":
            conflicts.append({"source": "core_gap_checks", "reason": str(check.get("gap") or "accepted contradiction")})
    for function in _rows(data.get("function_mappings"), "function_mappings"):
        if function.get("function_id") not in function_ids:
            continue
        if function.get("semantic_status") == "inconsistent":
            conflicts.append({"source": f"function:{function['function_id']}", "reason": "recorded paper-code inconsistency"})
        for check in _rows(function.get("behavior_checks"), "behavior_checks"):
            if check.get("status") == "contradicted" and check.get("proof_basis") == "observed_conflict":
                conflicts.append({"source": str(check.get("requirement_ref") or function["function_id"]),
                                  "reason": str(check.get("reason") or "recorded observed conflict")})
    return conflicts


def score_level(adjusted: float | None, conflicts: list[Any]) -> tuple[str | None, list[str]]:
    """Numeric candidate level; semantic white gates can further qualify it."""
    if conflicts:
        return "white", ["Existing records confirm a paper-code conflict."]
    if adjusted is None:
        return None, ["No scorable functions; unreviewed items are not treated as missing. Score and grade remain empty."]
    if adjusted < WHITE_THRESHOLD:
        return "white", ["adjusted_score < 0.4。"]
    if adjusted >= BLACK_THRESHOLD:
        return "black", ["adjusted_score >= 0.8; functions receive equal weight. Core or required flags do not gate the grade."]
    return "half", ["0.4 <= adjusted_score < 0.8。"]


def _aggregate_result(value: Any, *, facts_type: type[SavedFacts] = SavedFacts) -> dict[str, Any]:
    """Pure scoring API accepting a result dictionary or dataclass-based result.

    An equivalent intermediate object needs functions, block commitments and judgments.
    No input statuses, evidence, task states or other original fields are mutated.
    """
    data = _plain(value)
    if not isinstance(data, dict):
        raise ValueError("input must be a result object")
    paper = data.get("paper_system") or {}
    functions = _index(_rows(paper.get("functions", data.get("functions")), "functions"),
                       "function_id", "paper function")
    blocks = _index(_rows(data.get("blocks"), "blocks"), "block_id", "block")
    mapping_rows = data.get("block_mappings")
    if mapping_rows is None:
        mapping_rows = [block for block in blocks.values() if "commitment_judgments" in block]
    mappings = _index(_rows(mapping_rows, "block_mappings"), "block_id", "block mapping")
    if set(mappings) - set(blocks):
        raise ValueError("block mapping has no corresponding block metadata")
    facts = facts_type(data)
    scored_blocks = []
    for block_id, block in blocks.items():
        mapping = mappings.get(block_id, {})
        commitments = _index(_rows(block.get("commitments"), "commitments"), "commitment_id", "commitment")
        judgments = _index(_rows(mapping.get("commitment_judgments"), "commitment_judgments"),
                           "commitment_id", "judgment")
        if set(judgments) - set(commitments):
            raise ValueError(f"{block_id}: judgment has no corresponding commitment")
        details = []
        for owner, commitment in commitments.items():
            judgment = judgments.get(owner, {"commitment_id": owner, "status": "not_reviewed"})
            status = judgment.get("status", "not_reviewed")
            if status not in {*BASE_SCORES, "not_reviewed"}:
                raise ValueError(f"{block_id}/{owner}: unsupported status {status!r}")
            function_id = commitment.get("function_id")
            function = functions.get(function_id)
            if function is None:
                raise ValueError(f"{block_id}/{owner}: missing paper function metadata for {function_id!r}")
            scope, required = function.get("scope_status", "core"), function.get("required", True)
            if scope not in SCOPE_WEIGHTS or not isinstance(required, bool):
                raise ValueError(f"{function_id}: scope_status must be core/experimental/uncertain and required must be boolean")
            # Scope and required are retained for diagnostics only.
            weight = SCOPE_WEIGHTS[scope]
            detail = {"commitment_id": owner, "function_id": function_id,
                      "function_name": function.get("name", ""), "status": status,
                      "scope_status": scope, "required": required,
                      "critical": scope == "core" or required, "weight": weight,
                      "included": status != "not_reviewed", "base_score": None,
                      "evidence_factor": None, "execution_factor": 1.0,
                      "final_score": None, "evidence_penalties": [],
                      "execution_penalties": [], "penalties": [], "evidence_uncertainties": []}
            if detail["included"]:
                evidence_penalties = facts.evidence_issues(block_id, judgment, detail["evidence_uncertainties"])
                evidence_factor = min([1.0, *(issue["factor"] for issue in evidence_penalties)])
                for issue in evidence_penalties:
                    issue["selected"] = issue["factor"] == evidence_factor
                # Saved call diagnostics remain available, but are not a scoring input.
                activation = {"state": "not_scored", "factor": 1.0,
                              "reason": "call relationships do not participate in fidelity scoring"}
                execution_penalties = []
                base = BASE_SCORES[status]
                detail.update(base_score=base, evidence_factor=evidence_factor,
                              execution_factor=1.0,
                              final_score=base * evidence_factor,
                              evidence_penalties=evidence_penalties,
                              execution_penalties=execution_penalties,
                              penalties=evidence_penalties + execution_penalties,
                              execution_state=activation["state"], execution_facts=activation)
            else:
                detail["exclusion_reason"] = "not_reviewed does not enter weighted sums"
            details.append(detail)
        included = [d for d in details if d["included"]]
        critical = [d for d in details if d["critical"]]
        denominator = sum(d["weight"] for d in included)
        raw = math.fsum(d["base_score"] * d["weight"] for d in included) / denominator if denominator else None
        adjusted = math.fsum(d["final_score"] * d["weight"] for d in included) / denominator if denominator else None
        missing = [d["function_id"] for d in critical if d["status"] == "not_found"]
        critical_unreviewed = [d["function_id"] for d in critical if d["status"] == "not_reviewed"]
        shortfalls = [d["function_id"] for d in critical if d["final_score"] is None or d["final_score"] < BLACK_THRESHOLD]
        conflicts = _conflicts(data, mapping, {d["function_id"] for d in details})
        level, reasons = score_level(adjusted, conflicts)
        for d in included:
            if d["penalties"]:
                reasons.append(f"{d['commitment_id']}: " + "; ".join(p["reason"] for p in d["penalties"]))
        scored_blocks.append({"block_id": block_id, "block_name": block.get("name", ""),
                              "score": adjusted, "raw_score": raw, "adjusted_score": adjusted,
                              "level": level, "function_count": len(details),
                              "scored_function_count": len(included),
                              "not_reviewed_count": len(details) - len(included),
                              "implemented_count": sum(d["status"] == "implemented" for d in details),
                              "missing_count": sum(d["status"] == "not_found" for d in details),
                              "weight_sum": denominator, "critical_missing": missing,
                              "critical_unreviewed": critical_unreviewed,
                              "critical_shortfalls": shortfalls, "conflicts": conflicts,
                              "original_execution_status": mapping.get("execution_status", "not_scheduled"),
                              "reasons": reasons, "details": details})
    return {"schema_version": 1, "policy_version": POLICY_VERSION,
            "policy": {"scope_weights": SCOPE_WEIGHTS.copy(), "required_minimum_weight": 1,
                       "base_scores": BASE_SCORES.copy(), "black_threshold": BLACK_THRESHOLD,
                       "white_threshold": WHITE_THRESHOLD,
                       "formula": "base_score * evidence_factor",
                       "evidence_factors": {"accepted": 1.0, "non_accepted": 0.5, "incomplete": 0.7},
                       "execution_factors": {"not_scored": 1.0}, "execution_scoring": False,
                       "truncation": "only confirmed necessary evidence gaps affect the score; other truncation is uncertainty",
                       "not_reviewed": "excluded from sums; no scope or required veto",
                       "critical_gating": False,
                       "all_unreviewed": "null score and level unless a recorded conflict forces white"},
            "new_model_requests": 0, "blocks": scored_blocks}


def _input_fingerprint(data: dict[str, Any]) -> str:
    content = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def bind_semantic_audit(data: dict[str, Any], source_sha256: str,
                       audit: dict[str, Any], provenance: dict[str, str]) -> dict[str, Any]:
    """Bind existing reviewed dispositions by input hash, never by block ID alone.

    The file caller verifies the raw input/audit hashes before binding. The pure
    API also checks the complete input fingerprint and the saved judgments/gaps.
    """
    rows = [row for row in _rows(audit.get("blocks"), "audit.blocks")
            if (row.get("source") or {}).get("sha256") == source_sha256]
    return {"input_fingerprint": _input_fingerprint(data), "source_sha256": source_sha256,
            "provenance": dict(provenance), "blocks": _plain(rows)}


def _reviewed_blocks(data: dict[str, Any], context: dict[str, Any] | None,
                     blocks: dict[str, Any], mappings: dict[str, Any]) -> dict[str, Any]:
    if context is None:
        return {}
    if context.get("input_fingerprint") != _input_fingerprint(data):
        raise ValueError("semantic audit input fingerprint mismatch")
    reviewed = _index(_rows(context.get("blocks"), "bound audit.blocks"), "block_id", "audited block")
    for block_id, row in reviewed.items():
        if block_id not in blocks or row.get("category") not in {"A", "B", "C", "D", "E"}:
            raise ValueError("invalid audited block identity or category")
        if (row.get("source") or {}).get("sha256") != context.get("source_sha256"):
            raise ValueError("semantic audit source hash mismatch")
        mapping = mappings.get(block_id, {})
        commitments = {c["commitment_id"]: c for c in blocks[block_id].get("commitments", [])}
        judgments = {j["commitment_id"]: j for j in mapping.get("commitment_judgments", [])}
        audited = _index(_rows(row.get("function_evidence"), "audit.function_evidence"),
                         "commitment_id", "audited judgment")
        if set(audited) != set(commitments):
            raise ValueError("semantic audit commitment set mismatch")
        for owner, saved in audited.items():
            judgment = judgments.get(owner, {})
            if (saved.get("function_id") != commitments[owner].get("function_id")
                    or saved.get("saved_status") != judgment.get("status", "not_reviewed")
                    or saved.get("validation_status") != (judgment.get("execution_evidence") or {}).get("validation_status")):
                raise ValueError("semantic audit saved judgment mismatch")
        checks = [c for c in mapping.get("core_gap_checks", [])
                  if c.get("kind") == "absence" and c.get("validation_status") == "accepted"]
        if checks != row.get("accepted_absence_checks", []):
            raise ValueError("semantic audit accepted absence checks mismatch")
    return reviewed


def _white_fact_gate(level: str | None, reasons: list[str], details: list[dict[str, Any]],
                     conflicts: list[dict[str, Any]], mapping: dict[str, Any],
                     audit: dict[str, Any] | None) -> tuple[str | None, list[str], dict[str, Any]]:
    """Apply the frozen semantic audit only to white candidates; never grant black.

    An E white is explicitly provisional: partial negative facts exist, but the
    unresolved functions do not constitute confirmed absence. Without a reviewed
    disposition, absence facts need separate semantic review; a low score alone
    is left unscored rather than converted into an absence finding.
    """
    if level != "white":
        return level, reasons, {}
    nf_owners = {d["commitment_id"] for d in details if d["status"] == "not_found"}
    absence = [c for c in mapping.get("core_gap_checks", [])
               if c.get("kind") == "absence" and c.get("validation_status") == "accepted"
               and c.get("commitment_id") in nf_owners]
    gate = {"status": "pending_review", "confirmed": None,
            "accepted_absence_check_ids": [c.get("check_id") for c in absence],
            "scope": "saved reviewed candidate scope only; no new repository-wide absence proof"}
    extra: dict[str, Any] = {"white_fact_gate": gate, "review_required": False}
    if conflicts:
        gate.update(status="recorded_conflict", confirmed=True)
        return level, reasons, extra
    if audit:
        category, recommendation = audit["category"], audit["recommendation"]
        extra["semantic_audit_category"] = category
        extra["semantic_audit_basis"] = audit["basis"]
        extra["semantic_audit_caveat"] = audit.get("caveat", "")
        states = {d["status"] for d in details}
        if category == "D":
            if states != {"insufficient_evidence"} or nf_owners or absence:
                raise ValueError("D disposition requires pure uncertainty without absence facts")
            if recommendation not in {"half", "unscored"}:
                raise ValueError("D disposition must be a reviewed half or unscored recommendation")
            level = "half" if recommendation == "half" else None
            gate.update(status="no_confirmed_absence_or_conflict", confirmed=False,
                        disposition=recommendation)
            reasons = ["Below the white score threshold, but no absence or conflict is confirmed; retain the existing semantic audit judgment.", audit["basis"]]
            if level is None:
                extra["unscored_reason"] = "insufficient_target_source_for_correspondence"
            return level, reasons, extra
        if category in {"B", "C"}:
            if not nf_owners or not absence or "insufficient_evidence" in states:
                raise ValueError("B/C white requires saved absence facts without unresolved uncertainty")
            gate.update(status="supported_absence_within_reviewed_scope", confirmed=True)
            return level, [*reasons, audit["basis"]], extra
        if category != "E" or not nf_owners or not absence or "insufficient_evidence" not in states:
            raise ValueError("mixed pending review requires both absence facts and uncertainty")
        gate.update(status="mixed_uncertainty_pending_review", confirmed=None)
        extra["review_required"] = True
        return level, [*reasons, "white is a provisional numerical grade; overall absence awaits review. Unconfirmed items are not equivalent to not_found.", audit["basis"]], extra
    if absence:
        # Saved absence of some functions is factual, but is not itself a new
        # judgment that the entire low-scoring block is semantically white.
        extra["review_required"] = True
        return level, [*reasons, "Local absence is established, but the block-level white interpretation awaits independent audit."], extra
    gate.update(status="no_confirmed_absence_or_conflict", confirmed=False, disposition="unscored")
    extra.update(review_required=True, unscored_reason="low_score_without_verified_negative_facts")
    return None, ["The low score lacks verified absence or conflict evidence; withhold the white judgment while retaining the numerical score."], extra


def _completed_without_location(mapping: dict[str, Any], details: list[dict[str, Any]]) -> bool:
    """No experiment label or deletion manifest is an input to this decision.

    Free-form execution prose can describe missing evidence, so it is not a
    source anchor. Retain uncertainty; this predicate does not prove absence.
    """
    if mapping.get("execution_status") != "completed" or mapping.get("missing_stages"):
        return False
    if not details or any(not d["included"] for d in details):
        return False
    if any(d["status"] not in {"not_found", "insufficient_evidence"} for d in details):
        return False
    if any(mapping.get(k) for k in ("code_locations", "code_references", "entry_points")):
        return False
    judgments = mapping.get("commitment_judgments") or []
    for judgment in judgments:
        evidence = judgment.get("execution_evidence") or {}
        if judgment.get("code_references") or evidence.get("code_references"):
            return False
        # A bare symbol is often the paper's function name or a PF identifier,
        # including in judgments explicitly stating no source was supplied.
        # Require a source anchor before treating it as a located implementation.
        if evidence.get("function_component_id") or evidence.get("function_path"):
            return False
    return True


def rescore_result(value: Any, *, semantic_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _plain(value)
    result = _aggregate_result(data)
    blocks = _index(_rows(data.get("blocks"), "blocks"), "block_id", "block")
    mappings = data.get("block_mappings")
    if mappings is None:
        mappings = [b for b in blocks.values() if "commitment_judgments" in b]
    mappings = _index(_rows(mappings, "block_mappings"), "block_id", "block mapping")
    reviewed = _reviewed_blocks(data, semantic_audit, blocks, mappings)
    for block in result["blocks"]:
        mapping = mappings.get(block["block_id"], {})
        candidate = block["level"]
        if (candidate in {"black", "half"} and block["missing_count"] >= 2
                and 3 * block["missing_count"] >= block["function_count"]
                and any(check.get("kind") == "absence" and check.get("validation_status") == "accepted"
                        for check in mapping.get("core_gap_checks", []))):
            candidate = "white"
            block["absence_share_override"] = True
            block["reasons"].append(
                f"Accepted absence evidence exists: {block['missing_count']}/{block['function_count']} commitments are "
                "not_found, meeting the minimum of two and at least one third; candidate grade changed to white.")
        level, reasons, fields = _white_fact_gate(
            candidate, block["reasons"], block["details"], block["conflicts"],
            mapping, reviewed.get(block["block_id"]))
        # Extend only the formerly unscored branch. Confirmed conflicts/absence,
        # existing D-half correspondence, and E pending whites retain V5 handling.
        if (candidate == "white" and level is None
                and block["score"] is not None and block["score"] < WHITE_THRESHOLD
                and _completed_without_location(mapping, block["details"])):
            level = "white"
            gate = fields["white_fact_gate"]
            gate.update(status="implementation_not_located", confirmed=False,
                        disposition="white", basis="completed_review_without_located_implementation")
            fields.pop("unscored_reason", None)
            fields.update(evidence_insufficient=any(d["status"] == "insufficient_evidence" for d in block["details"]),
                          review_required=True)
            reasons = [
                "adjusted_score < 0.4; verification completed without locating any corresponding implementation. Assigned white under the supplementary rule.",
                "Original verification status and insufficient-evidence flags retained.",
            ]
        block.update(level=level, reasons=reasons, **fields)
    result["policy_version"] = POLICY_VERSION
    result["policy"].update(
        absence_share_override={"minimum_not_found": 2, "minimum_fraction": "1/3",
                                "denominator": "all block commitments", "requires_accepted_absence": True},
        evidence_factors={"accepted": 1.0, "non_accepted": 0.5, "missing_validation": 1.0,
                          "pending_validation": 1.0, "incomplete": 0.7},
        validation_policy="missing/pending is uncertainty; explicit failure and necessary gaps retain V5 penalties",
        white_fact_gate="retain frozen V5 decisions; completed low-score review without located implementation can be white with uncertainty",
        unlocated_white={"maximum_score_exclusive": WHITE_THRESHOLD, "requires_completed_review": True,
                         "requires_all_commitments_reviewed": True, "requires_no_implementation_location": True,
                         "absence_confirmed": False, "uses_mutation_labels": False},
    )
    result["semantic_audit"] = (semantic_audit or {}).get("provenance")
    return result
