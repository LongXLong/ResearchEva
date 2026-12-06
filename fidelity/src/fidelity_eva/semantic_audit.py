"""Independent semantic review annotations; never rewrite evaluator checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fidelity_eva.models import to_plain
from fidelity_eva.system_ir import SemanticAuditRecord


DIMENSIONS = ("paper_entailment", "responsibility_binding", "counterexample_validity")
VERDICTS = {"supported", "rejected", "uncertain", "not_assessed"}
COUNTEREXAMPLE_FIELDS = ("inputs", "preconditions", "entry_path", "expected_behavior", "observed_behavior", "assumptions")


def audit_targets(result):
    from fidelity_eva.execution_state import flow_scope
    checks = {check.requirement_ref: check for mapping in result.function_mappings for check in mapping.behavior_checks}
    evidence = {item.evidence_id: item for item in result.paper_system.evidence}
    functions = {item.function_id: item for item in result.paper_system.functions}
    rows = []
    for requirement in result.behavior_requirements:
        if requirement.scope_decision == "excluded":
            continue
        check = checks.get(requirement.requirement_ref)
        rows.append({"target_type": "behavior_requirement", "target_id": requirement.requirement_ref,
                     "paper_subject": to_plain(requirement), "paper_context": to_plain(functions.get(requirement.function_id)),
                     "paper_evidence": [to_plain(evidence[ref]) for ref in requirement.paper_evidence_ids if ref in evidence],
                     "model_judgment": to_plain(check),
                     "counterexample_required": bool(check and check.status == "contradicted")})
    for relation in result.paper_system.relations:
        if flow_scope(relation, result.paper_system)[0] == "excluded":
            continue
        mapping = next((item for item in result.flow_mappings if item.relation_id == relation.relation_id), None)
        rows.append({"target_type": "paper_relation", "target_id": relation.relation_id,
                     "paper_subject": to_plain(relation), "model_judgment": to_plain(mapping),
                     "paper_evidence": [to_plain(evidence[ref]) for ref in relation.evidence_ids if ref in evidence],
                     "counterexample_required": False})
    if not result.run_metadata.get("run_manifest", {}).get("config", {}).get("detailed_review", bool(result.function_mappings)):
        for block in result.blocks:
            mapping = next((item for item in result.block_mappings if item.block_id == block.block_id), None)
            rows.append({"target_type": "paper_block", "target_id": block.block_id,
                         "paper_subject": to_plain(block), "model_judgment": to_plain(mapping),
                         "paper_evidence": [to_plain(evidence[ref]) for ref in block.evidence_ids if ref in evidence],
                         "counterexample_required": False})
    for row in rows:
        subject_id = row["paper_subject"].get("function_id", row["target_id"])
        packets = [packet for packet in result.run_metadata.get("source_evidence_packets", [])
                   if packet.get("subject_id") == subject_id]
        row["submitted_packets"] = deepcopy(packets)
        binding = [result.run_metadata.get("run_id"), result.run_metadata.get("input_manifest"),
                   result.run_metadata.get("run_manifest", {}).get("evaluator", {}).get("source_sha256"), row]
        row["subject_signature"] = hashlib.sha256(json.dumps(binding, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return rows


def audit_template(result, *, blind=False):
    targets = audit_targets(result)
    if blind:
        for target in targets:
            target["proposed_counterexample"] = (target.get("model_judgment") or {}).get("counterexample", "")
            target["model_judgment"] = None
            for packet in target["submitted_packets"]:
                for name in ("behavior_checks", "cited_evidence_ids", "execution_status"):
                    packet.pop(name, None)
    return {"audit_schema_version": 1, "run_id": result.run_metadata.get("run_id"),
            "reviewer_id": "", "method": "human",
            "instructions": "Inspect the paper, submitted source packets and assumptions. Fill reviewed targets; leave others not_assessed. Labels are not proof.",
            "targets": targets,
            "audits": [{"target_type": row["target_type"], "target_id": row["target_id"],
                        "subject_signature": row["subject_signature"],
                        **{dimension: "not_assessed" for dimension in DIMENSIONS}, "notes": "",
                        "counterexample_details": {name: "" for name in COUNTEREXAMPLE_FIELDS}}
                       for row in targets]}


def validate_audit(result, record, targets=None):
    targets = targets if targets is not None else audit_targets(result)
    errors = []
    if any(not isinstance(getattr(record, name), str) for name in (
        "audit_id", "run_id", "target_type", "target_id", "subject_signature", "reviewer_id", "method",
        "created_utc", "notes", *DIMENSIONS,
    )):
        return ["Semantic audit identifiers and judgments must be strings"]
    target = next((row for row in targets if (row["target_type"], row["target_id"]) == (record.target_type, record.target_id)), None)
    if not target or target["subject_signature"] != record.subject_signature:
        errors.append("Audit target or evidence signature changed")
    if not record.run_id or record.run_id != result.run_metadata.get("run_id"):
        errors.append("Audit belongs to another or unidentified run")
    if not record.audit_id or not record.reviewer_id.strip() or record.method not in {"human", "independent_model"}:
        errors.append("Audit needs a stable ID, reviewer and method")
    try:
        timestamp = datetime.fromisoformat(record.created_utc)
        if timestamp.tzinfo is None:
            raise ValueError()
    except (ValueError, TypeError):
        errors.append("Audit timestamp requires an explicit timezone")
    if any(getattr(record, name) not in VERDICTS for name in DIMENSIONS):
        errors.append("Unknown audit verdict")
    if not record.notes.strip():
        errors.append("Audit requires review reasoning")
    if record.counterexample_validity in {"supported", "rejected"}:
        if not isinstance(record.counterexample_details, dict) or any(
            not isinstance(record.counterexample_details.get(name), str) or not record.counterexample_details[name].strip()
            for name in COUNTEREXAMPLE_FIELDS
        ):
            errors.append("Counterexample review needs inputs, preconditions, entry path, expected/observed behavior and assumptions")
    return errors


def attach_audits(result, document):
    """Append validated opinions to a copy; preserve all original judgments."""
    if document.get("audit_schema_version") != 1 or document.get("run_id") != result.run_metadata.get("run_id"):
        raise ValueError("Audit document version or run ID mismatch")
    if result.run_metadata.get("input_manifest", {}).get("changes_during_run"):
        raise ValueError("Cannot attach an audit to a run with changed inputs")
    updated = deepcopy(result)
    updated.schema_version = "1.4"
    allowed = {item.name for item in fields(SemanticAuditRecord)}
    identifiers = {item.audit_id for item in result.semantic_audits}
    targets = audit_targets(result)
    count = 0
    for raw in document.get("audits", []):
        if all(raw.get(name, "not_assessed") == "not_assessed" for name in DIMENSIONS) and not raw.get("notes"):
            continue
        if set(raw) - allowed:
            raise ValueError("Unsupported semantic audit fields")
        value = {"audit_id": uuid4().hex, "run_id": document["run_id"],
                 "reviewer_id": document.get("reviewer_id", ""), "method": document.get("method", "human"),
                 "created_utc": datetime.now(timezone.utc).isoformat(), **raw}
        record = SemanticAuditRecord(**value)
        errors = validate_audit(result, record, targets)
        if errors:
            raise ValueError("; ".join(errors))
        if record.audit_id in identifiers:
            raise ValueError("Duplicate audit ID; audits are append-only")
        identifiers.add(record.audit_id)
        updated.semantic_audits.append(record)
        count += 1
    if not count:
        raise ValueError("No semantic assessments supplied")
    return updated


def audit_summary(result):
    targets = audit_targets(result)
    valid = [record for record in result.semantic_audits if not validate_audit(result, record, targets)]
    identifiers = Counter(record.audit_id for record in valid)
    valid = [record for record in valid if identifiers[record.audit_id] == 1]
    states = {}
    def opinion_status(rows, required):
        opinions = [{getattr(row, name) for row in rows if getattr(row, name) != "not_assessed"} for name in required]
        if any({"supported", "rejected"} <= values for values in opinions):
            return "disputed"
        if any("rejected" in values for values in opinions):
            return "rejected"
        if opinions and all(values == {"supported"} for values in opinions):
            return "confirmed"
        return "uncertain" if any(opinions) else "not_audited"
    for target in targets:
        rows = [record for record in valid if (record.target_type, record.target_id) == (target["target_type"], target["target_id"])]
        required = DIMENSIONS if target["counterexample_required"] else DIMENSIONS[:2]
        status = opinion_status(rows, required)
        states[f"{target['target_type']}:{target['target_id']}"] = {
            "status": status, "reviewers": sorted({row.reviewer_id for row in rows}),
            "methods": sorted({row.method for row in rows}),
            "human_status": opinion_status([row for row in rows if row.method == "human"], required),
        }
    counts = Counter(row["status"] for row in states.values())
    return {"applicable_targets": len(targets), "target_statuses": dict(counts), "targets": states,
            "valid_records": len(valid), "invalid_or_stale_records": len(result.semantic_audits) - len(valid),
            "reviewed_targets": len(targets) - counts["not_audited"],
            "boundary": "Independent opinions do not overwrite model checks or prove semantics merely by validating references."}


def validation_boundary(result):
    from fidelity_eva.system_ir import validate_system_result
    return {"structural_and_source_references": "failed" if validate_system_result(result) else "passed",
            "paper_entailment": "requires_independent_assessment",
            "responsibility_binding": "requires_independent_assessment",
            "counterexample_validity": "requires_independent_assessment",
            "semantic_audit": audit_summary(result)}


def main(argv=None):
    from fidelity_eva.artifacts import load_result, atomic_write_json
    from fidelity_eva.system_pipeline import write_system_fidelity_outputs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("template", "apply"))
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--blind", action="store_true", help="Hide first evaluator verdicts in the review template")
    args = parser.parse_args(argv)
    result = load_result(args.result)
    if args.action == "template":
        atomic_write_json(args.output, audit_template(result, blind=args.blind))
    else:
        if args.audit is None:
            parser.error("apply requires --audit")
        updated = attach_audits(result, json.loads(args.audit.read_text(encoding="utf-8")))
        updated.run_metadata["validation_boundary"] = validation_boundary(updated)
        write_system_fidelity_outputs(updated, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
