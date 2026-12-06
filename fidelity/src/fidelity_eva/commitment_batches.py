"""Plan bounded commitment reviews without changing the paper's block partition.

Candidate selection and shared-source grouping are retrieval hints. Only a
review's own validated commitment certificate can support its conclusion.
"""
from __future__ import annotations

from copy import deepcopy
import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
import textwrap

from fidelity_eva.system_ir import (
    BlockMapping, COMMITMENT_EVIDENCE_CONTRACT_VERSION, CommitmentJudgment,
    REVIEW_MATERIAL_ROLES,
)
from fidelity_eva.system_repository import _semantic_tokens
from fidelity_eva.source_packing import _normalized_bindings
from fidelity_eva.system_review import aggregate_commitment_status
from fidelity_eva.token_estimate import estimate_llm_input_tokens


@dataclass
class CommitmentReviewBatch:
    batch_id: str
    block_id: str
    target_commitment_ids: list[str]
    candidates: list[tuple]
    required_component_ids: list[str] = field(default_factory=list)
    deferred_required_component_ids: list[str] = field(default_factory=list)


def _unique(values):
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _question_texts(judgment):
    result = [judgment.unresolved] if judgment.unresolved else []
    for question in judgment.execution_evidence.get("open_questions", []):
        text = question if isinstance(question, str) else question.get("text", "") if isinstance(question, dict) else ""
        if text:
            result.append(text)
    return result


def _readable(row):
    component, source, evidence = row
    return (component.source_role in REVIEW_MATERIAL_ROLES and not source.error
            and bool(source.text) and evidence is not None and evidence.directly_observed
            and bool(source.source_hash) and evidence.source_hash == source.source_hash)


def _row_tokens(row):
    component, source, _evidence = row
    identity = " ".join([component.symbol, component.path,
                         *component.decorators, *component.inputs, *component.outputs])
    return _routing_tokens(identity), _routing_tokens(source.text)


def _routing_tokens(text):
    # Generic language and source boilerplate should not let a long unrelated
    # docstring outrank a short responsible operation. Aliases remain retrieval
    # hints; they cannot establish equivalent executable behavior.
    ignored = {"that", "these", "their", "them", "they", "which", "such", "both", "its",
               "can", "use", "uses", "used", "based", "when", "where", "via", "having",
               "known", "notion", "provid", "provide", "option", "return", "function", "method"}
    aliases = {"generat": "construct", "generate": "construct", "generated": "construct",
               "generating": "construct", "generation": "construct", "build": "construct",
               "builder": "construct", "create": "construct", "creating": "construct",
               "created": "construct", "creation": "construct",
               "student": "learner", "probability": "likelihood", "prediction": "likelihood",
               "predict": "likelihood", "weight": "likelihood", "previous": "history",
               "past": "history", "log": "history", "mistake": "error"}
    return {aliases.get(token, token) for token in _semantic_tokens(text) if token not in ignored}


def _operation_tokens(row):
    component, source, _evidence = row
    identifiers, constructed = [], set()
    try:
        tree = ast.parse(textwrap.dedent(source.text))
    except (SyntaxError, ValueError, RecursionError):
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                identifiers.append(name)
                if name.rsplit(".", 1)[-1][:1].isupper():
                    constructed.update(_routing_tokens(name))
            elif isinstance(node, ast.Attribute):
                identifiers.append(node.attr)
    return _routing_tokens(" ".join([*identifiers, *component.calls])), constructed


def _call_names(component):
    prefix = component.symbol.rsplit(".", 1)[0] if "." in component.symbol else ""
    return {f"{prefix}.{call.split('.', 1)[1]}" if prefix and call.startswith(("self.", "cls.")) else call
            for call in component.calls}


def _row_cost(row):
    component, source, evidence = row
    # The source packer remains the authority for the exact serialized prompt.
    # This estimate reserves source-row metadata as well as the full text.
    return estimate_llm_input_tokens(json.dumps({
        "component_id": component.component_id, "symbol": component.symbol,
        "path": component.path, "source": source.text,
        "evidence_id": evidence.evidence_id, "locator": evidence.locator,
        "source_hash": source.source_hash, "review_role": source.review_role,
    }, ensure_ascii=False)) + 100


def _context_tokens(commitment, functions):
    # Source-language boilerplate is not a capability-specific search term.
    own = _routing_tokens(commitment.statement)
    related = [function for function in functions
               if (function.function_id == commitment.function_id if commitment.function_id else
                   bool(set(function.evidence_ids) & set(commitment.evidence_ids)))]
    context = _routing_tokens(" ".join(
        " ".join([function.name, function.purpose, *function.inputs,
                  *function.main_behavior, *function.outputs]) for function in related))
    return own, context


def _select_candidates(commitment, functions, candidates, costs, limit, budget, *, required_ids=()):
    own, context = _context_tokens(commitment, functions)
    tokens = {row[0].component_id: _row_tokens(row) for row in candidates}
    frequency = Counter(token for identity, body in tokens.values() for token in identity | body)
    idf = {token: 1 + math.log((len(candidates) + 1) / (count + 1)) for token, count in frequency.items()}
    scored = []
    for row in candidates:
        component, source, _evidence = row
        identity, body = tokens[component.component_id]
        operation, constructed = _operation_tokens(row)
        relevance = (sum(4 * idf.get(token, 1) for token in own & identity)
                     + sum(2 * idf.get(token, 1) for token in own & operation)
                     + sum(.3 * idf.get(token, 1) for token in own & body)
                     + min(3, len(context & identity)))
        if "construct" in own and constructed & own:
            relevance += 8
        critical = source.review_role in {"initialization", "input_producer", "execution", "consumer"}
        # Role alone does not route a generic execution function into every
        # commitment. If names differ completely, retain only one fallback.
        priority = (relevance, critical, not source.truncated,
                    -source.review_priority, component.is_entry_candidate)
        scored.append((priority, row))
    scored.sort(key=lambda item: (tuple(-float(value) for value in item[0]),
                                  item[1][0].component_id))
    anchors = [row for priority, row in scored if priority[0] > 0][:2]
    if not anchors:
        anchors = [scored[0][1]] if scored else []
    by_id = {row[0].component_id: row for row in candidates}
    required_rows = [by_id[identifier] for identifier in required_ids if identifier in by_id]
    # A question's acquired execution connection is a routing obligation. It
    # must precede an attractive vocabulary match from another implementation.
    anchors = [*required_rows, *(row for row in anchors
                                if row[0].component_id not in set(required_ids))]
    anchor_ids = {row[0].component_id for row in anchors}
    declarations = Counter(row[0].symbol for row in candidates if row[0].symbol)

    def callers_of(anchor):
        name = anchor[0].symbol
        # A duplicate unqualified symbol is not a usable routing connection.
        # This ranks source, never certifies the call's semantic target.
        if not name or declarations[name] != 1:
            return []
        return [row for _priority, row in scored
                if row[0].component_id != anchor[0].component_id
                and name in _call_names(row[0])]

    def callees_of(anchor):
        names = _call_names(anchor[0])
        return [row for _priority, row in scored
                if row[0].component_id != anchor[0].component_id
                and row[0].symbol in names and declarations[row[0].symbol] == 1]

    # Pair the primary definition with its direct call before spending a small
    # packet on a second vocabulary match. Required acquired rows remain first.
    # Incoming/outgoing neighbors are bounded to one hop; output-chain closure
    # and generic producer/consumer expansion are not presence prerequisites.
    ordered = list(required_rows)
    for anchor in anchors:
        ordered.extend([anchor, *callers_of(anchor)[:1]])
    for anchor in anchors:
        ordered.extend([*callers_of(anchor)[1:], *callees_of(anchor)])
    ordered.extend(row for priority, row in scored if priority[0] > 0)
    ordered = list({row[0].component_id: row for row in ordered}.values())
    selected = []
    used = 0
    if not required_ids and anchors and costs[anchors[0][0].component_id] > budget:
        return anchors[:1], {anchors[0][0].component_id}
    for row in ordered:
        if len(selected) >= limit:
            break
        cost = costs[row[0].component_id]
        if used + cost <= budget:
            selected.append(row)
            used += cost
    # An oversized primary body remains available for a bounded source window
    # in the source packer, rather than being replaced by many peripheral hits.
    if not selected and anchors and not required_ids:
        selected = anchors[:1]
    return selected, anchor_ids & {row[0].component_id for row in selected}


def _batch_id(block, targets, rows, *, evidence_bindings=()):
    identity = {
        "block_id": block.block_id,
        "commitments": [asdict(item) for item in block.commitments
                        if item.commitment_id in targets],
        "targets": targets,
        "source": sorted((row[0].component_id, getattr(row[2], "evidence_id", ""),
                          row[1].source_hash, sha256(row[1].text.encode("utf-8")).hexdigest())
                         for row in rows),
    }
    scoped_bindings = [binding for binding in _normalized_bindings(evidence_bindings)
                       if binding["block_id"] == block.block_id
                       and binding["commitment_id"] in targets]
    if scoped_bindings:
        # Required routing can change the offered packet even when the selected
        # source is unchanged. Keep it in the checkpoint/batch identity.
        identity["evidence_bindings"] = scoped_bindings
    digest = sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    target_label = "+".join(targets) or "legacy"
    return f"{block.block_id}::commitments::{target_label}::{digest}"


def build_commitment_batches(
    block, functions, candidates, *, target_commitment_ids=None,
    max_commitments=2, max_input_tokens=12_000, max_candidates_per_commitment=16,
    evidence_bindings=(),
) -> list[CommitmentReviewBatch]:
    """Group shared execution evidence, preserving every requested commitment.

    Each returned target occurs exactly once. A target without readable source
    still gets a batch so unavailable evidence cannot silently skip its review.
    Source bodies remain unchanged; the prompt builder enforces the final limit.
    """
    if max_commitments < 1 or max_input_tokens < 1 or max_candidates_per_commitment < 1:
        raise ValueError("commitment batch limits must be positive")
    if not block.commitments:
        rows = list(candidates)
        return [CommitmentReviewBatch(_batch_id(block, [], rows), block.block_id, [], rows)]
    known = {item.commitment_id for item in block.commitments}
    requested = known if target_commitment_ids is None else set(target_commitment_ids)
    if requested - known:
        raise ValueError("unknown target commitment IDs: " + ", ".join(sorted(requested - known)))
    commitments = [item for item in block.commitments if item.commitment_id in requested]
    function_rows = list(functions.values()) if isinstance(functions, dict) else list(functions)
    function_rows = [function for function in function_rows if function.function_id in block.function_ids]
    # Deterministic deduplication keeps the most complete read of each source.
    by_id = {}
    for row in candidates:
        if _readable(row):
            old = by_id.get(row[0].component_id)
            quality = (not row[1].truncated, len(row[1].text))
            if old is None or quality > (not old[1].truncated, len(old[1].text)):
                by_id[row[0].component_id] = row
    rows = [by_id[key] for key in sorted(by_id)]
    costs = {row[0].component_id: _row_cost(row) for row in rows}
    # Leave room for review instructions, paper quotations and judgment schema.
    source_budget = max(1, max_input_tokens - min(3000, max_input_tokens // 3))
    required_by_owner = {commitment.commitment_id: [] for commitment in commitments}
    for binding in _normalized_bindings(evidence_bindings):
        owner = binding["commitment_id"]
        if (binding["block_id"] == block.block_id and owner in required_by_owner
                and binding.get("required_for_question")
                and binding["component_id"] not in required_by_owner[owner]):
            required_by_owner[owner].append(binding["component_id"])
    plans = []
    for commitment in commitments:
        selected, anchors = _select_candidates(commitment, function_rows, rows, costs,
                                                max_candidates_per_commitment, source_budget,
                                                required_ids=required_by_owner[commitment.commitment_id])
        plans.append((commitment.commitment_id, selected, anchors))
    groups: list[list[Any]] = []
    for owner, selected, anchors in plans:
        commitment = next(item for item in commitments if item.commitment_id == owner)
        joined = False
        for group in groups:
            if len(group[0]) >= max_commitments or not anchors & group[2]:
                continue
            # Related commitments share one packet, so the batch is re-selected
            # over the union of their material instead of concatenating two
            # per-commitment selections. Taking the naive union made a group
            # impossible whenever either commitment had already filled the
            # candidate limit -- measured on paper_test, 38 of 40 batches held
            # a single commitment, so the whole batching rule never applied.
            members = [item for item in commitments if item.commitment_id in {*group[0], owner}]
            combined = {row[0].component_id: row for row in [*group[1], *selected]}
            # Sharing a packet is only worthwhile if it still fits: the group
            # must not pay more source than a single batch's budget allows.
            if sum(costs[key] for key in combined) > source_budget:
                continue
            required = _unique(identifier for item in members
                               for identifier in required_by_owner[item.commitment_id])
            shared, shared_anchors = _select_candidates(
                members[0], function_rows, list(combined.values()), costs,
                max_candidates_per_commitment, source_budget, required_ids=required)
            if sum(costs[row[0].component_id] for row in shared) > source_budget:
                continue
            group[0].append(owner)
            group[1], group[2] = shared, shared_anchors
            joined = True
            break
        if not joined:
            groups.append([[owner], list(selected), set(anchors)])
    result = []
    for targets, source, _anchors in groups:
        required_ids = _unique(identifier for owner in targets for identifier in required_by_owner[owner])
        selected_ids = {row[0].component_id for row in source}
        result.append(CommitmentReviewBatch(
            _batch_id(block, targets, source, evidence_bindings=evidence_bindings), block.block_id,
            targets, source, required_component_ids=required_ids,
            deferred_required_component_ids=[identifier for identifier in required_ids if identifier not in selected_ids],
        ))
    return result


def _provenance(mapping, targets):
    return {
        "batch_id": mapping.capability_check.get("batch_id", ""),
        "target_commitment_ids": list(targets),
        "returned_commitment_ids": [item.commitment_id for item in mapping.commitment_judgments
                                    if item.commitment_id in targets],
        "execution_status": mapping.execution_status,
        **{name: deepcopy(getattr(mapping, name)) for name in (
            "entry_points", "code_locations", "inputs", "outputs", "evidence_ids",
            "capability_check", "core_gap_checks", "reference_repair", "validation_notes",
        )},
    }


def _execution_status(statuses):
    for status in ("failed", "budget_limited", "in_progress", "not_scheduled"):
        if status in statuses:
            return status
    return "completed" if statuses else "not_scheduled"


def merge_batch_mappings(block, mappings, *, previous=None) -> BlockMapping:
    """Update only scoped targets, retaining certificates and batch provenance.

    Aggregate markers record local structure only. The publication validator
    must recheck each certificate against its own completed submitted packet.
    """
    mappings = list(mappings)
    if any(mapping.block_id != block.block_id for mapping in mappings):
        raise ValueError("cannot merge a batch from a different paper block")
    if previous is not None and previous.block_id != block.block_id:
        raise ValueError("previous mapping belongs to a different paper block")
    if not block.commitments:
        return deepcopy(mappings[-1] if mappings else previous) if mappings or previous else BlockMapping(block.block_id)

    known = {item.commitment_id for item in block.commitments}
    current = {item.commitment_id: deepcopy(item) for item in (previous.commitment_judgments if previous else [])
               if item.commitment_id in known}
    provenance = deepcopy(previous.capability_check.get("batches", [])) if previous else []
    executions = dict(previous.capability_check.get("commitment_execution_statuses", {})) if previous else {}
    if previous:
        for owner in current:
            executions.setdefault(owner, previous.execution_status)
    notes = list(previous.validation_notes) if previous else []
    for mapping in mappings:
        raw_targets = mapping.capability_check.get("target_commitment_ids")
        targets = list(raw_targets) if isinstance(raw_targets, list) else [
            item.commitment_id for item in mapping.commitment_judgments]
        targets = _unique(owner for owner in targets if isinstance(owner, str) and owner in known)
        returned = {item.commitment_id: item for item in mapping.commitment_judgments
                    if item.commitment_id in targets}
        batch_id = mapping.capability_check.get("batch_id", "")
        for owner in targets:
            judgment = deepcopy(returned.get(owner) or CommitmentJudgment(owner))
            if mapping.execution_status != "completed":
                # A failed/incomplete response cannot certify a new conclusion.
                judgment.status = "insufficient_evidence"
                judgment.unresolved = judgment.unresolved or f"commitment review {mapping.execution_status}"
                judgment.execution_evidence = {}
                judgment.core_gap_check_ids = []
            elif owner not in returned or judgment.status == "not_reviewed":
                notes.append(f"commitment batch did not judge target {owner}")
            if batch_id and judgment.execution_evidence:
                judgment.execution_evidence["review_batch_id"] = batch_id
            # An unanswered target is not_reviewed here on purpose: the round
            # declared it and returned no judgment, so the attempt is recorded
            # as unjudged rather than inheriting an earlier positive. A round
            # that never reached this point at all (refused for budget) is
            # filtered out before merging, which is where a standing verdict
            # has to survive instead.
            current[owner] = judgment
            executions[owner] = mapping.execution_status
        provenance.append(_provenance(mapping, targets))
        notes.extend(mapping.validation_notes)

    judgments = [current.get(item.commitment_id) or CommitmentJudgment(item.commitment_id)
                 for item in block.commitments]
    function_presence = all(item.function_id for item in block.commitments)
    status = aggregate_commitment_status(judgments, function_presence=function_presence)
    execution_status = _execution_status([executions.get(item.commitment_id, "not_scheduled")
                                          for item in block.commitments])
    # Only current batch certificates contribute gap conclusions; a superseded
    # target's earlier gap remains in provenance but not the active gap list.
    gaps = []
    for judgment in judgments:
        if judgment.status not in {"partially_implemented", "not_found"}:
            continue
        for record in reversed(provenance):
            if judgment.commitment_id not in record.get("target_commitment_ids", []):
                continue
            gaps.extend(check for check in record.get("core_gap_checks", [])
                        if check.get("commitment_id") == judgment.commitment_id
                        and check.get("check_id") in judgment.core_gap_check_ids)
            break
    containers = [*( [previous] if previous else []), *mappings]
    merged = BlockMapping(
        block.block_id, status=status, execution_status=execution_status,
        commitment_judgments=judgments, model_status=status,
        validation_notes=_unique(notes), core_gap_checks=deepcopy(_unique(gaps)),
        evidence_contract_version=COMMITMENT_EVIDENCE_CONTRACT_VERSION,
    )
    for name in ("entry_points", "code_locations", "inputs", "outputs", "unconfirmed_details", "evidence_ids"):
        setattr(merged, name, _unique(value for mapping in containers for value in getattr(mapping, name)))
    merged.missing_stages = _unique(check.get("gap") for check in gaps if check.get("gap"))
    merged.unresolved = _unique(value for judgment in judgments for value in _question_texts(judgment))
    # Keep unowned block questions, excluding the previous targets' copied
    # commitment questions so a resolved target does not keep reopening itself.
    owned_questions = {value for mapping in containers for judgment in mapping.commitment_judgments
                       for value in _question_texts(judgment)}
    if status != "implemented":
        merged.unresolved = _unique([*merged.unresolved, *(question for mapping in containers
                                    for question in mapping.unresolved if question not in owned_questions)])
    merged.rationale = "; ".join(f"{judgment.commitment_id}: {judgment.status}" for judgment in judgments)
    accepted_count = sum(judgment.status == "implemented"
                         and judgment.execution_evidence.get("validation_status") == "accepted"
                         for judgment in judgments)
    evidence_sufficient = (accepted_count * 2 > len(judgments) if function_presence else
                           all(judgment.execution_evidence.get("validation_status") == "accepted"
                               for judgment in judgments))
    structurally_closed = (status == "implemented" and execution_status == "completed"
                           and (function_presence or (bool(merged.entry_points) and bool(merged.code_locations)))
                           and evidence_sufficient)
    merged.capability_check = {
        "aggregation": "commitment_batches", "aggregation_only": True,
        "validation_status": "accepted" if structurally_closed else "pending",
        "validation_reason": "" if structurally_closed else "commitment_batches_not_closed",
        "batches": provenance, "commitment_execution_statuses": executions,
        **({"presence_policy": "strict_majority", "confirmed_function_count": accepted_count,
            "total_function_count": len(judgments)} if function_presence else {}),
    }
    merged.reference_repair = {"aggregation": "commitment_batches",
                               "batches": [deepcopy(record["reference_repair"]) for record in provenance
                                           if record.get("reference_repair")]}
    return merged
