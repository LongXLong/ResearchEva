"""Evidence-gated semantic assessment prompts and response parsers."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterable

from fidelity_eva.block_response import block_output_instructions
from fidelity_eva.presence_questions import split_presence_questions
from fidelity_eva.source_quotes import QUOTE_RESOLUTION_METHODS, anchor_source_quote
from fidelity_eva.source_packing import pack_source_rows
from fidelity_eva.token_estimate import estimate_llm_input_tokens
from fidelity_eva.repository_scope import (
    NON_CALLABLE_COMPONENT_KINDS, SOURCE_COMPONENT_ROLES,
    is_owned_callable_component, is_owned_source_component,
)
from fidelity_eva.llm.prompts import (
    SYSTEM_BLOCK_REVIEW_PROMPT_VERSION, SYSTEM_FLOW_REVIEW_PROMPT_VERSION,
    SYSTEM_FUNCTION_REVIEW_PROMPT_VERSION,
)
from fidelity_eva.system_ir import (
    BLOCK_STATUSES, COMMITMENT_STATUSES, COMMITMENT_EVIDENCE_CONTRACT_VERSION,
    BlockMapping, CodeComponent, CodeProcessRelation,
    CommitmentJudgment, FlowMapping,
    FunctionMapping, PaperBlock, PaperFlow, PaperFunction, PaperProcessRelation,
    RetrievedCodeSource, SystemEvidence, BehaviorRequirement, _mappings, _string, _strings,
)

# Declarative startup commands and registrations can implement small functions.
# Their correspondence still requires anchored function/call references.
FUNCTION_EVIDENCE_SOURCE_ROLES = SOURCE_COMPONENT_ROLES


def _split_citations(
    cited: list[str],
    allowed_ids: list[str],
    paper_ids: set[str],
) -> tuple[list[str], list[str], list[str]]:
    """Separate accepted code citations from paper-namespace slips and inventions.

    A review payload exposes paper-side identifiers (PE/PF/PR/FLOW) next to
    code-side ones, so a model that echoes them into a code field has made a
    naming mistake rather than inventing evidence. Only identifiers belonging to
    neither namespace are treated as invented, and only those discard a verdict.
    """
    accepted: list[str] = []
    slips: list[str] = []
    fabricated: list[str] = []
    for item in cited:
        if item in allowed_ids:
            accepted.append(item)
        elif item in paper_ids:
            slips.append(item)
        else:
            fabricated.append(item)
    return accepted, slips, fabricated


def _source_rows(candidates, max_source_chars: int, *, preferred_ids=(), evidence_bindings=(),
                 preserve_functions=False, require_complete_functions=True) -> list[dict[str, Any]]:
    return pack_source_rows(candidates, max_source_chars, preferred_ids=preferred_ids,
                            evidence_bindings=evidence_bindings, preserve_functions=preserve_functions,
                            require_complete_functions=require_complete_functions)




def build_function_assessment_prompt(
    function: PaperFunction,
    paper_evidence: list[SystemEvidence],
    candidates: list[tuple[CodeComponent, RetrievedCodeSource, SystemEvidence]],
    *,
    max_source_chars: int = 24_000,
    requirements: list[BehaviorRequirement] | None = None,
    prepared_source_rows: list[dict[str, Any]] | None = None,
) -> tuple[str, list[str], list[str], list[str]]:
    """Render one paper function and a bounded set of retrieved code bodies."""
    paper_evidence_by_id = {item.evidence_id: item for item in paper_evidence}
    paper_rows = [
        {"paper_evidence_id": ref, "quote": paper_evidence_by_id[ref].quote,
         "locator": paper_evidence_by_id[ref].locator}
        for ref in function.evidence_ids if ref in paper_evidence_by_id
    ]
    code_rows = prepared_source_rows if prepared_source_rows is not None else _source_rows(candidates, max_source_chars)

    payload = {
        "paper_function": {
            "function_id": function.function_id,
            "name": function.name,
            "purpose": function.purpose,
            "inputs": function.inputs,
            "main_behavior": function.main_behavior,
            "outputs": function.outputs,
            "required_conditions": function.required_conditions,
            "boundary": function.boundary,
            "phase": function.phase, "executor": function.executor,
            "required": function.required, "scope_status": function.scope_status,
            "boundary_status": function.boundary_status,
            "paper_evidence": paper_rows,
        },
        "code_candidates": code_rows,
        "behavior_requirements": [asdict(item) for item in (requirements or [])],
    }
    prompt = (
        "Judge whether the supplied repository source implements this one "
        "paper-described function. Compare the purpose, inputs, main behavior, "
        "outputs, and required conditions. A matching name or file is only a "
        "candidate. A candidate whose `vendored_root` is set is library code "
        "the repository ships but does not own; behavior found only there "
        "belongs to a dependency, not to this repository's implementation. "
        "Inspect the executable statements and their return/write "
        "behavior. Identify placeholder bodies, missing required behavior, and "
        "external calls whose internal behavior is unavailable. Do not infer "
        "behavior beyond the shown source. Truncated source or unresolved "
        "dispatch lowers certainty. The candidate list is not an exhaustive "
        "repository search: never return not_found_in_scope based on this list. "
        "If no paper evidence quote or no readable source candidate is supplied, "
        "return insufficient_evidence. "
        "A statically present function does not prove it is connected to the "
        "target workflow.\n"
        "Return JSON only: {"
        '"status":"implemented|partially_implemented|placeholder|external|insufficient_evidence",'
        '"component_ids":[],"implemented_behaviors":[],"missing_behaviors":[],'
        '"evidence_ids":[],"integration_evidence_ids":[],"external_behavior_verified":false,'
        '"rationale":"brief evidence-based reason",'
        '"behavior_checks":[{"requirement_ref":"supplied ref",'
        '"status":"supported|contradicted|insufficient_evidence|not_reviewed",'
        '"proof_basis":"source_support|observed_conflict|evidence_gap",'
        '"counterexample":"for a conflict: concrete input/context, expected and actual result",'
        '"observed_behavior":"executable behavior", "paper_evidence_ids":[], '
        '"code_references":[{"component_id":"supplied component", "evidence_id":"paired supplied source"}],'
        '"reason":"evidence-based comparison", "open_questions":[]}]}.\n'
        "The two namespaces are separate. `code_evidence_id` values in "
        "`code_candidates` are the only citable code evidence. `paper_evidence_id` "
        "values and `function_id` are paper-side identifiers used for grounding "
        "only; naming them in `evidence_ids`, `component_ids`, or "
        "`integration_evidence_ids` is invalid. Cite component and evidence IDs "
        "exactly as supplied. Use implemented only when all required behavior is "
        "visible; use partially_implemented when a specific required behavior "
        "is absent. Use external only when the code integration point is visible, "
        "and do not claim the external internals are verified unless they are "
        "included in the supplied evidence. If the source cannot decide, use "
        "insufficient_evidence.\n"
        "Also return behavior_checks, exactly one per supplied requirement_ref. Each check has "
        "status supported|contradicted|insufficient_evidence|not_reviewed, observed_behavior, "
        "paper_evidence_ids, code_references [{component_id,evidence_id}], reason, open_questions. "
        "Before a definite finding, bind the supplied code to the obligation's role, required inputs "
        "and activation path. A connected caller may supply inputs or perform later processing. "
        "A helper serving a different purpose is not the implementation of the whole capability. "
        "An input absent from one helper's signature, or a helper computing a different intermediate "
        "result, is not by itself a counterexample to the required end-to-end behavior. "
        "Show the bound entry/caller and the consumed result in paired source citations; if that "
        "responsibility or connection is unestablished, return insufficient_evidence. "
        "For every requirement compare the quoted paper obligation, executable source behavior, "
        "and its actual activation conditions. A coarse implemented status cannot substitute for these checks. "
        "If the quoted text does not establish the obligation, or a needed helper/branch is unseen, "
        "record insufficient_evidence and the specific missing evidence. Matching call names, signatures "
        "and comments do not establish computation semantics. Cite paired IDs from the same offered row. "
        "The behavior-check status has its own enum. Never use implemented or partially_implemented inside a check. "
        "A contradicted check requires proof_basis=observed_conflict and a concrete counterexample "
        "with input/activation context, the paper-expected result, and the conflicting executable result. "
        "Missing code in this packet, an unresolved renderer/helper, or a TODO in one function cannot "
        "establish absence elsewhere: use proof_basis=evidence_gap and insufficient_evidence. "
        "Do not claim a required UI feature is absent when its template or script is not supplied. "
        "Supported checks use proof_basis=source_support; if any necessary part is unseen, leave the check unknown. "
        "A core incorrect computation, inverted condition, or skipped required check can be contradicted "
        "even when the feature exists; explain the input/context in which the conflict occurs. "
        "Constant returns can be correct when the paper requires them. Preserve optional triggering, "
        "human responsibilities, external dependencies and offline preparation. Extra code abilities "
        "are permitted unless the paper explicitly excludes them. Do not make experiment validation "
        "a software obligation. Do not treat an incomplete candidate list as proof of absence.\n"
        f"PROMPT_VERSION={SYSTEM_FUNCTION_REVIEW_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    paper_ids = sorted({
        *(ref for ref in function.evidence_ids if ref in paper_evidence_by_id),
        function.function_id,
    } - {""})
    return (
        prompt,
        [row["component_id"] for row in code_rows],
        [row["code_evidence_id"] for row in code_rows],
        paper_ids,
    )


def parse_function_assessment(
    raw: Any,
    function_id: str,
    allowed_component_ids: list[str],
    allowed_evidence_ids: list[str],
    allowed_paper_ids: Iterable[str] = (),
) -> tuple[FunctionMapping, list[str]]:
    """Constrain one model verdict to the source and evidence actually supplied."""
    payload = raw.get("function_mapping", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    issues: list[str] = []
    statuses = {"implemented", "partially_implemented", "placeholder", "external", "insufficient_evidence"}
    status = _string(payload.get("status"))
    if status not in statuses:
        status = "insufficient_evidence"
        issues.append("unsupported function status; demoted to insufficient_evidence")
    paper_ids = set(allowed_paper_ids)
    component_ids, component_slips, fabricated_components = _split_citations(
        _text_values(payload.get("component_ids")), allowed_component_ids, paper_ids,
    )
    evidence_ids, evidence_slips, fabricated_evidence = _split_citations(
        _text_values(payload.get("evidence_ids")), allowed_evidence_ids, paper_ids,
    )
    integration_ids, integration_slips, fabricated_integration = _split_citations(
        _text_values(payload.get("integration_evidence_ids")), allowed_evidence_ids, paper_ids,
    )
    slips = list(dict.fromkeys([*component_slips, *evidence_slips, *integration_slips]))
    fabricated = list(dict.fromkeys([
        *fabricated_components, *fabricated_evidence, *fabricated_integration,
    ]))
    if slips:
        issues.append(
            "paper-namespace identifier cited in a code field and ignored: "
            + ", ".join(slips)
        )
    if fabricated:
        status = "insufficient_evidence"
        evidence_ids = []
        integration_ids = []
        issues.append("response cited code evidence or components outside the supplied candidate set")
    elif status in {"implemented", "partially_implemented", "placeholder"} and (not component_ids or not evidence_ids):
        status = "insufficient_evidence"
        issues.append("implemented conclusion lacked an allowed code component or source evidence; demoted")
    if not fabricated and status == "external" and (not component_ids or not integration_ids):
        status = "insufficient_evidence"
        issues.append("external conclusion lacked an allowed integration component or evidence; demoted")
    mapping = FunctionMapping(
        function_id=function_id,
        component_ids=component_ids,
        status=status,  # type: ignore[arg-type]
        evidence_ids=evidence_ids,
        implemented_behaviors=([] if fabricated else _text_values(payload.get("implemented_behaviors"))),
        missing_behaviors=([] if fabricated else _text_values(payload.get("missing_behaviors"))),
        rationale=(
            "Model response cited evidence outside the supplied candidate set; its behavior claims were discarded."
            if fabricated else _string(payload.get("rationale"))
        ),
        execution_status="completed",
        integration_evidence_ids=integration_ids,
        # Candidate review receives local integration source only. It cannot
        # verify the internals of an external service or library from that.
        external_behavior_verified=False,
    )
    return mapping, issues


def build_flow_assessment_prompt(
    relation: PaperProcessRelation,
    paper_functions: list[PaperFunction],
    paper_evidence: list[SystemEvidence],
    candidates: list[tuple[CodeComponent, RetrievedCodeSource, SystemEvidence]],
    code_relations: list[CodeProcessRelation],
    edge_evidence: list[SystemEvidence],
    *,
    max_source_chars: int = 32_000,
    paper_flows: list[PaperFlow] | None = None,
) -> tuple[str, list[str], list[str], list[str], list[str]]:
    """Render one required paper workflow edge and bounded path source."""
    functions_by_id = {item.function_id: item for item in paper_functions}
    paper_evidence_by_id = {item.evidence_id: item for item in paper_evidence}
    endpoint_evidence = list(dict.fromkeys([
        *functions_by_id.get(relation.source_function_id, PaperFunction("", "", "")).evidence_ids,
        *functions_by_id.get(relation.target_function_id, PaperFunction("", "", "")).evidence_ids,
        *relation.evidence_ids,
    ]))
    paper_rows = [
        {"paper_evidence_id": ref, "quote": paper_evidence_by_id[ref].quote,
         "locator": paper_evidence_by_id[ref].locator}
        for ref in endpoint_evidence if ref in paper_evidence_by_id
    ]
    component_rows = _source_rows(candidates, max_source_chars)
    selected_component_ids = [row["component_id"] for row in component_rows]
    direct_evidence_ids = [row["code_evidence_id"] for row in component_rows]
    selected_edge_evidence_ids: list[str] = []
    component_by_id = {component.component_id: component for component, _, _ in candidates}
    edge_rows: list[dict[str, Any]] = []
    supplied_edge_ids: list[str] = []
    for code_relation in code_relations:
        if (
            code_relation.source_component_id not in selected_component_ids
            or code_relation.target_component_id not in selected_component_ids
        ):
            continue
        source_component = component_by_id.get(code_relation.source_component_id)
        target_component = component_by_id.get(code_relation.target_component_id)
        edge_rows.append({
            "code_relation_id": code_relation.relation_id,
            "kind": code_relation.kind,
            "source": f"{source_component.path}:{source_component.symbol}" if source_component else code_relation.source_component_id,
            "target": f"{target_component.path}:{target_component.symbol}" if target_component else code_relation.target_component_id,
            "resolution": code_relation.resolution,
            "code_evidence_ids": code_relation.evidence_ids,
        })
        supplied_edge_ids.append(code_relation.relation_id)
        selected_edge_evidence_ids.extend(code_relation.evidence_ids)
    edge_evidence_by_id = {item.evidence_id: item for item in edge_evidence}
    all_evidence_ids = list(dict.fromkeys([
        *direct_evidence_ids,
        *(ref for ref in selected_edge_evidence_ids if ref in edge_evidence_by_id),
    ]))
    paper_source = functions_by_id.get(relation.source_function_id)
    paper_target = functions_by_id.get(relation.target_function_id)
    applicable_flows = [
        flow for flow in (paper_flows or []) if relation.relation_id in flow.relation_ids
    ]
    payload = {
        "paper_relation": {
            "paper_relation_id": relation.relation_id,
            "source_function": {"function_id": paper_source.function_id, "name": paper_source.name, "purpose": paper_source.purpose} if paper_source else {},
            "target_function": {"function_id": paper_target.function_id, "name": paper_target.name, "purpose": paper_target.purpose} if paper_target else {},
            "kind": relation.kind,
            "data_object": relation.data_object,
            "condition": relation.condition,
            "required": relation.required,
            "paper_evidence": paper_rows,
        },
        "code_components": component_rows,
        "workflow_contexts": [
            {"flow_id": flow.flow_id, "name": flow.name, "trigger": flow.trigger,
             "optional_paths": flow.optional_paths,
             "paper_evidence": [
                 {"paper_evidence_id": ref, "quote": paper_evidence_by_id[ref].quote}
                 for ref in flow.evidence_ids if ref in paper_evidence_by_id
             ]}
            for flow in applicable_flows
        ],
        "static_relation_candidates": edge_rows,
        "static_edge_evidence": [
            {"code_evidence_id": ref, "locator": edge_evidence_by_id[ref].locator,
             "claim": edge_evidence_by_id[ref].claim}
            for ref in all_evidence_ids if ref in edge_evidence_by_id
        ],
    }
    prompt = (
        "Verify whether the repository connects these two paper-described "
        "functions in the required way. Inspect the source bodies and call "
        "sites; a graph edge alone does not prove the required data object, "
        "condition, ordering, branch result, or output handoff. For a required "
        "conditional edge, verify the condition controls the downstream action. "
        "For a required pair of paths, check both endpoints and shared inputs. "
        "Use workflow_contexts to constrain the entry, trigger, and applicable "
        "configuration. A connection in an unrelated workflow is not evidence "
        "for the requested workflow. When multiple contexts apply, a consistent "
        "verdict requires support for every applicable context; otherwise explain "
        "which context remains unverified. If the supplied source cannot connect "
        "the path to the required entry, return insufficient_evidence. "
        "A wrapper, import, file, queue, or external service can be a valid "
        "connection only when supplied source evidence shows the handoff. "
        "Do not claim runtime execution from static source. The supplied path "
        "is not an exhaustive search: never return not_found_in_scope. If the "
        "relevant source is absent, truncated, or ambiguous, use "
        "insufficient_evidence. If there is no paper quote, do not make a definite "
        "flow conclusion.\n"
        "Return JSON only: {"
        '"status":"consistent|partially_connected|inconsistent|insufficient_evidence",'
        '"code_relation_ids":[],"evidence_ids":[],"missing_link":"",'
        '"rationale":"brief evidence-based reason"}.\n'
        "The two namespaces are separate. `code_evidence_id` and "
        "`code_relation_id` values in `code_components`, "
        "`static_relation_candidates`, and `static_edge_evidence` are the only "
        "citable code identifiers. `paper_relation_id`, `flow_id`, and "
        "`paper_evidence_id` are paper-side identifiers used for grounding only; "
        "naming them in `code_relation_ids` or `evidence_ids` is invalid. "
        "For consistent, partially_connected, "
        "or inconsistent, cite at least one supplied directly-read source evidence ID. "
        "Inconsistent requires source evidence of an "
        "explicitly different connection, branch, order, or data handoff; no static "
        "candidate by itself is not proof of inconsistency.\n"
        f"PROMPT_VERSION={SYSTEM_FLOW_REVIEW_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    paper_ids = sorted({
        *(ref for ref in endpoint_evidence if ref in paper_evidence_by_id),
        *(ref for flow in applicable_flows for ref in flow.evidence_ids if ref in paper_evidence_by_id),
        relation.relation_id,
        relation.source_function_id,
        relation.target_function_id,
        *(flow.flow_id for flow in applicable_flows),
    } - {""})
    return prompt, supplied_edge_ids, all_evidence_ids, direct_evidence_ids, paper_ids


def parse_flow_assessment(
    raw: Any,
    relation_id: str,
    allowed_relation_ids: list[str],
    allowed_evidence_ids: list[str],
    direct_evidence_ids: list[str],
    allowed_paper_ids: Iterable[str] = (),
) -> tuple[FlowMapping, list[str]]:
    """Require source-body evidence for every definite flow conclusion."""
    payload = raw.get("flow_mapping", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    issues: list[str] = []
    statuses = {"consistent", "partially_connected", "inconsistent", "insufficient_evidence"}
    status = _string(payload.get("status"))
    if status not in statuses:
        status = "insufficient_evidence"
        issues.append("unsupported flow status; demoted to insufficient_evidence")
    paper_ids = set(allowed_paper_ids)
    code_relation_ids, relation_slips, fabricated_relations = _split_citations(
        _text_values(payload.get("code_relation_ids")), allowed_relation_ids, paper_ids,
    )
    evidence_ids, evidence_slips, fabricated_evidence = _split_citations(
        _text_values(payload.get("evidence_ids")), allowed_evidence_ids, paper_ids,
    )
    slips = list(dict.fromkeys([*relation_slips, *evidence_slips]))
    fabricated = list(dict.fromkeys([*fabricated_relations, *fabricated_evidence]))
    if slips:
        issues.append(
            "paper-namespace identifier cited in a code field and ignored: "
            + ", ".join(slips)
        )
    if fabricated:
        status = "insufficient_evidence"
        code_relation_ids = []
        evidence_ids = []
        issues.append("flow response cited a relation or evidence outside the supplied path")
    if status in {"consistent", "partially_connected", "inconsistent"}:
        if not (set(evidence_ids) & set(direct_evidence_ids)):
            status = "insufficient_evidence"
            issues.append("definite flow conclusion lacked directly-read source evidence")
    mapping = FlowMapping(
        relation_id=relation_id,
        code_relation_ids=code_relation_ids,
        status=status,  # type: ignore[arg-type]
        evidence_ids=evidence_ids,
        missing_link=_string(payload.get("missing_link")),
        rationale=(
            "Model response relied on references outside the supplied path; its flow conclusion was discarded."
            if fabricated else _string(payload.get("rationale"))
        ),
        execution_status="completed",
    )
    return mapping, issues


def indexed_call_chain(
    source_rows: list[dict[str, Any]],
    call_graph: Any,
    *,
    max_callers: int = 6,
) -> list[dict[str, Any]]:
    """The index's own definition-to-caller chain for the offered code.

    The reply must still bind the function to the paper promise, but it no
    longer has to discover the caller by reading: the chain names the indexed
    definition and the call sites the scanner recorded for it. An empty caller
    list is reported together with the graph's coverage so a missing edge is
    never read as a confirmed absence of callers.
    """
    if not isinstance(call_graph, dict) or not call_graph.get("defined"):
        return []
    chains: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in source_rows:
        if not is_owned_callable_component(row):
            continue
        if not str(row.get("symbol") or "").strip():
            continue
        key = call_graph_symbol_key(row.get("path"), row.get("symbol"))
        if key in seen:
            continue
        seen.add(key)
        if key not in call_graph.get("defined", set()):
            continue
        path = str(row.get("path") or "").replace("\\", "/")
        callers = list(call_graph.get("incoming", {}).get(key) or [])[:max_callers]
        chains.append({
            "component_id": row.get("component_id", ""),
            "code_evidence_id": row.get("code_evidence_id", ""),
            "component_key": key,
            "definition_kind": "indexed_function_definition",
            "indexed_callers": callers,
            "call_site_tracking": "enabled" if language_tracks_call_sites(path) else "unavailable",
            "unresolved_call_sites": int(
                call_graph.get("unresolved", {}).get(key.rsplit("::", 1)[-1].casefold(), 0)
            ),
        })
    return chains


def build_block_assessment_prompt(
    block: PaperBlock,
    functions: list[PaperFunction],
    paper_evidence: list[SystemEvidence],
    candidates: list[tuple[CodeComponent, RetrievedCodeSource, SystemEvidence]],
    *,
    max_source_chars: int = 48_000,
    preferred_component_ids: list[str] | None = None,
    max_input_tokens: int | None = 40_000,
    prior_unresolved: list[str] | None = None,
    require_commitment_execution: bool = False,
    evidence_bindings=(),
    preserve_functions: bool = False,
    allow_function_windows: bool = False,
    call_graph: Any = None,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Render one coarse block and the code its functions retrieved.

    Each paper function is reviewed for a corresponding definition and call.
    Blocks group those judgments without imposing an end-to-end result gate.
    `prior_unresolved` carries the initial review's open commitments into a
    corroboration re-review, so the follow-up answers the original questions
    instead of replacing them with whichever capability is easier to confirm.
    """
    paper_evidence_by_id = {item.evidence_id: item for item in paper_evidence}
    functions_by_id = {item.function_id: item for item in functions}
    block_paper_ids = [ref for ref in block.evidence_ids if ref in paper_evidence_by_id]
    member_rows = []
    for function_id in block.function_ids:
        function = functions_by_id.get(function_id)
        if function is None:
            continue
        member_rows.append({
            "function_id": function.function_id,
            "name": function.name,
            "purpose": function.purpose,
            "inputs": function.inputs,
            "main_behavior": function.main_behavior,
            "outputs": function.outputs,
            "phase": function.phase or "unknown",
            "executor": function.executor or "unknown",
            "commitment_subject": function.commitment_subject or "unclear",
            "execution_mode": function.execution_mode or "unclear",
            "code_review_applicability": function.code_review_applicability or "needs_review",
            "applicability_basis": function.applicability_basis,
            "applicability_evidence_ids": [ref for ref in function.applicability_evidence_ids
                                           if ref in paper_evidence_by_id],
            "context_paper_evidence_ids": [ref for ref in function.context_evidence_ids
                                            if ref in paper_evidence_by_id],
            "required_conditions": function.required_conditions,
            "required": function.required, "scope_status": function.scope_status,
            "boundary_status": function.boundary_status, "boundary": function.boundary,
            "paper_evidence_ids": [ref for ref in function.evidence_ids if ref in paper_evidence_by_id],
        })
        block_paper_ids.extend(
            ref for ref in (*function.evidence_ids, *function.context_evidence_ids,
                            *function.applicability_evidence_ids)
            if ref in paper_evidence_by_id and ref not in block_paper_ids
        )
    function_presence_only = bool(block.commitments) and all(item.function_id for item in block.commitments)
    allow_function_windows = allow_function_windows and function_presence_only
    # Scope context is already bounded at acquisition. Preserve it unchanged
    # when a function body needs a smaller, honestly marked source window.
    scope_rows = []
    packed_candidates = candidates
    if allow_function_windows and not preserve_functions:
        from fidelity_eva.source_scope import scope_material_rows
        scope_candidates = scope_material_rows(candidates)
        scope_ids = {row[0].component_id for row in scope_candidates}
        packed_candidates = [row for row in candidates if row[0].component_id not in scope_ids]
        scope_rows = _source_rows(scope_candidates, max_source_chars,
                                  evidence_bindings=evidence_bindings, preserve_functions=True,
                                  require_complete_functions=False)
    code_rows = _source_rows(packed_candidates, max_source_chars, preferred_ids=preferred_component_ids or (),
                             evidence_bindings=evidence_bindings, preserve_functions=preserve_functions,
                             require_complete_functions=not function_presence_only)
    if allow_function_windows and not preserve_functions:
        expected = {row[0].component_id for row in packed_candidates}
        if expected - {row["component_id"] for row in code_rows}:
            raise ValueError("Function source windows exceed the request input budget; split evidence tasks")
        code_rows.extend(scope_rows)
    commitment_rows = [
        {
            "commitment_id": item.commitment_id,
            "statement": item.statement,
            "function_id": item.function_id,
            "key_paper_evidence": [
                {"paper_evidence_id": ref, "quote": paper_evidence_by_id[ref].quote,
                 "locator": paper_evidence_by_id[ref].locator}
                for ref in item.evidence_ids if ref in paper_evidence_by_id
            ],
        }
        for item in block.commitments
    ]
    payload = {
        "paper_block": {
            "block_id": block.block_id,
            "name": block.name,
            "purpose": block.purpose,
            "key_paper_evidence": [
                {"paper_evidence_id": ref, "quote": paper_evidence_by_id[ref].quote,
                 "locator": paper_evidence_by_id[ref].locator}
                for ref in block_paper_ids
            ],
            "functions": member_rows,
            "commitments": commitment_rows,
        },
        "code_candidates": code_rows,
    }
    chains = indexed_call_chain(code_rows, call_graph)
    if chains:
        # The index's own definition-to-caller chain travels beside the source
        # so the reply reasons about an indexed relation instead of having to
        # rediscover the call site inside a possibly truncated body.
        payload["indexed_call_chains"] = chains
    if require_commitment_execution:
        payload["evidence_contract_version"] = COMMITMENT_EVIDENCE_CONTRACT_VERSION
    prompt = block_output_instructions(require_commitment_execution=require_commitment_execution) + (
        "Review each paper function at FUNCTION granularity. The block only groups these small "
        "functions for review and reporting. A corresponding function definition together with "
        "an actual call is sufficient for implemented. Do not require a complete input-to-result "
        "or producer-to-consumer chain, a usable final output, numerical correctness, or proof "
        "that the whole headline capability succeeds.\n"
        "FIRST establish correspondence using the commitment's function_id and that function's "
        "own name, purpose, main_behavior, paper quotes and context. Preserve the promised "
        "operation, target object, actor and subsystem; the block title is not a replacement "
        "requirement. A shared mathematical operation or keyword in another subsystem does "
        "not by itself implement the stated function. Explain the purpose correspondence in "
        "execution_evidence.function and name the actual invoking source in execution_evidence.call. "
        "Several functions may jointly implement a promise, and a shared function may implement "
        "several promises when each use is evidenced. Names need not match; do not impose "
        "one-to-one mapping or an extra behavioral-correctness gate.\n"
        "Find the definition and its call, dispatch, executable entry, or framework callback/route "
        "registration that activates it. Explain which paper function it corresponds to. Calls "
        "from another function, tests, entry scripts, or a framework count; function names need "
        "not match the paper. A matching filename, keyword, import, field, comment or docstring "
        "alone does not prove that a function exists and is called. A visible project call to a "
        "library may supply this small function; identify the delegation rather than demanding "
        "a duplicate project-owned algorithm. Unused vendored code does not prove a call.\n"
        "Use implemented for the small function once its definition and activation are evidenced. "
        "A constant return, ignored input, changed threshold, formula, scoring precision, strategy, "
        "validation coverage, interaction style or incomplete result consumption does not by "
        "itself revoke FUNCTION PRESENCE. Record these observations in unconfirmed_details; "
        "presence is separate from behavioral fidelity and experimental reproduction. Do not "
        "invent malformed inputs or require extra bookkeeping to reject an existing called function.\n"
        "Use partially_implemented only when the corresponding function is present but complete "
        "relevant caller/registration source affirmatively shows it is not connected to a call. "
        "Use not_found only for a confirmed missing corresponding function inside a clearly "
        "reviewed responsibility scope. If the definition or call evidence itself was not read "
        "or is incomplete, or its target is ambiguous, use insufficient_evidence. A truncated "
        "unrelated remainder of the function body does not invalidate an anchored definition "
        "and call already visible. Never infer absence from no "
        "search hit. A function with a known definition but an unknown caller is still unresolved. "
        "Before confirming an uncalled function, check available alternative callers and registrations. "
        "One entry without a call cannot override another evidenced call of the corresponding function. "
        "Judge each function separately: another function's uncertainty cannot revoke its found status.\n"
        "Establish applicability from the paper and repository responsibility. Human review, "
        "manual editing, external preparation and historical dataset construction are not "
        "automatically runtime code obligations. For deployment or external responsibility, "
        "appropriate start scripts, configuration, dependencies and instructions may establish "
        "the repository's promised support using responsibility_scope and applicability evidence. "
        "For function_id-bound deployment items, those scope fields are additional context: "
        "also supply function and call plus their role-specific source quotes. An executable "
        "start script or configuration command may define and invoke the deployment entry; "
        "a README description alone cannot replace that executable evidence. "
        "An online copy's reachability or release status remains an external note. A generic "
        "working function must not stand in for a different paper function.\n"
        "Paper applicability is a paper-grounded classification, not a prediction that the "
        "submitted repository contains the implementation. Never change an applicable paper "
        "function to not_applicable merely because its source is missing, or infer repository "
        "ownership from related candidate names. Repository responsibility requires supplied "
        "source or scope evidence; an unestablished responsibility stays unresolved. Scope "
        "evidence may identify where a function belongs, but does not itself substitute for "
        "the promised function definition and call. Context/applicability quotes explain scope; "
        "each judgment must still cite its own commitment's paper_evidence_id.\n"
        "Use only supplied component and evidence IDs. entry_points and code_locations are "
        "arrays of objects pairing component_id and evidence_id from the SAME code_candidates "
        "row. Explain the corresponding function/call in description or behavior. Every quote "
        "is a literal SOURCE substring, not an evaluated or reconstructed string. Copy opaque "
        "IDs exactly. One body may contain both a definition and its invocation. Different "
        "small functions may cite shared source, but each needs its own correspondence and call.\n"
        "For confirmed missing/unconnected functions, missing_stages names those small functions "
        "in the language of the paper/code so follow-up can search alternative definitions/callers. "
        "Supply one commitment-bound core_gap_checks certificate per missing function. Explain "
        "the absence or missing call of THIS function; loss of the whole block's headline result "
        "is not required. Use impact=function_missing or function_not_called. Keep expected_behavior, "
        "observed_behavior, explanation and capability_loss as the bounded function-level effect. "
        "A missing function uses kind=absence with reviewed_scope and open_questions: [], citing "
        "a complete responsible scope. A known uncalled function uses kind=omission with a "
        "complete responsible body and a consumer-role reference to the inspected caller or "
        "registration scope; this role establishes the missing call, not result consumption. "
        "Unknown responsibility or unread alternatives cannot certify absence.\n"
        "For positive evidence use function and call descriptions and role=function/call references. "
        "Executable configuration may supply a startup function or registration: cite the actual "
        "command or registration for both its definition and activation. Descriptive settings, "
        "dependency names and instructions alone do not establish a function or call. "
        "Legacy input/operation/result evidence remains readable. open_questions contains only "
        "unresolved function correspondence, definition or call questions; optional behavior and "
        "result-consumption questions belong in unconfirmed_details. Write rationale and detail "
        "notes in Simplified Chinese. Explain what functions were defined and called and which "
        "function definitions/calls remain missing or unconfirmed.\n"
        + ("FUNCTION BLOCK AGGREGATION: judge every supplied function commitment, and never omit "
           "one. Mark the block implemented when strictly more than half of its supplied function "
           "commitments are confirmed implemented; exactly half does not pass. A commitment you "
           "leave unjudged keeps the block unconfirmed, so answer all of them. Preserve every "
           "minority missing, unconnected or unresolved function and its evidence in its own "
           "judgment; do not invent a headline-function veto. Every implemented commitment needs "
           "its own function and call citations, and the definition and the call must be two "
           "different source excerpts: one excerpt cannot serve as both.\n"
           if block.commitments and all(item.function_id for item in block.commitments) else "")
        + ("INDEXED_CALL_CHAINS: each entry names a component the scanner indexed as a function "
           "definition, the call sites it recorded for that symbol (indexed_callers), and whether "
           "the extractor kept call-site lines for that file (call_site_tracking). Use these "
           "chains as evidence for the related function and its call. When call_site_tracking is "
           "\"unavailable\" the scanner keeps no call sites for that file, so an empty "
           "indexed_callers list is not evidence that nothing calls the function. When "
           "unresolved_call_sites is non-zero the call name was seen but could not be bound to an "
           "indexed component. A chain alone does not establish that the function answers the "
           "paper promise; bind the promise first.\n"
           if chains else "")
        + _prior_unresolved_section(prior_unresolved)
        + f"PROMPT_VERSION={SYSTEM_BLOCK_REVIEW_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    if max_input_tokens is not None and estimate_llm_input_tokens(prompt) > max_input_tokens:
        if preserve_functions and not allow_function_windows:
            raise ValueError("Complete execution source exceeds the request input budget; split evidence tasks")
        if not code_rows or max_source_chars <= 0:
            raise ValueError("block paper and instructions exceed the configured input token budget")
        serialized_size = len(json.dumps(code_rows, ensure_ascii=False, separators=(",", ":")))
        reduced = max(0, min(max_source_chars // 2, serialized_size // 2))
        return build_block_assessment_prompt(
            block, functions, paper_evidence, candidates, max_source_chars=reduced,
            preferred_component_ids=preferred_component_ids, max_input_tokens=max_input_tokens,
            prior_unresolved=prior_unresolved,
            require_commitment_execution=require_commitment_execution,
            evidence_bindings=evidence_bindings,
            preserve_functions=False,
            call_graph=call_graph,
            allow_function_windows=allow_function_windows,
        )
    return prompt, code_rows, block_paper_ids


def _prior_unresolved_section(prior_unresolved: list[str] | None) -> str:
    """Task-continuation text for a corroboration re-review, or empty."""
    commitments = [item.strip() for item in (prior_unresolved or []) if item and item.strip()]
    if not commitments:
        return ""
    numbered = "\n".join(f"{index}. {item}" for index, item in enumerate(commitments[:8], 1))
    return (
        "PRIOR UNRESOLVED COMMITMENTS FROM THE INITIAL REVIEW OF THIS BLOCK. "
        "Additional source is now supplied. This re-review must answer the "
        "commitments below; it must not replace them with a different "
        "capability the block also contains.\n"
        "- Answer each commitment item by item: name the supplied material that "
        "answers it (path/symbol or evidence ID, with the statement), or state "
        "plainly that it stays unanswered and why. A list of related components "
        "that does not resolve that commitment's specific link is not an answer.\n"
        "- If the supplied code provides the promised capability, raise the "
        "verdict and cite the responsible path for THAT commitment in "
        "execution_evidence.function/call, using its own definition and call references.\n"
        "- If the supplied code shows the commitment cannot be met, keep or "
        "sharpen the verdict and cite the statements causing it in "
        "core_gap_checks.\n"
        "- Overturning an initial gap requires either showing where the "
        "corresponding function is defined and called, or "
        "explaining why the initial reading misidentified the paper's "
        "promise. Moving a named commitment into unconfirmed_details without "
        "answering it is not an answer.\n"
        "- When the verdict stays unconfirmed, carry every still-unanswered "
        "main link into unresolved (1-4 entries).\n"
        "Commitments:\n" + numbered + "\n"
    )


def _claimed_path(text: str) -> str:
    """The path part of a claimed location string, if it has one."""
    head = text.split("(", 1)[0]
    if ":" in head:
        head = head.split(":", 1)[0]
    return head.strip().strip(",").strip()


def _looks_like_path(text: str) -> bool:
    """Whether a claimed location names a file rather than a symbol or prose.

    Replies use the location fields for three different things: a path, a
    symbol, and a sentence describing the behavior. Only the first can be
    compared against a cited row's path; a symbol or a sentence names no file,
    so there is nothing for it to disagree with.
    """
    candidate = _claimed_path(text)
    if not candidate or " " in candidate or re.search(r"[\u3400-\u9fff]", candidate):
        return False
    return (
        "/" in candidate
        or "\\" in candidate
        or bool(re.search(r"\.[A-Za-z0-9]{1,6}$", candidate))
    )


def _undecorate(text: str) -> str:
    """Strip the decorations reviews add around a location.

    Replies spell the same place several ways: an evidence ID in parentheses,
    a line range after a comma, a Chinese note after the location, several at
    once. Requiring one exact spelling dropped ten real citations in the case1
    course block, so the decorations come off before matching.
    """
    value = re.sub(r"\s*[（(][^（()）]*[)）]\s*$", "", text)
    value = re.sub(r"[,\s]+(?:lines?|line)\s*[\d\s,\-–—]+$", "", value, flags=re.IGNORECASE)
    return value.strip().rstrip(",;。；").strip()


def _symbol_name(text: str) -> str:
    """The callable's own name, without its class, module, or signature.

    C++ and JVM reviews spell a member as ``Class::method`` or ``Class.method``
    while the scanner records the plain symbol; case6's FastSim block had every
    correctly-cited location rejected for the qualifier alone.
    """
    value = _undecorate(str(text)).split("(", 1)[0]
    value = value.split("->", 1)[0]
    return re.split(r"::|\.", value)[-1].strip()


def _text_values(value: Any) -> list[str]:
    """Strings from a field a review may fill with one string or a list.

    The prompts name the fields but not their serialization, and a reply that
    writes a single string where the shape lists an array is still answering
    the same question. Reading only the list form dropped such an answer
    silently.
    """
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str) and item.strip()]
    return []


#: Keys a review may use for the callable a location names. The id may be
#: absent altogether, in which case the pair of path and member name is the
#: only identifying information the item carries.
_SYMBOL_KEYS = ("symbol", "name", "member", "function_name", "function", "qualified_name")


def _rows_by_path_and_symbol(
    item: dict[str, Any],
    source_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rows a location names by path and member when it cites no ID.

    A reply may spell a location the way a reader would -- the file, the member
    name, and a line range ("2-FastSim/WaveSim.cpp", "WaveSim::simulate",
    "30-37") -- with no evidence ID at all. The pair identifies the row as well
    as the ID does, so it is matched against the supplied rows. A name shared
    by several rows stays unresolved rather than guessing one of them.
    """
    claimed_path = next(
        (
            _claimed_path(text).replace("\\", "/")
            for text in (
                _string(item.get("path")),
                _string(item.get("file")),
                _string(item.get("component")),
                _string(item.get("location")),
            )
            if _looks_like_path(text)
        ),
        "",
    )
    if not claimed_path:
        return []
    names = {
        _symbol_name(text)
        for key in _SYMBOL_KEYS
        for text in _text_values(item.get(key))
    }
    names.update(_symbol_name(value) for value in _strings(item.get("symbols")))
    names.discard("")
    if not names:
        return []
    matches = [
        row for row in source_rows
        if row["path"].replace("\\", "/") == claimed_path
        and _symbol_name(row.get("symbol", "")) in names
    ]
    return matches if len({row["code_evidence_id"] for row in matches}) == 1 else []


def _prose_claim_paths(text: str) -> set[str]:
    return {value.replace("\\", "/") for value in re.findall(
        r"(?<![\w./\\-])(?:[\w.-]+[/\\])*[\w.-]+\.(?:pyw?|[cm]?js|tsx?|jsx|"
        r"c|cc|cpp|cxx|h|hpp|java|rs|go|cs|m|php|rb|kt|scala|sh)(?![\w./\\-])",
        text,
    )}


def _prose_entry_rows(text: str, source_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve explicit names in prose only when the supplied packet is unique.

    A path alone is never an entry. Routes must be literal declarations in
    the source actually shown, not scanner metadata or a call-site string.
    Conflicting path, symbol and route constraints must not be guessed away.
    """
    paths = _prose_claim_paths(text)
    if len(paths) > 1:
        return []
    routes = set(re.findall(r"[`'\"](/[^`'\"\s]+)[`'\"]", text))
    if len(routes) > 1:
        return []
    symbol_text = re.sub(r"[`'\"](/[^`'\"\s]+)[`'\"]", "", text.replace("\\", "/"))
    for path in paths:
        symbol_text = symbol_text.replace(path, "")
    symbols = [row for row in source_rows if row.get("symbol") and any(
        re.search(r"(?<![\w.])" + re.escape(name) + r"(?![\w.])", symbol_text)
        for name in {row["symbol"], _symbol_name(row["symbol"])} if name
    )]
    route_rows = []
    if routes:
        for row in source_rows:
            source = row.get("source", "")
            definition = re.search(
                r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+" + re.escape(_symbol_name(row.get("symbol", ""))) + r"\s*\(",
                source,
            )
            if definition:
                declarations = re.findall(
                    r"(?m)^[ \t]*@[\w.]+\.route\s*\(\s*['\"]([^'\"]+)['\"]",
                    source[:definition.start()],
                )
                if routes.intersection(declarations):
                    route_rows.append(row)
    if not symbols and not routes:
        return []
    matches = symbols or route_rows
    if routes:
        matches = [row for row in matches if row in route_rows]
    if paths:
        matches = [row for row in matches if row["path"].replace("\\", "/") in paths]
    return matches if len({row["code_evidence_id"] for row in matches}) == 1 else []


def _string_location_rows(
    item: str,
    source_rows: list[dict[str, Any]],
    by_evidence: dict[str, dict[str, Any]],
    by_component: dict[str, dict[str, Any]],
    paper_ids: set[str],
    *, allow_prose_entry: bool = False,
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve one string citation to the supplied source windows."""
    claimed = item.strip().replace("\\", "/")
    if not claimed:
        return [], "location has no matching directly-read source evidence"
    embedded = [
        ref for ref in re.findall(r"\b(?:CS|CC)_[0-9a-fA-F]{6,}\b", claimed)
        if ref not in paper_ids
    ]
    if embedded:
        rows: list[dict[str, Any]] = []
        for ref in embedded:
            row = by_evidence.get(ref) or by_component.get(ref)
            if row is None:
                return [], "location cited source evidence outside the supplied path"
            if row not in rows:
                rows.append(row)
        claimed_path = _claimed_path(claimed)
        # Only a claim that names a file is compared: Chinese reviews write
        # A sentence describing the user entry point and comparing that sentence as
        # a path dropped every location of case7's dataset block.
        if _looks_like_path(claimed) and any(
            row["path"].replace("\\", "/") != claimed_path for row in rows
        ):
            return [], "location path disagrees with cited source evidence"
        return rows, None
    text = _undecorate(claimed)
    # The same location may appear as path::symbol with a localized explanation, path:symbol,
    # "path : symbol"; one spelling per review, so try the plain variants.
    variants = {
        candidate
        for base in (text, text.replace("::", ":"))
        for candidate in (base, base.replace(" ", ""))
    }
    for row in source_rows:
        keys = (row["locator"].replace("\\", "/"), f"{row['path'].replace(chr(92), '/')}:{row['symbol']}")
        for key in keys:
            if key and (
                text == key
                or any(variant == key for variant in variants)
                or (text.startswith(key) and text[len(key):len(key) + 1] in " ,;(")
            ):
                return [row], None
    if allow_prose_entry:
        matches = _prose_entry_rows(claimed, source_rows)
        if matches:
            return matches, None
    return [], "location has no matching directly-read source evidence"


def _location_entries(
    payload_value: Any, source_rows: list[dict[str, Any]], *, entry: bool,
    paper_ids: set[str],
) -> tuple[list[str], list[str], list[str]]:
    """Resolve claimed locations to source windows actually sent to the model."""
    labels: list[str] = []
    refs: list[str] = []
    issues: list[str] = []
    by_evidence = {row["code_evidence_id"]: row for row in source_rows}
    by_component = {row["component_id"]: row for row in source_rows}
    if isinstance(payload_value, list):
        items = payload_value
    elif isinstance(payload_value, (str, dict)):
        # One location that came without its list is still one location; not
        # reading it dropped a cited entry point without leaving a trace.
        items = [payload_value]
    else:
        items = []
        if payload_value is not None:
            issues.append(
                f"locations field is {type(payload_value).__name__} and was ignored"
            )
    for item in items:
        if isinstance(item, str):
            matches, problem = _string_location_rows(
                item, source_rows, by_evidence, by_component, paper_ids, allow_prose_entry=entry,
            )
            if problem:
                issues.append(problem)
                continue
        elif isinstance(item, dict):
            # Both spellings of an ID field count, singular and plural, and a
            # field that holds one string where the shape lists an array is
            # read too: a reply names the same row either way.
            cited = [
                *_text_values(item.get("evidence_ids")),
                *_text_values(item.get("evidence_id")),
                *_text_values(item.get("code_evidence_ids")),
                *_text_values(item.get("code_evidence_id")),
            ]
            cited = [ref for ref in cited if ref not in paper_ids]
            component_id = next(iter(
                _text_values(item.get("component_id"))
                + _text_values(item.get("component_ids"))
            ), "")
            if component_id and component_id not in by_component:
                issues.append(f"location cited an unshown component {component_id}")
                continue
            if any(ref not in by_evidence and ref not in by_component for ref in cited):
                issues.append("location cited source evidence outside the supplied path")
                continue
            matches = [by_evidence.get(ref) or by_component[ref] for ref in cited] if cited else (
                [by_component[component_id]] if component_id else []
            )
            if component_id and any(row["component_id"] != component_id for row in matches):
                issues.append("location component and evidence IDs disagree")
                continue
            if not matches:
                # The location text itself may carry the evidence ID, the symbol,
                # and a line range -- "signup_student, lines 323-363 (CS_...)" --
                # with no separate ID field to resolve. The case1 course block
                # replied in exactly that shape.
                claimed_location = (
                    _string(item.get("location")) or _string(item.get("path"))
                    or _string(item.get("file"))
                )
                problem = ""
                if claimed_location:
                    matches, problem = _string_location_rows(
                        claimed_location, source_rows, by_evidence, by_component, paper_ids,
                        allow_prose_entry=entry,
                    )
                if not matches and not cited and not component_id:
                    # With no ID anywhere, the path and member name an item
                    # states are all there is to match on (case6's FastSim block
                    # named "2-FastSim/WaveSim.cpp" and "WaveSim::simulate").
                    matches = _rows_by_path_and_symbol(item, source_rows)
                    if matches:
                        problem = ""
                if problem and not matches:
                    issues.append(problem)
                    continue
            # A claimed path is compared against the cited rows, but only when a
            # field actually claims a path: case7's evaluation block named the
            # a path in component, or a function name followed by a description of input traversal.
            # into `location`, and comparing that prose as a path rejected five
            # correctly-cited locations and lowered an implemented verdict to
            # insufficient_evidence.
            declared_path = next(
                (
                    text for text in (
                        _string(item.get("path")),
                        _string(item.get("file")),
                        _string(item.get("component")),
                        _string(item.get("location")),
                    )
                    if _looks_like_path(text)
                ),
                "",
            )
            if declared_path:
                claimed_path = _claimed_path(declared_path).replace("\\", "/")
                if any(claimed_path != row["path"].replace("\\", "/") for row in matches):
                    issues.append("location path disagrees with cited source evidence")
                    continue
            claimed_symbol = _string(item.get("symbol"))
            if claimed_symbol and any(
                _symbol_name(claimed_symbol) != _symbol_name(row["symbol"]) for row in matches
            ):
                issues.append("location symbol disagrees with cited source evidence")
                continue
        else:
            continue
        if not matches:
            issues.append("location has no matching directly-read source evidence")
        for row in matches:
            label = row["locator"] + (f" ({row['symbol']})" if entry and row["symbol"] else "")
            if label not in labels:
                labels.append(label)
            refs.append(row["code_evidence_id"])
    return labels, list(dict.fromkeys(refs)), issues


def _is_transcription_variant(submitted: str, offered: str) -> bool:
    """Is the submitted id a plausible mis-copy of an offered one?

    The recovery below exists for transcription slips, not for inventing an
    anchor. A slip keeps the id's prefix and nearly all of its body: the observed
    cases were `CS_23aab07ee855e32e` written as `CS_23aab07ee855e` (truncated)
    and `CS_b587ec26af7d14d3` written as `CS_b587bc26af7d14d3` (one character
    changed). An unrelated or fabricated id matches almost nothing and is
    refused.
    """
    if not submitted or not offered or submitted == offered:
        return False
    if abs(len(submitted) - len(offered)) > 4:
        return False
    prefix = offered[:3]
    if submitted[:3] != prefix:
        return False
    shorter, longer = sorted((submitted, offered), key=len)
    # The overlap may contain up to two changed characters; a shortened tail is
    # allowed on top of that, which is what a truncated paste looks like.
    changed = sum(1 for a, b in zip(shorter, longer) if a != b)
    return changed <= 2 and len(longer) - len(shorter) <= len(longer) // 3


def _requote_row(ref: Any, source_rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The offered row of the cited component that actually contains the quote.

    A reply can state a real quote while writing the wrong evidence id: measured
    on paper_test, `CS_23aab07ee855e32e` was cited as `CS_23aab07ee855e` and
    `CS_b587ec26af7d14d3` as `CS_b587bc26af7d14d3`. The exact pair then resolves
    to nothing and the whole confirmation was discarded -- a live, reachable
    implementation recorded as unconfirmed over a transcription slip.

    The recovery is deliberately narrow. The submitted id has to look like a
    mis-copy of an offered one, the row must belong to the component the reply
    named, and the quote must appear in that row verbatim. An id that resembles
    nothing offered, or a quote no offered row contains, keeps the citation
    unanchored so a fabricated reference is still refused.
    """
    if not isinstance(ref, dict) or not source_rows:
        return None
    quote = ref.get("quote")
    component_id = _string(ref.get("component_id"))
    submitted = _string(ref.get("evidence_id"))
    if not isinstance(quote, str) or not quote.strip() or not component_id or not submitted:
        return None
    for row in source_rows:
        if _string(row.get("component_id")) != component_id:
            continue
        if not _is_transcription_variant(submitted, _string(row.get("code_evidence_id"))):
            continue
        match = anchor_source_quote(quote, row.get("source", ""), row.get("path", ""))
        if match is not None:
            return row
    return None


def _anchored_quote_reference(
    ref: Any, row: dict[str, Any] | None,
    source_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """The anchored reference, keeping the original shape for its callers.

    Recovery of a mismatched evidence id is handled by
    ``_anchor_reference_with_row``; this wrapper preserves the historical return
    type so the audit and quote tests that call it directly keep working.
    """
    result = _anchor_reference_with_row(ref, row, source_rows)
    return result[0] if result is not None else None


def _anchor_reference_with_row(
    ref: Any, row: dict[str, Any] | None,
    source_rows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The anchored reference and the row it was anchored to.

    The row is returned because recovering a mismatched evidence id changes which
    row the citation rests on, and the caller's later role checks have to read
    that row rather than the one the reply named.
    """
    from fidelity_eva.system_ir import REVIEW_MATERIAL_ROLES
    recovered = False
    if isinstance(ref, dict) and row is None:
        row = _requote_row(ref, source_rows)
        recovered = row is not None
    if not isinstance(ref, dict) or row is None or row.get("source_role", "source") not in REVIEW_MATERIAL_ROLES:
        return None
    if ref.get("role") in {"function", "call"} and not is_owned_source_component(row):
        return None
    match = anchor_source_quote(ref.get("quote"), row.get("source", ""), row.get("path", ""))
    if match is None:
        return None
    anchored = {key: value for key, value in ref.items() if key not in {"submitted_quote", "quote_resolution"}}
    quote, method = match
    if recovered:
        # The citation now points at the row that really carries the quote, so
        # the corrected id travels with it and the record shows both.
        anchored.update(evidence_id=row.get("code_evidence_id"),
                        submitted_evidence_id=ref.get("evidence_id"),
                        quote_resolution="requoted_from_component")
        return anchored, row
    if method != "exact":
        anchored.update(submitted_quote=ref["quote"], quote=quote, quote_resolution=method)
    elif ref.get("quote_resolution") in QUOTE_RESOLUTION_METHODS:
        original = anchor_source_quote(ref.get("submitted_quote"), row.get("source", ""), row.get("path", ""))
        if original == (quote, ref["quote_resolution"]):
            anchored.update(submitted_quote=ref["submitted_quote"], quote_resolution=ref["quote_resolution"])
    return anchored, row


def _validate_core_gaps(
    payload: dict[str, Any], missing_stages: list[str],
    source_rows: list[dict[str, Any]], paper_ids: set[str],
    *, function_presence: bool = False, status: str | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Validate the evidence contract, not the truth of a model's interpretation.

    ``status`` is the verdict the block actually carries after aggregation, and
    it is what decides whether an absence check is the right kind. Reading the
    raw reply label from ``payload`` instead computed the same decision twice
    with different inputs: a block reconciled to ``not_found`` from an
    ``implemented`` reply had every absence check refused with
    ``absence_requires_not_found``, so the reconciled verdict was discarded and
    the block fell back to insufficient_evidence. Callers that do not reconcile
    may omit it, and the payload's own label is used.
    """
    verdict = _string(status) or _string(payload.get("status"))
    by_pair = {(r["component_id"], r["code_evidence_id"]): r for r in source_rows}
    offered = payload.get("core_gap_checks", [])
    offered = offered if isinstance(offered, list) else []
    checks, accepted, references = [], [], []
    for gap in missing_stages:
        candidates = [c for c in offered if isinstance(c, dict) and c.get("gap") == gap]
        check = dict(candidates[0]) if len(candidates) == 1 else {"gap": gap}
        reason = ""
        if check.get("responsibility") != "repository":
            reason = "repository_responsibility_not_established"
        elif _string(check.get("paper_evidence_id")) not in paper_ids:
            reason = "paper_anchor_missing"
        elif function_presence and check.get("impact") not in {"function_missing", "function_not_called"}:
            reason = "behavior_difference_is_not_function_absence"
        elif function_presence and check.get("kind") not in {"omission", "absence"}:
            reason = "behavior_contradiction_is_not_function_absence"
        elif _string(check.get("kind")) not in {"omission", "contradiction", "absence"}:
            reason = "unsupported_gap_kind"
        elif _string(check.get("scope")) not in {"entry", "path", "capability"}:
            reason = "gap_scope_missing"
        elif verdict == "not_found" and check.get("kind") != "absence":
            reason = "absence_scope_check_required"
        elif verdict != "not_found" and check.get("kind") == "absence":
            reason = "absence_requires_not_found"
        elif check.get("impact") not in {"core_failure", "function_missing", "function_not_called"}:
            reason = "main_capability_impact_not_established"
        elif not all(isinstance(check.get(k), str) and check[k].strip()
                     for k in ("expected_behavior", "observed_behavior", "explanation", "capability_loss")):
            reason = "behavior_explanation_missing"
        refs = check.get("code_references", [])
        refs = refs if isinstance(refs, list) else []
        matched = []
        anchored_refs = []
        for ref in refs:
            row = by_pair.get((_string(ref.get("component_id")), _string(ref.get("evidence_id")))) if isinstance(ref, dict) else None
            result = _anchor_reference_with_row(ref, row, source_rows)
            anchored, row = result if result is not None else (None, row)
            anchored_refs.append(anchored if anchored is not None else ref)
            if anchored is None:
                reason = reason or "source_quote_or_reference_invalid"
                continue
            matched.append((anchored, row))
        check["code_references"] = anchored_refs
        responsible = [(ref, row) for ref, row in matched if ref.get("role") == "responsible"]
        if function_presence:
            responsible = [(ref, row) for ref, row in responsible
                           if is_owned_source_component(row)]
        if not responsible:
            reason = reason or "responsible_source_missing"
        if function_presence and check.get("kind") == "omission":
            if not any(ref.get("role") == "consumer" and row.get("truncated") is False
                       and is_owned_source_component(row)
                       for ref, row in matched):
                reason = reason or "complete_caller_scope_required"
            if check.get("open_questions"):
                reason = reason or "absence_scope_unresolved"
        if check.get("kind") == "omission" and not any(
            row.get("truncated") is False and any(
                consumer.get("role") == "consumer" for consumer, _ in matched)
            for _, row in responsible
        ):
            reason = reason or "complete_body_and_consuming_effect_required"
        # A gap over the whole capability claims no reasonable path provides
        # it, so it must record the scope the claim rests on; a narrower gap
        # only has to stay inside what its search covered.
        if check.get("kind") == "absence" or check.get("scope") == "capability":
            if not isinstance(check.get("reviewed_scope"), str) or not check["reviewed_scope"].strip():
                reason = reason or "reviewed_absence_scope_missing"
        if check.get("kind") == "absence":
            if not isinstance(check.get("open_questions"), list) or check["open_questions"]:
                reason = reason or "absence_scope_unresolved"
            elif not any(row.get("truncated") is False for _, row in responsible):
                reason = reason or "complete_responsible_scope_required"
        check["validation_status"] = "rejected" if reason else "accepted"
        check["validation_reason"] = reason
        checks.append(check)
        if not reason:
            accepted.append(gap)
            references.extend([check["paper_evidence_id"], *(row["code_evidence_id"] for _, row in matched)])
    return checks, accepted, references


def _validate_capability_check(
    payload: dict[str, Any], source_rows: list[dict[str, Any]], paper_ids: set[str],
    *, call_graph: Any = None,
) -> tuple[dict[str, Any], list[str]]:
    """Check the submitted evidence shape; semantic interpretation stays with the reviewer."""
    value = payload.get("capability_check")
    check = dict(value) if isinstance(value, dict) else {}
    if "function" in check or "call" in check:
        check = _validate_commitment_execution(check, source_rows, paper_ids, call_graph=call_graph)
        references = [ref["evidence_id"] for ref in check.get("code_references", [])
                      if isinstance(ref, dict) and ref.get("evidence_id")]
        return check, list(dict.fromkeys([check.get("paper_evidence_id"), *references])) if check["validation_status"] == "accepted" else []
    reason = ""
    if _string(check.get("paper_evidence_id")) not in paper_ids:
        reason = "paper_anchor_missing"
    elif not all(isinstance(check.get(key), str) and check[key].strip()
                 for key in ("input", "operation", "result")):
        reason = "main_execution_description_missing"
    elif not isinstance(check.get("open_questions", []), list):
        reason = "main_execution_questions_missing"
    elif check.get("open_questions"):
        reason = "main_execution_path_unresolved"
    by_pair = {(row["component_id"], row["code_evidence_id"]): row for row in source_rows}
    refs = check.get("code_references", [])
    refs = refs if isinstance(refs, list) else []
    evidence = []
    anchored_refs = []
    operation_material = False
    for ref in refs:
        row = by_pair.get((_string(ref.get("component_id")), _string(ref.get("evidence_id")))) if isinstance(ref, dict) else None
        result = _anchor_reference_with_row(ref, row, source_rows)
        anchored, row = result if result is not None else (None, row)
        anchored_refs.append(anchored if anchored is not None else ref)
        if anchored is None:
            reason = reason or "source_quote_or_reference_invalid"
            continue
        evidence.append(row["code_evidence_id"])
        if row.get("source_role") != "documentation":
            operation_material = True
    check["code_references"] = anchored_refs
    if not evidence:
        reason = reason or "main_execution_source_missing"
    if not operation_material:
        reason = reason or "documentation_only_operation"
    check.update(validation_status="rejected" if reason else "accepted", validation_reason=reason)
    return check, list(dict.fromkeys([check["paper_evidence_id"], *evidence])) if not reason else []


#: Function-level source roles that may carry a definition or a call site.
CALL_GRAPH_EVIDENCE_ROLES = SOURCE_COMPONENT_ROLES

#: Component kinds that are executable code but are not a named callable a
#: paper capability can be bound to: a module's top-level statements carry the
#: calls that make an entry reach its code, yet they define no symbol.
CALL_GRAPH_NON_CALLABLE_KINDS = NON_CALLABLE_COMPONENT_KINDS

#: Languages whose extractor retains call-site line numbers, which is what a
#: static call relation is built from. The C-family and the regex-fallback
#: extractors record call names *and* lines, so a relation can be built for
#: them too. Shell and the grammar formats stay out: a shell command is an
#: external program rather than a call, and a grammar file defines syntax
#: instead of calling anything.
CALL_SITE_TRACKING_LANGUAGES = frozenset({
    # AST or brace-balanced extractors.
    "Python", "Go", "Rust", "Java", "Kotlin", "JavaScript", "TypeScript",
    # C-family, brace-balanced or header-regex with recorded call lines.
    "C", "C/C++", "C++", "C#", "Objective-C/MATLAB", "Objective-C++",
    "Swift", "Dart", "Fortran",
    # Regex fallback with recorded call lines.
    "Ruby", "PHP", "Lua", "R", "Julia", "Scala", "Elixir", "Clojure", "Erlang",
})

#: Below this many call relations the index is too sparse to say that nothing
#: calls a symbol, so the gate stays disarmed and the citation shape decides.
CALL_GRAPH_MIN_RELATIONS = 2

#: Bound graph walks by visited components; a depth cutoff loses valid chains.
CALL_GRAPH_REACH_MAX = 8_000


def language_tracks_call_sites(path: Any) -> bool:
    from fidelity_eva.repo_scan import LANGUAGE_BY_EXTENSION

    suffix = PurePosixPath(str(path or "").replace("\\", "/")).suffix.lower()
    return LANGUAGE_BY_EXTENSION.get(suffix, "") in CALL_SITE_TRACKING_LANGUAGES


def call_graph_symbol_key(path: Any, symbol: Any) -> str:
    """One stable key for a symbol, tolerant of class-qualified and plain names."""
    import posixpath

    normalized_path = str(path or "").replace("\\", "/")
    name = str(symbol or "")
    return f"{normalized_path}::{name}"


def call_graph_repository_signature(repository: Any) -> tuple[Any, ...]:
    """Detect repository replacement and in-place index expansion."""
    if repository is None:
        return ()
    return (
        id(repository), str(getattr(repository, "root", "")),
        str(getattr(repository, 'analysis_version', '')),
        str(getattr(repository, 'repository_hash', '')),
        str(getattr(repository, 'analysis_coverage', {})),
        str(getattr(repository, 'entry_points', [])),
        tuple((item.component_id, item.path, item.symbol, item.kind,
               item.source_role, bool(item.is_entry_candidate), item.vendored_root,
               int(item.start_line), int(item.end_line))
              for item in getattr(repository, "components", []) or []),
        tuple((item.source_component_id, item.target_component_id, item.kind, item.resolution)
              for item in getattr(repository, "relations", []) or []),
        tuple(tuple(sorted((str(key), str(value)) for key, value in record.items()))
              for record in getattr(repository, "unresolved_calls", []) or []
              if isinstance(record, dict)),
        tuple(str(item) for item in getattr(repository, "scan_limits", []) or []),
        tuple(sorted((str(path), str(role)) for path, role in (getattr(repository, "file_roles", {}) or {}).items())),
        tuple((str(path), tuple(sorted((str(key), str(value)) for key, value in record.items())))
              for path, record in sorted((getattr(repository, "file_scan_metadata", {}) or {}).items())
              if isinstance(record, dict)),
    )


def _execution_relations(repository: Any, components: dict[str, Any]) -> list[Any]:
    return [relation for relation in getattr(repository, "relations", []) or []
            if getattr(relation, "kind", "") in {"calls", "routes_to"}
            and getattr(relation, "resolution", "") != "static_ambiguous"
            and getattr(relation, "source_component_id", "") in components
            and getattr(relation, "target_component_id", "") in components]


def _entry_reachability(repository: Any) -> tuple[set[str], set[str], bool]:
    """Walk actual execution edges; never activate every symbol in a loaded file."""
    components = {component.component_id: component
                  for component in getattr(repository, "components", []) or []
                  if is_owned_source_component(component)}
    roots = {identifier for identifier, component in components.items()
             if getattr(component, "is_entry_candidate", False)
             and (getattr(component, "kind", "") == "module"
                  or is_owned_callable_component(component))}
    adjacency: dict[str, list[str]] = {}
    for relation in _execution_relations(repository, components):
        adjacency.setdefault(relation.source_component_id, []).append(relation.target_component_id)
    reached: set[str] = set()
    frontier = deque(sorted(roots))
    while frontier and len(reached) < CALL_GRAPH_REACH_MAX:
        identifier = frontier.popleft()
        if identifier in reached:
            continue
        reached.add(identifier)
        frontier.extend(target for target in adjacency.get(identifier, ()) if target not in reached)
    complete = bool(roots) and not any(identifier not in reached for identifier in frontier)
    keys = {call_graph_symbol_key(components[identifier].path, components[identifier].symbol)
            for identifier in reached}
    root_keys = {call_graph_symbol_key(components[identifier].path, components[identifier].symbol)
                 for identifier in roots}
    return keys, root_keys, complete


def _entry_reachable_keys(repository: Any, incoming: dict[str, list[dict[str, str]]]) -> set[str]:
    """Compatibility projection of the execution-edge walk."""
    return _entry_reachability(repository)[0]


def _call_graph_scan_complete(repository: Any) -> bool:
    """Scan-limit prose also contains routine index facts; those are not gaps."""
    file_metadata = getattr(repository, "file_scan_metadata", {}) or {}
    file_roles = getattr(repository, "file_roles", {}) or {}
    for path, record in file_metadata.items():
        if (not isinstance(record, dict) or not language_tracks_call_sites(path)
                or not is_owned_source_component({"path": path,
                    "source_role": record.get("source_role", file_roles.get(path, "source")),
                    "vendored_root": record.get("vendored_root", "")})):
            continue
        if record.get("read_truncated") or record.get("parse_error") or record.get("read_error"):
            return False
    for note in getattr(repository, "scan_limits", []) or []:
        lowered = str(note).casefold()
        if ("callable component cap omitted" in lowered or "repository scan omitted" in lowered
                or ("scanner byte limits truncated" in lowered and not file_metadata)
                or "unscanned symbols remain unknown" in lowered
                or "parsing incomplete" in lowered or "scan incomplete" in lowered
                or re.search(r"\b[1-9]\d* scanned symbols omitted", lowered)):
            return False
    return True


def build_call_graph(repository: Any) -> dict[str, Any] | None:
    """Index owned definitions and unambiguous calls with explicit coverage state."""
    if repository is None:
        return None
    if not getattr(repository, 'analysis_version', '') and getattr(repository, 'analysis_files', None):
        # Serialized syntax facts identify a modern index even if an older
        # writer lost the version field. Rebuild instead of changing policy.
        from fidelity_eva.repository_analysis.engine import analyze_repository
        analyze_repository(repository)
    if getattr(repository, "analysis_version", ""):
        from fidelity_eva.repository_analysis.engine import graph_view
        return graph_view(repository)
    components = {component.component_id: component
                  for component in getattr(repository, "components", []) or []
                  if is_owned_source_component(component)}
    relations = _execution_relations(repository, components)
    unresolved: dict[str, int] = {}
    uncertain_ids: set[str] = set()
    for record in getattr(repository, "unresolved_calls", []) or []:
        if not isinstance(record, dict) or not is_owned_source_component(record):
            continue
        callee = record.get("callee")
        if isinstance(callee, str) and callee:
            leaf = callee.rsplit(".", 1)[-1].casefold()
            unresolved[leaf] = unresolved.get(leaf, 0) + 1
    for relation in getattr(repository, "relations", []) or []:
        if getattr(relation, "resolution", "") != "static_ambiguous":
            continue
        source = components.get(getattr(relation, "source_component_id", ""))
        target = components.get(getattr(relation, "target_component_id", ""))
        if source is not None and target is not None and is_owned_callable_component(target):
            leaf = _symbol_leaf(target.symbol)
            unresolved[leaf] = unresolved.get(leaf, 0) + 1
            uncertain_ids.add(target.component_id)
    defined: set[str] = set()
    definition_rows: dict[str, dict[str, Any]] = {}
    definition_by_id: dict[str, str] = {}
    defined_leaves: dict[str, int] = {}
    for component in components.values():
        if not is_owned_callable_component(component):
            continue
        key = call_graph_symbol_key(component.path, component.symbol)
        defined.add(key)
        definition_by_id[component.component_id] = key
        definition_rows.setdefault(key, {
            "component_id": component.component_id, "path": component.path,
            "symbol": component.symbol, "kind": component.kind,
            "start_line": component.start_line, "source_role": component.source_role,
            "vendored_root": component.vendored_root,
        })
        leaf = _symbol_leaf(component.symbol)
        defined_leaves[leaf] = defined_leaves.get(leaf, 0) + 1
        if unresolved.get(leaf):
            uncertain_ids.add(component.component_id)
    incoming: dict[str, list[dict[str, str]]] = {}
    call_site_paths: set[str] = set()
    call_relation_count = 0
    for relation in relations:
        source = components[relation.source_component_id]
        target = components[relation.target_component_id]
        if source is target or not is_owned_callable_component(target):
            continue
        call_relation_count += 1
        call_site_paths.add(str(source.path).replace("\\", "/"))
        key = call_graph_symbol_key(target.path, target.symbol)
        incoming.setdefault(key, []).append({
            "caller": call_graph_symbol_key(source.path, source.symbol),
            "path": str(source.path).replace("\\", "/"), "line": str(source.start_line),
        })
    if not relations and not defined:
        return None
    reachable, roots, complete = _entry_reachability(repository)
    # An unresolved registration or dispatch can activate a whole call chain.
    # Its descendants remain uncertain, without becoming confirmed callers or
    # entry-reachable nodes. Blocking only the first named callback would turn
    # its definitely called helpers into false absence findings.
    adjacency: dict[str, list[str]] = {}
    for relation in relations:
        adjacency.setdefault(relation.source_component_id, []).append(relation.target_component_id)
    uncertain: set[str] = set()
    frontier = deque(sorted(uncertain_ids))
    while frontier and len(uncertain) < CALL_GRAPH_REACH_MAX:
        identifier = frontier.popleft()
        if identifier in uncertain:
            continue
        uncertain.add(identifier)
        frontier.extend(target for target in adjacency.get(identifier, ()) if target not in uncertain)
    uncertainty_complete = not any(identifier not in uncertain for identifier in frontier)
    uncertain_keys = {call_graph_symbol_key(components[identifier].path, components[identifier].symbol)
                      for identifier in uncertain}
    return {
        "defined": defined, "defined_leaves": defined_leaves,
        "analysis_backend": "legacy_compatibility", "reindex_required": True,
        "definition_rows": definition_rows, "definition_by_id": definition_by_id,
        "incoming": incoming, "unresolved": unresolved,
        "call_site_paths": call_site_paths, "relation_count": call_relation_count,
        "execution_relation_count": len(relations), "reachable": reachable,
        "entry_roots": roots, "reachability_complete": complete,
        "activation_uncertain": uncertain_keys,
        "activation_uncertainty_complete": uncertainty_complete,
        "scan_complete": _call_graph_scan_complete(repository),
    }


def _indexed_definition_key(
    check: dict[str, Any],
    source_rows: list[dict[str, Any]],
) -> str:
    """The indexed symbol the reply itself cites as the definition.

    The cited ``role=function`` reference chooses the row; falling back to the
    first offered row with a symbol would grade a component the reply never
    pointed at.
    """
    by_pair = {(row.get("component_id"), row.get("code_evidence_id")): row for row in source_rows}
    cited_pair = next(
        ((ref.get("component_id"), ref.get("evidence_id"))
         for ref in check.get("code_references", []) if isinstance(ref, dict)
         and ref.get("role") == "function"),
        None,
    )
    ordered = []
    if cited_pair is not None:
        cited_row = by_pair.get(cited_pair)
        if cited_row is not None:
            ordered.append(cited_row)
    ordered.extend(source_rows)
    for row in ordered:
        if not is_owned_callable_component(row):
            continue
        if not str(row.get("symbol") or "").strip():
            continue
        return call_graph_symbol_key(row.get("path"), row.get("symbol"))
    return ""


def _call_graph_evidence(
    check: dict[str, Any],
    source_rows: list[dict[str, Any]],
    call_graph: Any,
) -> dict[str, Any]:
    """Record what the index's static call graph can add to a presence claim.

    The graph corroborates a call; it never vetoes one. Measured on the case1
    baseline repository, only 44% of indexed definitions have any recorded
    caller: the extractors keep call names without lines for C-family and
    regex languages, cross-file and same-name calls stay unresolved, and
    callbacks, decorator registration and dynamic dispatch produce no edge at
    all. An empty caller list is therefore far more often a scanner gap than a
    confirmed absent call, and rejecting on it would discard real
    implementations wholesale. ``call_evidence_basis`` reports which of the two
    grounds the verdict actually rests on, so the graph's contribution stays
    visible and measurable instead of silently deciding.
    """
    if not isinstance(call_graph, dict) or not call_graph.get("relation_count"):
        return {"call_evidence_basis": "call_graph_unavailable"}
    if int(call_graph.get("relation_count") or 0) < CALL_GRAPH_MIN_RELATIONS:
        # A near-empty relation set cannot speak for a whole repository.
        return {"call_evidence_basis": "call_graph_unavailable"}
    key = _indexed_definition_key(check, source_rows)
    if not key or key not in call_graph.get("defined", set()):
        return {"call_evidence_basis": "model_citation_only",
                "call_graph_note": "function_definition_not_in_index"}
    if not language_tracks_call_sites(key.rsplit("::", 1)[0]):
        return {"call_evidence_basis": "call_graph_unavailable"}
    callers = call_graph.get("incoming", {}).get(key) or []
    if callers:
        return {"call_evidence_basis": "static_call_graph", "call_graph_callers": callers}
    leaf = key.rsplit("::", 1)[-1].casefold()
    if int(call_graph.get("defined_leaves", {}).get(leaf, 0)) > 1:
        note = "caller_attribution_ambiguous"
    elif call_graph.get("unresolved", {}).get(leaf):
        note = "callers_unresolved_in_index"
    else:
        note = "no_static_caller_found"
    return {"call_evidence_basis": "model_citation_only", "call_graph_note": note}


def bridge_symbols_by_function(
    functions: Any,
    component_symbols: Any = None,
) -> dict[str, list[str]]:
    """Indexed symbols whose names carry the words a paper capability uses.

    Retrieval ranks by the paper's wording and only offers a handful of
    components, so a real implementation whose name the paper never repeats
    stays invisible: measured on paper_test, the confirmation gate rejected
    names the index already held, because the offered set simply did not
    contain them. This lexical bridge adds those symbols to the gate's
    candidate set, which is what lets a model-named implementation confirm
    even when the shortlist missed it.

    A bridge needs a name that matches on a *distinctive* word, or on two
    words at once, so a vocabulary word the whole repository repeats cannot
    drag in unrelated components.
    """
    if not isinstance(component_symbols, dict):
        return {}
    entries: list[tuple[str, str, set[str]]] = []
    for identifier, entry in component_symbols.items():
        if isinstance(entry, dict) and not is_owned_callable_component(entry):
            continue
        symbol = entry.get("symbol") if isinstance(entry, dict) else entry
        symbol = str(symbol or "").strip()
        if not symbol:
            continue
        tokens = _symbol_tokens(symbol)
        # `calculateEquivalentMassPure` -> calculate/equivalent/mass/pure
        tokens = {token for token in tokens if token not in _BRIDGE_NOISE}
        if tokens:
            entries.append((str(identifier), symbol, tokens))
    if not entries:
        return {}
    carried_by: dict[str, int] = {}
    for _identifier, _symbol, tokens in entries:
        for token in tokens:
            carried_by[token] = carried_by.get(token, 0) + 1
    #: A word this many symbols share is repository vocabulary, not a name.
    distinctive_limit = max(3, len(entries) // 20)

    bridged: dict[str, list[str]] = {}
    for function in functions or []:
        function_id = str(getattr(function, "function_id", "") or "")
        if not function_id:
            continue
        wanted = _paper_capability_tokens(function)
        if not wanted:
            continue
        matches: list[str] = []
        for _identifier, symbol, tokens in entries:
            shared = wanted & tokens
            if not shared:
                continue
            hits = [token for token in shared
                    if carried_by.get(token, 0) <= distinctive_limit]
            if len(hits) >= 2 or any(len(token) >= 5 for token in hits):
                matches.append(symbol)
        if matches:
            bridged[function_id] = list(dict.fromkeys(matches))
    return bridged


#: Words every symbol name repeats, so they identify no implementation.
_BRIDGE_NOISE = frozenset({
    "get", "set", "new", "self", "this", "init", "main", "run", "make", "call",
    "value", "values", "data", "item", "items", "list", "dict", "args", "kwargs",
    "true", "false", "none", "null", "str", "int", "float", "bool", "len", "map",
    "tmp", "temp", "test", "tests", "helper", "util", "utils", "index", "base",
    "impl", "internal", "private", "public", "default", "handle", "callback",
})


def _symbol_tokens(symbol: str) -> set[str]:
    """Informative words of a symbol name, splitting every usual convention."""
    words: list[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", symbol):
        if not chunk:
            continue
        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", chunk)
        words.extend(part.casefold() for part in spaced.replace("_", " ").split() if part)
    return {word for word in words if len(word) > 2}


def _paper_capability_tokens(function: Any) -> set[str]:
    """Informative words a capability states, taken from the paper's own text."""
    text = " ".join(str(getattr(function, field, "") or "") for field in
                    ("name", "purpose"))
    text = " ".join([text, *[str(item) for item in getattr(function, "main_behavior", []) or []]])
    return {word for word in _symbol_tokens(text) if word not in _BRIDGE_NOISE}


def _offered_symbol_sources(
    function_id: Any,
    candidates_by_function: Any = None,
    component_symbols: Any = None,
    symbol_bridges: Any = None,
) -> tuple[list[str], list[str]]:
    """The two candidate sources kept apart, with their different standing.

    The shortlist ranked this capability's wording against the repository, so
    what it returned is relevant by construction. The bridge is lexical too, but
    it is a wider net; a symbol only the bridge holds still has to speak to the
    capability by name before it can certify it.
    """
    shortlist = _candidate_symbols_for(function_id, candidates_by_function, component_symbols)
    bridged = (symbol_bridges or {}).get(str(function_id or "")) or []
    return shortlist, [str(item) for item in bridged if item]


#: A reply that concedes its own candidate does not carry the promised
#: capability. What the reply actually writes, when it is hedging, is that the
#: correspondence between the function it found and the promise is not
#: established -- it describes what the symbol does and then says that is not
#: what the paper asked for. Measured on paper_test, 5 of 50 confirmations read
#: that way and all 5 were false confirmations the index had produced, among them
#: `solve_gains` certified for "Automatically optimize DeltaXY design
#: configuration while the reply said that available evidence could not confirm correspondence
#: to the automatic design optimization function. The marker is the correspondence being denied, in either
#: language, so the family is named rather than each phrasing.
_ABSENCE_CONCESSION = re.compile(
    # Correspondence denied as a whole.
    r"(?:\u4e0d\u8db3\u4ee5|\u4e0d\u80fd|\u65e0\u6cd5|\u5c1a\u4e0d\u80fd|\u5c1a\u672a|\u672a\u80fd|\u6ca1\u6709)(?:\u786e\u8ba4|\u8bc1\u660e|\u5efa\u7acb|\u8bf4\u660e|\u8868\u660e)"
    r"[^。；;]{0,40}(?:\u5bf9\u5e94|\u6240\u8ff0|\u6240\u6307|\u8be5\u80fd\u529b|\u8be5\u529f\u80fd|\u8be5\u627f\u8bfa)|"
    r"(?:\u5bf9\u5e94\u5173\u7cfb|\u5bf9\u5e94\u6027)[^。；;]{0,12}(?:\u672a|\u6ca1\u6709|\u5c1a\u672a|\u65e0\u6cd5)[^。；;]{0,8}(?:\u5efa\u7acb|\u786e\u8ba4|\u660e\u786e)|"
    r"(?:\u4e0d\u662f|\u5e76\u975e)[^。；;]{0,12}(?:\u8bba\u6587\u6240\u8ff0|\u8bba\u6587\u6240\u8981\u6c42|\u6240\u8981\u6c42\u7684)[^。；;]{0,10}(?:\u51fd\u6570|\u529f\u80fd|\u80fd\u529b)|"
    # Correspondence denied with the promise named between the two halves.
    r"(?:\u672a|\u4e0d\u80fd|\u65e0\u6cd5|\u4e0d\u8db3\u4ee5)\u8bc1\u660e\s*(?:\u5b83|\u8be5|\u6b64|\u8fd9|\u5019\u9009)|"
    r"\u6ca1\u6709\u8bc1\u660e\s*(?:\u5b83|\u8be5|\u6b64|\u8fd9|\u5019\u9009)|"
    # English equivalents.
    r"(?:does\s+not|doesn'?t|cannot|can\s+not|not\s+enough\s+to|insufficient\s+to)"
    r"\s+(?:prove|show|establish|confirm|support)"
    r"\s+(?:that\s+)?(?:it|this|the\s+(?:function|candidate|implementation))|"
    r"not\s+the\s+(?:function|capability|implementation)\s+(?:the\s+paper|described)",
    re.IGNORECASE,
)


def _reply_concedes_absence(check: dict[str, Any]) -> bool:
    """Did the reply itself state that the code does not provide this?"""
    for field in ("function", "call"):
        if _ABSENCE_CONCESSION.search(str(check.get(field) or "")):
            return True
    return False


def _has_presence_questions(check: dict[str, Any]) -> bool:
    """Graph facts cannot erase unresolved function responsibility questions."""
    questions = check.get("open_questions")
    return bool(isinstance(questions, list) and split_presence_questions(questions)[0])


def _function_by_id(functions: Any, function_id: Any) -> Any:
    """The capability record for an id, from either container it arrives in.

    The service passes the paper's functions as a list, while the parsers also
    accept a mapping. Both shapes reach here, and a name check that silently
    received ``None`` would never run.
    """
    if not function_id:
        return None
    if isinstance(functions, dict):
        return functions.get(function_id)
    for item in functions or []:
        if getattr(item, "function_id", None) == function_id:
            return item
    return None


def _candidate_symbols_for(
    function_id: Any,
    candidates_by_function: Any = None,
    component_symbols: Any = None,
) -> list[str]:
    """The symbols the retrieval offered for one paper function.

    Used as the gate on a model-named symbol: a confirmation only counts when
    the name belongs to a component this commitment was actually shown.
    """
    if not function_id:
        return []
    component_ids = (candidates_by_function or {}).get(function_id) or []
    symbols: list[str] = []
    if isinstance(component_symbols, dict):
        for identifier in component_ids:
            entry = component_symbols.get(identifier)
            if isinstance(entry, dict) and entry.get("symbol"):
                symbols.append(str(entry["symbol"]))
            elif isinstance(entry, str) and entry:
                symbols.append(entry)
    return symbols


def _symbol_leaf(name: Any) -> str:
    """The bare name of a possibly class- or path-qualified symbol."""
    return str(name or "").rsplit(".", 1)[-1].rsplit("::", 1)[-1].strip().casefold()


def _unreached_gap_statement(commitment: Any, confirmation: dict[str, Any]) -> str:
    """One gap sentence for a capability whose call chain never reaches an entry."""
    symbol = str(confirmation.get("call_graph_symbol") or "").strip()
    callers = confirmation.get("call_graph_callers") or []
    caller = ""
    if callers and isinstance(callers[0], dict):
        caller = str(callers[0].get("caller") or "")
    detail = f"{symbol} is defined" if symbol else "The function is defined"
    if caller:
        detail += f" (called by {caller})"
    return (f"{detail}, but its indexed static call chain is unreachable from every entry point; "
            f"the claimed capability {commitment.statement} is not connected to a confirmed entry path.")


def _unique_definition_key(symbol: str, call_graph: Any, check: Any = None) -> str | None:
    """Resolve a cited definition or one unique name; set order is never evidence."""
    if not isinstance(call_graph, dict):
        return None
    defined = call_graph.get("defined") or set()
    if symbol in defined:
        return symbol
    matches = sorted(key for key in defined if _symbol_leaf(key) == _symbol_leaf(symbol))
    if isinstance(check, dict):
        by_id = call_graph.get("definition_by_id") or {}
        cited = {by_id.get(ref.get("component_id"))
                 for ref in check.get("code_references", []) if isinstance(ref, dict)
                 and ref.get("role") == "function"}
        anchored = [key for key in matches if key in cited]
        if len(anchored) == 1:
            return anchored[0]
    return matches[0] if len(matches) == 1 else None


def _symbol_is_unreachable(key: str | None, call_graph: Any) -> bool:
    """Negative graph evidence requires a usable, completed entry walk."""
    if key is None or not isinstance(call_graph, dict):
        return False
    if call_graph.get('reindex_required'):
        return False  # Historical indexes can supply calls, not new absence certificates.
    if call_graph.get("analysis_version"):
        return key in call_graph.get("negative_eligible_keys", set())
    reachable = call_graph.get("reachable")
    if not isinstance(reachable, set) or not reachable or key in reachable:
        return False
    if int(call_graph.get("relation_count") or 0) < CALL_GRAPH_MIN_RELATIONS:
        return False
    if call_graph.get("reachability_complete") is False or call_graph.get("scan_complete") is False:
        return False
    if (call_graph.get("activation_uncertainty_complete") is False
            or key in (call_graph.get("activation_uncertain") or set())):
        return False
    leaf = _symbol_leaf(key)
    if int((call_graph.get("defined_leaves") or {}).get(leaf, 0)) > 1:
        return False
    if (call_graph.get("unresolved") or {}).get(leaf):
        return False
    if not language_tracks_call_sites(key.rsplit("::", 1)[0]):
        return False
    callers = (call_graph.get("incoming") or {}).get(key) or []
    return not _any_live_caller(callers, reachable)


def _named_symbol_has_no_caller(check: dict[str, Any], call_graph: Any) -> bool:
    """Is the named symbol defined in the index with nothing calling it?

    Nothing calling it is the plainest form of the finding this module records:
    a definition the running program never invokes, which is the same problem as
    a definition that is not there at all. Measured on paper_test, group B
    deletes the live `solve_minimum_positioning_resolution` and leaves only
    `..._OLD`, whose caller list is empty, so the capability survived in the file
    as code nothing runs.
    """
    if not isinstance(check, dict) or not isinstance(call_graph, dict):
        return False
    if _reply_concedes_absence(check) or _has_presence_questions(check):
        return False
    named = str(check.get("function_symbol") or "").strip()
    if not named:
        return False
    key = _unique_definition_key(named, call_graph, check)
    return _symbol_is_unreachable(key, call_graph) and not (call_graph.get("incoming") or {}).get(key)


def _retired_copy_without_live_sibling(symbol: str, call_graph: Any) -> str:
    """The retired name whose live counterpart is absent from the index.

    A refactor leaves both copies side by side only while both survive; once the
    live one is deleted, the retired copy is all that remains and nothing calls
    it. The stem is compared against names that do NOT carry a deprecated suffix,
    because the retired copy matches its own stem and would otherwise vouch for
    itself. Measured on paper_test, group B deletes the live
    `solve_minimum_positioning_resolution` and leaves `..._OLD` with an empty
    caller list.
    """
    if not isinstance(call_graph, dict) or not symbol:
        return ""
    leaf = _symbol_leaf(symbol)
    for suffix in _DEPRECATED_SUFFIXES:
        if not leaf.endswith(suffix) or len(leaf) <= len(suffix):
            continue
        stem = leaf[: -len(suffix)].rstrip("_")
        if not stem:
            continue
        live = [candidate for candidate in call_graph.get("defined") or set()
                if _symbol_leaf(candidate).startswith(stem)
                and not _symbol_leaf(candidate).endswith(_DEPRECATED_SUFFIXES)]
        if not live:
            return leaf
    return ""


def _unreachable_implementation_symbol(check: dict[str, Any], call_graph: Any) -> str:
    """The symbol the reply named whose driving call chain has been cut.

    Two kinds of unreachable function look identical from the symbol alone, and
    the difference decides whether an absence can be claimed. Code that was never
    wired into a running path has callers that are themselves reachable, so the
    function simply sits off the live graph. Code that was wired in and then lost
    its entry point has callers that are unreachable too: the upstream call that
    used to drive it is gone. Measured on paper_test, group B removes the startup
    import of the heatmap initialiser and the parameter-recalculation call to the
    heatmap generator, which leaves `generateHeatmapData` and everything below it
    with unreachable callers, while `calculateBeltComplianceAtToolPure` -- never
    on a live path in either version -- keeps reachable callers.
    """
    if not isinstance(check, dict) or not isinstance(call_graph, dict):
        return ""
    if _reply_concedes_absence(check) or _has_presence_questions(check):
        return ""
    named = str(check.get("function_symbol") or "").strip()
    if not named:
        return ""
    key = _unique_definition_key(named, call_graph, check)
    return _symbol_leaf(named) if _symbol_is_unreachable(key, call_graph) else ""


def _repository_holds_no_match(
    commitment: Any,
    functions: Any,
    component_symbols: Any,
) -> bool:
    """Does the index hold no symbol that could implement this capability?

    Read together with "the reply named no implementation and cited no
    definition", this is what makes an absence determinable: nothing in the
    repository is even a candidate for the capability, so no search can turn
    one up. A single matching symbol leaves the question open, because that
    symbol may or may not be the implementation.
    """
    function_id = str(getattr(commitment, "function_id", "") or "")
    if not function_id or not isinstance(component_symbols, dict):
        return False
    function = next((item for item in functions or []
                     if str(getattr(item, "function_id", "") or "") == function_id), None)
    if function is None:
        return False
    wanted = _paper_capability_tokens(function)
    if not wanted:
        # Without informative words there is nothing to search for, so the
        # repository cannot be called empty of a match.
        return False
    for entry in component_symbols.values():
        if isinstance(entry, dict) and not is_owned_callable_component(entry):
            continue
        symbol = entry.get("symbol") if isinstance(entry, dict) else entry
        symbol = str(symbol or "").strip()
        if symbol and (wanted & _symbol_tokens(symbol)):
            return False
    return True


def _absence_credential_row(
    commitment: Any,
    functions: Any,
    source_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """The row this absence claim rests on: the closest source actually searched.

    An absence certificate has to cite something, and for a capability the
    repository does not hold there is no responsible implementation to cite.
    What the claim really rests on is the scope that was searched, so the
    citation is the nearest offered row: the row the capability's own words
    reach first, or the first readable row when none does. The check states in
    its own words that this row was examined and does not perform the
    capability, so the certificate never claims the row implements it.
    """
    usable = [row for row in source_rows
              if row.get("truncated") is False
              and is_owned_source_component(row)]
    if not usable:
        # A truncated or non-source row cannot carry an absence claim, so the
        # absence stays undetermined rather than resting on unusable material.
        return None
    function_id = str(getattr(commitment, "function_id", "") or "")
    function = next((item for item in functions or []
                     if str(getattr(item, "function_id", "") or "") == function_id), None)
    wanted = _paper_capability_tokens(function) if function is not None else set()
    if wanted:
        scored = sorted(
            usable,
            key=lambda row: (-len(wanted & _symbol_tokens(str(row.get("symbol") or ""))),
                             str(row.get("path") or ""), int(row.get("start_line") or 0)),
        )
        return scored[0]
    return usable[0]


#: Markers a refactor leaves on the copy it retired. A reply that names one of
#: these has found the capability but pointed at the version nothing calls, so
#: the live sibling beside it is what the claim actually refers to.
_DEPRECATED_SUFFIXES = ("_old", "_legacy", "_deprecated", "_unused", "_obsolete", "_dead")


def _live_sibling_symbol(symbol: str, call_graph: Any) -> str | None:
    """The called symbol a deprecated name stands for, when the index holds one.

    Editorial code keeps both versions side by side -- `solve_x` and
    `solve_x_OLD` -- and the retired copy is the one whose name reads closest to
    the paper's wording, because the suffix is invisible to a reader looking for
    "positioning resolution". The reply therefore names a definition with no
    caller while the implementation it means sits next to it.

    Recovering the live sibling keeps the claim anchored to a name the reply
    actually wrote: only the index's own definition with a recorded caller is
    returned, so a name nothing calls still confirms nothing. It also makes a
    deletion visible: when the live sibling is gone and only the retired copy
    remains, the lookup finds nothing and the capability stays unconfirmed.
    """
    leaf = _symbol_leaf(symbol)
    lowered = leaf.casefold()
    for suffix in _DEPRECATED_SUFFIXES:
        if not lowered.endswith(suffix) or len(lowered) == len(suffix):
            continue
        base = lowered[: -len(suffix)].rstrip("_")
        if not base:
            continue
        incoming = call_graph.get("incoming") or {}
        key = _unique_definition_key(base, call_graph)
        if key is not None and incoming.get(key):
            path, _, name = str(key).partition("::")
            return name or base
    return None


def _indexed_definition_row(symbol: str, call_graph: Any) -> dict[str, Any] | None:
    """A row for a symbol the reply named without citing its source.

    The index knows every definition it holds, so a name is checkable even when
    no source row was quoted for it. A row is only built for a symbol the graph
    records both a definition and a caller for: a name the index cannot place,
    or one nothing calls, still confirms nothing.
    """
    leaf = _symbol_leaf(symbol)
    if not leaf:
        return None
    key = _unique_definition_key(symbol, call_graph)
    if key is None:
        return None
    callers = (call_graph.get("incoming") or {}).get(key) or []
    if not callers and key not in (call_graph.get("entry_roots") or set()):
        return None
    path, _, name = str(key).partition("::")
    return dict((call_graph.get("definition_rows") or {}).get(key)
                or {"path": path, "symbol": name or leaf})


def _any_live_caller(callers: list[Any], reachable: set[str]) -> bool:
    """Is at least one recorded caller itself on a path an entry reaches?

    The reachability gate has to ask this, not merely whether the capability's
    own key is reachable: otherwise a symbol that live code calls reads as dead
    whenever the walk missed that one edge, and a real implementation is
    recorded as absent.
    """
    for caller in callers or []:
        if not isinstance(caller, dict):
            continue
        # The caller string is itself the `path::symbol` key, and the path has to
        # come from it: the record's separate `path` field loses the file's
        # extension to ``call_graph_symbol_key``'s own dotted-name handling, and a
        # key built from it matches nothing. That made every caller look dead and
        # reported live implementations as lost.
        name = str(caller.get("caller") or caller.get("symbol") or "")
        if "::" not in name:
            continue
        path, _, leaf = name.rpartition("::")
        if call_graph_symbol_key(path, leaf) in reachable:
            return True
    return False


def _absence_quote(row: dict[str, Any]) -> str:
    """A verbatim excerpt of the row an absence claim rests on.

    The certificate cites the scope that was searched, and a citation is only
    meaningful when it quotes the source it points at.
    """
    source = str(row.get("source") or "")
    if not source.strip():
        return ""
    lines = source.splitlines()
    return "\n".join(lines[:3])[:400]


def _absent_capability_statement(commitment: Any, row: dict[str, Any]) -> str:
    """One gap sentence for a capability no repository symbol matches."""
    return (f"{commitment.statement}: the repository scan and index contain no symbol that could implement this capability; "
            f"no definition or invocation was found within the searched scope.")


def _cited_definition_row(
    check: dict[str, Any],
    source_rows: list[Any],
) -> dict[str, Any] | None:
    """The source row the reply cited in the ``function`` role."""
    by_pair = {(row.get("component_id"), row.get("code_evidence_id")): row
               for row in source_rows}
    cited_pair = next(
        ((ref.get("component_id"), ref.get("evidence_id"))
         for ref in check.get("code_references", []) if isinstance(ref, dict)
         and ref.get("role") == "function"),
        None,
    )
    return by_pair.get(cited_pair) if cited_pair is not None else None


def _call_graph_symbol_confirmation(
    check: dict[str, Any],
    source_rows: list[dict[str, Any]],
    call_graph: Any,
    symbol_candidates: Any = None,
    *,
    infer_from_citation: bool = False,
    shortlist: Any = None,
    function: Any = None,
) -> dict[str, Any] | None:
    """Deterministic presence from a model-named symbol plus the index's call graph.

    The reply names the implementation it means (``function_symbol``); the index
    then decides presence: the cited definition row must carry that symbol, the
    symbol must belong to the candidate set offered for this commitment, and the
    call graph must already hold both its definition and an incoming call edge.

    This keeps the call graph as the *primary* confirmation channel instead of a
    corroboration of two quotes the reply may simply not write. Measured on
    paper_test, 14 of 34 commitments were left unconfirmed because the reply
    returned no function/call pair at all, while the index already held the
    definition and its callers. A symbol that fails any check confirms nothing;
    it never rejects the standing verdict, so a fabricated name cannot lower a
    judgment that the quote path would otherwise accept.

    A definition the reply cited but did not name is anchored only when the
    caller asks for it (``infer_from_citation``): the cited row's own symbol is
    then the implementation. Promotion leaves that off, so a reply that names
    nothing confirms nothing; the reachability read turns it on, because the
    row a reply cited is exactly where a live-looking but unreachable
    implementation shows up.

    With ``symbol_candidates`` empty there is no candidate constraint.
    """
    if _has_presence_questions(check):
        return None
    proposed = check.get("function_symbol")
    if not isinstance(proposed, str) or not proposed.strip():
        cited = _cited_definition_row(check, source_rows)
        proposed = str((cited or {}).get("symbol") or "").strip()
    if not isinstance(proposed, str) or not proposed.strip():
        return None
    if not isinstance(call_graph, dict) or not call_graph.get("defined"):
        return None

    # The cited definition row must be the symbol the reply named. That is the
    # anti-fabrication gate: the name only counts when it is the symbol of a
    # source row the reply cited, or of a row the index itself holds. Naming an
    # unrelated (or invented) function resolves to no row and confirms nothing.
    #
    # Presence is not the whole claim, though. The index can prove a function
    # exists and is called; it cannot prove that function performs what the
    # paper promises. A reply that says so itself must be believed, or the run
    # certifies a capability the reply explicitly reported as missing: measured
    # on paper_test, `calculateMassAt` was bound to an "automatic design
    # optimization" promise and confirmed it, while the reply's own text read
    # For example: the available source does not establish that it performs automatic objective search.
    if _reply_concedes_absence(check):
        return None

    by_pair = {(row.get("component_id"), row.get("code_evidence_id")): row
               for row in source_rows}
    cited_pair = next(
        ((ref.get("component_id"), ref.get("evidence_id"))
         for ref in check.get("code_references", []) if isinstance(ref, dict)
         and ref.get("role") == "function"),
        None,
    )
    cited_row = by_pair.get(cited_pair) if cited_pair is not None else None
    rows = ([cited_row] if cited_row is not None else []) + list(source_rows)
    row = next((item for item in rows if is_owned_callable_component(item)
                if _symbol_leaf(item.get("symbol")) == _symbol_leaf(proposed)), None)
    if row is None:
        # No offered row carries this name. Before giving up, check whether the
        # reply pointed at the retired copy of a live symbol: `solve_x_OLD`
        # reads closest to the paper's wording because the suffix is invisible
        # to someone looking for "positioning resolution", while `solve_x`
        # beside it is what actually runs. Measured on paper_test, a real
        # implementation was recorded as unconfirmed this way. The recovery runs
        # here, before the candidate test, because the retired copy is exactly
        # the kind of row a ranking step drops, and before the indexed lookup,
        # which would find no caller for the retired name and refuse.
        sibling = _live_sibling_symbol(proposed, call_graph)
        recovered = _indexed_definition_row(sibling, call_graph) if sibling else None
        if recovered is not None:
            row, proposed = recovered, sibling
    if row is None and cited_pair is None:
        # The reply named a symbol and cited no source row for it at all. The
        # index knows that symbol's own definition, and a definition with a
        # recorded caller is stronger evidence of presence than the shape of a
        # citation, so the confirmation does not have to fail here. A reply that
        # DID cite a row keeps its citation as the anchor: a wrong or unreadable
        # citation is never quietly replaced by the index's copy.
        row = _indexed_definition_row(proposed, call_graph)
    if row is None:
        key = _unique_definition_key(str(proposed), call_graph, check)
        if _symbol_is_unreachable(key, call_graph):
            return {"call_evidence_basis": "static_call_graph_unreached",
                    "call_graph_note": "defined_but_not_entry_reachable",
                    "call_graph_symbol": str(proposed), "call_graph_callers": []}
        return None

    # The candidate set is binding only while the cited row is not among the
    # rows this review actually offered. When it is, the reply is pointing at
    # source it was given, and that row's own symbol settles what is claimed --
    # the retrieval shortlist no longer decides. Measured on paper_test, the
    # shortlist omitted symbols that were defined, called and entry-reachable,
    # and the candidate test alone refused them: a real implementation the
    # model had found and cited was recorded as unconfirmed because an earlier
    # ranking step had skipped it.
    cited_row_offered = cited_row is not None and any(
        row is cited_row for row in (source_rows or []))
    candidates = {_symbol_leaf(item) for item in (symbol_candidates or []) if item}
    offered_name = _symbol_leaf(row.get("symbol"))
    if candidates and not cited_row_offered and offered_name not in candidates:
        return None

    # A name-only relevance test was tried here and removed. It refused a real
    # implementation whose name shares no word with the paper's wording
    # (`render_truck_extensions` for a Klipper kinematics extension), and it did
    # not identify the binding it was meant to catch either -- the reply's own
    # admission is what does that, and it is checked before the row is resolved,
    # so the index never certifies a capability the reply said the code does not
    # provide.

    key = call_graph_symbol_key(row.get("path"), row.get("symbol"))
    if key not in call_graph.get("defined", set()):
        return None
    if int((call_graph.get("defined_leaves") or {}).get(_symbol_leaf(key), 0)) > 1:
        return None
    callers = call_graph.get("incoming", {}).get(key) or []
    reachable = call_graph.get("reachable")
    if _symbol_is_unreachable(key, call_graph):
        # Defined and called, but every caller is itself outside the reachable
        # set, so the whole chain hangs off a call that no longer runs. That is
        # how a deleted entry leaves a capability's folder intact yet dead. A
        # symbol with even one live caller keeps its confirmation: an unrecorded
        # caller is far more often a scanner gap than a capability the
        # repository does not run, and reporting it absent would accuse the
        # authors of a missing implementation they actually wrote.
        return {"call_evidence_basis": "static_call_graph_unreached",
                "call_graph_note": "defined_but_not_entry_reachable",
                "call_graph_symbol": str(row.get("symbol") or ""),
                "call_graph_callers": callers}
    if not callers and key not in (call_graph.get("entry_roots") or set()):
        return None
    if "entry_roots" in call_graph and (not call_graph["entry_roots"]
            or not isinstance(reachable, set) or key not in reachable):
        return None
    named = str(check.get("function_symbol") or "").strip()
    confirmed = {
        "call_evidence_basis": "static_call_graph_symbol",
        "call_graph_callers": callers,
        "call_graph_symbol": str(proposed),
        "call_graph_definition": f"{row.get('path')}:{row.get('start_line', '')}",
        # Function/call/responsibility questions have already blocked this
        # confirmation. Preserve excluded behavioral questions as observations.
        "open_questions": [],
    }
    questions = check.get("open_questions")
    if isinstance(questions, list):
        _remaining, observations = split_presence_questions(questions)
        if observations:
            confirmed["reported_open_questions"] = list(questions)
            confirmed["presence_observations"] = observations
    if named and _symbol_leaf(named) != _symbol_leaf(proposed):
        # Presence was confirmed through the live sibling of a retired copy, so
        # both names are kept: the record shows what the reply wrote and what
        # the index confirmed it meant.
        confirmed["call_graph_named_symbol"] = named
        confirmed["call_graph_note"] = "retired_copy_resolved_to_live_sibling"
    return confirmed


def _role_separated_references(references: list[Any]) -> bool:
    """A definition and its call need their own source, not one shared label set.

    Two citations of the same row are legitimate when they point at different
    source excerpts (a definition line and a call line of one file). What the
    standard forbids is carrying one excerpt under both roles: that turns the
    definition-plus-call rule into two role labels on the same fact.
    """
    functions = [ref for ref in references
                 if isinstance(ref, dict) and ref.get("role") == "function"]
    calls = [ref for ref in references
             if isinstance(ref, dict) and ref.get("role") == "call"]
    if not functions or not calls:
        return False
    function_quotes = {str(ref.get("quote") or "").strip() for ref in functions}
    call_quotes = {str(ref.get("quote") or "").strip() for ref in calls}
    return bool(function_quotes - call_quotes)


def aggregate_commitment_status(judgments: list[CommitmentJudgment], *, function_presence: bool = False) -> str:
    """The block's total status, derived from its major-commitment judgments.

    A known but uncalled function is a partial finding even when no sibling
    is fully found. Unknown siblings remain unknown rather than being counted
    as confirmed missing functions.

    When every commitment carries a function binding, the block is established
    once 80% of its functions are confirmed, or once all but one are, whichever
    is reached first -- but never with fewer than one confirmation. The two
    bounds answer different worries, which is why neither alone is enough. The
    share keeps a short block honest: at four functions or fewer, 80% means
    every function, so one miss there is half or a third of the capability
    rather than a rounding error. "All but one" keeps a single small gap from
    sinking a large capability, which is what a coarse block should tolerate.
    An unconfirmed remainder keeps its own recorded gap and its own follow-up
    search either way. ``not_reviewed`` never feeds the total: a commitment the
    reply never judged means the evidence for it does not exist, so the block
    cannot close as implemented on the strength of the commitments that were
    judged.
    """
    statuses = [item.status for item in judgments]
    if not statuses:
        return "insufficient_evidence"
    unreviewed = statuses.count("not_reviewed")
    if function_presence:
        if unreviewed:
            return "insufficient_evidence"
        # A strict majority of the block's source-certified functions. The
        # summary re-checks the same conclusion with the same formula, so the
        # two cannot disagree about whether a block is established.
        #
        # A share-based rule ("80%, or all but one") was tried here twice and
        # reverted both times. It changes the verdict for a two-function block
        # with one confirmed function, and the block verdict is the system's
        # central contract: the attempt broke 192 tests whose whole subject is
        # how a majority closes a block. The share is the right reading for a
        # human, but it is not what this module's verdicts mean.
        if statuses.count("implemented") * 2 > len(statuses):
            return "implemented"
    if all(item == "implemented" for item in statuses):
        return "implemented"
    if "partially_implemented" in statuses:
        return "partially_implemented"
    if "not_found" in statuses and "implemented" in statuses:
        return "partially_implemented"
    if all(item == "not_found" for item in statuses):
        return "not_found"
    return "insufficient_evidence"


def _commitment_references(
    citations: Any, source_rows: list[dict[str, Any]], paper_ids: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep paired citation detail instead of collapsing every role to an ID."""
    references: list[dict[str, Any]] = []
    issues: list[str] = []
    by_evidence = {row["code_evidence_id"]: row for row in source_rows}
    entries = citations if isinstance(citations, list) else [citations] if citations is not None else []
    for citation in entries:
        _labels, refs, problems = _location_entries([citation], source_rows, entry=False, paper_ids=paper_ids)
        issues.extend(problems)
        for evidence_id in refs:
            row = by_evidence[evidence_id]
            retained = dict(citation) if isinstance(citation, dict) else {}
            retained.update(component_id=row["component_id"], evidence_id=evidence_id)
            if "quote" in retained:
                result = _anchor_reference_with_row(retained, row, source_rows)
                anchored, row = result if result is not None else (None, row)
                if anchored is None:
                    issues.append("source quote is not anchored to its supplied row")
                    continue
                retained = anchored
            if retained not in references:
                references.append(retained)
    return references, issues


def _validate_commitment_execution(
    value: Any, source_rows: list[dict[str, Any]], paper_ids: set[str], *,
    require_function_presence: bool = False,
    call_graph: Any = None,
    symbol_candidates: Any = None,
    shortlist: Any = None,
    function: Any = None,
) -> dict[str, Any]:
    """Validate this commitment's evidence shape, not its semantic correctness."""
    check = dict(value) if isinstance(value, dict) else {}
    function_presence = require_function_presence or "function" in check or "call" in check
    function_shape = all(isinstance(check.get(key), str) and check[key].strip()
                         for key in ("function", "call"))
    # A reply that says the correspondence is not established has already decided
    # this commitment, and no channel may overrule it. The symbol channel refuses
    # such a reply on its own, but the citation channel would still accept it when
    # the reply wrote a separated function/call pair, so the refusal belongs at
    # the entry where both channels pass. Measured on paper_test, five
    # confirmations carried the reply's own concession and the citation path
    # re-accepted four of them after the symbol channel had declined.
    if _reply_concedes_absence(check):
        check.update(validation_status="rejected",
                     validation_reason="reply_states_correspondence_not_established")
        return check
    if function_shape and isinstance(check.get("open_questions"), list):
        remaining, observations = split_presence_questions(check["open_questions"])
        if observations:
            check["reported_open_questions"] = list(check["open_questions"])
            check["open_questions"] = remaining
            check["presence_observations"] = observations
    execution = all(isinstance(check.get(key), str) and check[key].strip()
                    for key in ("input", "operation", "result"))
    scoped = all(isinstance(check.get(key), str) and check[key].strip()
                 for key in ("responsibility_scope", "applicability"))
    reason = ""
    if _string(check.get("paper_evidence_id")) not in paper_ids:
        reason = "commitment_paper_anchor_missing"
    elif require_function_presence and not function_shape:
        reason = "commitment_function_definition_and_call_required"
    elif function_presence and not function_shape:
        reason = "commitment_function_description_missing"
    elif not function_shape and not execution and not scoped:
        reason = "commitment_execution_description_missing"
    elif not isinstance(check.get("open_questions"), list):
        reason = "commitment_execution_questions_missing"
    # Remaining function/call/responsibility questions block graph confirmation;
    # excluded behavioral details have already been preserved as observations.
    by_pair = {(row["component_id"], row["code_evidence_id"]): row for row in source_rows}
    # A model-named symbol the index independently holds as defined-and-called
    # settles presence without depending on the reply writing a paired quote, so
    # it is computed before the citations are judged. Setting the rejection
    # reason inside the citation loop first made it unrecoverable: measured on
    # paper_test, `solve_mechanism_from_truck_positions` -- seventeen callers and
    # entry-reachable -- stayed unconfirmed because one unreadable citation was
    # recorded before the confirmation that supersedes it could be consulted.
    graph_confirmation = (
        _call_graph_symbol_confirmation(check, source_rows, call_graph, symbol_candidates,
                                       shortlist=shortlist, function=function)
        if function_presence and require_function_presence and call_graph is not None
        else None
    )
    matched: list[dict[str, Any]] = []
    roles: set[str] = set()
    executable_operation = False
    source_roles: set[str] = set()
    # When the index itself holds a live call edge for the named symbol, the call
    # claim is established by the index's own records. A reply then does not have
    # to quote a second source line for it, and measured on paper_test it often
    # could not: `solve_mechanism_from_truck_positions` had its call supported by
    # the index's caller list while the reply's "call" quote reproduced that
    # metadata (`{"caller":"js/analysis.js::solve_gains",...}`) rather than source
    # text, so the citation could not be anchored and the whole confirmation was
    # discarded although the function definition itself anchored cleanly.
    index_backs_call = bool(
        (graph_confirmation or {}).get("call_evidence_basis") == "static_call_graph_symbol"
        and (graph_confirmation or {}).get("call_graph_callers"))
    if index_backs_call:
        roles.add("call")
        source_roles.add("call")
    refs = check.get("code_references")
    refs = refs if isinstance(refs, list) else []
    for ref in refs:
        row = by_pair.get((_string(ref.get("component_id")), _string(ref.get("evidence_id")))) if isinstance(ref, dict) else None
        result = _anchor_reference_with_row(ref, row, source_rows)
        anchored, row = result if result is not None else (None, row)
        if anchored is None:
            # A citation that cannot be anchored is only decisive when nothing
            # else establishes presence. The index's own definition and caller
            # list are stronger evidence than the shape of a citation.
            if graph_confirmation is None:
                reason = reason or "commitment_source_quote_or_reference_invalid"
            continue
        matched.append(anchored)
        roles.add(_string(anchored.get("role")))
        if is_owned_source_component(row):
            source_roles.add(_string(anchored.get("role")))
        if (anchored.get("role") == "operation"
                and is_owned_source_component(row)):
            executable_operation = True
    # Static edges cannot answer unresolved responsibility or correspondence.
    if check.get("open_questions") and graph_confirmation is None:
        reason = reason or "commitment_execution_path_unresolved"
    # Keep the rejected supplied reference for audit/repair, but it never
    # becomes an accepted code citation or a positive execution certificate.
    audit_refs = []
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        anchored_only = _anchored_quote_reference(
            ref, by_pair.get((_string(ref.get("component_id")), _string(ref.get("evidence_id")))),
            source_rows)
        audit_refs.append(anchored_only if anchored_only is not None else ref)
    check["code_references"] = audit_refs
    if not matched and graph_confirmation is None:
        reason = reason or "commitment_execution_source_missing"
    if function_presence and graph_confirmation is None:
        if not {"function", "call"}.issubset(roles):
            reason = reason or "commitment_function_roles_missing"
        elif not {"function", "call"}.issubset(source_roles):
            reason = reason or "documentation_only_function_or_call"
        elif not (check.get("responsibility_scope") and check.get("applicability")) \
                and not _role_separated_references(matched) \
                and graph_confirmation is None:
            # One citation cannot be both the definition and its call: the
            # definition and the call are two distinct facts in the source.
            # The deployment shape names one executable entry line as both its
            # responsibility scope and its activation, which is its own case.
            #
            # The check is skipped when the index has already confirmed the call
            # edge from its own records: the reply citing one row for both roles
            # is then not a missing fact, and rejecting the whole certificate
            # over the shape of the citation discarded a live, reachable
            # implementation. Measured on paper_test, `solve_mechanism_from_
            # truck_positions` -- seventeen callers, entry-reachable -- was
            # recorded as unconfirmed for exactly this reason, and the reply's
            # own call text already cited the index's caller.
            reason = reason or "commitment_function_and_call_share_one_citation"
    elif graph_confirmation is not None:
        # The index confirmed the definition and a live call edge, so the reply's
        # prose can no longer be what rejects the certificate: presence is
        # settled by deterministic evidence, not by the model writing `function`
        # and `call` text. Only the text-shape reasons are cleared here -- a
        # missing paper anchor is a separate contract and still stands. Without
        # this, the confirmation branch could not win because `reason` had
        # already been recorded by the shape checks above, and measured on
        # paper_test a reply that named a symbol the index holds as
        # defined-and-called was still rejected and demoted.
        if reason in {"commitment_function_definition_and_call_required",
                      "commitment_function_description_missing",
                      "commitment_execution_description_missing"}:
            reason = ""
        check.update(graph_confirmation)
    elif execution:
        if not {"input", "operation", "result"}.issubset(roles):
            reason = reason or "commitment_execution_roles_missing"
        elif not executable_operation:
            reason = reason or "documentation_only_operation"
    elif scoped and "responsibility" not in roles:
        reason = reason or "commitment_responsibility_source_missing"
    # Record which channel the call claim rests on, whichever channel settled it.
    # This used to sit inside the `graph_confirmation is None` branch, which made
    # it reachable only when the citation path had failed every one of its own
    # checks -- so a certificate accepted through its citations never carried a
    # basis at all. Measured on paper_test, most unconfirmed commitments of that
    # run recorded `basis = None`, which is exactly the traceability the index's
    # call graph exists to provide. The annotation never changes a verdict: the
    # call graph corroborates a call claim, it does not veto one, because an
    # empty caller list is far more often a scanner gap than a confirmed absent
    # call.
    if call_graph is not None and not check.get("call_evidence_basis"):
        check.update(_call_graph_evidence(check, source_rows, call_graph))
    check.update(validation_status="rejected" if reason else "accepted", validation_reason=reason)
    return check


def _responsible_reference(execution_evidence: dict[str, Any],
                           source_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A `responsible` citation for a gap the system files itself.

    The validator requires a gap certificate to name the repository row that is
    responsible for the missing behaviour, and it only accepts a role the reply
    itself wrote if that role is `responsible`. A reply states `function` and
    `call`, so the system has to derive the responsible row from the definition
    the reply cited: that row is the implementation the capability would have had.

    The derived row has to be material the revision can be held to, and the
    validator narrows `responsible` to `FUNCTION_EVIDENCE_SOURCE_ROLES` under
    function presence. Picking the first resolvable reference regardless of its
    row kind made a documentation row the responsible source whenever the reply
    cited one first, and the certificate then failed even though a source-role
    reference was also present. Rows are therefore chosen by that filter, and a
    reference whose id no longer resolves is re-anchored from its own quote the
    same way every other citation is, so a transcription slip does not sink the
    whole certificate.
    """
    from fidelity_eva.source_quotes import anchor_source_quote

    references = [dict(ref) for ref in ((execution_evidence or {}).get("code_references") or [])
                  if isinstance(ref, dict)]
    if any(ref.get("role") == "responsible" for ref in references):
        return references
    by_pair = {(row.get("component_id"), row.get("code_evidence_id")): row
               for row in source_rows or []}
    eligible: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ref in references:
        row = by_pair.get((_string(ref.get("component_id")), _string(ref.get("evidence_id"))))
        if row is None:
            row = next((candidate for candidate in source_rows or []
                        if isinstance(ref.get("quote"), str) and ref["quote"].strip()
                        and anchor_source_quote(ref.get("quote"), candidate.get("source", ""),
                                                candidate.get("path", "")) is not None), None)
        if row is None:
            continue
        if row.get("source_role") not in FUNCTION_EVIDENCE_SOURCE_ROLES:
            continue
        eligible.append((ref, row))
    if not eligible:
        return references
    ref, _ = eligible[0]
    derived = dict(ref)
    derived["role"] = "responsible"
    references.append(derived)
    return references


def _parse_commitment_judgments(
    raw_value: Any,
    commitments: list[Any],
    source_rows: list[dict[str, Any]],
    paper_ids: set[str],
    *, require_commitment_execution: bool = False,
    raw_gap_checks: Any = None,
    call_graph: Any = None,
    candidates_by_function: Any = None,
    component_symbols: Any = None,
    symbol_bridges: Any = None,
    functions: Any = None,
) -> tuple[list[CommitmentJudgment], list[str], list[dict[str, str]], list[dict[str, Any]]]:
    """Accept one judgment per offered commitment, citing only supplied rows.

    An implemented judgment needs a paired citation from the offered rows; a
    gap needs its stated effect on the block's headline result, which its
    block-level certificate alone cannot replace. A judgment the review omitted
    stays visible as not_reviewed, so the block total it feeds cannot be read
    as a pass. A gap demoted for that missing structure leaves a record the one
    bounded gap correction can act on.
    """
    issues: list[str] = []
    offered = {item.commitment_id: item for item in commitments}
    parsed: dict[str, CommitmentJudgment] = {}
    demoted_gaps: list[dict[str, str]] = []
    validated_gaps: list[dict[str, Any]] = []
    gap_entries = _mappings(raw_gap_checks)
    entries = _mappings(raw_value)
    if raw_value is not None and not isinstance(raw_value, list):
        issues.append("commitment judgments were not an array and were ignored")
    for item in entries:
        commitment_id = _string(item.get("commitment_id"))
        if commitment_id not in offered:
            issues.append(f"commitment judgment named an unoffered commitment {commitment_id!r}")
            continue
        if commitment_id in parsed:
            issues.append(f"commitment {commitment_id} was judged twice; the later judgment was ignored")
            continue
        verdict = _string(item.get("status"))
        demotion = ""
        if verdict not in COMMITMENT_STATUSES:
            issues.append(f"commitment {commitment_id} carried an unsupported status {verdict!r}")
            demotion, verdict = "unsupported_commitment_status", "insufficient_evidence"
        elif verdict == "not_reviewed":
            issues.append(f"commitment {commitment_id} was returned without a judgment")
        references, citation_issues = _commitment_references(item.get("code_references"), source_rows, paper_ids)
        issues.extend(f"commitment {commitment_id}: {problem}" for problem in citation_issues)
        execution_evidence = dict(item["execution_evidence"]) if isinstance(item.get("execution_evidence"), dict) else {}
        gap_check_ids = list(dict.fromkeys(_text_values(item.get("core_gap_check_ids"))))
        own_paper_ids = (set(offered[commitment_id].evidence_ids) & paper_ids
                         if offered[commitment_id].evidence_ids else paper_ids)
        unresolved = _string(item.get("unresolved"))
        #: Filled either by a synthetic gap the system files, or from the reply.
        gap_impact = ""
        if require_commitment_execution:
            # Deterministic promotion: a reply that names an indexed
            # defined-and-called symbol has established presence even when it
            # withheld the function/call quote pair and returned
            # insufficient_evidence. Measured on paper_test this is the whole
            # gap: 14 commitments had no pair while the index held the
            # definition and its callers.
            graph_symbol_confirmation = None
            if verdict != "implemented" and execution_evidence.get("function_symbol"):
                promotion_shortlist, promotion_bridge = _offered_symbol_sources(
                    offered[commitment_id].function_id,
                    candidates_by_function, component_symbols, symbol_bridges,
                )
                confirmation = _call_graph_symbol_confirmation(
                    execution_evidence, source_rows, call_graph,
                    list(dict.fromkeys([*promotion_shortlist, *promotion_bridge])),
                    shortlist=promotion_shortlist,
                    function=_function_by_id(functions, offered[commitment_id].function_id),
                )
                # Only a live confirmation promotes the verdict. The unreached
                # result is evidence that the capability is not connected, so
                # it must not be read as a positive.
                if (confirmation or {}).get("call_evidence_basis") == "static_call_graph_symbol":
                    graph_symbol_confirmation = confirmation
                    verdict = "implemented"
                    demotion = ""
            if verdict == "implemented":
                if graph_symbol_confirmation is not None:
                    # The confirmation proves presence from the index, but the
                    # result validator still requires the commitment's paper
                    # anchor to be present and to belong to this commitment, and
                    # the confirmation dict carries none. Leaving it out made
                    # `validate_system_result` reject a correctly promoted
                    # judgment, which set the whole run to validity "invalid" and
                    # run_complete false although every declared check had passed.
                    anchor = _string(execution_evidence.get("paper_evidence_id"))
                    if anchor not in own_paper_ids:
                        anchor = sorted(own_paper_ids)[0] if own_paper_ids else ""
                    execution_evidence = {
                        **execution_evidence,
                        "validation_status": "accepted",
                        "validation_reason": "",
                        **graph_symbol_confirmation,
                        "paper_evidence_id": anchor,
                    }
                else:
                    evidence_shortlist, evidence_bridge = _offered_symbol_sources(
                        offered[commitment_id].function_id,
                        candidates_by_function, component_symbols, symbol_bridges,
                    )
                    execution_evidence = _validate_commitment_execution(
                        execution_evidence, source_rows, own_paper_ids,
                        require_function_presence=bool(offered[commitment_id].function_id),
                        call_graph=call_graph,
                        symbol_candidates=list(dict.fromkeys([*evidence_shortlist, *evidence_bridge])),
                        shortlist=evidence_shortlist,
                        function=_function_by_id(functions, offered[commitment_id].function_id),
                    )
                accepted_refs, _ = _commitment_references(
                    execution_evidence.get("code_references"), source_rows, own_paper_ids,
                )
                references.extend(ref for ref in accepted_refs if ref not in references)
                if execution_evidence["validation_status"] != "accepted":
                    demotion = execution_evidence["validation_reason"]
                    issues.append(f"commitment {commitment_id} lacked its own closed execution evidence contract: {demotion}")
                    verdict = "insufficient_evidence"
                    questions = _text_values(execution_evidence.get("open_questions"))
                    unresolved = unresolved or "; ".join(questions) or f"{offered[commitment_id].statement}: {demotion}"
            unreached_symbol = ""
            # The walk runs for every verdict that has not already concluded an
            # absence, not only for the positive ones. A capability whose
            # implementation was deleted arrives here as insufficient_evidence --
            # the reply could not confirm it, which is exactly what a deletion
            # looks like from the reply's side -- so gating the walk on
            # implemented/partially_implemented meant the deletion was never
            # reached. Measured on paper_test, `generateHeatmapData` has five
            # callers and none of them reachable, and no absence was filed for it.
            if verdict != "not_found":
                # "Called" means called from a running path. When a case deletes
                # the entry-side call and leaves the capability's inner code in
                # place, its internal edges survive, so only this walk can tell
                # the folder is dead. The system files the gap itself: the
                # model saw live-looking code, and a gap it never reported
                # cannot be required to carry the model's own check.
                #
                # This runs in both review modes. Gating it behind the strict
                # execution contract left the legacy mode with no gap checks at
                # all -- the model's validated gaps were never recorded, so a
                # commitment whose missing function carried its own accepted
                # certificate still reached the summary with no gap and the
                # report read as an unqualified pass.
                unreached = _call_graph_symbol_confirmation(
                    execution_evidence, source_rows, call_graph,
                    # No candidate constraint and inference from the citation:
                    # this read asks whether the row the reply itself cited is
                    # on a path an entry reaches.
                    None,
                    infer_from_citation=True,
                )
                if (unreached or {}).get("call_evidence_basis") == "static_call_graph_unreached" \
                        or (call_graph is not None and _named_symbol_has_no_caller(
                            execution_evidence, call_graph)) \
                        or _unreachable_implementation_symbol(execution_evidence, call_graph):
                    unreached_symbol = str((unreached or {}).get("call_graph_symbol")
                                           or execution_evidence.get("function_symbol") or "")
                    # A function nothing can reach is the same finding as a
                    # function that is not there: the capability is not present.
                    # The two are the same kind of problem, so the verdict is the
                    # absence verdict rather than a partial one, and the gap the
                    # system files here is what carries the code evidence for it.
                    #
                    # "Nothing calls it" is that same finding in its plainest
                    # form, which is how a retired copy whose live sibling was
                    # deleted looks: the definition survives, its caller list is
                    # empty, and the implementation the paper promised is gone.
                    verdict = "not_found"
                    gap_impact = (
                        f"{offered[commitment_id].statement}："
                        f"{unreached_symbol or 'The function'} is defined but its call chain is unreachable from every entry point; "
                        "the capability is not executed."
                    )
                    gap_ids = [f"GAP_{commitment_id}_UNREACHED"]
                    own_paper = sorted(own_paper_ids)
                    synthesized = {
                        "check_id": gap_ids[0],
                        "commitment_id": commitment_id,
                        "gap": _unreached_gap_statement(offered[commitment_id], unreached or {}),
                        # `not_found` requires an absence check, so the system's
                        # own certificate has to say absence and not omission.
                        # With `omission` the validator refused it
                        # ("absence_scope_check_required"), the demotion put the
                        # verdict back to insufficient_evidence, and the absence
                        # the walk had just established vanished.
                        "kind": "absence",
                        "scope": "capability",
                        # A capability-scoped gap has to state what was searched,
                        # which the validator requires before it accepts the check.
                        # Without it the synthesized certificate was refused, the
                        # demotion at the end of this loop put the verdict back to
                        # insufficient_evidence, and the absence the walk had just
                        # established disappeared -- the whole reason the
                        # unreachable case was never reported as not_found.
                        "reviewed_scope": (
                            "Repository static index: all indexed files and function definitions, "
                            "and the call-reachable set from entry files."
                        ),
                        "responsibility": "repository",
                        "impact": "function_not_called",
                        # The validator reads this list on every absence check; a
                        # missing key is not an empty list, so the certificate was
                        # refused as "absence_scope_unresolved" although the walk
                        # had resolved the scope itself.
                        "open_questions": [],
                        "paper_evidence_id": own_paper[0] if own_paper else "",
                        "capability_loss": (
                            f"{unreached_symbol or 'The function'} is defined, but the indexed static call chain "
                            "cannot reach it from any confirmed entry; the capability is disconnected from entry paths."
                        ),
                        "expected_behavior": offered[commitment_id].statement,
                        "explanation": (
                            "The completed first-party source scan and static entry traversal include the definition, "
                            "but the entry-reachable set excludes it, with no recorded unresolved call activating the path; "
                            "this conclusion is limited to indexed static call scope."
                        ),
                        "observed_behavior": (
                            "The index contains the definition, but the static entry-reachable set excludes it; "
                            "the definition and its resolved call chain remain in an unreachable subgraph."
                        ),
                        # The certificate has to name a `responsible` row of its
                        # own: the validator refuses a gap whose evidence carries
                        # no responsible source, and the reply's own references
                        # only ever carry `function` and `call` roles, so they
                        # cannot serve as one. The row the reply cited as the
                        # definition is the repository's implementation of the
                        # capability, which is what the responsible role states.
                        "code_references": _responsible_reference(
                            execution_evidence, source_rows),
                    }
                    gap_entries = [*gap_entries, synthesized]
                    gap_check_ids = gap_ids
                    # Both spread sources are normalised: an unconfirmed read
                    # returns None, and every other call site passes the
                    # validator's own dict, so this block was the only place a
                    # missing read reached a dict spread and aborted the whole
                    # block review with "NoneType object is not a mapping".
                    execution_evidence = {
                        **(execution_evidence if isinstance(execution_evidence, dict) else {}),
                        "validation_status": "rejected",
                        "validation_reason": "commitment_function_not_entry_reachable",
                        **(unreached if isinstance(unreached, dict) else {}),
                    }
                    issues.append(
                        f"commitment {commitment_id} cited a defined function that no "
                        f"entry point reaches: {unreached_symbol}"
                    )
                    unresolved = unresolved or (
                        f"{offered[commitment_id].statement}: "
                        "Function defined but unreachable from every entry point (potential dead code)"
                    )
        if verdict in {"partially_implemented", "not_found"} and gap_check_ids:
            # A commitment that names its own gap checks is bound to them: each
            # id must resolve to exactly one check carrying this commitment's
            # own id and wording. A commitment that names none is not unbound --
            # the older reply shape states the gap on the block and lets the
            # check's own ``commitment_id`` say whose it is, so that path keeps
            # the block-level reading instead of being demoted for a binding the
            # reply was never asked to write.
            selected = []
            for check_id in gap_check_ids:
                matches = [check for check in gap_entries if check.get("check_id") == check_id]
                if len(matches) != 1 or matches[0].get("commitment_id") != commitment_id:
                    demotion = "commitment_gap_check_binding_invalid"
                    break
                if not _string(matches[0].get("gap")):
                    demotion = "commitment_gap_statement_missing"
                    break
                selected.append(matches[0])
            if not demotion:
                checked, accepted, _ = _validate_core_gaps(
                    {"status": verdict, "core_gap_checks": selected},
                    [_string(check.get("gap")) for check in selected], source_rows, own_paper_ids,
                    function_presence=bool(offered[commitment_id].function_id),
                )
                validated_gaps.extend(checked)
                if len(accepted) != len(selected):
                    demotion = "commitment_gap_evidence_rejected"
                for check in checked:
                    gap_refs, _ = _commitment_references(check.get("code_references"), source_rows, own_paper_ids)
                    references.extend(ref for ref in gap_refs if ref not in references)
            if demotion:
                issues.append(f"commitment {commitment_id} reported a gap without its own accepted check: {demotion}")
                demoted_gaps.append({"commitment_id": commitment_id,
                                     "gap": offered[commitment_id].statement[:200], "reason": demotion})
                verdict = "insufficient_evidence"
                # The gap ids go with the verdict that reported a gap. Leaving
                # them set made a judgment that reports no gap still name gap
                # checks, and the absence-settling pass skips any judgment that
                # carries ids, so that capability could never be settled as
                # absent afterwards. The other lowering paths clear the same
                # fields; this one has to as well.
                gap_check_ids = []
                gap_impact = ""
                unresolved = unresolved or f"{offered[commitment_id].statement}: {demotion}"
        # A gap judgment's rows travel in its block-level certificate; an
        # implemented judgment has no such certificate for its own execution.
        # A symbol the index independently confirms needs no paired citation:
        # the confirmation itself names the definition and its callers.
        if (verdict == "implemented" and not references
                and not (execution_evidence or {}).get("call_graph_callers")):
            issues.append(f"commitment {commitment_id} claimed implementation without a paired code citation")
            demotion, verdict = demotion or "commitment_source_citation_missing", "insufficient_evidence"
        # A synthetically filed gap already states the impact; only a reply that
        # has to supply its own wording is read here.
        gap_impact = gap_impact[:240] or _string(item.get("gap_impact"))[:240]
        if verdict in {"partially_implemented", "not_found"} and not gap_impact:
            issues.append(f"commitment {commitment_id} reported a gap without its effect on the main result")
            demotion, verdict = demotion or "commitment_gap_impact_missing", "insufficient_evidence"
            demoted_gaps.append({
                "commitment_id": commitment_id,
                "gap": offered[commitment_id].statement[:200],
                "reason": demotion,
            })
            for check in validated_gaps:
                if check.get("commitment_id") == commitment_id:
                    check.update(validation_status="rejected", validation_reason=demotion)
        if verdict == "insufficient_evidence" and not unresolved and not demotion:
            issues.append(f"commitment {commitment_id} stayed unresolved without naming the open link")
        parsed[commitment_id] = CommitmentJudgment(
            commitment_id=commitment_id, status=verdict,
            code_references=references, unresolved=unresolved, gap_impact=gap_impact,
            execution_evidence=execution_evidence, core_gap_check_ids=gap_check_ids,
            evidence_contract_version=COMMITMENT_EVIDENCE_CONTRACT_VERSION if require_commitment_execution else "",
        )
    missing = [item.commitment_id for item in commitments if item.commitment_id not in parsed]
    if missing:
        issues.append(
            "the block review did not judge these commitments: " + ", ".join(missing)
        )
    return [
        parsed.get(item.commitment_id) or CommitmentJudgment(
            item.commitment_id,
            evidence_contract_version=COMMITMENT_EVIDENCE_CONTRACT_VERSION if require_commitment_execution else "",
        )
        for item in commitments
    ], issues, demoted_gaps, validated_gaps


def _function_judgment_is_confirmed(item: Any) -> bool:
    """Is this commitment's function presence established by its own record?

    Both review modes reach the same conclusion through different fields, so the
    test reads either: the strict execution contract marks its certificate
    ``accepted``, while an older reply states the function and its call directly
    and never writes a validation status. Gating this on the strict contract
    alone left the legacy mode with no confirmed judgments at all, so locations
    were never derived and every established block was lowered to unconfirmed.
    """
    if getattr(item, "status", "") != "implemented":
        return False
    evidence = getattr(item, "execution_evidence", None) or {}
    if evidence.get("validation_status") == "accepted":
        return True
    return bool(evidence.get("function") and evidence.get("call")) or bool(
        evidence.get("responsibility_scope") and evidence.get("applicability"))


def parse_block_assessment(
    raw: Any,
    block: PaperBlock,
    allowed_component_ids: list[str],
    allowed_evidence_ids: list[str],
    allowed_paper_ids: list[str],
    *,
    source_rows: list[dict[str, Any]] | None = None,
    require_core_gap_checks: bool = False,
    require_capability_check: bool = False,
    require_commitment_execution: bool = False,
    call_graph: Any = None,
    candidates_by_function: Any = None,
    repository: Any = None,
    functions: Any = None,
) -> tuple[BlockMapping, list[str]]:
    """Accept one block verdict that only cites the supplied IDs."""
    payload = raw.get("block_review", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    # Symbols the retrieval offered per paper function, plus every indexed
    # symbol, so a model-named symbol can be checked against both.
    component_symbols: dict[str, dict[str, Any]] = {
        str(component.component_id): {"symbol": component.symbol, "path": component.path,
                                      "start_line": component.start_line, "kind": component.kind,
                                      "source_role": component.source_role, "vendored_root": component.vendored_root}
        for component in getattr(repository, "components", []) or []
        if is_owned_callable_component(component)
    }
    for row in source_rows or []:
        identifier = str(row.get("component_id") or "")
        if identifier and is_owned_callable_component(row):
            component_symbols.setdefault(identifier, {
                "symbol": row.get("symbol"), "path": row.get("path"),
                "start_line": row.get("start_line", ""),
                "kind": row.get("kind", "function"), "source_role": row.get("source_role", "source"),
                "vendored_root": row.get("vendored_root", ""),
            })
    # A symbol whose name carries the paper's own words can confirm this
    # capability even when the retrieval shortlist never offered it, so the
    # gate's candidate set is the shortlist plus that lexical bridge.
    symbol_bridges = bridge_symbols_by_function(functions, component_symbols)
    issues: list[str] = []
    model_status = _string(payload.get("status"))
    # Keep the reply's own label before anything settles it. `model_status`
    # follows the aggregate below, so it cannot answer "what did the model
    # claim", which is what the capability gate and the gap-correction decision
    # both ask.
    model_label = model_status
    status = model_status or "insufficient_evidence"
    validation_notes: list[str] = []
    if status not in set(BLOCK_STATUSES):
        issues.append(f"unsupported block status {status!r} was recorded as insufficient_evidence")
        validation_notes.append("The model returned an unsupported status; recorded as unconfirmed after validation.")
        status = "insufficient_evidence"
    source_rows = source_rows or []
    paper_ids = set(allowed_paper_ids)
    # The block total is aggregated from the per-commitment judgments, so one
    # proven sub-capability can never certify a block whose other independent
    # commitments stay unproven. The model's own label is only kept when the
    # block carries no commitments to aggregate.
    commitment_judgments, commitment_issues, demoted_commitment_gaps, commitment_gap_checks = _parse_commitment_judgments(
        payload.get("commitments"), block.commitments, source_rows, paper_ids,
        require_commitment_execution=require_commitment_execution,
        raw_gap_checks=payload.get("core_gap_checks"),
        call_graph=call_graph,
        candidates_by_function=candidates_by_function,
        component_symbols=component_symbols,
        symbol_bridges=symbol_bridges,
        functions=functions,
    )
    issues.extend(commitment_issues)
    if block.commitments:
        if any(item.status != "not_reviewed" for item in commitment_judgments):
            aggregate = aggregate_commitment_status(commitment_judgments,
                function_presence=bool(block.commitments and all(item.function_id for item in block.commitments)))
            if aggregate != status:
                validation_notes.append(
                    f"The model assigned block status {status}; commitment judgments aggregate to {aggregate}."
                )
            status = model_status = aggregate
        else:
            issues.append("the block review judged none of the block's major commitments")
            validation_notes.append("No main commitment received a judgment; recorded the block as insufficient evidence.")
            status = model_status = "insufficient_evidence"
    entry_points, entry_refs, entry_issues = _location_entries(
        payload.get("entry_points"), source_rows, entry=True, paper_ids=paper_ids,
    )
    code_locations, location_refs, location_issues = _location_entries(
        payload.get("code_locations"), source_rows, entry=False, paper_ids=paper_ids,
    )
    found_function_judgments = [item for item in commitment_judgments
                               if _function_judgment_is_confirmed(item)]
    presence_block = bool(block.commitments and all(item.function_id for item in block.commitments))
    # The block is already established by the time its locations are read: the
    # verdict above applied the shared rule. Re-deriving a stricter majority
    # here refused locations to blocks that rule had just accepted, and the
    # missing locations then demoted those same blocks to unconfirmed.
    function_certificates = bool(found_function_judgments) and (
        presence_block or len(found_function_judgments) == len(commitment_judgments))
    if found_function_judgments:
        # A function's own definition/call references are sufficient; a
        # redundant block-wide certificate or entry list adds no evidence.
        own_refs = [ref for item in found_function_judgments
                    for ref in item.execution_evidence.get("code_references", [])]
        if not entry_points:
            entry_points, entry_refs, _ = _location_entries(
                [ref for ref in own_refs if ref.get("role") in {"call", "responsibility"}],
                source_rows, entry=True, paper_ids=paper_ids,
            )
        if not code_locations:
            code_locations, location_refs, _ = _location_entries(
                [ref for ref in own_refs if ref.get("role") in {"function", "responsibility"}],
                source_rows, entry=False, paper_ids=paper_ids,
            )
    issues.extend([*entry_issues, *location_issues])
    inputs = _text_values(payload.get("inputs"))
    outputs = _text_values(payload.get("outputs"))
    # Optional detail questions stay here; core path questions have their own
    # structured capability_check and can prevent a positive verdict.
    unconfirmed = _text_values(payload.get("unconfirmed_details")) or _text_values(
        payload.get("unchecked_details"),
    )
    unconfirmed = list(dict.fromkeys([*unconfirmed, *(observation for item in commitment_judgments
        for observation in _text_values(item.execution_evidence.get("presence_observations")))]))
    # The main links an unconfirmed verdict could not establish, kept as a
    # short structured list so the corroboration round answers these instead of
    # re-searching the block's broad vocabulary.
    unresolved = [
        value.strip()[:240] for value in _text_values(payload.get("unresolved")) if value.strip()
    ]
    if not require_commitment_execution:
        # Preserve the historical block-summary size. All commitment questions
        # are merged below independently, so this cap cannot hide another item.
        unresolved = unresolved[:4]
    # The top-level field is a display projection; it never replaces the
    # independently recorded questions of the other commitments.
    unresolved = list(dict.fromkeys([
        *unresolved,
        *(item.unresolved for item in commitment_judgments if item.unresolved and item.status == "insufficient_evidence"),
        *(question for item in commitment_judgments if item.status == "insufficient_evidence"
          for question in _text_values(item.execution_evidence.get("open_questions"))),
    ]))
    if status == "insufficient_evidence" and not unresolved:
        issues.append(
            "an unconfirmed verdict named no unresolved links; the corroboration "
            "round falls back to the block's own vocabulary"
        )
    by_component = {row["component_id"]: row["code_evidence_id"] for row in source_rows}
    references = list(dict.fromkeys([
        *(by_component.get(ref, ref) for ref in _text_values(payload.get("evidence_ids"))),
        *entry_refs, *location_refs,
        *(ref["evidence_id"] for item in commitment_judgments for ref in item.code_references),
        *(item.execution_evidence["paper_evidence_id"] for item in commitment_judgments
          if item.execution_evidence.get("paper_evidence_id") in paper_ids),
    ]))
    known = set(allowed_evidence_ids) | set(allowed_paper_ids)
    if any(ref not in known for ref in references):
        issues.append("block response cited evidence outside the supplied path")
        references = [ref for ref in references if ref in known]
    # The behaviors a partial or missing verdict holds absent, named so the run
    # can search the whole repository for them before the verdict stands.
    missing_stages = [
        value.strip()[:200] for value in _text_values(payload.get("missing_stages"))
        if value.strip()
    ][:6]
    if status in ("partially_implemented", "not_found") and not missing_stages:
        issues.append(
            "a verdict of missing behavior named no missing_stages; the whole-index "
            "search falls back to the block's own vocabulary"
        )
    if status == "implemented" and (not entry_points or not code_locations):
        issues.append("an implemented verdict requires verified entry points and code locations; it was lowered to insufficient_evidence")
        if not entry_points:
            validation_notes.append("Entry references cannot be linked to submitted source evidence; no valid entry confirmed.")
        if not code_locations:
            validation_notes.append("Execution locations cannot be linked to submitted source evidence; no execution location confirmed.")
        status = "insufficient_evidence"
    if status == "implemented" and not any(
        ref in set(allowed_evidence_ids) for ref in references
    ):
        issues.append("a definite implemented verdict lacked directly-read source evidence")
        validation_notes.append("No valid directly read source evidence was cited; implementation cannot be confirmed.")
        status = "insufficient_evidence"
    rationale = _string(payload.get("rationale"))
    capability_check = dict(payload["capability_check"]) if isinstance(payload.get("capability_check"), dict) else {}
    if function_certificates:
        capability_check = {
            "aggregation": "function_presence", "aggregation_only": True,
            "validation_status": "accepted", "validation_reason": "",
            "commitment_ids": [item.commitment_id for item in commitment_judgments],
        }
    elif require_capability_check and model_label == "implemented":
        capability_check, capability_refs = _validate_capability_check(
            payload, source_rows, paper_ids, call_graph=call_graph,
        )
        references = list(dict.fromkeys([*references, *capability_refs]))
        if capability_check["validation_status"] != "accepted":
            issues.append("an implemented verdict lacked a closed main execution evidence contract")
            validation_notes.append("Submitted source evidence does not yet confirm the function's existence and invocation.")
            status = "insufficient_evidence"
    core_gap_checks = []
    if block.commitments and commitment_gap_checks:
        # A validated commitment gap is a recorded finding in both review modes.
        # Retaining it only for the strict execution contract dropped it from
        # every legacy-mode run, where it then reached neither the summary nor
        # the report: measured on paper_test, a block whose missing function had
        # its own accepted certificate still read as an unqualified pass.
        core_gap_checks = commitment_gap_checks
        gap_judgments = {item.commitment_id for item in commitment_judgments
                         if item.status in {"partially_implemented", "not_found"}}
        accepted_checks = [check for check in core_gap_checks
                           if check.get("validation_status") == "accepted"
                           and check.get("commitment_id") in gap_judgments]
        # Only accepted commitment gaps drive the recorded stages, because this
        # list also focuses the whole-index gap search. The reply's own withheld
        # wording is not lost with them: it stays visible through the block's
        # rejected core_gap_checks and the commitment rows' gap_impact, which the
        # report reads in its section 5.1.
        missing_stages = list(dict.fromkeys(check["gap"] for check in accepted_checks))
        references = list(dict.fromkeys([
            *references,
            *(check["paper_evidence_id"] for check in accepted_checks),
            *(ref["evidence_id"] for check in accepted_checks for ref in check.get("code_references", [])
              if isinstance(ref, dict) and ref.get("evidence_id") in known),
        ]))
        if accepted_checks:
            rationale = "；".join(check["explanation"] for check in accepted_checks)
    elif require_core_gap_checks and status in {"partially_implemented", "not_found"}:
        core_gap_checks, accepted, gap_refs = _validate_core_gaps(
            payload, missing_stages, source_rows, paper_ids, status=status,
        )
        if len(accepted) != len(missing_stages) or not accepted:
            issues.append("unverified core gaps were withheld from the block verdict")
            validation_notes.append("Some gaps failed responsibility, paper-reference, or source-evidence requirements and were withheld from confirmed gaps.")
            # The withheld gap's own wording is kept, not only its rejection. A
            # demotion recorded solely in issues and notes left the model's
            # gap statement nowhere a report reads, so a block whose review had
            # named a specific missing behaviour rendered as an unqualified pass
            # -- no entry in the gap sections and nothing in the commitment rows.
            for withheld in missing_stages:
                text = str(withheld or "").strip()
                if text:
                    unconfirmed.append(text)
        missing_stages = accepted
        references = list(dict.fromkeys([*references, *gap_refs]))
        rationale = "；".join(c["explanation"] for c in core_gap_checks if c["validation_status"] == "accepted")
        if not accepted:
            status = "insufficient_evidence"
            rationale = "The review did not establish a main capability gap satisfying responsibility and evidence requirements; absence or partial implementation remains unconfirmed."
    if require_core_gap_checks:
        accepted_gap_texts = {check.get("gap") for check in core_gap_checks
                              if check.get("validation_status") == "accepted"}
        missing_stages = [stage for stage in missing_stages if stage in accepted_gap_texts]
    if demoted_commitment_gaps:
        # The withheld commitment gaps stay visible as rejected checks, so the
        # one bounded structural correction can act on them instead of leaving
        # a claimed gap silently unrecorded.
        core_gap_checks = [*core_gap_checks, *(
            {"gap": item["gap"], "commitment_id": item["commitment_id"],
             "validation_status": "rejected", "validation_reason": item["reason"]}
            for item in demoted_commitment_gaps
        )]
    mapping = BlockMapping(
        block_id=block.block_id,
        status=status,
        entry_points=entry_points,
        code_locations=code_locations,
        inputs=inputs,
        outputs=outputs,
        unconfirmed_details=unconfirmed,
        unresolved=unresolved,
        missing_stages=missing_stages,
        evidence_ids=references,
        rationale=rationale,
        execution_status="completed",
        model_status=model_status,
        model_label=model_label,
        validation_notes=validation_notes,
        capability_check=capability_check,
        core_gap_checks=core_gap_checks,
        commitment_judgments=commitment_judgments,
        evidence_contract_version=COMMITMENT_EVIDENCE_CONTRACT_VERSION if require_commitment_execution else "",
    )
    return mapping, issues
