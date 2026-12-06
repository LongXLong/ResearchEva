"""Opt-in experimental runner and label-only comparison; labels never enter prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from string import Formatter
from collections import Counter
from pathlib import Path
from typing import Any

from fidelity_eva.execution_state import execution_summary
from fidelity_eva.llm.config import LLMConfig
from fidelity_eva.system_fidelity import system_result_from_dict, aggregate_semantic_status, behavior_review_scope, validate_system_result
from fidelity_eva.system_pipeline import run_system_fidelity_analysis, write_system_fidelity_outputs
from fidelity_eva.artifacts import load_result, atomic_write_json
from fidelity_eva.semantic_audit import audit_summary
from fidelity_eva.run_manifest import cache_sampling_summary, review_provenance
from fidelity_eva.capability_summary import confirmed_commitment_capability, confirmed_block_gaps


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def requirement_rows(result: Any) -> list[dict[str, Any]]:
    invalid = bool(validate_system_result(result))
    quotes = {item.evidence_id: item.quote for item in result.paper_system.evidence}
    checks = {check.requirement_ref: check for mapping in result.function_mappings for check in mapping.behavior_checks}
    components = {item.component_id: item for item in result.repository.components}
    rows = []
    for requirement in result.behavior_requirements:
        if requirement.scope_decision == "excluded":
            continue
        paper_quotes = sorted({_normalize(quotes.get(reference, "")) for reference in requirement.paper_evidence_ids})
        identity = json.dumps([paper_quotes, requirement.field_name, _normalize(requirement.expected_behavior)], ensure_ascii=False)
        check = checks.get(requirement.requirement_ref)
        status = "insufficient_evidence" if invalid else aggregate_semantic_status([requirement], [check] if check else [])
        rows.append({"anchor": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                     "expected_behavior": requirement.expected_behavior, "paper_quotes": paper_quotes,
                     "status": status, "check_status": check.status if check else "not_reviewed",
                     "requirement_ref": requirement.requirement_ref,
                     "cited_code_symbols": sorted({components[reference.component_id].symbol
                                                   for reference in check.code_references
                                                   if reference.component_id in components}) if check else [],
                     "cited_code_locators": sorted({reference.locator for reference in check.code_references}) if check else [],
                     "grounded": bool(not invalid and check and check.code_references and check.paper_evidence_ids)})
    return rows


def select_requirement(rows: list[dict[str, Any]], selector: dict[str, str]) -> dict[str, Any]:
    found = [row for row in rows if
             _normalize(selector.get("expected_behavior_contains", "")) in _normalize(row["expected_behavior"])
             and any(_normalize(selector.get("paper_quote_contains", "")) in quote for quote in row["paper_quotes"])]
    if len(found) != 1:
        return {"status": "ambiguous" if found else "unmatched", "matches": len(found)}
    return found[0]


def _capability_function_matches(result: Any, capability: dict[str, Any]) -> list[Any]:
    """Correspondence from paper anchors and content first; names last.

    A registered capability may be spelled differently by the extraction, and a
    name-only match silently dropped it from the denominator. `anchors` are
    substrings of the paper's own text: a function whose evidence quotes carry
    one corresponds to the capability regardless of its name. `match_content`
    phrases test the function's described behavior; `match_any` names remain as
    the auxiliary tier.
    """
    functions = list(result.paper_system.functions)
    anchors = [_normalize(str(item)) for item in capability.get("anchors") or [] if str(item).strip()]
    if anchors:
        quotes = {item.evidence_id: _normalize(f"{item.quote} {item.claim}")
                  for item in result.paper_system.evidence}
        found = [item for item in functions
                 if any(anchor in " ".join(quotes.get(evidence_id, "")
                                           for evidence_id in (item.evidence_ids or [])).casefold()
                        for anchor in anchors)]
        if found:
            return found
    phrases = [_normalize(str(item)) for item in capability.get("match_content") or [] if str(item).strip()]
    if phrases:
        found = [item for item in functions
                 if any(phrase in _normalize(" ".join([
                     item.name, item.purpose, *(item.main_behavior or []), *(item.outputs or []),
                 ])) for phrase in phrases)]
        if found:
            return found
    names = [_normalize(str(item)) for item in capability.get("match_any") or [] if str(item).strip()]
    return [item for item in functions
            if any(name in _normalize(item.name) for name in names)]


def _capability_outcome(expect: str, statuses: list[str]) -> tuple[str, bool]:
    """One capability's outcome across every block that carries it.

    A capability spread over several modules is only confirmed when all its
    blocks read implemented; one block's gap is still a gap, and one block's
    unconfirmed review still withholds confirmation.
    """
    if any(status == "not_reviewed" for status in statuses):
        return "not_concluded", False
    if expect == "found":
        if any(status in {"partially_implemented", "not_found"} for status in statuses):
            return "false_gap", False
        if all(status == "implemented" for status in statuses):
            return "confirmed", True
        return "unconfirmed", False
    if any(status in {"partially_implemented", "not_found"} for status in statuses):
        return "gap_confirmed", True
    if any(status == "insufficient_evidence" for status in statuses):
        return "unconfirmed", False
    return "missed", False


def _capability_commitments(result: Any, block: Any, capability: dict[str, Any]) -> list[Any]:
    """Use extracted function ownership, or legacy commitments' paper anchors.

    Parent membership, code names and verdict prose cannot establish which
    sibling commitment the reference promises. A shared anchor retains every
    matching commitment rather than selecting whichever one passed.
    """
    function_ids = {item.function_id for item in _capability_function_matches(result, capability)}
    function_items = [item for item in block.commitments if item.function_id]
    if function_items:
        return [item for item in function_items if item.function_id in function_ids]
    anchors = [_normalize(str(item)) for item in capability.get("anchors", []) if str(item).strip()]
    if not anchors:
        return []
    quotes = {item.evidence_id: _normalize(f"{item.quote} {item.claim}")
              for item in result.paper_system.evidence}
    return [commitment for commitment in block.commitments if any(
        anchor in " ".join(quotes.get(identifier, "") for identifier in commitment.evidence_ids)
        for anchor in anchors)]


def _verified_commitment_status(result: Any, mapping: Any, commitment_id: str) -> str:
    if mapping is None or (mapping.execution_status != "completed"
                           and mapping.capability_check.get("aggregation") != "commitment_batches"):
        return "not_reviewed"
    judgments = [item for item in mapping.commitment_judgments if item.commitment_id == commitment_id]
    if len(judgments) != 1:
        return "not_reviewed"
    status = judgments[0].status
    if status == "implemented":
        return "implemented" if confirmed_commitment_capability(result, mapping, commitment_id) else "insufficient_evidence"
    if status in {"partially_implemented", "not_found"}:
        return status if any(check.get("commitment_id") == commitment_id
                             for check in confirmed_block_gaps(result, mapping)) else "insufficient_evidence"
    return status


def main_capability_rows(result: Any, capabilities: list[dict[str, Any]],
                         *, unreviewed_block_ids: Any = ()) -> dict[str, Any]:
    """Compare a small manual reference of main capabilities, block by block.

    The reference is deliberately coarse: it names only the capabilities the
    experiment must confirm (found) or must detect as missing, never every
    function, helper or interface detail. Entries with gate=False are
    supplementary hard cases: their outcome is reported but excluded from the
    gated totals. EVERY gated capability counts in the denominator: one whose
    correspondence to the extraction could not be established is reported as
    unmatched -- the pending state of the correspondence, neither a pass nor a
    statement that the function is absent. A capability whose functions span
    several blocks is judged over all of those blocks, not the first one; a
    block whose review never completed makes it not_concluded, never
    unconfirmed, because a transport failure must not read as the model having
    weighed the evidence.
    """
    status_by_block = {mapping.block_id: mapping.status for mapping in result.block_mappings}
    mappings_by_block = {mapping.block_id: mapping for mapping in result.block_mappings}
    blocks_by_id = {block.block_id: block for block in result.blocks}
    unreviewed = set(unreviewed_block_ids)
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    gated_total = gated_passed = 0
    for capability in capabilities or []:
        expect = capability.get("expect", "found")
        gate = bool(capability.get("gate", True))
        if gate:
            gated_total += 1
        matches = _capability_function_matches(result, capability)
        if not matches:
            counts["unmatched"] += 1
            rows.append({"id": capability.get("id", ""), "expect": expect, "gate": gate,
                         "matched": False, "outcome": "unmatched", "passed": False})
            continue
        function_ids = {item.function_id for item in matches}
        block_ids = [item.block_id for item in result.blocks if function_ids & set(item.function_ids)]
        if not block_ids:
            counts["not_concluded"] += 1
            rows.append({"id": capability.get("id", ""), "expect": expect, "gate": gate, "matched": True,
                         "function_names": sorted(item.name for item in matches),
                         "block_id": "", "block_ids": [], "status": "not_reviewed",
                         "outcome": "not_concluded", "passed": False})
            continue
        statuses = {block_id: status_by_block.get(block_id, "not_reviewed") for block_id in block_ids}
        commitments_by_block = {block_id: _capability_commitments(result, blocks_by_id[block_id], capability)
                                for block_id in block_ids}
        # Every carrying block needs reliable correspondence. A partial match
        # must not erase the responsibility represented by an unmatched block.
        commitment_statuses = {
            f"{block_id}:{commitment.commitment_id}": _verified_commitment_status(
                result, mappings_by_block.get(block_id), commitment.commitment_id)
            for block_id, commitments in commitments_by_block.items() for commitment in commitments
        } if all(commitments_by_block.values()) else {}
        if any(block_id in unreviewed for block_id in block_ids) and not commitment_statuses:
            outcome, passed = "not_concluded", False
        else:
            outcome, passed = _capability_outcome(expect, list((commitment_statuses or statuses).values()))
        counts[outcome] += 1
        if gate:
            gated_passed += int(passed)
        rows.append({"id": capability.get("id", ""), "expect": expect, "gate": gate, "matched": True,
                     "function_names": sorted(item.name for item in matches),
                     "block_id": ",".join(block_ids), "block_ids": block_ids,
                     "status": (list((commitment_statuses or statuses).values())[0]
                                if len(commitment_statuses or statuses) == 1 else
                                ", ".join(f"{key}={value}" for key, value in (commitment_statuses or statuses).items())),
                     "status_by_block": statuses,
                     "judgment_scope": "commitment" if commitment_statuses else "block",
                     "status_by_commitment": commitment_statuses,
                     "outcome": outcome, "passed": passed})
    return {"reference": rows, "outcomes": dict(sorted(counts.items())),
            "gated_total": gated_total, "gated_passed": gated_passed,
            "not_concluded_total": counts["not_concluded"], "unmatched_total": counts["unmatched"]}


def compare_results(result: Any, labels: list[dict[str, Any]], baseline: Any | None = None,
                    coverage_symbols: list[str] | None = None,
                    main_capabilities: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = requirement_rows(result)
    original = requirement_rows(baseline) if baseline else []
    targets = []
    mismatch_total = mismatch_detected = unchanged_total = false_positives = 0
    abstentions = 0
    wrong_localizations = 0
    audits = audit_summary(result)
    independently_confirmed = 0
    for label in labels:
        selected = select_requirement(rows, label["selector"])
        expected = label["expected"]
        observed = selected["status"]
        grounded_conflict = observed == "inconsistent" and selected.get("grounded", False)
        required_symbol = label.get("required_code_symbol")
        required_locator = label.get("required_code_locator_contains")
        localized = (not required_symbol or required_symbol in selected.get("cited_code_symbols", [])) and (
            not required_locator or any(_normalize(required_locator.replace("\\", "/")) in _normalize(locator.replace("\\", "/"))
                                       for locator in selected.get("cited_code_locators", [])))
        selected = {**selected, "target_localization_correct": localized if required_symbol or required_locator else None}
        audit = audits["targets"].get(f"behavior_requirement:{selected.get('requirement_ref')}", {"status": "not_audited"})
        selected["independent_audit"] = audit
        if expected == "inconsistent":
            mismatch_total += 1
            mismatch_detected += int(grounded_conflict and localized)
            wrong_localizations += int(grounded_conflict and not localized)
            passed = grounded_conflict and localized
            independently_confirmed += int(passed and audit["status"] == "confirmed")
        elif expected == "consistent":
            unchanged_total += 1
            false_positives += int(grounded_conflict)
            passed = observed == "consistent"
        elif expected == "unchanged":
            reference = select_requirement(original, label.get("baseline_selector", label["selector"]))
            passed = observed in ("consistent", "inconsistent") and observed == reference["status"]
            selected = {**selected, "baseline_status": reference["status"]}
        else:
            raise ValueError(f"Unknown expected label: {expected}")
        abstentions += int(observed not in ("consistent", "inconsistent"))
        targets.append({"label": label["label"], "expected": expected, **selected, "passed": passed})
    initial_by_anchor: dict[str, list[dict[str, Any]]] = {}
    for row in original:
        initial_by_anchor.setdefault(row["anchor"], []).append(row)
    current_by_anchor: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        current_by_anchor.setdefault(row["anchor"], []).append(row)
    aligned = []
    for anchor, current in current_by_anchor.items():
        previous = initial_by_anchor.get(anchor, [])
        if len(current) != 1 or len(previous) != 1:
            aligned.append({"anchor": anchor, "alignment": "unmatched_or_ambiguous"})
            continue
        before, after = previous[0]["status"], current[0]["status"]
        aligned.append({"anchor": anchor, "baseline": before, "variant": after,
                        "semantic_state_preserved": before in ("consistent", "inconsistent") and before == after,
                        "new_unknown": before in ("consistent", "inconsistent") and after not in ("consistent", "inconsistent")})
    ledger = result.run_metadata.get("request_ledger", [])
    offered_symbols = {row["symbol"] for packet in result.run_metadata.get("source_evidence_packets", [])
                       for row in packet.get("offered", [])}
    count = Counter(row["check_status"] for row in rows)
    completion = execution_summary(result)
    complete = completion["run_complete"]
    return {"targets": targets, "target_mismatch_total": mismatch_total, "target_mismatch_detected": mismatch_detected,
            "independently_confirmed_target_mismatches": independently_confirmed,
            "semantic_audit": audits,
            "evaluation_provenance": {"run_id": result.run_metadata.get("run_id"),
                                      "started_utc": result.run_metadata.get("started_utc"),
                                      "evaluator_source_sha256": result.run_metadata.get("run_manifest", {}).get("evaluator", {}).get("source_sha256"),
                                      "sampling_kind": result.run_metadata.get("sampling_kind"),
                                      "sampling": cache_sampling_summary(ledger)},
            "target_detection_rate": mismatch_detected / mismatch_total if mismatch_total else None,
            "unchanged_registered_total": unchanged_total, "false_positives": false_positives,
            "false_positive_rate": false_positives / unchanged_total if unchanged_total else None,
            "target_abstentions_or_alignment_gaps": abstentions,
            "target_wrong_localizations": wrong_localizations,
            "applicable_requirements": len(rows), "check_statuses": dict(count),
            "review_coverage": (count["supported"] + count["contradicted"] + count["insufficient_evidence"]) / len(rows) if rows else None,
            "run_complete": complete, "execution_summary": completion, "validation_errors": completion["validation_errors"], "anchor_alignment": aligned,
            "major_capability_summary": completion["major_capability_summary"],
            "baseline_only_anchors": sorted(set(initial_by_anchor) - set(current_by_anchor)),
            "offered_symbol_diagnostics": {name: name in offered_symbols for name in (coverage_symbols or [])},
            "main_reference": main_capability_rows(
                result, main_capabilities or [],
                unreviewed_block_ids=[*completion["unfinished_presence_subjects"],
                                      *(mapping.block_id for mapping in result.block_mappings
                                        if mapping.execution_status != "completed")]),
            "review_provenance": review_provenance(result),
            "cost": {"logical_calls": sum(row.get("calls", 0) for row in ledger),
                     "http_attempts": sum(row.get("http_attempts", 0) for row in ledger),
                     "cache_hits": sum(row.get("cache_hit", False) for row in ledger),
                     "known_input_tokens": sum(row.get("input_tokens", 0) for row in ledger),
                     "known_output_tokens": sum(row.get("output_tokens", 0) for row in ledger),
                     "unknown_usage_requests": sum(not row.get("usage_known", False) for row in ledger),
                     "elapsed_seconds": result.run_metadata.get("elapsed_seconds"),
                     "sampling_kind": result.run_metadata.get("sampling_kind", "legacy_unknown")}}


def run_manifest(manifest_path: Path, output: Path, *, execute: bool = False) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    ids = [entry["id"] for entry in manifest["runs"]]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in ids):
        raise ValueError("Experiment run IDs must be unique safe directory names.")
    if any(not isinstance(entry.get("repeats", 1), int) or isinstance(entry.get("repeats", 1), bool)
           or not 1 <= entry.get("repeats", 1) <= 100 for entry in manifest["runs"]):
        raise ValueError("Experiment repeats must be an integer between 1 and 100.")
    for entry in manifest["runs"]:
        pattern = entry.get("result_pattern")
        if pattern and any(field is not None and (field != "repeat" or conversion is not None)
                           for _, field, _, conversion in Formatter().parse(pattern)):
            raise ValueError("result_pattern only supports the repeat field")
    # A comparison is only a comparison when every run reads the same capability
    # set. Without a frozen Paper IR each run extracts its own, and on a real batch
    # the four groups of one paper shared no capability name at all, so the gap
    # counts were compared across four different capability lists. Refuse to start
    # a multi-run comparison that would silently do that.
    if execute and manifest["runs"]:
        papers = [str(entry.get("paper") or "") for entry in manifest["runs"]]
        repeated = sorted({name for name in papers if name and papers.count(name) > 1})
        if repeated and not manifest.get("frozen_paper_result"):
            raise ValueError(
                "Runs that compare one paper must share a frozen Paper IR: each "
                "unfrozen run extracts its own capability set, so the groups would "
                "be compared across different capability lists. Set "
                "manifest['frozen_paper_result'] (optionally together with "
                "manifest['paper_function_names']). Papers used by several runs: "
                + ", ".join(repeated))
    frozen = None
    if execute and manifest.get("frozen_paper_result"):
        frozen = load_result(base / manifest["frozen_paper_result"])
        selected = manifest.get("paper_function_names")
        if selected:
            retained = {item.function_id for item in frozen.paper_system.functions if item.name in selected}
            if len(retained) != len(selected):
                raise ValueError("Focused frozen Paper IR has an absent or duplicate selected name.")
            frozen.paper_system.functions = [item for item in frozen.paper_system.functions if item.function_id in retained]
            frozen.paper_system.relations = [item for item in frozen.paper_system.relations
                                             if item.source_function_id in retained and item.target_function_id in retained]
            frozen.paper_system.flows = []
            evidence_refs = {reference for item in [*frozen.paper_system.functions, *frozen.paper_system.relations] for reference in item.evidence_ids}
            frozen.paper_system.evidence = [item for item in frozen.paper_system.evidence if item.evidence_id in evidence_refs]
    attempts = []
    results = {}
    allowed_config = {"model", "provider", "base_url", "api_key_env", "temperature", "cache_mode", "timeout_seconds",
                      "max_retries", "stream", "stream_idle_timeout_seconds", "request_total_timeout_seconds",
                      "run_deadline_seconds", "max_total_tokens", "max_output_tokens_total", "llm_corroboration",
                      "function_merge_review", "paper_extract_workers"}
    review_mode = manifest.get("review_mode", "presence")
    if review_mode not in {"presence", "consistency"}:
        raise ValueError("review_mode must be presence or consistency")
    settings = manifest.get("config", {})
    if set(settings) - allowed_config:
        raise ValueError("Experiment config contains unsupported fields.")
    if settings.get("cache_mode", "refresh") == "reuse" and manifest.get("independent_samples", True):
        raise ValueError("Independent experiments require refresh or off.")
    for entry in manifest["runs"]:
        for repeat in range(int(entry.get("repeats", 1))):
            name = f"{entry['id']}_{repeat + 1:02d}"
            directory = output / name
            record = {"id": entry["id"], "repeat": repeat + 1, "status": "completed"}
            try:
                if execute:
                    if (directory / "system_fidelity.json").exists():
                        raise ValueError("A recorded sample already exists; use a new output directory for independent runs.")
                    # Material selection is part of the default flow and is not a
                    # deep-review option, so it must not be derived from the
                    # review mode here. Deriving it made the manifest record a
                    # different configuration from the one the CLI actually ran
                    # for the same review mode.
                    config = LLMConfig(**{**{"cache_mode": "refresh",
                                                    "llm_corroboration": True}, **settings},
                                       cache_dir=output / ".llm-cache", detailed_review=review_mode == "consistency")
                    result = run_system_fidelity_analysis(base / entry["paper"], base / entry["code_root"], config,
                                                          frozen_paper_result=frozen, checkpoint_dir=directory / ".checkpoints")
                    result.run_metadata["experiment_scope"] = {
                        "paper_function_names": manifest.get("paper_function_names"),
                        "repeat": repeat + 1, "independent_samples": manifest.get("independent_samples", True),
                        "label_source": "comparison only; not submitted to the evaluator",
                    }
                    write_system_fidelity_outputs(result, directory)
                else:
                    if entry.get("result_pattern"):
                        path = base / entry["result_pattern"].format(repeat=repeat + 1)
                    else:
                        path = base / entry["result"] if entry.get("result") else directory / "system_fidelity.json"
                    result = load_result(path)
                results[name] = result
            except (OSError, ValueError, RuntimeError) as exc:
                record.update(status="failed", error=str(exc)[:500])
            attempts.append(record)
            atomic_write_json(output / "attempts.json", attempts)
    baseline = results.get(manifest.get("baseline_id", "baseline") + "_01")
    comparisons = {}
    for entry in manifest["runs"]:
        for repeat in range(int(entry.get("repeats", 1))):
            name = f"{entry['id']}_{repeat + 1:02d}"
            if name in results:
                comparisons[name] = compare_results(results[name], entry.get("labels", []), baseline,
                                                     entry.get("coverage_symbols", []),
                                                     entry.get("main_capabilities", []))
    summary = {"experiment": manifest.get("name"), "attempts": attempts, "comparisons": comparisons,
               "execution_requested": execute, "scope": "No target repository program was executed.",
            "equivalence_evidence": manifest.get("equivalence_evidence", [])}
    atomic_write_json(output / "comparison.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Send fresh evaluator model requests; default only compares saved results.")
    args = parser.parse_args(argv)
    summary = run_manifest(args.manifest, args.output, execute=args.run)
    print(json.dumps({"attempts": summary["attempts"], "comparison": str(args.output / "comparison.json")}, ensure_ascii=False))
    return 1 if any(row["status"] == "failed" for row in summary["attempts"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
