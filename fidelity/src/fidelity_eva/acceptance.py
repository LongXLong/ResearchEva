"""Pre-register and compare cross-project acceptance without hiding failed samples."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fidelity_eva.artifacts import atomic_write_json
from fidelity_eva.run_manifest import file_sha256, evaluator_identity


KINDS = {"baseline", "behavior_mutation", "equivalent_refactor", "paper_variation"}


def seal_protocol(path: Path):
    document = json.loads(path.read_text(encoding="utf-8"))
    document["protocol_schema_version"] = 1
    document["preregistration_id"] = uuid4().hex
    document["registered_utc"] = datetime.now(timezone.utc).isoformat()
    document["evaluator_source_sha256"] = evaluator_identity()["source_sha256"]
    for project in document["projects"]:
        project["manifest_sha256"] = file_sha256(path.parent / project["manifest"])
    return document


def validate_protocol(path: Path):
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("protocol_schema_version") != 1 or not document.get("preregistration_id"):
        raise ValueError("Seal the acceptance protocol before evaluation")
    if not document.get("registered_utc"):
        raise ValueError("Acceptance registration time is missing")
    try:
        if datetime.fromisoformat(document["registered_utc"]).tzinfo is None:
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError("Acceptance registration time needs an explicit timezone") from None
    minimum = document.get("minimum_repeats", 3)
    if isinstance(minimum, bool) or not isinstance(minimum, int) or not 1 <= minimum <= 100:
        raise ValueError("minimum_repeats must be between 1 and 100")
    projects = document.get("projects", [])
    if any(not isinstance(row.get("language"), str) or not row["language"].strip() for row in projects) or len(projects) < 2 or len({row.get("language") for row in projects}) < 2:
        raise ValueError("Acceptance requires at least two projects and two declared languages")
    if {row.get("partition") for row in projects} != {"development", "holdout"}:
        raise ValueError("Declare both development and holdout projects")
    identifiers = [row["id"] for row in projects]
    if len(set(identifiers)) != len(identifiers) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in identifiers):
        raise ValueError("Project IDs must be unique safe names")
    loaded = []
    model_settings = set()
    for project in projects:
        if project["partition"] == "holdout" and project.get("used_for_prompt_tuning") is not False:
            raise ValueError("Holdout must be explicitly declared unused for prompt tuning")
        manifest_path = (path.parent / project["manifest"]).resolve()
        if file_sha256(manifest_path) != project.get("manifest_sha256"):
            raise ValueError("A registered experiment manifest changed")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        from fidelity_eva.llm.config import LLMConfig
        defaults = LLMConfig()
        settings = manifest.get("config", {})
        model_settings.add(tuple(settings.get(name, getattr(defaults, name)) for name in ("model", "provider", "base_url", "temperature")))
        runs = manifest.get("runs", [])
        if {row.get("variant_kind") for row in runs} != KINDS:
            raise ValueError("Each project needs baseline, behavior mutation, equivalent refactor and paper variation")
        run_ids = [row.get("id", "") for row in runs]
        if len(set(run_ids)) != len(run_ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in run_ids):
            raise ValueError("Experiment run IDs must be unique safe names")
        baseline_id = manifest.get("baseline_id", "baseline")
        baselines = [row for row in runs if row["variant_kind"] == "baseline"]
        if len(baselines) != 1 or baselines[0]["id"] != baseline_id:
            raise ValueError("Declare exactly one baseline matching baseline_id")
        if manifest.get("frozen_paper_result"):
            raise ValueError("Paper-variation acceptance needs fresh extraction, not a globally frozen Paper IR")
        if not manifest.get("independent_samples", True) or manifest.get("config", {}).get("cache_mode", "refresh") not in {"refresh", "off"}:
            raise ValueError("Acceptance repeats require independent responses")
        for run in runs:
            repeats = run.get("repeats", 1)
            if isinstance(repeats, bool) or not isinstance(repeats, int) or not minimum <= repeats <= 100:
                raise ValueError("Every registered run must meet minimum_repeats")
            labels = run.get("labels", [])
            if not labels or any(label.get("expected") not in {"consistent", "inconsistent", "unchanged"} for label in labels):
                raise ValueError("Pre-register explicit target labels for every run")
            if any(not label.get("label") or not label.get("selector") for label in labels):
                raise ValueError("Labels need names and unambiguous requirement selectors")
            if run["variant_kind"] == "behavior_mutation":
                mutations = [label for label in labels if label["expected"] == "inconsistent"]
                if not mutations or any(not label.get("required_code_symbol") and not label.get("required_code_locator_contains") for label in mutations):
                    raise ValueError("Mutation targets need localization labels")
            if run["variant_kind"] in {"equivalent_refactor", "paper_variation"}:
                if any(label["expected"] != "unchanged" for label in labels) or not run.get("preservation_evidence"):
                    raise ValueError("Equivalent variants need unchanged labels and preservation evidence")
        loaded.append((project, manifest_path, manifest))
    if len(model_settings) != 1:
        raise ValueError("Cross-project accuracy requires the same registered model and sampling parameters")
    return document, loaded


def run_acceptance(protocol_path: Path, output: Path, *, execute=False):
    from fidelity_eva.experiments import run_manifest
    document, projects = validate_protocol(protocol_path)
    if execute and document.get("evaluator_source_sha256") != evaluator_identity()["source_sha256"]:
        raise ValueError("Evaluator source changed after registration; register a new protocol")
    registered = completed = mismatch_total = mismatch_detected = confirmed = 0
    consistent_total = false_positives = abstentions = unchanged_total = unchanged_passed = 0
    summaries = {}
    seen_run_ids = set()
    qualifications = []
    human_confirmed = eligible_completed = 0
    registration_time = datetime.fromisoformat(document["registered_utc"])
    for project, path, manifest in projects:
        summary = run_manifest(path, output / project["id"], execute=execute)
        summaries[project["id"]] = {"partition": project["partition"], "declared_language": project["language"], **summary}
        for run in manifest["runs"]:
            for repeat in range(run.get("repeats", 1)):
                registered += 1
                comparison = summary["comparisons"].get(f"{run['id']}_{repeat + 1:02d}")
                completed += int(bool(comparison and comparison["run_complete"]))
                reasons = []
                provenance = comparison.get("evaluation_provenance", {}) if comparison else {}
                identifier = provenance.get("run_id")
                if not identifier or identifier in seen_run_ids:
                    reasons.append("missing_or_duplicate_run_id")
                seen_run_ids.add(identifier)
                if provenance.get("evaluator_source_sha256") != document.get("evaluator_source_sha256"):
                    reasons.append("evaluator_version_unmatched_or_unknown")
                if provenance.get("sampling_kind") != "end_to_end":
                    reasons.append("full_flow_sampling_unconfirmed")
                sampling = provenance.get("sampling", {})
                if not sampling.get("all_flow_fresh"):
                    reasons.append("independent_response_provenance_unconfirmed")
                try:
                    if datetime.fromisoformat(provenance["started_utc"]) < registration_time:
                        reasons.append("sample_precedes_registration")
                except (KeyError, TypeError, ValueError):
                    reasons.append("sample_timestamp_unknown")
                eligible = not reasons and bool(comparison and comparison["run_complete"])
                eligible_completed += int(eligible)
                qualifications.append({"project_id": project["id"], "run_id": run["id"], "repeat": repeat + 1,
                                       "eligible_for_registered_accuracy": eligible, "reasons": reasons})
                for index, label in enumerate(run["labels"]):
                    expected = label["expected"]
                    target = comparison["targets"][index] if comparison else None
                    abstentions += int(not target or target["status"] not in {"consistent", "inconsistent"})
                    if expected == "inconsistent":
                        mismatch_total += 1
                        passed = bool(target and target["passed"])
                        mismatch_detected += int(passed)
                        confirmed += int(passed and target["independent_audit"]["status"] == "confirmed")
                        human_confirmed += int(eligible and passed and target["independent_audit"]["status"] == "confirmed"
                                               and target["independent_audit"].get("human_status") == "confirmed")
                    elif expected == "consistent":
                        consistent_total += 1
                        false_positives += int(bool(target and target["status"] == "inconsistent" and target.get("grounded")))
                    else:
                        unchanged_total += 1
                        unchanged_passed += int(bool(target and target["passed"]))
    totals = {"registered_samples": registered, "completed_samples": completed,
              "registered_mismatch_targets": mismatch_total, "grounded_model_detections": mismatch_detected,
              "independently_confirmed_detections": confirmed,
              "eligible_completed_samples": eligible_completed,
              "preregistered_human_confirmed_detections": human_confirmed,
              "model_detection_rate": mismatch_detected / mismatch_total if mismatch_total else None,
              "independently_confirmed_detection_rate": confirmed / mismatch_total if mismatch_total else None,
              "preregistered_human_confirmed_detection_rate": human_confirmed / mismatch_total if mismatch_total else None,
              "registered_consistent_targets": consistent_total, "false_positives": false_positives,
              "false_positive_rate": false_positives / consistent_total if consistent_total else None,
              "registered_equivalence_targets": unchanged_total, "preserved_equivalence_targets": unchanged_passed,
              "equivalence_preservation_rate": unchanged_passed / unchanged_total if unchanged_total else None,
              "abstentions_or_missing_targets": abstentions}
    result = {"protocol_id": document["preregistration_id"], "protocol_sha256": file_sha256(protocol_path),
              "execution_requested": execute, "status": "requires_manual_accuracy_acceptance",
              "totals": totals, "projects": summaries, "sample_qualifications": qualifications,
              "boundary": "Failed, missing and incomplete samples remain in denominators. Project/language/holdout and equivalence declarations require human verification. Synthetic tests verify mechanisms, not model accuracy."}
    atomic_write_json(output / "acceptance.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "compare"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Explicitly send evaluator model requests; otherwise compare archives only")
    args = parser.parse_args(argv)
    if args.action == "seal":
        if args.run:
            parser.error("seal cannot send model requests")
        if args.output.resolve().parent != args.protocol.resolve().parent:
            parser.error("sealed protocol must remain beside the draft so manifest paths keep their meaning")
        if args.output.exists():
            parser.error("registered protocol already exists; choose a new registration file")
        atomic_write_json(args.output, seal_protocol(args.protocol))
    else:
        summary = run_acceptance(args.protocol, args.output, execute=args.run)
        print(json.dumps(summary["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
