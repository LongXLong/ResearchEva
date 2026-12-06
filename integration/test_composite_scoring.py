"""Rule-level tests for the independent composite scoring module.

Escaped legacy-language strings exercise compatibility with archived inputs.
All generated display text is expected in English.

These tests use explicit synthetic artifacts.  They are contract tests, not
claims that the novelty scale has been calibrated on real papers.
"""
from __future__ import annotations
import json
from pathlib import Path

import pytest

from research_eva.scoring.aggregate import score_total, validate_weights
from research_eva.scoring.effectiveness import score_effectiveness
from research_eva.scoring.fidelity import score_fidelity
from research_eva.scoring.novelty import build_payload, score_novelty

V5 = "2026-11-05.equal-weight-absence-share.v5.2"


@pytest.fixture(autouse=True)
def isolated_scoring_storage(tmp_path, monkeypatch):
    """Keep rule tests independent of workstation databases and test order."""
    from research_eva import storage
    monkeypatch.setattr(storage, "DATA", tmp_path / "runtime")
    storage.init()


def block(bid, value, **extra):
    level = None if value is None else "black" if value >= .8 else "half" if value >= .4 else "white"
    return {"block_id": bid, "block_name": bid, "score": value, "adjusted_score": value,
            "level": level,
            "review_required": False, "white_fact_gate": {}, "conflicts": [], "reasons": [], **extra}


def fidelity(value=80.0, blocks=None, run_complete=True, mappings=True,
             full_blocks=None, mapping_ids=None):
    if blocks is None:
        blocks = [block("B1", .8), block("B2", .6), block("B3", 1.0)]
    authoritative = (full_blocks if full_blocks is not None
                     else [{"block_id": b["block_id"], "name": b["block_name"]} for b in blocks])
    mapped = (mapping_ids if mapping_ids is not None else [b["block_id"] for b in blocks])
    raw = {
        "blocks": authoritative,
        "run_metadata": {
            "fidelity_scoring": {"policy_version": V5, "blocks": blocks},
            "execution_summary": {"run_complete": run_complete, "validity_status": "valid",
                                  "required_tasks": 3, "completed_tasks": 3 if run_complete else 2},
            "input_manifest": {"paper_raw_sha256": "paper"},
        },
        "block_mappings": ([{"block_id": bid} for bid in mapped] if mappings else []),
    }
    return {"module": "fidelity", "run_id": "rf", "run_status": "completed_with_issues",
            "raw": raw, "paper_sha256": "paper"}


def criteria(count, requirement_id="G001"):
    values = {}
    for index, name in enumerate(("claim", "objective", "factors", "procedure")):
        aligned = index < count
        values[name] = {
            "aligned": aligned,
            "reason": "ok" if aligned else "not met",
            "reference_evidence": [{"paragraph_id": "P001", "quote": "Evidence sentence."}] if aligned else [],
            "generated_evidence": [{"experiment_id": requirement_id, "quote": "plan evidence"}] if aligned else [],
        }
    return values


def effectiveness(counts=(4, 3, 2), *, mode="paper", missing_bool=False, evidence=True):
    plans = []
    assessments = []
    for index, count in enumerate(counts, start=1):
        rid = f"G{index:03d}"
        plans.append({"experiment_id": rid, "name": f"requirement {index}", "description": "plan evidence"})
        item = criteria(count, rid)
        if missing_bool:
            del item["procedure"]["aligned"]
        if not evidence:
            item["claim"]["reference_evidence"] = []
        assessments.append({"system_experiment_id": rid, "author_experiment_ids": ["A001"],
                            "coverage": "Fully covered" if count == 4 else "Partially covered", "criteria": item})
    return {
        "module": "effectiveness", "run_id": "re", "run_status": "completed", "mode": mode,
        "paper_sha256": "paper",
        "result": {"ok": True, "status": "completed"},
        "plan": {"structured_plan": {"main_experiments": plans, "auxiliary_experiments": [], "ablation_experiments": []}},
        "assessment": {"assessments": assessments},
        "author_experiments": {"experiments": [{"experiment_id": "A001", "name": "author",
                                                "evidence": {"claim": [{"paragraph_id": "P001",
                                                                        "quote": "Evidence sentence."}]}}]},
        "paper_source": {"paragraphs": [{"paragraph_id": "P001", "text": "Evidence sentence. More."}]},
    }


TARGET_PROBLEM = "Our target problem statement about a new constraint."
TARGET_SOLUTION = "Our target method uses a different core mechanism."
REF_PROBLEM = "Existing problem statement about the same task."
REF_SOLUTION = "Existing method uses a standard core mechanism."
EDGE_QUOTE = "The existing paper connects the problem to the standard method."


def novelty(*, p=0, m=100, r=75, relation="existing_relation", completeness="complete",
            candidates=True, ids=None, target_quote=TARGET_PROBLEM, reference_quote=REF_PROBLEM):
    contributions = [{
        "contribution_id": "primary", "contribution_scope": "primary",
        "problem": {"label": "target problem", "definition": TARGET_PROBLEM,
                    "evidence": [{"paper_id": "targetp", "quote": target_quote}]},
        "solution": {"label": "target solution", "definition": TARGET_SOLUTION,
                     "evidence": [{"paper_id": "targetp", "quote": TARGET_SOLUTION}]},
        "relation_type": "mitigates",
    }]
    result = {
        "input_extraction": {"contributions": contributions},
        "problem_candidates": ([{"leaf_id": "leaf_ref", "label": "ref problem", "definition": REF_PROBLEM,
                                 "evidence": [{"paper_id": "refp", "quote": REF_PROBLEM}]}] if candidates else []),
        "solution_candidates": ([{"leaf_id": "leaf_sol", "label": "ref solution", "definition": REF_SOLUTION,
                                  "evidence": [{"paper_id": "refp", "quote": REF_SOLUTION}]}] if candidates else []),
        "candidate_edges": ([{"edge_id": "edge_1", "paper_id": "refp", "contribution_id": "primary",
                              "problem_leaf_id": "leaf_ref", "solution_leaf_id": "leaf_sol",
                              "relation_type": "solves",
                              "evidence": [{"paper_id": "refp", "contribution_id": "primary",
                                            "quote": EDGE_QUOTE}]}] if candidates else []),
        "decision": {
            "verdict": "novel",
            "novelty_assessment": {"novelty_status": "novel", "novelty_type": "new_contribution",
                                   "evidence_completeness": completeness},
            "problem_match": {"leaf_id": "leaf_ref", "verdict": "matched"},
            "solution_match": {"leaf_id": "leaf_sol", "verdict": "matched"},
            "relationship_match": {"verdict": relation, "edge_id": "edge_1" if candidates else None,
                                   "essential_differences": [], "shared_core_aspects": []},
        },
    }
    return {"module": "novelty", "run_id": "rn", "run_status": "completed",
            "evaluation_status": "completed", "paper_sha256": "paper",
            "summary": {"interrupted": False}, "space_identity": {"sha256": "space"},
            "result": result}


class Judge:
    def __init__(self, output, repaired=None):
        self.output = output
        self.repaired = repaired
        self.calls = 0
        self.repairs = 0

    def judge(self, payload):
        self.calls += 1
        return self.output

    def repair(self, payload, previous, error):
        self.repairs += 1
        return self.repaired


def judge_output(p=0, m=100, r=75, comparison="leaf_ref", reference_quote=REF_PROBLEM,
                 target_quote=TARGET_PROBLEM, include_evidence=True):
    item = {
        "comparison_ids": [comparison],
        "shared_content": "shared",
        "essential_differences": "different",
        "target_evidence_ids": ["T1" if target_quote == TARGET_PROBLEM else "T_invalid"] if include_evidence else [],
        "reference_evidence_ids": ["R1" if reference_quote == REF_PROBLEM else "R_invalid"] if include_evidence else [],
        "justification": "supported",
        "next_tier_reason": "not supported",
    }
    return {"P": {**item, "score": p}, "M": {**item, "score": m}, "R": {**item, "score": r, "implemented_and_validated": True},
            "overall_note": "test"}


def test_fidelity_mean_min_blend():
    result = score_fidelity(fidelity())
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(70.0)
    assert result["display"] == 70.0


@pytest.mark.parametrize(("values", "expected"), [([0.65], 65.0), ([1.0, 1.0], 100.0), ([1.0, 0.0], 25.0)])
def test_fidelity_mean_min_boundary_cases(values, expected):
    result = score_fidelity(fidelity(blocks=[block(f"B{i}", value) for i, value in enumerate(values)]))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(expected)


def test_fidelity_blend_audit_lists_all_minimum_blocks_in_authoritative_order():
    blocks = [block("B1", 1.0), block("B2", 0.25), block("B3", 0.25)]
    result = score_fidelity(fidelity(blocks=blocks, full_blocks=[blocks[2], blocks[0], blocks[1]]))
    assert result["score"] == pytest.approx(37.5)
    assert result["coverage"]["aggregation"] == "block_mean_min_blend_with_critical_missing_penalty"
    assert result["coverage"]["block_mean_score"] == pytest.approx(50.0)
    assert result["coverage"]["block_min_score"] == pytest.approx(25.0)
    assert result["coverage"]["min_block_ids"] == ["B3", "B2"]


@pytest.mark.parametrize("duplicate_count", [1, 4])
def test_effectiveness_deduplicates_after_assessment_id_validation(duplicate_count):
    binding = effectiveness((4, 2, duplicate_count))
    plan = binding["plan"]["structured_plan"]
    duplicate = plan["main_experiments"].pop()
    duplicate["name"] = "  REQUIREMENT   1  "
    plan["ablation_experiments"].append(duplicate)
    result = score_effectiveness(binding, {"G003": {"decision": "excluded"}})

    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(75.0)
    assert [item["requirement_id"] for item in result["requirements"]] == ["G001", "G002"]
    assert result["coverage"]["raw_requirement_total"] == 3
    assert result["coverage"]["requirement_total"] == result["coverage"]["applicable_total"] == 2
    assert result["coverage"]["deduplicated_count"] == 1
    assert result["deduplicated_requirements"] == [{
        "dropped_id": "G003", "kept_id": "G001", "name": duplicate["name"],
        "category": "Ablation experiment", "same_criteria": duplicate_count == 4,
    }]
    assert any("G003 has a human applicability ruling" in warning for warning in result["warnings"])
    assert any("differ in aligned judgments" in warning for warning in result["warnings"]) == (duplicate_count != 4)

    binding["assessment"]["assessments"][-1]["system_experiment_id"] = "G999"
    invalid = score_effectiveness(binding)
    assert invalid["status"] == "failed"
    assert any("Judgments outside the system evaluation plan" in reason for reason in invalid["reasons"])


def test_fidelity_detail_counts_do_not_change_block_weight():
    blocks = [block("B1", .8, function_count=10, details=[{}] * 10),
              block("B2", .6, function_count=1, details=[]),
              block("B3", 1.0, function_count=5, details=[{}] * 5)]
    assert score_fidelity(fidelity(blocks=blocks))["score"] == pytest.approx(70.0)


def test_fidelity_missing_value_or_review_does_not_publish_formal():
    missing = score_fidelity(fidelity(blocks=[block("B1", .8), block("B2", None)]))
    assert missing["status"] == "unscorable"
    assert missing["score"] is None and missing["candidate_score"] is None
    assert missing["coverage"]["block_with_value"] == 1

    review = score_fidelity(fidelity(blocks=[block("B1", .8, review_required=True),
                                             block("B2", .6), block("B3", 1.0)]))
    assert review["status"] == "provisional"
    assert review["score"] is None
    assert review["candidate_score"] == pytest.approx(70.0)

    incomplete = score_fidelity(fidelity(run_complete=False))
    assert incomplete["status"] == "provisional" and incomplete["score"] is None


def test_harmonic_mean_penalizes_bottleneck_and_custom_weights():
    scores = {
        "fidelity": {"status": "scored", "score": 100.0, "candidate_score": 100.0},
        "effectiveness": {"status": "scored", "score": 10.0, "candidate_score": 10.0},
        "novelty": {"status": "scored", "score": 70.0, "candidate_score": 70.0},
    }
    equal_total = score_total(scores, validate_weights(None))
    assert equal_total["aggregation"] == "fidelity_gated_weighted_harmonic_mean"
    assert equal_total["score"] == pytest.approx(3.0 / (1.0 / 100.0 + 1.0 / 10.0 + 1.0 / 70.0))
    assert equal_total["score"] < 25.0

    custom = validate_weights({"fidelity": 0.2, "effectiveness": 0.5, "novelty": 0.3})
    custom_total = score_total(scores, custom)
    assert custom_total["score"] == pytest.approx(1.0 / (0.2 / 100.0 + 0.5 / 10.0 + 0.3 / 70.0))
    assert custom_total["score"] < equal_total["score"]


def test_confirmed_conflict_is_retained_not_zeroed():
    conflicted = block("B1", .2, level="white", conflicts=[{"source": "x", "reason": "paper-code inconsistency"}])
    result = score_fidelity(fidelity(blocks=[conflicted, block("B2", 1.0)], mappings=False))
    assert result["blocks"][0]["adjusted_score"] == pytest.approx(.2)
    assert result["candidate_score"] == pytest.approx(40.0)
    assert result["coverage"]["conflict_block_ids"] == ["B1"]
    assert any("confirmed conflicts" in warning for warning in result["warnings"])


def test_effectiveness_four_three_two_is_75_and_coverage_one_third():
    result = score_effectiveness(effectiveness((4, 3, 2)))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(75.0)
    assert result["coverage"]["full_coverage_percent"] == pytest.approx(100 / 3)
    assert result["coverage"]["fully_covered"] == 1


def test_effectiveness_false_is_zero_and_missing_is_unknown():
    result = score_effectiveness(effectiveness((4, 3, 2)))
    assert result["requirements"][2]["criteria"]["procedure"]["aligned"] is False
    assert result["requirements"][2]["score"] == 50.0

    unknown = score_effectiveness(effectiveness((4,), missing_bool=True))
    assert unknown["status"] == "unscorable"
    assert unknown["score"] is None and unknown["candidate_score"] is None


def test_effectiveness_exclusions_are_traceable_and_all_excluded_is_unscorable():
    record = {"decision": "excluded", "reason": "baseline not applicable", "evidence": "review note",
              "reviewer": "reviewer-a", "created": "2026-01-01T00:00:00Z"}
    result = score_effectiveness(effectiveness((4, 3, 2)), {"G002": record, "G003": record})
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(100.0)
    assert result["coverage"]["excluded"] == 2
    assert len(result["applicability"]) == 2

    all_excluded = score_effectiveness(effectiveness((4,)), {"G001": record})
    assert all_excluded["status"] == "unscorable"
    assert all_excluded["score"] is None and all_excluded["candidate_score"] is None


def test_effectiveness_evidence_gap_is_provisional():
    result = score_effectiveness(effectiveness((4,), evidence=False))
    assert result["status"] == "provisional"
    assert result["candidate_score"] == pytest.approx(100.0)
    assert result["score"] is None


def test_novelty_weighted_scale_is_72_5():
    result = score_novelty(novelty(), Judge(judge_output()))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)
    assert [result["dimensions"][code]["weighted_contribution"] for code in "PMR"] == [0.0, 50.0, 22.5]


@pytest.mark.parametrize("bad", [
    {"P": {"score": 30}, "M": {"score": 100}, "R": {"score": 75}},
    judge_output(comparison="fabricated_id"),
    judge_output(reference_quote="not in the provided material"),
    judge_output(include_evidence=False),
])
def test_novelty_invalid_format_evidence_or_ids_does_not_publish(bad):
    result = score_novelty(novelty(), Judge(bad))
    assert result["status"] == "failed"
    assert result["score"] is None and result["candidate_score"] is None


def test_novelty_one_repair_then_failure():
    judge = Judge({"P": {"score": 30}}, repaired=judge_output())
    result = score_novelty(novelty(), judge)
    assert judge.repairs == 1 and result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)

    judge = Judge({"P": {"score": 30}}, repaired={"P": {"score": 30}})
    result = score_novelty(novelty(), judge)
    assert result["status"] == "failed" and judge.repairs == 1


def test_novelty_unresolved_relation_without_edges_locks_only_r():
    binding = set_relation(novelty(), "undetermined", None)
    binding["result"]["candidate_edges"][0]["evidence"] = []
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["dimensions"]["R"]["score"] is None
    assert result["score"] is None and result["candidate_score"] is None
    assert result["proxy"]["score"] == pytest.approx(50 / .7)
    assert result["proxy"]["coverage"] == pytest.approx(.7)
    assert result["proxy"]["formal"] is False


def test_novelty_no_historical_anchor_is_not_100():
    result = score_novelty(novelty(candidates=False), Judge(judge_output(comparison="leaf_ref")))
    assert result["status"] == "unscorable"
    assert result["score"] is None


def test_novelty_source_duplicate_yields_zero_without_model():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "duplicate"
    binding["result"]["decision"]["novelty_assessment"]["novelty_status"] = "not_novel"
    binding["result"]["decision"]["novelty_assessment"]["novelty_type"] = "existing_historical_contribution"
    binding["result"]["decision"]["relationship_match"]["verdict"] = "same_historical_contribution"
    judge = Judge(judge_output())
    result = score_novelty(binding, judge)
    assert result["status"] == "scored"
    assert result["score"] == 0
    assert judge.calls == 0


def test_aggregate_default_total_and_rounding():
    scores = {
        "fidelity": {"status": "scored", "score": 80.0, "display": 80.0, "candidate_score": 80.0},
        "effectiveness": {"status": "scored", "score": 75.0, "display": 75.0, "candidate_score": 75.0},
        "novelty": {"status": "scored", "score": 72.5, "display": 72.5, "candidate_score": 72.5},
    }
    total = score_total(scores, validate_weights(None))
    assert total["score"] == pytest.approx(3.0 / (1.0 / 80.0 + 1.0 / 75.0 + 1.0 / (72.5 * .8 ** .5)))
    assert total["display"] == 72.7


def test_aggregate_missing_module_has_no_formal_total_but_keeps_parts():
    scores = {
        "fidelity": {"status": "scored", "score": 80.0, "display": 80.0, "candidate_score": 80.0},
        "effectiveness": {"status": "provisional", "score": None, "candidate_score": 75.0,
                          "candidate_display": 75.0, "reasons": ["evidence"]},
        "novelty": {"status": "scored", "score": 72.5, "display": 72.5, "candidate_score": 72.5},
    }
    total = score_total(scores, validate_weights(None))
    assert total["status"] == "unscorable"
    assert total["score"] is None
    assert total["candidate_score"] == pytest.approx(3.0 / (1.0 / 80.0 + 1.0 / 75.0 + 1.0 / (72.5 * .8 ** .5)))
    assert total["components"]["effectiveness"]["candidate_score"] == 75.0


def test_invalid_weights_raise_without_normalizing():
    with pytest.raises(ValueError):
        validate_weights({"fidelity": 0.5, "effectiveness": 0.5, "novelty": 0})
    with pytest.raises(ValueError):
        validate_weights({"fidelity": 0.2, "effectiveness": 0.2, "novelty": 0.2})
    with pytest.raises(ValueError):
        validate_weights({"fidelity": 1, "effectiveness": 0, "novelty": 0})


def test_identity_mismatch_blocks_formal_scores_and_total():
    from research_eva.scoring.service import _apply_identity
    scores = {
        "fidelity": {"status": "scored", "score": 80.0, "display": 80.0, "candidate_score": 80.0},
        "effectiveness": {"status": "scored", "score": 75.0, "display": 75.0, "candidate_score": 75.0},
        "novelty": {"status": "scored", "score": 72.5, "display": 72.5, "candidate_score": 72.5},
    }
    binding = {"identity_consistent": False, "identity_errors": ["novelty paper hash mismatch"]}
    _apply_identity(scores, binding)
    assert scores["novelty"]["status"] == "provisional" and scores["novelty"]["score"] is None
    assert scores["novelty"]["candidate_score"] == 72.5
    # Modules whose own paper identity is verified stay usable for display.
    assert scores["fidelity"]["score"] == 80.0 and scores["effectiveness"]["score"] == 75.0
    total = score_total(scores, validate_weights(None))
    assert total["score"] is None
    assert total["status"] == "unscorable"


def test_deterministic_scores_reproducible():
    first = score_fidelity(fidelity())
    second = score_fidelity(fidelity())
    assert first["score"] == second["score"]
    assert score_effectiveness(effectiveness((4, 3, 2)))["score"] == 75.0
    assert score_total({"fidelity": {"status": "scored", "score": 80, "candidate_score": 80},
                        "effectiveness": {"status": "scored", "score": 75, "candidate_score": 75},
                        "novelty": {"status": "scored", "score": 72.5, "candidate_score": 72.5}},
                       validate_weights(None))["display"] == 72.7


def test_append_only_records_and_original_hash_unchanged(tmp_path, monkeypatch):
    from research_eva import storage as s
    from research_eva.scoring import store
    monkeypatch.setattr(s, "DATA", tmp_path)
    s.init()
    store.init()
    original = tmp_path / "original.json"
    original.write_text('{"score": 1}', encoding="utf-8")
    before = original.read_bytes()
    first = store.create("t", {"weights": validate_weights(None)}, source_fingerprint="f",
                         rule_version="composite-scoring-1.0.0")
    second = store.create("t", {"weights": validate_weights(None)}, source_fingerprint="f",
                          rule_version="composite-scoring-1.0.0")
    assert first["id"] != second["id"]
    assert len(store.list_for_task("t")) == 2
    assert original.read_bytes() == before


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_manifest(output):
    import hashlib
    files = {}
    for name in ("system_fidelity.json", "system_fidelity.md"):
        raw = (output / name).read_bytes()
        files[name] = {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}
    _write_json(output / "result_manifest.json", {"schema_version": 1, "files": files})


def test_end_to_end_binding_and_total_from_archived_runs(tmp_path, monkeypatch):
    import hashlib
    from research_eva import storage as s, runs as r
    from research_eva.scoring import store
    from research_eva.scoring.sources import bind
    from research_eva.scoring.service import compute

    monkeypatch.setattr(s, "DATA", tmp_path)
    s.init()
    store.init()
    task_id = "task1"
    paper = b"%PDF-1.4 synthetic paper"
    paper_sha = hashlib.sha256(paper).hexdigest()
    (tmp_path / "tasks" / task_id / "materials" / "paper").mkdir(parents=True)
    (tmp_path / "tasks" / task_id / "materials" / "paper" / "paper.pdf").write_bytes(paper)
    with s.connect() as db:
        db.execute("INSERT INTO tasks(id,name,status,created,updated,inputs,config) VALUES(?,?,?,?,?,?,?)",
                   (task_id, "t", "completed", s.now(), s.now(), json.dumps({"paper": "paper/paper.pdf"}), "{}"))
    run_ids = {"fidelity": "rf", "effectiveness": "re", "novelty": "rn"}
    with s.connect() as db:
        for module, rid in run_ids.items():
            db.execute("INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,build_status,evaluation_status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (rid, task_id, module, "paper" if module == "effectiveness" else "presence" if module == "fidelity" else "reuse",
                        "completed", s.now(), s.now(), "{}",
                        "completed" if module == "novelty" else "not_run",
                        "completed" if module == "novelty" else "not_run"))

    fout = tmp_path / "tasks" / task_id / "runs" / "rf" / "output"
    fout.mkdir(parents=True)
    raw = {
        "blocks": [{"block_id": "B1", "name": "B1"}, {"block_id": "B2", "name": "B2"},
                   {"block_id": "B3", "name": "B3"}],
        "run_metadata": {"fidelity_scoring": {"policy_version": V5,
                                              "blocks": [block("B1", .8), block("B2", .6), block("B3", 1.0)]},
                         "execution_summary": {"run_complete": True, "validity_status": "valid",
                                               "required_tasks": 3, "completed_tasks": 3},
                         "input_manifest": {"paper_raw_sha256": paper_sha, "paper_extracted_sha256": "x"}},
        "block_mappings": [{"block_id": "B1"}, {"block_id": "B2"}, {"block_id": "B3"}],
    }
    (fout / "system_fidelity.json").write_text(json.dumps(raw), encoding="utf-8")
    (fout / "system_fidelity.md").write_text("# fidelity", encoding="utf-8")
    _write_manifest(fout)

    eout = tmp_path / "tasks" / task_id / "runs" / "re" / "output"
    eout.mkdir(parents=True)
    _write_json(eout / "result.json", {"ok": True, "status": "completed"})
    _write_json(eout / "plan.json", effectiveness()["plan"])
    _write_json(eout / "author_experiments.json", effectiveness()["author_experiments"])
    _write_json(eout / "assessment.json", effectiveness()["assessment"])
    e_source = effectiveness()["paper_source"]
    e_source["pdf_sha256"] = paper_sha
    _write_json(eout / "paper_source.json", e_source)

    nout = tmp_path / "tasks" / task_id / "runs" / "rn" / "output"
    evaluation = nout / "evaluation"
    evaluation.mkdir(parents=True)
    novelty_case = novelty()
    novelty_case["result"]["input_source"] = {"sha256": paper_sha}
    result_path = evaluation / "result.json"
    _write_json(result_path, novelty_case["result"])
    _write_json(evaluation / "report.json", {"ok": True})
    _write_json(evaluation / "summary.json", {"interrupted": False, "cases": [{
        "idea_id": "target", "result_file": str(result_path),
        "report_json": str(evaluation / "report.json")}]})
    _write_json(nout / "space_identity.json", {"sha256": "space"})

    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    config = {"source_runs": run_ids, "weights": None, "novelty": {}}
    binding = bind(task_id, run_ids)
    assert binding["identity_consistent"], binding["identity_errors"]
    result = compute(task_id, config, judge=Judge(judge_output()))
    assert result["rule_version"] == "composite-scoring-1.6.0"
    assert result["fidelity"]["score"] == pytest.approx(70.0)
    assert result["effectiveness"]["score"] == pytest.approx(75.0)
    assert result["novelty"]["score"] == pytest.approx(72.5)
    assert result["total"]["score"] == pytest.approx(3.0 / (1.0 / 70.0 + 1.0 / 75.0 + 1.0 / (72.5 * .7 ** .5)))
    assert result["total"]["display"] == 68.0
    from research_eva.scoring.report import render_markdown
    markdown = render_markdown({**result, "score_id": "s"})
    assert "Formal total: 68.0" in markdown
    assert "0.5 × mean + 0.5 × minimum" in markdown
    assert "weakest block IDs: B2" in markdown
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after

    # A novelty result for a different paper must not be stitched into the total.
    novelty_case["result"]["input_source"] = {"sha256": "different-paper"}
    _write_json(result_path, novelty_case["result"])
    mismatched = bind(task_id, run_ids)
    assert not mismatched["identity_consistent"]
    assert any(error.startswith("novelty ") for error in mismatched["identity_errors"])
    blocked = compute(task_id, config, judge=Judge(judge_output()))
    assert blocked["novelty"]["status"] == "provisional"
    assert blocked["novelty"]["score"] is None
    assert blocked["total"]["status"] == "unscorable" and blocked["total"]["score"] is None


def test_reusable_record_requires_same_input_and_config(tmp_path, monkeypatch):
    from research_eva import storage as s
    from research_eva.scoring import store
    monkeypatch.setattr(s, "DATA", tmp_path)
    s.init(); store.init()
    payload = {"config_signature": "sig", "applicability_snapshot": {"records": []},
               "model_binding": {"model": "m", "base_url": "http://local", "credential_id": ""}}
    first = store.create("t", payload, source_fingerprint="fp",
                         rule_version="composite-scoring-1.1.0")
    store.update(first["id"], status="completed", result=json.dumps({"total": {"status": "scored"}}))
    assert store.latest_reusable("t", source_fingerprint="fp", config_signature="sig",
                                 rule_version="composite-scoring-1.1.0")["id"] == first["id"]
    assert store.latest_reusable("t", source_fingerprint="other", config_signature="sig",
                                 rule_version="composite-scoring-1.1.0") is None
    assert store.latest_reusable("t", source_fingerprint="fp", config_signature="other",
                                 rule_version="composite-scoring-1.1.0") is None
    again = store.create("t", payload, source_fingerprint="fp",
                         rule_version="composite-scoring-1.1.0")
    assert again["id"] != first["id"]


import json

import pytest

from research_eva.scoring.effectiveness import score_effectiveness
from research_eva.scoring.fidelity import score_fidelity
from research_eva.scoring.novelty import score_novelty


def set_relation(binding, verdict, edge_id, **extra):
    binding["result"]["decision"]["relationship_match"] = {
        "verdict": verdict, "edge_id": edge_id, "reason": "test relation", **extra,
    }
    return binding


def zero_output():
    return judge_output(p=0, m=0, r=0)


# ---------------------------------------------------------------- novelty 1/3

def test_novel_combination_without_edge_can_be_formal():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "novel"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "relational_novelty",
        "novelty_type": "new_combination_of_historical_components",
        "novelty_location": "relation_variation",
        "evidence_completeness": "complete",
        "legacy_verdict": "novel_combination",
    })
    set_relation(binding, "novel_combination", None,
                 shared_core_aspects=["independent problem and solution leaves"],
                 essential_differences=["no archived edge connects the selected pair"])
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)
    assert result["attribution"]["relation_state"] == "novel_combination"
    assert result["dimensions"]["R"]["score"] == 75


def test_novel_combination_without_neighbour_material_is_unscorable():
    binding = novelty()
    binding["result"]["problem_candidates"] = []
    binding["result"]["solution_candidates"] = []
    set_relation(binding, "novel_combination", None,
                 shared_core_aspects=["none"], essential_differences=["none"])
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["score"] is None and result["candidate_score"] is None
    assert result["attribution"]["relation_state"] == "missing_neighbors"


@pytest.mark.parametrize("edge_id,state", [(None, "historical_missing_edge"),
                                           ("edge_unknown", "edge_id_unknown")])
def test_historical_relation_needs_resolvable_edge(edge_id, state):
    binding = set_relation(novelty(), "existing_relation", edge_id)
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["score"] is None
    assert result["attribution"]["relation_state"] == state


def test_novel_combination_with_edge_is_unresolved():
    binding = set_relation(novelty(), "novel_combination", "edge_1")
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "invalid_edge_for_new_combination"


def test_novel_combination_still_requires_model_judgement():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "novel"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "relational_novelty",
        "novelty_type": "new_combination_of_historical_components",
        "evidence_completeness": "complete",
    })
    set_relation(binding, "novel_combination", None,
                 shared_core_aspects=["independent leaves"], essential_differences=["no edge"])
    result = score_novelty(binding, None)
    assert result["status"] == "failed"
    assert result["score"] is None


def test_relation_undetermined_with_edges_keeps_unknown_r_when_judge_cannot_decide():
    binding = set_relation(novelty(), "insufficient_evidence", None)
    result = score_novelty(binding, Judge(judge_output(r=None)))
    assert result["status"] == "unscorable"
    assert result["dimensions"]["R"]["score"] is None
    assert result["score"] is None and result["candidate_score"] is None
    assert result["proxy"]["missing_dimensions"] == ["R"]


@pytest.mark.parametrize("wrapped", [True, False])
def test_frozen_single_side_edges_are_bounded_deduplicated_and_citable(tmp_path, wrapped):
    binding = set_relation(novelty(), "insufficient_evidence", None)
    binding["result"]["decision"]["solution_match"] = {"verdict": "unmatched"}
    original = binding["result"]["candidate_edges"][0]
    extra = {**original, "edge_id": "edge_2", "solution_leaf_id": "solution_other"}
    frozen = [original, extra, extra, {**extra, "edge_id": "empty", "evidence": []}]
    frozen.extend({**extra, "edge_id": f"edge_{i}"} for i in range(3, 9))
    snapshot = tmp_path / "space_snapshot"
    snapshot.mkdir()
    (snapshot / "contribution_edges.json").write_text(
        json.dumps({"edges": frozen} if wrapped else frozen), encoding="utf-8")
    other = {"node_id": "solution_other", "tree": "solution", "node_kind": "paper_leaf",
             "label": "Other historical solution", "evidence": [{"quote": REF_SOLUTION}]}
    (snapshot / "solution_taxonomy.json").write_text(json.dumps({"nodes": [other]}), encoding="utf-8")
    binding["output"] = str(tmp_path)

    payload, context = build_payload(binding)
    anchors = payload["relation_anchors"]
    assert anchors["relation_mode"] == "single_side_anchor"
    assert anchors["problem_side_edge_ids"] == [f"edge_{i}" for i in range(1, 7)]
    assert anchors["solution_side_edge_ids"] == []
    assert context["known"]["solution_other"]["tree"] == "solution"
    assert [edge["edge_id"] for edge in binding["result"]["candidate_edges"]] == ["edge_1"]

    output = judge_output(r=100)
    edge = next(edge for edge in payload["candidate_edges"] if edge["edge_id"] == "edge_2")
    output["R"].update(comparison_ids=["edge_2"], reference_evidence_ids=edge["evidence_ids"])
    result = score_novelty(binding, Judge(output))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)
    assert result["dimensions"]["R"]["score"] == 75
    assert result["dimensions"]["R"]["capped_from"] == 100
    assert result["structured_response"]["R"]["score"] == 100
    assert "capped at 75" in result["warnings"][0]
    unvalidated = {**output, "R": {**output["R"], "implemented_and_validated": False}}
    capped = score_novelty(binding, Judge(unvalidated))["dimensions"]["R"]
    assert capped["score"] == 50 and capped["capped_from"] == 100
    assert "proxy" not in result

    set_relation(binding, "novel_combination", None)
    binding["result"]["decision"]["solution_match"] = {"verdict": "similar", "leaf_id": "leaf_sol"}
    result = score_novelty(binding, Judge(output))
    assert result["attribution"]["relation_anchors"]["relation_mode"] == "novel_combination"
    assert result["dimensions"]["R"]["score"] == 100


def test_double_unmatched_uses_first_six_usable_neighbor_edges():
    binding = set_relation(novelty(), "insufficient_evidence", None)
    binding["result"]["decision"].update(
        problem_match={"verdict": "unmatched"}, solution_match={"verdict": "unmatched"})
    original = binding["result"]["candidate_edges"][0]
    binding["result"]["candidate_edges"].extend(
        {**original, "edge_id": f"edge_{i}"} for i in range(2, 9))
    payload, _ = build_payload(binding)
    assert payload["relation_anchors"]["relation_mode"] == "neighbor_upper_bound"
    assert payload["relation_anchors"]["fallback_neighbor_edge_ids"] == [f"edge_{i}" for i in range(1, 7)]
    output = judge_output(r=50)
    output["R"].update(comparison_ids=["edge_1"],
                       reference_evidence_ids=payload["candidate_edges"][0]["evidence_ids"])
    result = score_novelty(binding, Judge(output))
    assert result["status"] == "scored" and result["dimensions"]["R"]["score"] == 50
    output["R"]["reference_evidence_ids"] = ["R999"]
    assert score_novelty(binding, Judge(output, output))["status"] == "failed"


def test_pm_proxy_and_total_are_separate_from_formal_and_candidate_scores():
    binding = set_relation(novelty(), "novel_combination", None)
    novelty_score = score_novelty(binding, Judge(judge_output(p=25, m=50, r=None)))
    assert novelty_score["proxy"]["score"] == pytest.approx(30 / .7)
    assert novelty_score["score"] is novelty_score["candidate_score"] is None
    assert "proxy" not in score_novelty(binding, Judge(judge_output(m=None, r=None)))

    scores = {"fidelity": score_fidelity(fidelity()),
              "effectiveness": score_effectiveness(effectiveness()),
              "novelty": novelty_score}
    weights = validate_weights({"fidelity": .2, "effectiveness": .3, "novelty": .5})
    total = score_total(scores, weights)
    assert total["status"] == "unscorable"
    assert total["score"] is total["candidate_score"] is None
    assert total["proxy"]["formal"] is False
    assert total["proxy"]["score"] == pytest.approx(1.0 / (0.2 / 70.0 + 0.3 / 75.0 + 0.5 / ((30.0 / 0.7) * .7 ** .5)))

    from research_eva.scoring.report import render_markdown
    markdown = render_markdown({**scores, "total": total})
    assert "Composite proxy (informal reference)" in markdown
    assert "Novelty proxy (informal reference)" in markdown

    novelty_score["source"]["paper_sha256"] = "different"
    assert "proxy" not in score_total(scores, weights)
    novelty_score["source"]["paper_sha256"] = "paper"
    scores["effectiveness"]["status"] = "provisional"
    assert "proxy" not in score_total(scores, weights)


# ---------------------------------------------------------------- novelty 3

def test_reproduction_with_local_differences_conflict_blocks_formal():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "duplicate"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "not_novel",
        "novelty_type": "existing_historical_contribution",
        "evidence_completeness": "complete",
    })
    set_relation(binding, "same_historical_contribution", "edge_1",
                 shared_core_aspects=["same problem"], essential_differences=["different dataset"])
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert result["candidate_score"] == pytest.approx(72.5)
    assert any("reproduction" in reason.lower() and "conflict" in reason.lower() for reason in result["reasons"])
    assert result["attribution"]["source_reproduced"] is True
    assert result["attribution"]["deterministic_zero"] is False


def test_source_label_conflict_blocks_formal_score():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "novel"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "not_novel",
        "novelty_type": "new_combination_of_historical_components",
        "evidence_completeness": "complete",
    })
    result = score_novelty(binding, Judge(zero_output()))
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert "label" in ";".join(result["reasons"]).lower() and "conflict" in ";".join(result["reasons"]).lower()


def test_deterministic_zero_requires_target_evidence():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "duplicate"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "not_novel",
        "novelty_type": "existing_historical_contribution",
        "evidence_completeness": "complete",
    })
    for key in ("problem", "solution"):
        binding["result"]["input_extraction"]["contributions"][0][key]["evidence"] = []
    result = score_novelty(binding, Judge(zero_output()))
    assert result["status"] == "failed"
    assert result["score"] is None
    assert result["attribution"]["deterministic_zero"] is False
    assert "evidence" in result["attribution"]["deterministic_zero_reason"].lower()


def test_analogous_non_reproduction_is_not_forced_to_zero():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "related"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "limited_novelty",
        "novelty_type": "analogous_historical_contribution",
        "evidence_completeness": "partial",
    })
    set_relation(binding, "analogous_relation", "edge_1",
                 shared_core_aspects=["same family"], essential_differences=["different mechanism"])
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)


# ---------------------------------------------------------------- fidelity 2

def test_omitting_authoritative_block_cannot_publish_100():
    binding = fidelity(blocks=[block("B1", 1.0)],
                       full_blocks=[{"block_id": "B1"}, {"block_id": "B2"}],
                       mapping_ids=["B1"])
    result = score_fidelity(binding)
    assert result["status"] == "unscorable"
    assert result["score"] is None and result["candidate_score"] is None
    assert result["coverage"]["block_total"] == 2
    assert result["coverage"]["block_with_value"] == 1
    assert result["coverage"]["missing_block_ids"] == ["B2"]


def test_missing_authoritative_block_list_is_unscorable():
    binding = fidelity()
    binding["raw"].pop("blocks")
    result = score_fidelity(binding)
    assert result["status"] == "unscorable"
    assert result["score"] is None
    assert "authoritative complete block list" in ";".join(result["reasons"])


def test_duplicate_authoritative_blocks_fail():
    binding = fidelity(full_blocks=[{"block_id": "B1"}, {"block_id": "B1"}])
    result = score_fidelity(binding)
    assert result["status"] == "failed"
    assert "duplicate" in ";".join(result["reasons"]).lower()


def test_extra_scoring_or_mapping_blocks_fail():
    extra_score = fidelity(blocks=[block("B1", .8), block("B2", .6), block("B3", 1.0)],
                           full_blocks=[{"block_id": "B1"}, {"block_id": "B2"}],
                           mapping_ids=["B1", "B2"])
    assert score_fidelity(extra_score)["status"] == "failed"
    extra_map = fidelity(full_blocks=[{"block_id": "B1"}, {"block_id": "B2"}],
                         mapping_ids=["B1", "B2", "B3"])
    assert score_fidelity(extra_map)["status"] == "failed"


def test_missing_mapping_blocks_formal_but_keeps_candidate():
    binding = fidelity(mapping_ids=["B1"])
    result = score_fidelity(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert result["candidate_score"] == pytest.approx(70.0)
    assert result["coverage"]["missing_mapping_ids"] == ["B2", "B3"]


def test_missing_scoring_block_has_no_candidate_average():
    binding = fidelity(blocks=[block("B1", .8), block("B2", .6)],
                       full_blocks=[{"block_id": "B1"}, {"block_id": "B2"}, {"block_id": "B3"}],
                       mapping_ids=["B1", "B2", "B3"])
    result = score_fidelity(binding)
    assert result["status"] == "unscorable"
    assert result["candidate_score"] is None
    assert result["coverage"]["missing_block_ids"] == ["B3"]


# ---------------------------------------------------------------- effectiveness 4/5

def _applicability_record(decision="excluded"):
    return {"record_id": "rec", "requirement_id": "G001", "decision": decision, "reason": "baseline scope review",
            "evidence": "review note", "reviewer": "reviewer-a", "created": "2026-01-01T00:00:00Z"}


def test_baseline_scope_reason_requires_manual_review():
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u7cfb\u7edf\u5efa\u8bae\u8d85\u51faidea\u652f\u6301\u8303\u56f4，\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u95ee\u9898。"
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert result["candidate_score"] == pytest.approx(75.0)
    assert result["applicability_flags"]
    assert "applicability" in ";".join(result["reasons"]).lower()


def test_ordinary_false_reason_does_not_trigger_applicability():
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u4f5c\u8005\u5b9e\u9a8c\u4e0d\u9002\u7528\u8be5\u8bbe\u7f6e，\u4e14\u672a\u62a5\u544a\u6d88\u878d\u7ed3\u679c。"
    result = score_effectiveness(binding)
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(75.0)
    assert result["applicability_flags"] == []


def test_negated_baseline_issue_is_not_flagged():
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u672a\u53d1\u73b0\u57fa\u51c6\u4e0d\u9002\u7528\u95ee\u9898，\u53ea\u662f\u672a\u62a5\u544a\u6d88\u878d\u7ed3\u679c。"
    result = score_effectiveness(binding)
    assert result["status"] == "scored"
    assert result["applicability_flags"] == []


@pytest.mark.parametrize("decision,expected_status", [("included", "scored"), ("excluded", "unscorable")])
def test_manual_applicability_include_and_exclude(decision, expected_status):
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u7cfb\u7edf\u5efa\u8bae\u8d85\u51faidea\u652f\u6301\u8303\u56f4，\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u95ee\u9898。"
    result = score_effectiveness(binding, {"G001": _applicability_record(decision)})
    assert result["status"] == expected_status
    if decision == "included":
        assert result["score"] == pytest.approx(75.0)
    else:
        assert result["score"] is None and result["candidate_score"] is None
        assert result["coverage"]["applicable_total"] == 0


def test_manual_exclusion_reduces_denominator():
    binding = effectiveness((4, 3))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u7591\u95ee，\u9700\u8981\u4eba\u5de5\u786e\u8ba4。"
    result = score_effectiveness(binding, {"G001": _applicability_record("excluded")})
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(75.0)
    assert result["coverage"]["excluded"] == 1
    assert result["coverage"]["applicable_total"] == 1


def test_plan_side_fabricated_quote_is_provisional():
    binding = effectiveness((4,))
    binding["assessment"]["assessments"][0]["criteria"]["claim"]["generated_evidence"][0]["quote"] = \
        "this text never appears in the plan"
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert result["candidate_score"] == pytest.approx(100.0)
    assert any("plan-side" in issue.lower() for issue in result["requirements"][0]["evidence_issues"])


def test_plan_side_quote_from_other_requirement_is_provisional():
    binding = effectiveness((4, 4))
    binding["assessment"]["assessments"][0]["criteria"]["claim"]["generated_evidence"][0]["experiment_id"] = "G002"
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert any("another requirement" in issue.lower() for issue in result["requirements"][0]["evidence_issues"])


def test_reference_quote_not_from_matched_author_experiment_is_provisional():
    binding = effectiveness((4,))
    binding["author_experiments"]["experiments"][0]["evidence"] = {}
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert any("matched author experiment" in issue.lower() for issue in result["requirements"][0]["evidence_issues"])


def test_whitespace_differences_in_valid_quotes_are_accepted():
    binding = effectiveness((4,))
    binding["assessment"]["assessments"][0]["criteria"]["claim"]["generated_evidence"][0]["quote"] = \
        "  plan \n evidence  "
    binding["assessment"]["assessments"][0]["criteria"]["claim"]["reference_evidence"][0]["quote"] = \
        "Evidence   sentence."
    result = score_effectiveness(binding)
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(100.0)


# ---------------------------------------------------------------- reuse 6

def test_snapshot_changes_input_signature():
    from research_eva.scoring.service import config_signature
    base = {"weights": None, "novelty": {}, "model_binding": {"model": "m", "base_url": "http://x"},
            "applicability_snapshot": {"records": []}}
    changed = {**base, "applicability_snapshot": {"records": [_applicability_record("excluded")]}}
    assert config_signature(base) != config_signature(changed)
    same_content = {**base, "applicability_snapshot": {"records": [], "captured_at": "another-time"}}
    assert config_signature(base) == config_signature(same_content)


def test_compute_uses_frozen_snapshot_not_latest_review(monkeypatch):
    from research_eva.scoring import service
    binding = {
        "identity_consistent": True, "identity_errors": [], "source_fingerprint": "fp",
        "task_paper": "paper/paper.pdf", "task_paper_sha256": "paper",
        "modules": {"fidelity": {**fidelity(), "mode": "presence", "files": {}},
                    "effectiveness": {**effectiveness((4, 3)), "files": {}},
                    "novelty": {**novelty(), "mode": "reuse", "files": {}}},
    }
    monkeypatch.setattr(service, "bind", lambda task_id, runs: binding)
    monkeypatch.setattr(service.store, "latest_applicability",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("runtime re-read")))
    config = {
        "source_runs": {"fidelity": "rf", "effectiveness": "re", "novelty": "rn"},
        "weights": None, "novelty": {}, "model_binding": {"model": "m", "base_url": "http://x"},
        "applicability_snapshot": {"records": [_applicability_record("excluded")]},
    }
    result = service.compute("t", config, judge=Judge(judge_output()))
    assert result["effectiveness"]["coverage"]["excluded"] == 1
    assert result["effectiveness"]["score"] == pytest.approx(75.0)
    assert result["effectiveness"]["applicability"][0]["requirement_id"] == "G001"


def test_historical_record_without_snapshot_is_not_reusable(tmp_path, monkeypatch):
    from research_eva import storage as s
    from research_eva.scoring import store
    monkeypatch.setattr(s, "DATA", tmp_path)
    s.init(); store.init()
    old = store.create("t", {"config_signature": "sig"}, source_fingerprint="fp",
                       rule_version="composite-scoring-1.1.0")
    store.update(old["id"], status="completed", result=json.dumps({"total": {}}))
    assert store.latest_reusable("t", source_fingerprint="fp", config_signature="sig",
                                 rule_version="composite-scoring-1.1.0") is None


import json

import pytest

from research_eva.scoring.aggregate import score_total, validate_weights
from research_eva.scoring.effectiveness import score_effectiveness
from research_eva.scoring.novelty import score_novelty


def _authorless(binding):
    for assessment in binding["assessment"]["assessments"]:
        assessment["author_experiment_ids"] = []
    return binding


# ---------------------------------------------------------- issue 1: explicit zero

def test_all_false_without_author_experiment_is_formal_zero():
    binding = _authorless(effectiveness((0,)))
    result = score_effectiveness(binding)
    assert result["status"] == "scored"
    assert result["score"] == 0.0
    assert result["requirements"][0]["score"] == 0.0
    assert result["requirements"][0]["evidence_issues"] == []


def test_full_and_zero_requirement_average_to_50():
    binding = effectiveness((4, 0))
    binding["assessment"]["assessments"][1]["author_experiment_ids"] = []
    result = score_effectiveness(binding)
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(50.0)
    assert result["coverage"]["full_coverage_percent"] == pytest.approx(50.0)
    assert [item["score"] for item in result["requirements"]] == [100.0, 0.0]


def test_true_without_author_experiment_cannot_publish():
    binding = _authorless(effectiveness((4,)))
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert any("Marked aligned but no author experiment matched" in issue for issue in result["requirements"][0]["evidence_issues"])


def test_missing_boolean_is_not_treated_as_zero():
    binding = _authorless(effectiveness((0,)))
    del binding["assessment"]["assessments"][0]["criteria"]["procedure"]["aligned"]
    result = score_effectiveness(binding)
    assert result["status"] == "unscorable"
    assert result["score"] is None and result["candidate_score"] is None


def test_all_false_with_baseline_concern_still_requires_review():
    binding = _authorless(effectiveness((0,)))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u7cfb\u7edf\u5efa\u8bae\u8d85\u51fa\u7814\u7a76\u8303\u56f4，\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u95ee\u9898。"
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert result["candidate_score"] == 0.0


def test_all_false_with_unknown_author_reference_reports_structure_error():
    binding = _authorless(effectiveness((0,)))
    binding["assessment"]["assessments"][0]["author_experiment_ids"] = ["A404"]
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert any("Referenced author experiments not found: A404" in issue for issue in result["requirements"][0]["evidence_issues"])


def test_formal_zero_participates_in_total():
    scores = {
        "fidelity": {"status": "scored", "score": 80.0, "candidate_score": 80.0},
        "effectiveness": {"status": "scored", "score": 0.0, "candidate_score": 0.0},
        "novelty": {"status": "scored", "score": 72.5, "candidate_score": 72.5},
    }
    total = score_total(scores, validate_weights(None))
    assert total["status"] == "scored"
    assert total["score"] == 0.0
    assert total["display"] == 0.0


# ---------------------------------------------------------- issue 2: negation/contrast

NEGATIVE_REASONS = [
    "\u7cfb\u7edf\u5efa\u8bae\u672a\u8d85\u51fa\u7814\u7a76\u8303\u56f4。",
    "\u57fa\u51c6\u5e76\u975e\u4e0d\u9002\u7528。",
    "\u672a\u53d1\u73b0\u57fa\u51c6\u9002\u7528\u6027\u95ee\u9898。",
    "\u4f5c\u8005\u5b9e\u9a8c\u4e0d\u9002\u7528\u4e8e\u8be5\u4e3b\u5f20。",
    "\u4f5c\u8005\u6ca1\u6709\u8fdb\u884c\u8be5\u5b9e\u9a8c，\u4e5f\u672a\u62a5\u544a\u6d88\u878d\u7ed3\u679c。",
]
POSITIVE_REASONS = [
    "\u7cfb\u7edf\u5efa\u8bae\u8d85\u51fa\u7814\u7a76\u8303\u56f4，\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u95ee\u9898。",
    "\u57fa\u51c6\u4e0d\u9002\u7528，\u9700\u8981\u4eba\u5de5\u786e\u8ba4。",
    "\u5c1a\u4e0d\u80fd\u786e\u8ba4\u57fa\u51c6\u9002\u7528，\u9700\u8981\u590d\u6838。",
]


@pytest.mark.parametrize("reason", NEGATIVE_REASONS)
def test_negative_or_ordinary_reason_does_not_trigger_review(reason):
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = reason
    result = score_effectiveness(binding)
    assert result["status"] == "scored"
    assert result["applicability_flags"] == []


@pytest.mark.parametrize("reason", POSITIVE_REASONS)
def test_positive_or_uncertain_reason_triggers_review(reason):
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = reason
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["score"] is None
    assert result["applicability_flags"]


def test_contrast_keeps_the_problem_clause():
    binding = effectiveness((3,))
    binding["assessment"]["assessments"][0]["criteria"]["procedure"]["reason"] = \
        "\u4e3b\u5b9e\u9a8c\u672a\u8d85\u51fa\u8303\u56f4，\u4f46\u7cfb\u7edf\u5efa\u8bae\u7684\u9644\u52a0\u5b9e\u9a8c\u8d85\u51fa\u7814\u7a76\u8303\u56f4。"
    result = score_effectiveness(binding)
    assert result["status"] == "provisional"
    assert result["applicability_flags"]
    text = "；".join(flag["text"] for flag in result["applicability_flags"])
    assert "\u9644\u52a0\u5b9e\u9a8c" in text
    assert "\u4e3b\u5b9e\u9a8c\u672a\u8d85\u51fa\u8303\u56f4" not in text


# ---------------------------------------------------------- issue 3: typed edge index

def test_node_id_is_rejected_as_historical_edge():
    binding = set_relation(novelty(), "existing_relation", "leaf_ref")
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "edge_id_type_mismatch"
    assert result["score"] is None and result["candidate_score"] is None


def test_paper_id_is_rejected_as_historical_edge():
    binding = set_relation(novelty(), "existing_relation", "refp")
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "edge_id_type_mismatch"


def test_unknown_edge_id_is_rejected():
    binding = set_relation(novelty(), "existing_relation", "edge_unknown")
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "edge_id_unknown"


def test_conflicting_id_types_are_not_overwritten():
    binding = novelty()
    binding["result"]["candidate_edges"][0]["edge_id"] = "leaf_ref"
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert "ID conflicts or duplicates" in ";".join(result["reasons"])


def test_edge_endpoint_structure_is_checked():
    binding = novelty()
    binding["result"]["candidate_edges"][0]["problem_leaf_id"] = "leaf_sol"
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "edge_structure_invalid"


def test_edge_endpoint_resolved_from_space_snapshot(tmp_path):
    binding = novelty()
    sol_node = binding["result"]["solution_candidates"].pop()
    snap = tmp_path / "space_snapshot"
    snap.mkdir()
    (snap / "solution_taxonomy.json").write_text(json.dumps({
        "schema_version": 1,
        "tree": "solution",
        "nodes": [{
            "node_id": sol_node["leaf_id"],
            "tree": "solution",
            "node_kind": "paper_leaf",
            "label": sol_node.get("label", ""),
            "definition": sol_node.get("definition", ""),
            "summary": sol_node.get("summary", ""),
            "parent_id": None,
            "evidence": sol_node["evidence"],
        }],
    }), encoding="utf-8")
    binding["output"] = str(tmp_path)
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "scored"


def test_edge_must_match_selected_node_matches():
    binding = novelty()
    binding["result"]["decision"]["problem_match"]["leaf_id"] = "leaf_sol"
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "edge_selection_mismatch"


def test_relation_assessment_conflict_blocks_formal_score():
    binding = novelty()
    binding["result"]["decision"]["relation_assessment"] = {
        "verdict": "novel_combination", "edge_id": None,
        "shared_core_aspects": ["x"], "essential_differences": ["y"], "reason": "conflict",
    }
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "unscorable"
    assert result["attribution"]["relation_state"] == "relation_assessment_conflict"


def test_legal_historical_edge_still_scores():
    result = score_novelty(novelty(), Judge(judge_output()))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)


def test_legal_new_combination_without_edge_still_scores():
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "novel"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "relational_novelty",
        "novelty_type": "new_combination_of_historical_components",
        "evidence_completeness": "complete",
    })
    set_relation(binding, "novel_combination", None,
                 shared_core_aspects=["independent leaves"], essential_differences=["no edge"])
    result = score_novelty(binding, Judge(judge_output()))
    assert result["status"] == "scored"
    assert result["score"] == pytest.approx(72.5)


# ---------------------------------------------------------- issue 4: frozen model binding

class FakeClient:
    instances = []
    fail = False

    def __init__(self, *, base_url, model, api_key=""):
        self.base_url = base_url
        self.model = model
        self.calls = 0
        FakeClient.instances.append(self)

    def judge(self, payload):
        self.calls += 1
        if FakeClient.fail:
            raise AssertionError("network should not be called")
        return zero_output()

    def repair(self, payload, previous, error):
        self.calls += 1
        return zero_output()


def _role(base_url="http://old/v1", model="old-model", credential_id="cred1",
          source="credential", name="credential display name", key="secret-old"):
    return {
        "role": "novelty_reasoning", "name": "novelty_reasoning", "label": "Reasoning model",
        "kind": "reasoning", "tasks": [], "credential_id": credential_id,
        "credential_name": name, "selection_model": model, "base_url": base_url,
        "safe_base_url": base_url, "base_url_source": "credential", "model": model,
        "model_source": "selection", "api_key_env": "(key held by backend)",
        "api_key_source": "credential", "api_key": key, "api_key_configured": True,
        "source": source, "explicit": True, "missing": [], "configured": True,
    }


def _resolved(role):
    return {"module": "novelty", "mode": "reuse", "input": "paper", "roles": [role],
            "configured": role["configured"], "missing": role["missing"]}


def _allow_client(monkeypatch):
    from research_eva.scoring import service
    FakeClient.instances = []
    FakeClient.fail = False
    monkeypatch.setattr(service, "OpenAICompatJudge", FakeClient)


def test_frozen_binding_unchanged_allows_request(monkeypatch):
    from research_eva.scoring import service
    role = _role()
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(role))
    _allow_client(monkeypatch)
    frozen = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}})
    judge = service.LazyNoveltyJudge({"credential_id": "cred1", "model": "old-model"},
                                     frozen_binding=frozen)
    result = judge.judge({})
    assert result["P"]["score"] == 0
    assert len(FakeClient.instances) == 1


@pytest.mark.parametrize("changed", [
    {"base_url": "http://new/v1"},
    {"model": "new-model"},
    {"credential_id": "cred2"},
])
def test_frozen_binding_change_blocks_before_network(monkeypatch, changed):
    from research_eva.scoring import service
    from research_eva.scoring.llm import ModelConfigChanged
    old = _role()
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(old))
    frozen = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}})
    changed_role = _role(**changed)
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(changed_role))
    _allow_client(monkeypatch)
    FakeClient.fail = True
    judge = service.LazyNoveltyJudge({"credential_id": "cred1", "model": "old-model"},
                                     frozen_binding=frozen)
    with pytest.raises(ModelConfigChanged) as error:
        judge.judge({})
    assert "Model settings changed" in str(error.value)
    assert FakeClient.instances == []


@pytest.mark.parametrize("role", [
    _role(credential_id="", source="missing", base_url="", key=""),
])
def test_missing_or_disabled_credential_stops_before_network(monkeypatch, role):
    from research_eva.scoring import service
    from research_eva.scoring.llm import ModelConfigChanged
    role = {**role, "configured": False, "missing": ["Selected credential is disabled"]}
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(role))
    _allow_client(monkeypatch)
    judge = service.LazyNoveltyJudge({"credential_id": "cred1", "model": "old-model"},
                                     frozen_binding={"model": "old-model", "base_url": "http://old/v1",
                                                     "credential_id": "cred1", "source": "credential",
                                                     "role": "novelty_reasoning"})
    with pytest.raises(ModelConfigChanged):
        judge.judge({})
    assert FakeClient.instances == []


def test_credential_name_change_is_not_a_binding_change(monkeypatch):
    from research_eva.scoring import service
    old = _role()
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(old))
    frozen = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}})
    renamed = _role(name="renamed display")
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(renamed))
    _allow_client(monkeypatch)
    judge = service.LazyNoveltyJudge({"credential_id": "cred1", "model": "old-model"},
                                     frozen_binding=frozen)
    assert judge.judge({})["P"]["score"] == 0
    assert len(FakeClient.instances) == 1


def test_key_rotation_is_allowed_without_leaking_key(monkeypatch):
    from research_eva.scoring import service
    old = _role()
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(old))
    frozen = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}})
    rotated = _role(key="secret-new")
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(rotated))
    _allow_client(monkeypatch)
    judge = service.LazyNoveltyJudge({"credential_id": "cred1", "model": "old-model"},
                                     frozen_binding=frozen)
    assert judge.judge({})["P"]["score"] == 0
    assert "secret" not in json.dumps(judge.model_record, ensure_ascii=False)
    assert len(FakeClient.instances) == 1


def test_repair_reuses_the_same_verified_client(monkeypatch):
    from research_eva.scoring import service
    role = _role()
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(role))
    _allow_client(monkeypatch)
    frozen = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}})
    judge = service.LazyNoveltyJudge({"credential_id": "cred1", "model": "old-model"},
                                     frozen_binding=frozen)
    judge.judge({})
    judge.repair({}, {}, "bad format")
    assert len(FakeClient.instances) == 1
    assert FakeClient.instances[0].calls == 2


def test_cli_override_binding_matches_execution(monkeypatch):
    from research_eva.scoring import service
    override = {"base_url": "http://override/v1", "model": "override-model", "api_key": "secret"}
    frozen = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}}, override=override)
    assert frozen["source"] == "cli_override"
    assert frozen["base_url"] == "http://override/v1"
    _allow_client(monkeypatch)
    judge = service.LazyNoveltyJudge({}, override=override, frozen_binding=frozen)
    assert judge.judge({})["P"]["score"] == 0
    assert judge.model_record["base_url"] == "http://override/v1"


def test_address_change_invalidates_reuse_signature():
    from research_eva.scoring.service import config_signature
    base = {"weights": None, "novelty": {}, "applicability_snapshot": {"records": []}}
    old = {**base, "model_binding": {"model": "m", "base_url": "http://old/v1", "credential_id": "c",
                                     "source": "credential", "role": "novelty_reasoning"}}
    new = {**base, "model_binding": {"model": "m", "base_url": "http://new/v1", "credential_id": "c",
                                     "source": "credential", "role": "novelty_reasoning"}}
    assert config_signature(old) != config_signature(new)


def test_compute_uses_frozen_binding_before_network(monkeypatch):
    from research_eva.scoring import service
    synthetic = {
        "identity_consistent": True, "identity_errors": [], "source_fingerprint": "fp",
        "task_paper": "paper/paper.pdf", "task_paper_sha256": "paper",
        "modules": {"fidelity": {**fidelity(), "mode": "presence", "files": {}},
                    "effectiveness": {**effectiveness((4, 3)), "files": {}},
                    "novelty": {**novelty(), "mode": "reuse", "files": {}}},
    }
    monkeypatch.setattr(service, "bind", lambda task_id, runs: synthetic)
    old = _role()
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(old))
    binding = service.novelty_model_binding("t", {"source_runs": {}, "novelty": {}})
    new = _role(base_url="http://new/v1")
    monkeypatch.setattr(service.model_config, "resolve", lambda *a, **k: _resolved(new))
    _allow_client(monkeypatch)
    FakeClient.fail = True
    config = {
        "source_runs": {"fidelity": "rf", "effectiveness": "re", "novelty": "rn"},
        "weights": None, "novelty": {}, "model_binding": binding,
        "applicability_snapshot": {"records": []},
    }
    result = service.compute("t", config, judge=None)
    assert result["novelty"]["status"] == "failed"
    assert result["novelty"]["model"]["code"] == "model_config_changed"
    assert result["total"]["status"] == "unscorable"
    assert result["total"]["score"] is None
    assert FakeClient.instances == []


def test_deterministic_zero_does_not_resolve_model(monkeypatch):
    from research_eva.scoring import service
    binding = novelty()
    binding["result"]["decision"]["verdict"] = "duplicate"
    binding["result"]["decision"]["novelty_assessment"].update({
        "novelty_status": "not_novel",
        "novelty_type": "existing_historical_contribution",
        "evidence_completeness": "complete",
    })
    binding["result"]["decision"]["relationship_match"]["verdict"] = "same_historical_contribution"
    monkeypatch.setattr(service.model_config, "resolve",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not resolve")))
    judge = service.LazyNoveltyJudge({}, frozen_binding={"model": "different", "base_url": "http://different",
                                                         "credential_id": "x", "source": "credential",
                                                         "role": "novelty_reasoning"})
    result = score_novelty(binding, judge)
    assert result["status"] == "scored"
    assert result["score"] == 0.0
    assert result["model"]["used"] is False


def test_pending_audit_and_id_validation():
    from research_eva.scoring.novelty import build_payload, _validate_output, NoveltyOutputError
    from research_eva.scoring.fidelity import _block_blockers
    b = block('B1', .3, review_required=True, white_fact_gate={'status': 'pending_review', 'confirmed': None, 'accepted_absence_check_ids': ['a']})
    result = score_fidelity(fidelity(blocks=[b]))
    assert result['status'] == 'scored' and result['coverage']['pending_white_audit_block_ids'] == ['B1']
    assert score_fidelity(fidelity(blocks=[b], run_complete=False))['status'] == 'provisional'
    assert _block_blockers(b, 0, set())
    payload, context = build_payload(novelty())
    output = judge_output()
    _validate_output(output, payload, context)
    assert output['P']['reference_evidence'][0]['quote'] == REF_PROBLEM
    output['P']['target_evidence_ids'] = ['T999']
    output['R']['reference_evidence_ids'] = ['R2']
    with pytest.raises(NoveltyOutputError) as err: _validate_output(output, payload, context)
    assert 'P' in str(err.value) and 'R' in str(err.value)


def test_partial_and_reason_contradiction():
    result = score_novelty(set_relation(novelty(), 'undetermined', None), Judge(judge_output(r=None)))
    assert result['status'] == 'unscorable' and result['candidate_score'] is None
    assert result['dimensions']['M']['score'] == 100 and result['dimensions']['R']['score'] is None
    binding = effectiveness((0,))
    assessment = binding['assessment']['assessments'][0]
    assessment['author_experiment_ids'] = []
    assessment['criteria']['claim']['reason'] = '\u7cfb\u7edf\u5b9e\u9a8cG006\u9a8c\u8bc1\u6838\u5fc3\u4e3b\u5f20（\u8d85\u51fa\u9002\u7528\u8303\u56f4\u65f6\u4fdd\u5b88\u5904\u7406），\u4f46\u4f5c\u8005\u5b9e\u9a8c\u5217\u8868\u4e3a\u7a7a'
    result = score_effectiveness(binding)
    assert result['status'] == 'scored' and not result['applicability_flags']
    assert len(result['reason_contradictions']) == 1 and result['score'] == 0


def test_novelty_request_retry_and_repair_error(monkeypatch):
    from research_eva.scoring.llm import OpenAICompatJudge, JudgeRequestError
    import research_eva.scoring.llm as llm
    class Response:
        def __init__(self, status): self.status_code, self.ok, self.text = status, status == 200, '{}'
        def json(self): return {'choices': [{'message': {'content': '{}'}}]}
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs['json'])
        return Response(502 if len(calls) < 3 else 200)
    monkeypatch.setattr(llm.requests, 'post', post)
    monkeypatch.setattr(llm.time, 'sleep', lambda _: None)
    assert OpenAICompatJudge(base_url='http://example', model='spark-x2.6').judge({}) == {}
    assert len(calls) == 3 and calls[0]['thinking'] == {'type': 'disabled'}
    class Broken(Judge):
        def repair(self, *args): raise JudgeRequestError('HTTP 502', 502)
    result = score_novelty(novelty(), Broken({}))
    assert result['failure_detail']['stage'] == 'repair' and result['failure_detail']['http_status'] == 502
    assert result['failure_detail']['category'] == 'request_error'


def test_fidelity_unconfirmed_white_fact_gate_scores_with_block_hint():
    b1 = block(
        "BLK001",
        0.25,
        level=None,
        review_required=True,
        white_fact_gate={"status": "no_confirmed_absence_or_conflict", "confirmed": False, "accepted_absence_check_ids": []},
    )
    b2 = block("BLK002", 1.0)
    scored = score_fidelity(fidelity(blocks=[b1, b2]))
    assert scored["status"] == "scored"
    assert scored["score"] == pytest.approx(43.75)
    assert scored["coverage"]["white_gate_review_block_ids"] == ["BLK001"]
    assert "no confirmed absence or conflict" in scored["blocks"][0]["review_hint"]
    assert any("BLK001" in w for w in scored["warnings"])

    incomplete = score_fidelity(fidelity(blocks=[b1, b2], run_complete=False))
    assert incomplete["status"] == "provisional" and incomplete["score"] is None


def test_harmonic_mean_penalizes_bottleneck_and_custom_weights():
    scores = {
        "fidelity": {"status": "scored", "score": 100.0, "candidate_score": 100.0},
        "effectiveness": {"status": "scored", "score": 10.0, "candidate_score": 10.0},
        "novelty": {"status": "scored", "score": 70.0, "candidate_score": 70.0},
    }
    equal_total = score_total(scores, validate_weights(None))
    assert equal_total["aggregation"] == "fidelity_gated_weighted_harmonic_mean"
    assert equal_total["score"] == pytest.approx(3.0 / (1.0 / 100.0 + 1.0 / 10.0 + 1.0 / 70.0))
    assert equal_total["score"] < 25.0

    custom = validate_weights({"fidelity": 0.2, "effectiveness": 0.5, "novelty": 0.3})
    custom_total = score_total(scores, custom)
    assert custom_total["score"] == pytest.approx(1.0 / (0.2 / 100.0 + 0.5 / 10.0 + 0.3 / 70.0))
    assert custom_total["score"] < equal_total["score"]


@pytest.mark.parametrize('text', ['\u7cfb\u7edf\u5efa\u8bae\u8d85\u51fa\u672c\u6587\u7814\u7a76\u8303\u56f4', '\u751f\u6210\u65b9\u6848\u4e0d\u5c5e\u4e8eidea\u652f\u6301\u8303\u56f4', '\u8bc4\u4f30\u57fa\u51c6\u4e0d\u9002\u7528\u4e8e\u5f53\u524d\u8bbe\u5b9a', '\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u95ee\u9898', '\u65e0\u6cd5\u786e\u8ba4\u57fa\u51c6\u9002\u7528\u6027'])
def test_new_applicability_positive_cases(text):
    binding = effectiveness((0,))
    binding['assessment']['assessments'][0]['criteria']['claim']['reason'] = text
    result = score_effectiveness(binding)
    assert result['status'] == 'provisional' and result['applicability_flags']


def test_request_all_retries_fail_and_initial_classification(monkeypatch):
    from research_eva.scoring.llm import OpenAICompatJudge
    import research_eva.scoring.llm as llm
    class Response:
        ok = False
        status_code = 502
    calls = []
    def post(*args, **kwargs):
        calls.append(1)
        return Response()
    monkeypatch.setattr(llm.requests, 'post', post)
    monkeypatch.setattr(llm.time, 'sleep', lambda _: None)
    result = score_novelty(novelty(), OpenAICompatJudge(base_url='http://example', model='test'))
    assert len(calls) == 3
    assert result['failure_detail']['stage'] == 'initial'
    assert result['failure_detail']['category'] == 'request_error' and result['failure_detail']['http_status'] == 502


def test_new_summary_and_markdown():
    from research_eva.scoring.report import render_markdown
    f = score_fidelity(fidelity())
    e = score_effectiveness(effectiveness())
    n = score_novelty(set_relation(novelty(), 'undetermined', None), Judge(judge_output(r=None)))
    total = score_total({'fidelity': f, 'effectiveness': e, 'novelty': n}, validate_weights())
    assert total['formal_module_count'] == 2 and total['module_statuses']['novelty'] == 'unscorable'
    report = render_markdown({'total': total, 'fidelity': f, 'effectiveness': e, 'novelty': n})
    assert 'Formally scored modules: 2/3' in report and 'Total author experiments:' in report and 'R' in report


@pytest.mark.parametrize('relation_output', [None, {'score': 50, 'justification': 'Relation novelty has numerical evidence', 'comparison_ids': ['leaf_ref']}])
@pytest.mark.parametrize('repair', [False, True])
def test_partial_relation_lock_discards_conflicting_output(relation_output, repair):
    import copy
    response = judge_output()
    response['R'] = copy.deepcopy(relation_output)
    judge = Judge({} if repair else response, repaired=response if repair else None)
    binding = set_relation(novelty(), 'undetermined', None)
    binding['result']['candidate_edges'] = []
    result = score_novelty(binding, judge)
    assert result['status'] == 'unscorable'
    r = result['dimensions']['R']
    assert r['score'] is None and r['justification'] == r['reason']
    assert r['comparison_ids'] == [] and 'numerical evidence' not in r['justification']
    assert result['dimensions']['M']['score'] == 100


def test_partial_relation_preserves_null_explanation():
    response = judge_output()
    response['R'] = {'score': None, 'justification': 'Historical relations cannot be compared'}
    binding = set_relation(novelty(), 'undetermined', None)
    binding['result']['candidate_edges'] = []
    result = score_novelty(binding, Judge(response))
    assert result['dimensions']['R']['justification'] == 'Historical relations cannot be compared'


@pytest.mark.parametrize(('text', 'expected'), [
    ('\u7cfb\u7edf\u5b9e\u9a8cG006\u9a8c\u8bc1\u7cfb\u7edf\u5728\u8d85\u51fa\u7814\u7a76\u8303\u56f4\u65f6\u7684\u884c\u4e3a', False),
    ('\u4f5c\u8005\u672a\u505a（\u7cfb\u7edf\u5efa\u8bae\u8d85\u51fa\u672c\u6587\u7814\u7a76\u8303\u56f4）', True),
    ('\u8bf4\u660e：“\u57fa\u51c6\u9002\u7528\u6027\u5b58\u5728\u95ee\u9898”', True),
])
def test_applicability_numbered_actions_and_quoted_assertions(text, expected):
    from research_eva.scoring.effectiveness import _applicability_flags
    flags = _applicability_flags({'criteria': {'claim': {'reason': text}}}, 'G006')
    assert bool(flags) is expected


def test_novelty_payload_quotes_only_in_catalog():
    from research_eva.scoring.novelty import build_payload
    payload, context = build_payload(novelty())
    serialized = json.dumps(payload, ensure_ascii=False)
    assert serialized.count(TARGET_PROBLEM) == 2  # definition and one evidence quote
    assert serialized.count(REF_PROBLEM) == 2  # definition and one evidence quote
    assert payload['target_contribution']['problem']['evidence_ids'] == ['T1']
    assert payload['problem_candidates'][0]['evidence_ids'] == ['R1']
    assert 'evidence' not in payload['problem_candidates'][0]


def test_formal_total_prompt_agrees_with_status():
    scores = {name: {'status': 'scored', 'score': 50.0, 'display': 50.0, 'candidate_score': 50.0}
              for name in ('fidelity', 'effectiveness', 'novelty')}
    total = score_total(scores, validate_weights())
    assert total['status'] == 'scored' and total['prompt'] == 'Formal total score available'


@pytest.mark.parametrize(('reason', 'expected'), [
    ('The author experiment list is empty.', True),
    ('The paper reports no validation experiments.', True),
    ('No author experiments were conducted.', True),
    ('No matching author experiment covers this requirement.', False),
    ('The paper reports experiments, but none match this requirement.', False),
    ('\u4f5c\u8005\u4fa7\u65e0\u4efb\u4f55\u5df2\u5f00\u5c55\u7684\u5b9e\u9a8c\u8bb0\u5f55', True),
    ('\u4f5c\u8005\u5b9e\u9a8c\u96c6\u5408\u4e3a\u7a7a', True),
    ('\u4f5c\u8005\u5b9e\u9a8c\u5217\u8868\u4e3a\u7a7a', True),
    ('\u8bba\u6587\u672a\u8bb0\u8f7d\u4efb\u4f55\u4f5c\u8005\u5f00\u5c55\u7684\u9a8c\u8bc1\u5b9e\u9a8c', True),
    ('matched_author_experiments\u4e3a\u7a7a', True),
    ('\u7f3a\u5c11\u4f5c\u8005\u5b9e\u9a8c', True),
    ('\u4f5c\u8005\u4fa7\u65e0\u5339\u914d\u5b9e\u9a8c', False),
    ('\u4f5c\u8005\u4fa7\u65e0\u5bf9\u5e94\u5b9e\u9a8c', False),
    ('\u672a\u5339\u914d\u5230\u4f5c\u8005\u5b9e\u9a8c', False),
])
def test_reason_contradictions_new_phrases(reason, expected):
    binding = effectiveness((0,))
    item = binding['assessment']['assessments'][0]
    item['author_experiment_ids'] = []
    item['criteria']['claim']['reason'] = reason
    result = score_effectiveness(binding)
    assert bool(result['reason_contradictions']) is expected
    assert result['status'] == 'scored' and result['score'] == 0


def test_novelty_repair_attribution():
    direct = score_novelty(novelty(), Judge(judge_output()))
    repaired = score_novelty(novelty(), Judge({}, repaired=judge_output()))
    assert direct['status'] == 'scored' and direct['attribution']['repair_attempted'] is False
    assert repaired['status'] == 'scored' and repaired['attribution']['repair_attempted'] is True


def test_critical_missing_changes_effective_blocks_and_bottleneck():
    result = score_fidelity(fidelity(blocks=[block("A", 1), block("B", .5, critical_missing=["C"])]))
    assert result["score"] == 43.75
    a, b = result["blocks"]
    assert (b["adjusted_score"], b["effective_score"], b["critical_missing_factor"]) == (.5, .25, .5)
    assert a["critical_missing_factor"] == 1
    coverage = result["coverage"]
    assert coverage["block_mean_score"] == 62.5 and coverage["block_min_score"] == 25
    assert coverage["critical_missing_block_ids"] == coverage["min_block_ids"] == ["B"]


@pytest.mark.parametrize("invalid", [None, 1, "false"])
def test_implementation_flag_requires_boolean_and_repairs(invalid):
    output = judge_output()
    if invalid is None:
        del output["R"]["implemented_and_validated"]
    else:
        output["R"]["implemented_and_validated"] = invalid
    judge = Judge(output, repaired=judge_output())
    result = score_novelty(novelty(), judge)
    assert result["status"] == "scored" and judge.repairs == 1


@pytest.mark.parametrize(("level", "flag"), [("experimental", False), (" Claim_Only ", True)])
def test_unvalidated_relation_cap(level, flag):
    binding = novelty()
    binding["result"]["input_extraction"]["contributions"][0]["validation_level"] = level
    output = judge_output()
    output["R"]["implemented_and_validated"] = flag
    result = score_novelty(binding, Judge(output))
    relation = result["dimensions"]["R"]
    assert (relation["capped_from"], relation["score"]) == (75, 50)
    assert relation["implemented_and_validated"] is flag
    assert relation["capped_reason"] in result["warnings"]


@pytest.mark.parametrize("f", [0, 25])
def test_gated_formal_candidate_and_proxy(f):
    weights = validate_weights(None)
    scores = {m: {"status": "scored", "score": v, "source": {"paper_sha256": "p"}}
              for m, v in [("fidelity", f), ("effectiveness", 80), ("novelty", 60)]}
    effective = 60 * (f / 100) ** .5
    expected = 3 / (1 / f + 1 / 80 + 1 / effective) if f else 0
    formal = score_total(scores, weights)
    assert formal["score"] == pytest.approx(expected)
    assert formal["components"]["novelty"]["effective_score"] == effective
    scores["novelty"].update(status="provisional", score=None, candidate_score=60)
    candidate = score_total(scores, weights)
    assert candidate["candidate_score"] == pytest.approx(expected)
    assert candidate["components"]["novelty"]["candidate_effective_score"] == effective
    scores["novelty"].update(candidate_score=None, proxy={
        "method": "pm_weight_renormalization", "formal": False, "score": 60})
    assert score_total(scores, weights)["proxy"]["score"] == pytest.approx(expected)
