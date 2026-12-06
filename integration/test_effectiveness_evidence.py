import json
from unittest.mock import Mock

import pytest
import research_eva
from effectiveness_eva import plan_alignment as alignment


def resolve(tokens):
    criterion = {"evidence_ids": tokens}
    item = {"system_experiment_id": "G001", "author_experiment_ids": ["R001"],
            "criteria": {"factors": criterion}}
    catalog = {"A1": {"paragraph_id": "p1", "quote": "Author text."},
               "G001-S1": {"experiment_id": "G001", "quote": "System text."}}
    alignment._resolve_assessment_citations({"assessments": [item]},
        {"R001": {"factors": ["A1"]}, "R002": {"factors": ["A2"]}},
        {"G001": ["G001-S1"], "G002": ["G002-S1"]}, catalog)
    return criterion


def test_selected_fragments_keep_owner_and_exact_text():
    assert resolve(["G001-S1", "A1", "A1"]) == {
        "reference_evidence": [{"paragraph_id": "p1", "quote": "Author text."}],
        "generated_evidence": [{"experiment_id": "G001", "quote": "System text."}]}


@pytest.mark.parametrize("token", ["A2", "G002-S1", "invented"])
def test_other_experiment_and_unknown_ids_rejected(token):
    with pytest.raises(ValueError, match="out-of-scope"):
        resolve([token])


def test_only_invalid_dimension_is_reassessed_with_scoped_evidence():
    client = Mock()
    valid = {"aligned": True, "reason": "paired", "evidence_ids": ["A1", "G001-S1"]}
    invalid = {"aligned": True, "reason": "other experiment", "evidence_ids": ["A2"]}
    item = {"system_experiment_id": "G001", "author_experiment_ids": ["R001"],
            "criteria": {"claim": valid, "procedure": invalid}}
    revised = {"aligned": False, "reason": "required control missing", "evidence_ids": ["A1"]}
    client.generate.return_value = json.dumps({"procedure": revised})
    alignment._repair_assessment_scope(client, item, {"R001": {"claim": ["A1"]}},
        {"G001": ["G001-S1"]}, {"R001": {}}, {"G001": {}}, {"A1": {}, "G001-S1": {}, "A2": {}},
        {}, "instructions", {"properties": {"evidence_ids": {"items": {}}}}, 2000)
    kwargs = client.generate.call_args.kwargs
    assert set(json.loads(kwargs["user_prompt"])["evidence_catalog"]) == {"G001-S1", "A1"}
    assert kwargs["response_schema"]["required"] == ["procedure"]
    assert item["criteria"] == {"claim": valid, "procedure": revised}


def test_annotation_recovery_uses_literal_pdf_fragment():
    source = {"paper_id": "p", "paragraphs": [{"paragraph_id": "p001_00001",
              "pdf_page": 1, "text": "The measured accuracy was 70%."}]}
    client = Mock()
    experiment = {"experiment_id": "R001", "name": "measurement", "category": "Correctness test",
                  "attribution": "New experiment in this paper", "claim": "accuracy", "objective": "measure accuracy",
                  "factors": {"datasets": [], "task_setting": "classification", "metrics": ["accuracy"], "subjects": [], "controls": []}, "procedure": ["measure"],
                  "evidence": {d: ["p001_00001-0"] for d in alignment.DIMENSIONS}}
    client.generate.side_effect = [ValueError("Source evidence does not support evidence_001"),
                                   json.dumps({"experiments": [experiment]})]
    result = alignment.annotate_paper_with_recovery(client, source, 16000)
    for group in result["experiments"][0]["evidence"].values():
        assert group == [{"paragraph_id": "p001_00001", "quote": source["paragraphs"][0]["text"]}]

