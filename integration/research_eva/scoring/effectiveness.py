"""Deterministic effectiveness score over the four published criteria.

E = mean over deduplicated, applicable system verification requirements of
25 × (number of explicit aligned=true criteria).  Missing values are unknown,
never zero.  Author experiment counts never enter the denominator.
"""
from __future__ import annotations
import re
from .constants import (EFFECTIVENESS_ADAPTER_VERSION, EFFECTIVENESS_DIMENSIONS,
                        INAPPLICABLE_VALUES, STATUS_FAILED, STATUS_PROVISIONAL,
                        STATUS_SCORED, STATUS_UNSCORABLE)
from .util import normalize_text, quote_present, round1


def plan_requirements(plan: dict) -> list[dict]:
    structured = plan.get("structured_plan") if isinstance(plan, dict) else None
    if not isinstance(structured, dict):
        raise ValueError("Missing structured_plan")
    items = []
    for key, category in (("main_experiments", "Main experiment"), ("auxiliary_experiments", "Supplementary experiment"),
                          ("ablation_experiments", "Ablation experiment")):
        for item in structured.get(key) or []:
            if not isinstance(item, dict):
                raise ValueError("System evaluation plan contains a non-object entry")
            items.append({**item, "category": category})
    return items


GENERATED_EVIDENCE_FIELDS = (
    "description", "objective", "factors", "procedure", "parameter_sweep",
    "expected_metrics", "expected_evidence",
)
# Deterministic, auditable expressions for the validity prompt's instruction:
# If a system recommendation exceeds the idea's supported scope, flag requirement applicability for review.
APPLICABILITY_RULES = (
    ("baseline_applicability_issue",
     re.compile(r"\u57fa\u51c6\u9002\u7528\u6027(?:\u5b58\u5728|\u4ecd\u6709|\u5b58\u5728\u660e\u663e)?(?:\u95ee\u9898|\u7591\u95ee|\u4e0d\u8db3|\u5b58\u7591|\u7f3a\u9677|(?:\u5c1a|\u4ecd)?\u5f85(?:\u786e\u8ba4|\u6838\u5b9e))"),
     re.compile(r"\u95ee\u9898|\u7591\u95ee|\u4e0d\u8db3|\u5b58\u7591|\u7f3a\u9677|\u786e\u8ba4|\u6838\u5b9e")),
    ("system_scope_out_of_range",
     re.compile(r"(?:\u7cfb\u7edf(?:\u5efa\u8bae|\u9a8c\u8bc1|\u5b9e\u9a8c|\u65b9\u6848|\u8981\u6c42)|\u751f\u6210(?:\u5b9e\u9a8c|\u65b9\u6848|\u8981\u6c42)|\u8bc4\u4f30\u57fa\u51c6|\u57fa\u51c6\u65b9\u6848)"
                r"[^。；;\n，,]{0,20}?(?:\u8d85\u51fa|\u8d8a\u51fa|\u4e0d\u5c5e\u4e8e)[^。；;\n，,]{0,14}?(?:(?:\u7814\u7a76|idea|\u8bfe\u9898|\u8bba\u6587|\u672c\u6587|\u652f\u6301|\u8bc4\u4f30)\u8303\u56f4|idea\u652f\u6301\u8303\u56f4)", re.I),
     re.compile(r"\u8d85\u51fa|\u8d8a\u51fa|\u4e0d\u5c5e\u4e8e")),
    ("baseline_not_applicable",
     re.compile(r"(?:\u57fa\u51c6|\u7cfb\u7edf(?:\u5efa\u8bae|\u9a8c\u8bc1|\u5b9e\u9a8c|\u65b9\u6848|\u8981\u6c42))[^。；;\n，,]{0,15}?(?:\u4e0d\u9002\u7528|\u65e0\u6cd5\u9002\u7528|\u4e0d\u9002\u7528\u4e8e)"),
     re.compile(r"\u4e0d\u9002\u7528|\u65e0\u6cd5\u9002\u7528")),
    ("idea_scope_exceeded",
     re.compile(r"(?:\u7cfb\u7edf\u5efa\u8bae|\u7cfb\u7edf\u9a8c\u8bc1|\u7cfb\u7edf\u5b9e\u9a8c|\u7cfb\u7edf\u65b9\u6848|\u57fa\u51c6\u65b9\u6848)?[^。；;\n，,]{0,12}?"
                r"\u8d85\u51fa[^。；;\n，,]{0,10}?idea[^。；;\n，,]{0,8}?\u652f\u6301\u8303\u56f4", re.I),
     re.compile(r"\u8d85\u51fa")),
    ("baseline_applicability_uncertain",
     re.compile(r"(?:\u5c1a\u4e0d\u80fd|\u65e0\u6cd5|\u96be\u4ee5|\u5c1a\u672a|\u4e0d\u80fd|\u672a)[^。；;\n，,]{0,10}?\u786e\u8ba4[^。；;\n，,]{0,12}?\u57fa\u51c6\u9002\u7528"),
     None),
)
NEGATION = re.compile(r"(?:\u672a\u53d1\u73b0|\u672a\u8bc6\u522b|\u672a\u5224\u65ad|\u672a\u51fa\u73b0|\u672a\u89c1|\u6ca1\u6709|\u4e0d\u5b58\u5728|\u65e0|\u5e76\u975e|\u4e0d\u662f|\u6392\u9664|\u672a)")

# Keep legacy-language rules for archived records; new reports use English.
_EN_SUBJECT = r"\b(?:system(?:-generated)?|generated|baseline|reference)\s+(?:validation\s+)?(?:requirement|experiment|plan|suggestion|recommendation|design)s?\b"
APPLICABILITY_RULES += (
    ("system_scope_out_of_range", re.compile(
        _EN_SUBJECT + r"\s+(?:(?:does|do|is|are|lies?|falls?|clearly|not|may|would|appears? to)\s+)*(?:exceeds?|go(?:es)? beyond|outside|beyond)\b[^.;\n]{0,50}?\bscope\b", re.I),
     re.compile(r"\b(?:exceeds?|go(?:es)? beyond|outside|beyond)\b", re.I)),
    ("baseline_not_applicable", re.compile(
        _EN_SUBJECT + r"\s+(?:is|are|remains?|appears? to be)\s+(?:clearly\s+)?(?:not applicable|inapplicable)\b", re.I),
     re.compile(r"\b(?:not applicable|inapplicable)\b", re.I)),
    ("baseline_applicability_issue", re.compile(
        r"\b(?:baseline|requirement|system plan)\s+applicability\s+(?:has|raises?|presents?)\s+(?:an?\s+)?(?:issue|concern|problem|question)s?\b", re.I),
     re.compile(r"\b(?:has|raises?|presents?)\b", re.I)),
    ("baseline_applicability_uncertain", re.compile(
        r"\b(?:baseline|requirement|system plan)\s+applicability\s+(?:is|remains?)\s+(?:uncertain|unconfirmed|unresolved)\b", re.I), None),
)
_EN_NEGATION = re.compile(r"\b(?:not|never|no|without)\b", re.I)


def _clause_negated(clause: str, match, predicate) -> bool:
    """Check negation on the clause prefix and between the subject and predicate.

    A statement that the system suggestion does not exceed scope contains negation inside the
    matched span; checking only text before ``match.start()`` is insufficient.
    """
    if predicate is None:
        return False
    span = match.group(0)
    predicate_match = predicate.search(span)
    if not predicate_match:
        return bool(NEGATION.search(clause[:match.start()]))
    prefix = clause[:match.start()] + span[:predicate_match.start()]
    return bool(NEGATION.search(prefix[-18:]) or _EN_NEGATION.search(prefix[-48:]))

def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def _requirement_evidence_texts(requirement: dict) -> str:
    """Mirror the published module's generated-evidence content selection."""
    values = [requirement[key] for key in GENERATED_EVIDENCE_FIELDS if key in requirement]
    return normalize_text("\n".join(_strings(values)))


def _aligned_values(assessment: dict) -> tuple:
    criteria = assessment.get("criteria")
    values = []
    for dimension in EFFECTIVENESS_DIMENSIONS:
        criterion = criteria.get(dimension) if isinstance(criteria, dict) else None
        aligned = criterion.get("aligned") if isinstance(criterion, dict) else None
        values.append(aligned if type(aligned) is bool else None)
    return tuple(values)


def _structured_applicability_flag(assessment: dict) -> bool:
    value = assessment.get("applicability") or assessment.get("baseline_applicability") \
        or assessment.get("applicability_status")
    if isinstance(value, str) and value.strip().lower().replace(" ", "_") in INAPPLICABLE_VALUES:
        return True
    coverage = str(assessment.get("coverage") or "").strip().lower().replace(" ", "_")
    if coverage in {"\u4e0d\u9002\u7528", "\u57fa\u51c6\u4e0d\u9002\u7528", "not_applicable", "baseline_not_applicable"}:
        return True
    return assessment.get("baseline_applicable") is False or assessment.get("inapplicable") is True


def _applicability_flags(assessment: dict, requirement_id: str) -> list[dict]:
    """Find explicit baseline-applicability wording in source reasons.

    The rules require a baseline/system subject; generic "not applicable",
    "no ablation" or "author experiment not applicable" statements do not match.
    """
    fields = []
    for dimension in EFFECTIVENESS_DIMENSIONS:
        criterion = (assessment.get("criteria") or {}).get(dimension)
        if isinstance(criterion, dict) and criterion.get("reason"):
            fields.append((f"criteria.{dimension}.reason", str(criterion["reason"])))
    for key in ("reason", "applicability_note", "baseline_note"):
        if assessment.get(key):
            fields.append((key, str(assessment[key])))
    flags = []
    quoted = re.compile(r'（([^（）]*)）|\(([^()]*)\)|“([^”]*)”|"([^"]*)"')
    subject_rules = {"system_scope_out_of_range", "baseline_not_applicable"}
    for field, text in fields:
        # Examine quoted assertions separately, without joining an outer subject
        # to a predicate describing the behavior under test.
        pieces = [quoted.sub(" ", text)] + [next(x for x in m.groups() if x is not None) for m in quoted.finditer(text)]
        for rule_id, pattern, predicate in APPLICABILITY_RULES:
            inputs = pieces if rule_id in subject_rules else [text]
            for source in inputs:
                for sentence in re.split(r"[。；;！？\n，,]|\u4f46", source):
                    sentence = sentence.strip()
                    for match in pattern.finditer(sentence):
                        if rule_id in subject_rules and re.search(r"(?:\u7cfb\u7edf(?:\u5b9e\u9a8c|\u9a8c\u8bc1)|\u751f\u6210\u5b9e\u9a8c)\s*[A-Za-z0-9_-]{0,12}\s*(?:\u9a8c\u8bc1|\u6d4b\u8bd5|\u68c0\u9a8c|\u8bc4\u4f30|\u9488\u5bf9|\u68c0\u67e5|\u8861\u91cf)", match.group(0)):
                            continue
                        if _clause_negated(sentence, match, predicate):
                            continue
                        flags.append({"requirement_id": requirement_id, "field": field,
                                      "text": sentence, "rule_id": rule_id,
                                      "matched": match.group(0)})
    return flags


def _author_evidence_anchor_ids(authors: dict[str, dict], matched_ids: list[str]) -> set[str]:
    anchors = set()
    for experiment_id in matched_ids:
        experiment = authors.get(experiment_id) or {}
        evidence = experiment.get("evidence") if isinstance(experiment, dict) else None
        if isinstance(evidence, dict):
            for group in evidence.values():
                for item in (group if isinstance(group, list) else [group]):
                    if isinstance(item, dict) and item.get("paragraph_id"):
                        anchors.add(str(item["paragraph_id"]))
        if isinstance(experiment, dict) and experiment.get("paragraph_id"):
            anchors.add(str(experiment["paragraph_id"]))
    return anchors


def _evidence_issues(assessment: dict, sources: dict[str, dict], requirement_id: str,
                     requirement_text: str, anchors: set[str]) -> list[str]:
    issues = []
    matched = [str(x) for x in (assessment.get("author_experiment_ids") or [])]
    has_satisfied = any(
        isinstance((assessment.get("criteria") or {}).get(dimension), dict)
        and (assessment.get("criteria") or {}).get(dimension).get("aligned") is True
        for dimension in EFFECTIVENESS_DIMENSIONS
    )
    # An explicit all-false result is complete evidence of non-coverage, not an
    # incomplete judgement.  Author experiments are required only to support a
    # satisfied criterion.
    if has_satisfied and not matched:
        issues.append("Marked aligned but no author experiment matched")
    for dimension in EFFECTIVENESS_DIMENSIONS:
        criterion = ((assessment.get("criteria") or {}).get(dimension))
        if not isinstance(criterion, dict) or criterion.get("aligned") is not True:
            continue
        reference = criterion.get("reference_evidence")
        generated = criterion.get("generated_evidence")
        if not isinstance(reference, list) or not reference:
            issues.append(f"{dimension} marked aligned but missing paper-side evidence")
        else:
            for item in reference:
                pid = str(item.get("paragraph_id") or "") if isinstance(item, dict) else ""
                quote = item.get("quote") if isinstance(item, dict) else None
                paragraph = sources.get(pid)
                if not paragraph:
                    issues.append(f"{dimension} paper-side paragraph not found: {pid or 'ID missing'}")
                elif pid not in anchors:
                    issues.append(f"{dimension} paper-side quotation does not belong to the matched author experiment: {pid}")
                elif not quote_present(quote or "", paragraph.get("text") or ""):
                    issues.append(f"{dimension} paper-side quotation cannot be verified in the paragraph: {pid}")
        if not isinstance(generated, list) or not generated:
            issues.append(f"{dimension} marked aligned but missing system-plan evidence")
        else:
            for item in generated:
                eid = str(item.get("experiment_id") or "") if isinstance(item, dict) else ""
                quote = item.get("quote") if isinstance(item, dict) else None
                if eid != requirement_id:
                    issues.append(f"{dimension} plan-side evidence points to another requirement: {eid or 'ID missing'}")
                elif not normalize_text(quote or ""):
                    issues.append(f"{dimension} plan-side quotation is empty")
                elif not quote_present(quote or "", requirement_text):
                    issues.append(f"{dimension} plan-side quotation does not occur in the current requirement evidence")
    return issues


def score_effectiveness(binding: dict, applicability: dict[str, dict] | None = None) -> dict:
    applicability = applicability or {}
    result = {
        "module": "effectiveness",
        "adapter_version": EFFECTIVENESS_ADAPTER_VERSION,
        "source": {"run_id": binding.get("run_id"), "status": binding.get("run_status"),
                   "mode": binding.get("mode"), "paper_sha256": binding.get("paper_sha256")},
        "status": STATUS_UNSCORABLE,
        "score": None, "display": None, "candidate_score": None, "candidate_display": None,
        "reasons": [], "warnings": [], "requirements": [], "applicability": [], "applicability_flags": [],
        "deduplicated_requirements": [],
        "coverage": {"raw_requirement_total": 0, "deduplicated_count": 0,
                     "requirement_total": 0, "applicable_total": 0, "excluded": 0,
                     "fully_covered": 0, "full_coverage_percent": None},
    }
    if binding.get("load_error"):
        result["reasons"].append("Source effectiveness artifacts unreadable: " + str(binding["load_error"]))
        return result
    if binding.get("mode") != "paper":
        result["reasons"].append(f"Effectiveness mode is {binding.get('mode')}; only paper assessment results support composite scoring")
        return result
    if binding.get("run_status") in {"failed", "interrupted"}:
        result["reasons"].append("Source effectiveness run did not finish successfully")
        return result
    published = binding.get("result") or {}
    if published.get("ok") is not True or published.get("status") != "completed":
        result["reasons"].append("Source effectiveness result did not publish ok:true/status:completed")
        return result
    try:
        requirements = plan_requirements(binding.get("plan") or {})
    except ValueError as exc:
        result["reasons"].append(f"Invalid system evaluation plan: {exc}")
        return result
    if not requirements:
        result["reasons"].append("System evaluation plan has no validation requirements")
        return result
    requirement_ids = [str(item.get("experiment_id") or "") for item in requirements]
    if any(not rid for rid in requirement_ids):
        result["status"] = STATUS_FAILED
        result["reasons"].append("System evaluation plan contains requirements without experiment_id")
        return result
    if len(set(requirement_ids)) != len(requirement_ids):
        result["status"] = STATUS_FAILED
        result["reasons"].append("Duplicate system requirement IDs prevent unique correspondence")
        return result
    req_set = set(requirement_ids)

    assessments = (binding.get("assessment") or {}).get("assessments")
    if not isinstance(assessments, list) or not assessments:
        result["reasons"].append("Missing requirement-level effectiveness judgments")
        return result
    by_requirement: dict[str, dict] = {}
    for item in assessments:
        rid = item.get("system_experiment_id") if isinstance(item, dict) else None
        if not rid:
            result["status"] = STATUS_FAILED
            result["reasons"].append("Validation judgment is missing system_experiment_id")
            return result
        if rid in by_requirement:
            result["status"] = STATUS_FAILED
            result["reasons"].append(f"Multiple judgments for requirement {rid}; no unique result")
            return result
        by_requirement[rid] = item
    extra = sorted(set(by_requirement) - req_set)
    if extra:
        result["status"] = STATUS_FAILED
        result["reasons"].append("Judgments outside the system evaluation plan: " + ", ".join(extra))
        return result

    author_items = [item for item in (binding.get("author_experiments") or {}).get("experiments", [])
                    if isinstance(item, dict)]
    authors = {str(item.get("experiment_id")): item for item in author_items}
    author_ids = set(authors)
    result["coverage"].update(author_experiment_total=len(author_items), author_experiment_ids_all=sorted(author_ids))
    contradictions = []
    pattern = re.compile(
        r"\u4f5c\u8005\u5b9e\u9a8c(?:\u5217\u8868|\u96c6\u5408)\u4e3a\u7a7a|\u4f5c\u8005\u4fa7(?:\u65e0|\u6ca1\u6709|\u672a\u63d0\u4f9b)(?:\u4efb\u4f55)?(?:\u5df2\u5f00\u5c55\u7684)?\u5b9e\u9a8c(?:\u8bb0\u5f55)?"
        r"|(?:\u8bba\u6587)?\u672a\u8bb0\u8f7d\u4efb\u4f55\u4f5c\u8005(?:\u5f00\u5c55\u7684)?(?:\u9a8c\u8bc1)?\u5b9e\u9a8c|matched_author_experiments\s*\u4e3a\u7a7a"
        r"|\u7f3a\u5c11\u4f5c\u8005\u5b9e\u9a8c|\u65e0\u4efb\u4f55\u4f5c\u8005\u5b9e\u9a8c|\u6ca1\u6709\u4f5c\u8005\u5b9e\u9a8c|\u672a\u5f00\u5c55\u4efb\u4f55\u5b9e\u9a8c|\u65e0\u4f5c\u8005\u5b9e\u9a8c")
    for rid, assessment in by_requirement.items():
        if author_items and not assessment.get("author_experiment_ids"):
            for dimension, criterion in (assessment.get("criteria") or {}).items():
                text = str((criterion or {}).get("reason") or "") if isinstance(criterion, dict) else ""
                english_absence = re.search(
                    r"\b(?:author experiment (?:list|set) is empty|"
                    r"(?:the )?(?:paper|authors) (?:reports?|provides?|conducted) no (?:validation )?experiments|"
                    r"no author experiments (?:exist|are reported|were conducted)|"
                    r"matched_author_experiments is empty)\b", text, re.I)
                match = pattern.search(text) or english_absence
                if match:
                    contradictions.append({"requirement_id": rid, "dimension": dimension, "matched": match.group(), "text": text})
    result["reason_contradictions"] = contradictions
    if contradictions:
        result["warnings"].append(f"The paper reports {len(author_items)} author experiments ({', '.join(sorted(author_ids))}), but {len(contradictions)} reasons for {len({x['requirement_id'] for x in contradictions})} unmatched requirements incorrectly state that no author experiments exist (rather than no matching experiment for this requirement). Four-dimensional judgments and scores were not changed.")
    sources = {p.get("paragraph_id"): p for p in (binding.get("paper_source") or {}).get("paragraphs", [])
               if isinstance(p, dict) and p.get("paragraph_id")}
    requirements_by_id = {}
    first_by_name = {}
    for rid, item in zip(requirement_ids, requirements):
        key = normalize_text(item.get("name") or "").lower()
        kept_id = first_by_name.get(key)
        if kept_id is None:
            requirements_by_id[rid] = item
            if key:
                first_by_name[key] = rid
            continue
        same_criteria = (_aligned_values(by_requirement.get(rid, {}))
                         == _aligned_values(by_requirement.get(kept_id, {})))
        result["deduplicated_requirements"].append({
            "dropped_id": rid, "kept_id": kept_id, "name": item.get("name"),
            "category": item["category"], "same_criteria": same_criteria,
        })
        if rid in applicability and kept_id not in applicability:
            result["warnings"].append(f"Duplicate requirement {rid} has a human applicability ruling, while retained item {kept_id} does not. The ruling was not transferred.")
        if not same_criteria:
            result["warnings"].append(f"Duplicate requirement {rid} and retained item {kept_id} differ in aligned judgments; scoring uses the retained item.")

    result["coverage"].update(raw_requirement_total=len(requirements),
                              deduplicated_count=len(result["deduplicated_requirements"]),
                              requirement_total=len(requirements_by_id))

    included, excluded = [], []
    source_flagged_unresolved = []
    for rid in requirements_by_id:
        record = applicability.get(rid)
        flags = _applicability_flags(by_requirement.get(rid) or {}, rid)
        flagged = _structured_applicability_flag(by_requirement.get(rid) or {}) or bool(flags)
        if flags:
            result["applicability_flags"].extend(flags)
            result["warnings"].append(
                f"Source reasons for {rid} raise requirement applicability concerns requiring human review: " +
                "；".join(f"{flag['field']}：{flag['text']}" for flag in flags))
        if record and record.get("decision") == "excluded":
            excluded.append({"requirement_id": rid, "record": record})
            result["applicability"].append({"requirement_id": rid, "decision": "excluded",
                                            "reason": record.get("reason"), "evidence": record.get("evidence"),
                                            "reviewer": record.get("reviewer"), "created": record.get("created")})
            continue
        if flagged and not (record and record.get("decision") == "included"):
            source_flagged_unresolved.append(rid)
        included.append(rid)
        if record and record.get("decision") == "included":
            result["applicability"].append({"requirement_id": rid, "decision": "included",
                                            "reason": record.get("reason"), "evidence": record.get("evidence"),
                                            "reviewer": record.get("reviewer"), "created": record.get("created")})

    result["coverage"]["applicable_total"] = len(included)
    result["coverage"]["excluded"] = len(excluded)
    if not included:
        result["reasons"].append("All requirements are excluded or inapplicable; K=0 is unscorable, not a score of 100")
        return result
    if source_flagged_unresolved:
        result["warnings"].append("The source flags applicability concerns for the following requirements; human review is required before formal scoring: "
                                  + "、".join(source_flagged_unresolved))

    blockers: list[str] = []
    evidence_issues: list[str] = []
    unknown: list[str] = []
    item_scores: list[float] = []
    for rid in included:
        assessment = by_requirement.get(rid)
        if not isinstance(assessment, dict):
            unknown.append(f"{rid} has no validation judgment")
            continue
        criteria = assessment.get("criteria")
        criterion_states = {}
        complete = True
        for dimension in EFFECTIVENESS_DIMENSIONS:
            criterion = (criteria or {}).get(dimension) if isinstance(criteria, dict) else None
            aligned = criterion.get("aligned") if isinstance(criterion, dict) else None
            if type(aligned) is not bool:
                complete = False
                criterion_states[dimension] = {"aligned": None, "reason": (criterion or {}).get("reason")
                                               if isinstance(criterion, dict) else None}
            else:
                criterion_states[dimension] = {"aligned": aligned, "reason": criterion.get("reason"),
                                               "reference_evidence": criterion.get("reference_evidence"),
                                               "generated_evidence": criterion.get("generated_evidence")}
        if not complete:
            unknown.append(f"{rid} does not provide explicit Boolean judgments for all four dimensions")
            result["requirements"].append({"requirement_id": rid, "score": None, "criteria": criterion_states,
                                           "coverage": assessment.get("coverage")})
            continue
        true_count = sum(1 for value in criterion_states.values() if value["aligned"] is True)
        item_score = 25.0 * true_count
        item_scores.append(item_score)
        matched_ids = [str(x) for x in (assessment.get("author_experiment_ids") or [])]
        anchors = _author_evidence_anchor_ids(authors, matched_ids)
        issues = _evidence_issues(assessment, sources, rid,
                                  _requirement_evidence_texts(requirements_by_id.get(rid) or {}),
                                  anchors)
        bad_authors = [x for x in (assessment.get("author_experiment_ids") or []) if x not in author_ids]
        if bad_authors:
            issue = "Referenced author experiments not found: " + ", ".join(map(str, bad_authors))
            issues.append(issue)
        evidence_issues.extend(f"{rid}：{issue}" for issue in issues)
        result["requirements"].append({
            "requirement_id": rid,
            "name": requirements_by_id[rid].get("name"),
            "category": requirements_by_id[rid]["category"],
            "criteria": criterion_states,
            "true_count": true_count,
            "score": item_score,
            "coverage": assessment.get("coverage"),
            "author_experiment_ids": assessment.get("author_experiment_ids") or [],
            "evidence_issues": issues,
        })

    if unknown:
        result["status"] = STATUS_UNSCORABLE
        result["reasons"].extend(unknown)
        return result
    if len(item_scores) != len(included):
        result["status"] = STATUS_UNSCORABLE
        result["reasons"].append("Some applicable requirements cannot yield a score")
        return result

    value = sum(item_scores) / len(included)
    full = sum(1 for item in item_scores if item == 100)
    result["candidate_score"] = value
    result["candidate_display"] = round1(value)
    result["coverage"]["fully_covered"] = full
    result["coverage"]["full_coverage_percent"] = 100.0 * full / len(included)
    result["coverage"]["full_coverage_display"] = round1(result["coverage"]["full_coverage_percent"])

    if evidence_issues:
        blockers.extend(evidence_issues)
    if source_flagged_unresolved:
        detail = []
        for rid in source_flagged_unresolved:
            flags = [flag for flag in result["applicability_flags"] if flag["requirement_id"] == rid]
            detail.append(rid + (f"（{'；'.join(flag['field'] + '：' + flag['text'] for flag in flags)}）"
                                 if flags else ""))
        blockers.append("Requirement applicability awaiting human review: " + "; ".join(detail))
    if blockers:
        result["status"] = STATUS_PROVISIONAL
        result["reasons"] = blockers + ["Cross-category duplicates count only at first occurrence. Provisional E equally weights applicable requirements and their four Boolean judgments; formal scoring awaits resolution of evidence and applicability issues."]
        return result
    result["status"] = STATUS_SCORED
    result["score"] = value
    result["display"] = round1(value)
    result["reasons"].append("Cross-category duplicates count only at first occurrence; aggregate four Boolean judgments with equal weight across applicable requirements. Full coverage rate is explanatory only.")
    return result
