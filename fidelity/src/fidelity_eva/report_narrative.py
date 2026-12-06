"""Evidence-bound editorial content, separate from grading and page layout.

An edited report is not a reusable source of facts for another run. A narrative
can be reused only with the exact saved paper, evidence, judgments and grades it
was reviewed against. It contains no executable template code and no grades.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any


NARRATIVE_DIRECTORY = Path(__file__).with_name("report_narratives")


def compile_narrative(markdown: str, result: Any) -> dict:
    """Import an explicitly edited six-section report as evidence-bound content.

    This is an editorial import, not an automatic semantic verifier. The caller
    must review the prose against this result before installing the output. No
    stored grade is accepted from Markdown; every symbol must match the IR.
    """
    titles = ["Assessment Overview", "Paper-Code Correspondence", "Detailed Analysis",
              "Overall Method-Implementation Correspondence", "Main Inconsistencies", "Overall Fidelity Judgment"]
    sections = re.split(r"^## (\d+)\. (.+)\n", markdown, flags=re.M)
    if len(sections) != 19 or [(sections[i], sections[i + 1]) for i in range(1, 19, 3)] != list(zip(map(str, range(1, 7)), titles)):
        raise ValueError("Expected the supplied six-section report structure")
    bodies = [sections[i] for i in range(3, 19, 3)]

    def table(body: str) -> list[list[str]]:
        return [[c.strip() for c in line.strip().strip("|").split("|")]
                for line in body.splitlines() if line.startswith("| ")][1:]

    summary, correspondence = table(bodies[0]), table(bodies[1])
    details = re.split(r"^### 3\.(\d+) (.+)\n", bodies[2], flags=re.M)
    paths = re.findall(r"```text\nPaper description:\n.*?Code implementation:\n(.*?)\n        │\n        └── ([⬤◐◯])\n```", bodies[3], re.S)
    overall = re.findall(r"^- (.+)：([⬤◐◯])。", bodies[5], re.M)
    gaps = re.split(r"^### (.+)\n", bodies[4], flags=re.M)
    gap_map = {gaps[i]: gaps[i + 1].strip().removesuffix("---").strip() for i in range(1, len(gaps), 2)}
    count = len(result.blocks)
    if not (len(summary) == len(correspondence) == len(paths) == len(overall) == count and len(details) == 1 + 3 * count):
        raise ValueError("Report must retain every block in summary, details, paths and conclusion")
    scores = {b["block_id"]: b for b in result.run_metadata["fidelity_scoring"]["blocks"]}
    marks = {"black": "⬤", "half": "◐", "white": "◯"}
    blocks = {}
    for i, block in enumerate(result.blocks):
        number, name, body = details[1 + i * 3:4 + i * 3]
        if number != str(i + 1) or re.sub(r"\s", "", name) != re.sub(r"\s", "", block.name):
            raise ValueError("Narrative block identity/order differs from the result")
        parts = re.split(r"^#### (.+)\n", body, flags=re.M)
        if len(parts) != 9 or parts[1:8:2] not in (
            ["Implementation Overview", "Key Call Chains", "Unresolved Items", "Consistency Judgment"],
            ["Implementation Overview", "Key Call Chains", "Unresolved Items and Main Gaps", "Consistency Judgment"],
        ):
            raise ValueError("Each block must have the four reference-template subsections")
        mark = marks.get(scores[block.block_id]["level"])
        if not mark or len(summary[i]) != 3 or len(correspondence[i]) != 4:
            raise ValueError("Missing grade or malformed report table")
        conclusion = parts[8].strip().removesuffix("---").strip()
        judgment, _, conclusion = conclusion.partition("\n")
        title = {"⬤": "Consistent", "◐": "Partially Consistent", "◯": "Not found or inconsistent"}[mark]
        if (summary[i][0] != name or overall[i][0] != name
                or summary[i][1].strip("*") != mark or correspondence[i][3].strip("*") != mark
                or paths[i][1] != mark or overall[i][1] != mark
                or judgment != f"> **{mark} {title}**"):
            raise ValueError("Edited report grades/identities differ from the saved result")
        blocks[block.block_id] = {
            "name": name, "summary": summary[i][2], "correspondence": correspondence[i][:3],
            "overview": parts[2].strip(), "calls": parts[4].strip(),
            "uncertainties_heading": parts[5], "uncertainties": parts[6].strip(),
            "conclusion": conclusion.strip(), "paths": paths[i][0].splitlines(),
            "gaps": gap_map.get(name, ""),
        }
    if set(gap_map) - {b["name"] for b in blocks.values()}:
        raise ValueError("Gap section contains an unbound block")
    return {"schema_version": "1", "source_fingerprint": evidence_fingerprint(result),
            "template_sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(), "blocks": blocks}


def evidence_fingerprint(result: Any) -> str:
    """Bind all IR facts and reporting inputs; ignore unrelated run telemetry."""
    data = asdict(result)
    metadata = data.pop("run_metadata", {})
    data["report_inputs"] = {key: metadata.get(key) for key in (
        "fidelity_scoring", "source_evidence_packets", "experiment_scope",
        "execution_state", "execution_summary",
    )}
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def saved_narrative(result: Any) -> dict | None:
    """Load authored content only on a complete evidence/grade binding match.

    The optional metadata form uses the same contract as packaged narratives.
    A changed source, gap, judgment or grade falls back to the ordinary evidence
    renderer; it must never keep a stale, polished conclusion.
    """
    digest = evidence_fingerprint(result)
    candidate = result.run_metadata.get("report_narrative")
    if candidate is None:
        path = NARRATIVE_DIRECTORY / f"{digest}.json"
        if not path.is_file():
            return None
        candidate = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(candidate, dict) or candidate.get("source_fingerprint") != digest:
        return None
    if candidate.get("schema_version") != "1":
        return None
    blocks = candidate.get("blocks")
    if not isinstance(blocks, dict) or list(blocks) != [b.block_id for b in result.blocks]:
        return None
    required = ("name", "summary", "overview", "calls", "uncertainties", "conclusion", "uncertainties_heading")
    for block in blocks.values():
        if not isinstance(block, dict) or not all(isinstance(block.get(k), str) and block[k].strip() for k in required):
            return None
        if block["uncertainties_heading"] not in {"Unresolved Items", "Unresolved Items and Main Gaps"}:
            return None
        if not isinstance(block.get("correspondence"), list) or len(block["correspondence"]) != 3:
            return None
        if not all(isinstance(v, str) and "\n" not in v and "|" not in v for v in block["correspondence"]):
            return None
        if not isinstance(block.get("paths"), list) or not all(isinstance(v, str) for v in block["paths"]):
            return None
        if not isinstance(block.get("gaps", ""), str):
            return None
        # A content fragment cannot introduce more report sections or embed its
        # own grade. The renderer owns every heading and every grade symbol.
        for key in required + ("gaps",):
            text = block.get(key, "")
            if any(line.startswith("#") for line in text.splitlines()):
                return None
            if any(mark in text for mark in ("⬤", "◐", "◯", "grade-black.svg", "grade-half.svg", "grade-white.svg")):
                return None
    return candidate
