"""Local, traceable material preparation for the E3 experiment.

Selection overrides are dataset annotations, not domain-specific parser rules.
Reviewed bounds isolate the research source. Semantic understanding belongs to
the shared idea extractor; preparation makes no model requests.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
from pathlib import Path
from effectiveness_eva.paper_source import atomic_json, digest, read_pdf_paragraphs, source_index

logger = logging.getLogger(__name__)
MATERIAL_VERSION = "paper-materials-v2-research-source"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
INTRODUCTION = re.compile(r"\bintroduction\b|\u5f15\u8a00|\u7eea\u8bba", re.I)  # Recognize legacy multilingual section headings.
EVALUATION = re.compile(
    r"\b(?:experiments?|experimental\s+(?:evaluation|results|study|setup)|"
    r"evaluation|empirical\s+(?:study|evaluation)|performance\s+evaluation|"
    r"user\s+study|case\s+studies|results\s+and\s+discussion)\b|\u5b9e\u9a8c|\u8bc4\u4f30|\u8bc4\u6d4b", re.I,
)



def _anchor_index(paragraphs: list[dict], anchor: dict) -> int:
    if anchor.get("paragraph_id"):
        matches = [i for i, p in enumerate(paragraphs) if p["paragraph_id"] == anchor["paragraph_id"]]
        if len(matches) != 1:
            raise ValueError(f"Unknown paragraph anchor: {anchor}")
        index = matches[0]
        if anchor.get("text") and " ".join(paragraphs[index]["text"].split()) != anchor["text"]:
            raise ValueError("Reviewed paragraph text changed; inspect the selection again")
        return index
    matches = [i for i, p in enumerate(paragraphs)
               if p["pdf_page"] == anchor["page"]
               and re.search(anchor["pattern"], " ".join(p["text"].split()), re.I)]
    if len(matches) != 1:
        raise ValueError(f"Selection anchor must resolve uniquely: {anchor}; matches={matches}")
    return matches[0]


def render_research_source(paragraphs: list[dict]) -> str:
    return "\n\n".join(f"[{p['paragraph_id']}; PDF page {p['pdf_page']}]\n{p['text']}" for p in paragraphs)


def research_paragraphs(paper: dict, reference: dict) -> list[dict]:
    """Read the reviewed structured source and verify its original identities."""
    audit = json.loads(Path(paper["partition_audit"]).read_text(encoding="utf-8"))
    paragraphs = audit.get("research_paragraphs", [])
    originals = source_index(reference["paragraphs"])
    ids = [p["paragraph_id"] for p in paragraphs]
    if not paragraphs or len(set(ids)) != len(ids):
        raise ValueError("Reviewed research paragraphs must have unique original IDs")
    for paragraph in paragraphs:
        original = originals.get(paragraph["paragraph_id"])
        if (not original or paragraph["text"] != original["text"]
                or paragraph["pdf_page"] != original["pdf_page"]):
            raise ValueError("Reviewed research paragraph differs from the original paper")
    partition = partition_paper(reference["paragraphs"], audit.get("selection"))
    if partition["status"] != "prepared" or partition["generation_paragraphs"] != paragraphs:
        raise ValueError("Research paragraphs differ from the reviewed selection")
    expected = render_research_source(paragraphs) + "\n"
    # Compare stored bytes: PDF text may hold carriage returns that universal newlines rewrite.
    if Path(paper["generation_source"]).read_bytes().decode("utf-8") != expected:
        raise ValueError("Research source text differs from its reviewed structured paragraphs")
    return paragraphs


def partition_paper(paragraphs: list[dict], selection: dict | None = None) -> dict:
    """Apply reviewed E3 research boundaries while preserving source text."""
    selection = selection or {}
    headings = [(i, p) for i, p in enumerate(paragraphs) if p["heading"]]
    starts = [i for i, p in headings if INTRODUCTION.search(p["text"])]
    start = _anchor_index(paragraphs, selection["start"]) if selection.get("start") else (starts[0] if starts else 0)
    ends = [i for i, p in headings if i > start and EVALUATION.search(p["text"])]
    end = _anchor_index(paragraphs, selection["end"]) if selection.get("end") else (ends[0] if ends else len(paragraphs))
    if end <= start:
        raise ValueError("Generation source boundary must precede the evaluation boundary")
    excluded_ids = set(selection.get("exclude_paragraph_ids", []))
    if not excluded_ids <= {p["paragraph_id"] for p in paragraphs}:
        raise ValueError("Excluded paragraph IDs are absent from the PDF")
    for excluded_range in selection.get("exclude_ranges", []):
        lower = _anchor_index(paragraphs, excluded_range["start"])
        upper = _anchor_index(paragraphs, excluded_range["end"])
        if upper <= lower:
            raise ValueError("Excluded section range must have increasing boundaries")
        excluded_ids.update(p["paragraph_id"] for p in paragraphs[lower:upper])
    included_ids = None
    if selection.get("include_ranges"):
        included_ids = set()
        for included_range in selection["include_ranges"]:
            lower = _anchor_index(paragraphs, included_range["start"])
            upper = _anchor_index(paragraphs, included_range["end"])
            if upper <= lower:
                raise ValueError("Included section range must have increasing boundaries")
            included_ids.update(p["paragraph_id"] for p in paragraphs[lower:upper])
    selected: list[dict] = []
    removals: list[dict] = []
    for paragraph in paragraphs[start:end]:
        if included_ids is not None and paragraph["paragraph_id"] not in included_ids:
            continue
        if paragraph["paragraph_id"] in excluded_ids:
            removals.append({"paragraph_id": paragraph["paragraph_id"], "reason": "reviewed_exclusion", "text": paragraph["text"]})
            continue
        selected.append(paragraph)
    approved_bounds = bool(selection.get("reviewed") is True and selection.get("end") and selection.get("review_note"))
    generation = render_research_source(selected)
    if len(generation) < 1000 and selection.get("reviewed"):
        raise ValueError("Generation source contains too little research content")
    return {
        "status": "prepared" if approved_bounds else "material_review_required",
        "generation_source": generation,
        "generation_paragraphs": selected,
        "reference_paragraphs": paragraphs,
        "partition_audit": {
            "selection": selection, "start_paragraph_id": paragraphs[start]["paragraph_id"],
            "end_paragraph_id": paragraphs[end]["paragraph_id"] if end < len(paragraphs) else None,
            "generation_characters": len(generation),
            "reference_characters": sum(len(p["text"]) for p in paragraphs),
            "removed_content": removals,
            "research_paragraphs": selected,
            "review_note": selection.get("review_note", "Automatic boundary proposal; review before model execution."),
        },
    }


def prepare_papers(input_manifest: Path, output_dir: Path, selection_map: Path | None = None, *,
                   limit: int | None = None,
                   paper_ids: list[str] | None = None) -> dict:
    """Prepare local source pairs with reviewed research boundaries."""
    for _ in iter_prepared_papers(input_manifest, output_dir, selection_map,
                                  limit=limit, paper_ids=paper_ids):
        pass
    return json.loads((output_dir / "preparation_report.json").read_text(encoding="utf-8"))


def iter_prepared_papers(input_manifest: Path, output_dir: Path, selection_map: Path | None = None, *,
                         limit: int | None = None,
                         paper_ids: list[str] | None = None):
    """Publish and yield each prepared paper before beginning the next paper."""
    source = json.loads(input_manifest.read_text(encoding="utf-8"))
    papers = source.get("papers") or source.get("records", [])
    if not papers:
        raise ValueError("Paper manifest must contain a non-empty papers list")
    selections = json.loads(selection_map.read_text(encoding="utf-8")) if selection_map else {}
    if "selections" in selections:
        selections = selections["selections"]
    ids = [p["paper_id"] for p in papers]
    if len(set(ids)) != len(ids) or any(not SAFE_ID.fullmatch(p) for p in ids):
        raise ValueError("Paper IDs must be unique, safe directory names")
    if paper_ids:
        if not set(paper_ids) <= set(ids):
            raise ValueError("Requested paper IDs are absent from the manifest")
        papers = [p for p in papers if p["paper_id"] in paper_ids]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        papers = papers[:limit]
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = []
    def publish_manifest(status, **details):
        atomic_json(output_dir / "manifest.json", {"schema_version": MATERIAL_VERSION,
            "preparation_status": status, "expected_paper_count": len(papers), "papers": prepared})
        atomic_json(output_dir / "preparation_report.json", {"status": status,
            "paper_count": len(papers), "processed_count": len(prepared), **details})
    parser_revision = digest(inspect.getsource(read_pdf_paragraphs))
    publish_manifest("preparing")
    for index, paper in enumerate(papers, 1):
        paper_id = paper["paper_id"]
        try:
            path = Path(paper.get("paper_pdf") or paper["pdf_path"])
            path = path.resolve() if path.is_absolute() else (input_manifest.parent / path).resolve()
            logger.info("Material preparation | Starting paper %d/%d: %s.", index, len(papers), paper_id)
            folder = output_dir / paper_id
            folder.mkdir(parents=True, exist_ok=True)
            pdf_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            selection = selections.get(paper_id)
            if selection is None and paper.get("partition_audit"):
                if paper.get("pdf_sha256") != pdf_hash:
                    raise ValueError(f"PDF changed after preparation: {paper_id}")
                audit_path = Path(paper["partition_audit"])
                audit_path = audit_path if audit_path.is_absolute() else input_manifest.parent / audit_path
                selection = json.loads(audit_path.read_text(encoding="utf-8")).get("selection", {})
            selection = selection or {}
            if selection.get("pdf_sha256") and selection["pdf_sha256"] != pdf_hash:
                raise ValueError(f"PDF differs from the reviewed selection: {paper_id}")
            reference_path = folder / "reference.json"
            try:
                cached = json.loads(reference_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = {}
            if not isinstance(cached, dict):
                cached = {}
            paragraphs = cached.get("paragraphs") if (cached.get("pdf_sha256") == pdf_hash
                and cached.get("parser_revision") == parser_revision
                and cached.get("paragraphs_digest") == digest(cached.get("paragraphs"))) else None
            if not paragraphs:
                logger.info("PDF parsing | Reading source text.")
                paragraphs = read_pdf_paragraphs(path)
                logger.info("PDF parsing | Completed: paragraphs=%d.", len(paragraphs))
            else:
                logger.info("PDF parsing | Reusing parsed text: paragraphs=%d.", len(paragraphs))
            partition = partition_paper(paragraphs, selection)
            logger.info("Material export | Saving research input, reference full text, and screening records.")
            generation_path = folder / "generation_source.md"
            generation_path.write_text(partition["generation_source"] + "\n", encoding="utf-8", newline="")
            reference = {"paper_id": paper_id, "paper_pdf": str(path), "pdf_sha256": pdf_hash, "parser_version": MATERIAL_VERSION,
                         "parser_revision": parser_revision,
                         "paragraphs_digest": digest(partition["reference_paragraphs"]),
                         "paragraphs": partition["reference_paragraphs"]}
            atomic_json(folder / "reference.json", reference)
            atomic_json(folder / "partition_audit.json", partition["partition_audit"])
            item = {
                "paper_id": paper_id, "status": partition["status"], "paper_pdf": str(path),
                "pdf_sha256": pdf_hash, "generation_source": str(generation_path),
                "reference_source": str(folder / "reference.json"),
                "partition_audit": str(folder / "partition_audit.json"),
                "material_fingerprint": digest({"version": MATERIAL_VERSION, "pdf": pdf_hash,
                                                 "generation": partition["generation_source"],
                                                 "selection": selection}),
            }
            for key in ("title", "direction", "venue", "publication_year"):
                if key in paper:
                    item[key] = paper[key]
            item["generation_sha256"] = hashlib.sha256(generation_path.read_bytes()).hexdigest()
            item["reference_digest"] = digest(reference)
            prepared.append(item)
            publish_manifest("preparing")
            logger.info("Material export | Completed: paper=%s, research input characters=%d, status=%s.",
                        paper_id, partition["partition_audit"]["generation_characters"],
                        "Prepared" if partition["status"] == "prepared" else "Awaiting review")
            try:
                yield item
            except GeneratorExit:
                publish_manifest("paused")
                raise
        except (Exception, KeyboardInterrupt) as exc:
            status = "paused" if isinstance(exc, KeyboardInterrupt) else "failed"
            publish_manifest(status, paper_id=paper_id, error=f"{type(exc).__name__}: {exc}")
            log = logger.warning if status == "paused" else logger.error
            log("Material preparation | Paper %s: %s; reason=%s; preparation state saved; rerun the original command to continue.",
                "Paused" if status == "paused" else "Failed", paper_id, f"{type(exc).__name__}: {exc}")
            raise
    report = {"paper_count": len(prepared), "prepared_count": sum(p["status"] == "prepared" for p in prepared),
              "review_required_count": sum(p["status"] != "prepared" for p in prepared)}
    report["status"] = "prepared" if report["review_required_count"] == 0 else "material_review_required"
    publish_manifest(report["status"], prepared_count=report["prepared_count"],
                     review_required_count=report["review_required_count"])
    logger.info("Material preparation | Batch completed: papers=%d, prepared=%d, awaiting review=%d.",
                report["paper_count"], report["prepared_count"], report["review_required_count"])
    return report
