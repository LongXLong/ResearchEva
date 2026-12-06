"""Phase 5 — dataset_analysis: dataset discovery and profiling.

Pipeline (deterministic + LLM for description):
  1. Discover datasets from code references (DataLoader, Dataset classes,
     file path patterns) and user-provided data_roots.
  2. For each discovered dataset: detect format, infer schema, sample data.
  3. Generate dataset descriptions via LLM.
  4. Write dataset_specs collection to WM.

Input:  data_roots, code_functions (for DataLoader references), exploration_items
Output: dataset_specs collection in WM
"""

from __future__ import annotations

import json
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext

from .format_detector import detect_dataset_format, infer_schema
from .sampler import sample_dataset


def run_dataset_analysis(
    *,
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Discover and analyze datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets: list[dict] = []

    # ── 1. Scan user-provided data roots ──
    for data_root in ctx.data_roots:
        if not data_root.exists():
            continue
        discovered = _discover_datasets_in_dir(data_root)
        datasets.extend(discovered)

    # ── 2. Discover datasets from code references ──
    code_datasets = _discover_datasets_from_code(wm, ctx)
    for cd in code_datasets:
        # Only add if not already covered by data root scan
        if not any(d["location"] == cd["location"] for d in datasets):
            datasets.append(cd)

    # ── 3. Analyze each dataset ──
    dataset_counter = 0
    for ds in datasets:
        dataset_counter += 1
        ds_id = ds.get("id", f"DS_{dataset_counter:04d}")

        location = Path(ds["location"])
        format_ = detect_dataset_format(location)
        schema = infer_schema(location, format_)

        # Full sample
        sample = sample_dataset(location, format_)

        spec = {
            "id": ds_id,
            "location": ds["location"],
            "format": format_,
            "schema_": {
                "columns": sample.get("columns", []),
                "types": sample.get("types", []),
            },
            "stats": {
                "num_samples": sample.get("num_samples", 0),
                "num_classes": sample.get("stats", {}).get("num_classes"),
                **{k: v for k, v in sample.get("stats", {}).items() if k != "num_classes"},
            },
            "splits": sample.get("splits", {}),
            "loader_function": ds.get("loader_function"),
            "preprocessing": {},
            "related_functions": ds.get("related_functions", []),
            "discovery_method": ds.get("discovery_method", "directory_scan"),
            "sample_rows": sample.get("sample_rows", [])[:5],
        }
        wm.upsert("dataset_specs", ds_id, spec, step="dataset_analysis")

    # ── 4. LLM-based dataset description ──
    llm = ctx.llm
    if llm is not None and datasets:
        _run_llm_dataset_descriptions(llm, wm, ctx)

    # ── 5. Update exploration items with dataset matches ──
    for item_id, item in wm.get_collection("exploration_items").items():
        keywords = [kw.lower() for kw in item.get("search_keywords", [])]
        if not keywords:
            continue
        matched: list[str] = []
        for ds_id, ds_spec in wm.get_collection("dataset_specs").items():
            ds_text = json.dumps(ds_spec, ensure_ascii=False).lower()
            for kw in keywords:
                if kw in ds_text:
                    matched.append(ds_id)
                    break
        if matched:
            wm.upsert("exploration_items", item_id, {
                "matched_datasets": matched,
            }, step="dataset_analysis", merge_strategy="recurse")

    # ── 6. Save output ──
    all_specs = wm.get_collection("dataset_specs")
    (output_dir / "dataset_specs.json").write_text(
        json.dumps(list(all_specs.values()), indent=2, ensure_ascii=False))

    # Save readable summary
    _save_dataset_summary(output_dir, all_specs)


def _discover_datasets_in_dir(data_root: Path) -> list[dict]:
    """Discover datasets by scanning a directory."""
    datasets: list[dict] = []

    # Is the root itself a dataset?
    if data_root.is_dir():
        sub_items = list(data_root.iterdir())
        # Detect if this looks like a dataset directory (has data files, not just code)
        data_files = [f for f in sub_items if f.suffix.lower() in
                     {".csv", ".tsv", ".json", ".jsonl", ".parquet", ".h5", ".hdf5",
                      ".npy", ".npz", ".pkl", ".txt", ".jpg", ".png"}]
        if data_files:
            datasets.append({
                "id": _make_dataset_id(data_root.name),
                "location": str(data_root),
                "discovery_method": "directory_scan",
                "loader_function": None,
                "related_functions": [],
            })
            return datasets

        # Check for known split subdirectories
        sub_names = {d.name.lower() for d in sub_items if d.is_dir()}
        if sub_names & {"train", "val", "validation", "test"}:
            datasets.append({
                "id": _make_dataset_id(data_root.name),
                "location": str(data_root),
                "discovery_method": "directory_scan",
                "loader_function": None,
                "related_functions": [],
            })
            return datasets

        # Recurse into subdirectories that look like datasets
        for sub in sub_items:
            if sub.is_dir() and not sub.name.startswith(".") and sub.name != "__pycache__":
                sub_files = list(sub.glob("*"))
                data_files = [f for f in sub_files if f.is_file() and f.suffix.lower() in
                             {".csv", ".tsv", ".json", ".jsonl", ".parquet", ".txt"}]
                if len(data_files) >= 1:
                    datasets.append({
                        "id": _make_dataset_id(sub.name),
                        "location": str(sub),
                        "discovery_method": "directory_scan",
                        "loader_function": None,
                        "related_functions": [],
                    })

    elif data_root.is_file():
        datasets.append({
            "id": _make_dataset_id(data_root.stem),
            "location": str(data_root),
            "discovery_method": "user_provided",
            "loader_function": None,
            "related_functions": [],
        })

    return datasets


def _discover_datasets_from_code(wm: WorkingMemory, ctx: PipelineContext) -> list[dict]:
    """Find dataset references in code (DataLoader, Dataset classes)."""
    datasets: list[dict] = []
    code_functions = wm.get_collection("code_functions")
    code_classes = wm.get_collection("code_classes")

    # Look for DataLoader, Dataset, data loading related functions
    data_keywords = ["dataloader", "dataset", "load_data", "get_data",
                     "read_data", "fetch_data", "prepare_data"]

    for qname, func in code_functions.items():
        name_lower = func.get("name", "").lower()
        doc_lower = (func.get("docstring_preview") or "").lower()

        matched = False
        for kw in data_keywords:
            if kw in name_lower or kw in doc_lower:
                matched = True
                break

        if matched:
            # Try to find the actual data path from the function body
            module_path = func.get("module", "")
            if module_path:
                full_path = ctx.code_root / module_path
                if full_path.exists():
                    source = full_path.read_text(encoding="utf-8", errors="replace")
                    paths = _extract_data_paths_from_source(source)
                    for p in paths:
                        data_path = ctx.code_root / p
                        if data_path.exists():
                            datasets.append({
                                "id": _make_dataset_id(data_path.stem),
                                "location": str(data_path),
                                "discovery_method": "code_trace",
                                "loader_function": qname,
                                "related_functions": [qname],
                            })

    return datasets


def _extract_data_paths_from_source(source: str) -> list[str]:
    """Extract data file/directory paths from source code using simple regex."""
    import re

    paths: list[str] = []
    # Match string literals that look like paths to data files
    patterns = [
        re.compile(r'["\']([^"\']*\.(?:csv|tsv|json|jsonl|parquet|h5|hdf5|npz|npy|pkl|txt))["\']'),
        re.compile(r'["\']([^"\']*/?data/[^"\']*)["\']'),
        re.compile(r'["\']([^"\']*/?datasets?/[^"\']*)["\']'),
        re.compile(r'["\']([^"\']*\.(?:jpg|png|jpeg|gif))["\']'),
    ]
    for pat in patterns:
        for m in pat.finditer(source):
            paths.append(m.group(1))
    return paths


def _run_llm_dataset_descriptions(llm, wm: WorkingMemory, ctx: PipelineContext) -> None:
    """Use LLM to generate human-readable dataset descriptions."""
    dataset_specs = wm.get_collection("dataset_specs")
    if not dataset_specs:
        return

    # Build a compact summary for the LLM
    summary_parts = []
    for ds_id, ds_spec in list(dataset_specs.items())[:5]:
        summary_parts.append(f"Dataset {ds_id}:")
        summary_parts.append(f"  Location: {ds_spec.get('location', '?')}")
        summary_parts.append(f"  Format: {ds_spec.get('format', '?')}")
        summary_parts.append(f"  Columns: {ds_spec.get('schema_', {}).get('columns', [])}")
        summary_parts.append(f"  Samples: {ds_spec.get('stats', {}).get('num_samples', '?')}")
        summary_parts.append(f"  Splits: {ds_spec.get('splits', {})}")
        samples = ds_spec.get("sample_rows", [])[:3]
        if samples:
            summary_parts.append(f"  Sample: {json.dumps(samples[:2], ensure_ascii=False)[:300]}")
        summary_parts.append("")

    if not summary_parts:
        return

    system_prompt = """You are a dataset analyst. For each dataset described, provide:
1. A one-line description of what the dataset contains.
2. The likely task(s) it supports (classification, generation, retrieval, etc.).
3. Any notable characteristics (class imbalance, multi-modal, multilingual, etc.).

Output ONLY valid JSON:
{"descriptions": [{"id": "DS_0001", "description": "...", "task": "...", "characteristics": [...]}]}"""

    user_prompt = f"Describe these datasets:\n\n{''.join(summary_parts)}"

    llm.set_step("dataset_descriptions")
    try:
        response = llm.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=2048,
        )
    except Exception:
        return

    for desc in response.get("descriptions", []):
        ds_id = desc.get("id", "")
        if ds_id and wm.get_node("dataset_specs", ds_id):
            wm.upsert("dataset_specs", ds_id, {
                "description": desc.get("description", ""),
            }, step="dataset_analysis_llm", merge_strategy="recurse")


def _make_dataset_id(name: str) -> str:
    """Create a clean dataset ID from a name."""
    import re
    name = name.replace(" ", "_").replace("-", "_")
    name = re.sub(r"[^\w]", "", name)
    return name.lower()[:50]


def _save_dataset_summary(output_dir: Path, specs: dict) -> None:
    """Save a readable dataset summary."""
    lines = ["=" * 70, "DATASET ANALYSIS SUMMARY", "=" * 70, ""]
    for ds_id, spec in specs.items():
        lines.append(f"## {ds_id}")
        lines.append(f"  Location: {spec.get('location', '?')}")
        lines.append(f"  Format: {spec.get('format', '?')}")
        lines.append(f"  Samples: {spec.get('stats', {}).get('num_samples', '?')}")
        lines.append(f"  Splits: {spec.get('splits', {})}")
        lines.append(f"  Columns: {spec.get('schema_', {}).get('columns', [])}")
        lines.append(f"  Discovery: {spec.get('discovery_method', '?')}")
        lines.append("")

    (output_dir / "dataset_summary.txt").write_text("\n".join(lines), encoding="utf-8")
