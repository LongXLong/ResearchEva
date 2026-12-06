"""Lightweight, language-neutral repository index and targeted retrieval."""

from __future__ import annotations

import ast
import hashlib
import heapq
import json
import math
import re
import textwrap
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from fidelity_eva import import_resolution
from fidelity_eva.repo_scan import DATA_FILE_SUFFIXES
from fidelity_eva.repository_scope import (
    is_owned_callable_component, is_owned_source_component, is_test_path,
)
from fidelity_eva.source_evidence import source_excerpt, source_excerpt_with_ranges, source_statement_plan
from fidelity_eva.system_ir import (
    CodeComponent, CodeProcessRelation, FlowMapping, FunctionMapping,
    PaperFunction, RepositoryIndex, RetrievedCodeSource,
    REVIEW_MATERIAL_ROLES, SystemDescription, SystemEvidence, _string, _strings,
)


def _callable_component(file_info: Any, callable_info: Any) -> tuple[CodeComponent, SystemEvidence]:
    """Keep symbol identity and evidence consistent during indexing and expansion."""
    path = str(getattr(file_info, "path", ""))
    symbol = str(getattr(callable_info, "qualified_name", ""))
    start = int(getattr(callable_info, "start_line", 0) or 0)
    end = int(getattr(callable_info, "end_line", 0) or 0)
    symbol_id = str(getattr(callable_info, "symbol_id", ""))
    component_id = "CC_" + _short_hash(f"{path}\0{symbol}\0{start}\0{symbol_id}")
    facts = getattr(file_info, 'analysis_data', {})
    parsed = next((u for u in facts.get('units', []) if u.get('declared_symbol', u['symbol']) == symbol and u['line'] == start), None)
    if parsed:
        from fidelity_eva.repository_analysis.engine import digest
        component_id = 'CA_' + digest(f"{path}\0{parsed['symbol']}\0{parsed['kind']}\0{start}")
    evidence_id = "CE_" + _short_hash(f"definition\0{component_id}")
    inputs = _strings(getattr(callable_info, "inputs", []))
    component = CodeComponent(
        component_id=component_id, path=path, symbol=symbol,
        kind=str(getattr(callable_info, "kind", "function")),
        start_line=start, end_line=end,
        signature=f"{symbol}({', '.join(inputs)})",
        summary=str(getattr(callable_info, "docstring", "")),
        inputs=inputs, calls=_strings(getattr(callable_info, "calls", [])),
        decorators=_strings(getattr(callable_info, "decorators", [])),
        is_entry_candidate=_callable_is_entry(file_info, callable_info),
        vendored_root=str(getattr(file_info, "vendored_root", "")),
        evidence_ids=[evidence_id], source_role="test" if _test_path(path) else "source",
        control_flow=list(getattr(callable_info, "control_flow", [])),
    )
    source_window = str(getattr(callable_info, "source_window", ""))
    evidence = SystemEvidence(
        evidence_id=evidence_id, kind="source_definition",
        locator=f"{path}:{symbol}:{start}-{end}",
        claim=f"Repository scanner detected a {component.kind} declaration; behavior still requires source review.",
        source_hash=hashlib.sha256(source_window.encode("utf-8")).hexdigest() if source_window else "",
        directly_observed=False,
    )
    return component, evidence


def build_repository_index(snapshot: Any, *, max_callable_components: int = 300_000) -> RepositoryIndex:
    """Create a bounded, language-neutral symbol and static-call index.

    Calls are hypotheses derived from scanner call sites, not execution facts.
    Name-only, multiply resolved, and scanner-truncated connections are kept as
    ambiguous/unresolved metadata so absence from this graph is never silently
    treated as proof that a feature is missing.
    """
    root = Path(str(getattr(snapshot, "root", ""))).resolve()
    files = list(getattr(snapshot, "files", []))
    for info in files:
        info.path = str(info.path).replace('\\', '/')
    ordered_files = sorted(
        files,
        key=lambda item: (
            bool(_test_path(str(getattr(item, "path", ""))) or getattr(item, "vendored_root", "")),
            0 if getattr(item, "entry_kind", "") == "primary" else
            1 if getattr(item, "entry_kind", "") == "secondary" else
            2 if getattr(item, "is_core_candidate", False) else 3,
            str(getattr(item, "path", "")).casefold(),
        ),
    )
    chosen: list[tuple[Any, Any]] = []
    omitted = 0
    indexed_paths: set[str] = set()
    for file_info in ordered_files:
        for callable_info in getattr(file_info, "callables", []):
            if len(chosen) >= max_callable_components:
                omitted += 1
                continue
            chosen.append((file_info, callable_info))
            indexed_paths.add(str(getattr(file_info, "path", "")))

    components: list[CodeComponent] = []
    evidence: list[SystemEvidence] = []
    info_by_id: dict[str, Any] = {}
    component_by_id: dict[str, CodeComponent] = {}
    file_entry_ids: dict[str, str] = {}

    for file_info, callable_info in chosen:
        component, definition = _callable_component(file_info, callable_info)
        components.append(component)
        evidence.append(definition)
        component_by_id[component.component_id] = component
        info_by_id[component.component_id] = callable_info

    # Represent entry/config/document paths as metadata nodes. They aid routing
    # and scope checks but are explicitly not source behavior evidence.
    for file_info in ordered_files:
        path = str(getattr(file_info, "path", ""))
        is_entry = bool(getattr(file_info, "is_entry_candidate", False)) and not (
            _test_path(path) or getattr(file_info, "vendored_root", "")
        )
        is_config = bool(getattr(file_info, "is_config", False))
        is_support = bool(getattr(file_info, "is_support", False))
        has_indexed_callable = path in indexed_paths
        imports = _strings(getattr(file_info, "import_summary", []))
        artifact_refs = _strings(getattr(file_info, "artifact_refs", []))
        if not (
            is_entry or is_config or is_support or imports or artifact_refs
            or getattr(file_info, "read_truncated", False) or getattr(file_info, "parse_error", "")
            or Path(path).suffix.casefold() in {".html", ".htm", ".jinja", ".jinja2", ".js", ".mjs"}
            or not has_indexed_callable and bool(getattr(file_info, "language", ""))
        ):
            continue
        role = "test" if _test_path(path) else "entry_candidate" if is_entry else "configuration" if is_config else "documentation" if is_support else "source_file"
        component_id = "CF_" + _short_hash(path)
        evidence_id = "CE_" + _short_hash(f"file-fact\0{path}")
        components.append(CodeComponent(
            component_id=component_id,
            path=path,
            kind="file",
            is_entry_candidate=is_entry,
            vendored_root=str(getattr(file_info, "vendored_root", "")),
            evidence_ids=[evidence_id],
            source_role=role,
        ))
        evidence.append(SystemEvidence(
            evidence_id=evidence_id,
            kind="repository_fact",
            locator=path,
            claim=f"Scanner classified this repository path as {role}; this does not prove implementation behavior.",
            directly_observed=False,
        ))
        if is_entry:
            file_entry_ids[path] = component_id

    metadata = [f"indexed {len(chosen)} callable symbols from {len(files)} scanned files"]
    if omitted:
        metadata.append(f"callable component cap omitted {omitted} symbols; their absence is not evidence of missing functionality")
    vendored_count = sum(1 for file_info, _ in chosen if getattr(file_info, "vendored_root", ""))
    if vendored_count:
        metadata.append(
            f"{vendored_count} of {len(chosen)} indexed callable symbols are in-repo "
            "third-party/library code the project does not own; they stay indexed but "
            "rank below project code, and behavior found only there is a dependency, "
            "not the project's implementation"
        )
    if bool(getattr(snapshot, "scan_truncated", False)):
        metadata.append(f"repository scan omitted {int(getattr(snapshot, 'omitted_file_count', 0) or 0)} low-priority files")
    if any(getattr(item, "source_window_truncated", False) for _, item in chosen):
        metadata.append("some callable evidence windows were truncated; targeted source retrieval is required before behavior judgments")
    truncated_files = [item for item in files if getattr(item, "read_truncated", False)]
    if truncated_files:
        metadata.append(f"scanner byte limits truncated {len(truncated_files)} files; symbols beyond their read prefixes remain unknown")

    fingerprint_rows = []
    for item in sorted(files, key=lambda value: str(getattr(value, "path", "")).casefold()):
        rel_path = str(getattr(item, "path", ""))
        try:
            target = (root / rel_path).resolve()
            if target != root and root not in target.parents:
                continue
            stat = target.stat()
            fingerprint_rows.append(f"{rel_path}\0{stat.st_size}\0{stat.st_mtime_ns}")
        except OSError:
            fingerprint_rows.append(f"{rel_path}\0unstatable")
    repository_hash = hashlib.sha256("\n".join(fingerprint_rows).encode("utf-8")).hexdigest()
    if fingerprint_rows:
        metadata.append("repository_hash uses scanned paths, byte sizes, and modification times; target source hashes are attached when source is retrieved")
    file_roles = {
        str(getattr(item, "path", "")): _repo_file_role(item)
        for item in ordered_files
    }
    import_references = [
        {"path": str(getattr(item, "path", "")), "imports": _strings(getattr(item, "import_summary", []))}
        for item in ordered_files if getattr(item, "import_summary", [])
    ]
    artifact_references = [
        {"path": str(getattr(item, "path", "")), "references": _strings(getattr(item, "artifact_refs", []))}
        for item in ordered_files if getattr(item, "artifact_refs", [])
    ]
    metadata.append("import and artifact references are routing hints; they are not treated as proof of runtime reads, writes, or execution")
    repository = RepositoryIndex(
        root=str(root),
        repository_hash=repository_hash,
        files=[str(getattr(item, "path", "")) for item in ordered_files],
        file_roles=file_roles,
        import_references=import_references,
        artifact_references=artifact_references,
        entry_component_ids=[file_entry_ids[path] for path in sorted(file_entry_ids)],
        components=components,
        evidence=evidence,
        scan_limits=metadata,
    )
    from fidelity_eva.repository_analysis.engine import collect_files, analyze_repository
    analysis_files = collect_files(snapshot)
    if not analysis_files:
        _extend_static_call_candidates(repository, info_by_id, component_by_id)
    repository.file_scan_metadata = {
        str(getattr(item, "path", "")): {
            "language": str(getattr(item, "language", "")),
            "source_role": _repo_file_role(item),
            "vendored_root": str(getattr(item, "vendored_root", "")),
            "bytes_read": int(getattr(item, "bytes_read", 0)),
            "file_size": int(getattr(item, "file_size", getattr(item, "size", 0))),
            "read_truncated": bool(getattr(item, "read_truncated", False)),
            "parse_error": str(getattr(item, "parse_error", "")),
            "read_error": str(getattr(item, "read_error", "")),
            "lines_read": int(getattr(item, "lines_read", 0)),
        } for item in files
    }
    _extend_import_relations(repository, files)
    if not analysis_files:
        _entry_referenced_sources(repository, files)
        _extend_public_api_uncertainty(repository, files)
    repository.analysis_component_limit = max_callable_components
    analyze_repository(repository, analysis_files)
    # analyze_repository prunes evidence rows nothing references, but later
    # finalization steps in this module append again (file-level rows, entry
    # rows): measured on LLM2CLIP, 32 orphan rows with 184 extra copies survived
    # the in-engine prune that way and the validator rejected them as duplicate
    # ids. One final prune at the construction boundary, so every caller of this
    # builder returns a self-consistent index.
    #
    # Relations hold evidence too, and pruning without them deleted the rows that
    # code-relation citations point at: the validator then reported "code relation
    # CR_x: unknown evidence CE_y" for 268 rows across four runs and invalidated
    # every one of them. Keep anything a component or a relation still cites.
    referenced = ({eid for component in repository.components for eid in component.evidence_ids}
                  | {eid for relation in repository.relations for eid in relation.evidence_ids})
    if len(referenced) != len(repository.evidence):
        repository.evidence = [e for e in repository.evidence if e.evidence_id in referenced]
    # A relation must name two components that exist. The indexer gives a callable
    # whose source the parser did not produce a unit for an id of its own ("CC_"),
    # and rebuilding a refreshed path from its units replaces those rows with "CA_"
    # ones. A call relation created against the earlier id then names a component
    # that no longer exists, and the validator rejects the run outright ("code
    # relation CR_x: unknown target component CC_y"), which is how four GeoVisA11y
    # runs landed invalid. The returned index must be self-consistent for every
    # caller, so drop the dangling edges here rather than trusting each producer.
    prune_dangling_relations(repository)
    return repository


def _public_export_symbols(file_info: Any) -> tuple[list[str], bool]:
    """Bind small, explicit JS export forms to this module's scanned callables.

    A declared public module whose complete source window is unavailable keeps
    all its indexed callables uncertain. This is limited to that module and
    cannot certify either a call or an entry point.
    """
    from fidelity_eva.repo_scan import _JS_NOISE_PATTERN, _js_brace_span, _mask_scan_noise

    callables = list(getattr(file_info, "callables", []) or [])
    definitions = [item for item in callables if getattr(item, "kind", "") != "module"
                   and getattr(item, "qualified_name", "")]
    module = next((item for item in callables if getattr(item, "kind", "") == "module"), None)
    text = str(getattr(file_info, "excerpt", "") or "")
    complete = not bool(getattr(file_info, "read_truncated", False))
    if module is not None and getattr(module, "source_window", ""):
        if not getattr(module, "source_window_truncated", False):
            text = module.source_window
        else:
            complete = False
    lines_read = int(getattr(file_info, "lines_read", 0) or 0)
    if lines_read and len(text.splitlines()) < lines_read:
        complete = False
    if definitions and not text:
        complete = False
    if not complete:
        return sorted({item.qualified_name for item in definitions}), False

    cleaned = _mask_scan_noise(text, _JS_NOISE_PATTERN)
    depths, depth = [], 0
    for char in cleaned:
        depths.append(depth)
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
    names: set[str] = set()
    class_ranges: list[tuple[int, int]] = []
    identifier = r"[A-Za-z_$][\w$]*"

    def exported_class(start: int) -> None:
        span = _js_brace_span(cleaned, start)
        if span is not None:
            class_ranges.append((cleaned.count("\n", 0, start) + 1,
                                 cleaned.count("\n", 0, span[1]) + 1))

    declarations = re.compile(
        rf"\bexport\s+(?:default\s+)?(?:async\s+)?"
        rf"(?P<kind>function\s*\*?|class|const|let|var)\s+(?P<name>{identifier})")
    for match in declarations.finditer(cleaned):
        if depths[match.start()] != 0:
            continue
        names.add(match.group("name"))
        if match.group("kind") == "class":
            exported_class(match.start())
    for match in re.finditer(rf"\bexport\s+default\s+(?P<name>{identifier})\s*(?:;|$)", cleaned):
        if depths[match.start()] == 0:
            names.add(match.group("name"))
    for match in re.finditer(r"\bexport\s*\{(?P<bindings>[^{}]*)\}\s*(?!from\b)", cleaned):
        if depths[match.start()] != 0 or re.match(r"\s*from\b", cleaned[match.end():]):
            continue
        names.update(binding.group(1) for part in match.group("bindings").split(",")
                     if (binding := re.match(rf"\s*({identifier})(?:\s+as\s+{identifier})?\s*$", part)))

    # CommonJS direct assignments and literal export objects bind only names
    # already defined in this file. Unknown expressions never invent symbols.
    assignment = re.compile(rf"\b(?P<lhs>(?:module\.)?exports(?:\.{identifier})?)\s*=\s*(?P<rhs>[^;\n]*)")
    for match in assignment.finditer(cleaned):
        if depths[match.start()] != 0:
            continue
        lhs, rhs = match.group("lhs"), match.group("rhs").strip()
        names.add(lhs)
        if re.fullmatch(identifier, rhs):
            names.add(rhs)
        elif rhs.startswith("{"):
            for part in rhs.strip("{} ").split(","):
                binding = re.fullmatch(rf"\s*(?:{identifier}\s*:\s*)?({identifier})\s*", part)
                if binding:
                    names.add(binding.group(1))
    # A named class exported by a separate ES/CommonJS binding exposes its
    # methods, even though the lightweight JS scanner stores method leaf names.
    for match in re.finditer(rf"\bclass\s+(?P<name>{identifier})\b", cleaned):
        if depths[match.start()] == 0 and match.group("name") in names:
            exported_class(match.start())
    return sorted({item.qualified_name for item in definitions
                   if item.qualified_name in names
                   or any(start <= item.start_line <= end for start, end in class_ranges)}), True


def _extend_public_api_uncertainty(repository: RepositoryIndex, files: Iterable[Any]) -> int:
    """Keep declared package exports' external activation unknown, never live.

    Ordinary internal ES exports and package ``bin`` declarations do not widen
    this scope. Retained scanner metadata allows a targeted source or manifest
    refresh to rebuild the same guard against the complete merged index.
    """
    metadata = repository.file_scan_metadata
    for file_info in files:
        path = str(getattr(file_info, "path", "")).replace("\\", "/")
        record = metadata.setdefault(path, {})
        if Path(path).name == "package.json":
            record["public_package_targets"] = []
            if not is_owned_source_component({"path": path, "source_role": "configuration",
                                              "vendored_root": getattr(file_info, "vendored_root", "")}):
                continue
            try:
                manifest = json.loads(str(getattr(file_info, "excerpt", "") or ""))
            except (TypeError, ValueError):
                continue
            if not isinstance(manifest, dict):
                continue
            targets: list[str] = []

            def literal_targets(value: Any) -> None:
                if isinstance(value, str) and value and "*" not in value:
                    targets.append(value)
                elif isinstance(value, dict):
                    for nested in value.values():
                        literal_targets(nested)
                elif isinstance(value, list):
                    for nested in value:
                        literal_targets(nested)

            for field in ("main", "module", "exports"):
                literal_targets(manifest.get(field))
            record["public_package_targets"] = list(dict.fromkeys(targets))
        elif str(getattr(file_info, "language", "")) in {"JavaScript", "TypeScript"}:
            symbols, complete = _public_export_symbols(file_info)
            record["public_export_symbols"] = symbols
            record["public_export_scan_complete"] = complete
    known_paths = {str(path).replace("\\", "/") for path in repository.files}
    public_paths: dict[str, list[str]] = {}
    for manifest_path, record in metadata.items():
        for target in record.get("public_package_targets", []):
            specifier = target if target.startswith(".") else "./" + target
            for path in import_resolution.target_candidates(specifier, "TypeScript", known_paths, manifest_path):
                public_paths.setdefault(path, []).append(manifest_path)
    repository.unresolved_calls = [row for row in repository.unresolved_calls
                                  if row.get("registration_callee") != "external_export"]
    added = 0
    for component in repository.components:
        component_path = component.path.replace("\\", "/")
        if not is_owned_callable_component(component) or component_path not in public_paths:
            continue
        if component.symbol not in metadata.get(component_path, {}).get("public_export_symbols", []):
            continue
        repository.unresolved_calls.append({
            "source_component_id": component.component_id, "path": component.path,
            "source_role": component.source_role, "vendored_root": component.vendored_root,
            "callee": component.symbol, "line": component.start_line,
            "kind": "unresolved_registration", "registration_callee": "external_export",
            "manifest_paths": sorted(set(public_paths[component_path])),
            "reason": "declared package API may be activated by external consumers",
        })
        added += 1
    return added


def _entry_referenced_sources(repository: Any, files: Iterable[Any]) -> int:
    """Add scoped, literal module-load edges recorded by the scanner.

    The historical entry-string heuristic is intentionally replaced: a quoted
    filename does not establish execution. Each load site belongs to a module
    or named callable, and targets only loaded module top-level units.
    Reachability of the source controls whether the load becomes reachable.
    """
    from fidelity_eva.repository_scope import is_owned_source_component

    components = [component for component in repository.components
                  if is_owned_source_component(component)]
    source_by_key = {
        (str(component.path).replace("\\", "/"), str(component.symbol or ""),
         int(component.start_line or 0)): component
        for component in components
    }
    for file_info in files:
        path = str(getattr(file_info, "path", "")).replace("\\", "/")
        language = str(getattr(file_info, "language", ""))
        for callable_info in getattr(file_info, "callables", []) or []:
            source = source_by_key.get((
                path, str(getattr(callable_info, "qualified_name", "") or ""),
                int(getattr(callable_info, "start_line", 0) or 0),
            ))
            if source is None:
                continue
            for site in getattr(callable_info, "call_sites", []) or []:
                if not isinstance(site, dict) or site.get("kind") not in {"module_import", "runtime_load"}:
                    continue
                for value in _strings(site.get("literal_runtime_modules", [])):
                    repository.unresolved_calls.append({
                        "source_component_id": source.component_id, "callee": value[:120],
                        "module_specifier": value, "line": str(site.get("line", "")),
                        "path": path, "kind": str(site.get("kind", "")),
                        "runtime_loader": str(site.get("runtime_loader", "")),
                        "language": language,
                    })
    return _resolve_module_load_candidates(repository)


def _resolve_module_load_candidates(repository: Any) -> int:
    """Resolve retained scoped loads after initial or incremental indexing.

    These records never enter the ordinary name-only function resolver. Missing
    module units remain unresolved so a later scan can add the precise edges.
    """
    from fidelity_eva.repository_scope import is_owned_source_component

    owned = {component.component_id: component for component in repository.components
             if is_owned_source_component(component)}
    module_unit = {
        str(component.path).replace("\\", "/"): component.component_id
        for component in owned.values() if component.kind == "module" and not component.symbol
    }
    owned_paths = {str(component.path).replace("\\", "/") for component in owned.values()}
    # Resolve against the complete scan before filtering scope. Removing an
    # excluded/omitted first target could incorrectly select a weaker shadow.
    known_paths = {str(path).replace("\\", "/") for path in repository.files}
    known_paths.update(str(component.path).replace("\\", "/") for component in repository.components)
    existing = {(relation.source_component_id, relation.target_component_id, relation.kind)
                for relation in repository.relations}
    remaining = []
    retained = set()
    added = 0

    def retain(row: dict[str, Any]) -> None:
        key = (row.get("source_component_id"), row.get("module_specifier", row.get("callee")),
               row.get("line"), row.get("kind"), row.get("runtime_loader"), row.get("target_path"))
        if key not in retained:
            retained.add(key)
            remaining.append(row)

    for row in repository.unresolved_calls:
        if row.get("kind") not in {"module_import", "runtime_load"}:
            remaining.append(row)
            continue
        source = owned.get(str(row.get("source_component_id", "")))
        if source is None or source.kind == "file":
            retain(row)
            continue
        path = str(source.path).replace("\\", "/")
        language = str(row.get("language", ""))
        value = str(row.get("module_specifier", row.get("callee", "")))
        loader = str(row.get("runtime_loader", ""))
        specifier = value
        if language in {"JavaScript", "TypeScript"} and loader in {"Worker", "importScripts"}:
            # These APIs take relative URLs; bare require/import names packages.
            if not specifier.startswith((".", "/", "\\")) and ":" not in specifier:
                specifier = "./" + specifier
        targets = import_resolution.execution_targets(specifier, language, known_paths, path)
        if not targets:
            retain({**row, "reason": "module-load path names no eligible indexed source"})
            continue
        for target_path in targets:
            target_id = module_unit.get(target_path)
            if not target_id:
                reason = ("module-load target has no indexed executable module unit"
                          if target_path in owned_paths else
                          "module-load path names no eligible indexed source")
                retain({**row, "target_path": target_path, "reason": reason})
                continue
            if target_id == source.component_id or (source.component_id, target_id, "calls") in existing:
                continue
            existing.add((source.component_id, target_id, "calls"))
            resolution = ("static_module_import" if row.get("kind") == "module_import"
                          else "static_runtime_load")
            line = str(row.get("line", ""))
            evidence_id = "CE_" + _short_hash(f"module-load\0{source.component_id}\0{target_id}\0{line}")
            repository.evidence.append(SystemEvidence(
                evidence_id=evidence_id, kind="import_statement", locator=f"{path}:{line}",
                claim=(f"Scanner recorded {loader or 'import'} of {value!r} "
                       f"inside {source.symbol or '<module>'}; target is a loaded module unit."),
                directly_observed=False,
            ))
            repository.relations.append(CodeProcessRelation(
                relation_id="CR_" + _short_hash(f"module-load\0{source.component_id}\0{target_id}"),
                source_component_id=source.component_id, target_component_id=target_id,
                kind="calls", evidence_ids=[evidence_id], resolution=resolution,
            ))
            added += 1
    repository.unresolved_calls = remaining
    return added


def _extend_import_relations(repository: Any, files: Iterable[Any]) -> int:
    """Keep import summaries as routing dependencies, never execution proof.

    Import summaries lack scope and mix runtime imports with compile-time name
    binding/includes. Only scoped scanner load sites add execution edges in
    _entry_referenced_sources.
    """
    from fidelity_eva.repository_scope import is_owned_source_component

    files = list(files)
    components = [component for component in repository.components
                  if is_owned_source_component(component)]
    module_unit = {
        str(component.path).replace("\\", "/"): component.component_id
        for component in components if component.kind == "module" and not component.symbol
    }
    file_component = {
        str(component.path).replace("\\", "/"): component.component_id
        for component in components if component.kind == "file"
    }
    known_paths = {str(getattr(item, "path", "")).replace("\\", "/") for item in files}
    existing = {(relation.source_component_id, relation.target_component_id, relation.kind)
                for relation in repository.relations}
    added = 0
    for file_info in files:
        source_path = str(getattr(file_info, "path", "")).replace("\\", "/")
        source_id = module_unit.get(source_path) or file_component.get(source_path)
        if source_id is None:
            continue
        language = str(getattr(file_info, "language", ""))
        for value in getattr(file_info, "import_summary", []) or []:
            targets = import_resolution.target_candidates(value, language, known_paths, source_path)
            # A stronger resolved target that was omitted from the index must
            # not be replaced by a weaker suffix/package guess.
            target_path = targets[0] if targets else ""
            target_id = module_unit.get(target_path) or file_component.get(target_path)
            if target_id is None or target_id == source_id:
                continue
            if (source_id, target_id, "depends_on") in existing:
                continue
            existing.add((source_id, target_id, "depends_on"))
            evidence_id = "CE_" + _short_hash(f"import-ref\0{source_path}\0{target_path}")
            repository.evidence.append(SystemEvidence(
                evidence_id=evidence_id, kind="import_statement", locator=source_path,
                claim=f"Scanner import summary names {value!r}; this is a routing dependency.",
                directly_observed=False,
            ))
            repository.relations.append(CodeProcessRelation(
                relation_id="CR_" + _short_hash(f"import-ref\0{source_id}\0{target_id}"),
                source_component_id=source_id, target_component_id=target_id,
                kind="depends_on", evidence_ids=[evidence_id], resolution="static_import_reference",
            ))
            added += 1
    return added


def prune_dangling_relations(repository: RepositoryIndex) -> int:
    """Drop relations that name a component the index no longer holds.

    Two paths can leave one behind. Rebuilding the index gives a callable whose
    source the parser produced no unit for an id of its own ("CC_"), and refreshing
    that path replaces the row with a "CA_" one, so a relation created against the
    earlier id names nothing. And ``merge_targeted_scan`` removes the components of
    every refreshed path while filtering the surviving relations by source only, so
    an edge into a removed component survived the merge. Either way the validator
    rejects the whole run ("code relation CR_x: unknown target component CC_y"),
    which is how GeoVisA11y's four runs landed invalid twice. Returns how many were
    dropped.
    """
    present = {component.component_id for component in repository.components}
    kept = [relation for relation in repository.relations
            if relation.source_component_id in present and relation.target_component_id in present]
    dropped = len(repository.relations) - len(kept)
    if dropped:
        repository.relations = kept
    return dropped


def merge_targeted_scan(repository: RepositoryIndex, snapshot: Any, *, max_symbols: int = 2000) -> dict[str, Any]:
    """Merge a bounded file scan while preserving previously referenced IDs."""
    if repository.analysis_version:
        from fidelity_eva.repository_analysis.engine import collect_files, analyze_repository
        before = {c.component_id for c in repository.components}
        partial = build_repository_index(snapshot, max_callable_components=max_symbols)
        repository.file_roles.update(partial.file_roles)
        repository.file_scan_metadata.update(partial.file_scan_metadata)
        repository.files = sorted(set(repository.files) | set(partial.files))
        changed = collect_files(snapshot)
        # Replace all facts for changed paths, then use the same resolver.
        repository.analysis_files.update(changed)
        for deleted in getattr(snapshot, "deleted_paths", []):
            repository.analysis_files.pop(deleted, None)
            repository.file_roles.pop(deleted, None)
            repository.file_scan_metadata.pop(deleted, None)
            repository.files = [p for p in repository.files if p != deleted]
        paths = set(changed) | set(getattr(snapshot, "deleted_paths", []))
        changed_ids = {c.component_id for c in repository.components if c.path in paths}
        repository.components = [c for c in repository.components if c.path not in paths]
        repository.components.extend(partial.components)
        repository.relations = [r for r in repository.relations
                                if r.source_component_id not in changed_ids
                                and r.target_component_id not in changed_ids]
        repository.relations.extend(r for r in partial.relations if r.kind not in {'calls', 'routes_to'})
        partial_evidence = {e.evidence_id: e for e in partial.evidence}
        repository.evidence = [e for e in repository.evidence if e.evidence_id not in partial_evidence]
        repository.evidence.extend(partial_evidence.values())
        for field in ("import_references", "artifact_references"):
            setattr(repository, field, [r for r in getattr(repository, field) if r.get("path") not in paths] + getattr(partial, field))
        analyze_repository(repository)
        prune_dangling_relations(repository)
        after = {c.component_id for c in repository.components}
        return dict(candidate_only=True, component_ids=sorted(after), added_component_ids=sorted(after - before),
                    refreshed_component_ids=sorted(before & after), symbol_count=len(after), omitted_symbol_count=repository.analysis_coverage.get("omitted_components", 0),
                    file_scan_metadata=partial.file_scan_metadata)
    max_symbols = max(0, min(int(max_symbols), 12_000))
    partial = build_repository_index(snapshot, max_callable_components=max_symbols)
    old_by_key = {(component.path, component.symbol, component.start_line): component
                  for component in repository.components if not is_file_component(component)}
    old_files = {component.path: component for component in repository.components if is_file_component(component)}
    old_ids = {component.component_id for component in repository.components}
    remapped_ids = {}
    replacements = {}
    metadata_evidence = {}
    evidence_by_id = {evidence.evidence_id: evidence for evidence in partial.evidence}
    for component in partial.components:
        original_evidence_ids = component.evidence_ids
        previous = (old_files.get(component.path) if is_file_component(component) else
                    old_by_key.get((component.path, component.symbol, component.start_line)))
        original_id = component.component_id
        if previous is not None:
            component = replace(component, component_id=previous.component_id,
                                evidence_ids=previous.evidence_ids or component.evidence_ids,
                                vendored_root=previous.vendored_root or component.vendored_root)
            if is_file_component(previous):
                component = replace(component, kind=previous.kind, symbol=previous.symbol)
        else:
            owner = next((item for item in repository.components if item.path == component.path and item.vendored_root), None)
            if owner is not None:
                component.vendored_root = owner.vendored_root
        remapped_ids[original_id] = component.component_id
        replacements[component.component_id] = component
        for index, evidence_id in enumerate(original_evidence_ids):
            evidence = evidence_by_id.get(evidence_id)
            if evidence is not None:
                stable_id = component.evidence_ids[min(index, len(component.evidence_ids) - 1)]
                metadata_evidence[stable_id] = replace(evidence, evidence_id=stable_id)
    repository.components = [replacements.get(item.component_id, item) for item in repository.components]
    repository.components.extend(item for identifier, item in replacements.items() if identifier not in old_ids)
    repository.evidence = [metadata_evidence.get(item.evidence_id, item) for item in repository.evidence]
    previous_evidence_ids = {item.evidence_id for item in repository.evidence}
    repository.evidence.extend(item for identifier, item in metadata_evidence.items() if identifier not in previous_evidence_ids)
    refreshed = {identifier for identifier, component in replacements.items() if not is_file_component(component)}
    repository.relations = [relation for relation in repository.relations if relation.source_component_id not in refreshed]
    repository.unresolved_calls = [row for row in repository.unresolved_calls if row.get("source_component_id") not in refreshed]
    infos = {}
    for file_info in getattr(snapshot, "files", []):
        for callable_info in getattr(file_info, "callables", []):
            component, _evidence = _callable_component(file_info, callable_info)
            identifier = remapped_ids.get(component.component_id)
            if identifier in refreshed:
                infos[identifier] = callable_info
    by_id = {component.component_id: component for component in repository.components}
    _extend_static_call_candidates(repository, infos, by_id)
    new_components = {identifier: item for identifier, item in replacements.items() if identifier not in old_ids}
    _resolve_new_targets(repository, new_components, by_id)
    # Newly found duplicate names invalidate a name-only unique edge. Keep it
    # visible as ambiguous rather than selecting an arbitrary new definition.
    by_leaf = {}
    for component in repository.components:
        if is_owned_callable_component(component):
            by_leaf.setdefault(component.symbol.rsplit(".", 1)[-1].casefold(), []).append(component)
    for index, relation in enumerate(repository.relations):
        target = by_id.get(relation.target_component_id)
        source = by_id.get(relation.source_component_id)
        if relation.kind != "calls" or target is None or source is None:
            continue
        matches = by_leaf.get(target.symbol.rsplit(".", 1)[-1].casefold(), [])
        local = [item for item in matches if item.path == source.path and item.symbol in source.calls]
        if len(matches) > 1 and not (len(local) == 1 and local[0].component_id == target.component_id):
            repository.relations[index] = replace(relation, resolution="static_ambiguous")
    repository.file_roles.update(partial.file_roles)
    repository.files = list(dict.fromkeys([*repository.files, *partial.files]))
    # Rebuild scoped loads against the whole merged index, not the partial
    # snapshot's target set, and retry loads whose module units were absent.
    _extend_import_relations(repository, getattr(snapshot, "files", []))
    _entry_referenced_sources(repository, getattr(snapshot, "files", []))
    repository.entry_component_ids = list(dict.fromkeys([
        *repository.entry_component_ids,
        *(remapped_ids.get(identifier, identifier) for identifier in partial.entry_component_ids),
    ]))
    metadata = getattr(repository, "file_scan_metadata", {})
    metadata.update(partial.file_scan_metadata)
    repository.file_scan_metadata = metadata
    _extend_public_api_uncertainty(repository, getattr(snapshot, "files", []))
    for field in ("import_references", "artifact_references"):
        updated = getattr(partial, field)
        paths = set(partial.files)
        setattr(repository, field, [row for row in getattr(repository, field) if row.get("path") not in paths] + updated)
    retained_count = len(refreshed)
    found_count = sum(len(getattr(item, "callables", [])) for item in getattr(snapshot, "files", []))
    record = {"candidate_only": True, "component_ids": list(replacements),
              "added_component_ids": [identifier for identifier in replacements if identifier not in old_ids],
              "refreshed_component_ids": [identifier for identifier in replacements if identifier in old_ids],
              "symbol_count": retained_count, "omitted_symbol_count": max(0, found_count - retained_count),
              "file_scan_metadata": partial.file_scan_metadata}
    repository.scan_limits.append(f"targeted rescan indexed {retained_count} symbols from {len(partial.files)} selected files; "
                                 f"{record['omitted_symbol_count']} scanned symbols omitted by its component limit")
    # Every path that appends a relation ends here, and each one can name a
    # component this merge replaced. Prune once, at the exit, so the merged index a
    # live retrieval session hands back is as self-consistent as a fresh build.
    prune_dangling_relations(repository)
    return record


def retrieve_component_source(
    repository: RepositoryIndex,
    component: CodeComponent,
    *,
    max_chars: int = 12_000,
    max_file_bytes: int = 8_000_000,
    focus_lines: set[int] | None = None,
) -> RetrievedCodeSource:
    """Safely read only the selected component's real source lines."""
    root = Path(repository.root).resolve()
    candidate = root / component.path
    result = RetrievedCodeSource(
        component_id=component.component_id,
        path=component.path,
        symbol=component.symbol,
        start_line=component.start_line,
        end_line=component.end_line,
    )
    try:
        if candidate.is_symlink():
            result.error = "source path is a symlink and is outside scanner evidence policy"
            return result
        resolved = candidate.resolve(strict=True)
        if resolved != root and root not in resolved.parents:
            result.error = "source path resolves outside the repository root"
            return result
        if not resolved.is_file():
            result.error = "source path is not a regular file"
            return result
        with resolved.open("rb") as handle:
            raw = handle.read(max(0, int(max_file_bytes)) + 1)
        if len(raw) > max_file_bytes:
            result.error = f"source file exceeds the {max_file_bytes}-byte targeted-read limit"
            return result
    except OSError as exc:
        result.error = f"source could not be read: {exc}"
        return result

    text = raw.decode("utf-8-sig", errors="replace")
    result.source_hash = hashlib.sha256(raw).hexdigest()
    lines = text.splitlines()
    boundary_unconfirmed = False
    if component.start_line > 0:
        start = max(1, component.start_line)
        end = min(len(lines), component.end_line or len(lines))
        scan_metadata = getattr(repository, "file_scan_metadata", {}).get(component.path, {})
        if scan_metadata.get("read_truncated"):
            if candidate.suffix.casefold() in {".py", ".pyw"}:
                # Prefix parsing can produce a valid but incomplete last
                # function. Recover its true boundary from this already safe,
                # byte-bounded read before describing its body as complete.
                from fidelity_eva.repo_scan import _extract_python_callables
                matches = [item for item in _extract_python_callables(text)
                           if item.qualified_name == component.symbol and item.start_line == start]
                if len(matches) == 1:
                    end = matches[0].end_line
                else:
                    boundary_unconfirmed = True
            elif end >= int(scan_metadata.get("lines_read", 0) or 0):
                boundary_unconfirmed = True
        if start > len(lines) or end < start:
            result.error = "indexed source line range no longer exists in the current file"
            return result
        window = "\n".join(lines[start - 1:end])
        result.start_line, result.end_line = start, end
    else:
        window = text
        result.start_line = 1
        result.end_line = len(lines)
    result.focus_lines = sorted(focus_lines or set())
    if candidate.suffix.casefold() in {".py", ".pyw"}:
        result.statement_ranges, result.priority_lines = source_statement_plan(window, result.start_line)
    result.text, result.truncated, result.line_ranges = source_excerpt_with_ranges(
        window,
        limit=max_chars,
        start_line=result.start_line,
        focus_lines=focus_lines,
        statement_ranges=result.statement_ranges,
        priority_lines=result.priority_lines,
    )
    result.truncated = result.truncated or boundary_unconfirmed
    return result


def inspect_placeholder_signals(
    component: CodeComponent,
    source: RetrievedCodeSource,
) -> list[str]:
    """Report cheap stub/constant-return signals without deciding fidelity."""
    if source.error or not source.text:
        return []
    signals: list[str] = []
    text = source.text
    if Path(component.path).suffix.casefold() in {".py", ".pyw"}:
        try:
            tree = ast.parse(textwrap.dedent(text))
        except (SyntaxError, ValueError):
            return ["Python source window could not be parsed; inspect manually"]
        target_name = component.symbol.rsplit(".", 1)[-1]
        definitions = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == target_name
        ]
        if not definitions:
            return ["indexed callable definition was not present in the retrieved source window"]
        definition = definitions[0]
        body = list(definition.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        if not body:
            return ["empty callable body candidate"]
        if all(isinstance(node, ast.Pass) for node in body):
            signals.append("body contains only pass")
        if all(
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis
            for node in body
        ):
            signals.append("body contains only ellipsis placeholder")
        if all(
            isinstance(node, ast.Raise)
            and (
                node.exc is None
                or isinstance(node.exc, ast.Call)
                and _ast_name(node.exc.func).casefold() in {"notimplementederror", "notimplemented"}
            )
            for node in body
        ):
            signals.append("body only raises NotImplementedError or re-raises")
        if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant):
            signals.append("body returns one fixed literal; verify whether that is a valid constant behavior")
        elif not source.truncated:
            # Preparatory calculations can remain after the final computation
            # was replaced by a constant. Ignore returns owned by nested functions.
            returns = []
            pending = list(body)
            while pending:
                statement = pending.pop()
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(statement, ast.Return):
                    returns.append(statement.value)
                pending.extend(ast.iter_child_nodes(statement))
            if returns and all(isinstance(value, ast.Constant) for value in returns) and len({
                (type(value.value).__name__, repr(value.value)) for value in returns
            }) == 1:
                signals.append("all explicit returns use one fixed literal despite other statements; verify the expected output")
        if all(_is_logging_only_statement(node) for node in body):
            signals.append("body contains only logging/print expressions")
        if re.search(r"\b(TODO|FIXME|NotImplemented)\b", text, re.I):
            signals.append("source window contains a TODO/FIXME/NotImplemented marker")
        return list(dict.fromkeys(signals))

    if re.search(r"\b(NotImplementedError|UnsupportedOperationException|NotImplementedException)\b", text):
        signals.append("source window contains a not-implemented exception candidate")
    if re.search(r"\bthrow\s+new\s+Error\s*\(\s*['\"]not implemented", text, re.I):
        signals.append("source window throws a not-implemented error candidate")
    if re.search(r"\b(TODO|FIXME|NotImplemented)\b", text, re.I):
        signals.append("source window contains a TODO/FIXME/NotImplemented marker")
    if re.search(r"\breturn\s+(?:null|nil|None|false|0|['\"]{2})\s*;?\s*}\s*$", text.strip(), re.I):
        signals.append("source window ends in a fixed empty/scalar return; verify behavior")
    return signals


def propose_function_mappings(
    paper_system: SystemDescription,
    repository: RepositoryIndex,
    *,
    max_candidates: int = 8,
) -> list[FunctionMapping]:
    """Rank source candidates from behavior and I/O terms without deciding fidelity."""
    components = [
        item for item in repository.components
        if is_owned_callable_component(item)
    ]
    root = Path(repository.root).resolve()
    file_cache: dict[str, list[str] | None] = {}
    carrier_terms: dict[str, set[str]] = {}
    carriers = _file_carriers(repository)
    for item in carriers:
        content = _carrier_content(root, item.path, file_cache)
        if content:
            carrier_terms[item.component_id] = _semantic_tokens(content)
    ranked_mappings: list[FunctionMapping] = []
    for function in paper_system.functions:
        ranked: list[tuple[float, CodeComponent, list[str]]] = []
        # A deployment claim is about running the system: its operational
        # files keep the tail of the shortlist instead of losing every slot
        # to callables that merely share incidental words.
        deployment = _deployment_capability(function)
        syntax = _syntax_capability(function)
        for component in components:
            score, overlap = _function_component_score(function, component)
            if score:
                ranked.append((score, component, overlap))
        sort_key = lambda row: (-row[0], row[1].path.casefold(), row[1].start_line, row[1].symbol.casefold())
        ranked.sort(key=sort_key)
        if deployment or syntax:
            # Operational files answer a deployment claim even when nothing
            # matches their wording: run scripts, dependencies and configuration
            # take the tail of the shortlist first, and the usage/release
            # documents that say how to run or obtain the system follow.
            # A claim about accepted input syntax is answered the same way by
            # the repository's grammar files. External service facts belong to
            # neither class and displace nothing.
            available = [entry for entry in carriers if entry.component_id in carrier_terms]
            present = {row[1].component_id for row in ranked[:max_candidates]}
            promoted: list[CodeComponent] = []
            if deployment:
                key = lambda item: _deployment_carrier_key(item, carrier_terms[item.component_id])
                operational = sorted((entry for entry in available if _operational_carrier(entry)), key=key)[:4]
                documentation = sorted(
                    (entry for entry in available
                     if not _operational_carrier(entry) and not _is_grammar_file(entry)),
                    key=key)[:2]
                promoted.extend(item for item in [*operational, *documentation]
                                if item.component_id not in present)
            elif syntax:
                promoted.extend(
                    item for item in sorted(
                        (entry for entry in available if _is_grammar_file(entry)),
                        key=lambda entry: entry.path.casefold())[:2]
                    if item.component_id not in present)
            if promoted:
                head = max(0, max_candidates - len(promoted))
                ranked = [*ranked[:head],
                          *((0.0, item, []) for item in promoted),
                          *ranked[head:]]
        candidates = ranked[:max_candidates]
        component_ids = [component.component_id for _, component, _ in candidates]
        evidence_ids = list(dict.fromkeys(
            evidence_id
            for _, component, _ in candidates
            for evidence_id in component.evidence_ids
        ))
        details = [
            f"{component.path}:{component.start_line} ({component.symbol}; "
            + (f"lexical score {score:g}; terms: {', '.join(overlap)}" if overlap
               else "grammar carrier" if _is_grammar_file(component)
               else "deployment carrier")
            + ")"
            for score, component, overlap in candidates
        ]
        rationale = (
            "Ranked retrieval candidates only; shared words are search signals, "
            "not proof of matching behavior. "
            + ("Candidates: " + "; ".join(details) if details else "No lexical candidate surfaced; expand retrieval before claiming absence.")
        )
        ranked_mappings.append(FunctionMapping(
            function_id=function.function_id,
            component_ids=component_ids,
            status="insufficient_evidence",
            evidence_ids=evidence_ids,
            rationale=rationale,
            execution_status="completed",
        ))
    return ranked_mappings


#: Discount for symbols in in-repo code the project does not own. Vendored
#: trees amplify one lexical match into many (case6: 1851 of 1925 indexed
#: symbols were Eigen headers), so without a discount library internals crowd
#: project code out of the shortlist. The discount keeps a strong library
#: match reachable -- a fork can host the method under evaluation -- while an
#: equal-strength project match wins.
VENDORED_RANK_PENALTY = 0.25
# Auxiliary scripts remain searchable, but should not crowd out equally
# relevant implementation code merely by repeating the paper's vocabulary.
AUXILIARY_RANK_PENALTY = 0.5
_AUXILIARY_DIRECTORIES = {"experiment", "experiments", "benchmark", "benchmarks", "example", "examples", "demo", "demos"}


#: Whole-file evidence the index holds only as a file (configuration,
#: start scripts, documentation). A capability's carrier depends on the
#: capability: algorithms live in callables, deployment lives in a Dockerfile,
#: a compose file or a start script. These files are read as bounded text and
#: enter a deployment claim's material by name, never by outranking callables:
#: a documentation file's word overlap once displaced the route a block review
#: needed (case1 BLK004 lost the course-creation route to a design note).
CARRIER_CONTENT_CHARS = 64_000
CARRIER_FILE_BYTES = 512_000
#: File kinds that usually hold operational instructions rather than
#: presentation or callable source; code files stay out so a template or a
#: static page cannot displace the callables a block review needs.
CARRIER_SUFFIXES = frozenset({
    ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".mk",
    ".yml", ".yaml", ".toml", ".ini", ".cfg", ".conf", ".env", ".properties",
    ".md", ".rst", ".txt",
})
CARRIER_NAMES = frozenset({
    "dockerfile", "makefile", "procfile", "rakefile", "gemfile", "vagrantfile",
    "justfile", "jenkinsfile", "brewfile", "caddyfile",
})
#: Grammar and lexer definitions state the input syntax a parser accepts.
#: They are the material a claim about accepted syntax rests on (case1 C01
#: BLK006: the keyword variants ``always``/``after`` live in the ANTLR
#: grammar while the review could only see a syntax-highlighting table).
GRAMMAR_SUFFIXES = frozenset({
    ".g4", ".g", ".y", ".l", ".lex", ".bnf", ".ebnf", ".peg", ".pegjs", ".lark",
})


def _is_grammar_file(component: CodeComponent) -> bool:
    name = component.path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return Path(name).suffix in GRAMMAR_SUFFIXES


def _is_carrier_file(component: CodeComponent) -> bool:
    if component.source_role in {"configuration", "documentation"}:
        return True
    if _is_grammar_file(component):
        return True
    name = component.path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return Path(name).suffix in CARRIER_SUFFIXES or name.split(".", 1)[0] in CARRIER_NAMES


#: A capability that claims the system can be run, installed or hosted on the
#: user's own machine keeps its evidence in operational files -- a Dockerfile,
#: a compose file, a start script, run instructions -- rather than in any one
#: callable. A deployment claim is recognized by an action and a placement
#: signal together, so "run the trainer" does not become a deployment claim.
_DEPLOYMENT_ACTIONS = frozenset({
    "deploy", "deployment", "install", "installation", "setup", "launch",
    "serve", "serving", "host", "hosting", "container", "docker",
    "run", "running", "start", "starting",
})
_DEPLOYMENT_PLACEMENTS = frozenset({
    "local", "locally", "copy", "self", "machine", "workstation", "offline",
    "private", "privacy", "own", "site", "premises",
})


def _deployment_capability(function: PaperFunction) -> bool:
    terms = _semantic_tokens(" ".join([
        function.name, function.purpose, *function.inputs,
        *function.main_behavior, *function.outputs, *function.required_conditions,
    ]))
    return bool(terms & _DEPLOYMENT_ACTIONS) and bool(terms & _DEPLOYMENT_PLACEMENTS)


#: A claim about the input language a tool accepts keeps its evidence in the
#: repository's grammar and lexer definition files, which state the
#: alternatives the parser accepts -- no callable states that contract.
#: Recognized by an acceptance action and a language-form object together, so
#: "generate grammar exercises" does not become a syntax claim.
_SYNTAX_ACTIONS = frozenset({
    "support", "supported", "accept", "accepted", "parse", "pars", "parsed",
    "parsing", "recognize", "recogniz", "recognized", "interpret",
    "interpreted", "read", "allow", "allowed", "understand",
    "\u652f\u6301", "\u63a5\u53d7", "\u89e3\u6790", "\u8bc6\u522b", "\u8bfb\u53d6", "\u8f93\u5165",
})
_SYNTAX_SUBJECTS = frozenset({
    "syntax", "grammar", "notation", "dialect", "keyword", "lexer", "parser",
    "token",
    "\u8bed\u6cd5", "\u6587\u6cd5", "\u8bcd\u6cd5", "\u8bb0\u53f7",
})


def _syntax_capability(function: PaperFunction) -> bool:
    terms = _semantic_tokens(" ".join([
        function.name, function.purpose, *function.inputs,
        *function.main_behavior, *function.outputs, *function.required_conditions,
    ]))
    return bool(terms & _SYNTAX_ACTIONS) and bool(terms & _SYNTAX_SUBJECTS)


#: File names or wording that name the deployment concern itself; used only to
#: order carriers inside the deployment class, not to exclude any of them.
_CARRIER_HINTS = ("docker", "compose", "deploy", "install", "setup", "start",
                  "run", "make", "build", "host", "quickstart", "procfile",
                  "requirements", "serve")
#: Script suffixes and names that launch or build the system.
_SCRIPT_SUFFIXES = frozenset({".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".mk"})

#: Route path words that name the framework's plumbing, not the capability.
_ROUTE_PATH_STOPWORDS = frozenset({"api", "v1", "v2", "v3", "get", "post", "put",
                                   "delete", "patch", "index", "view", "page"})
_ROUTE_PATH_RE = re.compile(r"""route\(\s*['"]([^'"]+)['"]""")
#: Method-style route decorators (app.get('/x'), router.post('/x')); Flask's
#: `route(...)` is covered above. Only receivers that name a web surface
#: count, so a config object's `.get('/path')` stays out.
_ROUTE_METHOD_RE = re.compile(
    r"""\b(?:app|router|bp|blueprint|server|api|routes?)\w*"""
    r"""\.(?:get|post|put|delete|patch)\(\s*['"](/[^'"]*)['"]""",
    re.IGNORECASE,
)
#: Quoted request paths in client code: fetch('/getfeedback/' + kind),
#: ajax('/api/x'), url: `/y/${z}`. The anchor for one request-to-route hop.
_REQUEST_LITERAL_RE = re.compile(r"""['"`](/[A-Za-z0-9_\-./%${}<>~]{1,120})['"`]""")
#: render_template('home.html', ...) binds a route to the page it renders.
_RENDER_TEMPLATE_RE = re.compile(r"""render_template\(\s*['"]([^'"]+)['"]""")
#: Template includes/extends: the included body is part of the rendered page.
_TEMPLATE_INCLUDE_RE = re.compile(r"""\{%-?\s*(?:include|extends|import)\s+['"]([^'"]+)['"]""")
#: Glued HTTP-method prefixes in route names: '/getfeedback' reads as one
#: token and never scores against a review searching "feedback". Splitting
#: only adds a term; the original token stays.
_ROUTE_METHOD_PREFIXES = ("get", "post", "put", "delete", "patch", "fetch", "set", "add", "remove")


def _route_paths(decorators: "list[str] | tuple[str, ...]") -> list[str]:
    text = " ".join(decorators)
    return list(dict.fromkeys([*_ROUTE_PATH_RE.findall(text), *_ROUTE_METHOD_RE.findall(text)]))


def _route_path_terms(paths: list[str]) -> set[str]:
    terms = _semantic_tokens(" ".join(paths))
    for token in list(terms):
        for prefix in _ROUTE_METHOD_PREFIXES:
            if token.startswith(prefix) and len(token) - len(prefix) >= 4:
                terms.add(token[len(prefix):])
                break
    return terms


def _static_route_prefix(path: str) -> str:
    """The literal head of a route path, before its parameter markers."""
    return re.split(r"[<{:*]", path, 1)[0].rstrip("/").casefold()


def _operational_carrier(component: CodeComponent) -> bool:
    """A configuration file or a start/build script; documentation is not."""
    if component.source_role == "configuration":
        return True
    name = component.path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return Path(name).suffix in _SCRIPT_SUFFIXES or name.split(".", 1)[0] in CARRIER_NAMES


def _carrier_sort_key(component: CodeComponent, content_terms: set[str]) -> tuple[int, str]:
    name = component.path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    named = any(hint in name or hint in content_terms for hint in _CARRIER_HINTS)
    return (0 if named else 1, component.path.casefold())


def _deployment_carrier_key(component: CodeComponent, content_terms: set[str]) -> tuple[int, str, str]:
    """Order inside the deployment class by the file's own name.

    Full-path order put a subdirectory's dependency file ahead of the
    repository's start script; the run path roots in files named for their
    role (Dockerfile, quickstart, compose) whatever directory they sit in.
    """
    named, _ = _carrier_sort_key(component, content_terms)
    leaf = component.path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return (named, leaf, component.path.casefold())


def _file_carriers(repository: RepositoryIndex) -> list[CodeComponent]:
    """File-level review material that no callable component represents."""
    callable_paths = {item.path for item in repository.components if item.kind != "file"}
    return [
        item for item in repository.components
        if item.kind == "file" and item.source_role in REVIEW_MATERIAL_ROLES
        and not item.vendored_root and not _test_path(item.path)
        and item.path not in callable_paths and _is_carrier_file(item)
    ]


def _carrier_content(root: Path, path: str, cache: dict[str, list[str] | None]) -> str:
    lines = _cached_file_lines(root, path, cache, CARRIER_FILE_BYTES)
    if not lines:
        return ""
    return "\n".join(lines)[:CARRIER_CONTENT_CHARS]


#: A file row (template, configuration, script) is read as a bounded window.
#: Expanding one for a re-review means showing more of the part the current
#: question names, never the whole file: a 57k template restored in full once
#: claimed most of the packet and dropped the rows carrying the capability.
FILE_TOPIC_CHARS = 12_000

#: Index kinds that hold a whole file rather than a callable body. Dependency
#: expansion re-labels a referenced template or script ("template"/"script")
#: and sets its symbol to the path, so neither `kind == "file"` nor an empty
#: symbol identifies these rows -- exactly the form that blew up a packet.
FILE_COMPONENT_KINDS = frozenset({"file", "template", "script"})


def is_file_component(component) -> bool:
    return getattr(component, "kind", "") in FILE_COMPONENT_KINDS


def file_topic_lines(
    root: Path,
    path: str,
    terms: set[str],
    cache: dict[str, list[str] | None],
) -> list[str]:
    """Line numbers of a file whose text carries any of the question's terms."""
    lines = _cached_file_lines(root, path, cache, CARRIER_FILE_BYTES)
    if not lines or not terms:
        return []
    return [number for number, line in enumerate(lines, 1)
            if terms & _semantic_tokens(line)]


def _function_component_score(
    function: PaperFunction,
    component: CodeComponent,
) -> tuple[float, list[str]]:
    capability_terms = _semantic_tokens(function.name)
    paper_terms = _semantic_tokens(" ".join([
        function.name,
        function.purpose,
        *function.inputs,
        *function.main_behavior,
        *function.outputs,
        *function.required_conditions,
    ]))
    name_terms = _semantic_tokens(f"{component.symbol} {component.signature}")
    behavior_terms = _semantic_tokens(component.summary)
    path_terms = _semantic_tokens(component.path)
    call_terms = _semantic_tokens(" ".join(component.calls))
    # A route decorator names the capability in words the symbol may not carry,
    # so its terms weigh like a description, not like an incidental call.
    decorator_terms = _semantic_tokens(" ".join(component.decorators))
    overlap = sorted(paper_terms & (
        name_terms | behavior_terms | path_terms | call_terms | decorator_terms
    ))
    if not overlap:
        return 0.0, []
    score = (
        3.0 * len(paper_terms & name_terms)
        + 2.0 * len(paper_terms & behavior_terms)
        + 1.0 * len(paper_terms & path_terms)
        + 0.5 * len(paper_terms & call_terms)
        + 2.5 * len(paper_terms & decorator_terms)
    )
    # The stated capability should outrank incidental I/O vocabulary. Without
    # this focus, an evaluator mentioning names/types can displace the train
    # entry for a fine-tuning capability before source is ever read.
    score += (
        9.0 * len(capability_terms & name_terms)
        + 2.0 * len(capability_terms & path_terms)
        + 6.0 * len(capability_terms & call_terms)
    )
    if component.vendored_root:
        score *= VENDORED_RANK_PENALTY
    if set(component.path.replace("\\", "/").lower().split("/")[:-1]) & _AUXILIARY_DIRECTORIES:
        score *= AUXILIARY_RANK_PENALTY
    return score, overlap


#: Components one missing-behavior corroboration may add to a block review.
MAX_CORROBORATION_CANDIDATES = 12
#: Top hits one named missing stage may claim for itself before the global
#: ranking fills the remaining slots. A single global top-N can spend every
#: slot on one stage's vocabulary and never look at the others.
CORROBORATION_PER_STAGE = 3


def corroboration_candidate_limit(indexed_components: int) -> int:
    """Scale the corroboration shortlist with the size of the index."""
    return min(20, MAX_CORROBORATION_CANDIDATES + indexed_components // 2_000)


#: How far the entry-reachability walk follows static calls and how many
#: symbols it may collect. This is a recall aid for one block's corroboration,
#: not a whole-repository reachability claim.
ENTRY_CLOSURE_DEPTH = 3
ENTRY_CLOSURE_MAX_COMPONENTS = 400


def _entry_reachable_component_ids(
    repository: RepositoryIndex,
    *,
    max_depth: int = ENTRY_CLOSURE_DEPTH,
    max_components: int = ENTRY_CLOSURE_MAX_COMPONENTS,
) -> set[str]:
    """Project symbols executable module bodies and entry functions can reach.

    The shortlist ranks by the paper's words, so behavior that runs behind an
    entry point under different names never surfaces; reachability from an
    entry is what a user or pipeline would actually hit, so those symbols keep
    a share of the corroboration slots. Static edges are scanner hypotheses:
    an unreached symbol is not proof of absence.
    """
    source_ids = {
        item.component_id for item in repository.components
        if not is_file_component(item) and is_owned_source_component(item)
    }
    frontier = [
        item.component_id for item in repository.components
        if item.component_id in source_ids and item.is_entry_candidate
    ]
    if not frontier:
        return set()
    adjacency: dict[str, list[str]] = {}
    for relation in repository.relations:
        if relation.kind not in {"calls", "routes_to"} or relation.resolution == "static_ambiguous":
            continue
        if (
            relation.source_component_id in source_ids
            and relation.target_component_id in source_ids
        ):
            adjacency.setdefault(relation.source_component_id, []).append(
                relation.target_component_id
            )
    reached: set[str] = set()
    for _depth in range(max_depth + 1):
        frontier = [item for item in dict.fromkeys(frontier) if item not in reached]
        if not frontier or len(reached) >= max_components:
            break
        reached.update(frontier)
        frontier = [
            target
            for component_id in frontier
            for target in adjacency.get(component_id, [])
        ]
    return reached


EXECUTION_DEPENDENCY_MAX_DEPTH = 3
EXECUTION_DEPENDENCY_MAX_COMPONENTS = 8
#: Continuation adds a single root may claim beyond its fair share, so a
#: started chain reaches its computation without one root consuming the budget.
EXECUTION_DEPENDENCY_CONTINUATION_LIMIT = 2
_TEMPLATE_SUFFIXES = {".html", ".htm", ".jinja", ".jinja2"}
_DEPENDENCY_AST_MAX_CHARS = 64_000
_DEPENDENCY_AST_MAX_NODES = 8_000
_DEPENDENCY_MAX_LOCAL_BINDINGS = 128


def _dependency_call_roles(
    repository: RepositoryIndex,
    component: CodeComponent,
    file_cache: dict[str, list[str] | None],
) -> tuple[dict[tuple[str, int], tuple[int, str]], set[int], str]:
    """Rank syntactic return/predicate dependencies; this is not data-flow proof."""
    lines = _cached_file_lines(Path(repository.root).resolve(), component.path, file_cache, 8_000_000)
    if lines is None:
        return {}, set(), "source unavailable under targeted-read policy"
    start = component.start_line
    end = component.end_line
    if start < 1 or end < start or end > len(lines):
        return {}, set(), "indexed callable range is unavailable"
    text = "\n".join(lines[start - 1:end])
    if len(text) > _DEPENDENCY_AST_MAX_CHARS:
        return {}, set(), "callable exceeds the bounded dependency AST window"
    if Path(component.path).suffix.casefold() in {".js", ".mjs", ".ts"}:
        # Standard browser output sinks; routing hints only, without executing JS.
        focus = {number for number, line in enumerate(lines[start - 1:end], start)
                 if re.search(r"\.(?:textContent|innerText)\s*=|\.classList\.|\.setAttribute\s*\(", line)}
        focus = {neighbor for number in sorted(focus)[:32]
                 for neighbor in range(max(start, number - 8), min(end, number + 3) + 1)}
        return {}, focus, "browser output lines selected; JavaScript calls remain static candidates"
    if Path(component.path).suffix.casefold() not in (".py", ".pyi"):
        return {}, set(), "non-Python source: static calls retain ordinary priority"
    try:
        tree = ast.parse(textwrap.dedent(text))
    except (SyntaxError, ValueError, RecursionError):
        return {}, set(), "callable could not be parsed for dependency priority"
    owner = next((node for node in tree.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if owner is None:
        return {}, set(), "no callable body in the indexed source range"
    nodes: list[ast.AST] = []
    pending = list(reversed(owner.body))
    while pending:
        node = pending.pop()
        # A nested definition's return does not belong to its enclosing caller.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        nodes.append(node)
        if len(nodes) > _DEPENDENCY_AST_MAX_NODES:
            return {}, set(), "callable exceeds the bounded dependency AST node count"
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
    bindings: dict[str, list[tuple[int, ast.AST]]] = {}
    for node in nodes:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                    bindings.setdefault(name.id, []).append((node.lineno, value))
    roles: dict[tuple[str, int], tuple[int, str]] = {}
    focus_lines: set[int] = set()
    binding_limit_hit = False
    for node in nodes:
        if isinstance(node, ast.Call) and (callee := _ast_name(node.func)):
            roles[(callee, start + node.lineno - 1)] = (3, "ordinary_call")

    def mark(expression: ast.AST, priority: int, reason: str, before: int,
             seen: set[tuple[str, int]]) -> None:
        nonlocal binding_limit_hit
        focus_lines.add(start + expression.lineno - 1)
        for node in ast.walk(expression):
            if isinstance(node, ast.Call):
                callee = _ast_name(node.func)
                key = (callee, start + node.lineno - 1)
                focus_lines.add(key[1])
                if callee and priority < roles.get(key, (4, ""))[0]:
                    roles[key] = (priority, reason)
            if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                continue
            previous = [binding for binding in bindings.get(node.id, []) if binding[0] < before]
            if not previous:
                continue
            line, value = max(previous, key=lambda item: item[0])
            marker = (node.id, line)
            if marker in seen:
                continue
            if len(seen) >= _DEPENDENCY_MAX_LOCAL_BINDINGS:
                binding_limit_hit = True
                continue
            seen.add(marker)
            # Chasing an assigned local value is a syntactic dependency hint;
            # branch dominance, aliases and mutable state remain unverified.
            gate = reason == "output_gate_dependency"
            argument = reason == "call_argument_dependency"
            mark(value, priority if gate else max(1, priority),
                 "output_gate_dependency" if gate else "call_argument_dependency" if argument else "return_value_dependency" if priority < 2 else "predicate_dependency",
                 line, seen)

    for node in nodes:
        if isinstance(node, ast.Return) and node.value is not None:
            mark(node.value, 0, "direct_return", node.lineno, set())
        elif isinstance(node, ast.If) and any(
            isinstance(statement, ast.Raise)
            or isinstance(statement, ast.Return) and isinstance(statement.value, ast.Constant)
            for statement in [*node.body, *node.orelse]
        ):
            mark(node.test, 0, "output_gate_dependency", node.lineno, set())
        elif isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            mark(node.test, 2, "predicate_dependency", node.lineno, set())
    # Inputs passed to another call can carry the core behavior of procedures
    # that return nothing (request construction, writes, evaluation runners).
    # Trace local assignments without assuming that a static call executes.
    for node in nodes:
        if isinstance(node, ast.Call):
            for argument in [*node.args, *(keyword.value for keyword in node.keywords)]:
                mark(argument, 1, "call_argument_dependency", node.lineno, set())
    note = "local dependency priority reached its assignment traversal budget" if binding_limit_hit else ""
    return roles, focus_lines, note


def _runtime_source_references(repository: RepositoryIndex, component: CodeComponent,
                               file_cache: dict[str, list[str] | None]) -> list[tuple[str, int]]:
    """Literal render/loader bindings, not free text or paper-keyword matches."""
    lines = _cached_file_lines(Path(repository.root).resolve(), component.path, file_cache, 8_000_000)
    if lines is None:
        return []
    suffix = Path(component.path).suffix.casefold()
    start = max(1, component.start_line)
    end = component.end_line or len(lines)
    text = "\n".join(lines[start - 1:end])
    if len(text) > _DEPENDENCY_AST_MAX_CHARS:
        return []
    refs = []
    if suffix in (".py", ".pyi"):
        try:
            tree = ast.parse(textwrap.dedent(text))
        except (SyntaxError, ValueError, RecursionError):
            return []
        for count, node in enumerate(ast.walk(tree)):
            if count >= _DEPENDENCY_AST_MAX_NODES:
                break
            if not isinstance(node, ast.Call) or _ast_name(node.func).rsplit(".", 1)[-1] not in {
                "render_template", "render", "TemplateResponse", "get_template", "load_template", "load_script",
            }:
                continue
            values = [*node.args, *(keyword.value for keyword in node.keywords
                                   if keyword.arg in {"name", "template", "template_name", "filename", "path"})]
            for value in values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    refs.append((value.value, start + node.lineno - 1))
    elif suffix in _TEMPLATE_SUFFIXES:
        for index, line in enumerate(lines, 1):
            # Direct script src and Jinja url_for(filename=...) are literal bindings.
            for match in re.finditer(r"(?:src|filename)\s*=\s*['\"]([^'\"]+\.(?:js|mjs))['\"]", line):
                refs.append((match.group(1), index))
    return list(dict.fromkeys((value, line) for value, line in refs
                             if "://" not in value and not value.startswith(("/", "\\"))
                             and ".." not in value.replace("\\", "/").split("/")
                             and Path(value).suffix.casefold() in _TEMPLATE_SUFFIXES | {".js", ".mjs"}))[:24]


def expand_execution_dependencies(
    repository: RepositoryIndex,
    selected_component_ids: list[str],
    *,
    max_depth: int = EXECUTION_DEPENDENCY_MAX_DEPTH,
    max_additional: int = EXECUTION_DEPENDENCY_MAX_COMPONENTS,
) -> tuple[list[CodeComponent], dict[str, Any]]:
    """Add bounded callee candidates without requiring another lexical match.

    Static edges and syntactic dependencies route later source retrieval. This
    function never adds evidence or asserts that a call actually executes.
    """
    max_depth = max(0, min(int(max_depth), EXECUTION_DEPENDENCY_MAX_DEPTH))
    # A block groups several independent roots. Its local exploration allowance
    # can grow, while the final submitted source packet keeps its existing cap.
    component_limit = EXECUTION_DEPENDENCY_MAX_COMPONENTS * max(1, min(3, len(set(selected_component_ids))))
    max_additional = max(0, min(int(max_additional), component_limit))
    by_id = {component.component_id: component for component in repository.components}
    roots = list(dict.fromkeys(selected_component_ids))
    metadata: dict[str, Any] = {
        "candidate_only": True,
        "root_component_ids": roots,
        "max_depth": max_depth,
        "max_additional": max_additional,
        "added_component_ids": [],
        "paths": [],
        "unresolved_calls": [],
        "external_dependencies": [],
        "analysis_notes": [],
        "focus_lines_by_component": {},
        "depth_limited_component_ids": [],
        "omitted_component_ids": [],
    }
    evidence = {item.evidence_id: item for item in repository.evidence}
    adjacency: dict[str, list[CodeProcessRelation]] = {}
    for relation in repository.relations:
        if relation.kind == "calls":
            adjacency.setdefault(relation.source_component_id, []).append(relation)
    file_cache: dict[str, list[str] | None] = {}
    known = set(roots)
    queue: list[tuple[Any, ...]] = []
    serial = 0

    # Preserve connecting bodies between independently selected computations
    # and their results. Static paths route source reads; they certify no
    # behavior. Ambiguous edges, tests and vendored internals remain excluded.
    main_paths = []
    root_set = set(roots)
    for rank, root_id in enumerate(roots):
        frontier = [(root_id, [])]
        visited = {root_id}
        for source_id, chain in frontier:
            if len(chain) >= max_depth or len(visited) > 128:
                continue
            for relation in adjacency.get(source_id, []):
                target = by_id.get(relation.target_component_id)
                if (target is None or target.component_id in visited or target.source_role != "source"
                        or target.vendored_root or _test_path(target.path) or relation.resolution == "static_ambiguous"):
                    continue
                visited.add(target.component_id)
                edge = {"source_component_id": source_id, "target_component_id": target.component_id,
                        "relation_id": relation.relation_id, "depth": len(chain) + 1,
                        "reason": "selected_root_connection", "priority": -1,
                        "resolution": relation.resolution, "candidate_only": True}
                next_chain = [*chain, edge]
                if target.component_id in root_set:
                    if len(next_chain) > 1:
                        main_paths.extend(next_chain)
                        for bridge in next_chain[:-1]:
                            component = by_id[bridge["target_component_id"]]
                            if component.component_id in root_set:
                                continue
                            serial += 1
                            heapq.heappush(queue, (-1, rank, -bridge["depth"], component.path.casefold(),
                                                  component.start_line, serial, component.component_id, bridge))
                else:
                    frontier.append((target.component_id, next_chain))
    metadata["main_chain_paths"] = main_paths

    def enqueue(source_id: str, depth: int, root_rank: int, *, continuation: bool = False,
                activation_context: bool = False) -> None:
        nonlocal serial
        source = by_id.get(source_id)
        if source is None or source.kind == "file" or source.source_role != "source":
            metadata["analysis_notes"].append({"component_id": source_id, "reason": "root is not an indexed source callable"})
            return
        roles, focus, note = _dependency_call_roles(repository, source, file_cache)
        metadata["focus_lines_by_component"][source_id] = sorted(set(metadata["focus_lines_by_component"].get(source_id, [])) | focus)
        if note:
            metadata["analysis_notes"].append({"component_id": source_id, "reason": note})
        if depth >= max_depth:
            metadata["depth_limited_component_ids"].append(source_id)
            return
        if source.kind == "script":
            lines = _cached_file_lines(Path(repository.root).resolve(), source.path, file_cache, 8_000_000)
            text = "\n".join(lines or [])
            # A literal IIFE export object is a bounded route to indexed bodies.
            # Dynamic exports and duplicate definitions remain unresolved.
            if len(text) <= _DEPENDENCY_AST_MAX_CHARS:
                for match in list(re.finditer(r"return\s*\{([^{}]{1,2048})\}\s*;?\s*\}\s*\)\s*\(\s*\)", text))[:4]:
                    for member in match.group(1).split(",")[:24]:
                        binding = re.fullmatch(r"\s*[\w$]+\s*:\s*([\w$]+)\s*", member)
                        if not binding:
                            continue
                        matches = [item for item in repository.components if item.path == source.path
                                   and item.kind not in {"file", "script", "module", "class_body", "entry_block"}
                                   and (item.symbol == binding.group(1) or item.symbol.endswith('.' + binding.group(1)))]
                        if len(matches) != 1:
                            metadata["unresolved_calls"].append({"source_component_id": source_id,
                                                                "callee": binding.group(1), "reason": "script export absent or ambiguous"})
                            continue
                        target = matches[0]
                        path = {"source_component_id": source_id, "target_component_id": target.component_id,
                                "depth": depth + 1, "priority": 1, "reason": "literal_script_export",
                                "resolution": "unique_indexed_file_symbol", "candidate_only": True}
                        serial += 1
                        heapq.heappush(queue, (1, root_rank, -(depth + 1), target.path.casefold(),
                                              target.start_line, serial, target.component_id, path))
        for reference, line in _runtime_source_references(repository, source, file_cache):
            normalized = reference.replace("\\", "/").lstrip("./")
            matches = [item for item in repository.components if item.kind in {"file", "template", "script"}
                       and (item.path.replace("\\", "/") == normalized
                            or item.path.replace("\\", "/").endswith("/" + normalized))]
            if len(matches) != 1:
                metadata["unresolved_calls"].append({"source_component_id": source_id, "callee": reference,
                                                    "line": str(line), "reason": "runtime source path is absent or ambiguous"})
                continue
            target = matches[0]
            if target.component_id in known or target.vendored_root or _test_path(target.path):
                continue
            # Routing only: later safe source reads create the actual evidence.
            target.kind = "template" if Path(target.path).suffix.casefold() in _TEMPLATE_SUFFIXES else "script"
            target.source_role = "source"
            target.symbol = target.path.replace("\\", "/")
            target_lines = _cached_file_lines(Path(repository.root).resolve(), target.path, file_cache, 8_000_000)
            if target.kind == "template" and target_lines:
                active = False
                script_focus = []
                for index, text in enumerate(target_lines, 1):
                    if re.search(r"<script\b", text, re.I):
                        active = True
                    if active:
                        script_focus.append(index)
                    if "</script>" in text.casefold():
                        active = False
                # Keep executable statements ahead of inline-script comments
                # and initialization scaffolding under a shared packet budget.
                statements = [index for index in script_focus
                              if re.match(r"\s*[\w$]+(?:\.[\w$]+)*\s*\(", target_lines[index - 1])]
                metadata["focus_lines_by_component"][target.component_id] = (statements or script_focus)[:256]
            runtime_priority = 3 if source.kind == "template" else 1
            path = {"source_component_id": source_id, "target_component_id": target.component_id,
                    "call_line": line, "call_location": f"{source.path}:{line}", "callee": reference,
                    "depth": depth + 1, "reason": "literal_runtime_source_reference", "priority": runtime_priority,
                    "resolution": "unique_repository_path", "selection_resolution": "literal_source_candidate",
                    "candidate_only": True}
            serial += 1
            heapq.heappush(queue, (runtime_priority, root_rank, -(depth + 1), target.path.casefold(), 0, serial, target.component_id, path))
        if activation_context:
            return  # Activation context must not consume the computation budget on unrelated calls.
        metadata["unresolved_calls"].extend(dict(item) for item in repository.unresolved_calls
                                             if item.get("source_component_id") == source_id)
        groups: dict[tuple[int, str], list[CodeProcessRelation]] = {}
        for relation in adjacency.get(source_id, []):
            target = by_id.get(relation.target_component_id)
            if target is None or target.kind == "file" or target.source_role != "source":
                continue
            locations = [evidence[ref].locator for ref in relation.evidence_ids if ref in evidence]
            line = next((int(match.group(1)) for locator in locations
                         if (match := re.search(r":(\d+)$", locator))), 0)
            groups.setdefault((line, target.symbol.rsplit(".", 1)[-1]), []).append(relation)
        for (line, leaf), relations in groups.items():
            targets = {relation.target_component_id for relation in relations}
            selection_resolution = "static_candidate"
            matching_roles = [(callee, value) for (callee, call_line), value in roles.items()
                              if call_line == line and callee.rsplit(".", 1)[-1] == leaf]
            if len(targets) > 1 or any(relation.resolution == "static_ambiguous" for relation in relations):
                locals_ = []
                for target_id in targets:
                    target = by_id[target_id]
                    if target.path != source.path:
                        continue
                    if any(callee in (f"self.{leaf}", f"cls.{leaf}") and
                           target.symbol == source.symbol.rsplit(".", 1)[0] + "." + leaf
                           or "." not in callee and target.symbol == leaf
                           for callee, _role in matching_roles):
                        locals_.append(target_id)
                if len(locals_) != 1:
                    metadata["unresolved_calls"].append({"source_component_id": source_id,
                                                        "callee": leaf, "line": str(line),
                                                        "reason": "ambiguous static dependency targets"})
                    continue
                relations = [relation for relation in relations if relation.target_component_id == locals_[0]]
                selection_resolution = "local_source_candidate"
            for relation in relations:
                target = by_id[relation.target_component_id]
                if target.component_id in known:
                    continue
                priority, reason = min((value for _callee, value in matching_roles), default=(3, "ordinary_call"))
                path = {"source_component_id": source_id, "target_component_id": target.component_id,
                        "relation_id": relation.relation_id, "call_line": line,
                        "call_location": f"{source.path}:{line}" if line else source.path,
                        "callee": matching_roles[0][0] if matching_roles else leaf,
                        "depth": depth + 1, "reason": reason,
                        "priority": priority,
                        "selection_resolution": selection_resolution,
                        "resolution": relation.resolution, "candidate_only": True}
                if target.vendored_root:
                    metadata["external_dependencies"].append(path)
                    continue
                tier = priority
                if continuation:
                    # The computation this review already started continues
                    # through its direct callees, across module boundaries when
                    # that is where the operation lives.
                    tier = -0.5
                    path["same_file_continuation"] = True
                serial += 1
                heapq.heappush(queue, (tier, root_rank, -(depth + 1), target.path.casefold(),
                                      target.start_line, serial, target.component_id, path))

    for rank, root_id in enumerate(roots):
        enqueue(root_id, 0, rank)
        if not max_depth:
            continue
        # An explicitly indexed entry caller supplies activation context (for
        # example the route that sends a helper's output to a template). This
        # uses existing edges only and shares the same depth/component budget.
        incoming = [relation for relation in repository.relations
                    if relation.kind == "calls" and relation.target_component_id == root_id]
        metadata.setdefault("ambiguous_incoming_calls", []).extend(
            {"root_component_id": root_id, "caller_component_id": relation.source_component_id,
             "relation_id": relation.relation_id, "candidate_only": True}
            for relation in incoming if relation.resolution == "static_ambiguous")
        incoming = [relation for relation in incoming if relation.resolution != "static_ambiguous"]
        incoming.sort(key=lambda relation: (
            not bool(_route_paths(by_id[relation.source_component_id].decorators))
            if relation.source_component_id in by_id else True,
            not by_id[relation.source_component_id].is_entry_candidate
            if relation.source_component_id in by_id else True,
            by_id[relation.source_component_id].path.casefold()
            if relation.source_component_id in by_id else "", relation.relation_id,
        ))
        admitted_caller = None
        for relation in incoming:
            caller = by_id.get(relation.source_component_id)
            if (caller is None or caller.component_id in known or caller.source_role != "source"
                    or caller.vendored_root or _test_path(caller.path)):
                continue
            path = {"source_component_id": root_id, "target_component_id": caller.component_id,
                    "relation_id": relation.relation_id, "depth": 1, "priority": 1,
                    "reason": "explicit_entry_caller" if _route_paths(caller.decorators) or caller.is_entry_candidate
                    else "indexed_direct_caller", "direction": "incoming",
                    "resolution": relation.resolution, "candidate_only": True}
            serial += 1
            heapq.heappush(queue, (1, rank, -1, caller.path.casefold(), caller.start_line,
                                  serial, caller.component_id, path))
            admitted_caller = caller.component_id
            break
        metadata.setdefault("omitted_incoming_caller_ids", []).extend(sorted({
            relation.source_component_id for relation in incoming
            if relation.source_component_id != admitted_caller and relation.source_component_id not in known
            and (caller := by_id.get(relation.source_component_id)) is not None
            and caller.source_role == "source" and not caller.vendored_root and not _test_path(caller.path)
        }))
    added: list[CodeComponent] = []
    chain_allocations: dict[int, int] = {}
    continuation_allocations: dict[int, int] = {}
    while queue and len(added) < max_additional:
        # Share ordinary exploration across roots before one chain's next
        # layer. Known connections retain priority over unrelated helpers.
        # Same-tier continuation entries (priority -0.5) skip the round-robin:
        # a chain the review started must reach its computation instead of
        # stopping one hop short while the budget spreads elsewhere.
        choice = min(range(len(queue)), key=lambda i: (
            int(queue[i][0] >= 0), chain_allocations.get(queue[i][1], 0),
            queue[i][0], queue[i][1], queue[i][2], queue[i][5],
        ))
        queue[0], queue[choice] = queue[choice], queue[0]
        _priority, root_rank, negative_depth, _path, _line, _serial, target_id, path = heapq.heappop(queue)
        heapq.heapify(queue)
        depth = -negative_depth
        if target_id in known:
            continue
        known.add(target_id)
        added.append(by_id[target_id])
        chain_allocations[root_rank] = chain_allocations.get(root_rank, 0) + 1
        if path.get("same_file_continuation"):
            continuation_allocations[root_rank] = continuation_allocations.get(root_rank, 0) + 1
        metadata["paths"].append(path)
        enqueue(target_id, depth, root_rank,
                continuation=continuation_allocations.get(root_rank, 0) < EXECUTION_DEPENDENCY_CONTINUATION_LIMIT,
                activation_context=path.get("direction") == "incoming")
    metadata["added_component_ids"] = [component.component_id for component in added]
    metadata["omitted_component_ids"] = sorted({row[-2] for row in queue if row[-2] not in known})
    metadata["omitted_paths"] = [row[-1] for row in sorted(queue) if row[-2] not in known][:24]
    metadata["omitted_count"] = len(metadata["omitted_component_ids"])
    return added, metadata


#: English function words carry no behavior signal, but paper prose is full of
#: them; a search vocabulary taken from a review's own wording has to drop them
#: or every component matches something.
_TEXT_STOPWORDS = {
    "about", "above", "after", "again", "against", "all", "also", "any", "are",
    "because", "before", "being", "below", "between", "both", "can", "could",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "her", "here", "hers", "him", "his", "how",
    "into", "its", "let", "more", "most", "must", "nor", "not", "off", "once",
    "only", "other", "our", "ours", "out", "over", "own", "same", "she", "should",
    "some", "such", "than", "that", "the", "their", "theirs", "them", "then",
    "there", "these", "they", "this", "those", "through", "too", "under", "until",
    "up", "use", "used", "using", "very", "via", "was", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "work",
    "would", "you", "your",
}


def corroborate_missing_behavior(
    repository: RepositoryIndex,
    functions: list[PaperFunction],
    missing_stages: list[str],
    exclude_component_ids: set[str],
    *,
    max_candidates: int = MAX_CORROBORATION_CANDIDATES,
    per_stage: int = CORROBORATION_PER_STAGE,
    max_file_bytes: int = 8_000_000,
    extra_statements: list[str] | None = None,
    anchor_component_ids: list[str] | None = None,
) -> tuple[list[CodeComponent], dict[str, Any]]:
    """Search the whole index for behavior a review reported as missing.

    The first shortlist ranks candidates by the paper's words, so an
    implementation whose names differ from them never reaches the review, and a
    partial verdict that rests on that shortlist alone can call existing code
    absent. This search asks the narrower question -- does any indexed source
    callable carry the vocabulary of the missing stage -- and reads each
    callable's own source window, so words inside a function body (a Course row
    constructed, a course name persisted) count as hits even when the symbol
    name says nothing. File-level carriers (configuration, start scripts,
    documentation) join a deployment claim's material through their own quota
    instead of competing with callables: a design note's word overlap once
    outranked the course-creation route a review needed. Terms that appear
    across a large part of the repository are dropped, and every hit is
    weighted by how rare it is, so the search
    favors the code that carries a specific word over the code that merely
    shares common ones. Every named stage gets its own top hits before the
    global ranking fills the rest, because one stage's vocabulary can otherwise
    spend the whole shortlist. Hits are candidates for a second review, not
    evidence of implementation.

    `extra_statements` carries the review's account of the missing main
    operation and its open questions, so an insufficient_evidence verdict
    without formal missing stages still drives targeted retrieval instead of
    falling back to block vocabulary alone; side detail notes stay out.
    `anchor_component_ids` are the rows the block already reviewed, in the
    caller's relevance order: they are the search's tracing starts. Direct
    execution relations lead -- the starts' own callees and callers, then the
    routes, templates and consumers their results reach, two hops deep, with
    already delivered or chosen nodes still expanded -- and keyword matching
    fills what they leave. A start that the verdict cites but never delivered
    is admitted like any other candidate.
    """
    stage_terms = _semantic_tokens(" ".join(missing_stages)) - _TEXT_STOPWORDS
    statement_terms = _semantic_tokens(" ".join(extra_statements or [])) - _TEXT_STOPWORDS
    block_terms = _semantic_tokens(" ".join(
        " ".join([item.name, item.purpose, *item.main_behavior, *item.outputs])
        for item in functions
    )) - _TEXT_STOPWORDS
    summary: dict[str, Any] = {
        "terms": sorted(stage_terms),
        "statement_terms": sorted(statement_terms - stage_terms),
        "block_terms": sorted(block_terms - stage_terms),
        "searched": 0,
        "matched": 0,
    }
    if not stage_terms and not statement_terms and not block_terms:
        return [], summary

    root = Path(repository.root).resolve()
    text_cache: dict[str, list[str] | None] = {}
    carriers = {item.component_id for item in _file_carriers(repository)}
    prepared: list[tuple[CodeComponent, set[str], set[str], set[str], set[str], set[str]]] = []
    # Source windows are read once here; the link chase below reuses them to
    # resolve request/render/template edges without re-reading files.
    windows: dict[str, str] = {}
    # Carriers stay out of the callable pool: a documentation file's word
    # overlap can outrank the route or computation the review actually needs,
    # so they are admitted only through the deployment quota below.
    carrier_prepared: list[tuple[CodeComponent, set[str], set[str], set[str], set[str], set[str]]] = []
    for component in repository.components:
        if component.component_id in exclude_component_ids:
            continue
        if is_file_component(component):
            if component.component_id not in carriers:
                continue
            # A file carrier's path is its name and its contents are its body:
            # deployment and start-up behavior lives there, not in callables.
            summary["searched"] += 1
            content = _carrier_content(root, component.path, text_cache)
            if not content:
                continue
            carrier_prepared.append((
                component,
                _semantic_tokens(component.path),
                set(), set(), _semantic_tokens(content), set(),
            ))
            continue
        if not is_owned_callable_component(component):
            continue
        summary["searched"] += 1
        lines = _cached_file_lines(root, component.path, text_cache, max_file_bytes)
        window = ""
        if lines and component.start_line > 0:
            start = max(1, component.start_line)
            end = min(len(lines), component.end_line or len(lines))
            if end >= start:
                window = "\n".join(lines[start - 1:end])
        windows[component.component_id] = window
        prepared.append((
            component,
            _semantic_tokens(f"{component.symbol} {component.signature}"),
            _semantic_tokens(component.summary),
            _semantic_tokens(" ".join(component.calls)),
            _semantic_tokens(window),
            _semantic_tokens(" ".join(component.decorators))
            | _route_path_terms(_route_paths(component.decorators)),
        ))
    document_frequency: dict[str, int] = {}
    for _, name_terms, summary_terms, call_terms, body_terms, decorator_terms in prepared:
        for term in name_terms | summary_terms | call_terms | body_terms | decorator_terms:
            document_frequency[term] = document_frequency.get(term, 0) + 1
    total = max(1, len(prepared))
    common_cap = max(4, total // 8)
    weights = [
        *[(term, 3.0) for term in sorted(stage_terms)],
        *[(term, 2.0) for term in sorted(statement_terms - stage_terms)],
        *[(term, 1.0) for term in sorted(block_terms - stage_terms - statement_terms)],
    ]
    def score_component(
        component: CodeComponent,
        terms: list[tuple[str, float]],
        name_terms: set[str],
        summary_terms: set[str],
        call_terms: set[str],
        body_terms: set[str],
        decorator_terms: set[str],
        *,
        skip_common: bool = True,
    ) -> tuple[float, list[str]]:
        score = 0.0
        hits: list[str] = []
        for term, multiplier in terms:
            frequency = document_frequency.get(term, 0)
            # The shortlist drops repository-wide vocabulary outright; ordering
            # two related symbols keeps it, weighted by rarity, so a term every
            # sibling carries cannot decide between them.
            if not frequency or (skip_common and frequency > common_cap):
                continue
            if term in name_terms:
                position = 3.0
            elif term in summary_terms or term in body_terms:
                position = 2.0
            elif term in decorator_terms:
                position = 2.5
            elif term in call_terms:
                position = 1.0
            else:
                continue
            score += multiplier * math.log(1 + total / (1 + frequency)) * position
            hits.append(term)
        if component.vendored_root:
            score *= VENDORED_RANK_PENALTY
        return score, hits

    ranked: list[tuple[float, CodeComponent, list[str]]] = []
    for component, name_terms, summary_terms, call_terms, body_terms, decorator_terms in prepared:
        score, hits = score_component(
            component, weights, name_terms, summary_terms, call_terms,
            body_terms, decorator_terms,
        )
        if not hits:
            continue
        ranked.append((score, component, hits))
    ranked.sort(key=lambda row: (-row[0], row[1].path.casefold(), row[1].start_line, row[1].symbol.casefold()))
    summary["matched"] = len(ranked)
    by_component_id = {item.component_id: item for item in repository.components}
    # Direct execution relations come before vocabulary. The rows the review
    # already read are the places the disputed behavior was last seen, so the
    # walk starts there, in the caller's relevance order (citations first,
    # then execution locations, then delivered rows; constructors sink below
    # the behavior carriers): the implementation behind a delivered wrapper
    # is one call away, and a node already delivered or chosen is still
    # traversed -- de-duplicating candidates must not stop the tracing.
    ordered_starts = [by_component_id[identifier]
                      for identifier in dict.fromkeys(anchor_component_ids or [])
                      if identifier in by_component_id][:16]
    summary["trace_starts"] = [
        (f"{component.path}:{component.symbol}" if component.symbol else component.path)
        for component in ordered_starts
    ]
    start_ids = {component.component_id for component in ordered_starts}
    # Ambiguous call edges from the starts stay untraversed; the count is the
    # diagnostic for a chain that could not be followed statically.
    summary["ambiguous_call_edges"] = sum(
        1 for relation in repository.relations
        if relation.kind == "calls" and relation.resolution == "static_ambiguous"
        and relation.source_component_id in start_ids)
    gap_terms = stage_terms | statement_terms
    callee_follow_quota = min(3, max(1, max_candidates // 4))
    caller_follow_quota = min(2, max(1, max_candidates // 8))
    link_quota = min(3, max_candidates // 4)
    route_terms = stage_terms | statement_terms | block_terms
    direct_cap = callee_follow_quota + caller_follow_quota
    chosen: list[CodeComponent] = []
    chosen_ids: set[str] = set()

    def _call_edges(component: CodeComponent) -> list[str]:
        return sorted(
            (relation.target_component_id for relation in repository.relations
             if relation.kind == "calls" and relation.source_component_id == component.component_id
             and relation.resolution != "static_ambiguous"
             and relation.target_component_id in by_component_id),
            key=lambda identifier: (
                0 if gap_terms & _semantic_tokens(by_component_id[identifier].symbol) else 1,
                by_component_id[identifier].path.casefold(), by_component_id[identifier].start_line,
            ),
        )

    callee_picks: list[str] = []
    # A start the verdict cites but never delivered is a pointed row: it is
    # admitted like any other candidate before the walk begins.
    pointed_picks: list[str] = []
    for component in ordered_starts:
        if len(pointed_picks) >= 2 or len(chosen) >= direct_cap:
            break
        if (is_file_component(component) or component.source_role != "source"
                or component.vendored_root or _test_path(component.path)
                or component.component_id in chosen_ids
                or component.component_id in (exclude_component_ids or set())):
            continue
        chosen_ids.add(component.component_id)
        chosen.append(component)
        pointed_picks.append(f"{component.path}:{component.symbol}")
    summary["start_picks"] = pointed_picks
    # Best-first over the call graph, two hops deep: every start's own callees
    # compete on gap relevance at each step, so one start with many callees
    # cannot spend the whole quota before the wrapper that carries the named
    # implementation is reached. Relevance reuses the search's own weights, so
    # a class-name token every sibling shares cannot count as much as the
    # terms the gap actually names. A node already delivered or chosen is
    # still expanded -- only its admission is skipped.
    prepared_by_id = {row[0].component_id: row for row in prepared}

    def _gap_score(component: CodeComponent) -> float:
        # Only the symbol's own name decides the walk order: a citation names
        # the row it points at, and body vocabulary accumulates in every
        # sibling of a shared module, which is what the shortlist already
        # ranks. Unmatched nodes keep their caller order via the heap's origin.
        row = prepared_by_id.get(component.component_id)
        return 0.0 if row is None else score_component(
            component, weights, row[1], set(), set(), set(), set(), skip_common=False)[0]

    frontier: list[tuple[int, float, int, str, int, int, CodeComponent]] = []
    order = 0
    def _push(component: CodeComponent, depth: int, origin: int) -> None:
        nonlocal order
        heapq.heappush(frontier, (depth, -_gap_score(component), origin, component.path.casefold(),
                                  component.start_line, order, component))
        order += 1

    visited = {component.component_id for component in ordered_starts}
    for index, component in enumerate(ordered_starts):
        _push(component, 0, index)
    walk_picked: list[CodeComponent] = []
    while frontier and len(callee_picks) < callee_follow_quota and len(chosen) < direct_cap:
        depth, _rank, origin, _path, _line, _order, current = heapq.heappop(frontier)
        if (current.component_id not in start_ids and current.component_id not in chosen_ids
                and current.component_id not in (exclude_component_ids or set())):
            chosen_ids.add(current.component_id)
            chosen.append(current)
            callee_picks.append(f"{current.path}:{current.symbol}")
            walk_picked.append(current)
        if depth >= 2:
            continue
        for callee_id in _call_edges(current):
            target = by_component_id.get(callee_id)
            if (target is None or is_file_component(target) or target.source_role != "source"
                    or target.vendored_root or _test_path(target.path) or callee_id in visited):
                continue
            visited.add(callee_id)
            _push(target, depth + 1, origin)
    summary["anchor_callee_picks"] = callee_picks
    summary["callee_stop"] = ("quota" if len(callee_picks) >= callee_follow_quota else
                              "direct_cap" if len(chosen) >= direct_cap else "frontier_exhausted")
    # Entries that call the disputed row are the second half of the same
    # relation: a computation the review could not connect is usually entered
    # from a handler whose name says nothing.
    caller_picks: list[str] = []
    if caller_follow_quota and start_ids:
        # The relation's second half covers every row the review has read, not
        # only the cited first sixteen: a delivered helper's only caller is
        # often the screen the review could not connect (the concept-feedback
        # reader's caller is the home route), and the tracing cap must not
        # hide it (case1 baseline BLK002).
        caller_target_ids = set(start_ids) | set(exclude_component_ids or set()) | {
            component.component_id for component in chosen
        }
        callers = []
        for relation in repository.relations:
            if (relation.kind != "calls" or relation.resolution == "static_ambiguous"
                    or relation.target_component_id not in caller_target_ids):
                continue
            source = by_component_id.get(relation.source_component_id)
            if (source is None or is_file_component(source) or source.source_role != "source"
                    or source.vendored_root or _test_path(source.path)
                    or source.component_id in chosen_ids
                    or source.component_id in (exclude_component_ids or set())):
                continue
            callers.append(source)
        callers.sort(key=lambda item: (not item.is_entry_candidate, item.path.casefold(), item.start_line))
        for source in callers:
            if len(caller_picks) >= caller_follow_quota or len(chosen) >= direct_cap:
                break
            chosen_ids.add(source.component_id)
            chosen.append(source)
            caller_picks.append(f"{source.path}:{source.symbol}")
    summary["anchor_caller_picks"] = caller_picks
    # A row the verdict cites is where the disputed behavior was last seen,
    # and the entry that admits that behavior's input usually sits in the
    # same module right beside it -- whether or not the route path shares
    # any word with the gap (a Chinese review note names the surface in
    # Chinese, while the route is named in code). Admit the nearest route
    # handler of each cited row's own module; the page it renders follows
    # in the same call through the link pass.
    module_entry_quota = min(2, max(1, max_candidates // 12))
    module_entry_picks: list[str] = []
    if module_entry_quota:
        for anchor in ordered_starts[:8]:
            if len(module_entry_picks) >= module_entry_quota or len(chosen) >= direct_cap + module_entry_quota:
                break
            # An anchor that is itself a route handler already is an entry;
            # the pass looks beside rows that are not (case1 BLK004).
            if (is_file_component(anchor) or anchor.source_role != "source"
                    or anchor.vendored_root or _test_path(anchor.path)
                    or _route_paths(anchor.decorators)):
                continue
            nearest = None
            best_distance = None
            for component in repository.components:
                if (component.path != anchor.path or is_file_component(component)
                        or component.source_role != "source" or component.vendored_root
                        or _test_path(component.path) or not _route_paths(component.decorators)
                        or component.component_id in chosen_ids
                        or component.component_id in (exclude_component_ids or set())):
                    continue
                distance = max(component.start_line - anchor.end_line,
                               anchor.start_line - component.end_line)
                if distance < 0:
                    continue
                if best_distance is None or distance < best_distance:
                    best_distance, nearest = distance, component
            if nearest is None or best_distance > 80:
                continue
            chosen_ids.add(nearest.component_id)
            chosen.append(nearest)
            module_entry_picks.append(f"{nearest.path}:{nearest.symbol}")
    summary["module_entry_picks"] = module_entry_picks
    # A row the walk admitted can be an accessor whose whole body delegates:
    # the computation the review needs sits one hop past the row it already
    # read (case1 C01 BLK001: the memoized weight accessor was delivered
    # while its aggregate/calculate callees -- the bodies the verdict named
    # -- stayed out, because every depth-one slot was spent on one facet's
    # vocabulary). Let the chain the walk started continue through those
    # direct callees that carry the gap's own words. The pass only adds
    # rows: the walk, caller and entry passes keep their own caps unchanged.
    continuation_quota = min(2, max(1, max_candidates // 4))
    continuation_picks: list[str] = []
    continuation_rows: list[tuple[int, CodeComponent]] = []
    for parent in walk_picked:
        for callee_id in _call_edges(parent):
            target = by_component_id.get(callee_id)
            if (target is None or is_file_component(target) or target.source_role != "source"
                    or target.vendored_root or _test_path(target.path)
                    or target.component_id in start_ids
                    or target.component_id in chosen_ids
                    or target.component_id in (exclude_component_ids or set())):
                continue
            hits = gap_terms & _semantic_tokens(target.symbol)
            if hits:
                continuation_rows.append((len(hits), target))
    continuation_rows.sort(key=lambda row: (-row[0], row[1].path.casefold(),
                                            row[1].start_line, row[1].symbol.casefold()))
    for _hits, target in continuation_rows:
        if len(continuation_picks) >= continuation_quota or len(chosen) >= max_candidates:
            break
        if target.component_id in chosen_ids:
            continue
        chosen_ids.add(target.component_id)
        chosen.append(target)
        continuation_picks.append(f"{target.path}:{target.symbol}")
    summary["anchor_callee_continuation_picks"] = continuation_picks
    # The reverse of the same chain: a computation this package already shows
    # is used in more than one place, and the row the review could not connect
    # is usually the other user -- the page or display path that consumes the
    # same result (case1 C01 BLK001: the package showed the weight calculation
    # and the memoized accessor, but not get_model, the row that turns the
    # weights into the model the home route renders, so the review could not
    # tell whether the inferred general misconception text ever reaches a
    # page). Rank the computations the package shows by the review's own
    # words, admit their unread callers -- the consumers -- then the rows that
    # reach those consumers: the surface that displays the result sits one hop
    # above the row that computes it.
    # One consumer opens the chain from the computation to its display
    # surface. A second consumer of the same computation competes with the
    # link pass that finishes that chain, and when the packet is tight the
    # surface itself is what gets cut (case1 c04 BLK003).
    consumer_quota = 1
    surface_quota = min(2, max(1, max_candidates // 4))
    consumer_picks: list[str] = []
    surface_picks: list[str] = []
    callers_of: dict[str, list[str]] = {}
    for relation in repository.relations:
        if (relation.kind == "calls" and relation.resolution != "static_ambiguous"
                and relation.target_component_id in by_component_id):
            callers_of.setdefault(relation.target_component_id, []).append(
                relation.source_component_id
            )

    def _unread_callers(component_id: str) -> list[CodeComponent]:
        unread = []
        for source_id in dict.fromkeys(callers_of.get(component_id, ())):
            source = by_component_id.get(source_id)
            if (source is None or is_file_component(source) or source.source_role != "source"
                    or source.vendored_root or _test_path(source.path)
                    or source.component_id in chosen_ids
                    or source.component_id in (exclude_component_ids or set())):
                continue
            unread.append(source)
        return unread

    def _direct_name_score(component: CodeComponent) -> float:
        # Delivered rows stay outside the lexical pool (the search does not
        # re-rank what the review already has), so the computations they call
        # would score zero there; rank those by their own name against the
        # same weights instead.
        return score_component(
            component, weights, _semantic_tokens(f"{component.symbol} {component.signature}"),
            set(), set(), set(), set(), skip_common=False,
        )[0]

    shown_ids = chosen_ids | start_ids | (exclude_component_ids or set())
    seed_components = [
        by_component_id[callee_id] for start in ordered_starts
        for callee_id in _call_edges(start)
        if callee_id in shown_ids and callee_id in by_component_id
        and not is_file_component(by_component_id[callee_id])
        and not _test_path(by_component_id[callee_id].path)
    ]
    seed_components = list({item.component_id: item for item in seed_components}.values())
    seed_components.sort(key=lambda item: (-_direct_name_score(item), item.path.casefold(),
                                           item.start_line, item.symbol.casefold()))
    consumers: list[CodeComponent] = []
    for seed in seed_components:
        if len(consumer_picks) >= consumer_quota or len(chosen) >= max_candidates:
            break
        unread = _unread_callers(seed.component_id)
        if not unread:
            continue
        unread.sort(key=lambda item: (-_direct_name_score(item), item.path.casefold(), item.start_line))
        source = unread[0]
        chosen_ids.add(source.component_id)
        chosen.append(source)
        consumer_picks.append(f"{source.path}:{source.symbol}")
        consumers.append(source)
    for consumer in consumers:
        if len(surface_picks) >= surface_quota or len(chosen) >= max_candidates:
            break
        unread = _unread_callers(consumer.component_id)
        if not unread:
            continue
        unread.sort(key=lambda item: (not (item.is_entry_candidate or _route_paths(item.decorators)),
                                      -_direct_name_score(item), item.path.casefold(), item.start_line))
        source = unread[0]
        chosen_ids.add(source.component_id)
        chosen.append(source)
        surface_picks.append(f"{source.path}:{source.symbol}")
    summary["consumer_picks"] = consumer_picks
    summary["consumer_surface_picks"] = surface_picks
    # Each open statement is its own stage so a specific unconfirmed note
    # ("no entry constructs the Course") gets a dedicated quota instead of
    # dissolving into the block's broad vocabulary.
    stages = [*missing_stages, *(statement.strip()[:400] for statement in (extra_statements or []) if statement.strip())]
    stage_groups = [
        _semantic_tokens(stage) - _TEXT_STOPWORDS for stage in stages
    ]
    # The named stages now fill what the direct passes left. Keyword matching
    # follows the execution relations, but it keeps a real share of the
    # shortlist -- most gap searches are still word-driven -- and the later
    # structural passes keep room to finish: filling every slot with lexical
    # hits can hide the route immediately beside a hit whose Python symbol
    # says nothing. The reserve can shrink the stages but never below one
    # slot per named stage.
    # One same-module neighbour is the anchor's closest unreviewed relative;
    # a second is speculative, and when it took the last slot the link pass
    # could not finish the file -> route -> page chain behind the named
    # surface (case1 c04 BLK003: exercise.html and ltlstepper arrived,
    # stepper.html did not).
    neighbor_quota = min(2, max(1, max_candidates // 12))
    route_quota = min(2, max_candidates // 4)
    entry_quota = max(2, max_candidates // 4)
    structural_reserve = min(max_candidates // 2,
                             neighbor_quota + link_quota + route_quota + entry_quota)
    stage_budget = max(min(len(stage_groups), max_candidates - len(chosen)),
                       max(1, max_candidates - len(chosen) - structural_reserve))
    quota = min(per_stage, max(1, stage_budget // max(1, len(stage_groups))))
    stage_picks: dict[str, list[str]] = {}
    for stage, group in zip(stages, stage_groups):
        if not group:
            continue
        # Rank this stage by its own words. The broad block vocabulary can
        # otherwise bury a precise implementation even inside its stage quota.
        stage_ranked = []
        stage_weights = [(term, 1.0) for term in sorted(group)]
        for row in prepared:
            component = row[0]
            score, hits = score_component(component, stage_weights, *row[1:])
            if hits:
                stage_ranked.append((score, component))
        stage_ranked.sort(
            key=lambda row: (-row[0], row[1].path.casefold(),
                             row[1].start_line, row[1].symbol.casefold())
        )
        picked: list[str] = []
        for _score, component in stage_ranked:
            if len(picked) >= quota or len(chosen) >= stage_budget:
                break
            if component.component_id in chosen_ids:
                continue
            chosen_ids.add(component.component_id)
            chosen.append(component)
            picked.append(f"{component.path}:{component.symbol}")
        stage_picks[stage] = picked
    # A route or worker next to a matching symbol may perform the behavior
    # under a generic name. Admit only close same-file source callables whose
    # source vocabulary overlaps the reported behavior. Components the block
    # already reviewed act as anchors too: their unreviewed same-module
    # neighbours are the first place a missing producer, entry or computation
    # can live, whether or not any query word reaches them.
    neighbor_picks: list[str] = []
    route_anchors = [
        item for item in chosen
        if item.is_entry_candidate or any("route(" in dec for dec in item.decorators)
    ]
    offered_anchors = [by_component_id[identifier] for identifier in (anchor_component_ids or [])
                       if identifier in by_component_id
                       and not is_file_component(by_component_id[identifier])]
    overlap_terms = stage_terms | statement_terms | block_terms
    if neighbor_quota and (route_anchors or offered_anchors):
        nearby = []
        for component, names, summaries, calls, body, decorators in prepared:
            if component.component_id in chosen_ids:
                continue
            overlap = len((names | summaries | calls | body | decorators) & overlap_terms)
            if not overlap:
                continue
            distances = [
                max(component.start_line - anchor.end_line,
                    anchor.start_line - component.end_line)
                for anchor in [*route_anchors, *offered_anchors] if anchor.path == component.path
                and (component.start_line > anchor.end_line
                     or component.end_line < anchor.start_line)
            ]
            if not distances or min(distances) > 80:
                continue
            nearby.append((min(distances), -overlap, component))
        nearby.sort(key=lambda row: (row[0], row[1], row[2].path.casefold(),
                                     row[2].start_line, row[2].symbol.casefold()))
        for _distance, _overlap, component in nearby:
            if len(neighbor_picks) >= neighbor_quota or len(chosen) >= max_candidates:
                break
            chosen_ids.add(component.component_id)
            chosen.append(component)
            neighbor_picks.append(f"{component.path}:{component.symbol}")
    summary["anchor_neighbor_picks"] = neighbor_picks
    # A claim about accepted input syntax is carried by the repository's
    # grammar or lexer definition files: they state the alternatives the
    # parser accepts, and no callable does (case1 C01 BLK006: the review
    # asked whether the keyword variants always/after reach the parser while
    # only a syntax-highlighting table was on the table, and the ANTLR
    # grammar defining both alternatives was never read). The specific
    # channel runs before the generic carrier channel: the grammar file is
    # named by the claim itself, and when the carrier quota filled the last
    # slot first the grammar file was never read (case1 baseline BLK005).
    grammar_picks: list[str] = []
    if any(_syntax_capability(function) for function in functions):
        grammar_rows = [
            row for row in carrier_prepared
            if _is_grammar_file(row[0]) and row[0].component_id not in chosen_ids
        ]
        grammar_rows.sort(key=lambda row: (
            -len(row[4] & (gap_terms | block_terms)), row[0].path.casefold(),
        ))
        for row in grammar_rows:
            if len(grammar_picks) >= 2 or len(chosen) >= max_candidates:
                break
            chosen_ids.add(row[0].component_id)
            chosen.append(row[0])
            grammar_picks.append(row[0].path)
    summary["grammar_picks"] = grammar_picks
    # A deployment or self-hosting claim is answered by operational files -- a
    # Dockerfile, a compose file, a start script, run instructions -- so those
    # keep slots even when their wording shares no term with the review.
    carrier_quota = max(4, max_candidates // 4)
    carrier_picks: list[str] = []
    if carrier_quota and any(_deployment_capability(function) for function in functions):
        carrier_rows = [
            (row, _deployment_carrier_key(row[0], row[4]))
            for row in carrier_prepared
            if row[0].component_id not in chosen_ids
        ]
        # Run scripts, dependencies and configuration fill the quota first;
        # usage and release documents join only when room is left. External
        # service facts substitute for neither. A documentation carrier whose
        # word overlap once outranked the route stays behind the callables,
        # and a grammar file serves a syntax claim, not a run claim.
        ordered_rows = sorted(
            (item for item in carrier_rows if _operational_carrier(item[0][0])),
            key=lambda item: item[1],
        )
        ordered_rows += sorted(
            (item for item in carrier_rows
             if not _operational_carrier(item[0][0]) and not _is_grammar_file(item[0][0])),
            key=lambda item: item[1],
        )[:2]
        # One manifest per name: a run that shipped several requirements.txt
        # files would otherwise spend every carrier slot on copies of the same
        # artifact and starve the entry pages the review actually asked about.
        # The shallowest path is the one the repository presents for the whole
        # tree, so deeper duplicates yield their slot (case1 BLK004).
        deduped_rows: dict[str, tuple[Any, int]] = {}
        for item in ordered_rows:
            leaf = item[0][0].path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
            depth = item[0][0].path.replace("\\", "/").count("/")
            kept = deduped_rows.get(leaf)
            if kept is None or depth < kept[1]:
                deduped_rows[leaf] = (item, depth)
        for row, _key in (item for item, _depth in deduped_rows.values()):
            if len(carrier_picks) >= carrier_quota or len(chosen) >= max_candidates:
                break
            chosen_ids.add(row[0].component_id)
            chosen.append(row[0])
            carrier_picks.append(row[0].path)
    summary["carrier_picks"] = carrier_picks
    # The review may name the surface it could not connect ("the /stepper
    # route") while the search only reaches what the route calls. A handler
    # whose own route path carries those words is that surface, so admit it
    # even when its lexical rank sits below the shortlist cut: the wiring is
    # the question, and the handler is one row (case1 BLK003). The paper's own
    # actions and objects count as those words too: an unconfirmed block
    # searches by its main operation and paper vocabulary, and the route a
    # capability needs is often named after its object ("Interactive trace
    # stepper" -> /stepper).
    route_picks: list[str] = []
    if route_quota and route_terms:
        named_routes = []
        for component in repository.components:
            if (is_file_component(component) or component.source_role != "source"
                    or component.vendored_root or _test_path(component.path)
                    or component.component_id in chosen_ids
                    or component.component_id in (exclude_component_ids or set())):
                continue
            # The path itself, not the decorator's method list: "GET" would
            # match any query that mentions a get_* helper. A glued method
            # prefix is split so '/getfeedback' answers a "feedback" search.
            paths = _route_paths(component.decorators)
            if not paths:
                continue
            if not (_route_path_terms(paths) - _ROUTE_PATH_STOPWORDS) & route_terms:
                continue
            named_routes.append(component)
        # Highest lexical rank first: the route whose own words carry the
        # paper's objects (the course a creation entry produces) beats
        # whichever alphabetically-earlier route merely shares one word.
        route_scores = {component.component_id: score for score, component, _hits in ranked}
        named_routes.sort(key=lambda item: (-route_scores.get(item.component_id, 0.0),
                                            item.path.casefold(), item.start_line,
                                            item.symbol.casefold()))
        for component in named_routes:
            if len(route_picks) >= route_quota or len(chosen) >= max_candidates:
                break
            chosen_ids.add(component.component_id)
            chosen.append(component)
            route_picks.append(f"{component.path}:{component.symbol}")
    summary["route_name_picks"] = route_picks
    # The missing link is often an edge, not a symbol: a seen request whose
    # server entry was never read, a route whose rendered page (and that
    # page's includes) was never read, or a route whose requesting callers
    # were never read. The pass follows these edges from the ordered starts,
    # two hops deep, and admits an un-reviewed row per hop. A node already
    # delivered or chosen is still expanded: the wrapper the review already
    # read is where the template behind its route is reached from, and an
    # entry round one just found must be followed in the same pass rather
    # than waiting for another round to ask again. A binding that resolves to
    # nothing leaves the bounded model selection to handle the dynamic case
    # instead of opening an unbounded crawl.

    def _leaf(name: str) -> str:
        return name.replace("\\", "/").rsplit("/", 1)[-1].casefold()

    callable_paths = {item.path for item in repository.components if not is_file_component(item)}
    route_rows: list[tuple[CodeComponent, list[str]]] = []
    files_by_name: dict[str, list[CodeComponent]] = {}
    for component in repository.components:
        if is_file_component(component):
            if (component.source_role in REVIEW_MATERIAL_ROLES and not component.vendored_root
                    and component.path not in callable_paths):
                files_by_name.setdefault(_leaf(component.path), []).append(component)
        elif component.source_role == "source" and component.decorators:
            prefixes = [prefix for prefix in map(_static_route_prefix, _route_paths(component.decorators))
                        if len(prefix) >= 2]
            if prefixes:
                route_rows.append((component, prefixes))

    def _link_window(component: CodeComponent) -> str:
        if component.component_id in windows:
            return windows[component.component_id]
        if is_file_component(component):
            return _carrier_content(root, component.path, text_cache)
        lines = _cached_file_lines(root, component.path, text_cache, max_file_bytes)
        if not lines or component.start_line <= 0:
            return ""
        start = max(1, component.start_line)
        end = min(len(lines), component.end_line or len(lines))
        return "\n".join(lines[start - 1:end]) if end >= start else ""

    link_picks: list[str] = []
    link_queue: list[CodeComponent] = []
    link_depth: dict[str, int] = {}
    related = sorted(chosen, key=lambda item: (
        0 if route_terms & _semantic_tokens(item.symbol) else 1,
        item.path.casefold(), item.start_line))
    entries: list[CodeComponent] = []
    entry_ids: set[str] = set()
    for component in [*ordered_starts, *related]:
        if component.component_id in entry_ids:
            continue
        entry_ids.add(component.component_id)
        entries.append(component)

    def _named_route(component: CodeComponent) -> int:
        terms = _route_path_terms(_route_paths(component.decorators)) - _ROUTE_PATH_STOPWORDS
        return len(terms & gap_terms)

    # The route this round's gap names is followed first: it arrived in the
    # shortlist precisely because the unresolved note names its surface, and
    # the page it renders (with that page's own includes) is where the
    # disputed behavior reaches the learner. Other entries keep their order.
    named = sorted((component for component in entries if _named_route(component)),
                   key=lambda item: (-_named_route(item), item.path.casefold(), item.start_line))
    for component in [*named, *(item for item in entries if not _named_route(item))]:
        link_depth[component.component_id] = 0
        link_queue.append(component)
    link_stop = "frontier_exhausted"
    front = 0
    while link_queue and len(link_picks) < link_quota and len(chosen) < max_candidates:
        current = link_queue.pop(0)
        front = 0
        if link_depth.get(current.component_id, 0) >= 2:
            link_stop = "depth_limit"
            continue
        window = _link_window(current)
        admitted: list[CodeComponent] = []
        if window:
            for literal in list(dict.fromkeys(_REQUEST_LITERAL_RE.findall(window)))[:12]:
                prefix = _static_route_prefix(literal)
                if len(prefix) < 2:
                    continue
                admitted.extend(route for route, prefixes in route_rows if prefix in prefixes)
            for name in list(dict.fromkeys(_RENDER_TEMPLATE_RE.findall(window)))[:6]:
                admitted.extend(files_by_name.get(_leaf(name), [])[:1])
            for name in list(dict.fromkeys(_TEMPLATE_INCLUDE_RE.findall(window)))[:6]:
                admitted.extend(files_by_name.get(_leaf(name), [])[:1])
        for path in _route_paths(current.decorators):
            prefix = _static_route_prefix(path)
            if len(prefix) < 5:
                continue
            for component_id, text in windows.items():
                if component_id == current.component_id or prefix not in text.casefold():
                    continue
                caller = by_component_id.get(component_id)
                if caller is not None:
                    admitted.append(caller)
        for component in admitted:
            if len(link_picks) >= link_quota or len(chosen) >= max_candidates:
                link_stop = "quota"
                break
            if component.vendored_root or component.component_id in link_depth:
                continue
            if is_file_component(component):
                if component.source_role not in REVIEW_MATERIAL_ROLES or component.path in callable_paths:
                    continue
            elif component.source_role != "source" or _test_path(component.path):
                continue
            link_depth[component.component_id] = link_depth.get(current.component_id, 0) + 1
            # Follow it in this pass even when the row was already delivered
            # or chosen; only the admission is skipped.
            if _route_paths(component.decorators):
                # A route this pass just admitted is where its own next hop
                # lies: the page it renders is the surface the wiring question
                # is about, and behind the rest of the queue the quota ran out
                # before that page's turn came (case1 BLK003: the stepper route
                # arrived, its page did not).
                link_queue.insert(front, component)
                front += 1
            else:
                link_queue.append(component)
            if component.component_id in chosen_ids or component.component_id in (exclude_component_ids or set()):
                continue
            chosen_ids.add(component.component_id)
            chosen.append(component)
            link_picks.append(f"{component.path}:{component.symbol}")
    summary["link_picks"] = link_picks
    summary["link_depth_limit"] = 2
    summary["link_stop"] = ("quota" if len(link_picks) >= link_quota else
                            "candidate_cap" if len(chosen) >= max_candidates else link_stop)
    # A behavior usually runs behind an entry point, and a ranking built from
    # the review's own words can spend every slot on symbols that merely share
    # them. The symbols an entry actually reaches keep a share of the slots
    # before the global ranking fills the rest.
    entry_picks: list[str] = []
    entry_reachable = _entry_reachable_component_ids(repository)
    if entry_reachable:
        for _score, component, _hits in ranked:
            if len(entry_picks) >= entry_quota or len(chosen) >= max_candidates:
                break
            if component.component_id in chosen_ids:
                continue
            if component.component_id not in entry_reachable:
                continue
            chosen_ids.add(component.component_id)
            chosen.append(component)
            entry_picks.append(f"{component.path}:{component.symbol}")
    for _score, component, _hits in ranked:
        if len(chosen) >= max_candidates:
            break
        if component.component_id in chosen_ids:
            continue
        chosen_ids.add(component.component_id)
        chosen.append(component)
    candidates = chosen[:max_candidates]
    summary["stage_picks"] = stage_picks
    summary["neighbor_picks"] = neighbor_picks
    summary["entry_reachable_components"] = len(entry_reachable)
    summary["entry_reachable_picks"] = entry_picks
    summary["candidates"] = [f"{item.path}:{item.symbol}" for item in candidates]
    return candidates, summary


def _cached_file_lines(
    root: Path,
    path: str,
    cache: dict[str, list[str] | None],
    max_file_bytes: int,
) -> list[str] | None:
    """Read one repository file once, under the same path policy as retrieval."""
    if path in cache:
        return cache[path]
    lines: list[str] | None = None
    try:
        candidate = root / path
        if not candidate.is_symlink():
            resolved = candidate.resolve(strict=True)
            if (resolved == root or root in resolved.parents) and resolved.is_file():
                if resolved.stat().st_size <= max_file_bytes:
                    lines = resolved.read_bytes().decode("utf-8-sig", errors="replace").splitlines()
    except OSError:
        lines = None
    cache[path] = lines
    return lines


def _ordinary_call_candidates(
    source: CodeComponent,
    callee: str,
    by_leaf: dict[str, list[str]],
    components_by_id: dict[str, CodeComponent],
) -> list[str]:
    """Keep unknown receivers out of global name-only callable matching.

    A qualified expression names the receiver's member, not an arbitrary
    repository function with that leaf. Only a same-file qualified definition
    or an explicit self/cls/this member of the caller's indexed owner resolves
    here. Imported aliases and dynamically typed receivers stay unresolved.
    """
    leaf = callee.rsplit(".", 1)[-1].casefold()
    candidates = list(dict.fromkeys(by_leaf.get(leaf, [])))
    local = [identifier for identifier in candidates
             if components_by_id[identifier].path == source.path
             and components_by_id[identifier].symbol.casefold() == callee.casefold()]
    if local or "." not in callee:
        return local or candidates
    parts = callee.split(".")
    owner = source.symbol.rpartition(".")[0]
    if len(parts) == 2 and parts[0] in {"self", "cls", "this"} and owner:
        qualified = f"{owner}.{parts[1]}".casefold()
        return [identifier for identifier in candidates
                if components_by_id[identifier].path == source.path
                and components_by_id[identifier].symbol.casefold() == qualified]
    return []


def _extend_static_call_candidates(
    repository: RepositoryIndex,
    callable_infos: dict[str, Any],
    components_by_id: dict[str, CodeComponent],
) -> None:
    by_leaf: dict[str, list[str]] = {}
    for component in components_by_id.values():
        if is_owned_callable_component(component):
            by_leaf.setdefault(component.symbol.rsplit(".", 1)[-1].casefold(), []).append(component.component_id)
    existing_relation_ids = {item.relation_id for item in repository.relations}
    for source_id, callable_info in callable_infos.items():
        source = components_by_id[source_id]
        if not is_owned_source_component(source):
            continue
        sites = list(getattr(callable_info, "call_sites", []))
        if not sites:
            repository.unresolved_calls.extend(
                {"source_component_id": source_id, "callee": callee,
                 "reason": "scanner did not retain a call-site line"}
                for callee in _strings(getattr(callable_info, "calls", []))
            )
        for site in sites:
            if site.get("kind") in {"module_import", "runtime_load"}:
                continue
            callee = _string(site.get("callee"))
            if not callee:
                continue
            candidates = ([] if site.get("kind") == "unresolved_registration" else
                          _ordinary_call_candidates(source, callee, by_leaf, components_by_id))
            line = int(site.get("line", 0) or 0)
            if not candidates:
                repository.unresolved_calls.append({
                    "source_component_id": source_id,
                    "callee": callee,
                    "path": source.path,
                    "line": str(line),
                    "reason": ("callback activation could not be resolved"
                               if site.get("kind") == "unresolved_registration" else
                               "qualified receiver could not be resolved to an indexed local owner"
                               if "." in callee else "no indexed repository callable matched"),
                    "kind": str(site.get("kind", "call")),
                    "registration_callee": str(site.get("registration_callee", "")),
                })
                continue
            line_text = _source_window_line(callable_info, line)
            for target_id in candidates:
                relation_kind = "routes_to" if site.get("kind") == "registration" else "calls"
                relation_id = "CR_" + _short_hash(f"{source_id}\0{target_id}\0{line}\0{callee}\0{relation_kind}")
                if relation_id in existing_relation_ids:
                    continue
                existing_relation_ids.add(relation_id)
                evidence_id = "CE_" + _short_hash(f"call\0{relation_id}")
                repository.evidence.append(SystemEvidence(
                    evidence_id=evidence_id,
                    kind="call_site",
                    locator=f"{source.path}:{line}" if line else f"{source.path}:{source.symbol}",
                    claim=f"Static scanner recorded call expression {callee!r} from {source.symbol!r}.",
                    source_hash=hashlib.sha256(line_text.encode("utf-8")).hexdigest() if line_text else "",
                    directly_observed=False,
                ))
                repository.relations.append(CodeProcessRelation(
                    relation_id=relation_id,
                    source_component_id=source_id,
                    target_component_id=target_id,
                    kind=relation_kind,
                    evidence_ids=[evidence_id],
                    resolution=("static_registration" if relation_kind == "routes_to" else "static_candidate")
                    if len(candidates) == 1 else "static_ambiguous",
                ))


def _resolve_new_targets(
    repository: RepositoryIndex,
    new_components: dict[str, CodeComponent],
    components_by_id: dict[str, CodeComponent],
) -> None:
    by_leaf: dict[str, list[str]] = {}
    new_leaves = {component.symbol.rsplit(".", 1)[-1].casefold() for component in new_components.values()
                  if is_owned_callable_component(component)}
    for component in components_by_id.values():
        leaf = component.symbol.rsplit(".", 1)[-1].casefold()
        if is_owned_callable_component(component) and leaf in new_leaves:
            by_leaf.setdefault(leaf, []).append(component.component_id)
    remaining: list[dict[str, str]] = []
    existing_relation_ids = {item.relation_id for item in repository.relations}
    for unresolved in repository.unresolved_calls:
        if unresolved.get("kind") in {"module_import", "runtime_load", "unresolved_registration"}:
            # A module specifier is not a callable name. Its scoped loader
            # record is resolved only by _resolve_module_load_candidates.
            remaining.append(unresolved)
            continue
        callee = unresolved.get("callee", "")
        source_id = unresolved.get("source_component_id", "")
        source = components_by_id.get(source_id)
        if source is None or not is_owned_source_component(source):
            remaining.append(unresolved)
            continue
        candidates = _ordinary_call_candidates(source, callee, by_leaf, components_by_id)
        if not candidates:
            remaining.append(unresolved)
            continue
        line = int(unresolved.get("line", 0) or 0)
        for target_id in candidates:
            relation_kind = "routes_to" if unresolved.get("kind") == "registration" else "calls"
            relation_id = "CR_" + _short_hash(f"{source_id}\0{target_id}\0{line}\0{callee}\0{relation_kind}")
            if relation_id in existing_relation_ids:
                continue
            existing_relation_ids.add(relation_id)
            evidence_id = "CE_" + _short_hash(f"call\0{relation_id}")
            repository.evidence.append(SystemEvidence(
                evidence_id=evidence_id,
                kind="call_site",
                locator=f"{source.path}:{line}" if line else f"{source.path}:{source.symbol}",
                claim=f"An earlier unresolved call named {callee!r} now has an indexed local candidate.",
                directly_observed=False,
            ))
            repository.relations.append(CodeProcessRelation(
                relation_id=relation_id,
                source_component_id=source_id,
                target_component_id=target_id,
                kind=relation_kind,
                evidence_ids=[evidence_id],
                resolution=("static_registration" if relation_kind == "routes_to" else "static_candidate")
                if len(candidates) == 1 else "static_ambiguous",
            ))
    repository.unresolved_calls = remaining


def expand_function_candidates(
    paper_system: SystemDescription,
    snapshot: Any,
    repository: RepositoryIndex,
    function_mappings: list[FunctionMapping],
    *,
    max_additional_per_function: int = 4,
    max_scanned_symbols: int = 50_000,
) -> list[FunctionMapping]:
    """Search scanner-retained but unindexed symbols within a strict bound."""
    by_function = {item.function_id: item for item in function_mappings}
    indexed_keys = {
        (item.path, item.symbol, item.start_line)
        for item in repository.components if item.kind not in {"file", "module"}
    }
    existing_ids = {item.component_id for item in repository.components}
    component_by_id = {item.component_id: item for item in repository.components}
    active_function_ids = {
        item.function_id for item in paper_system.functions
        if item.function_id in by_function
    }
    files = list(getattr(snapshot, "files", []))
    scan_count = 0
    capped = False
    additions_by_function: dict[str, list[tuple[float, CodeComponent, SystemEvidence, list[str]]]] = {
        function.function_id: [] for function in paper_system.functions
    }
    new_callable_infos: dict[str, Any] = {}
    callable_info_by_component: dict[str, Any] = {}

    for file_info in files:
        path = str(getattr(file_info, "path", ""))
        source_role = "test" if _test_path(path) else "source"
        for callable_info in getattr(file_info, "callables", []):
            key = (path, str(getattr(callable_info, "qualified_name", "")), int(getattr(callable_info, "start_line", 0) or 0))
            if key in indexed_keys:
                continue
            if scan_count >= max_scanned_symbols:
                capped = True
                break
            scan_count += 1
            if source_role != "source" or getattr(file_info, "vendored_root", ""):
                continue
            component, evidence = _callable_component(file_info, callable_info)
            component_id = component.component_id
            if component_id in existing_ids:
                continue
            callable_info_by_component[component_id] = callable_info
            existing_ids.add(component_id)
            for function in paper_system.functions:
                if function.function_id not in active_function_ids:
                    continue
                score, overlap = _function_component_score(function, component)
                if score > 0:
                    additions_by_function[function.function_id].append((score, component, evidence, overlap))
    if capped:
        repository.scan_limits.append(
            f"targeted candidate expansion stopped after {max_scanned_symbols} omitted callable symbols; unscanned symbols remain unknown"
        )
    else:
        repository.scan_limits.append(
            f"targeted candidate expansion completed over {scan_count} scanner-retained callable symbols outside the initial index"
        )

    new_components: dict[str, CodeComponent] = {}
    new_evidence: dict[str, SystemEvidence] = {}
    for function_id, candidates in additions_by_function.items():
        candidates.sort(key=lambda row: (-row[0], row[1].path.casefold(), row[1].start_line, row[1].symbol.casefold()))
        chosen = candidates[:max_additional_per_function]
        mapping = by_function[function_id]
        for _score, component, evidence, _overlap in chosen:
            if component.component_id not in mapping.component_ids:
                mapping.component_ids.append(component.component_id)
            if evidence.evidence_id not in mapping.evidence_ids:
                mapping.evidence_ids.append(evidence.evidence_id)
            new_components[component.component_id] = component
            new_evidence[evidence.evidence_id] = evidence
            new_callable_infos[component.component_id] = callable_info_by_component[component.component_id]
        if chosen:
            mapping.rationale += f" Targeted expansion added {len(chosen)} additional candidate(s) after scanning omitted symbols."
    repository.components.extend(new_components.values())
    repository.evidence.extend(new_evidence.values())
    component_by_id.update(new_components)
    _extend_static_call_candidates(repository, new_callable_infos, component_by_id)
    if repository.analysis_version and new_components:
        from fidelity_eva.repository_analysis.engine import analyze_repository
        repository.analysis_component_limit += len(new_components)
        analyze_repository(repository)
    _resolve_new_targets(repository, new_components, component_by_id)
    _entry_referenced_sources(repository, files)
    return [by_function[item.function_id] for item in paper_system.functions]


def propose_flow_mappings(
    paper_system: SystemDescription,
    repository: RepositoryIndex,
    function_mappings: list[FunctionMapping],
    *,
    max_path_depth: int = 4,
) -> list[FlowMapping]:
    """Find bounded static call paths between candidate endpoint components."""
    endpoints = {item.function_id: item.component_ids for item in function_mappings}
    source_component_ids = {
        item.component_id for item in repository.components if is_owned_source_component(item)
    }
    graph: dict[str, list[CodeProcessRelation]] = {}
    for relation in repository.relations:
        if (
            relation.kind in {"calls", "routes_to"}
            and relation.resolution != "static_ambiguous"
            and relation.source_component_id in source_component_ids
            and relation.target_component_id in source_component_ids
        ):
            graph.setdefault(relation.source_component_id, []).append(relation)
    for edges in graph.values():
        edges.sort(key=lambda item: item.relation_id)
    incoming: dict[str, list[CodeProcessRelation]] = {}
    for edges in graph.values():
        for edge in edges:
            incoming.setdefault(edge.target_component_id, []).append(edge)

    results: list[FlowMapping] = []
    for paper_relation in paper_system.relations:
        starts = set(endpoints.get(paper_relation.source_function_id, []))
        targets = set(endpoints.get(paper_relation.target_function_id, []))
        found_paths: list[list[CodeProcessRelation]] = []
        for start_node in sorted(starts):
            queue = deque([(start_node, [])])
            visited_depth = {start_node: 0}
            while queue:
                node, path = queue.popleft()
                if node in targets and path:
                    found_paths.append(path)
                    if len(found_paths) >= 8:
                        break
                    continue
                if len(path) >= max_path_depth:
                    continue
                for edge in graph.get(node, []):
                    next_node = edge.target_component_id
                    if next_node in visited_depth:
                        continue
                    visited_depth[next_node] = len(path) + 1
                    queue.append((next_node, [*path, edge]))
            if len(found_paths) >= 8:
                break
        common_caller_edges: list[CodeProcessRelation] = []
        if not found_paths:
            for source_id in sorted(starts):
                for target_id in sorted(targets):
                    source_callers = {edge.source_component_id: edge for edge in incoming.get(source_id, [])}
                    target_callers = {edge.source_component_id: edge for edge in incoming.get(target_id, [])}
                    for caller_id in sorted(set(source_callers) & set(target_callers)):
                        common_caller_edges.extend((source_callers[caller_id], target_callers[caller_id]))
        if found_paths:
            path_edges = list(dict.fromkeys(
                edge.relation_id for path in found_paths for edge in path
            ))
            evidence_ids = list(dict.fromkeys(
                evidence_id
                for path in found_paths
                for edge in path
                for evidence_id in edge.evidence_ids
            ))
            results.append(FlowMapping(
                relation_id=paper_relation.relation_id,
                code_relation_ids=path_edges,
                status="insufficient_evidence",
                evidence_ids=evidence_ids,
                rationale=(
                    "A bounded static call-path candidate connects mapped endpoint candidates. "
                    "This does not establish matching data, condition, order semantics, or runtime execution."
                ),
                execution_status="completed",
            ))
        elif common_caller_edges:
            sibling_edges = list(dict.fromkeys(edge.relation_id for edge in common_caller_edges))
            evidence_ids = list(dict.fromkeys(
                evidence_id
                for edge in common_caller_edges
                for evidence_id in edge.evidence_ids
            ))
            results.append(FlowMapping(
                relation_id=paper_relation.relation_id,
                code_relation_ids=sibling_edges,
                status="insufficient_evidence",
                evidence_ids=evidence_ids,
                rationale=(
                    "A common caller statically invokes both mapped endpoint candidates. "
                    "Inspect that caller's source for order, branch control, and data handoff."
                ),
            ))
        else:
            results.append(FlowMapping(
                relation_id=paper_relation.relation_id,
                status="insufficient_evidence",
                missing_link=(
                    "No call path was resolved within the indexed candidates and depth budget; "
                    "the connection is unconfirmed, not proven absent."
                ),
                rationale=(
                    "Candidate retrieval or static call resolution may have missed wrappers, "
                    "imports, dynamic dispatch, cross-process handoffs, or data-mediated connections."
                ),
                execution_status="completed",
            ))
    return results


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _source_window_line(callable_info: Any, absolute_line: int) -> str:
    start = int(getattr(callable_info, "start_line", 0) or 0)
    window = str(getattr(callable_info, "source_window", ""))
    if absolute_line < start or not window:
        return ""
    lines = window.splitlines()
    relative = absolute_line - start
    return lines[relative] if 0 <= relative < len(lines) else ""


_TOKEN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "function", "functions", "in", "is", "it", "of", "on", "or", "system",
    "the", "this", "to", "with", "data", "value", "values", "input", "inputs",
    "output", "outputs", "result", "results", "process", "processing", "using",
}


def _semantic_tokens(value: str) -> set[str]:
    """Small, dependency-free identifier/text tokenizer for retrieval only."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    tokens: set[str] = set()
    # Keep the whole identifier as well as its CamelCase words: a paper's
    # WidgetDecoder must also match widgetdecoder_train.py, whose spelling
    # gives us no word boundaries to split.
    words = set(re.findall(r"[a-z0-9]+", expanded.casefold()))
    words.update(re.findall(r"[a-z0-9]+", value.casefold()))
    # Fine-tuning is commonly implemented by a function called train. Retain
    # the literal terms too; aliases are routing hints, not behavior evidence.
    # Past participles ("apply fine-tuned models", "load trained weights")
    # describe an input artifact, so they must not add a training action.
    if re.search(r"\bfine[-_\s]*tun(?:e|es|ing)\b", expanded, re.I):
        words.add("train")
    if words & {"training", "trainer", "trainers"}:
        words.add("train")
    for token in words:
        if len(token) < 3 or token in _TOKEN_STOPWORDS:
            continue
        if token.endswith("ies") and len(token) > 5:
            token = token[:-3] + "y"
        elif token.endswith("es") and len(token) > 5:
            token = token[:-2]
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 4:
            token = token[:-1]
        if token not in _TOKEN_STOPWORDS:
            tokens.add(token)
    cjk = re.findall(r"[\u3400-\u9fff]+", value)
    for phrase in cjk:
        if len(phrase) == 1:
            tokens.add(phrase)
        else:
            tokens.update(phrase[index:index + 2] for index in range(len(phrase) - 1))
    return tokens


def _test_path(path: str) -> bool:
    return is_test_path(path)


def _callable_is_entry(file_info: Any, callable_info: Any) -> bool:
    """Only executable module bodies and language entry symbols start a walk."""
    if (not getattr(file_info, "is_entry_candidate", False)
            or getattr(file_info, "vendored_root", "")
            or _test_path(str(getattr(file_info, "path", "")))):
        return False
    if getattr(callable_info, "kind", "") == "module":
        return True
    language = str(getattr(file_info, "language", "")).casefold()
    if language in {"python", "javascript", "typescript"}:
        return False
    symbol = str(getattr(callable_info, "qualified_name", ""))
    return symbol.rsplit(".", 1)[-1].casefold() == "main"


def _repo_file_role(file_info: Any) -> str:
    path = str(getattr(file_info, "path", ""))
    if _test_path(path):
        return "test"
    if getattr(file_info, "is_config", False):
        return "configuration"
    if getattr(file_info, "is_support", False):
        return "documentation"
    suffix = Path(path).suffix.casefold()
    if suffix in DATA_FILE_SUFFIXES | {".json"}:
        return "data"
    if any(part.casefold() in {"generated", "build", "dist", "coverage", "target"} for part in Path(path).parts):
        return "generated"
    if getattr(file_info, "language", "") or getattr(file_info, "callables", []):
        return "source"
    return "other"


def _ast_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_ast_name(node.value)}.{node.attr}"
    return ""


def _is_logging_only_statement(node: ast.stmt) -> bool:
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    name = _ast_name(node.value.func).casefold()
    return name == "print" or name.startswith(("log.", "logger.", "logging."))
