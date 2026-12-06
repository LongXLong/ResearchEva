"""Per-run source cache, dependency expansion and evidence registration."""
from __future__ import annotations
import ast
import re
import textwrap
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any
from fidelity_eva import system_fidelity
from fidelity_eva.repo_scan import scan_repository
from fidelity_eva.system_repository import merge_targeted_scan
from fidelity_eva.system_repository import is_file_component
from fidelity_eva.repository_scope import is_owned_source_component, is_test_path
TARGETED_SOURCE_CHARS = 10_000
MAX_CORE_SOURCE_CHARS = 80_000
FILE_TOPIC_CHARS = 12_000
INITIAL_BLOCK_EXTRA_CANDIDATES = 4
INITIAL_BLOCK_DEPENDENCIES = 8
INITIAL_FUNCTION_ANCHORS = 24

class SourceRetriever:
    def __init__(self, repository, issues, dependency_records, *, expand_dependencies=True):
        self.repository = repository
        self.issues = issues
        self.dependency_records = dependency_records
        self.expand_dependencies = expand_dependencies
        self.component_by_id = {c.component_id: c for c in repository.components}
        self.retrieved_by_component = {}
        self.retrieved_limits = {}
        self._topic_line_cache: dict[str, list[str] | None] = {}
        # Review workers share one retriever across a thread pool. The retrieve
        # path below rewrites this repository's evidence list, and two workers
        # missing the same component interleaved remove-then-append into two rows
        # with one evidence id: measured on a real batch, Focus and Bloom showed
        # group-to-group variation in duplicate-id errors while every
        # deterministically-produced count was identical, which is the race
        # signature. One lock around the mutation closes it.
        self._evidence_lock = threading.Lock()

    def sync_components(self) -> list[str]:
        """Refresh the routing map after bounded discovery changes the index."""
        previous_ids = set(self.component_by_id)
        self.component_by_id = {component.component_id: component for component in self.repository.components}
        return [identifier for identifier in self.component_by_id if identifier not in previous_ids]

    def trace_input(self, component_id: str, subject_id: str, *, query: str = "",
                    max_components: int = 12, max_depth: int = 3,
                    max_chars: int = TARGETED_SOURCE_CHARS) -> list[tuple[Any, Any, Any]]:
        """Read actual argument bindings and local/state producer candidates."""
        from fidelity_eva.source_chain_tracing import trace_chain
        return trace_chain(self, component_id, subject_id, kind="input", query=query,
                           max_components=max_components, max_depth=max_depth, max_chars=max_chars)

    def trace_consumer(self, component_id: str, subject_id: str, *, query: str = "",
                       max_components: int = 12, max_depth: int = 3,
                       max_chars: int = TARGETED_SOURCE_CHARS) -> list[tuple[Any, Any, Any]]:
        """Read return uses, render context and literal template/script consumers."""
        from fidelity_eva.source_chain_tracing import trace_chain
        return trace_chain(self, component_id, subject_id, kind="consumer", query=query,
                           max_components=max_components, max_depth=max_depth, max_chars=max_chars)

    def follow_callers(self, component_ids: list[str], subject_id: str, *,
                       max_callers: int = 8, max_per_root: int = 2,
                       max_chars: int = TARGETED_SOURCE_CHARS) -> list[tuple[Any, Any, Any]]:
        """Read bounded direct caller candidates, preserving ambiguous edges."""
        self.sync_components()
        max_callers = max(0, min(int(max_callers), 24))
        max_per_root = max(0, min(int(max_per_root), 8))
        roots = list(dict.fromkeys(component_ids))
        queues = {}
        eligible_ids = set()
        ambiguous = []
        for identifier in roots:
            relations = []
            for relation in self.repository.relations:
                if relation.kind not in {"calls", "routes_to"} or relation.target_component_id != identifier:
                    continue
                caller = self.component_by_id.get(relation.source_component_id)
                if caller is None or caller.component_id in roots or not is_owned_source_component(caller):
                    continue
                if relation.resolution == "static_ambiguous":
                    ambiguous.append({"root_component_id": identifier, "caller_component_id": caller.component_id,
                                      "relation_id": relation.relation_id, "resolution": relation.resolution,
                                      "candidate_only": True})
                    continue
                relations.append((caller, relation))
            relations.sort(key=lambda item: (not item[0].is_entry_candidate,
                                            not bool(item[0].decorators),
                                            item[0].path.casefold(), item[0].start_line,
                                            item[1].relation_id))
            unique = {}
            for caller, relation in relations:
                unique.setdefault(caller.component_id, (caller, relation))
            eligible_ids.update(unique)
            queues[identifier] = list(unique.values())[:max_per_root]
        selected = {}
        paths = []
        for position in range(max_per_root):
            for root, queue in queues.items():
                if position >= len(queue):
                    continue
                caller, relation = queue[position]
                if len(selected) >= max_callers and caller.component_id not in selected:
                    continue
                selected[caller.component_id] = caller
                paths.append({"source_component_id": root, "target_component_id": caller.component_id,
                              "relation_id": relation.relation_id, "direction": "incoming",
                              "reason": "indexed_direct_caller", "resolution": relation.resolution,
                              "candidate_only": True})
        rows = []
        for caller in selected.values():
            obtained = self.retrieve(caller.component_id, max_chars, complete=True)
            if obtained is not None:
                rows.append((caller, replace(obtained[0], review_role="execution", review_priority=1), obtained[1]))
        self.dependency_records.append({"subject_type": "paper_block_caller_search", "subject_id": subject_id,
                                        "candidate_only": True, "root_component_ids": roots,
                                        "max_callers": max_callers, "max_per_root": max_per_root,
                                        "paths": paths, "ambiguous_paths": ambiguous,
                                        "added_component_ids": list(selected),
                                        "omitted_component_ids": sorted(eligible_ids - set(selected)),
                                        "offered_for_packing_component_ids": [row[0].component_id for row in rows]})
        return rows

    def rescan_file(self, component_id: str, *, max_file_bytes: int = 1_000_000,
                    max_symbols: int = 2000, subject_id: str = "") -> dict[str, Any]:
        """Reindex one known file within strict path and scanner byte limits."""
        self.sync_components()
        record = {"subject_type": "repository_file_rescan", "subject_id": subject_id,
                  "candidate_only": True, "requested_component_id": component_id,
                  "execution_status": "failed", "component_ids": [], "added_component_ids": []}
        component = self.component_by_id.get(component_id)
        try:
            if component is None:
                raise ValueError("unknown component requested for file rescan")
            max_file_bytes = max(0, min(int(max_file_bytes), 8_000_000))
            root = Path(self.repository.root).resolve(strict=True)
            candidate = root / component.path
            if candidate.is_symlink():
                raise ValueError("rescan path is a symlink outside scanner evidence policy")
            resolved = candidate.resolve(strict=True)
            if resolved != root and root not in resolved.parents:
                raise ValueError("rescan path resolves outside repository root")
            if not resolved.is_file():
                raise ValueError("rescan path is not a regular file")
            snapshot = scan_repository(root, only_paths=[component.path], max_read_bytes=max_file_bytes)
            if len(snapshot.files) != 1:
                raise ValueError("selected path is excluded by scanner evidence policy")
            if snapshot.files[0].read_error:
                raise OSError(snapshot.files[0].read_error)
            # The reindex rewrites the shared component list while review workers
            # may be iterating it; it runs under the same lock as the evidence
            # rewrite so the two cannot interleave.
            with self._evidence_lock:
                record.update(merge_targeted_scan(self.repository, snapshot, max_symbols=max_symbols))
            record.update(execution_status="completed", max_file_bytes=max_file_bytes, path=component.path)
            self.sync_components()
            self._topic_line_cache.pop(component.path, None)
            for identifier, item in self.component_by_id.items():
                if item.path == component.path:
                    self.retrieved_by_component.pop(identifier, None)
                    self.retrieved_limits.pop(identifier, None)
        except (OSError, RuntimeError, ValueError) as exc:
            record["error"] = str(exc)
            self.issues.append(f"targeted repository rescan failed: {exc}")
        self.dependency_records.append(record)
        return record

    def retrieve(self,
        component_id: str,
        max_chars: int = TARGETED_SOURCE_CHARS,
        focus_lines: set[int] | None = None,
        *, complete: bool = False,
    ) -> tuple[system_fidelity.RetrievedCodeSource, system_fidelity.SystemEvidence] | None:
        if component_id not in self.component_by_id:
            self.sync_components()
        component = self.component_by_id.get(component_id)
        if component is not None and (component.vendored_root or component.source_role == "test"
                or is_test_path(component.path)):
            return None
        if component_id in self.retrieved_by_component:
            previous = self.retrieved_by_component[component_id]
            focus = set(previous[0].focus_lines) | (focus_lines or set())
            component = self.component_by_id.get(component_id)
            file_material = component is not None and is_file_component(component)
            # A file row is never re-submitted larger than the requested
            # window: the cache may hold a full read, but this round's
            # submission is a fresh bounded window with its own line ranges
            # and evidence, so a cached full text cannot leak into a packet
            # that asked for a topic window.
            oversized = file_material and len(previous[0].text) > max_chars
            if not oversized and (not previous[0].truncated or (not complete and
                max_chars <= self.retrieved_limits[component_id] and focus <= set(previous[0].focus_lines)
            )):
                previous[0].focus_lines = sorted(focus)
                return previous
            focus_lines = focus
            if not file_material:
                max_chars = max(max_chars, self.retrieved_limits[component_id])
        component = self.component_by_id.get(component_id)
        if component is None:
            self.issues.append(f"unknown candidate component requested for source retrieval: {component_id}")
            return None
        source = system_fidelity.retrieve_component_source(
            self.repository,
            component,
            max_chars=max_chars,
            focus_lines=focus_lines,
        )
        component.structural_signals = system_fidelity.inspect_placeholder_signals(
            component,
            source,
        )
        evidence = source.evidence()
        if evidence is None:
            self.issues.append(f"source retrieval failed for {component.path}:{component.symbol}: {source.error}")
            return None
        self.retrieved_by_component[component_id] = (source, evidence)
        self.retrieved_limits[component_id] = max_chars
        if complete and source.truncated and max_chars < MAX_CORE_SOURCE_CHARS:
            return self.retrieve(component_id, min(MAX_CORE_SOURCE_CHARS, max_chars * 2),
                                 focus_lines, complete=True)
        with self._evidence_lock:
            self.repository.evidence = [item for item in self.repository.evidence
                                        if item.evidence_id != evidence.evidence_id]
            self.repository.evidence.append(evidence)
        return source, evidence

    def file_topic_window(self, component_id: str, terms: set[str]):
        """A file row's bounded window around the lines the question names."""
        component = self.component_by_id.get(component_id)
        if component is None:
            return None
        root = Path(self.repository.root).resolve()
        focus = set(system_fidelity.file_topic_lines(root, component.path, terms,
                                                     self._topic_line_cache))
        return self.retrieve(component_id, FILE_TOPIC_CHARS, focus or None, complete=False)

    def initialization_components(self, component_ids: list[str]) -> list[Any]:
        """Route instance-state review to uniquely indexed local constructors.

        This is candidate selection only. It does not assume construction,
        inheritance resolution or that every field matters to the paper claim.
        """
        result = []
        seen = set(component_ids)
        for identifier in component_ids:
            component = self.component_by_id.get(identifier)
            if component is None or component.kind not in {"method", "function"} or "." not in component.symbol:
                continue
            owner = component.symbol.rsplit(".", 1)[0]
            matches = [item for item in self.repository.components
                       if item.path == component.path and item.symbol == owner + ".__init__"
                       and item.kind in {"method", "function"} and item.source_role == "source" and not item.vendored_root]
            if len(matches) == 1 and matches[0].component_id not in seen:
                result.append(matches[0])
                seen.add(matches[0].component_id)
        return result

    def repository_scope_rows(self) -> list[tuple[Any, Any, Any]]:
        """Read at most one README and one manifest as responsibility context.

        These are source-grounded routing materials, never function/call proof.
        The ordinary per-run cache avoids rereading them for every block.
        """
        candidates = [component for component in self.repository.components
                      if is_file_component(component)
                      and component.source_role in {"documentation", "configuration"}
                      and (Path(component.path).stem.casefold().startswith("readme")
                           or Path(component.path).name.casefold() in {
                               "package.json", "pyproject.toml", "cargo.toml", "go.mod", "pom.xml"})]
        candidates.sort(key=lambda component: (len(Path(component.path).parts), component.path.casefold()))
        rows, roles = [], set()
        for component in candidates:
            if component.source_role in roles:
                continue
            obtained = self.retrieve(component.component_id, max_chars=3_000)
            if obtained is not None:
                rows.append((component, replace(obtained[0], review_role="responsibility", review_priority=5), obtained[1]))
                roles.add(component.source_role)
        return rows

    def initial_block_rows(self, component_ids: list[str], candidate_groups: list[list[str]],
                           block_id: str) -> list[tuple[Any, Any, Any]]:
        """Supplement the coarse shortlist once, before its first LLM review.

        The per-function source cap must not permanently hide the next ranked
        candidate. Share a small reserve across functions, then follow bounded
        execution dependencies. Detailed mode retains its existing wider policy.
        """
        self.sync_components()
        if self.expand_dependencies:
            return self.execution_rows(component_ids, "paper_block", block_id)
        roots = list(dict.fromkeys(component_ids))
        # Keep bounded per-function definitions when the block union fills
        # before a later function's second-ranked candidate. These are routing
        # candidates, not correspondence or execution certificates.
        anchor_roots = list(dict.fromkeys(
            group[rank] for rank in range(2) for group in candidate_groups
            if rank < len(group) and group[rank] in self.component_by_id
        ))[:INITIAL_FUNCTION_ANCHORS]
        anchor_additions = [identifier for identifier in anchor_roots if identifier not in roots]
        roots.extend(anchor_additions)
        supplemental = []
        for rank in range(max(map(len, candidate_groups), default=0)):
            for group in candidate_groups:
                if rank >= len(group):
                    continue
                candidate = group[rank]
                if candidate not in roots and candidate in self.component_by_id:
                    roots.append(candidate)
                    supplemental.append(candidate)
                    if len(supplemental) == INITIAL_BLOCK_EXTRA_CANDIDATES:
                        break
            if len(supplemental) == INITIAL_BLOCK_EXTRA_CANDIDATES:
                break
        rows = self.execution_rows(roots, "paper_block", block_id,
                                   expand_dependencies=True,
                                   max_additional=INITIAL_BLOCK_DEPENDENCIES)
        record = self.dependency_records[-1]
        record["supplemental_candidate_ids"] = supplemental
        record["function_anchor_candidate_ids"] = anchor_additions
        record["selection_policy"] = "bounded_block_initial_with_direct_callers"
        # A shared computation-expansion cap can hide the direct call for a
        # later function. Reserve one-hop callers independently, rotating the
        # original per-function shortlist before peripheral block candidates.
        caller_roots = list(dict.fromkeys([*anchor_roots, *roots]))
        caller_rows = self.follow_callers(caller_roots, block_id,
                                         max_callers=24, max_per_root=1)
        record["direct_caller_component_ids"] = [row[0].component_id for row in caller_rows]
        by_id = {row[0].component_id: row for row in rows}
        for row in caller_rows:
            previous = by_id.get(row[0].component_id)
            if previous is None or (previous[1].truncated and not row[1].truncated):
                by_id[row[0].component_id] = row
        scope_rows = self.repository_scope_rows()
        record["scope_material_component_ids"] = [row[0].component_id for row in scope_rows]
        for row in scope_rows:
            by_id[row[0].component_id] = row
        return list(by_id.values())

    def execution_rows(self,component_ids: list[str], subject_type: str, subject_id: str,
                       max_chars: int = TARGETED_SOURCE_CHARS, *,
                       expand_dependencies: bool | None = None,
                       max_additional: int | None = None,
                       topic_terms: set[str] | None = None) -> list[tuple[Any, Any, Any]]:
        self.sync_components()
        expand = self.expand_dependencies if expand_dependencies is None else expand_dependencies
        if not expand:
            initializers = self.initialization_components(component_ids)[:8]
            initializer_ids = {item.component_id for item in initializers}
            rows = []
            # The initializer list, not its id set, orders the tail rows: a set
            # iterates by hash seed, and two runs of the same input then build
            # different packets (cache misses, drifting verdicts).
            for component_id in dict.fromkeys([*component_ids, *(item.component_id for item in initializers)]):
                component = self.component_by_id.get(component_id)
                if component is not None and is_file_component(component):
                    # File-level materials are read as a bounded topic window.
                    obtained = self.file_topic_window(component_id, set(topic_terms or ()))
                else:
                    obtained = self.retrieve(component_id, max_chars, complete=True)
                if obtained is not None:
                    role = "initialization" if component_id in initializer_ids else "execution"
                    source = replace(obtained[0], review_role=role, review_priority=0 if role == "initialization" else 1)
                    rows.append((self.component_by_id[component_id], source, obtained[1]))
            return rows
        additions, record = system_fidelity.expand_execution_dependencies(
            self.repository, component_ids,
            max_additional=(max_additional if max_additional is not None else
                            24 if subject_type in {"paper_block", "paper_block_corroboration"} else 8),
        )
        focus = record["focus_lines_by_component"]
        # Once an input producer is selected, keep its actual call site in the
        # caller's bounded excerpt instead of spending that window on unrelated
        # early conditions. The producer body is submitted as its own row.
        argument_paths = [path for path in record["paths"]
                          if path["reason"] == "call_argument_dependency"]
        initial_ids = [*component_ids, *(item.component_id for item in additions)]
        initializers = self.initialization_components(component_ids)
        # Keep a small reserve for the selected owners' actual input state.
        # Constructors of newly encountered helpers cannot evict a calculation
        # chain merely because they exist. Initialization remains evidence,
        # including overwritten inputs; no structural hint becomes a verdict.
        allowance = record["max_additional"]
        bridges = {edge["target_component_id"] for edge in record.get("main_chain_paths", [])} - set(component_ids)
        def input_state_rank(component):
            obtained = self.retrieve(component.component_id, max_chars, complete=True)
            try:
                tree = ast.parse(textwrap.dedent(obtained[0].text)) if obtained else None
                owner = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
                parameters = len([a for a in owner.args.args if a.arg not in {"self", "cls"}])
            except (SyntaxError, ValueError, StopIteration, AttributeError):
                parameters = 0
            return -parameters, component.path, component.start_line
        initializers.sort(key=input_state_rank)
        omitted_initializers = initializers[min(max(1, allowance // 4), max(0, allowance - len(bridges))):] if allowance else initializers
        initializers = initializers[:min(max(1, allowance // 4), max(0, allowance - len(bridges)))] if allowance else []
        initializer_ids = {item.component_id for item in initializers}
        additions = [item for item in additions if item.component_id not in initializer_ids]
        omitted = additions[max(0, allowance - len(initializers)):]
        additions = additions[:max(0, allowance - len(initializers))]
        record["paths"] = [path for path in record["paths"]
                           if path["target_component_id"] in {item.component_id for item in additions}]
        record["paths"].extend({"source_component_id": next(identifier for identifier in initial_ids
                              if (component := self.component_by_id.get(identifier)) is not None
                              and component.path == item.path
                              and component.symbol.rsplit(".", 1)[0] == item.symbol.rsplit(".", 1)[0]),
                              "target_component_id": item.component_id, "reason": "instance_initialization",
                              "candidate_only": True} for item in initializers)
        additions = [*initializers, *additions]
        record["added_component_ids"] = [item.component_id for item in additions]
        record["omitted_component_ids"] = sorted(set(record["omitted_component_ids"]) |
                                                {item.component_id for item in omitted})
        record["omitted_count"] = len(record["omitted_component_ids"])
        record["omission_reasons"] = [
            {"component_id": identifier, "reason": "shared_computation_budget"}
            for identifier in record["omitted_component_ids"]
        ] + [{"component_id": item.component_id, "reason": "constructor_reserve_exhausted"}
             for item in omitted_initializers]
        record["allocation_policy"] = "connected_roots_then_shared_chains_and_bounded_input_initialization"
        argument_focus: dict[str, set[int]] = {}
        for path in argument_paths:
            argument_focus.setdefault(path["source_component_id"], set()).add(path["call_line"])
        for component_id, lines in argument_focus.items():
            focus[component_id] = sorted(lines)
        rows = []
        roots = set(component_ids)
        for component_id in dict.fromkeys([*component_ids, *(item.component_id for item in additions)]):
            component = self.component_by_id.get(component_id)
            if component is not None and is_file_component(component):
                # A template, script or other file-level row is submitted as a
                # bounded topic window, never as its whole text, whatever read
                # budget the callable path would use.
                obtained = self.file_topic_window(component_id, set(topic_terms or ()))
            else:
                obtained = self.retrieve(component_id, max_chars, set(focus.get(component_id, [])),
                                         complete=component_id in roots | initializer_ids)
            if component is not None and obtained is not None:
                rows.append((component, obtained[0], obtained[1]))
        # Preserve suspicious computations and the bounded caller chain before
        # the shared prompt budget trims peripheral helpers. Signals prioritize
        # source only; the reviewer must still establish a semantic conflict.
        protected = {component.component_id for component, _source, _evidence in rows
                     if any("fixed literal" in signal or signal.startswith("body contains only")
                            or signal.startswith("body only raises") for signal in component.structural_signals)}
        protected.update(bridges)
        # A named runtime file can contain the operation's consuming side.
        # Keep it with the entry that references it instead of treating it as
        # peripheral text merely because it has no callable symbol.
        runtime_files = {path["target_component_id"] for path in record["paths"]
                         if path.get("reason") == "literal_runtime_source_reference"}
        protected.update(runtime_files)
        protected.update(identifier for path in record.get("main_chain_paths", [])
                         for identifier in (path["source_component_id"], path["target_component_id"]))
        parents = {path["target_component_id"]: path["source_component_id"]
                   for path in [*record["paths"], *record.get("main_chain_paths", [])]}
        frontier = list(protected)
        while frontier:
            parent = parents.get(frontier.pop())
            if parent and parent not in protected:
                protected.add(parent)
                frontier.append(parent)
        input_producers = {path["target_component_id"] for path in argument_paths}
        input_callers = {path["source_component_id"] for path in argument_paths}
        for index, (component, source, _evidence) in enumerate(rows):
            important = (component.component_id in protected | input_producers | input_callers | initializer_ids
                         or component.is_entry_candidate)
            if (important and source.truncated and component.component_id not in runtime_files
                    and not is_file_component(component)):
                obtained = self.retrieve(component.component_id, max_chars, set(source.focus_lines), complete=True)
                if obtained is not None:
                    rows[index] = (component, obtained[0], obtained[1])
        for index, (component, source, evidence) in enumerate(rows):
            browser_consumer = (component.path.rsplit(".", 1)[-1].casefold() in {"js", "mjs", "ts"}
                                and bool(re.search(r"\.(?:textContent|innerText|innerHTML)\s*=|\.(?:appendChild|replaceChildren|setAttribute)\s*\(", source.text)))
            role = ("consumer" if browser_consumer else
                    "initialization" if component.component_id in initializer_ids else
                                  "input_producer" if component.component_id in input_producers else
                                  "execution" if component.component_id in protected | set(component_ids) else
                                  "consumer" if component.component_id in input_callers else "supporting")
            priority = (0 if browser_consumer or role in {"initialization", "input_producer"} else
                        1 if role in {"execution", "consumer"} else 3)
            rows[index] = (component, replace(source, review_role=role, review_priority=priority), evidence)
        rows.sort(key=lambda row: (0 if row[0].component_id in protected else
                                   1 if row[0].component_id in input_producers else
                                   2 if row[0].component_id in input_callers else 3))
        record["prioritized_component_ids"] = [row[0].component_id for row in rows
                                                if row[0].component_id in protected | input_producers | input_callers]
        self.dependency_records.append({"subject_type": subject_type, "subject_id": subject_id, **record})
        return rows

