"""Bounded syntactic input/output routing; retrieved bodies remain the evidence.

Bindings below are candidates. This does not resolve branch dominance, mutable
aliases, framework execution, or prove that a value reaches a runtime sink.
"""
from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import replace
from pathlib import Path, PurePosixPath

from fidelity_eva.source_evidence import source_line_numbers
from fidelity_eva.system_repository import _cached_file_lines, is_file_component

_AST_CHARS = 64_000
_AST_NODES = 8_000
_TEMPLATES = {".html", ".htm", ".jinja", ".jinja2"}
_SCRIPTS = {".js", ".mjs", ".ts"}
_RENDERERS = {"render_template", "render", "TemplateResponse", "get_template", "load_template", "load_script"}


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return (_name(node.value) + "." + node.attr).lstrip(".")
    return ""


def _loads(node):
    return {_name(item) for item in ast.walk(node)
            if isinstance(item, (ast.Name, ast.Attribute)) and isinstance(item.ctx, ast.Load)}


class _Trace:
    def __init__(self, retriever, component_id, subject_id, kind, max_components, max_depth, max_chars, query):
        self.retriever = retriever
        retriever.sync_components()
        self.by_id = retriever.component_by_id
        self.root_id = component_id
        self.limit = max(1, min(int(max_components), 16))
        self.depth = max(0, min(int(max_depth), 3))
        self.chars = max(256, min(int(max_chars), 80_000))
        self.rows = {}
        self.trees = {}
        self.file_lines = {}
        self.record = {"subject_type": "paper_block_" + kind + "_trace", "subject_id": subject_id,
                       "candidate_only": True, "root_component_ids": [component_id], "query": query[:2000],
                       "analysis_boundary": "syntactic candidates; branches, aliases and runtime activation remain unverified",
                       "max_components": self.limit, "max_depth": self.depth, "paths": [],
                       "max_caller_depth": self.depth, "max_runtime_depth": self.depth,
                       "bindings": [], "ambiguous_paths": [], "analysis_notes": [],
                       "omitted_component_ids": [], "added_component_ids": []}
        self.incoming = {}
        self.outgoing = {}
        self.evidence = {item.evidence_id: item for item in retriever.repository.evidence}
        for edge in retriever.repository.relations:
            if edge.kind == "calls":
                self.incoming.setdefault(edge.target_component_id, []).append(edge)
                self.outgoing.setdefault(edge.source_component_id, []).append(edge)

    def _eligible(self, component):
        return (component is not None and not component.vendored_root
                # An entry candidate is follow-able material: a document that
                # loads a module is itself an entry, and template include chains
                # have to keep walking through such documents.
                and component.source_role in {"source", "source_file", "entry_candidate"})

    def _is_module_unit(self, identifier) -> bool:
        """A module's top-level statements carry calls but declare no symbol."""
        return getattr(self.by_id.get(identifier), "kind", "") == "module"

    def _read(self, identifier, role, focus=()):
        component = self.by_id.get(identifier)
        if not self._eligible(component) or self._is_module_unit(identifier):
            return None
        if identifier not in self.rows and len(self.rows) >= self.limit:
            self.record["omitted_component_ids"].append(identifier)
            return None
        obtained = self.retriever.retrieve(identifier, self.chars, set(focus),
                                            complete=not is_file_component(component))
        if obtained is None:
            return None
        source, evidence = obtained
        previous = self.rows.get(identifier)
        lines = set(source.focus_lines) | set(focus)
        if previous:
            lines.update(previous[1].focus_lines)
        self.rows[identifier] = (component, replace(source, review_role=role, review_priority=0,
                                                   focus_lines=sorted(lines)), evidence)
        return self.rows[identifier][1]

    def _parse(self, identifier, role):
        if identifier in self.trees:
            return self.trees[identifier]
        source = self._read(identifier, role)
        if source is None or Path(source.path).suffix.casefold() not in {".py", ".pyi", ".pyw"}:
            return None
        if source.truncated or len(source.text) > _AST_CHARS:
            self.record["analysis_notes"].append({"component_id": identifier, "reason": "callable is truncated or exceeds bounded AST window"})
            return None
        try:
            tree = ast.parse(textwrap.dedent(source.text))
            owner = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and node.name == self.by_id[identifier].symbol.rsplit(".", 1)[-1])
            nodes, pending = [], list(reversed(owner.body))
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                nodes.append(node)
                if len(nodes) > _AST_NODES:
                    raise ValueError("bounded AST node allowance exhausted")
                pending.extend(reversed(list(ast.iter_child_nodes(node))))
        except (SyntaxError, ValueError, StopIteration, RecursionError) as exc:
            self.record["analysis_notes"].append({"component_id": identifier, "reason": str(exc) or "no callable AST"})
            return None
        value = source, owner, nodes
        self.trees[identifier] = value
        return value

    def _line(self, identifier, node):
        return self.rows[identifier][1].start_line + node.lineno - 1

    def _edge_line(self, edge):
        for ref in edge.evidence_ids:
            evidence = self.evidence.get(ref)
            if evidence and (match := re.search(r":(\d+)$", evidence.locator)):
                return int(match[1])
        return 0

    def _matching_calls(self, identifier, target_id, nodes, edge=None):
        leaf = self.by_id[target_id].symbol.rsplit(".", 1)[-1]
        line = self._edge_line(edge) if edge else 0
        return [node for node in nodes if isinstance(node, ast.Call)
                and _name(node.func).rsplit(".", 1)[-1] == leaf
                and (not line or self._line(identifier, node) == line)][:24]

    def _paths(self, identifier, incoming):
        result = []
        for edge in (self.incoming if incoming else self.outgoing).get(identifier, []):
            other = edge.source_component_id if incoming else edge.target_component_id
            if not self._eligible(self.by_id.get(other)):
                continue
            if edge.resolution == "static_ambiguous":
                self.record["ambiguous_paths"].append({"source_component_id": edge.source_component_id,
                    "target_component_id": edge.target_component_id, "relation_id": edge.relation_id,
                    "resolution": edge.resolution, "candidate_only": True})
                continue
            result.append(edge)
        return sorted(result, key=lambda edge: (not self.by_id[edge.source_component_id if incoming else edge.target_component_id].is_entry_candidate,
            self.by_id[edge.source_component_id if incoming else edge.target_component_id].path,
            self._edge_line(edge), edge.relation_id))

    def _link(self, source, target, reason, line, **extra):
        self.record["paths"].append({"source_component_id": source, "target_component_id": target,
            "reason": reason, "call_line": line, "candidate_only": True, **extra})

    def _binding(self, identifier, node, kind, **extra):
        self.record["bindings"].append({"component_id": identifier, "line": self._line(identifier, node),
            "kind": kind, "candidate_only": True, **extra})

    def _assignments(self, nodes):
        result = []
        for node in nodes:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                targets, value = [node.target], node.value
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                # An iteration target is a candidate origin through its
                # iterable, without asserting that this loop actually runs.
                targets, value = [node.target], node.iter
            else:
                continue
            names = {_name(item) for target in targets for item in ast.walk(target)
                     if isinstance(item, (ast.Name, ast.Attribute)) and isinstance(item.ctx, ast.Store)}
            result.append((node, names, value))
        return result

    def _producers(self, identifier, expression, nodes, before, seen=None):
        """Read only callees occurring in the argument's local value origins."""
        seen = set() if seen is None else seen
        if len(seen) >= 64:
            return
        for call in (item for item in ast.walk(expression) if isinstance(item, ast.Call)):
            if self.depth < 2:
                break
            edges = [edge for edge in self._paths(identifier, False)
                     if call in self._matching_calls(identifier, edge.target_component_id, [call], edge)]
            if len({edge.target_component_id for edge in edges}) != 1:
                continue
            edge = edges[0]
            if self._read(edge.target_component_id, "input_producer"):
                self._link(identifier, edge.target_component_id, "argument_value_producer", self._line(identifier, call),
                           resolution=edge.resolution)
        for node, names, value in self._assignments(nodes):
            if node.lineno >= before or not names & _loads(expression):
                continue
            marker = (node.lineno, tuple(sorted(names)))
            if marker in seen:
                continue
            seen.add(marker)
            self._binding(identifier, node, "argument_assignment", names=sorted(names))
            self._read(identifier, "input_producer", [self._line(identifier, node)])
            self._producers(identifier, value, nodes, node.lineno, seen)

    def inputs(self):
        parsed = self._parse(self.root_id, "execution")
        if parsed is None:
            return self.finish()
        _source, owner, nodes = parsed
        if not self.depth:
            return self.finish()
        parameters = [arg.arg for arg in [*owner.args.posonlyargs, *owner.args.args]
                      if arg.arg not in {"self", "cls"}]
        for edge in self._paths(self.root_id, True):
            caller = edge.source_component_id
            parsed_caller = self._parse(caller, "input_producer")
            if parsed_caller is None:
                continue
            for call in self._matching_calls(caller, self.root_id, parsed_caller[2], edge):
                self._link(self.root_id, caller, "call_argument_binding", self._line(caller, call),
                           direction="incoming", resolution=edge.resolution)
                arguments = [(parameters[i] if i < len(parameters) else "*args", value)
                             for i, value in enumerate(call.args)]
                arguments.extend((keyword.arg or "**kwargs", keyword.value) for keyword in call.keywords)
                for parameter, value in arguments[:64]:
                    self._binding(caller, call, "parameter_argument", parameter=parameter,
                                  argument=ast.unparse(value)[:1000], target_component_id=self.root_id)
                    self._producers(caller, value, parsed_caller[2], call.lineno)
                self._read(caller, "input_producer", [self._line(caller, call)])
        state_reads = {_name(node) for node in nodes if isinstance(node, ast.Attribute)
                       and isinstance(node.ctx, ast.Load) and _name(node).startswith("self.")}
        for initializer in (self.retriever.initialization_components([self.root_id])[:2] if state_reads else []):
            parsed_init = self._parse(initializer.component_id, "initialization")
            if parsed_init is None:
                continue
            for node, names, value in self._assignments(parsed_init[2]):
                if names & state_reads:
                    self._binding(initializer.component_id, node, "instance_state_assignment", names=sorted(names & state_reads))
                    self._producers(initializer.component_id, value, parsed_init[2], node.lineno)
                    self._link(self.root_id, initializer.component_id, "instance_input_state", self._line(initializer.component_id, node))
        return self.finish()

    def consumers(self):
        queue, visited = [(self.root_id, 0)], set()
        self._read(self.root_id, "execution")
        while queue:
            identifier, depth = queue.pop(0)
            if identifier in visited or depth >= self.depth:
                continue
            visited.add(identifier)
            for edge in self._paths(identifier, True):
                caller = edge.source_component_id
                if self._is_module_unit(caller):
                    # A module unit is a call source for reachability, not a
                    # consumer row a review can cite.
                    continue
                parsed = self._parse(caller, "consumer")
                if parsed is None:
                    if self._javascript_use(caller, identifier, edge):
                        queue.append((caller, depth + 1))
                    continue
                calls = self._matching_calls(caller, identifier, parsed[2], edge)
                for call in calls:
                    self._link(identifier, caller, "return_value_consumer", self._line(caller, call),
                               direction="incoming", resolution=edge.resolution)
                    self._consumption(caller, call, parsed[2])
                    self._read(caller, "consumer", [self._line(caller, call)])
                if calls:
                    self._runtime(caller, 0, set())
                    queue.append((caller, depth + 1))
            self._runtime(identifier, 0, set())
        return self.finish()

    def _javascript_use(self, caller, target, edge):
        row = self.rows.get(caller)
        if row is None or Path(row[0].path).suffix.casefold() not in _SCRIPTS:
            return False
        lines = _source_lines(row[1])
        leaf = re.escape(self.by_id[target].symbol.rsplit(".", 1)[-1])
        indexed_line = self._edge_line(edge)
        sites = [(line, text) for line, text in lines if re.search(r"\b" + leaf + r"\s*\(", text)
                 and (not indexed_line or line == indexed_line)]
        for line, text in sites[:24]:
            self._link(target, caller, "javascript_return_consumer", line, direction="incoming",
                       resolution=edge.resolution)
            assignment = re.search(r"(?:\b(?:const|let|var)\s+)?([\w$]+)\s*=\s*" + leaf + r"\s*\(", text)
            name = assignment.group(1) if assignment else ""
            for use_line, use in lines:
                if use_line < line or not (name and re.search(r"\b" + re.escape(name) + r"\b", use)
                                          or use_line == line):
                    continue
                sink = bool(re.search(r"\.(?:textContent|innerText|innerHTML)\s*=|\.(?:appendChild|replaceChildren|setAttribute)\s*\(", use))
                self.record["bindings"].append({"component_id": caller, "line": use_line,
                    "kind": "javascript_return_use", "name": name, "browser_sink_candidate": sink,
                    "candidate_only": True})
                self._read(caller, "consumer", [use_line])
        return bool(sites)

    def _consumption(self, identifier, call, nodes):
        names = set()
        assignments = self._assignments(nodes)
        for node, targets, value in assignments:
            if call in ast.walk(value):
                names.update(targets)
                self._binding(identifier, node, "return_assignment", names=sorted(targets))
        # Bounded forward alias candidates. Branches/overwrites remain unproven.
        for _ in range(3):
            for node, targets, value in assignments:
                if node.lineno >= call.lineno and _loads(value) & names:
                    names.update(targets)
        uses = [node for node in nodes if isinstance(node, (ast.Call, ast.Return)) and node is not call
                and node.lineno >= call.lineno and (call in ast.walk(node) or _loads(node) & names)]
        for use in uses[:64]:
            self._binding(identifier, use, "return_value_use", names=sorted(_loads(use) & names),
                          consumer=_name(use.func) if isinstance(use, ast.Call) else "return")
            self._read(identifier, "consumer", [self._line(identifier, use)])
            if isinstance(use, ast.Call):
                for edge in self._paths(identifier, False):
                    if use in self._matching_calls(identifier, edge.target_component_id, [use], edge):
                        if self._read(edge.target_component_id, "consumer"):
                            self._link(identifier, edge.target_component_id, "consumed_value_argument", self._line(identifier, use))

    def _runtime(self, identifier, depth, visited):
        if depth >= self.depth or identifier in visited:
            return
        visited.add(identifier)
        source = self.rows.get(identifier)
        if source is None:
            return
        component, text_source, _evidence = source
        suffix = Path(component.path).suffix.casefold()
        refs = []
        if suffix in {".py", ".pyi", ".pyw"}:
            parsed = self._parse(identifier, "consumer")
            if parsed:
                for node in parsed[2]:
                    if isinstance(node, ast.Call) and _name(node.func).rsplit(".", 1)[-1] in _RENDERERS:
                        values = [*node.args, *(kw.value for kw in node.keywords
                                  if kw.arg in {"name", "template", "template_name", "filename", "path"})]
                        for value in values:
                            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                                refs.append((value.value, self._line(identifier, node), "rendered_template"))
                        self._binding(identifier, node, "template_context", values={kw.arg: ast.unparse(kw.value)[:1000]
                                      for kw in node.keywords[:64] if kw.arg})
        elif suffix in _TEMPLATES:
            # Scan just this known file under the existing strict read policy,
            # then offer the reference line inside its bounded source window.
            raw_lines = _cached_file_lines(Path(self.retriever.repository.root).resolve(strict=True),
                                           component.path, self.file_lines, 1_000_000)
            lines = list(enumerate(raw_lines, 1)) if raw_lines is not None else _source_lines(text_source)
            if raw_lines is None:
                self.record["analysis_notes"].append({"component_id": identifier,
                    "reason": "template routing scan unavailable under bounded file policy"})
            dynamic_lines = []
            for line, text in lines:
                for match in re.finditer(r"{%\s*(?:include|extends|import|from)\s+['\"]([^'\"]+)['\"]", text):
                    refs.append((match.group(1), line, "literal_template_include"))
                for match in re.finditer(r"(?:src|filename)\s*=\s*['\"]([^'\"]+\.(?:js|mjs|ts))['\"]", text):
                    refs.append((match.group(1), line, "literal_script_reference"))
                if re.search(r"{%\s*(?:include|extends)\s+(?!['\"])", text):
                    dynamic_lines.append(line)
            if dynamic_lines:
                self.record["analysis_notes"].append({"component_id": identifier, "reason": "dynamic template target remains unresolved"})
            self._read(identifier, "consumer", [line for _reference, line, _reason in refs[:24]] + dynamic_lines[:24])
        for reference, line, reason in refs[:24]:
            path = PurePosixPath(reference.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in reference or path.suffix.casefold() not in _TEMPLATES | _SCRIPTS:
                continue
            matches = [item for item in self.by_id.values() if is_file_component(item) and self._eligible(item)
                       and (item.path.replace("\\", "/") == str(path) or item.path.replace("\\", "/").endswith("/" + str(path)))]
            if len(matches) != 1:
                self.record["ambiguous_paths"].append({"source_component_id": identifier, "reference": reference,
                    "line": line, "reason": "runtime file absent or ambiguous", "candidate_only": True})
                continue
            target = matches[0]
            if self._read(target.component_id, "consumer"):
                self._link(identifier, target.component_id, reason, line, resolution="unique_repository_path",
                           delivery_role="peripheral_context" if reason in {"literal_template_include", "literal_script_reference"}
                           else "consumer")
                self._runtime(target.component_id, depth + 1, visited)

    def finish(self):
        self.record["added_component_ids"] = [identifier for identifier in self.rows if identifier != self.root_id]
        self.record["offered_for_packing_component_ids"] = list(self.rows)
        self.record["omitted_component_ids"] = sorted(set(self.record["omitted_component_ids"]))
        self.retriever.dependency_records.append(self.record)
        return list(self.rows.values())


def _source_lines(source):
    """Map exact excerpt segments while skipping explicit omission markers."""
    numbers = source_line_numbers(source.text, source.start_line, source.line_ranges or None)
    return [(line, text) for line, text in zip(numbers, source.text.splitlines()) if line is not None]


def trace_chain(retriever, component_id, subject_id, *, kind, max_components=12,
                max_depth=3, max_chars=10_000, query=""):
    trace = _Trace(retriever, component_id, subject_id, kind, max_components, max_depth, max_chars, query)
    return trace.inputs() if kind == "input" else trace.consumers()
