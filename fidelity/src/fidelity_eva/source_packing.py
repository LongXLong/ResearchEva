"""Spend bounded source space on complete execution evidence before peripherals."""
from __future__ import annotations

import ast
from collections import defaultdict, deque
from collections.abc import Mapping
import hashlib
from itertools import groupby
import json
import textwrap

from fidelity_eva.source_evidence import source_excerpt_with_ranges, source_line_numbers
from fidelity_eva.system_ir import REVIEW_MATERIAL_ROLES


CRITICAL_REVIEW_ROLES = frozenset({"initialization", "input_producer", "execution", "consumer"})


def _normalized_bindings(bindings):
    """Keep routing associations explicit; none assert semantic support."""
    normalized = []
    seen = set()
    for binding in bindings:
        if not isinstance(binding, Mapping):
            continue
        if (not all(isinstance(binding.get(key), str) and binding[key]
                    for key in ("block_id", "component_id"))
                or not isinstance(binding.get("commitment_id"), str)):
            continue
        questions = binding.get("question_ids", [])
        row = {key: binding[key] for key in ("block_id", "commitment_id", "component_id")}
        row.update(question_ids=list(dict.fromkeys(item for item in questions if isinstance(item, str)))
                   if isinstance(questions, (list, tuple)) else [],
                   role=binding.get("role", "candidate") if isinstance(binding.get("role", "candidate"), str)
                   else "candidate", candidate_only=True)
        # Only a question-directed request may reserve space. A candidate or
        # acquired row remains peripheral until the controller marks the
        # material needed for this particular unresolved question.
        if binding.get("required_for_question") is True and row["question_ids"]:
            row["required_for_question"] = True
            ranges = binding.get("required_line_ranges", [])
            if isinstance(ranges, (list, tuple)):
                valid_ranges = [list(pair) for pair in ranges
                                if isinstance(pair, (list, tuple)) and len(pair) == 2
                                and all(type(number) is int and number >= 1 for number in pair)
                                and pair[0] <= pair[1]]
                if valid_ranges:
                    row["required_line_ranges"] = _merge_ranges(valid_ranges)
        identity = json.dumps(row, sort_keys=True, separators=(",", ":"))
        if identity not in seen:
            normalized.append(row)
            seen.add(identity)
    return normalized


def _merge_ranges(ranges):
    merged = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return merged


def _missing_ranges(required, offered):
    """Subtract exact offered lines without expanding unbounded line ranges."""
    available = _merge_ranges(offered)
    missing = []
    for low, high in _merge_ranges(required):
        cursor = low
        for present_low, present_high in available:
            if present_high < cursor:
                continue
            if present_low > high:
                break
            if present_low > cursor:
                missing.append([cursor, min(high, present_low - 1)])
            cursor = max(cursor, present_high + 1)
            if cursor > high:
                break
        if cursor <= high:
            missing.append([cursor, high])
    return missing


def pack_source_rows(candidates, max_chars: int, *, preferred_ids=(), evidence_bindings=(),
                     preserve_functions=False, require_complete_functions=True):
    """Pack real source, sharing space across commitment routing targets.

    With no associations the existing responsibility-first policy is retained.
    Associations only route source; a reviewer still decides what it proves.
    """
    preferred = set(preferred_ids)
    bindings = _normalized_bindings(evidence_bindings)
    bindings_by_component = defaultdict(list)
    for binding in bindings:
        bindings_by_component[binding["component_id"]].append(binding)
    prepared = []
    seen = set()
    callable_ids = set()
    for position, (component, source, evidence) in enumerate(candidates):
        if (component.component_id in seen or component.source_role not in REVIEW_MATERIAL_ROLES or source.error
                or not source.text or not evidence.directly_observed or evidence.source_hash != source.source_hash):
            continue
        seen.add(component.component_id)
        if component.kind in {"function", "method", "class"}:
            callable_ids.add(component.component_id)
        row = {"component_id": component.component_id, "path": component.path, "symbol": component.symbol,
               "source_role": component.source_role, "locator": evidence.locator,
               "source_hash": source.source_hash, "truncated": source.truncated,
               "structural_signals": component.structural_signals, "code_evidence_id": evidence.evidence_id,
               "review_role": source.review_role or "candidate"}
        if bindings_by_component[component.component_id]:
            row["evidence_bindings"] = bindings_by_component[component.component_id]
        if component.vendored_root:
            row["vendored_root"] = component.vendored_root
        suspicious = any("fixed literal" in signal or signal.startswith(("body contains only", "body only raises"))
                         for signal in component.structural_signals)
        try:
            tree = ast.parse(textwrap.dedent(source.text)) if not source.truncated else None
        except (SyntaxError, ValueError, RecursionError):
            tree = None
        definition = (tree.body[0] if tree is not None and len(tree.body) == 1
                      and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) else None)
        body = list(definition.body) if definition is not None else []
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        passthrough = (len(body) == 1 and isinstance(body[0], ast.Return)
                       and isinstance(body[0].value, ast.Name)
                       and body[0].value.id in {a.arg for a in [*definition.args.posonlyargs, *definition.args.args,
                                                               *definition.args.kwonlyargs]})
        if tree is not None and component.symbol.rsplit(".", 1)[-1] == "__init__":
            definition = next((node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
            if definition is not None:
                parameters = [arg.arg for arg in [*definition.args.posonlyargs, *definition.args.args,
                                                  *definition.args.kwonlyargs] if arg.arg not in {"self", "cls"}]
                assignments = []
                for node in ast.walk(definition):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else []
                    for target in targets:
                        if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                                and target.value.id in {"self", "cls"} and node.value is not None):
                            assignments.append({"line": source.start_line + node.lineno - 1,
                                                "target": ast.unparse(target), "value": ast.unparse(node.value)[:160]})
                row["input_state_context"] = {"candidate_only": True, "parameters": parameters,
                                              "assignments": assignments[:32]}
        critical = source.review_role in CRITICAL_REVIEW_ROLES or source.review_priority <= 1 or suspicious
        # Finish both complete bodies and exact windows in a priority group
        # before a lower group can consume its space.
        group = 0 if component.component_id in preferred else 1 if critical else 2
        # Follow retrieval responsibility and order across languages. Whether
        # Python's AST happens to recognize calls says nothing about the
        # importance of a template, configuration or another language's body.
        priority = (group, source.review_priority, not suspicious, passthrough, position)
        prepared.append((priority, row, source))

    def render(template, source, limit):
        numbers = source_line_numbers(source.text, source.start_line, source.line_ranges or None)
        required_ranges = [pair for binding in template.get("evidence_bindings", [])
                           if binding.get("required_for_question")
                           for pair in binding.get("required_line_ranges", [])]
        required_lines = {number for number in numbers if number is not None
                          and any(low <= number <= high for low, high in required_ranges)}
        kwargs = {"limit": limit, "start_line": source.start_line, "line_numbers": numbers,
                  "focus_lines": set(source.focus_lines) | required_lines}
        # Older saved sources and isolated older implementations may lack the
        # statement plan. Both keep exact lines and honest omission markers.
        if getattr(source, "statement_ranges", None):
            kwargs.update(statement_ranges=source.statement_ranges,
                          priority_lines=list(dict.fromkeys([*source.priority_lines, *sorted(required_lines)])))
        text, cut, ranges = source_excerpt_with_ranges(source.text, **kwargs)
        row = {**template, "source": text, "truncated": source.truncated or cut,
               "truncation_reason": ("retrieval_limit" if source.truncated else "packet_budget" if cut else ""),
               "offered_line_ranges": ranges,
               "packet_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        return row, len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))

    def fit(template, source, capacity):
        full, size = render(template, source, len(source.text))
        if size <= capacity:
            return full, size
        low, high = 1, min(len(source.text), capacity)
        best = None
        for _ in range(16):
            if low > high:
                break
            limit = (low + high) // 2
            row, size = render(template, source, limit)
            if size <= capacity:
                if row["source"] and (best is None or len(row["source"]) > len(best[0]["source"])):
                    best = (row, size)
                low = limit + 1
            else:
                high = limit - 1
        return best

    if preserve_functions:
        # The planner budgets the *serialized prompt*. A second character
        # quota must not crop source which that plan has already acquired.
        # File topic windows remain honest acquisition windows, never invented
        # complete files. Legacy execution reviews require complete callables;
        # function-presence reviews may inspect an honestly acquired window.
        offered = []
        for _priority, template, source in sorted(prepared, key=lambda item: item[0]):
            if require_complete_functions and template["component_id"] in callable_ids and source.truncated:
                raise ValueError("Complete callable source unavailable: " + template["component_id"])
            row, _size = render(template, source, len(source.text))
            if require_complete_functions and template["component_id"] in callable_ids and row["truncated"]:
                raise ValueError("Complete callable source unavailable: " + template["component_id"])
            row["source_unit_kind"] = "callable" if template["component_id"] in callable_ids else "file_window"
            row["complete_source_required"] = require_complete_functions and template["component_id"] in callable_ids
            offered.append(row)
        return offered

    if any(binding.get("required_for_question") for binding in bindings):
        return _pack_question_required_rows(prepared, max_chars, render, fit)

    # Each target receives a budget before unrelated rows compete for space.
    # Within it, distribute opportunities among its necessary components. A
    # shared component uses the combined shares and is rendered only once.
    if bindings:
        ordered = sorted(prepared, key=lambda item: item[0])
        associated = [entry for entry in ordered if entry[1].get("evidence_bindings")]
        queues = defaultdict(deque)
        targets_by_id = {}
        for entry in associated:
            targets = list(dict.fromkeys((b["block_id"], b["commitment_id"])
                                        for b in entry[1]["evidence_bindings"]))
            targets_by_id[entry[1]["component_id"]] = targets
            for target in targets:
                queues[target].append(entry)
        quotas = {target: max(0, max_chars - 2) / len(queues) for target in queues}
        remaining_counts = {target: len(queue) for target, queue in queues.items()}
        fairness_order = []
        visited = set()
        while any(queues.values()):
            for queue in queues.values():
                while queue and queue[0][1]["component_id"] in visited:
                    queue.popleft()
                if queue:
                    entry = queue.popleft()
                    visited.add(entry[1]["component_id"])
                    fairness_order.append(entry)
        offered_by_id = {}
        used = 2
        for _priority, template, source in fairness_order:
            targets = targets_by_id[template["component_id"]]
            shares = {target: quotas[target] / remaining_counts[target] for target in targets}
            capacity = min(max_chars - used - bool(offered_by_id), int(sum(shares.values())))
            best = fit(template, source, capacity)
            for target in targets:
                remaining_counts[target] -= 1
            if best:
                row, size = best
                cost = size + bool(offered_by_id)
                total_share = sum(shares.values())
                for target, share in shares.items():
                    quotas[target] = max(0, quotas[target] - cost * share / total_share)
                offered_by_id[template["component_id"]] = row
                used += cost
        # Redistribute unused shares. Retry omitted bound rows before expanding
        # offered windows, then let unbound supporting material use the rest.
        for _priority, template, source in fairness_order:
            if template["component_id"] in offered_by_id:
                continue
            best = fit(template, source, max_chars - used - bool(offered_by_id))
            if best:
                offered_by_id[template["component_id"]] = best[0]
                used += best[1] + (len(offered_by_id) > 1)
        for _priority, template, source in fairness_order:
            previous = offered_by_id.get(template["component_id"])
            if previous is None or not previous["truncated"]:
                continue
            previous_size = len(json.dumps(previous, ensure_ascii=False, separators=(",", ":")))
            best = fit(template, source, max_chars - used + previous_size)
            if best and len(best[0]["source"]) > len(previous["source"]):
                offered_by_id[template["component_id"]] = best[0]
                used += best[1] - previous_size
        peripheral = [entry for entry in ordered if not entry[1].get("evidence_bindings")]
        for _priority, template, source in peripheral:
            best = fit(template, source, max_chars - used - bool(offered_by_id))
            if best:
                offered_by_id[template["component_id"]] = best[0]
                used += best[1] + (len(offered_by_id) > 1)
        return list(offered_by_id.values())

    offered = []
    used = 2  # JSON array brackets; commas and escaping count as well.
    for _group, entries in groupby(sorted(prepared, key=lambda item: item[0]), key=lambda item: item[0][0]):
        deferred = []
        for _priority, template, source in entries:
            full, size = render(template, source, len(source.text))
            if size + used + bool(offered) <= max_chars:
                offered.append(full)
                used += size + (len(offered) > 1)
            else:
                deferred.append((template, source))
        # A responsible body that cannot fit whole still takes its source
        # window before any peripheral body, even one that fits in full.
        for template, source in deferred:
            remaining = max_chars - used - bool(offered)
            best = fit(template, source, remaining)
            if best:
                offered.append(best[0])
                used += best[1] + (len(offered) > 1)
    return offered


def _pack_question_required_rows(prepared, max_chars, render, fit):
    """Give necessary execution material a claim's share before its shortlist.

    A share is reserved per commitment, rather than per candidate. Short
    execution bodies and their callers/consumers therefore remain whole even
    when a broad search associates hundreds of peripheral rows with the same
    question. Other commitments receive their own opportunity before unused
    space is redistributed. All partial delivery remains explicitly marked.
    """
    ordered = sorted(prepared, key=lambda item: item[0])
    associated = [entry for entry in ordered if entry[1].get("evidence_bindings")]
    all_targets = list(dict.fromkeys(
        (binding["block_id"], binding["commitment_id"])
        for entry in associated for binding in entry[1]["evidence_bindings"]))
    quotas = {target: max(0, max_chars - 2) / len(all_targets) for target in all_targets}
    required, peripheral = [], []
    targets_by_id = {}
    for entry in associated:
        identifier = entry[1]["component_id"]
        necessary = [binding for binding in entry[1]["evidence_bindings"]
                     if binding.get("required_for_question")]
        bindings = necessary or entry[1]["evidence_bindings"]
        targets_by_id[identifier] = list(dict.fromkeys(
            (binding["block_id"], binding["commitment_id"]) for binding in bindings))
        (required if necessary else peripheral).append(entry)

    def fair_order(entries):
        queues = defaultdict(deque)
        for entry in entries:
            for target in targets_by_id[entry[1]["component_id"]]:
                queues[target].append(entry)
        result, visited = [], set()
        while any(queues.values()):
            for queue in queues.values():
                while queue and queue[0][1]["component_id"] in visited:
                    queue.popleft()
                if queue:
                    entry = queue.popleft()
                    visited.add(entry[1]["component_id"])
                    result.append(entry)
        return result

    required, peripheral = fair_order(required), fair_order(peripheral)
    offered_by_id, used = {}, 2

    def capacity(targets):
        return min(max_chars - used - bool(offered_by_id), int(sum(quotas[target] for target in targets)))

    def add(template, result, targets=()):
        nonlocal used
        if result is None:
            return
        row, size = result
        cost = size + bool(offered_by_id)
        total_share = sum(quotas[target] for target in targets)
        if total_share:
            for target in targets:
                quotas[target] = max(0, quotas[target] - cost * quotas[target] / total_share)
        offered_by_id[template["component_id"]] = row
        used += cost

    deferred = []
    # Whole necessary rows compete only with other necessary rows in their
    # commitment. The number of incidental candidates never divides this cap.
    for _priority, template, source in required:
        targets = targets_by_id[template["component_id"]]
        full, size = render(template, source, len(source.text))
        if size <= capacity(targets):
            add(template, (full, size), targets)
        else:
            deferred.append((template, source))
    for template, source in deferred:
        targets = targets_by_id[template["component_id"]]
        add(template, fit(template, source, capacity(targets)), targets)

    # A commitment with only candidate material still receives its reserved
    # opportunity; an oversized necessary body cannot take all its space.
    counts = defaultdict(int)
    for _priority, template, _source in peripheral:
        for target in targets_by_id[template["component_id"]]:
            counts[target] += 1
    for _priority, template, source in peripheral:
        targets = targets_by_id[template["component_id"]]
        shares = {target: quotas[target] / counts[target] for target in targets}
        limit = min(max_chars - used - bool(offered_by_id), int(sum(shares.values())))
        result = fit(template, source, limit)
        for target in targets:
            counts[target] -= 1
        if result is not None:
            # Debit the shares, rather than a component's entire target quota,
            # so shared peripheral rows cannot exhaust a second commitment.
            row, size = result
            cost = size + bool(offered_by_id)
            total_share = sum(shares.values())
            if total_share:
                for target, share in shares.items():
                    quotas[target] = max(0, quotas[target] - cost * share / total_share)
            add(template, result)

    # Spend unused shares on omitted necessary rows and restore their exact
    # source before another peripheral candidate is admitted or enlarged.
    for _priority, template, source in required:
        if template["component_id"] in offered_by_id:
            continue
        full, size = render(template, source, len(source.text))
        if size <= max_chars - used - bool(offered_by_id):
            add(template, (full, size))
    for _priority, template, source in required:
        previous = offered_by_id.get(template["component_id"])
        if previous is None:
            add(template, fit(template, source, max_chars - used - bool(offered_by_id)))
        elif previous["truncated"]:
            previous_size = len(json.dumps(previous, ensure_ascii=False, separators=(",", ":")))
            result = fit(template, source, max_chars - used + previous_size)
            if result is not None and len(result[0]["source"]) > len(previous["source"]):
                offered_by_id[template["component_id"]] = result[0]
                used += result[1] - previous_size
    for _priority, template, source in peripheral:
        if template["component_id"] not in offered_by_id:
            add(template, fit(template, source, max_chars - used - bool(offered_by_id)))
    for _priority, template, source in peripheral:
        previous = offered_by_id.get(template["component_id"])
        if previous is None or not previous["truncated"]:
            continue
        previous_size = len(json.dumps(previous, ensure_ascii=False, separators=(",", ":")))
        result = fit(template, source, max_chars - used + previous_size)
        if result is not None and len(result[0]["source"]) > len(previous["source"]):
            offered_by_id[template["component_id"]] = result[0]
            used += result[1] - previous_size
    for _priority, template, source in ordered:
        if not template.get("evidence_bindings"):
            add(template, fit(template, source, max_chars - used - bool(offered_by_id)))
    return list(offered_by_id.values())


def _offered_by_component(offered):
    delivered = defaultdict(list)
    for row in offered:
        delivered[row["component_id"]].append(row)
    return delivered


def _owned_source_rows(rows, block_id, commitment_id, source_hash, *, question_id=None, required=False):
    """Choose only source actually offered to this owner and question.

    Independent batches may offer different windows of the same component.
    Neither a shared file hash nor another owner's binding transfers those
    unoffered lines into the current owner's delivery record.
    """
    return [row for row in rows if row.get("source_hash") == source_hash and any(
        isinstance(binding, Mapping)
        and binding.get("component_id") == row["component_id"]
        and (binding.get("block_id"), binding.get("commitment_id")) == (block_id, commitment_id)
        and (question_id is None or question_id in binding.get("question_ids", []))
        and (not required or binding.get("required_for_question") is True)
        for binding in row.get("evidence_bindings", []))]


def _owned_delivery_ranges(rows):
    return _merge_ranges([pair for row in rows for pair in row.get("offered_line_ranges", [])])


def _whole_body_delivered(source, rows, ranges):
    return bool(rows and not source.truncated and any(not row["truncated"] for row in rows)
                and not _missing_ranges([[source.start_line, source.end_line]], ranges))


def summarize_question_delivery(candidates, offered, bindings):
    """Expose missing question-directed material, without certifying a claim.

    With no explicit required rows, delivery remains unknown. An exact bounded
    window is complete only when all its requested lines were actually offered;
    an unbounded callable requirement needs a complete, uncut retrieved body.
    """
    normalized = _normalized_bindings(bindings)
    if not normalized:
        return []
    retrieved = {component.component_id: source for component, source, evidence in candidates
                 if component.source_role in REVIEW_MATERIAL_ROLES and not source.error and source.text
                 and evidence.directly_observed and evidence.source_hash == source.source_hash}
    delivered = _offered_by_component(offered)
    coverage = {}
    for binding in normalized:
        for question in binding["question_ids"]:
            target = (binding["block_id"], binding["commitment_id"], question)
            row = coverage.setdefault(target, {
                "block_id": target[0], "commitment_id": target[1], "question_id": target[2],
                "candidate_only": True, "has_required_evidence": False, "delivery_complete": False,
                "required_component_ids": [], "retrieved_component_ids": [], "offered_component_ids": [],
                "delivered_required_component_ids": [], "complete_component_ids": [],
                "truncated_component_ids": [], "deferred_component_ids": [],
                "unavailable_component_ids": [], "incomplete_component_ids": [],
                "missing_line_ranges": {}, "required_roles": {},
            })
            if not binding.get("required_for_question"):
                continue
            component_id = binding["component_id"]
            row["has_required_evidence"] = True
            if component_id not in row["required_component_ids"]:
                row["required_component_ids"].append(component_id)
            roles = row["required_roles"].setdefault(component_id, [])
            if binding["role"] not in roles:
                roles.append(binding["role"])
            source = retrieved.get(component_id)
            source_rows = (_owned_source_rows(delivered.get(component_id, []), *target[:2], source.source_hash,
                                              question_id=question, required=True) if source is not None else [])
            associated = bool(source_rows)
            required_ranges = binding.get("required_line_ranges") or (
                [[source.start_line, source.end_line]] if source is not None else [])
            actual_ranges = _owned_delivery_ranges(source_rows)
            missing = _missing_ranges(required_ranges, actual_ranges)
            if missing:
                row["missing_line_ranges"][component_id] = _merge_ranges([
                    *row["missing_line_ranges"].get(component_id, []), *missing])
            whole_body = source is not None and _whole_body_delivered(source, source_rows, actual_ranges)
            complete = bool(source is not None and associated and not missing
                            and (binding.get("required_line_ranges") or whole_body))
            if source is None:
                status = "unavailable_component_ids"
            elif not associated:
                status = "deferred_component_ids"
            else:
                if component_id not in row["offered_component_ids"]:
                    row["offered_component_ids"].append(component_id)
                if not whole_body and component_id not in row["truncated_component_ids"]:
                    row["truncated_component_ids"].append(component_id)
                elif whole_body and component_id not in row["complete_component_ids"]:
                    row["complete_component_ids"].append(component_id)
                status = "delivered_required_component_ids" if complete else "incomplete_component_ids"
            if source is not None and component_id not in row["retrieved_component_ids"]:
                row["retrieved_component_ids"].append(component_id)
            if component_id not in row[status]:
                row[status].append(component_id)
            # A shared component may have multiple required windows. Any one
            # missing window keeps that component's requirement incomplete.
            if not complete and component_id not in row["incomplete_component_ids"]:
                row["incomplete_component_ids"].append(component_id)
    for row in coverage.values():
        row["delivered_required_component_ids"] = [identifier for identifier in row["delivered_required_component_ids"]
                                                   if identifier not in row["incomplete_component_ids"]]
        row["delivery_complete"] = row["has_required_evidence"] and not row["incomplete_component_ids"]
    return list(coverage.values())


def summarize_packet_coverage(candidates, offered, bindings):
    """Report delivery per target; retrieval and offering are not verdicts."""
    normalized = _normalized_bindings(bindings)
    retrieved = {component.component_id: source for component, source, evidence in candidates
                 if component.source_role in REVIEW_MATERIAL_ROLES and not source.error and source.text
                 and evidence.directly_observed and evidence.source_hash == source.source_hash}
    delivered = _offered_by_component(offered)
    coverage = {}
    for binding in normalized:
        target = (binding["block_id"], binding["commitment_id"])
        row = coverage.setdefault(target, {"block_id": target[0], "commitment_id": target[1],
                                           "candidate_only": True, "question_ids": [],
                                           "retrieved_component_ids": [], "offered_component_ids": [],
                                           "truncated_component_ids": [], "deferred_component_ids": [],
                                           "unavailable_component_ids": [], "offered_evidence_ids": [],
                                           "offered_line_ranges": {}})
        for question in binding["question_ids"]:
            if question not in row["question_ids"]:
                row["question_ids"].append(question)
        component_id = binding["component_id"]
        if component_id in retrieved:
            if component_id not in row["retrieved_component_ids"]:
                row["retrieved_component_ids"].append(component_id)
            source = retrieved[component_id]
            source_rows = _owned_source_rows(delivered.get(component_id, []), *target, source.source_hash)
            if source_rows:
                if component_id not in row["offered_component_ids"]:
                    row["offered_component_ids"].append(component_id)
                for source_row in source_rows:
                    evidence_id = source_row["code_evidence_id"]
                    if evidence_id not in row["offered_evidence_ids"]:
                        row["offered_evidence_ids"].append(evidence_id)
                actual_ranges = _owned_delivery_ranges(source_rows)
                row["offered_line_ranges"][component_id] = actual_ranges
                if not _whole_body_delivered(source, source_rows, actual_ranges) and component_id not in row["truncated_component_ids"]:
                    row["truncated_component_ids"].append(component_id)
            elif component_id not in row["deferred_component_ids"]:
                row["deferred_component_ids"].append(component_id)
        elif component_id not in row["unavailable_component_ids"]:
            row["unavailable_component_ids"].append(component_id)
    question_delivery = summarize_question_delivery(candidates, offered, normalized)
    for row in coverage.values():
        row["question_delivery"] = [question for question in question_delivery
                                    if (question["block_id"], question["commitment_id"])
                                    == (row["block_id"], row["commitment_id"])]
    return list(coverage.values())
