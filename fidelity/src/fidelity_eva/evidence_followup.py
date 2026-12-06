"""Choose the next source action from the actual submitted evidence gap."""
from __future__ import annotations
from dataclasses import replace

from fidelity_eva.retrieval_state import collect_review_questions, collect_review_references
from fidelity_eva.source_packing import CRITICAL_REVIEW_ROLES, summarize_question_delivery
from fidelity_eva.source_quotes import anchor_source_quote
from fidelity_eva.system_repository import _TEXT_STOPWORDS, _semantic_tokens, is_file_component


def retain_offered_windows(candidates, offered, expanding_ids=(), *, union_expanded=False,
                           required_component_ids=()):
    """Reserve what was actually read, not larger unseen versions of old rows."""
    previous = {row["component_id"]: row for row in offered}
    expanding = set(expanding_ids) | set(required_component_ids)
    result = []
    for component, source, evidence in candidates:
        row = previous.get(component.component_id)
        if (row and component.component_id not in expanding
                and row["source_hash"] == source.source_hash):
            source = replace(source, text=row["source"], truncated=row["truncated"],
                             line_ranges=[tuple(pair) for pair in row.get("offered_line_ranges", [])])
        elif (union_expanded and row and source.truncated and row["source_hash"] == source.source_hash):
            from fidelity_eva.source_evidence import source_line_numbers, _line_ranges
            # Preserve previously submitted contrary/supporting lines while
            # adding the new topic window. Never combine different file hashes.
            numbered = {}
            for text, ranges in ((row["source"], row.get("offered_line_ranges")),
                                 (source.text, source.line_ranges or None)):
                for number, line in zip(source_line_numbers(text, source.start_line, ranges), text.splitlines()):
                    if number is not None:
                        numbered[number] = line
            if numbered:
                output, previous_line = [], None
                for number in sorted(numbered):
                    if previous_line is not None and number != previous_line + 1:
                        output.append("[intervening source lines omitted]")
                    output.append(numbered[number])
                    previous_line = number
                source = replace(source, text="\n".join(output), line_ranges=_line_ranges(sorted(numbered)))
                evidence = source.evidence(evidence.evidence_id)
        result.append((component, source, evidence))
    return result


def corroboration_packet_rows(rows, block_rows, plan):
    """Order a re-review packet: gap-directed reads first, old material after.

    The first packet could not resolve the claim, so material that only
    repeats it must not claim the budget again: a freshly found implementation
    that the search read for the named gap leads, and previously offered rows
    keep a place solely through the plan's context list (input owners,
    restored bodies, cited rows). Everything else stays available as later
    context and may be replaced when space runs out.
    """
    read_ids = {row[0].component_id for row in rows}
    candidates = [*rows, *(row for row in block_rows if row[0].component_id not in read_ids)]
    preferred = list(dict.fromkeys([
        *(row[0].component_id for row in rows),
        *plan["preferred_component_ids"],
    ]))
    return candidates, preferred


def block_evidence_plan(mapping, offered, candidates, *, evidence_bindings=()):
    refs = collect_review_references(mapping)
    questions = collect_review_questions(mapping)
    cited = {ref.get("component_id") for ref in refs if isinstance(ref, dict)}
    labels = [*mapping.entry_points, *mapping.code_locations]
    cited.update(row["component_id"] for row in offered
                 if any(row["locator"] in label for label in labels))
    by_id = {row["component_id"]: row for row in offered}
    invalid = []
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        row = by_id.get(ref.get("component_id"))
        if row is not None and (ref.get("evidence_id") != row["code_evidence_id"] or
                               (ref.get("quote") and anchor_source_quote(
                                   ref["quote"], row["source"], row["path"]) is None)):
            invalid.append(row["component_id"])
    # Rows are classified by what the index says they are, not by carrying no
    # symbol: a file row's symbol is its path, and treating it as a callable
    # restored a 57k template in full, dropping 15 rows of the capability.
    file_ids = {component.component_id for component, _source, _evidence in candidates
                if is_file_component(component)}
    # Completing an omitted body means the callable whose behavior the review
    # must judge. A file row that still lacks the answer gets a bounded window
    # around the lines the current question names instead.
    wanted = [row for row in offered if row["truncated"]
              and (row["component_id"] in cited or row.get("review_role") in CRITICAL_REVIEW_ROLES)]
    restore = [row["component_id"] for row in wanted if row["component_id"] not in file_ids]
    file_topics = [row["component_id"] for row in wanted if row["component_id"] in file_ids]
    # The full binding set also includes reads excluded from the packet. Old
    # packets can supply their own bindings; they cannot identify omitted rows.
    bindings = list(evidence_bindings) or [binding for row in offered
                                         for binding in row.get("evidence_bindings", [])]
    question_delivery = summarize_question_delivery(candidates, offered, bindings)
    candidate_ids = {component.component_id for component, _source, _evidence in candidates}
    delivery_missing = list(dict.fromkeys(
        identifier for question in question_delivery for identifier in question["incomplete_component_ids"]
        if identifier in candidate_ids))
    restore = [*delivery_missing, *restore]
    restore = [identifier for identifier in restore if identifier not in file_ids]
    file_topics = [*(identifier for identifier in delivery_missing if identifier in file_ids), *file_topics]
    if mapping.status == "insufficient_evidence":
        # A known responsible body omitted by packing is an acquisition problem,
        # not a reason to add another broad shortlist.
        missing = [(component, source) for component, source, _ in candidates
                   if component.component_id not in by_id
                   and (component.component_id in cited or source.review_role in CRITICAL_REVIEW_ROLES
                        or source.review_priority <= 1)]
        restore.extend(component.component_id for component, _source in missing
                       if not is_file_component(component))
        file_topics.extend(component.component_id for component, _source in missing
                           if is_file_component(component))
    action = ("restore_source" if (restore or file_topics) else
              "repair_quote" if invalid else "search_materials")
    input_owners = [component.component_id for component, source, _ in candidates
                    if source.review_role in {"initialization", "input_producer"}]
    priority = list(dict.fromkeys([*input_owners, *restore, *file_topics, *invalid,
                                   *(row["component_id"] for row in offered
                                     if row["component_id"] in cited)]))
    # The words the current gap and citations use; a file window expands around
    # the lines that carry them instead of taking the whole file. The
    # verdict's own unresolved links and main-execution questions are part of
    # the current gap: without them the window is chosen from stage names and
    # side notes alone, and the rows the missing connection actually names
    # never enter the focus. Directly-read source terms outweigh every note —
    # a side detail about a threshold must not decide the window a blocked
    # entry needs.
    focus_terms = _semantic_tokens(" ".join([
        *(question["text"] for question in questions),
        *mapping.missing_stages, *mapping.unconfirmed_details,
        *(ref.get("quote", "") for ref in refs if isinstance(ref, dict)),
    ])) - _TEXT_STOPWORDS
    return {"action": action, "restore_component_ids": list(dict.fromkeys(restore)),
            "file_topic_ids": list(dict.fromkeys(file_topics)),
            "focus_terms": sorted(focus_terms),
            "questions": questions, "review_references": refs,
            "question_delivery": question_delivery,
            "invalid_quote_component_ids": list(dict.fromkeys(invalid)),
            "preferred_component_ids": priority, "candidate_only": True}


def restore_block_sources(retriever, candidates, plan):
    """Read existing anchored bodies again and preserve their connected context."""
    existing = {component.component_id: (component, source, evidence) for component, source, evidence in candidates}
    ids = list(dict.fromkeys([*plan["preferred_component_ids"], *existing]))
    result = []
    for identifier in ids:
        previous = existing.get(identifier)
        obtained = None
        if identifier in plan["preferred_component_ids"]:
            component = retriever.component_by_id.get(identifier)
            if component is not None and is_file_component(component):
                obtained = retriever.file_topic_window(identifier, set(plan.get("focus_terms") or ()))
            else:
                obtained = retriever.retrieve(identifier, complete=True)
        if obtained is not None:
            component = retriever.component_by_id[identifier]
            role = previous[1].review_role if previous else "execution"
            priority = previous[1].review_priority if previous else 1
            result.append((component, replace(obtained[0], review_role=role, review_priority=priority), obtained[1]))
        elif previous is not None:
            result.append(previous)
    return result
