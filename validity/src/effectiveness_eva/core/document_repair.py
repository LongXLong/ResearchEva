"""Bounded model-assisted repair of explicitly identified document fields."""

from __future__ import annotations

from copy import deepcopy
import json
import logging
from effectiveness_eva.core.logging_utils import task_label
import re

from effectiveness_eva.core.llm import parse_json_document
from effectiveness_eva.core.contracts import field_repair_schema

logger = logging.getLogger(__name__)


class RepairableValidationError(ValueError):
    def __init__(self, targets: dict[tuple, str], context: dict):
        super().__init__("; ".join(targets.values()))
        self.targets, self.context = targets, context


def _fragments(text: str) -> list[str]:
    """Bounded continuous source windows; retain literal PDF text and formulas."""
    if len(text) <= 600:
        return [text] if text.strip() else []
    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?;。！？；])\s+", text)]
    starts += list(range(0, len(text), 300))
    return list(dict.fromkeys(text[start:start + 600] for start in sorted(set(starts))
                             if text[start:start + 600].strip()))


def _text_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _text_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _text_values(child)


def _select_quotes(client, document, targets, context, *, task, max_tokens):
    """Select source IDs instead of asking the model to transcribe quotations."""
    catalog, slots, properties, definitions, entry_ids, choice_ids = {}, {}, {}, {}, {}, {}
    for index, path in enumerate(targets):
        slot = f"evidence_{index + 1:03d}"
        purpose = context.get("purposes", {}).get("/".join(map(str, path)))
        if not isinstance(purpose, dict):
            raise ValueError("Quote selection requires a source and evidence purpose")
        sources = {}
        reference_list = purpose.get("kind") == "reference_evidence_list"
        if "paragraph_id" in purpose or reference_list:
            owners = context.get("quote_sources", {}).get("/".join(map(str, path)), [purpose.get("paragraph_id")])
            for owner in owners:
                sources[owner] = [context["paragraphs"][owner]]
        else:
            for owner in purpose.get("experiment_ids", [purpose.get("experiment_id")]):
                sources[owner] = list(_text_values(context["generated_experiments"][owner]))
        allowed = []
        for owner, texts in sources.items():
            for text in texts:
                for fragment in _fragments(text):
                    entry = {"owner": owner, "text": fragment}
                    # Reuse shared paragraphs across dimensions to keep input compact.
                    key = entry_ids.get((owner, fragment))
                    if key is None:
                        key = f"S{len(catalog) + 1:05d}"
                        catalog[key] = entry
                        entry_ids[(owner, fragment)] = key
                    allowed.append(key)
        if not allowed:
            raise ValueError("No verifiable source fragment for quote selection")
        allowed = list(dict.fromkeys(allowed))
        choices = tuple(allowed)
        if choices not in choice_ids:
            definition = f"SourceChoice{len(definitions) + 1}"
            choice_ids[choices] = definition
            definitions[definition] = {"type": "string", "enum": allowed + ["unsupported"]}
        properties[slot] = {"$ref": f"#/$defs/{choice_ids[choices]}"}
        node = document
        for part in path[:-1]:
            node = node[part]
        slots[slot] = {"path": list(path), "purpose": purpose, "proposed_quote": node[path[-1]],
                       "allowed_ids": allowed}
    schema = {"type": "object", "properties": properties, "required": list(properties),
              "additionalProperties": False, "$defs": definitions}
    client.set_step(task)
    logger.info("%s | Selecting source evidence: fields=%d, passages=%d.", task_label(task), len(slots), len(catalog))
    def bound(answer):
        # A fragment outside a field's own window cannot back that field.
        outside = [slot for slot, target in slots.items()
                   if slot in answer and answer[slot] not in target["allowed_ids"] + ["unsupported"]]
        for slot in outside:
            answer[slot] = "unsupported"
        return bool(outside)

    raw = client.generate(
        system_prompt="For each evidence field, select the source passage ID that best supports its purpose. Use proposed_quote only as a locator; the catalog is authoritative. Preserve conditions, values, and negation. Return only the IDs for each field; select unsupported when evidence is insufficient. Do not rewrite quotations or change judgments.",
        user_prompt=json.dumps({"targets": slots, "catalog": catalog}, ensure_ascii=False),
        temperature=.1, max_tokens=min(max_tokens, max(2000, 60 * len(slots))),
        json_mode=True, response_schema=schema, normalize=bound)
    selected = parse_json_document(raw)
    if set(selected) != set(slots):
        raise ValueError("Quote selection must cover exactly the requested fields")
    result, dropped = deepcopy(document), {}
    for slot, target in slots.items():
        key = selected[slot]
        kind = target["purpose"].get("kind")
        if key == "unsupported" or not isinstance(key, str) or key not in target["allowed_ids"]:
            # An unverifiable quote inside an evidence list is removed; the list must keep verified support.
            if kind in ("reference_evidence_list", "generated_evidence_list") or len(target["path"]) < 3:
                raise ValueError(f"Source evidence does not support {slot}")
            dropped.setdefault(tuple(target["path"][:-2]), {})[target["path"][-2]] = slot
            continue
        node = result
        for part in target["path"][:-1]:
            node = node[part]
        if kind in ("reference_evidence_list", "generated_evidence_list"):
            owner_field = "paragraph_id" if kind == "reference_evidence_list" else "experiment_id"
            node[target["path"][-1]] = [{owner_field: catalog[key]["owner"], "quote": catalog[key]["text"]}]
            continue
        node["quote"] = catalog[key]["text"]
        if "paragraph_id" in target["purpose"]:
            if node["paragraph_id"] != catalog[key]["owner"]:
                logger.info("%s | Corrected evidence source: %s -> %s.", task_label(task), node["paragraph_id"], catalog[key]["owner"])
            node["paragraph_id"] = catalog[key]["owner"]
    for list_path, items in dropped.items():
        container = result
        for part in list_path:
            container = container[part]
        if not isinstance(container, list) or len(items) >= len(container):
            raise ValueError(f"Source evidence does not support {next(iter(items.values()))}")
        for index in sorted(items, reverse=True):
            del container[index]
        logger.warning("%s | Removed quotations without verifiable support: %s.", task_label(task), ", ".join(items.values()))
    logger.info("%s | Retrieved source evidence: fields=%d.", task_label(task), len(slots) - sum(map(len, dropped.values())))
    return result


def repair_fields(client, document: dict, targets: dict[tuple, str], context: dict,
                  *, task: str, max_tokens: int) -> dict:
    """Request one replacement per allowed path; all other fields stay unchanged."""
    quotes = {path: issue for path, issue in targets.items() if path[-1] == "quote" or
              context.get("purposes", {}).get("/".join(map(str, path)), {}).get("kind") in
              ("reference_evidence_list", "generated_evidence_list")}
    if quotes:
        document = _select_quotes(client, document, quotes, context, task=task, max_tokens=max_tokens)
        targets = {path: issue for path, issue in targets.items() if path not in quotes}
        if not targets:
            return document

    def parent(path):
        node = document
        for part in path[:-1]:
            node = node[part]
        return node

    requested = [{"path": list(path), "issue": issue,
                  "current_value": parent(path).get(path[-1]) if isinstance(parent(path), dict)
                  else parent(path)[path[-1]]} for path, issue in targets.items()]
    client.set_step(task)
    budget = min(max_tokens, max(2000, 400 * len(targets)))
    logger.info("%s | Repairing selected fields: fields=%d, max_output_tokens=%d.", task_label(task), len(targets), budget)
    raw = client.generate(
        system_prompt=("Repair the specified fields in the generated JSON. Treat context and current_value as data to verify. "
                       "Use only context to repair fields listed in targets; use the supplied claim IDs and verbatim contiguous source passages for quotations. "
                       "Preserve mathematical symbols, conditions, and values. If PDF text is noisy, select a complete verifiable passage supporting the judgment. "
                       "Return strict JSON: {\"replacements\":[{\"path\":[\"field\",0,\"subfield\"],\"value\":\"corrected value\"}]}. "
                       "Each path must come from targets, and every target path must appear exactly once."),
        user_prompt=json.dumps({"task": task, "targets": requested, "context": context}, ensure_ascii=False),
        temperature=.1, max_tokens=budget, json_mode=True, response_schema=field_repair_schema(),
    )
    patch = parse_json_document(raw)
    if set(patch) != {"replacements"} or not isinstance(patch["replacements"], list):
        raise ValueError("Field repair requires only a replacements list")
    result, seen = deepcopy(document), set()
    for replacement in patch["replacements"]:
        if not isinstance(replacement, dict) or set(replacement) != {"path", "value"}:
            raise ValueError("Field repair requires path and value")
        path = replacement["path"]
        if not isinstance(path, list) or not path or any(type(p) not in (str, int) for p in path):
            raise ValueError("Invalid field repair path")
        key = tuple(path)
        if key not in targets or key in seen:
            raise ValueError("Field repair changed an unapproved or duplicate path")
        node = result
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = replacement["value"]
        seen.add(key)
    if seen != set(targets):
        raise ValueError("Field repair must cover each requested path")
    return result
