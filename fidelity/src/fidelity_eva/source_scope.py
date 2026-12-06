"""Share explicitly acquired repository scope without ranking it as a function."""
from __future__ import annotations


def scope_material_rows(rows):
    """Read-only docs/config context acquired by the existing source retriever.

    Acquisition owns the bounded file/excerpt policy. This selector neither
    invents repository responsibility nor turns descriptions into call evidence.
    """
    return with_scope_rows([], [row for row in rows
        if row[0].source_role in {"documentation", "configuration"}
        and row[1].review_role == "responsibility"
        and not row[1].error and row[1].text and row[2] is not None
        and row[2].directly_observed and row[1].source_hash
        and row[2].source_hash == row[1].source_hash])


def with_scope_rows(rows, scope_rows):
    """Serialize each source component once even across shared commitments."""
    result = {}
    for row in [*rows, *scope_rows]:
        identifier = row[0].component_id
        old = result.get(identifier)
        if old is None or (not row[1].truncated, len(row[1].text)) > (not old[1].truncated, len(old[1].text)):
            result[identifier] = row
    return list(result.values())


def scope_bindings(block_id, targets, scope_rows):
    """Context routes to every reviewed item, without creating call obligations."""
    return [{"block_id": block_id, "commitment_id": owner,
             "component_id": row[0].component_id, "role": "responsibility",
             "question_ids": [], "candidate_only": True}
            for owner in targets for row in scope_rows]
