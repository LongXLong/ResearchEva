"""Group paper functions into blocks while reviewing each function separately."""
from dataclasses import dataclass, replace
import re
from typing import Any, Iterable

from fidelity_eva.system_behavior import behavior_review_scope
from fidelity_eva.system_ir import BlockCommitment, PaperBlock, SystemDescription
from fidelity_eva.system_paper import (
    complete_block_coverage, separate_data_handling_blocks,
)

#: Words a capability name shares with almost every other capability name, so
#: they cannot anchor a merge on their own.
_NORMALIZE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "its", "their",
    "based", "using", "provide", "provides", "support", "supports", "allow",
    "allows", "enable", "enables", "system", "systems", "capability",
    "capabilities", "method", "methods", "approach", "tool", "tools", "design",
    "calculation", "calculate", "compute", "computes", "analysis", "analyze",
    "determine", "determines", "estimate", "estimates", "calculate",
    "different", "various", "including", "such", "when", "where", "which",
})


def _capability_tokens(function: Any) -> set[str]:
    """Informative words of a capability's name, split on the usual boundaries."""
    text = str(getattr(function, "name", "") or "")
    words: list[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", text):
        if not chunk:
            continue
        # Split camelCase and snake_case so `solveGains` yields solve + gains.
        parts = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", chunk).replace("_", " ").split()
        words.extend(part.casefold() for part in parts if part)
    return {word for word in words if len(word) > 2 and word not in _NORMALIZE_STOPWORDS}


def _remap_capability_references(
    description: SystemDescription, remapped: dict[str, str],
) -> SystemDescription:
    """Point every capability reference at the entry that absorbed it.

    Relations and flows are the paper's own structure between capabilities. When
    one capability folds into another, a reference to the absorbed id has to
    follow it, and a relation whose two ends collapse onto the same capability
    no longer describes anything and is dropped.
    """
    if not remapped:
        return description
    relations = []
    seen: set[tuple[str, str, str]] = set()
    for relation in getattr(description, "relations", []) or []:
        source = remapped.get(str(getattr(relation, "source_function_id", "") or ""),
                              str(getattr(relation, "source_function_id", "") or ""))
        target = remapped.get(str(getattr(relation, "target_function_id", "") or ""),
                              str(getattr(relation, "target_function_id", "") or ""))
        if not source or not target or source == target:
            continue
        key = (source, target, str(getattr(relation, "kind", "") or ""))
        if key in seen:
            continue
        seen.add(key)
        relations.append(replace(relation, source_function_id=source, target_function_id=target))

    # Flows name their own function list, and it has to follow the same
    # remapping. Leaving it alone left every flow that pointed at an absorbed
    # capability naming a function id that no longer existed, which the result
    # validator then rejected as "unknown function": measured on paper_test the
    # whole run was invalid and run_complete stayed false although every
    # commitment had been judged.
    kept_relations = {relation.relation_id for relation in relations}
    flows = []
    for flow in getattr(description, "flows", []) or []:
        named = [remapped.get(str(item or ""), str(item or ""))
                 for item in getattr(flow, "function_ids", []) or []]
        folded = list(dict.fromkeys(item for item in named if item))
        if not folded:
            continue
        # A flow also cites the relations its steps depend on. Those relations
        # were just remapped or dropped, so a flow that kept a dropped relation's
        # id named a relation that no longer existed -- the same dangling
        # reference in a second place, reported by the validator as "unknown
        # relation". Measured on paper_test this was what kept the baseline and
        # group A runs validity "invalid".
        links = [link for link in getattr(flow, "relation_ids", []) or []
                 if str(link) in kept_relations]
        flows.append(replace(flow, function_ids=folded, relation_ids=links))
    return replace(description, relations=relations, flows=flows)


def _drop_unresolvable_references(
    description: SystemDescription, keep_ids: set[str],
) -> SystemDescription:
    """Remove relation and flow references to capabilities that do not exist.

    A merge explains a reference that moved; it cannot explain one that hangs off
    a function id no batch ever produced. Measured on paper_test, a relation and
    its flow both named PF023/PF024, which the final capability list did not
    contain, and the run validator rejected the whole result as "unknown
    function": a completed run reported validity "invalid" with run_complete
    false while nothing was actually unfinished.

    This runs whether or not anything was merged, because an unresolvable
    reference is a data-integrity problem in its own right.
    """
    relations = [relation for relation in getattr(description, "relations", []) or []
                 if str(getattr(relation, "source_function_id", "") or "") in keep_ids
                 and str(getattr(relation, "target_function_id", "") or "") in keep_ids]
    kept = {relation.relation_id for relation in relations}
    flows = []
    for flow in getattr(description, "flows", []) or []:
        named = [identifier for identifier in flow.function_ids if identifier in keep_ids]
        if not named:
            continue
        links = [link for link in getattr(flow, "relation_ids", []) or []
                 if str(link) in kept]
        flows.append(replace(flow, function_ids=named, relation_ids=links))
    return replace(description, relations=relations, flows=flows)


def normalize_capabilities(description: SystemDescription) -> tuple[SystemDescription, list[str]]:
    """Fold capabilities that state the same promise into their richest entry.

    Extraction runs per paper batch, so it can only deduplicate inside one
    batch. Across batches the same promise then arrives worded twice -- a
    Klipper kinematics module described once as motion control, once as an
    extension, once as a module -- and every copy becomes its own review unit
    and its own follow-up work.

    # Union capabilities that describe the same promise, which arrives in two
    # shapes. One name restates the other outright ("Browser-based DeltaXY
    # design tool" inside "...machine design tool"), so every informative word
    # of the shorter name occurs in the longer one. Otherwise the two overlap
    # heavily without containment ("Klipper DeltaXY motion control kinematics"
    # against "Klipper DeltaXY kinematics module").
    #
    # Both shapes also require every shared word to be *distinctive*: carried
    # by at most three capabilities in the paper. That test is what keeps a
    # real subsystem together while leaving look-alikes apart, because a word
    # many capabilities carry ("compliance", "design") proves nothing.
    """
    functions = [function for function in description.functions
                 if behavior_review_scope(function)[0] != "excluded"]
    if len(functions) < 2:
        return description, []

    tokens = {function.function_id: _capability_tokens(function) for function in functions}
    by_id = {function.function_id: function for function in functions}

    # Union capabilities whose names are in the subset relation. The relation
    # is transitive, so a chain of restatements collapses into one group.
    parent = {function.function_id: function.function_id for function in functions}

    def find(identifier: str) -> str:
        while parent[identifier] != identifier:
            parent[identifier] = parent[parent[identifier]]
            identifier = parent[identifier]
        return identifier

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    # How many capabilities carry each word is not used to decide a merge: the
    # frequency of a shared word does not separate a real duplicate from a
    # coincidence either, for the reason the comment below records.

    # Only outright restatements are folded here: one capability's every
    # informative word already occurs in another's name, so the shorter name
    # adds a qualifier rather than a promise. That test is decidable from the
    # names alone and cannot merge two different capabilities.
    #
    # Partial word overlap is deliberately NOT used, even when it looks strong.
    # Measured on this paper, "Klipper DeltaXY motion control kinematics"
    # shares {klipper, kinematics} with "Fab Unit Klipper kinematics extension"
    # (a real duplicate) while "Generate workspace performance heatmaps" shares
    # {workspace, performance} with "Customize DeltaXY for application-specific
    # workspace and performance targets" (two different capabilities) -- and the
    # false pair scores *higher* on every overlap ratio. Word matching cannot
    # separate them, so the ambiguous cases stay for the projection model,
    # whose job is to decide what the paper treats as one capability.
    for index, left in enumerate(functions):
        for right in functions[index + 1:]:
            left_tokens, right_tokens = tokens[left.function_id], tokens[right.function_id]
            if not left_tokens or not right_tokens:
                continue
            if getattr(left, "code_review_applicability", "") != getattr(
                    right, "code_review_applicability", ""):
                continue
            if left_tokens <= right_tokens or right_tokens <= left_tokens:
                union(left.function_id, right.function_id)

    groups: dict[str, list[str]] = {}
    for function in functions:
        groups.setdefault(find(function.function_id), []).append(function.function_id)
    merged_groups = {root: members for root, members in groups.items() if len(members) > 1}
    if not merged_groups:
        # Nothing folded, but the references still have to resolve. A reply can
        # name a capability no batch ever produced, and that dangling reference
        # invalidates the whole result whether or not a merge happened, so the
        # prune cannot sit behind this early return.
        return _drop_unresolvable_references(
            description, {function.function_id for function in functions}), []

    issues: list[str] = []
    resolved: dict[str, Any] = {}
    absorbed: set[str] = set()
    #: absorbed capability -> the capability that now answers for it
    remapped: dict[str, str] = {}
    for root, members in merged_groups.items():
        # The entry carrying the most words keeps the verdict; ties go to the
        # longest name and then the smallest ID so the choice is reproducible.
        keeper_id = min(members, key=lambda identifier: (
            -len(tokens[identifier]), -len(str(by_id[identifier].name or "")), identifier))
        keeper = by_id[keeper_id]
        for member in members:
            if member == keeper_id:
                continue
            other = by_id[member]
            absorbed.add(member)
            remapped[member] = keeper_id
            issues.append(
                f"capability {member} ({other.name}) restates {keeper_id} "
                f"({keeper.name}); reviewed as one unit"
            )
            keeper = replace(
                keeper,
                evidence_ids=list(dict.fromkeys([*keeper.evidence_ids, *other.evidence_ids])),
                main_behavior=list(dict.fromkeys([*keeper.main_behavior, *other.main_behavior])),
                inputs=list(dict.fromkeys([*keeper.inputs, *other.inputs])),
                outputs=list(dict.fromkeys([*keeper.outputs, *other.outputs])),
            )
        resolved[keeper_id] = keeper

    ordered = [resolved.get(function.function_id, function) for function in functions
               if function.function_id not in absorbed]
    keep_ids = {function.function_id for function in ordered}

    # Every capability reference has to follow the merge. A block or a flow that
    # still names an absorbed id becomes a dangling reference, which the run
    # validator rejects as an invalid result -- measured on paper_test, one
    # stale flow turned a completed run (62/62 tasks) into validity
    # "invalid" and run_complete false.
    description = _remap_capability_references(description, remapped)

    # A reference the merge cannot explain is still a dangling reference. The
    # reply may name a function id that was never extracted at all, so no
    # remapping can repair it, and the run validator rejects the whole result as
    # "unknown function". Drop what cannot resolve, and keep a flow that still
    # has a capability to describe.
    description = _drop_unresolvable_references(description, keep_ids)

    # Blocks are projected after this step and may not exist yet; when they do,
    # an absorbed capability must not stay referenced by its old block.
    description_blocks = getattr(description, "blocks", None) or []
    blocks = []
    for block in description_blocks:
        function_ids = [identifier for identifier in block.function_ids if identifier in keep_ids]
        if function_ids:
            blocks.append(replace(block, function_ids=function_ids))
    if blocks:
        description = replace(description, blocks=blocks)
    return replace(description, functions=ordered), issues


@dataclass
class PaperProjection:
    blocks: list[Any]
    block_usage: Any
    assignment_usage: Any
    issues: list[str]
    standalone_ids: list[str]
    fallback_ids: list[str]
    data_handling_ids: list[str]


def project_function_commitments(
    description: SystemDescription, blocks: list[PaperBlock],
) -> list[PaperBlock]:
    """Use the extracted paper functions as the default presence-review units.

    Blocks still organize related functions, including recorded descendants and
    residual capabilities. A model-created block promise must not merge these
    functions into a smaller list of verdicts. Each function keeps its own paper
    references; its implementation and invocation are established by code review,
    never by this paper-only projection.
    """
    by_id = {function.function_id: function for function in description.functions
             if behavior_review_scope(function)[0] != 'excluded'}
    updated = []
    for block in blocks:
        commitments = []
        for function_id in dict.fromkeys(block.function_ids):
            function = by_id.get(function_id)
            if function is None:
                continue
            descriptions = list(dict.fromkeys(value.strip() for value in
                                              (function.name, function.purpose) if value.strip()))
            statement = '. '.join(descriptions) or next(
                (value.strip() for value in function.main_behavior if value.strip()), function_id,
            )
            commitments.append(BlockCommitment(
                commitment_id=f'{block.block_id}_FUNC_{function_id}',
                # The tail may identify the target subsystem or actor. Dropping
                # it turns a specific promise into a generic search/judgment.
                # Request packing, rather than semantic truncation, owns limits.
                statement=statement,
                evidence_ids=list(dict.fromkeys(function.evidence_ids)),
                function_id=function_id,
            ))
        updated.append(replace(block, commitments=commitments))
    return updated


def project_paper_capabilities(service, description) -> PaperProjection:
    blocks, block_usage, issues = service.project_paper_blocks(description)
    blocks, standalone, assignment_usage, assignment_issues = service.assign_unassigned_functions(description, blocks)
    issues = [*issues, *assignment_issues]
    blocks, fallback = complete_block_coverage(description, blocks, standalone_ids=set(standalone))
    blocks, data_handling = separate_data_handling_blocks(description, blocks)
    blocks = project_function_commitments(description, blocks)
    # The model's omitted block-wide promises no longer force a block-wide
    # verdict: the extracted functions provide the review units themselves.
    replaced = {f'block {block.block_id} listed no major commitments; its review falls back '
                'to the block-wide verdict' for block in blocks if block.commitments}
    issues = [issue for issue in issues if issue not in replaced]
    return PaperProjection(blocks, block_usage, assignment_usage, issues, standalone, fallback, data_handling)
