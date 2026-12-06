"""Versioned prompts for system functionality and workflow review."""

SYSTEM_DESCRIPTION_PROMPT_VERSION = "2026-10-10.system-description.exact-citations.v13"
SYSTEM_DESCRIPTION_SYSTEM_MESSAGE = (
    "Extract paper-described system functionality and workflow relations. "
    "Preserve exact source evidence and uncertainty."
)
#: Groups candidates the extraction already produced. It may not add functions.
#: v5 adds the applicability decision: whether the repository's code review
#: answers a candidate at all, from the paper's own commitment (cited work,
#: studied third-party internals, manual work) rather than from the executor.
SYSTEM_MERGE_REVIEW_PROMPT_VERSION = "2026-10-10.system-merge-review.containment.v11"
#: One attempt to re-quote evidence inside the span it already named.
SYSTEM_EVIDENCE_REPAIR_PROMPT_VERSION = "2026-10-09.system-evidence-repair.offered-spans.v2"
#: Links unattached steps to a parent unit, only with cited evidence.
SYSTEM_LINK_REVIEW_PROMPT_VERSION = "2026-10-09.system-link-review.containment.v2"
#: Groups functions into the coarse blocks one code review each will cover.
#: v2 asks for the block name and purpose in Chinese, because they become the
#: report's headings and its description column; function names stay as the
#: extraction wrote them, since those drive code retrieval.
#: v6 restores the September 30 grouping inputs and coarse capability prompt,
#: retaining singleton blocks and identified paper quotes.
#: v8 asks each block for its independent major commitments (one to four,
#: English statements with cited evidence), which the block review judges one
#: by one so one proven sub-capability cannot certify the whole block.
SYSTEM_BLOCK_PROJECTION_PROMPT_VERSION = "2026-10-10.system-block-projection.function-presence.v11"
#: One block's verdict against the code, with entry points and locations.
#: v3 asks the review to name the behaviors a partial or missing verdict
#: reports as absent, so the run can search the repository for them before the
#: verdict stands. v4 labels vendored candidates so library internals are not
#: read as the project's own implementation. v5 asks for the rationale and
#: unconfirmed details in Chinese (they are quoted in the report), keeps
#: missing_stages in the code's language (the whole-index search matches them
#: against identifiers), and stops requesting the unused inputs/outputs.
# v6 judges the existence of the headline capability, not the completeness of
# every paper substep. The version change invalidates cached v5 judgments.
# v7 fixes the citation contract: paired source IDs in object-form locations.
# v11 restores the September 30 coarse verdict criteria, retaining that contract.
# v12 retains block granularity while requiring the paper's essential execution
# contract, including input construction and consumption, before a presence verdict.
# v13 narrows ownership and observable-behavior criteria and requires explicit
# evidence for each claimed core gap; unknown details do not become defects.
# v15 limits partial verdicts to fundamental runtime defects.
# v14 binds requirements to their actual route/input and preserves mandatory
# actor-facing input stages when excluding ancillary procedures.
# v16 counts evidenced dependency execution, not merely vendored source presence.
# v17 separates absent operations from unresolved wiring and binds validation
# to the actual object being checked.
# v18 requires source-backed input-operation-result evidence for positive verdicts.
# v19 separates observable main-capability loss from protocol and strategy details.
# v20 requires an explicit reviewed scope for bounded absence judgments.
# v26 binds the verdict to the connected producer-to-consumer chain: unread
# internals below a connected chain do not block a positive verdict, and a
# constant or input-independent return consumed by the promised result is
# reported instead of deferred to unconfirmed details.
# v27 requires character-for-character ID copying from the quoted row's header
# before returning: an ID pair that does not exactly match a supplied row
# discards the whole reference (hex transcription slips otherwise void gaps).
# v28 puts the complete output template and status-dependent evidence fields
# together instead of introducing capability_check after an incomplete field list.
# v29 adds the structured `unresolved` list so an insufficient_evidence verdict
# hands its main open links to corroboration instead of burying them in prose.
# v30 requires every gap to state its scope (entry|path|capability) and to
# justify why the main capability cannot deliver before it is published.
# v31 keeps a privacy-flavored self-hosting promise in the deployment class
# and leaves the data-handling promise to the function that states it.
# v32 states that an unobservable external counterpart (a live site, a
# registration or release page) never alone makes a block insufficient.
# v33 adds the per-commitment judgments the block's total status is aggregated
# from: a block reads implemented only when every one of its independent major
# commitments is implemented with its own source references.
# v34 judges each small function by a related definition and a real call,
# registration, callback, test or executable entry. Precision, input use and
# result consumption are behavior details, not additional presence gates.
# v35 preserves paper scope/context and requires purpose/subsystem correspondence;
# v36 requires definition/call for function commitments and permits source windows.
# v37 shares window budgeting across preview and dispatch, preserves scope,
# and rejects uncalled certificates backed only by an incomplete caller.
# v38 uses strict majority for function-ID blocks and keeps scope/behavior
# observations separate from function-definition and invocation evidence.
# v39 separates the two ways a presence check fails: a function the paper names
# with no definition anywhere in the supplied candidate set is a missing related
# function (not_found, a gap), while a present definition whose call stayed
# unconfirmed is insufficient_evidence. v38 collapsed both into the latter, so a
# repository that had its implementation deleted could never report a gap.
SYSTEM_BLOCK_REVIEW_PROMPT_VERSION = "2026-10-12.system-block-review.function-presence.v39"
#: Places functions the projection left out into an existing block.
SYSTEM_BLOCK_ASSIGNMENT_PROMPT_VERSION = "2026-09-29.system-block-assignment.v1"
SYSTEM_FUNCTION_REVIEW_PROMPT_VERSION = "2026-10-03.system-function-review.role-bound.v7"
SYSTEM_FLOW_REVIEW_PROMPT_VERSION = "2026-09-28.system-flow-review.context.v3"
