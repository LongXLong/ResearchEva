"""Bounded dispatch and admission recovery; no semantic judgments."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
from typing import Any, Callable
from fidelity_eva.llm.client import LLMCallError, LLMBudgetError
from fidelity_eva.models import LLMUsage, to_plain
from fidelity_eva.execution_state import REVIEW_STAGES, failure_reason
from fidelity_eva.review_policy import unsent_budget_recovery

def _request_context(service: Any, subject_type: str, subject_id: str, phase: str, round_index: int = 0):
    context = getattr(service, "request_context", None)
    return context(subject_type=subject_type, subject_id=subject_id, phase=phase,
                   round_index=round_index) if context else nullcontext()


def _failed_task_usage(exc: LLMCallError, usages: list[LLMUsage], record: dict[str, Any]) -> None:
    usage = getattr(exc, "usage", None)
    if isinstance(usage, LLMUsage):
        usages.append(usage)
        record["usage"] = to_plain(usage)


def _review_tasks(
    tasks: dict[str, tuple[Any, ...]],
    review: Callable[..., Any],
    on_error: Callable[..., Any],
    *,
    subject_type: str,
    max_workers: int,
    usages: list[LLMUsage],
    task_usages: list[dict[str, Any]],
    issues: list[str],
    review_phase: str = "initial",
    round_index: int = 0,
    recover_budget: bool = False,
) -> dict[str, Any]:
    """Share bounded dispatch, error handling, and usage accounting."""
    results = {}
    if not tasks:
        return results
    service = getattr(review, "__self__", None)
    execution = getattr(service, "execution_tracker", None)
    task_stage = REVIEW_STAGES.get(subject_type, subject_type)
    if execution is not None:
        for subject_id in tasks:
            execution.plan(task_stage, subject_type, subject_id)
    def dispatch(subject_id, args):
        if execution is not None:
            execution.begin(task_stage, subject_type, subject_id)
        service = getattr(review, "__self__", None)
        with _request_context(service, subject_type,
                              subject_id, review_phase, round_index):
            checkpoint = getattr(service, "checkpoint_store", None)
            if checkpoint is not None:
                budget = getattr(service, "task_input_token_budget", None)
                kwargs = {"input_token_budget": budget} if budget is not None else {}
                return checkpoint.task(service, [subject_type, subject_id, review_phase, round_index, args],
                                       lambda: review(*args), **kwargs)
            return review(*args)

    deferred = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = iter(tasks.items())
        futures = {}
        def fill():
            while len(futures) < max_workers:
                task = next(pending, None)
                if task is None:
                    break
                subject_id, args = task
                futures[pool.submit(dispatch, subject_id, args)] = subject_id
        fill()
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda f: futures[f]):
                subject_id = futures.pop(future)
                record = {"subject_type": subject_type, "subject_id": subject_id,
                          "phase": review_phase, "round_index": round_index}
                try:
                    mapping, usage, task_issues = future.result()
                    usages.append(usage)
                    record["usage"] = to_plain(usage)
                    issues.extend(f"{subject_id}: {item}" for item in task_issues)
                except LLMCallError as exc:
                    status = "budget_limited" if isinstance(exc, LLMBudgetError) else "failed"
                    mapping = on_error(subject_id, status, exc)
                    record["error"] = str(exc)[:500]
                    record["reason_code"] = failure_reason(exc)
                    _failed_task_usage(exc, usages, record)
                    usage = getattr(exc, "usage", None)
                    if unsent_budget_recovery(exc, enabled=recover_budget):
                        deferred[subject_id] = tasks[subject_id]
                        record["initial_mapping"] = to_plain(mapping)
                    issues.append(f"{subject_id}: {str(exc)[:500]}")
                record["execution_status"] = mapping.execution_status
                if execution is not None:
                    execution.finish(task_stage, subject_type, subject_id, mapping.execution_status,
                                     reason_code=record.get("reason_code") or getattr(mapping, "review_skip_reason", ""),
                                     phase=review_phase, round_index=round_index, usage=record.get("usage"))
                task_usages.append(record)
                results[subject_id] = mapping
            fill()
    # Outstanding reservations have now settled. Give unsent reviews one serial
    # admission attempt before spending the remaining budget on corroboration.
    service = getattr(review, "__self__", None)
    for subject_id in tasks:
        if subject_id not in deferred:
            continue
        if service is not None and getattr(service, "run_budget_blocked", lambda: None)():
            break
        recovered = _review_tasks({subject_id: deferred[subject_id]}, review, on_error,
                                  subject_type=subject_type, max_workers=1, usages=usages,
                                  task_usages=task_usages, issues=issues,
                                  review_phase="budget_recovery", round_index=1)
        results.update(recovered)
    return results


