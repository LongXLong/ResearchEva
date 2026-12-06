"""Race bounded duplicate requests without waiting for losing connections."""

from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Any

from .cancellable_http import Cancellation, RequestCancelled


MAX_CONCURRENT_HTTP_REQUESTS = 4
_HTTP_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_HTTP_REQUESTS)


@dataclass
class Attempt:
    index: int
    cancellation: Cancellation = field(default_factory=Cancellation)
    dispatched: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    started: float = 0.0
    completed_at: float = 0.0
    soft_timeout: bool = False
    cancel_reason: str = ""
    response: Any = None
    error: Exception | None = None
    records: list = field(default_factory=list)


def race_requests(operation, *, attempts, hedge_after, deadline, fatal_error, retry_delay, admit=None):
    """Return winner/error and every dispatched attempt for the caller's ledger."""
    updates = queue.Queue()
    running: list[Attempt] = []
    winner = None
    final_error = None
    next_start = time.monotonic()

    def worker(attempt):
        acquired = False
        try:
            while not acquired:
                attempt.cancellation.check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                acquired = _HTTP_SLOTS.acquire(timeout=min(0.05, remaining))
            attempt.cancellation.check()
            attempt.started = time.monotonic()
            attempt.dispatched.set()
            operation(attempt, max(0.001, deadline - attempt.started))
        except RequestCancelled:
            pass
        except Exception as exc:
            attempt.error = exc
        finally:
            attempt.completed_at = time.monotonic()
            attempt.finished.set()
            if acquired:
                _HTTP_SLOTS.release()
            updates.put(attempt)

    try:
        while True:
            now = time.monotonic()
            if now >= deadline:
                completed_winners = [item for item in running if item.finished.is_set()
                                     and item.response is not None and item.error is None
                                     and item.completed_at <= deadline]
                if completed_winners:
                    winner = min(completed_winners, key=lambda item: item.completed_at)
                    break
                final_error = TimeoutError("LLM logical request total deadline exceeded")
                break
            if len(running) < attempts and now >= next_start:
                attempt = Attempt(len(running) + 1)
                running.append(attempt)
                try:
                    if admit is not None:
                        admit(attempt)
                except Exception as exc:
                    attempt.error = exc
                    attempt.finished.set()
                    updates.put(attempt)
                else:
                    threading.Thread(target=worker, args=(attempt,), daemon=True,
                                     name=f"llm-attempt-{attempt.index}").start()
                next_start = float("inf")  # Timing starts when an HTTP slot is acquired.
            latest = running[-1]
            if latest.dispatched.is_set() and not latest.finished.is_set():
                threshold = latest.started + hedge_after
                if now >= threshold:
                    latest.soft_timeout = True
                    if len(running) < attempts:
                        next_start = min(next_start, now)
                elif len(running) < attempts:
                    next_start = min(next_start, threshold)
            try:
                completed = updates.get(timeout=max(0.001, min(0.05, deadline - now,
                                                               max(0, next_start - now))))
            except queue.Empty:
                continue
            if completed.response is not None and completed.error is None:
                winner = completed
                break
            if completed.error is not None:
                final_error = completed.error
                if fatal_error(completed.error):
                    # Stop sending more copies, but an already running copy may
                    # still deliver a valid result from a different gateway worker.
                    attempts = len(running)
                if completed is latest and len(running) < attempts:
                    next_start = min(next_start, time.monotonic() + retry_delay(final_error, len(running) - 1))
            if all(item.finished.is_set() for item in running):
                completed_winners = [item for item in running if item.response is not None and item.error is None]
                if completed_winners:
                    winner = min(completed_winners, key=lambda item: item.completed_at)
                    break
                if len(running) >= attempts:
                    break
                delay = retry_delay(final_error, len(running) - 1)
                next_start = min(next_start, time.monotonic() + delay)
    finally:
        for attempt in running:
            if attempt is not winner:
                if not attempt.finished.is_set():
                    attempt.cancel_reason = "race_lost" if winner else "deadline_or_failure"
                attempt.cancellation.cancel()
    return winner, final_error, running
