"""Version-bound stage snapshots, task results and durable request outcomes.

Recovery keeps one logical run and its budget. A request with no durable outcome
is not resent: its reservation is retained and the outcome remains unknown.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from copy import deepcopy
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from fidelity_eva import models, system_ir
from fidelity_eva.artifacts import atomic_write_json
from fidelity_eva.llm.client import LLMCallError, LLMBudgetError, LLMPayloadError
from fidelity_eva.llm.service import LLMInputTokenBudget


_TYPES = {f"{module.__name__}.{name}": value for module in (models, system_ir)
          for name, value in vars(module).items() if isinstance(value, type) and is_dataclass(value)}


def encode(value):
    if is_dataclass(value):
        return {"$type": f"{type(value).__module__}.{type(value).__name__}",
                "fields": {item.name: encode(getattr(value, item.name)) for item in fields(value)}}
    if isinstance(value, tuple):
        return {"$tuple": [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        if "$type" in value:
            cls = _TYPES.get(value["$type"])
            if cls is None:
                raise ValueError("Checkpoint contains an unsupported data type")
            return cls(**{key: decode(item) for key, item in value["fields"].items()})
        if "$tuple" in value:
            return tuple(decode(item) for item in value["$tuple"])
        return {key: decode(item) for key, item in value.items()}
    return value


def digest(value):
    return hashlib.sha256(json.dumps(encode(value), sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


class CheckpointStore:
    def __init__(self, directory: Path | str, *, resume=False):
        self.directory = Path(directory)
        self.resume = resume
        self.meta = {}
        self.state = None
        self.completed = []
        self._lock = threading.RLock()
        self._lease = None
        self._sequence = 0
        self._counts = {}

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lease = (self.directory / ".writer.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self._lease.seek(0)
                if not self._lease.read(1):
                    self._lease.write(b"0")
                    self._lease.flush()
                self._lease.seek(0)
                msvcrt.locking(self._lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.directory / "run.json"
            if self.resume:
                self.meta = json.loads(path.read_text(encoding="utf-8"))
                if self.meta.get("checkpoint_version") != 1:
                    raise ValueError("Unsupported checkpoint version")
                pointer = self.directory / "latest.json"
                if pointer.exists():
                    row = json.loads(pointer.read_text(encoding="utf-8"))
                    target = (self.directory / row["path"]).resolve()
                    if self.directory.resolve() not in target.parents or digest(json.loads(target.read_text(encoding="utf-8"))) != row["sha256"]:
                        raise ValueError("Checkpoint snapshot failed integrity validation")
                    snapshot = json.loads(target.read_text(encoding="utf-8"))
                    self.completed = snapshot["completed"]
                    self.state = decode(snapshot["state"])
            elif path.exists():
                raise ValueError("Checkpoint run already exists; use resume or a new checkpoint directory")
        except BaseException:
            self._lease.close()
            self._lease = None
            raise
        return self

    def __exit__(self, *args):
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    def bind(self, identity, *, run_id, started_utc):
        if self.resume:
            if self.meta["identity"] != identity:
                raise ValueError("Resume inputs, evaluator source, or effective settings changed; start a new run")
        else:
            self.meta = {"checkpoint_version": 1, "run_id": run_id, "started_utc": started_utc,
                         "identity": identity, "segments": []}
        self.meta["segments"].append({"segment_id": uuid4().hex, "started_utc": datetime.now(timezone.utc).isoformat(),
                                       "kind": "resume" if self.resume else "initial"})
        atomic_write_json(self.directory / "run.json", self.meta)

    def done(self, phase):
        return phase in self.completed

    def save(self, phase, state):
        with self._lock:
            completed = list(dict.fromkeys([*self.completed, phase]))
            snapshot = {"completed": completed, "state": encode(state)}
            relative = f"snapshots/{uuid4().hex}.json"
            atomic_write_json(self.directory / relative, snapshot)
            atomic_write_json(self.directory / "latest.json", {"path": relative, "sha256": digest(snapshot)})
            self.completed = completed
            self.state = deepcopy(state)

    def records(self):
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in (self.directory / "requests").glob("*.json")]
        return sorted(rows, key=lambda row: row["sequence"])

    def attach(self, service):
        from fidelity_eva.llm.service import estimate_llm_input_tokens
        service.checkpoint_store = self
        rows = self.records()
        self._sequence = max((row["sequence"] for row in rows), default=0)
        elapsed = max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(self.meta["started_utc"])).total_seconds())
        service._run_budget.started_monotonic = time.monotonic() - elapsed
        service._run_budget.input_tokens = sum(self._charge(row)[0] for row in rows)
        service._run_budget.output_tokens = sum(self._charge(row)[1] for row in rows)
        service._request_usage = [self._usage(row) for row in rows]

        original = service._complete_json_cached
        def durable_request(*, stage, prompt_version, input_value, prompt, input_token_budget=None, on_request_dispatch=None, **kwargs):
            if input_token_budget is None:
                input_token_budget = getattr(service._request_local, "search_budget", None)
            context = dict(getattr(service._request_local, "context", {}))
            base_key = digest([context, stage, prompt_version, input_value, prompt, kwargs])
            with self._lock:
                ordinal = self._counts.get(base_key, 0)
                self._counts[base_key] = ordinal + 1
                key = digest([base_key, ordinal])
                target = self.directory / "requests" / f"{key}.json"
                existing = json.loads(target.read_text(encoding="utf-8")) if target.exists() else None
                if existing is None:
                    self._sequence += 1
                    estimated = estimate_llm_input_tokens(f"{kwargs.get('system', '')}\n{prompt}")
                    row = {"key": key, "sequence": self._sequence, "request_id": uuid4().hex,
                           "stage": stage, "prompt_version": prompt_version, "context": context,
                           "segment_id": self.meta["segments"][-1]["segment_id"],
                           "state": "started", "reservation": [estimated, int(kwargs.get("max_tokens") or 4000)],
                           "followup_reservation": math.ceil(estimated * getattr(
                               input_token_budget, "_estimate_multiplier", 1.0))
                               if input_token_budget is not None else 0}
                    atomic_write_json(target, row)
            if existing is not None:
                usage = self._usage(existing)
                if input_token_budget is not None and existing.get("followup_reservation") and usage.calls:
                    input_token_budget.charge_replayed(existing["followup_reservation"], usage.input_tokens)
                if existing["state"] != "completed":
                    error_cls = {"LLMBudgetError": LLMBudgetError, "LLMPayloadError": LLMPayloadError}.get(existing.get("error_type"), LLMCallError)
                    message = existing.get("error") or "Interrupted request outcome is unknown; it was not resent"
                    error = error_cls(message, reason_code=existing.get("reason_code", "budget_limit")) if error_cls is LLMBudgetError else error_cls(message)
                    error.usage = usage
                    raise error
                return deepcopy(existing["value"]), usage
            service._request_local.durable_request_id = row["request_id"]
            service._request_local.segment_id = row["segment_id"]
            try:
                value, usage = original(stage=stage, prompt_version=prompt_version, input_value=input_value,
                                        prompt=prompt, input_token_budget=input_token_budget,
                                        on_request_dispatch=on_request_dispatch, **kwargs)
            except LLMCallError as exc:
                row.update(state="failed", error_type=type(exc).__name__, error=str(exc)[:500], reason_code=getattr(exc, "reason_code", ""), usage=models.to_plain(exc.usage))
                row["request_id"] = exc.usage.request_id
                atomic_write_json(target, row)
                self._hold_unknown_charge(service, row)
                raise
            else:
                row.update(state="completed", value=value, usage=models.to_plain(usage), request_id=usage.request_id)
                atomic_write_json(target, row)
                self._hold_unknown_charge(service, row)
                return value, usage
            finally:
                service._request_local.durable_request_id = ""
                service._request_local.segment_id = ""
        service._complete_json_cached = durable_request

    @staticmethod
    def _charge(row):
        usage = row.get("usage")
        if usage is None or (usage.get("calls") and not usage.get("usage_known")):
            racing = [attempt for attempt in (usage or {}).get("attempts", []) if "race_attempt" in attempt]
            if racing:
                unknown = sum(not attempt.get("usage_known", False) for attempt in racing)
                return [usage.get(name, 0) + unknown * row["reservation"][i]
                        for i, name in enumerate(("input_tokens", "output_tokens"))]
            return [max(row["reservation"][i], usage.get(name, 0) if usage else 0)
                    for i, name in enumerate(("input_tokens", "output_tokens"))]
        return [usage["input_tokens"], usage["output_tokens"]] if usage["calls"] else [0, 0]

    def _hold_unknown_charge(self, service, row):
        usage = row["usage"]
        if usage["calls"] and not usage["usage_known"]:
            held = self._charge(row)
            with service._run_budget._lock:
                service._run_budget.input_tokens += held[0] - usage["input_tokens"]
                service._run_budget.output_tokens += held[1] - usage["output_tokens"]

    def can_replay(self, subject_type, subject_id, phases):
        return any(row["context"].get("subject_type") == subject_type
                   and row["context"].get("subject_id") == subject_id
                   and row["context"].get("phase") in phases for row in self.records())

    @staticmethod
    def _usage(row):
        if "usage" in row:
            return models.LLMUsage(**row["usage"])
        usage = models.LLMUsage(stage=row["stage"], prompt_version=row["prompt_version"],
                                request_id=row["request_id"], request_ids=[row["request_id"]], calls=1,
                                segment_id=row.get("segment_id", ""),
                                execution_status="failed", error_kind="interrupted_outcome_unknown")
        for name, value in row["context"].items():
            setattr(usage, name, value)
        return usage

    @staticmethod
    def _task_budget_request(budget, request, *, replay):
        """Account a task's durable request once in each budget in its chain.

        A completed task bypasses ``durable_request`` on replay. Its original
        request ledger, rather than the aggregated task usage, supplies the
        charge. The sets are local to the current budget objects: recovery
        restores the snapshot preceding this unfinished task phase.
        """
        reservation = request.get("followup_reservation", 0)
        usage = request.get("usage") or {}
        if reservation <= 0 or ("usage" in request and not usage.get("calls")):
            return
        actual = usage.get("input_tokens", 0)
        charged = actual if usage.get("usage_known") and actual > 0 else max(reservation, actual)
        request_id = request["request_id"]
        with budget._lock:
            # The dedup set lives on the budget and travels with its snapshot:
            # retrieval rebuilds the object every round, so a set held only on the
            # instance vanished each round and replayed requests were charged again.
            seen = budget._checkpoint_request_ids
            if request_id not in seen:
                if replay:
                    if budget._parent is None:
                        budget.charge_replayed(reservation, charged)
                    else:
                        # Debit this node separately so a shared parent does
                        # not charge an already replayed request twice.
                        budget.remaining_tokens -= charged
                        budget.reserved_estimate_tokens += reservation
                        budget.charged_input_tokens += charged
                        budget.request_count += 1
                seen.add(request_id)
            if budget._parent is not None:
                CheckpointStore._task_budget_request(budget._parent, request, replay=replay)

    def _task_budget_usage(self, budget, usage, *, replay):
        if budget is None:
            return
        request_ids = set(usage.request_ids)
        if usage.request_id:
            request_ids.add(usage.request_id)
        for request in self.records():
            if request.get("request_id") in request_ids:
                self._task_budget_request(budget, request, replay=replay)

    def task(self, service, key_parts, invoke, *, input_token_budget=None):
        target = self.directory / "tasks" / f"{digest(key_parts)}.json"
        with self._lock:
            if target.exists():
                row = json.loads(target.read_text(encoding="utf-8"))
                if row["state"] == "completed":
                    with service._review_packets_lock:
                        for packet in row["packets"]:
                            if packet not in service._review_packets:
                                service._review_packets.append(packet)
                    value = decode(row["result"])
                    self._task_budget_usage(input_token_budget, value[1], replay=True)
                    return value
            atomic_write_json(target, {"state": "in_progress", "subject": key_parts[:4]})
        try:
            value = invoke()
        except LLMCallError as exc:
            atomic_write_json(target, {"state": "failed", "subject": key_parts[:4],
                                       "error": str(exc)[:500], "usage": models.to_plain(getattr(exc, "usage", None))})
            raise
        request_ids = set(value[1].request_ids)
        packets = [row for row in service.source_packet_records() if request_ids.intersection(row["request_ids"])]
        self._task_budget_usage(input_token_budget, value[1], replay=False)
        atomic_write_json(target, {"state": "completed", "subject": key_parts[:4],
                                   "result": encode(value), "packets": packets})
        return value

    def context_state(self, ctx, **extra):
        names = ("usages", "task_usages", "issues", "stage_seconds", "material_selection_records",
                 "corroboration_records", "behavior_followups", "function_candidates", "mapping_by_function",
                 "reviewed_functions", "reviewed_blocks", "block_inputs", "reviewed_flows", "retry_log",
                 "flow_signatures", "flow_history", "retry_ready_utc")
        state = {name: getattr(ctx, name) for name in names}
        state["search_sessions"] = deepcopy(getattr(ctx, "search_sessions", {}))
        for name in ("reviewed_batches", "batch_review_records", "batch_connection_records", "source_review_plans"):
            state[name] = deepcopy(getattr(ctx, name, {} if name == "reviewed_batches" else []))
        state.update(result=ctx.result, retrieved=ctx.retriever.retrieved_by_component,
                     limits=ctx.retriever.retrieved_limits, dependencies=ctx.retriever.dependency_records,
                     followup_budget=ctx.followup_budget.snapshot(), packets=ctx.service.source_packet_records(),
                     paper_batches=ctx.service.paper_batch_results,
                     merge_review=ctx.service.paper_merge_review.as_row() if ctx.service.paper_merge_review else None,
                     run_budget={"input_tokens": ctx.service._run_budget.input_tokens,
                                 "output_tokens": ctx.service._run_budget.output_tokens},
                     **extra)
        return state

    def restore_context(self, ctx):
        state = self.state
        if state is None:
            return
        list_fields = ("usages", "task_usages", "issues", "material_selection_records", "corroboration_records",
                       "behavior_followups", "retry_log", "flow_history")
        for name in list_fields:
            getattr(ctx, name)[:] = state[name]
        for name in ("stage_seconds", "function_candidates", "mapping_by_function", "reviewed_functions",
                     "reviewed_blocks", "block_inputs", "reviewed_flows", "flow_signatures"):
            getattr(ctx, name).clear()
            getattr(ctx, name).update(state[name])
        ctx.search_sessions.clear()
        ctx.search_sessions.update(deepcopy(state.get("search_sessions", {})))
        ctx.reviewed_batches.clear()
        ctx.reviewed_batches.update(deepcopy(state.get("reviewed_batches", {})))
        for name in ("batch_review_records", "batch_connection_records", "source_review_plans"):
            getattr(ctx, name)[:] = deepcopy(state.get(name, []))
        ctx.retriever.retrieved_by_component.update(state["retrieved"])
        ctx.retriever.retrieved_limits.update(state["limits"])
        ctx.retriever.dependency_records[:] = state["dependencies"]
        ctx.service._review_packets = deepcopy(state["packets"])
        ctx.service.paper_batch_results = deepcopy(state["paper_batches"])
        ctx.service.paper_merge_review = SimpleNamespace(as_row=lambda: state["merge_review"]) if state["merge_review"] else None
        try:
            ctx.followup_budget.restore(state["followup_budget"])
        except ValueError as error:
            # A checkpoint taken under one follow-up input limit cannot be
            # re-founded onto another, but refusing to resume at all would turn a
            # budget retune into a hard crash mid-run. Start the pool fresh at the
            # configured limit and keep the divergence on record.
            ctx.followup_budget = LLMInputTokenBudget(ctx.config.followup_input_tokens)
            ctx.run_metadata["checkpoint_budget_reset"] = (
                f"follow-up input budget restored to the configured limit: {error}")
        ctx.retry_ready_utc = state.get("retry_ready_utc", "")
        if ctx.retry_ready_utc:
            remaining = max(0.0, (datetime.fromisoformat(ctx.retry_ready_utc) - datetime.now(timezone.utc)).total_seconds())
            ctx.retry_ready_at = time.monotonic() + remaining
