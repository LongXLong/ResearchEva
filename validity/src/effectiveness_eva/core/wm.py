"""Schema-driven Working Memory — the central data store for the unified pipeline.

Design:
  - 16 root collections, each with a defined key field and field schema.
  - Deep-merge upsert semantics: lists concatenate+deduplicate, dicts recurse, scalars override.
  - Schema validation: every upsert is validated against COLLECTION_DEFINITIONS.
  - Event log: append-only JSONL recording every mutation.
  - Checkpoints: per-phase completion tracking for resume support.
  - Save/load: serialise to JSON for persistence across stages.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from effectiveness_eva.core.wm_schema import COLLECTION_DEFINITIONS

logger = logging.getLogger(__name__)


class WorkingMemory:
    """Schema-driven working memory with 16 root collections."""

    def __init__(self) -> None:
        self._collections: dict[str, dict[str, dict]] = {}
        self._events: list[dict] = []
        self._checkpoints: dict[str, dict] = {}
        self._phase_events: int = 0

    # ── collection access ──────────────────────────────────────────

    def ensure_collection(self, name: str) -> None:
        if name not in self._collections:
            self._collections[name] = {}

    def get_collection(self, name: str) -> dict[str, dict]:
        return self._collections.get(name, {})

    def get_node(self, collection: str, key: str) -> dict | None:
        return self._collections.get(collection, {}).get(key)

    def delete_node(self, collection: str, key: str) -> None:
        if collection in self._collections and key in self._collections[collection]:
            del self._collections[collection][key]
            self._events.append(
                {
                    "op": "delete",
                    "collection": collection,
                    "key": key,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

    # ── upsert ─────────────────────────────────────────────────────

    def upsert(
        self,
        collection: str,
        key: str,
        data: dict,
        step: str = "",
        merge_strategy: str = "recurse",
    ) -> None:
        """Insert or merge a node into a collection.

        Args:
            collection: Root collection name (e.g. "code_functions").
            key: Node key within the collection.
            data: Node fields to write.
            step: Pipeline step identifier for provenance tracking.
            merge_strategy: "recurse" (recursive merge), "override" (full replace),
                           "preserve" (only write if key doesn't exist).
        """
        self.ensure_collection(collection)
        existing = self._collections[collection].get(key)

        if merge_strategy == "override" or existing is None:
            next_node = dict(data)
        elif merge_strategy == "preserve":
            return
        else:  # recurse
            next_node = self._deep_merge(existing, data)

        # Validate the node that will actually live in WM. This avoids false
        # warnings for legitimate partial updates such as {"status": "..."}.
        self._validate_upsert(collection, key, next_node, step)
        self._collections[collection][key] = next_node

        self._events.append(
            {
                "op": "upsert",
                "collection": collection,
                "key": key,
                "step": step,
                "strategy": merge_strategy,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    def _validate_upsert(self, collection: str, key: str, data: dict, step: str) -> None:
        """Validate upsert data against the schema. Logs warnings on mismatch."""
        schema = COLLECTION_DEFINITIONS.get(collection)
        if schema is None:
            logger.warning(
                "Working memory | Unregistered collection=%s, step=%s.", collection, step
            )
            return

        required = schema.get("required", [])
        missing = [f for f in required if f not in data or data[f] is None]
        if missing:
            logger.warning(
                "Working memory | collection=%s, key=%s, missing required fields=%s, step=%s.",
                collection, key, missing, step,
            )

        key_field = schema.get("key_field", "")
        if key_field and key_field != "plan_version":
            # For non-singleton collections, the key_field should match the key
            pass  # key is the upsert argument, always present by construction

    def _deep_merge(self, base: dict, update: dict) -> dict:
        """Merge update into base dict recursively.

        Rules:
          - New keys: always added.
          - Lists: concatenated (base + update), deduplicated.
          - Dicts: recursively merged.
          - Scalars/None: overridden by update.
        """
        result = dict(base)
        for k, v in update.items():
            if k not in result:
                result[k] = v
            elif isinstance(v, dict) and isinstance(result[k], dict):
                result[k] = self._deep_merge(result[k], v)
            elif isinstance(v, list) and isinstance(result[k], list):
                result[k] = self._merge_lists(result[k], v)
            else:
                result[k] = v
        return result

    def _merge_lists(self, base: list, update: list) -> list:
        """Merge lists without unbounded growth on keyed dict items."""
        key_fields = ("id", "key", "name", "path", "qname", "plan_id", "script_id", "run_id")
        if all(isinstance(item, dict) for item in base + update):
            merged = [dict(item) for item in base]
            index: dict[tuple[str, str], int] = {}
            for i, item in enumerate(merged):
                for field in key_fields:
                    if item.get(field) not in (None, ""):
                        index[(field, str(item.get(field)))] = i
                        break
            for item in update:
                item_key = None
                for field in key_fields:
                    if item.get(field) not in (None, ""):
                        item_key = (field, str(item.get(field)))
                        break
                if item_key and item_key in index:
                    merged[index[item_key]] = self._deep_merge(merged[index[item_key]], item)
                else:
                    item_repr = json.dumps(item, sort_keys=True, default=str)
                    if item_repr not in {json.dumps(x, sort_keys=True, default=str) for x in merged}:
                        merged.append(dict(item))
            return merged

        seen = {json.dumps(x, sort_keys=True, default=str) for x in base}
        merged = list(base)
        for item in update:
            item_repr = json.dumps(item, sort_keys=True, default=str)
            if item_repr not in seen:
                merged.append(item)
                seen.add(item_repr)
        return merged

    # ── query helpers ──────────────────────────────────────────────

    def find_by_field(self, collection: str, **kwargs) -> list[dict]:
        """Find nodes in a collection matching field=value pairs."""
        results = []
        for node in self._collections.get(collection, {}).values():
            if all(node.get(k) == v for k, v in kwargs.items()):
                results.append(node)
        return results

    def collection_size(self, name: str) -> int:
        return len(self._collections.get(name, {}))

    @property
    def collection_names(self) -> list[str]:
        return sorted(self._collections.keys())

    @property
    def total_nodes(self) -> int:
        return sum(len(c) for c in self._collections.values())

    # ── phase tracking ─────────────────────────────────────────────

    def start_phase(self, phase_name: str) -> None:
        self._phase_events = len(self._events)

    def mark_checkpoint(self, phase_name: str, status: str = "completed") -> None:
        self._checkpoints[phase_name] = {
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "events_in_phase": len(self._events) - self._phase_events,
        }

    def is_phase_completed(self, phase_name: str) -> bool:
        ckpt = self._checkpoints.get(phase_name, {})
        return ckpt.get("status") == "completed"

    # ── serialisation ──────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Project entire WM to a plain dict (collections only)."""
        return {"collections": self._collections}

    @classmethod
    def from_dict(cls, data: dict) -> "WorkingMemory":
        wm = cls()
        wm._collections = data.get("collections", {})
        return wm

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        state_path = path if path.suffix == ".json" else path / "wm_state.json"
        state_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        events_path = state_path.parent / "wm_events.jsonl"
        with open(events_path, "a", encoding="utf-8") as f:
            for evt in self._events[self._phase_events :]:
                f.write(json.dumps(evt, ensure_ascii=False) + "\n")
        self._phase_events = len(self._events)
        ckpt_path = state_path.parent / "wm_checkpoint.json"
        ckpt_path.write_text(
            json.dumps(self._checkpoints, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, path: Path) -> None:
        state_path = path if path.suffix == ".json" else path / "wm_state.json"
        if state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            self._collections = data.get("collections", {})
        ckpt_path = state_path.parent / "wm_checkpoint.json"
        if ckpt_path.exists():
            self._checkpoints = json.loads(ckpt_path.read_text(encoding="utf-8"))

    # ── summary ────────────────────────────────────────────────────

    def summary(self) -> str:
        lines = ["Working Memory State:"]
        for name in sorted(self._collections.keys()):
            size = len(self._collections[name])
            lines.append(f"  {name}: {size} nodes")
        lines.append(
            f"  total: {self.total_nodes} nodes across {len(self._collections)} collections"
        )
        lines.append(f"  checkpoints: {list(self._checkpoints.keys())}")
        return "\n".join(lines)
