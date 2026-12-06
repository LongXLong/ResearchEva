"""Resolve model-service settings once for readiness checks and real launches.

Two layers exist and both stay supported:

1. **Explicit credential selection** (what the composer offers): a direction
   stores ``{credential_id, model}``.  The credential's address and key come
   from the server-side credential store; the model comes from the task itself.
   The resolver returns the values needed by exactly one child process, so two
   runs with two different keys never share global environment state.

2. **Service default configuration** (the historical path): environment
   variables resolved exactly as before.  Settings without a selection resolve
   here and the UI labels them Use service defaults.

Only the resolver sees a key value.  Public summaries and run snapshots carry
the credential name/id, the model name and a sanitized address — never the key.
"""
from __future__ import annotations

import os
from typing import Any

from . import credentials
from .credentials import safe_url

MODES = {
    "fidelity": ("presence",),
    "effectiveness": ("paper", "plan", "execute"),
    "novelty": ("reuse", "build"),
}
DEFAULT_MODES = {"fidelity": "presence", "effectiveness": "paper", "novelty": "reuse"}
DEFAULT_MODELS = {
    "fidelity": "gpt-6-luna",
    "effectiveness": "gpt-6-sol",
    "novelty_construction": "qwen3-30b",
    "novelty_taxonomy_design": "gpt-5.4",
    "novelty_taxonomy_audit": "gpt-5.4",
    "novelty_semantic_matching": "gpt-5.4",
    "novelty_relation_verification": "gpt-5.4",
}
NOVELTY_REASONING_ENV = {
    "novelty_taxonomy_design": "NOVELTY_TAXONOMY_DESIGN_MODEL",
    "novelty_taxonomy_audit": "NOVELTY_TAXONOMY_AUDIT_MODEL",
    "novelty_semantic_matching": "NOVELTY_SEMANTIC_MATCHING_MODEL",
    "novelty_relation_verification": "NOVELTY_RELATION_VERIFICATION_MODEL",
}
# The fidelity CLI accepts the *name* of an environment variable, never the key.
FIDELITY_KEY_ENV = "RESEARCH_EVA_FIDELITY_API_KEY"
SERVICE_DEFAULT_LABEL = "Use service defaults (environment variables)"

ROLE_TASKS = {
    "fidelity": ("Paper algorithm reconstruction", "Code retrieval", "Item-level verification", "Block scoring"),
    "effectiveness": ("Research idea extraction", "Evaluation plan generation", "Reported experiment extraction", "Coverage assessment"),
    "novelty_reasoning": ("Taxonomy design", "Audit/alignment", "Semantic matching", "Contribution-link verification", "Test-paper extraction"),
    "novelty_construction": ("Scope definition", "Retrieval planning", "Paper extraction", "Candidate screening", "Taxonomy assignment"),
}
# Internal per-step override variables of the novelty module.  A user-selected
# model must win over all of them; with the service-default path they keep
# their documented precedence.
NOVELTY_STEPS = {
    "novelty_taxonomy_design": ("Taxonomy design", "NOVELTY_TAXONOMY_DESIGN_MODEL", ("taxonomy_design",)),
    "novelty_taxonomy_audit": ("Taxonomy audit", "NOVELTY_TAXONOMY_AUDIT_MODEL", ("taxonomy_audit",)),
    "novelty_semantic_matching": ("Semantic matching", "NOVELTY_SEMANTIC_MATCHING_MODEL", ("semantic_matching",)),
    "novelty_paper_input_extraction": ("Test-paper extraction", "", ("paper_input_extraction",)),
    "novelty_relation_verification": ("Contribution-link verification", "NOVELTY_RELATION_VERIFICATION_MODEL", ("semantic_relation_verification",)),
}


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _first(*names: str) -> tuple[str, str]:
    for name in names:
        value = _env(name)
        if value:
            return value, name
    return "", ""


def _selection(settings: dict | None, key: str) -> dict[str, str]:
    raw = (settings or {}).get(key)
    if not isinstance(raw, dict):
        return {"credential_id": "", "model": ""}
    return {
        "credential_id": str(raw.get("credential_id") or "").strip(),
        "model": str(raw.get("model") or "").strip(),
    }


def _role(
    *,
    role: str,
    name: str,
    label: str,
    kind: str,
    tasks: tuple[str, ...],
    selection: dict[str, str],
    env_base_names: tuple[str, ...],
    env_model_names: tuple[str, ...],
    default_model: str,
    env_key_names: tuple[str, ...],
    key_label: str,
    base_missing_hint: str,
    key_default: str | None = None,
) -> dict:
    """Resolve one role, preferring a stored credential over the environment."""
    cid = selection["credential_id"]
    chosen_model = selection["model"]
    base_url = ""
    api_key = ""
    base_source = ""
    model_source = ""
    api_key_env = ""
    api_key_source = ""
    api_key_label = key_label
    key_set = False
    source = "service_default"
    missing: list[str] = []
    credential_name = ""
    credential_error = ""

    if cid:
        source = "credential"
        try:
            item = credentials.by_id(cid)
        except Exception as exc:  # pragma: no cover - storage failure only
            item = None
            credential_error = f"Cannot read credential: {exc}"
        if item is None:
            source = "missing"
            missing.append("Selected credential no longer exists; select another")
            base_source = model_source = "Credential unavailable"
        else:
            credential_name = item["name"]
            base_source = f"Credential '{credential_name}'"
            if not item["active"]:
                source = "missing"
                missing.append(f"Selected credential '{credential_name}' is disabled; select another")
            if credential_error:
                missing.append(credential_error)
            try:
                api_key = credentials.secret_of(cid) if item["key_set"] else ""
            except Exception:
                api_key = ""
                missing.append(f"Cannot read the key for credential '{credential_name}'; configure it again")
            key_set = bool(api_key)
            base_url = item.get("raw_base_url", "")
            api_key_env = "(key held by backend)"
            api_key_source = f"Credential '{credential_name}'"
            api_key_label = "Key configured (backend only; never returned to browser)"
            if not chosen_model:
                missing.append(f"No confirmed model for credential '{credential_name}'; select a model")
                model_source = "Awaiting confirmation"
            else:
                model_source = "Selected for this task"
            if not key_set and not any("key" in message.lower() for message in missing):
                missing.append(f"Selected credential '{credential_name}' has no available key; configure it again")
        api_key_configured = key_set
    else:
        base_url, base_source = _first(*env_base_names)
        model, env_model_source = _first(*env_model_names)
        chosen_model = chosen_model or model or default_model
        model_source = "Entered for this task (endpoint and key from service environment)" if selection["model"] else (env_model_source or "Module default")
        if len(env_key_names) > 1:
            # first name is the optional env that names a custom key variable
            api_key_env = _env(env_key_names[0]) or env_key_names[1]
        else:
            api_key_env = env_key_names[0]
        key_set = bool(_env(api_key_env))
        api_key = _env(api_key_env) if key_set else ""
        if not key_set and key_default is not None:
            key_set = True
            api_key = key_default
            api_key_label = f"{key_label} (not configured; using module default {key_default})"
            api_key_env = api_key_env or env_key_names[-1]
        api_key_source = api_key_env
        missing = []
        if not base_url:
            missing.append(base_missing_hint)
        if not key_set:
            missing.append(f"Missing model-key environment variable: {api_key_env}")
        api_key_configured = key_set

    return {
        "role": role,
        "name": name,
        "label": label,
        "kind": kind,
        "tasks": list(tasks),
        "credential_id": cid,
        "credential_name": credential_name,
        "selection_model": selection["model"],
        "base_url": base_url,
        "safe_base_url": safe_url(base_url),
        "base_url_source": base_source or "Not configured",
        "model": chosen_model,
        "model_source": model_source or "Module default",
        "api_key_env": api_key_env,
        "api_key_source": api_key_source,
        "api_key": api_key,
        "api_key_configured": api_key_configured,
        "api_key_label": api_key_label,
        "source": source,
        "explicit": source == "credential" or bool(selection["model"]),
        "missing": missing,
        "configured": not missing,
    }


def _fidelity_role(settings: dict | None) -> dict:
    return _role(
        role="fidelity",
        name="fidelity",
        label="Fidelity model",
        kind="model",
        tasks=ROLE_TASKS["fidelity"],
        selection=_selection(settings, "llm"),
        env_base_names=("FIDELITY_BASE_URL", "OPENAI_BASE_URL"),
        env_model_names=("FIDELITY_MODEL", "OPENAI_MODEL"),
        default_model=DEFAULT_MODELS["fidelity"],
        env_key_names=("FIDELITY_API_KEY_ENV", "OPENAI_API_KEY"),
        key_label="Fidelity model key",
        base_missing_hint=(
            "Missing FIDELITY_BASE_URL or OPENAI_BASE_URL. Launch blocked; "
            "the module default gateway will not be used."
        ),
    )


def _effectiveness_role(settings: dict | None) -> dict:
    return _role(
        role="effectiveness",
        name="effectiveness",
        label="Effectiveness model",
        kind="model",
        tasks=ROLE_TASKS["effectiveness"],
        selection=_selection(settings, "llm"),
        env_base_names=("EFFECTIVENESS_BASE_URL", "OPENAI_BASE_URL"),
        env_model_names=("EFFECTIVENESS_MODEL", "OPENAI_MODEL"),
        default_model=DEFAULT_MODELS["effectiveness"],
        env_key_names=("EFFECTIVENESS_API_KEY_ENV", "OPENAI_API_KEY"),
        key_label="Effectiveness model key",
        base_missing_hint="Missing EFFECTIVENESS_BASE_URL or OPENAI_BASE_URL",
    )


def _construction_role(settings: dict | None) -> dict:
    return _role(
        role="novelty_construction",
        name="novelty_construction",
        label="Construction model",
        kind="construction",
        tasks=ROLE_TASKS["novelty_construction"],
        selection=_selection(settings, "construction"),
        env_base_names=("NOVELTY_QWEN_BASE_URL",),
        env_model_names=("NOVELTY_QWEN_MODEL",),
        default_model=DEFAULT_MODELS["novelty_construction"],
        env_key_names=("NOVELTY_QWEN_API_KEY",),
        key_label="Novelty construction model key",
        base_missing_hint="Missing NOVELTY_QWEN_BASE_URL for landscape construction",
        key_default="local",
    )


def _reasoning_role(settings: dict | None, mode: str, input_kind: str) -> dict:
    tasks = list(ROLE_TASKS["novelty_reasoning"])
    if mode == "reuse":
        tasks = ["Semantic matching", "Contribution-link verification"] + (["Test-paper extraction"] if input_kind == "paper" else [])
    return _role(
        role="novelty_reasoning",
        name="novelty_reasoning",
        label="Reasoning model",
        kind="reasoning",
        tasks=tuple(tasks),
        selection=_selection(settings, "reasoning"),
        env_base_names=("OPENAI_BASE_URL",),
        env_model_names=("OPENAI_MODEL",),
        default_model=DEFAULT_MODELS["novelty_semantic_matching"],
        env_key_names=("OPENAI_API_KEY",),
        key_label="Novelty reasoning model key",
        base_missing_hint="Missing OPENAI_BASE_URL for novelty reasoning",
    )


def resolve(module: str, settings: dict | None = None, *, include_secret: bool = True) -> dict:
    """Return the model roles one module run needs, with per-role readiness."""
    if module not in MODES:
        raise ValueError("Unknown assessment module")
    settings = settings or {}
    mode = settings.get("mode") or DEFAULT_MODES[module]
    if mode not in MODES[module]:
        raise ValueError("Unsupported module mode: " + str(mode))
    input_kind = settings.get("input", "paper") if module == "novelty" else None
    roles: list[dict] = []
    if module == "fidelity":
        roles = [_fidelity_role(settings)]
    elif module == "effectiveness":
        roles = [_effectiveness_role(settings)]
    else:
        if mode == "build":
            roles.append(_construction_role(settings))
        roles.append(_reasoning_role(settings, mode, input_kind or "paper"))
    missing = [message for role in roles for message in role["missing"]]
    if not include_secret:
        roles = [{key: value for key, value in role.items() if key != "api_key"} for role in roles]
    return {
        "module": module,
        "mode": mode,
        "input": input_kind,
        "roles": roles,
        "configured": not missing,
        "missing": missing,
    }


def role_by_name(resolved: dict, name: str) -> dict | None:
    return next((role for role in resolved["roles"] if role["name"] == name), None)


def novelty_step_models(resolved: dict) -> list[dict]:
    """Per-step view for one novelty reasoning selection.

    With an explicit selection every step uses the selected model.  On the
    service-default path each step keeps the module's own override variable,
    which is what the module will actually read.
    """
    reasoning = role_by_name(resolved, "novelty_reasoning")
    if not reasoning:
        return []
    explicit = reasoning["explicit"]
    mode = resolved.get("mode")
    names = ["novelty_taxonomy_design", "novelty_taxonomy_audit",
             "novelty_semantic_matching", "novelty_paper_input_extraction",
             "novelty_relation_verification"]
    if mode == "reuse":
        names = ["novelty_semantic_matching", "novelty_paper_input_extraction",
                 "novelty_relation_verification"]
        if (resolved.get("input") or "paper") != "paper":
            names = [name for name in names if name != "novelty_paper_input_extraction"]
    steps = []
    for name in names:
        label, env_name, tasks = NOVELTY_STEPS[name]
        if explicit:
            model = reasoning["model"]
            model_source = "Selected for this task (overrides step-specific settings)"
        else:
            fallback = reasoning["model"]
            if name == "novelty_paper_input_extraction":
                model = _env("NOVELTY_SEMANTIC_MATCHING_MODEL") or fallback
                model_source = "NOVELTY_SEMANTIC_MATCHING_MODEL" if _env("NOVELTY_SEMANTIC_MATCHING_MODEL") else reasoning["model_source"]
            elif name == "novelty_relation_verification":
                model = _env(env_name) or _env("NOVELTY_SEMANTIC_MATCHING_MODEL") or fallback
                model_source = env_name if _env(env_name) else ("NOVELTY_SEMANTIC_MATCHING_MODEL" if _env("NOVELTY_SEMANTIC_MATCHING_MODEL") else reasoning["model_source"])
            else:
                model = _env(env_name) or fallback
                model_source = env_name if _env(env_name) else reasoning["model_source"]
        steps.append({
            "name": name,
            "label": label,
            "tasks": list(tasks),
            "env": env_name,
            "model": model,
            "model_source": model_source,
            "overridden_by_selection": explicit,
        })
    return steps


def novelty_dependencies(resolved: dict) -> list[dict]:
    """Step-level dependency rows that all point at the resolved reasoning profile.

    ``paper_input_extraction`` is folded into the semantic-matching row, matching
    the module's own routing: it reuses the matching client.
    """
    reasoning = role_by_name(resolved, "novelty_reasoning")
    if not reasoning:
        return []
    steps = {step["name"]: step for step in novelty_step_models(resolved)}
    names = ["novelty_taxonomy_design", "novelty_taxonomy_audit",
             "novelty_semantic_matching", "novelty_relation_verification"]
    if resolved.get("mode") == "reuse":
        names = ["novelty_semantic_matching", "novelty_relation_verification"]
    rows = []
    for name in names:
        step = steps[name]
        tasks = list(step["tasks"])
        if name == "novelty_semantic_matching" and "novelty_paper_input_extraction" in steps:
            tasks.append("paper_input_extraction")
        row = dict(reasoning)
        row.update({
            "name": step["name"],
            "label": step["label"],
            "kind": "reasoning",
            "tasks": tasks,
            "model": step["model"],
            "model_source": step["model_source"],
            "step_env": step["env"],
            "overridden_by_selection": step["overridden_by_selection"],
            "configured": reasoning["configured"],
            "missing": list(reasoning["missing"]),
        })
        rows.append(row)
    return rows


def resolution_errors(module: str, settings: dict | None = None) -> list[str]:
    try:
        return list(resolve(module, settings, include_secret=False)["missing"])
    except ValueError as exc:
        return [str(exc)]


def module_config(module: str, settings: dict | None = None) -> dict:
    """Compatibility shape used by readiness and the configuration overview."""
    resolved = resolve(module, settings, include_secret=False)
    dependencies = [dict(role) for role in resolved["roles"]]
    if module == "novelty":
        dependencies = [dep for dep in dependencies if dep["kind"] == "construction"] + novelty_dependencies(resolved)
    return {
        "module": resolved["module"],
        "mode": resolved["mode"],
        "input": resolved["input"],
        "dependencies": dependencies,
        "configured": resolved["configured"],
        "missing": resolved["missing"],
        "notice": "Checks configuration presence only; actual runs or explicit connection tests verify connectivity. Polling does not call models.",
    }


def public_config(cfg: dict) -> dict:
    """Browser-safe copy: no raw address, no credential value."""
    result = {key: value for key, value in cfg.items() if key != "dependencies"}
    result["dependencies"] = [
        {key: value for key, value in dep.items() if key not in {"base_url", "api_key"}}
        for dep in cfg.get("dependencies", [])
    ]
    return result


def public_module_config(module: str, settings: dict | None = None) -> dict:
    return public_config(module_config(module, settings))


def profiles() -> dict:
    """Service-default overview, used by GET /api/runtime/readiness."""
    result = {}
    for module, modes in MODES.items():
        for mode in modes:
            if module == "novelty":
                for input_kind in ("paper", "idea"):
                    result[f"{module}:{mode}:{input_kind}"] = public_module_config(
                        module, {"mode": mode, "input": input_kind, "enabled": True}
                    )
                # Compatibility key: default input is paper.
                result[f"{module}:{mode}"] = result[f"{module}:{mode}:paper"]
            else:
                result[f"{module}:{mode}"] = public_module_config(
                    module, {"mode": mode, "enabled": True}
                )
    return result


def task_profile(module: str, settings: dict | None = None) -> dict:
    """Public profile for a task's saved selection (no address, no key)."""
    return public_module_config(module, settings)


def fidelity_config(settings: dict | None = None) -> dict:
    return module_config("fidelity", settings or {"mode": "presence"})


def fidelity_checks() -> list[dict]:
    cfg = fidelity_config()
    dep = cfg["dependencies"][0]
    checks = [
        {
            "label": "Model endpoint (FIDELITY_BASE_URL / OPENAI_BASE_URL)",
            "ready": bool(dep["safe_base_url"]),
            "hint": dep["missing"][0] if not dep["safe_base_url"] else "",
        },
        {
            "label": "Model key " + dep["api_key_env"],
            "ready": dep["api_key_configured"],
            "hint": f"Configure {dep['api_key_env']} in the service environment",
        },
        {
            "label": "fidelity-eva command-line entry",
            "ready": bool(_which("fidelity-eva")),
            "hint": "Missing fidelity-eva entry; reinstall the four local packages in the project environment: python -m pip install -e ./fidelity -e ./validity -e ./novelty -e ./integration",
        },
    ]
    return checks


def _which(name: str) -> str | None:
    from . import module_entry

    return module_entry(name)


def _timeouts(names_flags: tuple[tuple[str, str], ...]) -> list[str]:
    options: list[str] = []
    for name, flag in names_flags:
        if _env(name):
            options.extend([flag, _env(name)])
    return options


def fidelity_cli_options(settings: dict | None = None, resolved: dict | None = None) -> list[str]:
    resolved = resolved or resolve("fidelity", settings or {"mode": "presence"})
    if not resolved["configured"]:
        raise ValueError("；".join(resolved["missing"]))
    dep = role_by_name(resolved, "fidelity")
    # Credential keys travel under a dedicated per-run variable; the historical
    # service-default path keeps reading the variable it already resolves.
    key_env = FIDELITY_KEY_ENV if dep["source"] == "credential" else (dep["api_key_env"] or FIDELITY_KEY_ENV)
    options = [
        "--llm-base-url",
        dep["base_url"],
        "--llm-api-key-env",
        key_env,
        "--llm-model",
        dep["model"],
    ]
    options.extend(_timeouts((
        ("FIDELITY_LLM_TIMEOUT", "--llm-timeout"),
        ("FIDELITY_LLM_TOTAL_TIMEOUT", "--llm-total-timeout"),
        ("FIDELITY_LLM_MAX_RETRIES", "--llm-max-retries"),
    )))
    return options


def effectiveness_cli_options(settings: dict | None = None, resolved: dict | None = None) -> list[str]:
    resolved = resolved or resolve("effectiveness", settings)
    if not resolved["configured"]:
        raise ValueError("；".join(resolved["missing"]))
    dep = role_by_name(resolved, "effectiveness")
    options = ["--base-url", dep["base_url"], "--model", dep["model"]]
    options.extend(_timeouts((
        ("EFFECTIVENESS_REQUEST_TIMEOUT", "--request-timeout"),
        ("EFFECTIVENESS_SCRIPT_TIMEOUT", "--timeout"),
        ("EFFECTIVENESS_MAX_RETRIES", "--max-retries"),
    )))
    return options


def child_environment(module: str, settings: dict | None = None, resolved: dict | None = None) -> dict[str, str]:
    """Environment additions for one child process.

    Only variable values appear here; they are merged into the child's own
    environment and never written to task configuration, command lines,
    snapshots or logs.
    """
    resolved = resolved or resolve(module, settings or {"mode": DEFAULT_MODES[module]})
    if not resolved["configured"]:
        raise ValueError("；".join(resolved["missing"]))
    env: dict[str, str] = {}
    if module == "fidelity":
        dep = role_by_name(resolved, "fidelity")
        env[FIDELITY_KEY_ENV] = dep["api_key"]
    elif module == "effectiveness":
        dep = role_by_name(resolved, "effectiveness")
        env["OPENAI_BASE_URL"] = dep["base_url"]
        env["OPENAI_MODEL"] = dep["model"]
        env["EFFECTIVENESS_MODEL"] = dep["model"]
        if dep["api_key"]:
            env["OPENAI_API_KEY"] = dep["api_key"]
    elif module == "novelty":
        construction = role_by_name(resolved, "novelty_construction")
        if construction:
            env["NOVELTY_QWEN_BASE_URL"] = construction["base_url"]
            env["NOVELTY_QWEN_MODEL"] = construction["model"]
            if construction["api_key"]:
                env["NOVELTY_QWEN_API_KEY"] = construction["api_key"]
        reasoning = role_by_name(resolved, "novelty_reasoning")
        env["OPENAI_BASE_URL"] = reasoning["base_url"]
        if reasoning["api_key"]:
            env["OPENAI_API_KEY"] = reasoning["api_key"]
        if reasoning["explicit"]:
            # A user-chosen model wins over every module-internal per-step
            # variable, including values left in the host environment/registry.
            env["OPENAI_MODEL"] = reasoning["model"]
            for name in NOVELTY_REASONING_ENV.values():
                env[name] = reasoning["model"]
        else:
            # Service default: keep the module's documented per-step precedence,
            # expressed explicitly so the child does not fall back to registry
            # values on a machine whose environment differs from the API host.
            env["OPENAI_MODEL"] = reasoning["model"]
            for step in novelty_step_models(resolved):
                if step["env"]:
                    env[step["env"]] = step["model"]
    return env


def child_env_removals(module: str, settings: dict | None = None) -> list[str]:
    """Inherited variables that must not be visible to this child process."""
    if module == "novelty" and (settings or {}).get("mode", "reuse") != "build":
        # A reuse run never builds a space: drop construction settings entirely.
        return ["NOVELTY_QWEN_BASE_URL", "NOVELTY_QWEN_MODEL", "NOVELTY_QWEN_API_KEY"]
    return []


def runtime_errors(module: str, settings: dict | None = None) -> list[str]:
    return resolution_errors(module, settings)


def snapshot(module: str, resolved: dict, *, captured: str = "") -> dict:
    """Non-sensitive record of what a run actually used."""
    roles = []
    for role in resolved["roles"]:
        roles.append({
            "role": role["role"],
            "label": role["label"],
            "tasks": role["tasks"],
            "source": role["source"],
            "source_label": (
                f"Credential '{role['credential_name']}'" if role["credential_id"] and role["credential_name"]
                else SERVICE_DEFAULT_LABEL
            ),
            "credential_id": role["credential_id"],
            "credential_name": role["credential_name"],
            "model": role["model"],
            "base_url": safe_url(role["base_url"]),
            "model_source": role["model_source"],
        })
    step_models: dict[str, str] = {}
    resolution = ""
    reasoning = role_by_name(resolved, "novelty_reasoning")
    if module == "novelty" and reasoning:
        for step in novelty_step_models(resolved):
            step_models[step["name"]] = step["model"]
        resolution = ("Explicit task model selection overrides module step-specific environment variables"
                      if reasoning["explicit"] else "Service defaults follow the module's existing precedence")
    return {
        "recorded": True,
        "module": module,
        "mode": resolved["mode"],
        "input": resolved["input"],
        "roles": roles,
        "steps": step_models,
        "resolution": resolution,
        "captured": captured,
    }


def describe_selection(module: str, settings: dict | None = None) -> dict:
    """Public, non-resolving description of a saved task selection."""
    keys = ("llm", "reasoning", "construction") if module == "novelty" else ("llm",)
    result = {}
    for key in keys:
        selection = _selection(settings, key)
        cid = selection["credential_id"]
        item = credentials.lookup_public(cid) if cid else None
        result[key] = {
            "credential_id": cid,
            "credential_name": item["name"] if item else "",
            "credential_active": bool(item and item["active"]),
            "model": selection["model"],
            "uses_service_default": not cid,
            "label": SERVICE_DEFAULT_LABEL if not cid else "",
        }
    return result


def redact_command(command: list[str]) -> list[str]:
    """Copy a command for logs/snapshots without URL userinfo or key values."""
    result = []
    redact_next = False
    url_flags = {"--llm-base-url", "--base-url", "--proxy-url"}
    for item in command:
        if redact_next:
            result.append(safe_url(item))
            redact_next = False
            continue
        if item in url_flags:
            result.append(item)
            redact_next = True
            continue
        if item in {"--api-key", "--llm-api-key"}:
            result.append(item)
            result.append("[redacted]")
            continue
        result.append(item)
    return result
