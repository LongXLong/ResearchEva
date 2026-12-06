"""Phase 2 module — framework signal detection via import-pattern matching.

Deterministic matching of import statements against known library signatures.
No LLM involvement — this is pure static analysis.
"""

from __future__ import annotations

import re

#: Framework/library signatures: name → list of regex patterns to match in source code.
FRAMEWORK_SIGNATURES: dict[str, list[str]] = {
    "pytorch": [
        r"import\s+torch\b", r"from\s+torch\s+import", r"torch\.nn\b", r"torch\.optim\b",
        r"torch\.utils\.data", r"torch\.cuda\b", r"torch\.distributed\b",
        r"torchvision", r"torchaudio",
    ],
    "tensorflow": [
        r"import\s+tensorflow\b", r"from\s+tensorflow\s+import",
        r"tf\.keras\b", r"tensorflow\.keras\b",
    ],
    "huggingface": [
        r"from\s+transformers\b", r"from\s+datasets\b",
        r"AutoModel\b", r"AutoTokenizer\b", r"Trainer\b",
        r"from\s+tokenizers\b", r"from\s+accelerate\b",
    ],
    "lightning": [
        r"import\s+pytorch_lightning\b", r"from\s+pytorch_lightning\b",
        r"LightningModule\b", r"LightningDataModule\b",
    ],
    "sklearn": [
        r"from\s+sklearn\b", r"import\s+sklearn\b",
        r"sklearn\.model_selection\b", r"sklearn\.metrics\b",
    ],
    "wandb": [
        r"import\s+wandb\b", r"from\s+wandb\b", r"wandb\.init\b", r"wandb\.log\b",
    ],
    "hydra": [
        r"import\s+hydra\b", r"from\s+hydra\b", r"@hydra\.main\b",
        r"from\s+omegaconf\b", r"OmegaConf\b", r"DictConfig\b",
    ],
    "argparse": [r"argparse\.ArgumentParser\b", r"from\s+argparse\b"],
    "click": [r"import\s+click\b", r"from\s+click\b", r"@click\.\w+"],
    "tqdm": [r"from\s+tqdm\b", r"import\s+tqdm\b", r"tqdm\("],
    "dataloader": [r"DataLoader\b", r"tf\.data\.Dataset\b", r"torch\.utils\.data\.Dataset\b"],
    "yaml_config": [r"import\s+yaml\b", r"from\s+yaml\b", r"yaml\.safe_load\b", r"yaml\.load\b"],
    "logging": [r"import\s+logging\b", r"logging\.getLogger\b", r"logging\.basicConfig\b"],
    "pytest": [r"import\s+pytest\b", r"from\s+pytest\b", r"@pytest\.\w+"],
    "unittest": [r"import\s+unittest\b", r"from\s+unittest\b", r"unittest\.TestCase\b"],
    "docker": [r"FROM\s+\w+", r"Dockerfile"],
    "git": [r"\.gitignore", r"\.gitmodules"],
    "github_actions": [r"\.github/workflows"],
    "pre_commit": [r"\.pre-commit-config\.yaml"],
    "tree_sitter": [r"tree_sitter\b", r"tree-sitter\b"],
    "jinja2": [r"jinja2\b", r"Jinja2\b", r"from\s+jinja2\b"],
    "flask": [r"from\s+flask\b", r"import\s+flask\b", r"Flask\b"],
    "fastapi": [r"from\s+fastapi\b", r"import\s+fastapi\b", r"FastAPI\b", r"APIRouter\b"],
}

#: CLI framework signals (higher confidence, checked first).
CLI_SIGNATURES: dict[str, list[str]] = {
    "argparse": [r"argparse\.ArgumentParser\b"],
    "click": [r"@click\.\w+", r"click\.command\b"],
    "hydra": [r"@hydra\.main\b"],
    "typer": [r"import\s+typer\b", r"typer\.run\b"],
}

#: Configuration system signals.
CONFIG_SIGNATURES: dict[str, list[str]] = {
    "hydra": [r"@hydra\.main\b", r"from\s+omegaconf\b", r"DictConfig\b"],
    "yaml": [r"yaml\.safe_load\b", r"yaml\.load\b"],
    "argparse": [r"argparse\.ArgumentParser\b"],
    "json_config": [r"json\.load.*config", r"json\.load.*cfg"],
    "dotenv": [r"from\s+dotenv\b", r"load_dotenv\b", r"os\.environ\.get\b"],
}

#: Test framework signals.
TEST_SIGNATURES: dict[str, list[str]] = {
    "pytest": [r"import\s+pytest\b", r"from\s+pytest\b"],
    "unittest": [r"import\s+unittest\b", r"unittest\.TestCase\b"],
}


def detect_frameworks(source: str) -> list[str]:
    """Detect which frameworks/libraries a source file uses."""
    found: list[str] = []
    for name, patterns in FRAMEWORK_SIGNATURES.items():
        for pat in patterns:
            if re.search(pat, source, re.MULTILINE):
                found.append(name)
                break
    return sorted(found)


def detect_cli_framework(source: str) -> str | None:
    """Detect the CLI framework used in source code."""
    for name, patterns in CLI_SIGNATURES.items():
        for pat in patterns:
            if re.search(pat, source, re.MULTILINE):
                return name
    return None


def detect_config_system(source: str) -> list[str]:
    """Detect configuration system(s) used in source code."""
    found: list[str] = []
    for name, patterns in CONFIG_SIGNATURES.items():
        for pat in patterns:
            if re.search(pat, source, re.MULTILINE):
                found.append(name)
                break
    return found


def detect_test_framework(source: str) -> str | None:
    """Detect the test framework used."""
    for name, patterns in TEST_SIGNATURES.items():
        for pat in patterns:
            if re.search(pat, source, re.MULTILINE):
                return name
    return None


def classify_file_role(path: str, name: str, source: str) -> str:
    """Classify a source file into a role category."""
    path_lower = path.lower()
    name_lower = name.lower()

    # Entry points
    if name_lower in {"train.py", "main.py", "run.py", "eval.py", "evaluate.py",
                       "test.py", "inference.py", "predict.py", "serve.py", "app.py"}:
        return "entry_point"
    if re.search(r'\bif\s+__name__\s*==\s*["\']__main__["\']', source):
        return "entry_point"

    # Config files
    if name_lower.endswith((".yaml", ".yml", ".toml", ".cfg", ".ini", ".json")):
        return "config"
    if any(d in path_lower for d in ["config", "conf", ".config"]):
        return "config"

    # Test files
    if "test" in path_lower or name_lower.startswith("test_") or name_lower.endswith("_test.py"):
        return "test"

    # Core model/logic
    if any(d in path_lower for d in ["models", "model", "networks", "network",
                                      "layers", "modules", "backbone"]):
        return "core"
    if any(kw in name_lower for kw in ["model", "net", "network", "layer"]):
        return "core"

    # Data processing
    if any(d in path_lower for d in ["data", "dataset", "dataloader",
                                      "preprocessing", "transforms", "augment"]):
        return "data"

    # Training logic
    if any(kw in name_lower for kw in ["train", "optim", "loss", "scheduler",
                                        "criterion", "metric"]):
        return "training"

    # Evaluation
    if any(d in path_lower for d in ["eval", "evaluation", "metrics",
                                      "benchmark", "testing"]):
        return "evaluation"

    # Utility
    if any(d in path_lower for d in ["utils", "util", "helpers", "common",
                                      "tools", "misc", "scripts"]):
        return "utility"

    return "unknown"
