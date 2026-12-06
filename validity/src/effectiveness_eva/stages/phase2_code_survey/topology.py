"""Phase 2 module — project topology analysis.

Classifies modules into architectural layers (edge/mid/leaf/isolated)
based on the import graph: who imports whom.
"""

from __future__ import annotations


def analyze_topology(modules: dict[str, dict]) -> dict[str, dict]:
    """Assign topology_bucket to each module based on import relationships.

    Buckets:
      - edge:    depends on other project modules, but is NOT depended on.
                 These are entry-point modules (train.py, main.py).
      - mid:     depends on others AND is depended on by others.
                 Core business-logic modules.
      - leaf:    does NOT depend on other project modules, but IS depended on.
                 Utility/helper modules, pure-leaf code.
      - isolated: no internal dependencies in either direction.
                 Standalone scripts or config-only modules.
    """
    for mod_path, mod_info in modules.items():
        internal_imports = sum(1 for imp in mod_info.get("imports", []) if imp.get("internal"))
        internal_deps = len(mod_info.get("imported_by", []))

        if internal_imports > 0 and internal_deps == 0:
            mod_info["topology_bucket"] = "edge"
        elif internal_imports > 0 and internal_deps > 0:
            mod_info["topology_bucket"] = "mid"
        elif internal_imports == 0 and internal_deps > 0:
            mod_info["topology_bucket"] = "leaf"
        else:
            mod_info["topology_bucket"] = "isolated"
    return modules


#: Directory name → semantic label mapping for display.
DIR_SEMANTICS: dict[str, str] = {
    "models": "Model definitions",
    "model": "Model definitions",
    "networks": "Network architectures",
    "layers": "Network layers",
    "modules": "Functional modules",
    "backbone": "Backbone network",
    "data": "Data processing",
    "dataset": "Dataset",
    "datasets": "Datasets",
    "dataloader": "Data loading",
    "preprocessing": "Data preprocessing",
    "transforms": "Data transformations",
    "augmentation": "Data augmentation",
    "config": "Configuration file",
    "configs": "Configuration file",
    "conf": "Configuration file",
    "train": "Training logic",
    "training": "Training logic",
    "optim": "Optimizer",
    "optimizers": "Optimizers",
    "losses": "Loss functions",
    "scheduler": "Learning-rate scheduling",
    "eval": "Evaluation logic",
    "evaluation": "Evaluation logic",
    "metrics": "Evaluation metrics",
    "inference": "Inference logic",
    "utils": "Utility functions",
    "util": "Utility functions",
    "helpers": "Helper functions",
    "common": "Shared modules",
    "tools": "Tools",
    "scripts": "Scripts",
    "tests": "Test",
    "test": "Test",
    "docs": "Documentation",
    "examples": "Examples",
    "notebooks": "Notebooks",
    "logs": "Logs",
    "output": "Output",
    "checkpoints": "Model checkpoints",
    "weights": "Model weights",
    "api": "API interfaces",
    "cli": "Command-line interface",
    "core": "Core logic",
    "base": "Base class definitions",
}


def get_directory_semantics(dir_name: str) -> str:
    """Get the semantic label for a directory, or empty string."""
    return DIR_SEMANTICS.get(dir_name.lower(), "")
