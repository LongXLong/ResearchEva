"""Conservative, language-specific resolution of indexed import targets.

Resolution identifies a file; it does not establish that an import executes it.
Runtime edges require a scanner-recorded import/load site with a known scope.
No suffix matching or general package-member expansion is used here.
"""
from __future__ import annotations

import posixpath
import re
import sys


_LANGUAGE_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "Python": (".py",),
    "JavaScript": (".js", ".mjs", ".cjs", ".jsx"),
    "TypeScript": (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"),
    "Rust": (".rs",), "Go": (".go",), "Java": (".java",),
    "Kotlin": (".kt", ".kts"), "Scala": (".scala",), "C#": (".cs",),
    "Ruby": (".rb",), "PHP": (".php",), "Swift": (".swift",),
    "Dart": (".dart",), "Lua": (".lua",), "R": (".r", ".R"),
    "Julia": (".jl",), "Fortran": (".f90", ".f95", ".f"),
    "C": (".h", ".c"),
    "C++": (".h", ".hpp", ".hh", ".hxx", ".cc", ".cpp", ".cxx"),
    "C/C++": (".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".cxx"),
    "Objective-C/MATLAB": (".h", ".m"), "Objective-C++": (".h", ".mm"),
    "Shell": (".sh", ".bash"), "Elixir": (".ex", ".exs"),
    "Erlang": (".erl", ".hrl"), "Clojure": (".clj", ".cljs"),
    "Groovy": (".groovy",),
}

# Kept public for callers that describe source extensions. Resolution never
# applies this aggregate across languages.
EXTENSIONS = tuple(dict.fromkeys(suffix for values in _LANGUAGE_EXTENSIONS.values()
                                 for suffix in values))
_INDEX_NAMES = {
    "Python": ("__init__.py",),
    "JavaScript": ("index.js", "index.mjs", "index.cjs", "index.jsx"),
    "TypeScript": ("index.ts", "index.tsx", "index.js", "index.jsx"),
    "Rust": ("mod.rs",),
}
_DOT_SEPARATED = {"Python", "Java", "Kotlin", "Scala", "C#", "Groovy",
                  "Julia", "Clojure", "Elixir", "Erlang"}
_COLON_SEPARATED = {"Rust", "C++", "C/C++"}
_PATH_SEPARATED = {"JavaScript", "TypeScript", "PHP", "Ruby", "Shell", "Lua",
                   "R", "Dart", "Swift", "Go", "Objective-C/MATLAB",
                   "Objective-C++", "Fortran", "C"}
_EXTERNAL_PREFIXES = ("package:", "dart:", "import:", "node:", "file:", "git+",
                      "std::", "core::", "alloc::", "java.", "javax.",
                      "System.", "kotlin.", "scala.", "github.com/", "golang.org/x/")


def is_language_path_shaped(language: str) -> bool:
    return language in _PATH_SEPARATED


def module_to_path(module: str, language: str) -> str:
    """Translate only the language's module separator, without fuzzy guesses."""
    text = str(module or "").strip().strip("'\"").replace("\\", "/")
    if language in _DOT_SEPARATED:
        text = text.replace(".", "/")
    elif language in _COLON_SEPARATED:
        text = text.replace("::", "/")
    if language == "Rust" and text.startswith("crate/"):
        text = "src/" + text[len("crate/"):]
    return text


def join_relative(importer: str, spec: str) -> str:
    """Join a slash-relative spec, refusing paths that leave the repository."""
    base = posixpath.dirname(str(importer or "").replace("\\", "/"))
    result = posixpath.normpath(posixpath.join(base, str(spec or "").replace("\\", "/")))
    if result in {".", ".."} or result.startswith(("../", "/")):
        return ""
    return result


def _python_relative(importer: str, raw: str) -> str:
    leading = len(raw) - len(raw.lstrip("."))
    parts = [part for part in posixpath.dirname(importer).split("/") if part]
    # One dot means this package, two dots its parent, and so on. Relative
    # imports cannot climb beyond the package/repository represented here.
    if not parts or leading > len(parts):
        return ""
    base = "/".join(parts[:len(parts) - leading + 1])
    tail = raw[leading:].replace(".", "/")
    return f"{base}/{tail}" if tail else base


def _source_path(path: str, language: str) -> bool:
    if path.endswith(".d.ts"):
        return False
    suffixes = _LANGUAGE_EXTENSIONS.get(language, ())
    if path.endswith(suffixes):
        return True
    return not posixpath.splitext(path)[1] and language in {"JavaScript", "TypeScript", "Shell"}


def target_candidates(module: str, language: str, known_paths: set[str],
                      importer: str = "") -> list[str]:
    """Return at most one target under deterministic language precedence.

    Unknown aliases, external packages and directory-only modules stay
    unresolved. A package import names its initializer, never all its files.
    """
    raw = str(module or "").strip()
    if not raw or language not in _LANGUAGE_EXTENSIONS:
        return []
    raw = re.split(r"\s+as\s+|\s+import\s+", raw)[0].strip()
    raw = raw.strip("<>").strip("'\"")
    if not raw or raw.startswith(_EXTERNAL_PREFIXES) or "://" in raw:
        return []
    if raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", raw):
        return []
    importer = str(importer or "").replace("\\", "/")
    relative = raw.startswith(".")
    if language == "Python":
        if not relative and raw.split(".", 1)[0] in getattr(sys, "stdlib_module_names", ()):
            return []
        if not re.fullmatch(r"\.*(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)?", raw):
            return []
        stem = _python_relative(importer, raw) if relative else module_to_path(raw, language)
    elif relative:
        stem = join_relative(importer, raw)
    elif language in {"JavaScript", "TypeScript"}:
        # Bare JS specifiers are packages/aliases, not files beside the entry.
        return []
    else:
        stem = module_to_path(raw, language)
    if not stem or stem.startswith(("../", "/")):
        return []
    stems = [stem]
    if language == "Rust" and stem.startswith("self/"):
        stems = [join_relative(importer, stem[len("self/"):])]
    # Rust/JVM imports can bind an item/class member from an owning module.
    # These are routing hints only; the repository layer gives them no calls.
    if language in {"Rust", "Java", "Kotlin", "Scala", "C#", "Groovy"}:
        owner = stem.rsplit("/", 1)[0] if "/" in stem else ""
        if owner:
            stems.append(owner)
    roots = ("",) if relative or language in {"JavaScript", "TypeScript"} else ("", "src/")
    if language in {"C", "C++", "C/C++", "Objective-C/MATLAB", "Objective-C++"}:
        stems.insert(0, join_relative(importer, raw))
        roots = ("", "include/", "src/")
    for base in dict.fromkeys(stems):
        if not base:
            continue
        for root in roots:
            candidate_base = root + base
            candidates = []
            if language == "Python":
                # Python's file finder checks an initialized package before a
                # module with the same stem.
                candidates.append(candidate_base + "/__init__.py")
            candidates.append(candidate_base)
            candidates.extend(candidate_base + suffix for suffix in _LANGUAGE_EXTENSIONS[language])
            if language != "Python":
                candidates.extend(candidate_base + "/" + name for name in _INDEX_NAMES.get(language, ()))
            for candidate in candidates:
                if candidate in known_paths and _source_path(candidate, language):
                    return [candidate]
    return []


def execution_targets(module: str, language: str, known_paths: set[str],
                      importer: str = "") -> list[str]:
    """Resolve one module plus Python's existing ancestor initializers.

    Initializers are precise ancestors of the selected module, not directory
    member guesses. An absolute import resolved under src/ does not import src
    itself when that directory is the source root.
    """
    selected = target_candidates(module, language, known_paths, importer)
    if language != "Python" or not selected:
        return selected
    target = selected[0]
    directories = target.split("/")[:-1]
    raw = re.split(r"\s+as\s+|\s+import\s+", str(module or "").strip())[0].strip("'\"")
    start = 0
    if raw and not raw.startswith("."):
        named_parts = len(raw.split("."))
        logical_parts = len(directories) if target.endswith("/__init__.py") else len(directories) + 1
        start = max(0, logical_parts - named_parts)
    initializers = [
        "/".join(directories[:depth]) + "/__init__.py"
        for depth in range(start + 1, len(directories) + 1)
        if "/".join(directories[:depth]) + "/__init__.py" in known_paths
    ]
    return list(dict.fromkeys([*initializers, target]))
