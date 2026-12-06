"""Language-agnostic repository scanning for source evidence discovery."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import posixpath
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fidelity_eva.source_evidence import call_argument_bindings, source_excerpt
from fidelity_eva.repository_scope import is_test_path


SKIP_DIRS = {
    ".git", ".hg", ".svn", ".idea", ".vscode", ".mypy_cache", ".pytest_cache",
    "__pycache__", "node_modules", "vendor", "dist", "build", "target",
    "coverage", ".next", ".nuxt", ".venv", "venv", "virtualenv", "env",
    "site-packages",
}

#: Directory names that conventionally hold code the repository ships but does
#: not own (case6 vendors all of Eigen under ``include/Eigen``). These files
#: stay in the index -- a paper can describe a fork -- but they rank below
#: project code and a review must not read them as the repository's own
#: implementation. Names already in SKIP_DIRS are kept for completeness: the
#: marker is also applied to paths that arrive through other channels.
VENDORED_DIR_NAMES = {
    "third_party", "thirdparty", "third-party", "3rdparty", "3rd_party",
    "external", "vendored", "vendor", "deps", "dependencies", "subprojects",
    "bower_components", "node_modules", "site-packages", "dist-packages",
}

LANGUAGE_BY_EXTENSION = {
    ".ipynb": "Python",
    ".py": "Python", ".pyw": "Python",
    ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin", ".scala": "Scala",
    ".c": "C", ".h": "C/C++", ".cc": "C++", ".cpp": "C++", ".cxx": "C++", ".hpp": "C++",
    # Graphics and accelerator shader sources use C-family syntax and need
    # to participate in evidence extraction like other executable sources.
    ".glsl": "C/C++", ".hlsl": "C/C++", ".cl": "C/C++", ".osl": "C/C++",
    ".cs": "C#", ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP",
    ".lean": "Lean", ".v": "Verilog", ".sv": "SystemVerilog",
    ".swift": "Swift", ".m": "Objective-C/MATLAB", ".mm": "Objective-C++",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".fish": "Shell",
    ".r": "R", ".jl": "Julia", ".lua": "Lua", ".dart": "Dart",
    ".ex": "Elixir", ".exs": "Elixir", ".erl": "Erlang", ".clj": "Clojure",
    ".f": "Fortran", ".f90": "Fortran", ".f95": "Fortran", ".f03": "Fortran",
    # Grammar and lexer definitions (ANTLR, yacc/lex, BNF/EBNF/PEG) are
    # executable specifications: they state the input syntax a parser
    # accepts, and no callable carries that contract. Reading them lets a
    # claim about accepted syntax rest on the file that defines it.
    ".g4": "ANTLR grammar", ".g": "ANTLR grammar",
    ".y": "Yacc grammar", ".l": "Lex definition", ".lex": "Lex definition",
    ".bnf": "Grammar", ".ebnf": "Grammar", ".peg": "Grammar",
    ".pegjs": "Grammar", ".lark": "Grammar",
}

# Curly-brace C-family languages: keyword-free function headers
# ("static __always_inline __u64 page_walk_in_l1(__u64 hva) {") need a
# dedicated extractor because def/fn/func regexes never see them.
C_FAMILY_LANGUAGES = {
    "C", "C/C++", "C++", "C#", "Objective-C/MATLAB", "Objective-C++",
}

CONFIG_FILE_NAMES = {
    "pyproject.toml", "requirements.txt", "setup.py", "setup.cfg", "tox.ini",
    "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
    "cargo.toml", "androidmanifest.xml", "go.mod", "go.sum", "pom.xml", "build.gradle",
    "build.gradle.kts", "settings.gradle", "cmakelists.txt", "makefile",
    "dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "environment.yml", "environment.yaml", "poetry.lock", "pipfile",
    "gemfile", "composer.json", "mix.exs", "project.clj",
}

CONFIG_SUFFIXES = {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf", ".env"}
SUPPORT_SUFFIXES = {".md", ".rst", ".txt"}

#: A worker is not an application entry. It runs because a module constructs
#: it, so treating it as a root made its whole subtree look reachable: in the
#: DeltaXY case the case design deleted the entry-side ``initializeHeatmaps``
#: call while keeping ``heatmap/`` intact, and the worker root kept the dead
#: capability "reachable". Workers stay indexed, just not as roots.
WORKER_NAME_MARKERS = ("worker",)

ENTRY_NAME_TOKENS = {
    "main", "run", "train", "evaluate", "eval", "pipeline", "app",
    "server", "cli", "inference", "infer", "predict", "experiment",
    "service", "api",
}

#: A document that loads a module states that module's entry status: index.html
#: naming ``./js/index.js`` is the application entry, even though neither the
#: file name nor the file content matches any other entry rule.
_HTML_MODULE_REFERENCES = (
    re.compile(r"""<script[^>]*\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE),
    re.compile(r"""<link[^>]*\brel\s*=\s*["']modulepreload["'][^>]*\bhref\s*=\s*["']([^"']+)["']""",
               re.IGNORECASE),
)
HTML_ENTRY_SUFFIXES = {".html", ".htm"}

ENTRY_CONTENT_PATTERNS = (
    r'if\s+__name__\s*==\s*["\']__main__["\']',
    r"\bdef\s+main\s*\(",
    r"\bfunc\s+main\s*\(",
    r"\bfn\s+main\s*\(",
    r"\bint\s+main\s*\(",
    r"\bpublic\s+static\s+void\s+main\s*\(",
    r"\bpackage\s+main\b",
    r"\bapp\s*=\s*FastAPI\s*\(",
    r"\bcreateServer\s*\(",
    r"\bexpress\s*\(",
    r"@SpringBootApplication",
)

DATA_FILE_SUFFIXES = {
    ".csv", ".tsv", ".parquet", ".feather", ".pkl", ".pickle", ".npy",
    ".npz", ".jsonl", ".sqlite", ".db",
}

CORE_MODULE_TOKENS = {
    "model", "models", "encoder", "decoder", "network", "backbone", "fusion",
    "train", "training", "infer", "inference", "predict", "evaluate",
    "pipeline", "core", "service", "api", "algorithm", "data", "dataset",
    "config", "settings", "utils", "src", "lib",
}


@dataclass
class RepoFileInfo:
    path: str
    language: str = ""
    size: int = 0
    is_config: bool = False
    is_manifest: bool = False
    is_support: bool = False
    is_entry_candidate: bool = False
    entry_kind: str = ""
    entry_reasons: list[str] = field(default_factory=list)
    is_core_candidate: bool = False
    #: Non-empty when the file is in-repo code the project does not own: a
    #: vendored/third-party directory (the matched directory name) or an
    #: angle-bracket-included library tree (the tree's root directory). The
    #: file itself is still scanned and indexed; the marker only ranks it
    #: below project code.
    vendored_root: str = ""
    excerpt: str = ""
    callables: list["RepoCallableInfo"] = field(default_factory=list)
    parameters: list[dict[str, str]] = field(default_factory=list)
    definition_summary: list[str] = field(default_factory=list)
    import_summary: list[str] = field(default_factory=list)
    artifact_refs: list[str] = field(default_factory=list)
    bytes_read: int = 0
    file_size: int = 0
    read_truncated: bool = False
    parse_error: str = ""
    read_error: str = ""
    lines_read: int = 0
    analysis_data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RepoCallableInfo:
    qualified_name: str
    start_line: int
    end_line: int
    inputs: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    docstring: str = ""
    #: Decorator expressions as written, string arguments included. A route
    #: decorator often names the capability in words the symbol does not
    #: ("/register-course" over a function called register_exercise), and
    #: retrieval has nothing else to match on.
    decorators: list[str] = field(default_factory=list)
    is_async: bool = False
    kind: str = "function"
    cell_index: int = 0
    control_flow: list[dict[str, Any]] = field(default_factory=list)
    parameters: list[dict[str, str]] = field(default_factory=list)
    call_sites: list[dict[str, Any]] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)
    test_references: list[dict[str, Any]] = field(default_factory=list)
    scanner_detail_mode: str = "heuristic"
    symbol_id: str = ""
    source_window: str = ""
    source_window_truncated: bool = False
    call_bindings: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RepoSnapshot:
    root: str
    file_count: int
    source_file_count: int
    total_bytes: int
    languages: dict[str, int]
    tree: list[str]
    files: list[RepoFileInfo]
    entry_candidates: list[str]
    primary_entry_candidates: list[str]
    secondary_entry_candidates: list[str]
    config_files: list[str]
    manifests: list[str]
    support_files: list[str]
    scan_truncated: bool = False
    omitted_file_count: int = 0


def scan_repository(
    code_root: Path | str,
    *,
    #: Files visited before the walk stops. The previous 20,000 truncated the
    #: largest corpus repository (24,223 files) by 4,223 files, so its index was
    #: a partial view of the code and no absence verdict drawn from it could be
    #: trusted. Measured cost of the raise is on the largest repository only.
    max_files: int = 60_000,
    max_read_bytes: int | None = None,
    max_entry_chars: int = 16_000,
    max_core_chars: int = 14_000,
    max_source_chars: int = 12_000,
    max_config_chars: int = 5_000,
    only_paths: list[str] | tuple[str, ...] | None = None,
) -> RepoSnapshot:
    """Scan sources with a 16 MB analysis budget and bounded evidence windows.

    An explicit max_read_bytes remains a hard per-file cap, including targeted
    rescans. Configuration and support files retain the 250 KB default budget.
    """
    from fidelity_eva.repository_analysis.parsers import SUPPORTED
    root = Path(code_root).resolve()
    files: list[RepoFileInfo] = []
    tree: list[str] = []
    languages: dict[str, int] = {}
    total_bytes = 0
    omitted_file_count = 0
    if max_read_bytes is not None and max_read_bytes < 0:
        raise ValueError("max_read_bytes must be non-negative")
    if only_paths is None:
        def scan_priority(path):
            parts = path.relative_to(root).parts
            excluded = any(p.casefold() in VENDORED_DIR_NAMES for p in parts[:-1]) or _test_path_for_scan(path.relative_to(root).as_posix())
            if _is_config_file(path.name):
                rank = 0
            elif path.suffix.lower() in LANGUAGE_BY_EXTENSION:
                tokens = set(re.split(r'[^a-z0-9]+', path.stem.casefold()))
                rank = 1 if tokens & ENTRY_NAME_TOKENS else 2
            elif path.suffix.lower() in SUPPORT_SUFFIXES:
                rank = 3
            else:
                rank = 5
            return (bool(excluded), rank, len(parts), path.as_posix())
        from fidelity_eva.repository_scope import is_test_path as _test_path_for_scan
        paths = sorted(root.rglob("*"), key=scan_priority)
    else:
        # A targeted scan neither enumerates unrelated files nor follows a
        # supplied path outside the repository. Strict resolution is kept.
        paths = []
        for relative in dict.fromkeys(only_paths):
            candidate = root / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts or candidate.is_symlink():
                raise ValueError("targeted scan path is outside repository evidence policy")
            resolved = candidate.resolve(strict=True)
            if resolved != root and root not in resolved.parents:
                raise ValueError("targeted scan path resolves outside repository root")
            paths.append(candidate)
        paths.sort()

    for path in paths:
        # Inaccessible files (broken ACLs, placeholder files, dangling
        # reparse points) must not abort the whole scan.
        try:
            # A repository may contain a file symlink that points outside the
            # checkout.  Following it would copy an unrelated local file into
            # the LLM context, so symlinks are never treated as repository
            # evidence.  The resolved-path check also covers Windows reparse
            # points that are not reported as ordinary symlinks.
            if os.path.islink(path):
                continue
            if not path.is_file():
                continue
            # Resolve only after the file probe.  A file can legitimately stay
            # in the snapshot when its later stat call is denied; resolving it
            # first would turn that recoverable case into a skipped file.
            resolved_path = Path(os.path.realpath(path))
            if resolved_path != root and root not in resolved_path.parents:
                continue
        except (OSError, RuntimeError):
            continue
        rel_parts = path.relative_to(root).parts
        compilation_database=path.name=='compile_commands.json' and not any(part.startswith('.') for part in rel_parts) and not any(part in SKIP_DIRS-{'build','target'} for part in rel_parts)
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel_parts) and not compilation_database:
            continue
        # Project entries and sources precede data, tests and known vendors.
        # Apply a real file limit and count every eligible omitted file, so
        # a large checkout cannot silently become an unbounded scan.
        if len(tree) >= max_files:
            omitted_file_count += 1
            continue
        rel_path = path.relative_to(root).as_posix()
        tree.append(rel_path)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        total_bytes += size
        language = LANGUAGE_BY_EXTENSION.get(path.suffix.lower(), "")
        file_read_budget = max_read_bytes if max_read_bytes is not None else (
            16_000_000 if language in SUPPORTED or path.name=='compile_commands.json' else 250_000)
        is_config = _is_config_file(path.name)
        is_manifest = is_config
        is_support = _is_support_file(path, rel_path)
        is_core = _is_core_candidate(rel_path)
        # Name-only entry evidence decides whether the file is worth reading.
        # The content-based part is refined below, from text already in memory,
        # because a document that loads a module states that module's entry
        # status and reading the file twice for it would double the scan I/O.
        # The caller's cap applies on both branches. The ternary used to
        # hardcode 80_000 when it was None, which ignored `max_read_bytes`
        # entirely on that path, so a caller that lowered the cap for a large
        # repository still had entry detection read up to 80_000 bytes.
        entry_reasons = _entry_reasons(path, is_config,
                                       max_read_bytes=min(80_000, file_read_budget))
        is_entry = bool(entry_reasons)
        entry_kind = _entry_kind(rel_path, path, entry_reasons, is_config) if is_entry else ""
        if language:
            languages[language] = languages.get(language, 0) + 1

        file_text = ""
        file_raw = b""
        excerpt = ""
        read_error = ""
        parse_error = ""
        # Entry candidates without a known language (e.g. extension-less
        # shell scripts) still need their excerpt: they are the primary
        # evidence channel for the workflow the entry detection claims.
        if language or is_config or is_support or is_entry:
            read_limit = max(file_read_budget, 2_000_000) if path.suffix.lower() == ".ipynb" and only_paths is None else file_read_budget
            try:
                with path.open("rb") as handle:
                    file_raw = handle.read(read_limit)
            except OSError as exc:
                read_error = str(exc)
            if path.suffix.lower() == ".ipynb":
                file_text = _read_notebook_code(file_raw)
                try:
                    json.loads(file_raw.decode("utf-8-sig", errors="replace"))
                except (json.JSONDecodeError, TypeError) as exc:
                    parse_error = str(exc)
            else:
                file_text = file_raw.decode("utf-8-sig", errors="replace")
                if language == "Python" and file_text:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            ast.parse(file_text)
                    except (SyntaxError, ValueError, RecursionError) as exc:
                        parse_error = str(exc)
            excerpt = _limit_text(
                file_text,
                max_chars=(
                    max_entry_chars if is_entry
                    else max_core_chars if is_core
                    else max_config_chars if is_support
                    else max_config_chars if is_config
                    else max_source_chars if language
                    else 0
                ),
                language=language,
            )
        if file_text:
            refined = _entry_reasons(path, is_config, text=file_text)
            if refined:
                if not is_entry:
                    is_entry = True
                    # Content evidence alone: not a filename-declared entry.
                    entry_kind = "secondary"
                if not entry_reasons:
                    entry_reasons = refined
                elif is_entry and not excerpt:
                    # A file promoted by its content still needs its excerpt.
                    excerpt = _limit_text(file_text, max_chars=max_entry_chars, language=language)
        # Private legacy extraction helpers remain available for old snapshots;
        # the live scanner uses the scope-preserving grammar adapters.
        from fidelity_eva.repository_analysis.parsers import GRAMMARS, SUPPORTED, parse_source, scanner_callables
        analysis_data = parse_source(file_text, language, rel_path) if language in SUPPORTED and path.suffix.lower() != '.ipynb' else {}
        callables = scanner_callables(file_text, language, parsed=analysis_data) if language in GRAMMARS else _extract_callables(file_text, language)
        if language in GRAMMARS:
            _attach_leading_documentation(file_text, language, callables)
            _attach_leading_attributes(file_text, language, callables)
            source_lines = file_text.splitlines()
            for item in callables:
                if item.kind != 'module':
                    item.parameters = _c_callable_parameters(source_lines[item.start_line - 1:item.end_line], set(item.inputs))
        if path.suffix.lower() == ".ipynb":
            notebook_callables = _extract_notebook_callables(path, raw=file_raw)
            if notebook_callables:
                callables = notebook_callables
        source_lines = file_text.splitlines()
        for callable_info in callables:
            callable_info.symbol_id = _stable_symbol_id(
                rel_path,
                callable_info.qualified_name,
                callable_info.start_line,
                callable_info.end_line,
            )
            callable_info.source_window, callable_info.source_window_truncated = (
                _callable_source_window(file_text, callable_info, lines=source_lines)
            )
            if language == "Python" and not callable_info.cell_index:
                callable_info.call_bindings = call_argument_bindings(
                    "\n".join(source_lines[callable_info.start_line - 1:callable_info.end_line]),
                    caller=callable_info.qualified_name,
                    start_line=callable_info.start_line,
                )
        if analysis_data or is_config or path.suffix.lower() in {".html", ".htm", ".sh", ".bash"}:
            import hashlib
            analysis_data.update(path=rel_path, language=language, source_hash=hashlib.sha256(file_raw).hexdigest(),
                                 truncated=size > len(file_raw), shebang=file_text.startswith("#!"),
                                 entry_candidate=is_entry, entry_kind=entry_kind)
            if path.name in {"package.json", "tsconfig.json", "jsconfig.json"}:
                try:
                    analysis_data["config"] = json.loads(file_text)
                except (ValueError, TypeError):
                    analysis_data["error"] = "invalid_json_configuration"
            if path.name in {'compile_commands.json','CMakeLists.txt','Makefile','makefile','GNUmakefile'} or path.suffix=='.mk':
                from fidelity_eva.repository_analysis.context import read_build_context
                analysis_data['native_build_context']=read_build_context(file_text,path.name)
                analysis_data['native_build_context']['repository_root']=root.as_posix()
            if path.name == "go.mod":
                match = re.search(r"^module\s+(\S+)", file_text, re.MULTILINE)
                if match:
                    analysis_data["go_module"] = match.group(1)
            if path.name == "pyproject.toml":
                import tomllib
                try:
                    project_config=tomllib.loads(file_text)
                    scripts = project_config.get("project", {}).get("scripts", {})
                    analysis_data["console_scripts"] = list(scripts.values())
                    package_dirs=project_config.get('tool',{}).get('setuptools',{}).get('package-dir',{})
                    analysis_data['python_source_dirs']=[package_dirs['']] if isinstance(package_dirs.get(''),str) else ['src','.']
                except (ValueError, TypeError):
                    analysis_data["error"] = "invalid_pyproject_toml"
            if path.name == 'Cargo.toml':
                import tomllib
                try:
                    analysis_data['cargo'] = tomllib.loads(file_text)
                except (ValueError, TypeError):
                    analysis_data['error'] = 'invalid_cargo_toml'
            if path.name in {'build.gradle', 'build.gradle.kts'}:
                match = re.search(r'\bnamespace\s*(?:=\s*)?[\"\x27]([\w.]+)[\"\x27]', file_text)
                if match:
                    analysis_data['android_namespace'] = match.group(1)
            if path.name == 'AndroidManifest.xml':
                from xml.etree import ElementTree
                try:
                    # Reject entity declarations. Only registration attributes
                    # are read; no target code or Gradle expression is evaluated.
                    if '<!DOCTYPE' in file_text or '<!ENTITY' in file_text:
                        raise ValueError('entity_declaration')
                    manifest = ElementTree.fromstring(file_text)
                    android='{http://schemas.android.com/apk/res/android}'
                    application=manifest.find('application')
                    analysis_data['android_package']=manifest.get('package', '')
                    components=[]
                    if application is not None and application.get(android+'enabled', 'true') == 'true':
                        if application.get(android+'name'):
                            components.append(dict(kind='application',name=application.get(android+'name'),line=1))
                        for component in application:
                            if component.tag not in {'activity','activity-alias','service','receiver','provider'} or component.get(android+'enabled', 'true') != 'true':
                                continue
                            name=component.get(android+('targetActivity' if component.tag=='activity-alias' else 'name'), '')
                            if name and not name.startswith('@'):
                                match=re.search(re.escape(name), file_text)
                                components.append(dict(kind='activity' if component.tag=='activity-alias' else component.tag,name=name,
                                                       line=file_text.count('\n',0,match.start())+1 if match else 1))
                    analysis_data['android_components']=components
                except (ElementTree.ParseError, ValueError):
                    analysis_data['error']='invalid_android_manifest'
            if path.suffix.lower() in {".sh", ".bash"} or path.name.startswith("Dockerfile"):
                analysis_data["commands"] = [line for line in file_text.splitlines() if not line.lstrip().startswith("#")]
            if path.suffix.lower() in {".html", ".htm"}:
                analysis_data["html_scripts"] = html_module_sources(file_text)
        files.append(RepoFileInfo(
            analysis_data=analysis_data,
            path=rel_path,
            language=language,
            size=size,
            is_config=is_config,
            is_manifest=is_manifest,
            is_support=is_support,
            is_entry_candidate=is_entry,
            entry_kind=entry_kind,
            entry_reasons=entry_reasons,
            is_core_candidate=is_core,
            excerpt=excerpt,
            callables=callables,
            parameters=_extract_parameters(file_text, language),
            definition_summary=_extract_definitions(file_text, language),
            import_summary=_extract_imports(file_text, language),
            artifact_refs=_extract_artifact_refs(file_text),
            bytes_read=len(file_raw), file_size=size,
            read_truncated=size > len(file_raw) if language or is_config or is_support or is_entry else False,
            parse_error=parse_error, read_error=read_error,
            lines_read=len(file_text.splitlines()),
        ))

    _attach_test_references(files)

    # Mark in-repo code the project does not own, so retrieval can rank it
    # below project code without dropping it from the index.
    library_roots = _library_header_roots(files)
    for item in files:
        path_parts = item.path.replace("\\", "/").split("/")[:-1]
        for part in path_parts:
            if part.casefold() in VENDORED_DIR_NAMES:
                item.vendored_root = part
                break
        if library_roots.get(item.path):
            item.vendored_root = library_roots[item.path]

    # A module a document loads is itself an entry: the document justifies it,
    # so the module's callables are roots too rather than only reachable
    # through a worker or a callback that happens to sit in the same folder.
    files_by_name: dict[str, list[Any]] = {}
    for item in files:
        files_by_name.setdefault(item.path.replace("\\", "/").rsplit("/", 1)[-1].casefold(),
                                 []).append(item)
    for item in files:
        if not item.is_entry_candidate or Path(item.path).suffix.lower() not in HTML_ENTRY_SUFFIXES:
            continue
        for source in html_module_sources(item.excerpt or ""):
            if source.startswith(("http://", "https://", "//")):
                continue
            for loaded in files_by_name.get(_basename_key(source), ()):
                if loaded is item or loaded.is_entry_candidate:
                    continue
                loaded.is_entry_candidate = True
                loaded.entry_kind = loaded.entry_kind or "secondary"
                loaded.entry_reasons = [
                    *loaded.entry_reasons, f"loaded as a module by {item.path}",
                ]

    return RepoSnapshot(
        root=str(root),
        file_count=len(tree),
        source_file_count=sum(languages.values()),
        total_bytes=total_bytes,
        languages=dict(sorted(languages.items(), key=lambda item: (-item[1], item[0]))),
        tree=tree,
        files=files,
        entry_candidates=[item.path for item in files if item.is_entry_candidate],
        primary_entry_candidates=[
            item.path for item in files if item.entry_kind == "primary"
        ],
        secondary_entry_candidates=[
            item.path for item in files if item.entry_kind == "secondary"
        ],
        config_files=[item.path for item in files if item.is_config],
        manifests=[item.path for item in files if item.is_manifest],
        support_files=[item.path for item in files if item.is_support],
        scan_truncated=omitted_file_count > 0,
        omitted_file_count=omitted_file_count,
    )


def _stable_symbol_id(
    path: str,
    qualified_name: str,
    start_line: int,
    end_line: int,
) -> str:
    normalized_path = path.replace("\\", "/")
    key = f"{normalized_path}|{qualified_name}|{start_line}:{end_line}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return f"sym_{digest}"


def _callable_source_window(
    text: str,
    callable_info: RepoCallableInfo,
    *,
    limit: int = 12_000,
    lines: list[str] | None = None,
) -> tuple[str, bool]:
    """Return the exact scanned line window for one deterministic symbol.

    The report stage compacts windows before prompting, so a wider scan cap
    costs storage, not tokens -- while a too-small cap silently hides the tail
    of long evaluation functions from every later comparison (case7 run6:
    claims citing lines 527-610 of a 218-line function got no evidence).
    """
    if callable_info.start_line <= 0 or callable_info.end_line < callable_info.start_line:
        return "", False
    lines = text.splitlines() if lines is None else lines
    window = "\n".join(lines[callable_info.start_line - 1:callable_info.end_line])
    return source_excerpt(window, limit=limit, start_line=callable_info.start_line)


def _own_nodes(node: ast.AST, kind: type) -> list[Any]:
    """The nodes of ``kind`` in a function's own body, nested defs excluded.

    A nested function's branches decide what that function returns, not what its
    enclosing function does, so they are not the enclosing function's rule.
    """
    found: list[Any] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(child, kind):
            found.append(child)
        found.extend(_own_nodes(child, kind))
    return found


def _directory_of(path: str) -> str:
    normalized = path.replace("\\", "/")
    return normalized.rsplit("/", 1)[0] if "/" in normalized else ""


def _library_header_roots(files: list[RepoFileInfo]) -> dict[str, str]:
    """Map vendored/system library files to the tree root that anchors them.

    Anchored on ``#include <...>`` targets (system/vendored-library headers):
    the targets themselves plus every file under their directory when that
    subtree concentrates many language files. This keeps one aggregate
    include (case6: ``<Eigen/Dense>``) from dragging 312 library headers into
    core selection through generic path tokens, while a project including its
    own headers by angle brackets in a small directory is left untouched.
    """
    # Include every file keyed by both its normalized path and module path:
    # aggregate headers like Eigen's extensionless ``Dense`` have no language
    # suffix, so _source_module_index skips them and <Eigen/Dense> would
    # never anchor the vendored-tree exclusion.
    module_index: dict[str, list[str]] = {}
    for item in files:
        keys = {_module_path(item.path), item.path.replace("\\", "/")}
        for key in keys:
            if key:
                module_index.setdefault(key, []).append(item.path)
    anchors: set[str] = set()
    suffix_index: dict[str, list[str]] = {}
    for key, paths in module_index.items():
        parts = key.split('/')
        for i in range(len(parts)):
            suffix_index.setdefault('/'.join(parts[i:]), []).extend(paths)
    for item in files:
        for import_value in item.import_summary:
            if not import_value.strip().startswith("<"):
                continue
            module = _import_module_name(import_value)
            directory = posixpath.dirname(_module_path(item.path))
            candidates = [*module_index.get(module, []), *module_index.get(posixpath.normpath(posixpath.join(directory, module)), [])]
            if not candidates:
                matches = set(suffix_index.get(module.lstrip('.'), []))
                candidates = list(matches) if len(matches) == 1 else []
            for candidate in candidates:
                anchors.add(candidate)
    if not anchors:
        return {}

    subtree_counts: Counter[str] = Counter()
    for item in files:
        if not item.language:
            continue
        parts = _directory_of(item.path).split("/")
        for depth in range(1, len(parts) + 1):
            subtree_counts["/".join(parts[:depth])] += 1

    roots: dict[str, str] = {anchor: _directory_of(anchor) for anchor in anchors}
    for directory in {_directory_of(anchor) for anchor in anchors}:
        if directory and subtree_counts.get(directory, 0) >= 30:
            prefix = directory + "/"
            for item in files:
                if item.path.replace("\\", "/").startswith(prefix):
                    roots[item.path] = directory
    return roots


ARTIFACT_REF_PATTERN = re.compile(
    r"\b([A-Za-z0-9_][A-Za-z0-9_\-.]*\.(?:o|obj|so|dylib|dll|ko|elf|bin|"
    r"py|pyc|js|mjs|cjs|jar|exe|wasm))\b"
)
MAX_ARTIFACT_REFS_PER_FILE = 24
def _extract_artifact_refs(text: str) -> list[str]:
    """Collect compiled/runtime artifact names referenced in source text.

    Loaders reference their program sources through built object names
    (``load_hyperupcall("./ept_fault.bpf.o")``) rather than includes, so
    these references are the only static edge to eBPF/plugin source files.
    """
    refs: list[str] = []
    seen: set[str] = set()
    for match in ARTIFACT_REF_PATTERN.finditer(text):
        value = (
            match.group(1).replace("\\", "/").rsplit("/", 1)[-1]
            .strip().lower()
        )
        if not value or value in seen:
            continue
        seen.add(value)
        refs.append(value)
        if len(refs) >= MAX_ARTIFACT_REFS_PER_FILE:
            break
    return refs


def _resolve_import_candidates(
    import_value: str,
    source_path: str,
    module_index: dict[str, list[str]],
) -> list[str]:
    module = _import_module_name(import_value)
    if not module:
        return []
    source_module = _module_path(source_path)
    source_dir = posixpath.dirname(source_module)
    candidates: list[str] = []

    if module.startswith("."):
        relative = _resolve_relative_module(source_dir, module)
        candidates.extend(module_index.get(relative, []))
    else:
        candidates.extend(module_index.get(module, []))
        relative = posixpath.normpath(posixpath.join(source_dir, module))
        candidates.extend(module_index.get(relative, []))

    if not candidates:
        suffix = "/" + module.lstrip(".")
        matches = {
            path
            for indexed_module, paths in module_index.items()
            if indexed_module.endswith(suffix)
            for path in paths
        }
        if len(matches) == 1:
            candidates.extend(matches)
    return sorted(set(candidates))


def _import_module_name(import_value: str) -> str:
    value = import_value.strip().strip("'\"<>")
    if not value:
        return ""
    first = re.split(r"[\s;]+", value, maxsplit=1)[0]
    first = first.strip("'\",;")
    if first in {"import", "from", "require", "use"}:
        return ""
    normalized = first.replace("\\", "/").rstrip("/")
    if normalized.startswith("."):
        return normalized
    head, dot, extension = normalized.rpartition(".")
    if dot and f".{extension.lower()}" in LANGUAGE_BY_EXTENSION:
        # A real file name ("ept_fault.h"), not a dotted module path
        # ("os.path"): resolve against the file stem, otherwise
        # same-directory C headers can never match their source module.
        return head
    return normalized.replace(".", "/")


def _resolve_relative_module(source_dir: str, module: str) -> str:
    leading = len(module) - len(module.lstrip("."))
    remainder = module[leading:].replace("\\", "/").lstrip("/")
    suffix = Path(remainder).suffix.lower()
    if suffix in LANGUAGE_BY_EXTENSION:
        remainder = remainder[: -len(suffix)]
    base = source_dir
    for _ in range(max(0, leading - 1)):
        base = posixpath.dirname(base)
    return posixpath.normpath(posixpath.join(base, remainder))


def _module_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    suffix = Path(normalized).suffix.lower()
    if suffix and suffix in LANGUAGE_BY_EXTENSION:
        normalized = normalized[: -len(suffix)]
    return normalized.strip("/")


def _read_bytes_prefix(path: Path, limit: int) -> bytes:
    """Read at most ``limit`` bytes without pulling the whole file in first."""
    try:
        with path.open("rb") as handle:
            return handle.read(limit)
    except OSError:
        return b""


def _read_file_text(path: Path, *, max_bytes: int) -> str:
    read_limit = (
        max(max_bytes, 2_000_000)
        if path.suffix.lower() == ".ipynb"
        else max_bytes
    )
    raw = _read_bytes_prefix(path, read_limit)
    if path.suffix.lower() == ".ipynb":
        return _read_notebook_code(raw)
    # utf-8-sig keeps a leading BOM out of the text: it is not whitespace, so
    # "^import"/"^def" patterns silently missed the whole first line.
    return raw.decode("utf-8-sig", errors="replace")


def _read_notebook_code(raw: bytes) -> str:
    try:
        notebook = json.loads(raw.decode("utf-8-sig", errors="replace"))
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(notebook, dict):
        return ""

    cells: list[str] = []
    for index, cell in enumerate(notebook.get("cells", []), start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        if isinstance(source, str):
            code = source
        elif isinstance(source, list):
            code = "".join(str(line) for line in source)
        else:
            continue
        if code.strip():
            cells.append(f"# [notebook cell {index}]\n{code.rstrip()}")
    return "\n\n".join(cells)


def _limit_text(text: str, *, max_chars: int, language: str = "") -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    if len(lines) <= 1:
        head = max_chars // 2
        tail = max_chars - head
        return text[:head].rstrip() + "\n... [truncated] ...\n" + text[-tail:].lstrip()

    reserved_overhead = min(800, max_chars // 12)
    usable_chars = max(1, max_chars - reserved_overhead)
    head_budget = min(max(500, int(usable_chars * 0.20)), usable_chars // 3)
    tail_budget = min(max(400, int(usable_chars * 0.14)), usable_chars // 4)
    head_end = _line_count_with_budget(lines, head_budget)
    tail_start = len(lines) - _line_count_with_budget(
        list(reversed(lines)),
        tail_budget,
    )
    head_end = max(1, min(head_end, len(lines)))
    tail_start = max(head_end, min(tail_start, len(lines)))

    fixed_cost = (
        _line_range_cost(lines, 0, head_end)
        + _line_range_cost(lines, tail_start, len(lines))
    )
    body_budget = max(0, usable_chars - fixed_cost)
    body_ranges = _structural_ranges(
        lines,
        start=head_end,
        end=tail_start,
        budget=body_budget,
    )
    ranges = _merge_line_ranges(
        [(0, head_end), *body_ranges, (tail_start, len(lines))]
    )
    result = _render_line_ranges(lines, ranges)
    if len(result) > max_chars:
        result = result[: max(0, max_chars - 18)].rstrip()
    return result + "\n... [truncated]"


def _structural_ranges(
    lines: list[str],
    *,
    start: int,
    end: int,
    budget: int,
) -> list[tuple[int, int]]:
    if end <= start or budget <= 0:
        return []

    definition_pattern = re.compile(
        r"^\s*(?:async\s+def|def|class|function|func|fn|pub\s+fn|"
        r"type|struct|enum|interface|trait|impl)\b"
    )
    # Curly-brace function headers carry the return type first
    # (``static __always_inline __u64 page_walk_in_l1(__u64 hva) {``), so the
    # keyword-based pattern above never sees them and excerpt body ranges
    # skip every function of C-family files. The trailing brace plus the
    # control-keyword lookahead keep ``if (...) {``-style statements out.
    c_definition_pattern = re.compile(
        r"^\s*(?!(?:if|for|while|switch|return|else)\b)"
        r"[A-Za-z_][A-Za-z0-9_\s\*]*[A-Za-z_]\w*\s*\([^;{}]*\)\s*\{\s*$"
    )
    control_pattern = re.compile(
        r"^\s*(?:if|elif|else|for|while|switch|match|case|try|except|with)\b"
    )
    action_pattern = re.compile(
        r"\b(?:search|select|sample|score|rank|sort|evaluate|filter|build|"
        r"construct|generate|parse|load|save|train|predict|infer|merge|"
        r"replace|execute|query|cache|split|transform|aggregate|compare)\b",
        re.IGNORECASE,
    )
    keyword_pattern = re.compile(
        r"\b(?:threshold|confidence|temperature|majority|average|mean|default|"
        r"config|model|version|rate|limit|epoch|optimizer|loss|mode|label|"
        r"labels|winner|return)\b",
        re.IGNORECASE,
    )
    critical_pattern = re.compile(
        r"\b(?:threshold|majority|winner|conf|temperature|temp_dict)\b|0\.8",
        re.IGNORECASE,
    )

    definitions: list[tuple[int, int, int, int]] = []
    candidates: list[tuple[int, int, int]] = []
    for index, line in enumerate(lines):
        definition = bool(
            definition_pattern.search(line) or c_definition_pattern.match(line)
        )
        score = 0
        if definition:
            score += 30
        if action_pattern.search(line):
            score += 5
        if control_pattern.search(line):
            score += 4
        if keyword_pattern.search(line):
            score += 3
        if critical_pattern.search(line):
            score += 8
        if re.search(r"\bmerge_labels\b|conf\s*=\s*0\.8|\btemp_dict\b", line):
            score += 15
        if not score:
            continue
        if definition:
            window_start = max(start, index)
            compact_end = min(end, max(index + 6, window_start + 1))
            expanded_end = min(end, index + 32)
            if compact_end <= window_start:
                continue
            definitions.append((score, window_start, compact_end, expanded_end))
        else:
            if index < start or index >= end:
                continue
            window_start = max(start, index - 4)
            window_end = min(end, index + 11)
            candidates.append((score, window_start, window_end))

    selected: list[tuple[int, int]] = []
    used = 0

    def add_range(window_start: int, window_end: int) -> bool:
        nonlocal selected, used
        overlapping = [
            (selected_start, selected_end)
            for selected_start, selected_end in selected
            if window_start < selected_end and window_end > selected_start
        ]
        if not overlapping:
            cost = _line_range_cost(lines, window_start, window_end)
            if used + cost <= budget:
                selected.append((window_start, window_end))
                used += cost
                return True
            return False

        merged_start = min(window_start, *(item[0] for item in overlapping))
        merged_end = max(window_end, *(item[1] for item in overlapping))
        previous_cost = sum(
            _line_range_cost(lines, item_start, item_end)
            for item_start, item_end in overlapping
        )
        merged_cost = _line_range_cost(lines, merged_start, merged_end)
        if used - previous_cost + merged_cost > budget:
            return False
        selected = [
            item for item in selected
            if item not in overlapping
        ]
        selected.append((merged_start, merged_end))
        used += merged_cost - previous_cost
        return True

    # Reserve a compact structural window for every definition before
    # expanding any one function. This avoids dropping later functions from
    # long files simply because earlier functions consume the whole budget.
    for _score, index, compact_end, _expanded_end in sorted(
        definitions,
        key=lambda item: (-item[0], item[1]),
    ):
        add_range(index, compact_end)

    expansions = sorted(
        definitions,
        key=lambda item: (-item[0], item[1]),
    )
    for position, (_score, _index, compact_end, expanded_end) in enumerate(
        expansions,
        start=1,
    ):
        if expanded_end <= compact_end:
            continue
        remaining_definitions = len(expansions) - position + 1
        allowance = max(200, (budget - used) // max(remaining_definitions, 1))
        extension_end = compact_end
        while extension_end < expanded_end:
            next_cost = _line_range_cost(
                lines,
                compact_end,
                extension_end + 1,
            )
            if next_cost > allowance:
                break
            extension_end += 1
        if extension_end > compact_end:
            add_range(compact_end, extension_end)

    for _score, window_start, window_end in sorted(
        candidates,
        key=lambda item: (-item[0], item[1]),
    ):
        add_range(window_start, window_end)

    if used < budget:
        for gap_start, gap_end in _uncovered_ranges(start, end, selected):
            cursor = gap_start
            while cursor < gap_end and used < budget:
                chunk_end = cursor
                while chunk_end < gap_end:
                    cost = _line_range_cost(lines, cursor, chunk_end + 1)
                    if cost > budget - used:
                        break
                    chunk_end += 1
                if chunk_end == cursor:
                    break
                selected.append((cursor, chunk_end))
                used += _line_range_cost(lines, cursor, chunk_end)
                cursor = chunk_end
            if used >= budget:
                break
    return selected


def _uncovered_ranges(
    start: int,
    end: int,
    covered: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cursor = start
    for covered_start, covered_end in sorted(covered):
        if cursor < covered_start:
            ranges.append((cursor, covered_start))
        cursor = max(cursor, covered_end)
    if cursor < end:
        ranges.append((cursor, end))
    return ranges


def _merge_line_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        previous_start, previous_end = merged[-1]
        merged[-1] = (previous_start, max(previous_end, end))
    return merged


def _render_line_ranges(
    lines: list[str],
    ranges: list[tuple[int, int]],
) -> str:
    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        if start > cursor:
            parts.append(f"... [lines {cursor + 1}-{start}] ...")
        parts.extend(lines[start:end])
        cursor = end
    if cursor < len(lines):
        parts.append(f"... [lines {cursor + 1}-{len(lines)}] ...")
    return "\n".join(parts)


def _line_count_with_budget(lines: list[str], budget: int) -> int:
    count = 0
    used = 0
    for line in lines:
        cost = len(line) + 1
        if count and used + cost > budget:
            break
        count += 1
        used += cost
    return count


def _line_range_cost(lines: list[str], start: int, end: int) -> int:
    return sum(len(line) + 1 for line in lines[start:end])


def _extract_definitions(text: str, language: str) -> list[str]:
    patterns = _definition_patterns(language)
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(match.group(1) for match in re.finditer(pattern, text, flags=re.MULTILINE))
    return _unique_limited(matches)


def _extract_callables(text: str, language: str) -> list[RepoCallableInfo]:
    # Only a recognised source language may produce callables. A Markdown,
    # text or grammar file whose fenced example happens to contain
    # ``fn main() {}`` is documentation, not a definition: reading it as one
    # would fabricate a symbol, and -- once call sites exist -- a call edge
    # that claims the project calls it.
    if not language:
        return []
    callables = _extract_language_callables(text, language)
    if language != "Python":
        _attach_leading_documentation(text, language, callables)
        _attach_leading_attributes(text, language, callables)
    return callables


def _extract_language_callables(text: str, language: str) -> list[RepoCallableInfo]:
    if not text.strip():
        return []
    if language == "Python":
        callables = _extract_python_callables(text)
        if callables:
            return callables
    if language == "Go":
        callables = _extract_go_callables(text)
        if callables:
            return callables
    if language == "Rust":
        callables = _extract_rust_callables(text)
        if callables:
            return callables
    if language in {"Java", "Kotlin"}:
        callables = _extract_jvm_callables(text, language)
        if callables:
            return callables
    if language in {"JavaScript", "TypeScript"}:
        callables = _extract_js_callables(text)
        if callables:
            return callables
    if language in C_FAMILY_LANGUAGES:
        # .m is shared between MATLAB and Objective-C; a `function` header is
        # MATLAB-only syntax, so route by content before the C extractor.
        if language == "Objective-C/MATLAB" and _M_FUNCTION_PATTERN.search(text):
            callables = _extract_matlab_callables(text)
            if callables:
                return callables
        callables = _extract_c_callables(text)
        if callables:
            return callables
    return _extract_callables_regex(text, language)


#: Languages whose documentation comments use ``//`` or ``/* ... */``.
C_STYLE_DOC_LANGUAGES = {
    "C", "C/C++", "C++", "C#", "Objective-C/MATLAB", "Objective-C++", "Go",
    "Rust", "Java", "Kotlin", "Scala", "JavaScript", "TypeScript", "Swift",
    "Dart", "PHP",
}
#: Languages whose documentation comments use ``#`` lines.
HASH_DOC_LANGUAGES = {"Ruby", "Shell", "R", "Julia", "Elixir", "Perl"}
#: Attributes and annotations sit between a documentation comment and its
#: declaration (``/// doc`` / ``#[inline]`` / ``pub fn parse``), so the walk
#: upward steps over modifier lines before it reads the comment block.
_DECLARATION_MODIFIER_PATTERN = re.compile(
    r"^\s*(?:#!?\[|@[A-Za-z_$]|\[\[|__attribute__|__declspec)"
)
DOC_COMMENT_MAX_LINES = 40
DOC_COMMENT_MAX_CHARS = 300
_DOC_LICENSE_PATTERN = re.compile(r"copyright|\blicen[cs]e\b", re.IGNORECASE)
#: Commented-out code and generator section markers sit above declarations too
#: (case9's bindings carry "// impl AnyBloxConfigBuilder {" and
#: "// end Schema Decoder" headings). They are not documentation, and their
#: tokens would only add noise to behavior matching.
_DOC_CODE_SHAPE_PATTERN = re.compile(
    r"[{};]"
    r"|^(?:impl|pub|fn|def|class|struct|enum|let|var|const|end|return|if|for|while)\b"
)


def _documentation_language_style(language: str) -> str:
    if language in C_STYLE_DOC_LANGUAGES:
        return "c"
    if language in HASH_DOC_LANGUAGES:
        return "hash"
    return ""


def _documentation_summary(text: str) -> str:
    text = " ".join(text.split())
    if _DOC_LICENSE_PATTERN.search(text) or _DOC_CODE_SHAPE_PATTERN.match(text):
        # A license header documents the file, not the declaration, and a
        # commented-out declaration is not prose; both only add boilerplate
        # terms.
        return ""
    return text[:DOC_COMMENT_MAX_CHARS]


def _attach_leading_documentation(
    text: str,
    language: str,
    callables: list[RepoCallableInfo],
) -> None:
    """Give every non-Python callable the doc comment written above it.

    Python docstrings already reach retrieval as the component summary; the
    other languages had no documentation channel at all (case6's first-party
    C++ is 90% doxygen-documented and all of it arrived as a bare symbol
    name). Line numbers survive the language extractors' comment stripping, so
    the raw text lines still line up with each callable's start line.
    """
    if not _documentation_language_style(language) or not callables:
        return
    lines = text.splitlines()
    for item in callables:
        if item.docstring or item.start_line <= 0:
            continue
        item.docstring = _leading_documentation(lines, item.start_line - 1, language)


def _leading_documentation(
    lines: list[str],
    declaration_index: int,
    language: str,
) -> str:
    style = _documentation_language_style(language)
    if not style or declaration_index <= 0:
        return ""
    index = declaration_index - 1
    while index >= 0 and _DECLARATION_MODIFIER_PATTERN.match(lines[index]):
        index -= 1
    if index < 0:
        return ""
    stripped = lines[index].strip()
    if style == "c":
        if stripped.endswith("*/"):
            return _documentation_block_text(lines, index)
        if not stripped.startswith("//"):
            return ""
    elif not stripped.startswith("#"):
        return ""
    collected: list[str] = []
    limit = max(0, index - DOC_COMMENT_MAX_LINES + 1)
    while index >= limit:
        current = lines[index].strip()
        if style == "c" and current.startswith("//"):
            collected.append(current[2:].lstrip("/!").strip())
        elif style == "hash" and current.startswith("#"):
            collected.append(current[1:].strip())
        else:
            break
        index -= 1
    return _documentation_summary(" ".join(reversed(collected)))


def _documentation_block_text(lines: list[str], end_index: int) -> str:
    """Read a ``/** ... */`` block whose closing line sits at ``end_index``."""
    limit = max(0, end_index - DOC_COMMENT_MAX_LINES)
    start = end_index
    while start >= limit:
        head = lines[start].lstrip()
        if head.startswith("/**") or head.startswith("/*!"):
            parts = []
            for value in lines[start:end_index + 1]:
                value = re.sub(r"^\s*/\*+!?", "", value)
                value = re.sub(r"\*+/\s*$", "", value)
                value = re.sub(r"^\s*\*+", "", value)
                parts.append(value.strip())
            return _documentation_summary(" ".join(parts))
        start -= 1
    return ""


#: Attribute and annotation lines by family. Rust answers capabilities through
#: ``#[...]`` (case9: 95 of 114 source files carry them), the JVM through
#: ``@Annotation``, JavaScript through decorators, and the C family through
#: ``[[...]]``/``__attribute__``. Like a Python route decorator, they name a
#: capability where the symbol does not, so ranking matches against them.
_ATTRIBUTE_PATTERNS: dict[str, re.Pattern[str]] = {
    "hash-bracket": re.compile(r"^\s*#!?\[[^\]]*\]\s*$"),
    "annotation": re.compile(r"^\s*@[A-Za-z_$][\w$.]*(?:\(.*\))?\s*$"),
    "cxx": re.compile(
        r"^\s*(?:\[\[.*\]\]|__attribute__\s*\(\(.*\)\)|__declspec\s*\(.*\))\s*$"
    ),
    "csharp": re.compile(r"^\s*\[[A-Za-z_]\w*(?:\(.*\))?\]\s*$"),
}
ATTRIBUTE_FAMILIES: dict[str, tuple[str, ...]] = {
    "Rust": ("hash-bracket",),
    "JavaScript": ("annotation",), "TypeScript": ("annotation",),
    "Java": ("annotation",), "Kotlin": ("annotation",), "Scala": ("annotation",),
    "Swift": ("annotation",), "Dart": ("annotation",),
    "PHP": ("hash-bracket", "annotation"),
    "C#": ("csharp",),
    "C": ("cxx",), "C/C++": ("cxx",), "C++": ("cxx",),
    "Objective-C/MATLAB": ("cxx",), "Objective-C++": ("cxx",),
}
ATTRIBUTE_MAX_ITEMS = 6
ATTRIBUTE_MAX_CHARS = 200
_INLINE_ANNOTATION_PATTERN = re.compile(
    r"^\s*((?:@[A-Za-z_$][\w$.]*(?:\([^()]*\))?[ \t]*)+)"
)


def _leading_attribute_texts(
    lines: list[str],
    declaration_index: int,
    language: str,
) -> list[str]:
    families = ATTRIBUTE_FAMILIES.get(language)
    if not families or declaration_index <= 0:
        return []
    patterns = [_ATTRIBUTE_PATTERNS[family] for family in families]
    texts: list[str] = []
    index = declaration_index - 1
    while index >= 0 and len(texts) < ATTRIBUTE_MAX_ITEMS:
        line = lines[index].strip()
        if not any(pattern.match(line) for pattern in patterns):
            break
        texts.append(line[:ATTRIBUTE_MAX_CHARS])
        index -= 1
    texts.reverse()
    return texts


def _inline_annotations(line: str) -> list[str]:
    """Annotations written on the declaration line (``@GetMapping("/x") fun``)."""
    match = _INLINE_ANNOTATION_PATTERN.match(line)
    if not match:
        return []
    return [
        text[:ATTRIBUTE_MAX_CHARS]
        for text in re.findall(r"@[A-Za-z_$][\w$.]*(?:\([^()]*\))?", match.group(1))
    ]


def _attach_leading_attributes(
    text: str,
    language: str,
    callables: list[RepoCallableInfo],
) -> None:
    if language not in ATTRIBUTE_FAMILIES or not callables:
        return
    lines = text.splitlines()
    for item in callables:
        if item.decorators or item.start_line <= 0:
            continue
        texts = _leading_attribute_texts(lines, item.start_line - 1, language)
        if not texts and item.start_line <= len(lines):
            texts = _inline_annotations(lines[item.start_line - 1])
            if not texts and language == 'C#' and _ATTRIBUTE_PATTERNS['csharp'].match(lines[item.start_line - 1].strip()):
                texts = [lines[item.start_line - 1].strip()[:ATTRIBUTE_MAX_CHARS]]
        item.decorators = texts


def _parse_python(text: str) -> ast.Module | None:
    """Parse scanned source, ignoring the scanned repo's own SyntaxWarnings.

    Third-party code often contains latent issues such as invalid escape
    sequences (case3's ``"\\.js$"`` regex strings); they still parse fine and
    are not this module's concern, so emitting them once per parse call is
    pure console noise.
    """
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            return ast.parse(text)
    except (SyntaxError, ValueError):
        return None


def _extract_python_callables(
    text: str,
    *,
    kind: str = "function",
    cell_index: int = 0,
) -> list[RepoCallableInfo]:
    tree = _parse_python(text)
    if tree is None:
        return []

    callables: list[RepoCallableInfo] = []

    names: dict[int, str] = {}

    def visit_body(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified_name = (
                    f"{prefix}.{node.name}" if prefix else node.name
                )
                names[id(node)] = qualified_name
                inputs = _python_argument_names(node.args)
                docstring = ast.get_docstring(node, clean=True) or ""
                callables.append(RepoCallableInfo(
                    qualified_name=qualified_name,
                    # Route/authorization declarations are part of the source
                    # entry, not just lexical metadata. Include multiline and
                    # stacked decorators in the reviewable source window.
                    start_line=min([
                        int(node.lineno),
                        *(int(dec.lineno) for dec in node.decorator_list),
                    ]),
                    end_line=int(getattr(node, "end_lineno", 0) or 0),
                    inputs=inputs,
                    docstring=" ".join(docstring.split())[:300],
                    decorators=_python_decorator_texts(node),
                    is_async=isinstance(node, ast.AsyncFunctionDef),
                    kind=kind,
                    cell_index=cell_index,
                    control_flow=_python_control_flow(node),
                    parameters=_python_callable_parameters(node),
                    assertions=_python_assertions(node),
                    scanner_detail_mode="python_ast",
                ))
                visit_body(node.body, qualified_name)
            elif isinstance(node, ast.ClassDef):
                qualified_name = (
                    f"{prefix}.{node.name}" if prefix else node.name
                )
                visit_body(node.body, qualified_name)
            else:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.stmt):
                        visit_body([child], prefix)
                    elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                        visit_body(child.body, prefix)

    visit_body(tree.body)
    definitions = {
        (names[id(node)], int(node.end_lineno),
         min([int(node.lineno), *(int(dec.lineno) for dec in node.decorator_list)])): node
        for node in ast.walk(tree) if id(node) in names
    }
    framework_context = _python_framework_context(tree)
    for item in callables:
        item.call_sites = _python_execution_sites(
            definitions[(item.qualified_name, item.end_line, item.start_line)], names,
            framework_context)
        item.calls = list(dict.fromkeys(site["callee"] for site in item.call_sites))
    if kind == "function":
        sites = _python_execution_sites(tree, names, framework_context)
        callables.append(RepoCallableInfo(
            qualified_name="", start_line=1, end_line=len(text.splitlines()),
            kind="module", calls=list(dict.fromkeys(site["callee"] for site in sites)),
            call_sites=sites, scanner_detail_mode="python_ast",
        ))
    return callables


def _python_framework_context(node: ast.AST, inherited=None) -> tuple[dict[str, str], dict[str, str]]:
    """Recognize stable framework bindings without borrowing nested scopes.

    This scope summary is deliberately conservative when a name is rebound:
    its final value cannot establish the origin of an earlier decorator.
    """
    imported, receivers = (dict(inherited[0]), dict(inherited[1])) if inherited else ({}, {})
    writes: dict[str, int] = {}
    unstable: set[str] = set()
    roots = {"flask", "fastapi", "click", "starlette", "quart", "sanic", "bottle", "aiohttp"}
    constructors = {"flask.Flask", "flask.Blueprint", "fastapi.FastAPI", "fastapi.APIRouter",
                    "quart.Quart", "quart.Blueprint", "sanic.Sanic", "bottle.Bottle",
                    "starlette.applications.Starlette", "aiohttp.web.RouteTableDef"}

    class Visitor(ast.NodeVisitor):
        def replace_binding(self, name):
            writes[name] = writes.get(name, 0) + 1
            if writes[name] > 1:
                unstable.add(name)
            imported.pop(name, None)
            receivers.pop(name, None)

        def visit_FunctionDef(self, value):
            if value is node:
                for name in _python_argument_names(value.args):
                    self.replace_binding(name)
                for statement in value.body:
                    self.visit(statement)
            else:
                self.replace_binding(value.name)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, value):
            self.replace_binding(value.name)
            return

        def visit_Lambda(self, value):
            return

        def visit_Import(self, value):
            for alias in value.names:
                name = alias.asname or alias.name.split(".", 1)[0]
                self.replace_binding(name)
                if alias.name.split(".", 1)[0] in roots and name not in unstable:
                    imported[name] = (
                        alias.name if alias.asname else alias.name.split(".", 1)[0])

        def visit_ImportFrom(self, value):
            for alias in value.names:
                name = alias.asname or alias.name
                self.replace_binding(name)
                if (not value.level and (value.module or "").split(".", 1)[0] in roots
                        and name not in unstable):
                    imported[name] = f"{value.module}.{alias.name}"

        def visit_Assign(self, value):
            self.bind(value.targets, value.value)

        def visit_AnnAssign(self, value):
            self.bind([value.target], value.value)

        def bind(self, targets, value):
            callee = _python_callable_name(value.func) if isinstance(value, ast.Call) else ""
            head, _, tail = callee.partition(".")
            origin = imported.get(head, "") + ("." + tail if tail else "")
            for target in targets:
                bindings = ([target] if isinstance(target, (ast.Name, ast.Attribute)) else
                            [item for item in ast.walk(target) if isinstance(item, ast.Name)])
                for binding in bindings:
                    name = _python_callable_name(binding)
                    if not name:
                        continue
                    # Overwriting an imported module's constructor also loses
                    # the provenance needed to recognize later instances.
                    if isinstance(binding, ast.Attribute):
                        imported.pop(name.split(".", 1)[0], None)
                    self.replace_binding(name)
                    if isinstance(target, ast.Name) and origin in constructors and name not in unstable:
                        receivers[name] = origin

    Visitor().visit(node)
    return imported, receivers


def _python_execution_sites(node: ast.AST, names: dict[int, str], framework_context=None) -> list[dict[str, Any]]:
    """Calls evaluated in this scope; defining a function does not run its body."""
    sites: list[dict[str, Any]] = []
    imported, receivers = _python_framework_context(node, framework_context)

    def known_decorator(callee: str) -> bool:
        receiver, _, method = callee.rpartition(".")
        if receiver in receivers and method in {
            "route", "get", "post", "put", "patch", "delete", "head", "options", "websocket",
        }:
            return True
        head, _, tail = callee.partition(".")
        origin = imported.get(head, "") + ("." + tail if tail else "")
        return origin in {"click.command", "click.group", "bottle.route", "bottle.get", "bottle.post"}

    def registration(target: ast.AST, line: int, callee: str) -> None:
        symbol = _python_callable_name(target)
        if symbol:
            sites.append({"callee": symbol, "line": line, "kind": "registration",
                          "registration_callee": callee})

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, value: ast.FunctionDef) -> None:
            if value is node:
                for statement in value.body:
                    self.visit(statement)
                return
            for expression in [*value.decorator_list, *value.args.defaults,
                               *(item for item in value.args.kw_defaults if item is not None)]:
                self.visit(expression)
            for decorator in value.decorator_list:
                callee = _python_callable_name(decorator.func if isinstance(decorator, ast.Call) else decorator)
                if callee.rsplit(".", 1)[-1] in {
                        "route", "get", "post", "put", "patch", "delete", "head",
                        "options", "websocket", "command",
                        "group",
                    } or known_decorator(callee):
                    sites.append({"callee": names.get(id(value), value.name),
                                  "line": int(decorator.lineno),
                                  "kind": "registration" if known_decorator(callee) else "unresolved_registration",
                                  "registration_callee": callee})

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, value: ast.Lambda) -> None:
            # Creating a lambda also evaluates defaults, but not its expression.
            for expression in [*value.args.defaults,
                               *(item for item in value.args.kw_defaults if item is not None)]:
                self.visit(expression)

        def visit_ClassDef(self, value: ast.ClassDef) -> None:
            for expression in [*value.decorator_list, *value.bases,
                               *(item.value for item in value.keywords)]:
                self.visit(expression)
            for statement in value.body:
                self.visit(statement)

        def visit_Import(self, value: ast.Import) -> None:
            sites.append({"callee": "import", "line": int(value.lineno),
                          "kind": "module_import", "runtime_loader": "import_static",
                          "literal_runtime_modules": [alias.name for alias in value.names]})

        def visit_ImportFrom(self, value: ast.ImportFrom) -> None:
            module = "." * value.level + (value.module or "")
            if module:
                # `from . import helper` loads the explicitly named sibling.
                modules = ([module + alias.name for alias in value.names if alias.name != "*"]
                           if not value.module and value.level else [module])
                sites.append({"callee": "import", "line": int(value.lineno),
                              "kind": "module_import", "runtime_loader": "import_static",
                              "literal_runtime_modules": modules})

        def visit_Call(self, value: ast.Call) -> None:
            callee = _python_callable_name(value.func)
            if callee:
                site: dict[str, Any] = {"callee": callee[:160], "line": int(value.lineno)}
                if len(sites) < 64:
                    site["positional_arguments"] = [_ast_expression(item)[:120] for item in value.args[:8]]
                    site["keyword_arguments"] = {
                        str(item.arg): _ast_expression(item.value)[:120]
                        for item in value.keywords[:12] if item.arg
                    }
                sites.append(site)
                method = callee.rsplit(".", 1)[-1]
                callbacks: list[ast.AST] = []
                if method in {"path", "re_path", "add_route", "add_api_route"} and len(value.args) > 1:
                    callbacks.append(value.args[1])
                if method in {"set_defaults", "add_url_rule", "add_route", "add_api_route"}:
                    callbacks.extend(item.value for item in value.keywords
                                     if item.arg in {"func", "endpoint", "view_func"})
                for target in callbacks:
                    registration(target, int(value.lineno), callee)
            self.generic_visit(value)

    Visitor().visit(node)
    return sorted(sites, key=lambda site: (site["line"], site.get("kind", ""), site["callee"]))


def _extract_notebook_callables(path: Path, *, raw: bytes | None = None) -> list[RepoCallableInfo]:
    try:
        raw = _read_bytes_prefix(path, 2_000_000) if raw is None else raw
        notebook = json.loads(raw.decode("utf-8-sig", errors="replace"))
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(notebook, dict):
        return []

    callables: list[RepoCallableInfo] = []
    for cell_index, cell in enumerate(notebook.get("cells", []), start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        if isinstance(source, str):
            code = source
        elif isinstance(source, list):
            code = "".join(str(line) for line in source)
        else:
            continue
        if not code.strip():
            continue

        callables.extend(
            _extract_python_callables(
                code,
                kind="notebook_function",
                cell_index=cell_index,
            )
        )
        cell_callable = _notebook_cell_callable(code, cell_index)
        if cell_callable is not None:
            callables.append(cell_callable)
    return callables


def _notebook_cell_callable(
    code: str,
    cell_index: int,
) -> RepoCallableInfo | None:
    tree = _parse_python(code)
    if tree is None:
        statement_lines = [
            index + 1
            for index, line in enumerate(code.splitlines())
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not statement_lines:
            return None
        return RepoCallableInfo(
            qualified_name=f"cell_{cell_index}",
            start_line=statement_lines[0],
            end_line=statement_lines[-1],
            docstring=_notebook_cell_summary(code, [], cell_index),
            kind="notebook_cell",
            cell_index=cell_index,
        )

    executable = [
        node
        for node in tree.body
        if not isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        )
    ]
    if not executable:
        return None
    start_line = min(int(getattr(node, "lineno", 1) or 1) for node in executable)
    end_line = max(
        int(getattr(node, "end_lineno", getattr(node, "lineno", 1)) or 1)
        for node in executable
    )
    synthetic = ast.Module(body=executable, type_ignores=[])
    return RepoCallableInfo(
        qualified_name=f"cell_{cell_index}",
        start_line=start_line,
        end_line=end_line,
        calls=_python_call_names(synthetic),
        docstring=_notebook_cell_summary(code, executable, cell_index),
        kind="notebook_cell",
        cell_index=cell_index,
    )


def _notebook_cell_summary(
    code: str,
    executable: list[ast.stmt],
    cell_index: int,
) -> str:
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            summary = stripped.lstrip("#").strip()
            if summary:
                return summary[:300]
    if not executable:
        return f"notebook cell {cell_index}"
    first = executable[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Call):
        name = _python_callable_name(first.value.func)
        if name:
            return f"call {name}"
    if isinstance(first, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets: list[str] = []
        if isinstance(first, ast.Assign):
            targets = [_python_target_name(target) for target in first.targets]
        elif isinstance(first, (ast.AnnAssign, ast.AugAssign)):
            targets = [_python_target_name(first.target)]
        targets = [target for target in targets if target]
        if targets:
            return f"assign {', '.join(targets)}"
    return f"execute notebook cell {cell_index}"


def _python_target_name(value: ast.AST) -> str:
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Attribute):
        return value.attr
    if isinstance(value, (ast.Tuple, ast.List)):
        return ", ".join(
            name
            for item in value.elts
            if (name := _python_target_name(item))
        )
    return ""


def _python_default_parameters(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[dict[str, str]]:
    positional = [*node.args.posonlyargs, *node.args.args]
    defaults = list(node.args.defaults)
    paired = list(zip(positional[-len(defaults):], defaults)) if defaults else []
    paired.extend(zip(node.args.kwonlyargs, node.args.kw_defaults))
    parameters: list[dict[str, str]] = []
    for argument, default in paired:
        if argument.arg in {"self", "cls"} or default is None:
            continue
        parameters.append({
            "name": argument.arg,
            "value": _ast_value(default),
            "type": _ast_annotation(argument.annotation),
            "scope": "operation",
            "source": "default",
        })
    return parameters[:40]


def _python_callable_parameters(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[dict[str, str]]:
    parameters = _python_default_parameters(node)
    parameters.extend(_python_local_constant_parameters(node))
    return parameters[:40]


def _python_local_constant_parameters(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[dict[str, str]]:
    """Capture constant assignments written inside a callable's body.

    Executable configuration often lives below module scope: case3's merge
    confidence threshold (``conf = 0.8``) and its temperature grid
    (``temp_dict = {...}``) are assigned inside function bodies, so the
    module-level parameter scan never sees them and the parameter-agreement
    channel loses the evidence. Only literal values are kept - a call
    expression is a computation, not a configuration value - and nested
    function/class definitions are skipped because they get their own
    callable entry. The limit keeps one chatty function from flooding the
    parameter hints.
    """
    signature_names = {
        argument.arg
        for argument in [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ]
    }
    parameters: list[dict[str, str]] = []
    seen: set[str] = set()

    def visit(statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(
                statement,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                continue
            target = None
            if isinstance(statement, ast.Assign) and statement.targets:
                target = statement.targets[0]
            elif isinstance(statement, ast.AnnAssign):
                target = statement.target
            if isinstance(target, ast.Name):
                name = target.id
                value = ""
                if name not in signature_names and name not in seen:
                    value = _python_literal_value(statement.value)
                if value:
                    seen.add(name)
                    parameters.append({
                        "name": name,
                        "value": value,
                        "type": (
                            _ast_annotation(statement.annotation)
                            if isinstance(statement, ast.AnnAssign)
                            else ""
                        ),
                        "scope": "operation",
                        "source": "default",
                    })
                    if len(parameters) >= 12:
                        return
            for field in ("body", "orelse", "finalbody"):
                child = getattr(statement, field, None)
                if isinstance(child, list):
                    visit(child)
            handlers = getattr(statement, "handlers", None)
            if isinstance(handlers, list):
                for handler in handlers:
                    visit(handler.body)

    visit(node.body)
    return parameters


def _python_literal_value(value: ast.AST | None) -> str:
    if value is None:
        return ""
    try:
        text = repr(ast.literal_eval(value))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return ""
    if text in {"{}", "[]", "()", "set()", "None"}:
        return ""
    return text[:160]


def _python_control_flow(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, value: ast.FunctionDef) -> None:
            if value is node:
                for statement in value.body:
                    self.visit(statement)

        def visit_AsyncFunctionDef(self, value: ast.AsyncFunctionDef) -> None:
            if value is node:
                for statement in value.body:
                    self.visit(statement)

        def visit_ClassDef(self, value: ast.ClassDef) -> None:
            return

        def visit_If(self, value: ast.If) -> None:
            self._append(
                "if",
                _ast_expression(value.test),
                value.body,
                int(value.lineno),
                int(value.end_lineno or value.lineno),
            )
            for statement in value.body:
                self.visit(statement)
            for statement in value.orelse:
                self.visit(statement)

        def visit_For(self, value: ast.For) -> None:
            condition = (
                f"for {_ast_expression(value.target)} in "
                f"{_ast_expression(value.iter)}"
            )
            self._append(
                "for",
                condition,
                value.body,
                int(value.lineno),
                int(value.end_lineno or value.lineno),
            )
            for statement in value.body:
                self.visit(statement)

        def visit_AsyncFor(self, value: ast.AsyncFor) -> None:
            condition = (
                f"for {_ast_expression(value.target)} in "
                f"{_ast_expression(value.iter)}"
            )
            self._append(
                "for",
                condition,
                value.body,
                int(value.lineno),
                int(value.end_lineno or value.lineno),
            )
            for statement in value.body:
                self.visit(statement)

        def visit_While(self, value: ast.While) -> None:
            self._append(
                "while",
                _ast_expression(value.test),
                value.body,
                int(value.lineno),
                int(value.end_lineno or value.lineno),
            )
            for statement in value.body:
                self.visit(statement)

        def _append(
            self,
            kind: str,
            condition: str,
            body: list[ast.stmt],
            line_start: int,
            line_end: int,
        ) -> None:
            if len(controls) >= 40:
                return
            calls: list[str] = []
            for statement in body:
                calls.extend(_python_call_names(statement))
            controls.append({
                "kind": kind,
                "condition": condition[:240],
                "calls": _unique_limited(calls),
                "line_start": line_start,
                "line_end": line_end,
            })

    Visitor().visit(node)
    return controls


def _extract_parameters(text: str, language: str) -> list[dict[str, str]]:
    if language in C_FAMILY_LANGUAGES or language in {
        "Rust", "JavaScript", "TypeScript",
    }:
        return _extract_c_scope_parameters(text) if text.strip() else []
    if language != "Python" or not text.strip():
        return []
    tree = _parse_python(text)
    if tree is None:
        return []
    parameters: list[dict[str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
            )
            value = node.value
            for target in targets:
                name = _python_target_name(target)
                if not name or value is None:
                    continue
                parameters.append({
                    "name": name,
                    "value": _ast_value(value),
                    "type": (
                        _ast_annotation(node.annotation)
                        if isinstance(node, ast.AnnAssign)
                        else ""
                    ),
                    "scope": "module",
                    "source": "default",
                    "line": str(node.lineno),
                })
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            parameters.extend(_argparse_parameters(node))
            parameters.extend(_constructor_keyword_parameters(node))
    return parameters[:40]


def _constructor_keyword_parameters(call: ast.Call) -> list[dict[str, str]]:
    """Literal keyword arguments of a settings-constructor call.

    Executable configuration also lives in call arguments, where no assignment
    names it: ``TrainingArguments(warmup_steps=500, lr_scheduler_type='cosine')``
    sets the warm-up schedule of both decoders, and a scan that reads only
    assignments and signature defaults reports neither, after which the report
    reads the silence as the code not having them. A capitalized callee is a
    settings object being constructed (``Dataset(max_len=4096)``), so its
    literal arguments are declared values; lowercase library calls
    (``np.unique(return_counts=True)``) configure a call's mechanics and are not
    quantities of the method.
    """
    if not _constructor_callee(call.func):
        return []
    parameters: list[dict[str, str]] = []
    for keyword in call.keywords:
        if not keyword.arg:
            continue  # **kwargs splat: the names are elsewhere
        value = _python_literal_value(keyword.value)
        if not value:
            continue
        parameters.append({
            "name": keyword.arg,
            "value": value,
            "type": "",
            "scope": "module",
            "source": "call",
            # The argument's own line: a settings call lists one per line, and
            # the call's first line would point every value at the same place.
            "line": str(getattr(keyword, "lineno", call.lineno) or call.lineno),
        })
    return parameters


def _constructor_callee(node: ast.AST) -> bool:
    """Whether a call constructs a settings object: a capitalized name."""
    if isinstance(node, ast.Name):
        return node.id[:1].isupper()
    if isinstance(node, ast.Attribute):
        return node.attr[:1].isupper()
    return False


def _argparse_parameters(call: ast.Call) -> list[dict[str, str]]:
    function = _python_callable_name(call.func)
    if not function.endswith("add_argument") or not call.args:
        return []
    argument_name = _ast_value(call.args[0])
    name = argument_name.strip("'\"").lstrip("-")
    if not name:
        return []
    default_node = next(
        (keyword.value for keyword in call.keywords if keyword.arg == "default"),
        None,
    )
    type_node = next(
        (keyword.value for keyword in call.keywords if keyword.arg == "type"),
        None,
    )
    return [{
        "name": name,
        "value": _ast_value(default_node),
        "type": _ast_expression(type_node),
        "scope": "module",
        "source": "default",
        "line": str(call.lineno),
    }]


def _ast_annotation(value: ast.AST | None) -> str:
    return _ast_expression(value)


def _ast_value(value: ast.AST | None) -> str:
    if value is None:
        return ""
    try:
        return repr(ast.literal_eval(value))
    except (ValueError, TypeError):
        return _ast_expression(value)


def _ast_expression(value: ast.AST | None) -> str:
    if value is None:
        return ""
    try:
        return ast.unparse(value)
    except (AttributeError, ValueError):
        return ""


def _python_argument_names(arguments: ast.arguments) -> list[str]:
    names = [
        argument.arg
        for argument in [
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        ]
        if argument.arg not in {"self", "cls"}
    ]
    if arguments.vararg is not None:
        names.append(f"*{arguments.vararg.arg}")
    if arguments.kwarg is not None:
        names.append(f"**{arguments.kwarg.arg}")
    return names


def _python_call_names(node: ast.AST) -> list[str]:
    calls: list[str] = []
    seen: set[str] = set()

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, value: ast.FunctionDef) -> None:
            if value is node:
                self.generic_visit(value)

        def visit_AsyncFunctionDef(self, value: ast.AsyncFunctionDef) -> None:
            if value is node:
                self.generic_visit(value)

        def visit_ClassDef(self, value: ast.ClassDef) -> None:
            return

        def visit_Call(self, value: ast.Call) -> None:
            name = _python_callable_name(value.func)
            if name and name not in seen:
                seen.add(name)
                calls.append(name)
            self.generic_visit(value)

    Visitor().visit(node)
    return calls[:80]


def _python_call_sites(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[dict[str, Any]]:
    """Keep all call locations; bound rich argument summaries separately.

    Late execution branches still need static edges after the argument-summary
    budget is exhausted. The containing source file is already scan-bounded.
    """
    sites = []
    for call in sorted(
        _own_nodes(node, ast.Call), key=lambda item: (int(item.lineno), int(item.col_offset))
    ):
        callee = _python_callable_name(call.func)
        if not callee:
            continue
        if len(sites) >= 64:
            sites.append({"callee": callee[:160], "line": int(call.lineno)})
            continue
        positional = [_ast_expression(item)[:120] for item in call.args[:8]]
        keywords = {
            str(item.arg): _ast_expression(item.value)[:120]
            for item in call.keywords[:12]
            if item.arg
        }
        if len(positional) + len(keywords) > 0:
            sites.append({
                "callee": callee[:160],
                "line": int(call.lineno),
                "positional_arguments": positional,
                "keyword_arguments": keywords,
            })
        else:
            sites.append({"callee": callee[:160], "line": int(call.lineno)})
    return sites


def _python_assertions(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[dict[str, Any]]:
    """Record assertion expressions in a function, excluding nested functions."""
    assertions: list[dict[str, Any]] = []
    for item in _own_nodes(node, ast.Assert):
        assertions.append({
            "kind": "assert",
            "line": int(item.lineno),
            "expression": _ast_expression(item.test)[:240],
        })
    for call in _own_nodes(node, ast.Call):
        callee = _python_callable_name(call.func)
        method = callee.rsplit(".", 1)[-1].casefold()
        if not method.startswith("assert"):
            continue
        assertions.append({
            "kind": method,
            "line": int(call.lineno),
            "expression": _ast_expression(call)[:240],
        })
    assertions.sort(key=lambda item: (item["line"], item["kind"]))
    return assertions[:24]


def _attach_test_references(files: list[RepoFileInfo]) -> None:
    """Link test call sites to uniquely named scanned functions when possible.

    Name-only links are explicitly marked ambiguous if the repository defines
    more than one target with that name; a test reference is supporting context,
    never proof that the referenced implementation is the only one exercised.
    """
    targets_by_name: dict[str, list[tuple[RepoFileInfo, RepoCallableInfo]]] = {}
    for file_info in files:
        if _is_test_path(file_info.path):
            continue
        for callable_info in file_info.callables:
            simple = callable_info.qualified_name.rsplit(".", 1)[-1].casefold()
            if simple:
                targets_by_name.setdefault(simple, []).append((file_info, callable_info))

    for test_file in files:
        if not _is_test_path(test_file.path):
            continue
        for test_callable in test_file.callables:
            test_calls = test_callable.call_sites or [
                {"callee": call_name}
                for call_name in test_callable.calls
            ]
            for call_site in test_calls:
                called_name = str(call_site.get("callee") or "").rsplit(".", 1)[-1].casefold()
                targets = targets_by_name.get(called_name, [])
                if not targets:
                    continue
                target_symbol_ids = sorted({target.symbol_id for _, target in targets if target.symbol_id})
                reference = {
                    "test_path": test_file.path,
                    "test_function": test_callable.qualified_name,
                    "test_symbol_id": test_callable.symbol_id,
                    "test_locator": (
                        f"{test_file.path}:{test_callable.start_line}-{test_callable.end_line}"
                    ),
                    "call_site": dict(call_site),
                    "assertions": list(test_callable.assertions[:6]),
                    "target_symbol_ids": target_symbol_ids,
                    "match_status": (
                        "ambiguous_name" if len(target_symbol_ids) != 1
                        else "unique_name" if "line" in call_site
                        else "name_only"
                    ),
                }
                for _, target in targets:
                    if len(target.test_references) < 12:
                        target.test_references.append(reference)


def _is_test_path(path: str) -> bool:
    """Use the same role boundary as indexing, retrieval and graph review."""
    return is_test_path(path)


def _python_decorator_texts(node: ast.AST) -> list[str]:
    """Decorator expressions as written, bounded and deduplicated."""
    texts: list[str] = []
    for decorator in getattr(node, "decorator_list", []) or []:
        text = " ".join(_ast_expression(decorator).split())[:200]
        if text and text not in texts:
            texts.append(text)
    return texts[:6]


def _python_callable_name(value: ast.AST) -> str:
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Attribute):
        parts = [value.attr]
        current = value.value
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))
    return ""


# The return type and the function name must be separated by whitespace,
# '*', '&', or '::': a call statement like "parallel_for(nPoints, [&](...) {"
# has no such separator between its first identifier and the callee, so
# requiring one keeps lambda-opening call lines from being read as headers.
# The name group admits Class::method chains so qualified constructors
# ("Geometry::Geometry(...) {") resolve to their final name segment.
_C_FUNCTION_PATTERN = re.compile(
    r"^[ \t]*(?!(?:if|for|while|switch|return|else|do)\b)"
    r"([A-Za-z_][\w:*&<>,\[\] \t]*?)[ \t*&:]+"
    r"([A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)*)\s*\(([^;]*?)\)\s*"
    r"(?:(?:const|override|final|noexcept(?:\([^)]*\))?)\s*)*\{",
    re.MULTILINE,
)
_C_CONTROL_NAMES = {
    "if", "for", "while", "switch", "return", "else", "do",
    "sizeof", "defined", "asm", "volatile", "goto",
}
# Whole-text masking handles multiline raw/triple strings while retaining their
# newline and character positions for declaration and call-site locations.
# The char-literal arm holds exactly one character (or escape): a greedy
# `'...'` would pair a Rust lifetime's apostrophe (<'a>, &'a str) with the
# next apostrophe on the line and swallow real code between them.
_C_NOISE_PATTERN = re.compile(
    r'R"(?P<c_raw_delimiter>[^\s()\\]{0,16})\([\s\S]*?\)(?P=c_raw_delimiter)"'
    r'|r(?P<rust_raw_hashes>#{0,16})"[\s\S]*?"(?P=rust_raw_hashes)'
    r'|"""[\s\S]*?"""'
    r'|"(?:\\[\s\S]|[^"\\])*"'     # strings, including continued lines
    r"|'(?:\\.|[^'\\\n])'"     # char literals (single character)
    r"|//[^\n]*"               # line comments
)
#: Comment and literal noise for the ``#``-comment family (Ruby, PHP, Lua, R,
#: Julia, Elixir, Shell, ...). Interpolation inside a double-quoted string is
#: literal text for call-edge purposes, so the whole literal is noise.
_HASH_NOISE_PATTERN = re.compile(
    r'"(?:\\.|[^"\\\n])*"'     # double-quoted strings
    r"|'(?:\\.|[^'\\\n])*'"    # single-quoted strings
    r"|#[^\n]*"                # line comments
)
def _mask_scan_noise(text: str, noise: re.Pattern) -> str:
    """Keep offsets and line numbers while hiding literals and comments."""
    masked = noise.sub(lambda match: "".join(
        "\n" if char == "\n" else " " for char in match.group()), text)
    return _strip_block_comments(masked)


def _strip_block_comments(text: str) -> str:
    """Blank ``/* ... */`` spans while preserving every newline.

    The line-based noise pattern cannot span lines, so a block comment used
    to stay in the text: a ``}`` inside one cut a function short, a stray
    ``{`` kept the brace depth from closing (all later ranges fell back to
    "next header - 1"), and commented-out definitions were extracted as real
    callables while headers with an inline comment (``pcplxflip/* <x> */(``)
    never matched. Newlines survive so line numbers stay aligned; quoted
    spans are copied verbatim so ``"/*"`` in a string is not a comment.
    """
    if "/*" not in text:
        return text
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in "\"'`":
            out.append(char)
            index += 1
            while index < length:
                current = text[index]
                if current == "\\" and index + 1 < length:
                    out.append(current)
                    out.append(text[index + 1])
                    index += 2
                    continue
                out.append(current)
                index += 1
                if current == char:
                    break
            continue
        if text.startswith("//", index):
            while index < length and text[index] != "\n":
                out.append(" ")
                index += 1
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            end = length if end < 0 else end + 2
            for value in text[index:end]:
                out.append("\n" if value == "\n" else " ")
            index = end
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _call_sites_in_body(
    lines: list[str],
    start_index: int,
    end_index: int,
    *,
    noise: re.Pattern,
    excluded_calls: set[str],
    own_name: str = "",
    limit: int | None = None,
    qualified_calls: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Line-numbered call expressions inside one callable body.

    A static call relation needs the line the call sits on, not only the
    callee name: ``_extend_static_call_candidates`` builds an edge per
    recorded site and gives up on a callable whose sites are missing. The
    C-family and regex extractors used to collect names alone, which left
    every C, C++, C#, Objective-C, Swift, Fortran, Ruby, PHP and Lua file
    without a single call edge. Comments and literals are stripped with the
    language's own noise pattern first, so a call inside a comment or a string
    never becomes an edge.
    """
    calls: list[str] = []
    sites: list[dict[str, Any]] = []
    skipped_declaration = False
    cleaned_lines = _mask_scan_noise("\n".join(lines), noise).splitlines()
    for offset, source_line in enumerate(
        cleaned_lines[start_index:end_index + 1], start=start_index + 1,
    ):
        pattern = (r"\b([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*\("
                   if qualified_calls else r"\b([A-Za-z_$][\w$]*)\s*\(")
        for match in re.finditer(pattern, source_line):
            callee = match.group(1)
            qualified = match.start() > 0 and source_line[match.start() - 1] == "."
            if callee in excluded_calls and not qualified:
                continue
            if (callee == own_name and offset == start_index + 1 and not skipped_declaration
                    and "=>" not in source_line[:match.start()]):
                skipped_declaration = True
                continue
            calls.append(callee)
            sites.append({"callee": callee, "line": offset})
            if limit is not None and len(sites) >= limit:
                return _unique_limited(calls), sites
    return _unique_limited(calls), sites


def _extract_c_callables(text: str) -> list[RepoCallableInfo]:
    lines = text.splitlines()
    headers: list[tuple[int, str, str]] = []
    cleaned = _mask_scan_noise(text, _C_NOISE_PATTERN)
    for match in _C_FUNCTION_PATTERN.finditer(cleaned):
        index = cleaned.count("\n", 0, match.start())
        return_type, name, args = match.group(1), match.group(2), match.group(3)
        if name.lower() in _C_CONTROL_NAMES:
            continue
        if not return_type.strip():
            continue
        headers.append((index, name, args))
    if not headers:
        return []

    callables: list[RepoCallableInfo] = []
    for position, (start_index, name, args) in enumerate(headers):
        end_index = _c_function_end_line(lines, start_index)
        if end_index < 0:
            next_start = (
                headers[position + 1][0] - 1
                if position + 1 < len(headers)
                else len(lines) - 1
            )
            end_index = max(start_index, next_start)
        inputs = _c_parameter_names(args)
        calls, call_sites = _call_sites_in_body(
            lines, start_index, end_index,
            noise=_C_NOISE_PATTERN, excluded_calls=_C_CONTROL_NAMES,
            own_name=name.rsplit("::", 1)[-1],
        )
        callables.append(RepoCallableInfo(
            qualified_name=name.rsplit("::", 1)[-1],
            start_line=start_index + 1,
            end_line=end_index + 1,
            inputs=inputs,
            calls=calls,
            call_sites=call_sites,
            parameters=_c_callable_parameters(
                lines[start_index:end_index + 1],
                set(inputs),
            ),
        ))
    return callables


# Assignment statements inside a C-family function body, with an optional
# leading declaration ("double keratin = ...", Rust "let x = ...", Go
# "x := ..."). The declaration is a repetition of single type keywords, each
# followed by its separator, so a bare member assignment ("air = 1.0;")
# still matches with zero repetitions instead of the type class swallowing
# into the assigned name; the optional ": type" span covers Rust/TS
# annotations and ":=" covers Go. The trailing semicolon is optional because
# Go has no statement terminators. Member assignments written through
# "this->" cannot match because "-" and ">" are outside the type character
# classes, which drops "this->x = x;" noise.
_C_ASSIGN_PATTERN = re.compile(
    r"^\s*(?:const\s+|static\s+|constexpr\s+|let\s+|var\s+|pub\s+)*"
    r"(?:[A-Za-z_][\w:]*[\s\*&]+)*?"
    r"([A-Za-z_]\w*)\s*(?::\s*[^=;]+)?\s*:?=\s*([^;]+);?\s*$"
)
# Module-scope constants: "#define NAME value" and column-0
# "const/static/constexpr type NAME = value;" declarations.
_C_DEFINE_PATTERN = re.compile(r"^#define\s+([A-Za-z_]\w*)\s+(.+?)\s*$")
_C_LINE_COMMENT_PATTERN = re.compile(r"//[^\n]*")


def _c_literal_value(value: str) -> str:
    """Keep an assignment RHS only when it names a concrete constant.

    A numeric or string literal (or an arithmetic mix, like the feather IOR
    formulas) is configuration evidence; an alias ("x = y;"), a comparison,
    or a call result ("coef = photonics.block(...)") is a computation.
    """
    text = value.strip()
    if not text or len(text) > 160:
        return ""
    if text.startswith(("=", "|")) or "=" in text:
        return ""
    if not re.search(r"\d|[\"']", text):
        return ""
    if re.match(r"[A-Za-z_][\w.:]*\s*\(", text):
        return ""
    return text


def _c_callable_parameters(
    body_lines: list[str],
    skip_names: set[str],
) -> list[dict[str, str]]:
    """Capture constant assignments written inside a C-family function body.

    Mirrors ``_python_local_constant_parameters`` for the C extraction path:
    case6's feather IOR formulas (``keratin = 1.532 + 5890 / ...`` in
    Geometry.cpp's constructor) are assigned inside function bodies, so the
    Python-only parameter scan never saw them and the parameter-agreement
    channel lost the paper's evidence. One-line statements only, capped so a
    chatty constructor cannot flood the parameter hints.
    """
    parameters: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_line in body_lines:
        line = _C_LINE_COMMENT_PATTERN.sub("", raw_line).strip()
        if not line or line.startswith(("#", "{", "}")):
            continue
        match = _C_ASSIGN_PATTERN.match(line)
        if not match:
            continue
        name, value = match.group(1), match.group(2)
        literal = _c_literal_value(value)
        if (
            not literal
            or len(name) <= 1
            or name in skip_names
            or name in seen
        ):
            continue
        seen.add(name)
        parameters.append({
            "name": name,
            "value": literal,
            "type": "",
            "scope": "operation",
            "source": "default",
        })
        if len(parameters) >= 12:
            break
    return parameters


def _extract_c_scope_parameters(text: str) -> list[dict[str, str]]:
    """Capture module-scope constants from column-0 defines and declarations."""
    parameters: list[dict[str, str]] = []
    for raw_line in text.splitlines():
        if not raw_line or raw_line[0].isspace():
            continue
        line = _C_LINE_COMMENT_PATTERN.sub("", raw_line).strip()
        define = _C_DEFINE_PATTERN.match(line)
        if define:
            name, value = define.group(1), define.group(2)
        else:
            match = _C_ASSIGN_PATTERN.match(line)
            if not match:
                continue
            name, value = match.group(1), match.group(2)
        literal = _c_literal_value(value)
        if not literal:
            continue
        parameters.append({
            "name": name,
            "value": literal,
            "type": "",
            "scope": "module",
            "source": "default",
        })
        if len(parameters) >= 40:
            break
    return parameters


# MATLAB headers: "function y = f(x)", "function [a, b] = f(x)",
# "function f(x)", and argument-less "function f". % starts a comment
# anywhere outside a quoted string (MATLAB has no % operator).
_M_FUNCTION_PATTERN = re.compile(
    r"^\s*function\s+"
    r"(?:\[?(?P<outs>[\w\s,~.]*)\]?\s*=\s*)?"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"(?:\((?P<args>[^)]*)\))?\s*$",
    re.MULTILINE,
)
_M_CONTROL_NAMES = {
    "if", "for", "while", "switch", "catch", "return", "parfor", "function",
}
_M_COMMENT_PATTERN = re.compile(r"%[^\n]*")


def _matlab_documentation(lines: list[str], start_index: int) -> str:
    """MATLAB help text: the ``%`` block the convention puts inside the body."""
    collected: list[str] = []
    for raw in lines[start_index + 1:]:
        stripped = raw.strip()
        if not stripped.startswith("%") or stripped.startswith("%{"):
            break
        collected.append(stripped.lstrip("%").strip())
    if not collected:
        for raw in reversed(lines[max(0, start_index - DOC_COMMENT_MAX_LINES):start_index]):
            stripped = raw.strip()
            if not stripped.startswith("%"):
                break
            collected.append(stripped.lstrip("%").strip())
        collected.reverse()
    return _documentation_summary(" ".join(collected)) if collected else ""


def _extract_matlab_callables(text: str) -> list[RepoCallableInfo]:
    lines = text.splitlines()
    headers: list[tuple[int, str, list[str]]] = []
    for index, line in enumerate(lines):
        match = _M_FUNCTION_PATTERN.match(line.split("%", 1)[0])
        if not match:
            continue
        args = match.group("args") or ""
        inputs = [
            part.strip()
            for part in args.split(",")
            if part.strip() and part.strip() != "~"
        ]
        headers.append((index, match.group("name"), inputs))
    if not headers:
        return []

    callables: list[RepoCallableInfo] = []
    for position, (start_index, name, inputs) in enumerate(headers):
        # MATLAB `end` is ambiguous with array indexing (a(end)), so function
        # extent runs to the next header or end of file, matching how the
        # regex fallback delimits top-level functions.
        end_index = (
            headers[position + 1][0] - 1
            if position + 1 < len(headers)
            else len(lines) - 1
        )
        while end_index > start_index and not lines[end_index].strip():
            end_index -= 1
        calls, call_sites = _call_sites_in_body(
            lines, start_index, end_index,
            noise=_M_COMMENT_PATTERN, excluded_calls=_M_CONTROL_NAMES,
            own_name=name,
        )
        callables.append(RepoCallableInfo(
            qualified_name=name,
            start_line=start_index + 1,
            end_line=end_index + 1,
            inputs=inputs,
            calls=calls,
            call_sites=call_sites,
            docstring=_matlab_documentation(lines, start_index),
        ))
    return callables


def _c_function_end_line(
    lines: list[str],
    start_index: int,
    noise: re.Pattern = _C_NOISE_PATTERN,
) -> int:
    """Last line of a declaration's body, counted from its own opening brace.

    The parameter list is skipped before any brace is counted. Its braces belong
    to the signature, not the body -- a destructuring parameter
    (`async function getSiteData(context, url, {` ... `}) {`) or a default
    (`function withDefault(opts = {}) {`) opens and closes inside the list, so
    counting from the first line made the depth return to zero on the parameter
    close. The span then collapsed onto the signature, the body was never scanned,
    and every call site inside it was lost: measured on a paper corpus repository
    that turned a function called in plain source into `callers=0`, which
    downstream reads as "never called". The same collapse also hid the body from
    the source window and the evidence hash, so the vocabulary search could not see
    it either.

    Callers clamp a `-1` to the next declaration, so malformed input still yields a
    bounded span.
    """
    cleaned_lines = _mask_scan_noise("\n".join(lines), noise).splitlines()
    depth = 0
    parentheses = 0
    opened = False
    for index in range(start_index, len(cleaned_lines)):
        for char in cleaned_lines[index]:
            if not opened:
                if char == "(":
                    parentheses += 1
                elif char == ")":
                    parentheses = max(0, parentheses - 1)
                elif char == ";" and parentheses == 0:
                    return -1
                if char != "{" or parentheses:
                    continue
            if char == "{":
                depth += 1
                opened = True
            elif char == "}":
                depth -= 1
                if opened and depth <= 0:
                    return index
    return -1


def _c_parameter_names(args: str) -> list[str]:
    names: list[str] = []
    depth = 0
    current: list[str] = []
    parts: list[str] = []
    for char in args:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    if "".join(current).strip():
        parts.append("".join(current))
    for part in parts:
        identifiers = re.findall(r"[A-Za-z_]\w*", part)
        if not identifiers:
            continue
        name = identifiers[-1]
        if name in {"void", "int", "char", "long", "short", "float", "double",
                    "unsigned", "signed", "struct", "union", "enum", "const",
                    "volatile", "bool", "size_t"}:
            continue
        names.append(name)
    return names


# --- Go / Rust / JVM-family / JS/TS extraction ------------------------------
# These share the C pipeline's shape: a header regex per language, brace
# extents, callee lists, and constant capture via _c_callable_parameters.
_GO_FUNC_PATTERN = re.compile(
    r"^\s*func\s+(?:\(\s*\w+\s+\*?(?P<recv>[\w.\[\]]+)\s*\)\s*)?"
    r"(?P<name>[A-Za-z_]\w*)\s*\((?P<args>[^)]*)\)\s*"
    r"(?:\([^)]*\)|[\w\[\]{}. *,]+)?\s*\{\s*$"
)
_GO_CALL_KEYWORDS = {
    "if", "for", "range", "switch", "return", "go", "defer", "func",
    "make", "new", "len", "cap", "append", "copy", "delete", "panic",
    "recover", "print", "println", "close",
}
_GO_TYPE_KEYWORDS = {
    "int", "int8", "int16", "int32", "int64", "uint", "uint8", "uint16",
    "uint32", "uint64", "float32", "float64", "string", "bool", "byte",
    "rune", "error", "any", "complex64", "complex128", "uintptr",
}
# Rust/Kotlin headers wrap (arguments, return type, or the brace on their
# own lines) and are matched over the whole stripped text, the same way the
# Java pattern below is; ``^`` anchors keep a candidate on the first token
# of a line. Noise stripping removes the ABI string of ``extern "C"``, so
# that clause is optional. Trait declarations end with ``;`` and interface
# members have no body at all, and the tails below cannot cross either, so
# bodyless functions stay excluded.
_RUST_FN_PATTERN = re.compile(
    r"^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:const[ \t]+)?(?:async[ \t]+)?"
    r"(?:unsafe[ \t]+)?(?:extern[ \t]+(?:\"[^\"]*\"[ \t]+)?)?fn[ \t]+"
    r"(?P<name>[A-Za-z_]\w*)[ \t]*(?:<[^{}]*>)?[ \t]*\((?P<args>[^)]*)\)"
    # Return type and where-clause: a bare ``;`` ends a trait declaration,
    # but array lengths inside brackets (``SmallVec<[usize; 64]>``) are fine.
    r"(?:[^;\[\]{}]|\[[^\[\]]*\])*\{",
    re.MULTILINE,
)
_RUST_CALL_KEYWORDS = {
    "if", "for", "while", "match", "return", "fn", "let", "loop",
    "unsafe", "move", "impl", "else", "len",
}
_JAVA_METHOD_PATTERN = re.compile(
    r"^[ \t]*(?:@\w+[ \t]*)*(?:<[^(){};]*>[ \t]*)?"
    r"(?:[A-Za-z_][\w.]*(?:<[^(){};]*>)?(?:\[\s*\])*[ \t]+)+"
    r"(?P<name>[A-Za-z_]\w*)[ \t]*\((?P<args>[^;{}]*?)\)"
    r"\s*(?:throws\s+[\w.,\s]+)?\{",
    re.MULTILINE,
)
_KOTLIN_FUN_PATTERN = re.compile(
    r"^[ \t]*(?:@[\w.]+(?:\([^)]*\))?[ \t]*)*(?:public\s+|private\s+|"
    r"internal\s+|protected\s+|open\s+|final\s+|abstract\s+|override\s+|"
    r"suspend\s+|inline\s+|operator\s+|infix\s+|companion\s+|tailrec\s+|"
    r"external\s+|actual\s+|expect\s+)*fun\s+"
    r"(?:<[^{}]*>[ \t]*)?(?:[A-Za-z_][\w.]*\.)?(?P<name>[A-Za-z_]\w*)[ \t]*"
    r"\((?P<args>[^)]*)\)[ \t]*(?::[^{}\n]*)?\s*\{",
    re.MULTILINE,
)
_JVM_CALL_KEYWORDS = {
    "if", "for", "while", "switch", "return", "catch", "new", "throw",
    "do", "super", "this", "synchronized", "assert", "else",
}
_JS_FUNCTION_PATTERN = re.compile(
    r"^[ \t]*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*(?:<[^{};()\n]*>)?\s*\((?P<args>[^)]*)\)", re.MULTILINE,
)
_JS_ARROW_PATTERN = re.compile(
    r"^[ \t]*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)\s*"
    r"(?::[^=]+)?=\s*(?:async\s*)?\((?P<args>[^)]*)\)\s*(?::[^=]+)?=>\s*\{[ \t\r]*$",
    re.MULTILINE,
)
_JS_METHOD_PATTERN = re.compile(
    r"^[ \t]*(?:(?:public|private|protected|static|async|get|set|readonly|"
    r"override)\s+|\*)*"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*\((?P<args>[^)]*)\)\s*(?::\s*[^{]*)?\{[ \t\r]*$",
    re.MULTILINE,
)
_JS_ASSIGNED_FUNCTION_PATTERN = re.compile(
    r"^[ \t]*(?:(?:export\s+)?(?:const|let|var)\s+)?"
    r"(?P<name>[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*=\s*"
    r"(?:async\s+)?function\s*\*?\s*(?:[A-Za-z_$][\w$]*\s*)?"
    r"\((?P<args>[^)]*)\)\s*\{", re.MULTILINE,
)
_JS_ASSIGNED_ARROW_PATTERN = re.compile(
    r"^[ \t]*(?:(?:export\s+)?(?:const|let|var)\s+)?"
    r"(?P<name>[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*=\s*"
    r"(?:async\s+)?(?:\((?P<args>[^)]*)\)|(?P<single_arg>[A-Za-z_$][\w$]*))"
    r"\s*(?::[^=]+)?=>\s*\{", re.MULTILINE,
)
_JS_OBJECT_ARROW_PATTERN = re.compile(
    r"^[ \t]*(?P<name>[A-Za-z_$][\w$]*)\s*:\s*(?:async\s+)?"
    r"(?:\((?P<args>[^)]*)\)|(?P<single_arg>[A-Za-z_$][\w$]*))"
    r"\s*(?::[^=]+)?=>\s*\{", re.MULTILINE,
)
_JS_EXPRESSION_ARROW_PATTERN = re.compile(
    r"^[ \t]*(?:(?:export\s+)?(?:const|let|var)\s+)?"
    r"(?P<name>[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*(?::[^=]+)?=\s*"
    r"(?:async\s+)?(?:\((?P<args>[^)]*)\)|(?P<single_arg>[A-Za-z_$][\w$]*))"
    r"\s*(?::[^=]+)?=>", re.MULTILINE,
)
_JS_CALL_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "return", "function",
    "typeof", "new", "do", "super", "delete", "void", "await", "else",
    "async",
}
# Template literals and their ${...} interpolations contain braces that
# would corrupt the brace-depth extent, so they join the noise to strip.
_JS_NOISE_PATTERN = re.compile(
    r"//[^\n]*"
    # Mask literals before their embedded quotes can start a string spanning
    # later declarations. Recognize common expression-start contexts only;
    # this is bounded lexical routing, not JavaScript semantic resolution.
    r"|(?:(?<=[=(,:!&|?;\[])|(?<=return ))\s*/(?![/*])"
    r"(?:\\.|\[(?:\\.|[^\]\\\r\n])*\]|[^/\\[\r\n])+/[dgimsuvy]*"
    r'|"(?:\\[\s\S]|[^"\\\r\n])*"'
    r"|'(?:\\[\s\S]|[^'\\\r\n])*'"
    r"|`(?:\\.|[^`\\])*`"
)


def _split_top_level_commas(args: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for char in args:
        if char in "([<":
            depth += 1
        elif char in ")]>":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    if "".join(current).strip():
        parts.append("".join(current))
    return parts


def _go_parameter_names(args: str) -> list[str]:
    """Go names precede their type ("ctx context.Context"); unnamed
    parameters fall back to the type token itself."""
    names: list[str] = []
    for part in _split_top_level_commas(args):
        tokens = re.findall(r"[A-Za-z_]\w*", part)
        if not tokens:
            continue
        if len(tokens) >= 2 and tokens[0] not in _GO_TYPE_KEYWORDS:
            names.append(tokens[0])
        else:
            names.append(tokens[-1])
    return names


def _name_before_colon_parameter_names(args: str) -> list[str]:
    """Rust/Kotlin parameter names precede the type annotation."""
    names: list[str] = []
    for part in _split_top_level_commas(args):
        text = part.strip()
        if not text or text.endswith("self") or text == "_":
            continue
        identifiers = re.findall(r"[A-Za-z_]\w*", text.split(":", 1)[0])
        if identifiers and identifiers[0] != "_":
            names.append(identifiers[0])
    return names


def _jvm_parameter_names(args: str) -> list[str]:
    """Java/C# parameter names follow their type."""
    names: list[str] = []
    for part in _split_top_level_commas(args):
        identifiers = re.findall(r"[A-Za-z_]\w*", part)
        if identifiers and identifiers[-1] not in {"final", "var", "val"}:
            names.append(identifiers[-1])
    return names


def _js_parameter_names(args: str) -> list[str]:
    names: list[str] = []
    for part in _split_top_level_commas(args):
        identifiers = re.findall(r"[A-Za-z_]\w*", part)
        if identifiers:
            names.append(identifiers[0])
    return names


def _brace_callable_infos(
    lines: list[str],
    entries: list[tuple[int, str, list[str]]],
    *,
    noise: re.Pattern,
    excluded_calls: set[str],
) -> list[RepoCallableInfo]:
    """Build RepoCallableInfo entries for brace-delimited languages.

    Function extent is brace-balanced from the header; when no balanced body
    is found (truncated source), it falls back to the next header. Each
    callable records its parameter names, resolved callee list, and local
    constant assignments via the shared C capture helpers.
    """
    callables: list[RepoCallableInfo] = []
    for position, (start_index, name, inputs) in enumerate(entries):
        end_index = _c_function_end_line(lines, start_index, noise)
        if end_index < 0:
            next_start = (
                entries[position + 1][0] - 1
                if position + 1 < len(entries)
                else len(lines) - 1
            )
            end_index = max(start_index, next_start)
        calls, call_sites = _call_sites_in_body(
            lines, start_index, end_index,
            noise=noise, excluded_calls=excluded_calls,
            own_name=name.rsplit(".", 1)[-1],
        )
        callables.append(RepoCallableInfo(
            qualified_name=name,
            start_line=start_index + 1,
            end_line=end_index + 1,
            inputs=inputs,
            calls=calls,
            call_sites=call_sites,
            parameters=_c_callable_parameters(
                lines[start_index:end_index + 1],
                set(inputs),
            ),
        ))
    return callables


def _extract_go_callables(text: str) -> list[RepoCallableInfo]:
    lines = text.splitlines()
    cleaned_lines = _mask_scan_noise(text, _C_NOISE_PATTERN).splitlines()
    entries: list[tuple[int, str, list[str]]] = []
    for index, line in enumerate(cleaned_lines):
        match = _GO_FUNC_PATTERN.match(_C_NOISE_PATTERN.sub("", line))
        if not match:
            continue
        recv = match.group("recv") or ""
        name = match.group("name")
        qualified = f"{recv}.{name}" if recv else name
        entries.append((index, qualified, _go_parameter_names(match.group("args"))))
    return _brace_callable_infos(
        lines, entries,
        noise=_C_NOISE_PATTERN, excluded_calls=_GO_CALL_KEYWORDS,
    )


def _extract_rust_callables(text: str) -> list[RepoCallableInfo]:
    lines = text.splitlines()
    cleaned = _mask_scan_noise(text, _C_NOISE_PATTERN)
    entries: list[tuple[int, str, list[str]]] = []
    for match in _RUST_FN_PATTERN.finditer(cleaned):
        entries.append((
            cleaned.count("\n", 0, match.start()),
            match.group("name"),
            _name_before_colon_parameter_names(match.group("args")),
        ))
    return _brace_callable_infos(
        lines, entries,
        noise=_C_NOISE_PATTERN, excluded_calls=_RUST_CALL_KEYWORDS,
    )


def _extract_jvm_callables(text: str, language: str) -> list[RepoCallableInfo]:
    lines = text.splitlines()
    entries: list[tuple[int, str, list[str]]] = []
    externally_dispatched: set[tuple[int, str]] = set()

    def mark_external_dispatch(match, index, name):
        header = match.group().rsplit("{", 1)[0]
        prefix = "\n".join(cleaned.splitlines()[max(0, index - 8):index]) + "\n" + header
        if (re.search(r"@(?:java\.lang\.)?Override\b[^;{}]*$", prefix)
                or language == "Kotlin" and re.search(r"\boverride\s+", match.group())):
            externally_dispatched.add((index + 1, name))

    if language == "Kotlin":
        # Same whole-text scan as Java: Kotlin headers wrap the same way
        # (arguments, return type, or the brace on their own lines).
        cleaned = _mask_scan_noise(text, _C_NOISE_PATTERN)
        for match in _KOTLIN_FUN_PATTERN.finditer(cleaned):
            index = cleaned.count("\n", 0, match.start())
            name = match.group("name")
            entries.append((
                index, name,
                _name_before_colon_parameter_names(match.group("args")),
            ))
            mark_external_dispatch(match, index, name)
    else:
        # Java headers may wrap (args / throws clauses on their own lines),
        # so matching runs over the whole text instead of per line. The line
        # structure is preserved because the noise pattern never spans lines.
        cleaned = _mask_scan_noise(text, _C_NOISE_PATTERN)
        for match in _JAVA_METHOD_PATTERN.finditer(cleaned):
            name = match.group("name")
            if name in _JVM_CALL_KEYWORDS:
                continue
            index = cleaned.count("\n", 0, match.start())
            entries.append((index, name, _jvm_parameter_names(match.group("args"))))
            mark_external_dispatch(match, index, name)
    callables = _brace_callable_infos(
        lines, entries,
        noise=_C_NOISE_PATTERN, excluded_calls=_JVM_CALL_KEYWORDS,
    )
    reference_pattern = re.compile(
        r"(?<![\w$])(?:(?P<receiver>[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*)?"
        r"::\s*(?P<method>[A-Za-z_$][\w$]*)")
    cleaned_lines = cleaned.splitlines()
    for item in callables:
        body = "\n".join(cleaned_lines[item.start_line - 1:item.end_line])
        for match in reference_pattern.finditer(body):
            method = match.group("method")
            if method == "new":
                continue
            receiver = match.group("receiver")
            item.call_sites.append({
                "callee": f"{receiver}.{method}" if receiver else method,
                "line": item.start_line + body.count("\n", 0, match.start()),
                "kind": "unresolved_registration", "registration_callee": "method_reference",
            })
        if (item.start_line, item.qualified_name) in externally_dispatched:
            item.call_sites.append({"callee": item.qualified_name, "line": item.start_line,
                                    "kind": "unresolved_registration", "registration_callee": "external_dispatch"})
    return callables


def _extract_js_callables(text: str) -> list[RepoCallableInfo]:
    lines = text.splitlines()
    entries: list[tuple[int, str, list[str]]] = []
    # Match complete headers so multiline parameters and assigned worker/event
    # handlers can bring their actual caller bodies into a presence review.
    # Keep offsets intact while masking strings/comments: none of their text
    # may manufacture a callable header or shift its recorded source lines.
    cleaned = _mask_scan_noise(text, _JS_NOISE_PATTERN)
    seen = set()
    spans: list[tuple[int, int]] = []
    declaration_spans: dict[tuple[int, str], tuple[int, int, int]] = {}
    for pattern in (_JS_FUNCTION_PATTERN, _JS_ARROW_PATTERN,
                    _JS_METHOD_PATTERN, _JS_ASSIGNED_FUNCTION_PATTERN,
                    _JS_ASSIGNED_ARROW_PATTERN, _JS_OBJECT_ARROW_PATTERN):
        for match in pattern.finditer(cleaned):
            name = match.group("name")
            index = cleaned.count("\n", 0, match.start())
            if name in _JS_CALL_KEYWORDS or (index, name) in seen:
                continue
            if pattern is _JS_METHOD_PATTERN and match.group().count("(") != match.group().count(")"):
                # `setTimeout(function () {` is a call, not a method declaration.
                continue
            seen.add((index, name))
            args = match.group("args") or match.groupdict().get("single_arg") or ""
            entries.append((index, name, _js_parameter_names(args)))
            span = _js_brace_span(cleaned, match.start())
            if span is not None:
                spans.append((match.start(), span[1]))
                declaration_spans[(index + 1, name)] = (match.start(), span[0], span[1])
    entries.sort(key=lambda item: (item[0], item[1]))
    callables = _brace_callable_infos(
        lines, entries,
        noise=_JS_NOISE_PATTERN, excluded_calls=_JS_CALL_KEYWORDS,
    )
    for match in _JS_EXPRESSION_ARROW_PATTERN.finditer(cleaned):
        name = match.group("name")
        line = cleaned.count("\n", 0, match.start()) + 1
        expression = match.end()
        while expression < len(cleaned) and cleaned[expression].isspace():
            expression += 1
        if (line - 1, name) in seen or expression >= len(cleaned) or cleaned[expression] == "{":
            continue
        end = _js_expression_end(cleaned, expression)
        if end <= expression:
            continue
        spans.append((match.start(), end))
        declaration_spans[(line, name)] = (match.start(), expression - 1, end)
        seen.add((line - 1, name))
        args = match.group("args") or match.groupdict().get("single_arg") or ""
        callables.append(RepoCallableInfo(
            qualified_name=name, start_line=line, end_line=cleaned.count("\n", 0, end - 1) + 1,
            inputs=_js_parameter_names(args),
        ))
    callables.sort(key=lambda item: (item.start_line, item.qualified_name))
    # Anonymous function/arrow bodies are deferred too. They must not turn a
    # callback's own calls into calls made while the containing module loads.
    anonymous_bodies: set[tuple[int, int]] = set()

    def keep_anonymous_body(header, body, end):
        if not any(start <= header <= opened and declared_end == end
                   for start, opened, declared_end in declaration_spans.values()):
            anonymous_bodies.add((body, end))

    for match in re.finditer(r"\bfunction\b|=>\s*\{", cleaned):
        span = _js_brace_span(cleaned, match.start())
        if span is not None:
            spans.append((match.start(), span[1]))
            keep_anonymous_body(match.start(), span[0] + 1, span[1])
    for match in re.finditer(r"=>", cleaned):
        expression = match.end()
        while expression < len(cleaned) and cleaned[expression].isspace():
            expression += 1
        if expression < len(cleaned) and cleaned[expression] != "{":
            end = _js_expression_end(cleaned, expression)
            spans.append((match.start(), end))
            keep_anonymous_body(match.start(), expression, end)
    instance_fields = _js_instance_field_spans(cleaned)
    spans.extend(instance_fields)
    for item in callables:
        own_span = declaration_spans.get((item.start_line, item.qualified_name))
        nested = ([span for span in spans if own_span[1] < span[0] < span[1] < own_span[2]]
                  if own_span is not None else [])
        outside = [(0, own_span[0]), (own_span[2], len(text))] if own_span is not None else []
        owned = _js_mask_spans(text, [*nested, *outside])
        calls, sites = _call_sites_in_body(
            owned.splitlines(), item.start_line - 1, item.end_line - 1,
            noise=_JS_NOISE_PATTERN, excluded_calls=_JS_CALL_KEYWORDS,
            own_name=item.qualified_name.rsplit(".", 1)[-1],
            qualified_calls=True,
        )
        item.calls, item.call_sites = calls, sites
        item.call_sites.extend(_js_runtime_sites(text, _js_mask_spans(cleaned, [*nested, *outside]), [],
                                                item.start_line, item.end_line))
    module_text = _js_mask_spans(text, spans)
    module_calls, module_sites = _call_sites_in_body(
        module_text.splitlines(), 0, len(lines) - 1,
        noise=_JS_NOISE_PATTERN, excluded_calls=_JS_CALL_KEYWORDS,
        qualified_calls=True,
    )
    module_cleaned = _js_mask_spans(cleaned, spans)
    module_sites.extend(_js_runtime_sites(text, module_cleaned, [], 1, len(lines)))
    # The body may run through an event loop or unknown registrar. Retain its
    # real call syntax as uncertainty, so deleting its execution edge cannot
    # manufacture a complete absence proof for the downstream implementation.
    # A named nested declaration remains deferred until this body calls it.
    for start, end in sorted(anonymous_bodies):
        nested = [span for span in spans if start <= span[0] < span[1] <= end]
        uncertain = _js_mask_spans(text, [(0, start), (end, len(text)), *nested])
        _, callback_sites = _call_sites_in_body(
            uncertain.splitlines(), 0, len(lines) - 1,
            noise=_JS_NOISE_PATTERN, excluded_calls=_JS_CALL_KEYWORDS, qualified_calls=True,
        )
        parent = min((item for item in callables
                      if (own_span := declaration_spans.get((item.start_line, item.qualified_name)))
                      and own_span[1] < start < end <= own_span[2]),
                     key=lambda item: item.end_line - item.start_line, default=None)
        target_sites = parent.call_sites if parent is not None else module_sites
        for site in callback_sites:
            record = {**site, "kind": "unresolved_registration", "registration_callee": "anonymous_callback"}
            if record not in target_sites:
                target_sites.append(record)
    for start, end in instance_fields:
        uncertain = _js_mask_spans(text, [(0, start), (end, len(text))])
        _, field_sites = _call_sites_in_body(
            uncertain.splitlines(), 0, len(lines) - 1,
            noise=_JS_NOISE_PATTERN, excluded_calls=_JS_CALL_KEYWORDS, qualified_calls=True,
        )
        for site in field_sites:
            module_sites.append({**site, "kind": "unresolved_registration",
                                 "registration_callee": "instance_field_initializer"})
    # Assigning a known event slot registers this callable; assigning an ordinary
    # variable to a function does not execute or register it.
    for item in callables:
        if re.fullmatch(r"(?:self|window|document|globalThis)\.on\w+", item.qualified_name):
            own_span = declaration_spans.get((item.start_line, item.qualified_name))
            parent = min((other for other in callables if other is not item
                          and own_span is not None
                          and (parent_span := declaration_spans.get((other.start_line, other.qualified_name)))
                          and parent_span[1] < own_span[0] < parent_span[2]),
                         key=lambda other: other.end_line - other.start_line, default=None)
            parent_span = declaration_spans.get((parent.start_line, parent.qualified_name)) if parent else None
            unknown_parent = own_span is not None and any(
                start < own_span[0] < end and (parent_span is None or parent_span[1] < start)
                for start, end in spans)
            target_sites = parent.call_sites if parent is not None else module_sites
            target_sites.append({"callee": item.qualified_name, "line": item.start_line,
                                 "kind": "unresolved_registration" if unknown_parent else "registration",
                                 "registration_callee": "event_assignment"})
    callables.append(RepoCallableInfo(
        qualified_name="", start_line=1, end_line=len(lines),
        calls=list(dict.fromkeys([*module_calls, *(site["callee"] for site in module_sites
                                                 if site.get("kind") != "unresolved_registration")])),
        call_sites=module_sites, kind="module",
    ))
    return callables


def _js_expression_end(cleaned: str, start: int) -> int:
    stack: list[str] = []
    paired = {")": "(", "]": "[", "}": "{"}
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack:
                return index
            if stack[-1] == paired[char]:
                stack.pop()
        elif not stack and char in ";\n,":
            return index
    return len(cleaned)


def _js_instance_field_spans(cleaned: str) -> list[tuple[int, int]]:
    """Class instance-field initializers run on construction, not module load."""
    spans: list[tuple[int, int]] = []
    for declaration in re.finditer(r"\bclass(?:[ \t]+[A-Za-z_$][\w$]*)?\b", cleaned):
        body = _js_brace_span(cleaned, declaration.start())
        if body is None:
            continue
        # Only members directly inside this class body qualify. Method locals
        # are already owned by their callable; object expressions are separate.
        prefix = cleaned[body[0] + 1:body[1] - 1]
        for field in re.finditer(
                r"(?:^|(?<=[;\n]))[ \t]*(?!static[ \t{])(?:[A-Za-z_$][\w$]*|\[[^\n]+?\])"
                r"[!?]?[ \t]*(?::[^=;\n]+)?=[ \t]*(?!=)", prefix):
            offset = body[0] + 1 + field.start()
            before = cleaned[body[0] + 1:offset]
            if before.count("{") != before.count("}"):
                continue
            expression = body[0] + 1 + field.end()
            while expression < len(cleaned) and cleaned[expression].isspace():
                expression += 1
            # A computed member key is evaluated when the class is defined.
            # Mask only its deferred initializer, preserving the key expression.
            spans.append((expression, _js_expression_end(cleaned, expression)))
    return spans


def _js_brace_span(cleaned: str, start: int) -> tuple[int, int] | None:
    parentheses = 0
    opened = -1
    depth = 0
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if opened < 0:
            if char == "(":
                parentheses += 1
            elif char == ")":
                parentheses = max(0, parentheses - 1)
            elif char == ";" and parentheses == 0:
                return None
            if char != "{" or parentheses:
                continue
            opened = index
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return opened, index + 1
    return None


def _js_mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, min(end, len(chars))):
            if chars[index] != "\n":
                chars[index] = " "
    return "".join(chars)


def _js_runtime_sites(text: str, cleaned: str, spans: list[tuple[int, int]],
                      start_line: int, end_line: int) -> list[dict[str, Any]]:
    """Literal module loads, anchored to syntax in the owning execution scope."""
    sites: list[dict[str, Any]] = []
    patterns = (
        ("import_static", r"^[ \t]*import[ \t]*['\"]([^'\"\n]+)['\"]"),
        ("import_static", r"^[ \t]*(?:import[ \t]+(?!type\b)(?:[\w$]+\s*(?:,\s*)?)?"
         r"(?:\{[^;]*?\}|\*\s+as\s+[\w$]+)?|export[ \t]+(?!type\b)"
         r"(?:\{[^;]*?\}|\*(?:\s+as\s+[\w$]+)?))\s+from\s*['\"]([^'\"\n]+)['\"]"),
        ("import", r"\bimport\s*\(\s*['\"]([^'\"\n]+)['\"]\s*\)"),
        ("require", r"(?<![\w$.])require\s*\(\s*['\"]([^'\"\n]+)['\"]\s*\)"),
        ("importScripts", r"\bimportScripts\s*\(\s*['\"]([^'\"\n]+)['\"]"),
        ("Worker", r"\bnew\s+(?:Shared)?Worker\s*\(\s*(?:new\s+URL\s*\(\s*)?['\"]([^'\"\n]+)['\"]"),
    )
    for loader, pattern in patterns:
        for match in re.finditer(pattern, text, re.MULTILINE):
            line = text.count("\n", 0, match.start()) + 1
            if not start_line <= line <= end_line:
                continue
            # Masked comments, ordinary string snippets and nested bodies cannot
            # supply execution metadata. Literal path arguments themselves are
            # masked, so only the load keyword's position is inspected here.
            keyword_start = match.start() + len(match.group()) - len(match.group().lstrip())
            if not cleaned[keyword_start:keyword_start + 1].strip():
                continue
            if spans and any(start <= match.start() < end and
                             text.count("\n", 0, start) + 1 > start_line for start, end in spans):
                continue
            modules = [match.group(1)]
            if loader == "importScripts":
                arguments = re.match(r"\bimportScripts\s*\(([^)]*)\)", text[match.start():])
                if arguments:
                    modules = [literal.group(2) for literal in re.finditer(
                        r"(?:^|,)\s*(['\"])([^'\"]+)\1\s*(?=,|$)", arguments.group(1))]
            sites.append({"callee": "import" if loader == "import_static" else loader,
                          "line": line, "kind": "module_import" if loader == "import_static" else "runtime_load",
                          "runtime_loader": loader, "literal_runtime_modules": modules})
    return sites


#: Lines that open a declaration block. A module's executable code starts at
#: the first top-level statement, so a file that only declares things records
#: no module call sites.
_JS_DECLARATION_START = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|import)\b"
)


def _js_module_body_start(lines: list[str]) -> int:
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "/*", "*")):
            continue
        if _JS_DECLARATION_START.match(line):
            return index + 1
    return 1


#: Languages the regex fallback serves whose comments start with ``#``.
_HASH_COMMENT_LANGUAGES = frozenset({
    "Ruby", "PHP", "Lua", "R", "Julia", "Elixir", "Shell",
    "Perl", "Tcl", "Nim", "Crystal",
})
_GENERIC_CONTROL_WORDS = frozenset({
    "if", "for", "while", "switch", "catch", "with",
    "return", "print", "len", "range",
})
#: Keyword-like tokens a language's call syntax must not turn into edges.
_CONTROL_WORDS: dict[str, frozenset[str]] = {
    # ``call helper(a)`` is a statement keyword; ``helper`` follows as the
    # real callee once the keyword itself is filtered out.
    "Fortran": _GENERIC_CONTROL_WORDS | {
        "do", "then", "else", "endif", "contains", "subroutine", "call", "program",
    },
    "Swift": _GENERIC_CONTROL_WORDS | {"guard", "repeat", "defer", "init"},
    "Dart": _GENERIC_CONTROL_WORDS | {"await", "yield", "assert"},
    "Scala": _GENERIC_CONTROL_WORDS | {"match", "yield", "new"},
    "Ruby": _GENERIC_CONTROL_WORDS | {"unless", "until", "begin", "rescue", "ensure", "lambda", "proc"},
    "PHP": _GENERIC_CONTROL_WORDS | {"isset", "unset", "empty", "echo", "require", "include"},
    "Lua": _GENERIC_CONTROL_WORDS | {"then", "elseif", "end", "repeat", "until", "require"},
    "R": _GENERIC_CONTROL_WORDS | {"repeat", "next", "break"},
    "Julia": _GENERIC_CONTROL_WORDS | {"elseif", "let", "quote", "begin"},
    "Elixir": _GENERIC_CONTROL_WORDS | {"case", "cond", "unless", "defmodule", "defp"},
    "Clojure": _GENERIC_CONTROL_WORDS,
    "Erlang": _GENERIC_CONTROL_WORDS | {"case", "receive", "try"},
}


def _noise_pattern_for(language: str) -> re.Pattern:
    """The comment/literal noise pattern for one language.

    Stripping literals and comments before harvesting call expressions is what
    keeps a call inside a string or a comment from becoming a static edge.
    """
    return _HASH_NOISE_PATTERN if language in _HASH_COMMENT_LANGUAGES else _C_NOISE_PATTERN


#: Function-declaration patterns for the regex fallback, per language family.
#: A language listed here and in ``CALL_SITE_TRACKING_LANGUAGES`` records call
#: lines, so its callables can take part in a static call relation.
_REGEX_FUNCTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "Ruby": (
        r"^[ \t]*def[ \t]+([A-Za-z_][\w.]*[!?=]?)(?:[ \t]*\(([^)\n]*)\))?",
    ),
    "PHP": (
        r"^\s*(?:(?:public|private|protected|static|final|abstract)\s+)*"
        r"function\s+&?([A-Za-z_]\w*)\s*\(([^)]*)\)",
    ),
    "Lua": (r"^\s*(?:local\s+)?function\s+([A-Za-z_][\w.:]*)\s*\(([^)]*)\)",),
    "R": (r"^\s*([A-Za-z_.][\w.]*)\s*(?:<-|=)\s*function\s*\(([^)]*)\)",),
    "Julia": (
        r"^\s*function\s+([A-Za-z_]\w*!?)\s*\(([^)]*)\)",
        r"^\s*([A-Za-z_]\w*!?)\s*\(([^)]*)\)\s*=",
    ),
    "Elixir": (
        r"^\s*defp?\s+([A-Za-z_]\w*[?!]?)\s*\(([^)]*)\)",
        r"^\s*defp?\s+([A-Za-z_]\w*[?!]?)\s+do\b",
    ),
    "Erlang": (r"^\s*([a-z]\w*)\s*\(([^)]*)\)\s*->",),
    "Fortran": (
        r"^\s*(?:recursive\s+|pure\s+|elemental\s+)?"
        r"(?:subroutine|function|program)\s+([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?",
    ),
    "Swift": (
        r"^\s*(?:public\s+|private\s+|internal\s+|fileprivate\s+|open\s+|static\s+|"
        r"class\s+|final\s+|override\s+)*func\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
    ),
    "Dart": (
        r"^\s*(?:Future\s*<[^>]*>\s*|void\s+|[A-Za-z_][\w<>?,\s]*?\s+)?"
        r"([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:async\s*)?\{",
    ),
    "Scala": (
        r"^\s*(?:private\s+|protected\s+|final\s+|override\s+|implicit\s+)*"
        r"def\s+([A-Za-z_]\w*)\s*[\[(]([^)\]]*)[\])]",
    ),
}
_GENERIC_FUNCTION_PATTERNS = (
    r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
    r"^\s*(?:async\s+)?fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
    r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\(([^)]*)\)",
)
_JAVASCRIPT_FUNCTION_PATTERNS = (
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*"
    r"(?:async\s*)?\(([^)]*)\)\s*=>",
)


def _extract_callables_regex(
    text: str,
    language: str,
) -> list[RepoCallableInfo]:
    if language in {"JavaScript", "TypeScript"}:
        patterns = _JAVASCRIPT_FUNCTION_PATTERNS
    else:
        patterns = _REGEX_FUNCTION_PATTERNS.get(language, _GENERIC_FUNCTION_PATTERNS)

    lines = text.splitlines()
    noise = _noise_pattern_for(language)
    cleaned = _mask_scan_noise(text, noise)
    matches: list[tuple[int, str, list[str]]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, cleaned, flags=re.MULTILINE):
            # Match whitespace may include a preceding blank line. The actual
            # declaration's first token is the source anchor.
            offset = match.start() + len(match.group()) - len(match.group().lstrip())
            line = cleaned.count("\n", 0, offset) + 1
            # A language whose parameter list is optional in the pattern
            # (Fortran ``subroutine name``) reports None here, not "".
            arguments = match.group(2) or ""
            inputs = [
                value.strip().lstrip("*")
                for value in arguments.split(",")
                if value.strip()
            ]
            matches.append((line, match.group(1), inputs))

    # Two patterns can describe the same declaration (a language whose pattern
    # set overlaps the generic one), and a duplicate would double every call
    # site on the same body. Keep the first match per declaration line.
    unique: list[tuple[int, str, list[str]]] = []
    seen_lines: set[int] = set()
    for line, name, inputs in matches:
        if line in seen_lines:
            continue
        seen_lines.add(line)
        unique.append((line, name, inputs))
    matches = unique

    matches.sort(key=lambda item: item[0])
    control = _CONTROL_WORDS.get(language, _GENERIC_CONTROL_WORDS)
    callables: list[RepoCallableInfo] = []
    for index, (start, name, inputs) in enumerate(matches):
        end = (
            matches[index + 1][0] - 1
            if index + 1 < len(matches)
            else len(lines)
        )
        if language in {"PHP", "Swift", "Dart"} or (
                language == "Scala" and "{" in cleaned.splitlines()[start - 1]):
            brace_end = _c_function_end_line(lines, start - 1, noise)
            if brace_end >= 0:
                end = brace_end + 1
        calls, call_sites = _call_sites_in_body(
            lines, start - 1, end - 1,
            noise=noise, excluded_calls=control, own_name=name,
        )
        callables.append(RepoCallableInfo(
            qualified_name=name,
            start_line=start,
            end_line=end,
            inputs=inputs,
            calls=calls,
            call_sites=call_sites,
        ))
    return callables


#: Which capture group of each import pattern holds the MODULE, per language.
#: Patterns elsewhere carry more than one group -- `from a.b import C` captures
#: the package and the bound names, `import alias "path"` captures both -- and
#: joining them produced a string no resolver can read: measured on the paper
#: corpus, `from counterpoint.model_building import X` arrived as
#: "counterpoint.model_building X", so every Python repository resolved zero
#: import edges and its whole call graph stayed lexical. `None` marks a pattern
#: that names no module (the `import (` block opener in Go).
_IMPORT_MODULE_GROUP: dict[str, tuple[int | None, ...]] = {
    "Python": (1, 1),          # from <mod> import ...   /   import <mod>
    "JavaScript": (1, 1, 1, 1, 1),
    "TypeScript": (1, 1, 1, 1, 1),
    "Go": (1, None),           # import alias "<path>"   /   import (   -- block form
    "Rust": (1,),              # use <path>;
    "Java": (1,), "Kotlin": (1,), "Scala": (1,),
    "C": (1,), "C/C++": (1,), "C++": (1,), "C#": (1,),
    "Objective-C/MATLAB": (1,), "Objective-C++": (1,),
    "Ruby": (1,),
    "PHP": (1, 1),
    "Shell": (1,),
}


def _extract_imports(text: str, language: str) -> list[str]:
    """The module each import statement names, with the bound names stripped.

    Only the module survives, because that is the only part a file path can be
    resolved from: `from a.b import C, D` names module `a.b`, and the bound names
    belong to the namespace, not to the repository layout.
    """
    if language == "Python" and (tree := _parse_python(text)) is not None:
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = "." * node.level + (node.module or "")
                if node.level and not node.module:
                    modules.extend(prefix + alias.name for alias in node.names if alias.name != "*")
                elif prefix:
                    modules.append(prefix)
        return _unique_limited(modules)
    patterns = _import_patterns(language)
    noise = _JS_NOISE_PATTERN if language in {"JavaScript", "TypeScript"} else _noise_pattern_for(language)
    cleaned_source = _mask_scan_noise(text, noise)
    groups_for = _IMPORT_MODULE_GROUP.get(language, tuple(1 for _ in patterns))
    matches: list[str] = []
    for index, pattern in enumerate(patterns):
        wanted = groups_for[index] if index < len(groups_for) else 1
        if wanted is None:
            continue
        for match in re.finditer(pattern, text, flags=re.MULTILINE):
            keyword_start = match.start() + len(match.group()) - len(match.group().lstrip())
            if not cleaned_source[keyword_start:keyword_start + 1].strip():
                continue
            if wanted == 0:
                value = match.group(0).strip()
            elif wanted <= (match.re.groups or 0):
                value = (match.group(wanted) or "").strip()
            else:
                value = ""
            if not value:
                continue
            # A bare `import a, b` names several modules in one statement.
            for piece in value.split(",") if language == "Python" and wanted == 1 else [value]:
                cleaned = " ".join(piece.split())
                if cleaned:
                    matches.append(cleaned)
    if language == "Go":
        uncommented = _strip_block_comments(text)
        for block in re.finditer(r"\bimport\s*\(([\s\S]*?)\)", uncommented):
            if not cleaned_source[block.start():block.start() + 1].strip():
                continue
            for line in block.group(1).splitlines():
                match = re.match(r'^[ \t]*(?:[A-Za-z_]\w*|\.)?[ \t]*"([^"\n]+)"', line)
                if match:
                    matches.append(match.group(1))
    return _unique_limited(matches)


def _definition_patterns(language: str) -> tuple[str, ...]:
    if language == "Python":
        return (
            r"^\s*(?:async\s+def|def)\s+([A-Za-z_]\w*)",
            r"^\s*class\s+([A-Za-z_]\w*)",
        )
    if language in {"JavaScript", "TypeScript"}:
        return (
            r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)",
            r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)",
            r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\(",
        )
    if language in {"Java", "Kotlin", "Scala"}:
        return (
            r"\b(?:class|interface|enum|object)\s+([A-Z]\w*)",
            r"\bfun\s+([A-Za-z_]\w*)",
            r"\bdef\s+([A-Za-z_]\w*)",
        )
    if language in {"C", "C/C++", "C++", "C#", "Objective-C/MATLAB", "Objective-C++"}:
        return (
            r"\b(?:class|struct|enum|interface)\s+([A-Za-z_]\w*)",
        )
    if language == "Go":
        return (
            r"^func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\(",
            r"^type\s+([A-Za-z_]\w*)",
        )
    if language == "Rust":
        return (
            r"^(?:pub\s+)?fn\s+([A-Za-z_]\w*)",
            r"^(?:pub\s+)?(?:struct|enum|trait|impl)\s+([A-Z]\w*)",
        )
    if language == "Ruby":
        return (
            r"^\s*(?:def|class|module)\s+([A-Za-z_]\w*)",
        )
    if language == "PHP":
        return (
            r"\bfunction\s+([A-Za-z_]\w*)",
            r"\bclass\s+([A-Za-z_]\w*)",
        )
    if language == "Shell":
        return (
            r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)\s*\{",
        )
    return (
        r"^\s*(?:function|def|defn|defp|fn)\s+([A-Za-z_]\w*)",
        r"^\s*(?:class|struct|type)\s+([A-Za-z_]\w*)",
    )


def _import_patterns(language: str) -> tuple[str, ...]:
    if language == "Python":
        return (
            r"^\s*from\s+([.\w]+)\s+import\s+([^\n]+)",
            r"^\s*import\s+([^\n]+)",
        )
    if language in {"JavaScript", "TypeScript"}:
        return (
            r"\bimport\s+[^;]+?\s+from\s+['\"]([^'\"]+)['\"]",
            r"\brequire\s*\(\s*['\"]([^'\"]+)['\"]\s*\)",
            r"^[ \t]*import\s*['\"]([^'\"\n]+)['\"]",
            r"\bimport\s*\(\s*['\"]([^'\"\n]+)['\"]\s*\)",
            r"\bexport\s+[^;]+?\s+from\s+['\"]([^'\"]+)['\"]",
        )
    if language == "Go":
        return (
            r"\bimport\s+(?:[A-Za-z_]\w*\s+)?\"([^\"]+)\"",
            r"\bimport\s*\(",
        )
    if language == "Rust":
        return (
            r"^\s*use\s+([^;]+);",
        )
    if language in {"Java", "Kotlin", "Scala"}:
        return (
            r"^[ \t]*import[ \t]+([^;\n]+)",
        )
    if language in {"C", "C/C++", "C++", "C#", "Objective-C/MATLAB", "Objective-C++"}:
        # Keep the delimiter: <...> marks system/vendored-library headers,
        # "..." marks project headers. The dependency closure must not walk
        # into a vendored library through one aggregate include
        # (case6: <Eigen/Dense> pulled 312 headers into the context).
        return (
            r"^\s*#include\s+(<[^\n>]+>|\"[^\n\"]+\")",
        )
    if language == "Ruby":
        return (
            r"\brequire(?:_relative)?\s+['\"]([^'\"]+)['\"]",
        )
    if language == "PHP":
        return (
            r"\buse\s+([^;]+);",
            r"\b(?:require|include)(?:_once)?\s*\(?\s*['\"]([^'\"\n]+)['\"]",
        )
    if language == "Shell":
        return (
            r"^\s*(?:source|\.)\s+([^\s]+)",
        )
    return (
        r"\b(?:import|include|require|use)\s+([^\n;]+)",
    )


def _unique_limited(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(value.split())
        if not cleaned or cleaned.lower() in seen:
            continue
        seen.add(cleaned.lower())
        out.append(cleaned)
        if len(out) >= 50:
            break
    return out


def _is_config_file(name: str) -> bool:
    lower = name.lower()
    path = Path(name)
    return lower in CONFIG_FILE_NAMES or path.suffix.lower() in CONFIG_SUFFIXES


def _could_contribute(path: Path) -> bool:
    """Cheap over-budget precheck: could this file ever carry evidence?

    Mirrors the file classes scan_repository reads excerpts for (language
    sources, configs, support docs, entry candidates) without any I/O, so
    pure data dumps can be skipped once the file budget is exhausted.
    """
    if path.suffix.lower() in LANGUAGE_BY_EXTENSION:
        return True
    if path.suffix.lower() in SUPPORT_SUFFIXES:
        return True
    if _is_config_file(path.name):
        return True
    if path.suffix:
        return False
    stem_tokens = set(re.split(r"[^a-z0-9]+", path.stem.lower()))
    return bool(stem_tokens & ENTRY_NAME_TOKENS)


def _is_support_file(path: Path, rel_path: str) -> bool:
    if path.suffix.lower() not in SUPPORT_SUFFIXES:
        return False
    try:
        if path.stat().st_size > 100_000:
            return False
    except OSError:
        return False
    normalized = rel_path.replace("\\", "/").lower()
    tokens = set(re.split(r"[^a-z0-9]+", normalized))
    return bool(tokens & {
        "prompt", "prompts", "ontology", "label", "labels", "readme",
        "docs", "doc", "config", "settings",
        # Release and licensing notes are the material a publication or
        # open-source claim rests on; without them that claim has no file.
        "license", "licence", "notice", "copying",
    })


def html_module_sources(text: str) -> list[str]:
    """The modules a document loads, as written in its markup."""
    found: list[str] = []
    for pattern in _HTML_MODULE_REFERENCES:
        for match in pattern.finditer(text):
            value = match.group(1).strip()
            if value:
                found.append(value)
    return found


def _basename_key(value: str) -> str:
    cleaned = value.split("?", 1)[0].split("#", 1)[0].strip().lstrip("./").replace("\\", "/")
    return cleaned.rsplit("/", 1)[-1].casefold()


def _html_entry_reasons(
    text: str,
    *,
    available_names: set[str] | None = None,
) -> list[str]:
    """Why a document's markup makes it an entry point.

    ``available_names`` is the set of indexed file basenames when the scan has
    one; a reference to a name the repository does not hold (a CDN URL, another
    package) then marks nothing. Without it, a same-repository reference is
    assumed and the reason names the module it loads.
    """
    reasons: list[str] = []
    for source in html_module_sources(text):
        if source.startswith(("http://", "https://", "//")):
            continue
        name = _basename_key(source)
        if not name:
            continue
        if available_names is not None and name not in available_names:
            continue
        reasons.append(f"document loads module {source}")
    return reasons


def _entry_reasons(
    path: Path,
    is_config: bool,
    *,
    text: str | None = None,
    available_names: set[str] | None = None,
    max_read_bytes: int = 80_000,
) -> list[str]:
    if is_config:
        return []
    stem_tokens = set(re.split(r"[^a-z0-9]+", path.stem.lower()))
    reasons: list[str] = []
    # Documents and data dumps can carry entry-like names without being
    # executable entry points: "train_metrics.txt" would otherwise claim a
    # primary entry slot and be shown to the model as entry evidence.
    suffix = path.suffix.lower()
    if (
        suffix not in DATA_FILE_SUFFIXES
        and suffix not in SUPPORT_SUFFIXES
        and stem_tokens & ENTRY_NAME_TOKENS
    ):
        reasons.append("filename matches an entry-point name")
    # A worker is reached by construction, not by being a root.
    if reasons and any(marker in stem_tokens for marker in WORKER_NAME_MARKERS):
        reasons = []
    if suffix in HTML_ENTRY_SUFFIXES:
        # A document is an entry because of the module it loads, or because its
        # own name says so -- a template/entry page keeps its name-based slot so
        # template include chains stay traceable. A plain, unnamed page that
        # loads nothing carries no entry status.
        markup = text
        if markup is None:
            markup = _read_bytes_prefix(path, max_read_bytes).decode("utf-8-sig", errors="replace")
        return [*reasons, *_html_entry_reasons(markup, available_names=available_names)]
    # Content patterns (def main, int main, FastAPI...) only make sense in
    # code files. Reading 80KB of every data dump in a data-heavy repo
    # (case6: 6050 .txt files) costs hundreds of MB of I/O for nothing.
    if path.suffix and path.suffix.lower() not in LANGUAGE_BY_EXTENSION:
        return reasons
    if text is None:
        text = _read_bytes_prefix(path, max_read_bytes).decode("utf-8-sig", errors="replace")
    for pattern in ENTRY_CONTENT_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            reasons.append(f"content matches entry pattern: {pattern}")
    return reasons


def _entry_kind(
    rel_path: str,
    path: Path,
    entry_reasons: list[str],
    is_config: bool,
) -> str:
    if is_config or not entry_reasons:
        return ""
    if any(marker in set(re.split(r"[^a-z0-9]+", path.stem.lower()))
           for marker in WORKER_NAME_MARKERS):
        # A worker is reached by construction, never by being an application
        # root; treating it as one made its whole subtree look live.
        return "worker"
    normalized = rel_path.replace("\\", "/").lower()
    stem_tokens = set(re.split(r"[^a-z0-9]+", path.stem.lower()))
    primary_stems = {
        "main", "app", "server", "train", "inference", "infer", "run",
        "pipeline", "predict", "evaluate", "eval", "experiment", "cli",
    }
    if stem_tokens & primary_stems:
        return "primary"
    if any(marker in normalized for marker in ("/cmd/", "/bin/", "src/main.", "src/server")):
        return "primary"
    return "secondary"


def _is_core_candidate(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/").lower()
    tokens = set(re.split(r"[^a-z0-9]+", normalized))
    return bool(tokens & CORE_MODULE_TOKENS)


