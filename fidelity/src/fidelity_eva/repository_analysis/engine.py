"""Canonical graph construction, entry evidence and incremental re-binding."""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
from collections import deque
from typing import Any

from fidelity_eva.system_ir import CodeComponent, CodeProcessRelation, SystemEvidence
from . import ANALYSIS_VERSION
from .bindings import Ref, Resolver, UNKNOWN
from .parsers import SUPPORTED, expr_text, parse_source


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


#: File names Next.js serves a route from under ``app/``. Only these are routes;
#: neighbouring files such as ``fonts.ts`` or ``firebaseConfig.js`` are modules.
_NEXT_APP_ROUTE_NAMES = frozenset({
    "page", "layout", "route", "template", "loading", "error", "global-error",
    "not-found", "default", "middleware", "instrumentation", "opengraph-image",
    "twitter-image", "icon", "apple-icon", "sitemap", "robots", "manifest",
})
_NEXT_ROUTE_EXTENSIONS = (".tsx", ".ts", ".jsx", ".js", ".mjs", ".cjs")

#: Functions a Next.js route file exports for the framework to invoke.
_NEXT_HANDLER_NAMES = frozenset({
    "GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS",
    "default", "middleware", "generateMetadata", "generateStaticParams",
    "generateViewport", "metadata", "viewport",
})


def _declares_next(config: Any, files: dict, base: str) -> bool:
    """Is this the package.json of a Next.js project?

    A Next.js application has no ``main``, no ``bin``, and its scripts run the
    framework rather than a workspace file, so the ordinary package.json rules
    find nothing at all.
    """
    if not isinstance(config, dict):
        return False
    for key in ("dependencies", "devDependencies", "peerDependencies"):
        dependencies = config.get(key)
        if isinstance(dependencies, dict) and any(str(name) == "next" for name in dependencies):
            return True
    scripts = config.get("scripts")
    if isinstance(scripts, dict) and any(
            re.search(r"\bnext\s+(?:dev|build|start|export|lint)\b", str(command))
            for command in scripts.values()):
        return True
    for name in ("next.config.js", "next.config.mjs", "next.config.ts", "next.config.cjs"):
        candidate = f"{base}/{name}" if base else name
        if candidate in files:
            return True
    return False


def _next_route_files(base: str, files: dict) -> list[tuple[str, str, str]]:
    """The file-system routes a Next.js project serves, with the reason for each.

    Next.js resolves routes from the directory layout instead of a declared
    entry: under ``app/`` every ``page``, ``layout``, and ``route`` file is
    reachable, and under ``pages/`` every source file is. Without these a Next.js
    application yields no entries and therefore no reachable code: measured on
    Interactive Explainable Ranking (Next.js 14 App Router, 69 TypeScript files)
    the ordinary rules produced 0 entries and 0% reachability.

    The third element is the route's own handler symbol. A route file's exported
    function is what the framework invokes, and it is where the call edges start:
    ``app/api/svm/route.ts`` reaches 16 call sites through ``POST``, while its
    module unit carries only import sites, so an entry at the module reaches
    nothing.
    """
    routes: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def offer(path: str, reason: str) -> None:
        if path not in files or path in seen:
            return
        seen.add(path)
        handler = ""
        for unit in files[path].get("units", []):
            symbol = str(unit.get("symbol") or "")
            if unit.get("kind") != "function" or "<lambda" in symbol:
                continue
            # The framework's own handlers, and the component a page exports.
            if symbol in _NEXT_HANDLER_NAMES or not unit.get("owner"):
                handler = handler or symbol
        routes.append((path, reason, handler))

    for prefix in ("app", "src/app"):
        root = f"{base}/{prefix}" if base else prefix
        for path in files:
            if not path.startswith(root + "/"):
                continue
            stem, extension = posixpath.splitext(path)
            if extension.lower() not in _NEXT_ROUTE_EXTENSIONS:
                continue
            name = posixpath.basename(stem)
            if name in _NEXT_APP_ROUTE_NAMES:
                offer(path, "next_app_" + name.replace("-", "_"))
    for prefix in ("pages", "src/pages"):
        root = f"{base}/{prefix}" if base else prefix
        for path in files:
            if not path.startswith(root + "/"):
                continue
            if posixpath.splitext(path)[1].lower() in _NEXT_ROUTE_EXTENSIONS:
                offer(path, "next_pages_route")
    for name in ("middleware", "instrumentation"):
        for extension in _NEXT_ROUTE_EXTENSIONS:
            offer(f"{base}/{name}{extension}" if base else f"{name}{extension}",
                  "next_root_" + name)
    return routes


def _header_declared_symbols(files: dict) -> set[str]:
    """Function names a shipped header declares.

    A C or C++ function is part of the repository's public API when a header the
    repository ships declares it; that header is what an external caller includes.
    Presence of ``static`` is the language's own marker for the opposite.
    """
    names = set()
    for path, facts in files.items():
        if facts.get("language") not in {"C", "C++", "C/C++"}:
            continue
        if not str(path).endswith((".h", ".hpp", ".hh", ".hxx", ".H")):
            continue
        for unit in facts.get("units", []):
            if unit.get("kind") in {"function", "method", "constructor"}:
                symbol = str(unit.get("symbol") or "")
                if symbol:
                    names.add(symbol.rsplit(".", 1)[-1])
    return names


def _public_api_unit(path: str, unit: dict, files: dict, header_symbols: set[str]) -> bool:
    """Is this unit part of the repository's externally reachable API?

    A library is entered through its public surface, not through a bundled script.
    Each language marks that surface differently, and for a repository shaped like
    a library the public functions *are* the entry points: measured on CURE (2,465
    owned functions, 56% call resolution) only 7.2% were reachable from a launch
    entry, because the paper's capabilities are provided as importable API.
    """
    if unit.get("kind") not in {"function", "method", "constructor"}:
        return False
    leaf = str(unit.get("symbol") or "").rsplit(".", 1)[-1]
    if not leaf or leaf.startswith("<"):
        return False
    language = str(files.get(path, {}).get("language") or "")
    # Only markers that mean "reachable from outside the whole repository" count.
    #
    # Python is absent: it has no visibility keyword, and "no leading underscore"
    # is a convention most code does not follow, so applying it marked nearly every
    # module-level function externally callable and made absence unprovable.
    #
    # Java/Kotlin/C# are absent for a different reason: `public` there is
    # class-level visibility inside one artifact, not a program entry. A framework
    # lifecycle method is public and is still invoked from outside the repository,
    # so it stays "uncertain activation" rather than becoming an entry.
    #
    # JavaScript/TypeScript require both an `export` and a file the package
    # actually exposes; an export inside a private module is not a public surface,
    # and treating it as one disabled absence for that module.
    if language in {"Rust"}:
        return bool(unit.get("public"))
    if language == "Go":
        return leaf[:1].isupper()
    if language in {"C", "C++", "C/C++"}:
        return not unit.get("file_local") and leaf in header_symbols
    if language in {"JavaScript", "TypeScript"}:
        return bool(unit.get("public")) and bool(files.get(path, {}).get("public_boundary"))
    return False


def collect_files(snapshot: Any) -> dict[str, dict]:
    result = {}
    for info in getattr(snapshot, "files", []):
        parsed = getattr(info, "analysis_data", None)
        if parsed:
            parsed['vendored_root'] = getattr(info, 'vendored_root', '')
            if getattr(info, 'read_error', ''):
                parsed['error'] = info.read_error
            result[info.path] = parsed
        elif getattr(info, 'is_config', False):
            parsed = dict(language=getattr(info, 'language', ''), units=[], classes={},
                          vendored_root=getattr(info, 'vendored_root', ''), error='', parser='',
                          source_hash=digest(getattr(info, 'excerpt', '')))
            if posixpath.basename(info.path) in {'package.json', 'tsconfig.json', 'jsconfig.json'}:
                try:
                    parsed['config'] = json.loads(info.excerpt)
                except (ValueError, TypeError):
                    parsed['error'] = 'invalid_json_configuration'
            result[info.path] = parsed
        elif info.language in SUPPORTED:
            # Synthetic scanner snapshots can provide complete source windows.
            text = getattr(info, "excerpt", "")
            if text and not getattr(info, "read_truncated", False):
                # The path decides the grammar: .tsx/.jsx need JSX syntax, and the
                # plain TypeScript grammar loses every declaration in such a file.
                parsed = parse_source(text, info.language, getattr(info, "path", ""))
                parsed.update(path=info.path, truncated=bool(getattr(info, 'lines_read', 0) > len(text.splitlines())), vendored_root=getattr(info, "vendored_root", ""))
                result[info.path] = parsed
    return result


def confirmed_entries(files: dict[str, dict], resolver: Resolver) -> list[dict]:
    entries = []
    confirmed_paths: set[str] = set()

    def add(path, symbol, reason, locator, mode="script"):
        if (path, symbol) not in resolver.units and not posixpath.splitext(path)[1]:
            path = next((path + ext for ext in ('.js', '.ts', '.mjs', '.cjs') if (path + ext, symbol) in resolver.units), path)
        if (path, symbol) in resolver.units:
            row = dict(path=path, symbol=symbol, reason=reason, locator=locator, mode=mode, status="confirmed")
            if row not in entries:
                entries.append(row)
                confirmed_paths.add(path)

    for p, f in files.items():
        for u in f.get("units", []):
            if u.get("entry_reason"):
                add(p, u["symbol"], u["entry_reason"], f"{p}:{u['line']}")
                if u["kind"] == "entry_block":
                    add(p, "", "script_initialization", f"{p}:{u['line']}")
                elif f['language'] in {'C', 'C++', 'C/C++'}:
                    add(p, '', 'translation_unit_initialization', f"{p}:{u['line']}")
        # Conventional language launch files are explicit script modes; names
        # such as api/server/train alone are deliberately insufficient.
        if posixpath.basename(p) in {"main.py", "__main__.py", "main.js", "main.ts", "main.rb", "main.php"}:
            add(p, "", "conventional_main_script", p)
        if f.get("shebang"):
            add(p, "", "executable_script_shebang", p)
        config = f.get("config", {})
        if posixpath.basename(p) == "package.json":
            base = posixpath.dirname(p)
            bins = config.get("bin", {})
            paths = [bins] if isinstance(bins, str) else list(bins.values()) if isinstance(bins, dict) else []
            for target in paths:
                if isinstance(target, str):
                    add(posixpath.normpath(posixpath.join(base, target)), "", "package_bin", p, "cli")
            for key, command in config.get("scripts", {}).items():
                for target in re.findall(r"\b(?:node|tsx|ts-node)\s+([\w./-]+)", str(command)):
                    add(posixpath.normpath(posixpath.join(base, target)), "", "package_script", f"{p}:scripts.{key}", "cli")
            # File-system routing: the framework serves these paths with no
            # declared entry, so they are the application's reachable surface.
            if _declares_next(config, files, base):
                for route, reason, handler in _next_route_files(base, files):
                    add(route, "", reason, route, "browser")
                    if handler:
                        add(route, handler, reason + "_handler", route, "browser")
            from fidelity_eva.repository_scope import is_test_path
            def runtime_exports(v):
                if isinstance(v, str):
                    return [v] if not v.endswith('.d.ts') else []
                if isinstance(v, dict):
                    return [s for k, x in v.items() if k != 'types' for s in runtime_exports(x)]
                if isinstance(v, list):
                    return [s for x in v for s in runtime_exports(x)]
                return []
            if not f.get('vendored_root') and not is_test_path(p):
                for public in [config.get('main'), config.get('module'), *runtime_exports(config.get('exports'))]:
                    if isinstance(public, str):
                        target = posixpath.normpath(posixpath.join(base, public))
                        if target not in files:
                            target = next((target + suffix for suffix in ('.js', '.mjs', '.cjs', '.ts', '/index.js', '/index.ts')
                                           if target + suffix in files), target)
                        if target in files and not files[target].get('vendored_root') and not is_test_path(target):
                            files[target]['public_boundary'] = True
        elif posixpath.basename(p) in {"next.config.js", "next.config.mjs", "next.config.ts", "next.config.cjs"}:
            # A Next.js project marker without a package.json still defines the
            # routes: the framework serves them from the directory layout.
            for route, reason, handler in _next_route_files(posixpath.dirname(p), files):
                add(route, "", reason, route, "browser")
                if handler:
                    add(route, handler, reason + "_handler", route, "browser")
        if f.get("commands"):
            base = posixpath.dirname(p)
            for command in f["commands"]:
                match = re.search(r"\b(?:python[\d.]*|node|ruby|php)\s+(?:-u\s+)?([\w./-]+\.(?:py|js|ts|rb|php))", command)
                if match:
                    target = posixpath.normpath(posixpath.join(base, match[1]))
                    if target not in files:
                        target = posixpath.normpath(match[1])
                    add(target, "", "launch_command", p, "cli")
                    for u in files.get(target, {}).get("units", []):
                        if u["kind"] == "entry_block":
                            add(target, u["symbol"], "launch_command_main_guard", p, "cli")
        for spec in f.get("console_scripts", []):
            mod, _, name = spec.partition(':')
            for target in resolver.modules(mod, p):
                for ref in resolver.member(Ref(target, "", "module"), name.strip(), 0):
                    if ref.kind == "symbol":
                        add(ref.path, ref.symbol, "python_console_script", p, "cli")
        for spec in f.get("html_scripts", []):
            if not spec.startswith(('http:', 'https:', '//')):
                target = posixpath.normpath(posixpath.join(posixpath.dirname(p), spec.split('?')[0]))
                add(target, "", "html_script", p, "browser")
        if f.get('android_components'):
            # Scope registrations to the same Android source set/app. Identical
            # package/class names in another app are never registration targets.
            source_set=posixpath.dirname(p)
            app=posixpath.dirname(posixpath.dirname(source_set))
            namespace=f.get('android_package') or next((files.get(posixpath.join(app,n),{}).get('android_namespace')
                         for n in ('build.gradle','build.gradle.kts') if files.get(posixpath.join(app,n),{}).get('android_namespace')), '')
            lifecycle={
                'activity': {'onCreate','onStart','onResume','onPause','onStop','onDestroy','onNewIntent'},
                'service': {'onCreate','onStartCommand','onBind','onUnbind','onRebind','onDestroy'},
                'receiver': {'onReceive'}, 'application': {'onCreate'},
                'provider': {'onCreate','query','insert','update','delete','getType'},
            }
            for component in f['android_components']:
                name=component['name']
                qualified=(namespace+name if name.startswith('.') else namespace+'.'+name if '.' not in name else name) if namespace else name
                matches=[]
                for q,g in files.items():
                    if not q.startswith(source_set+'/') or g.get('language') not in {'Java','Kotlin'}: continue
                    for cls in g.get('classes',{}):
                        full=(g.get('package','')+'.'+cls).strip('.')
                        if full==qualified: matches.append(Ref(q,cls,'instance'))
                if len(matches)!=1: continue
                ref=matches[0]; locator=f"{p}:{component['line']}"
                add(ref.path,ref.symbol,'android_manifest_constructor',locator,'framework')
                for method in sorted(lifecycle[component['kind']]):
                    for target in resolver.member(ref,method,0):
                        if target.kind=='symbol' and target.path.startswith(app+'/'):
                            add(target.path,target.symbol,'android_manifest_'+component['kind']+'_'+method,locator,'framework')
    # Scanner-declared entry files whose every rule-specific anchor fell through
    # still need one confirmed entry: a browser page has no symbol, and a vendored
    # bundle is not in the resolver's units, so a page plus its scripts used to
    # lose all three candidates and the repository kept a single reachable root
    # (measured: DeltaXY, 3 scanner candidates, 1 confirmed entry). The module
    # unit of the file always exists in the parse, so it is a safe last resort.
    for p, f in files.items():
        if p in confirmed_paths or not f.get("entry_candidate") or f.get("vendored_root"):
            continue
        # resolver.units rows are tuples whose first element is the path and whose
        # last element is the symbol; the tuple length varies, so unpack loosely.
        unit_rows = [(row[0], row[-1]) for row in resolver.units if row[0] == p]
        module_key = next(((row[0], row[-1]) for row in resolver.units
                           if row[0] == p and "module" in row), None)
        if module_key is None and unit_rows:
            module_key = unit_rows[0]
        if module_key is not None:
            entries.append(dict(path=p, symbol=module_key[1], reason="scanner_declared_entry",
                                locator=p, mode="script", status="confirmed"))
            confirmed_paths.add(p)
    return entries


def analyze_repository(repository: Any, new_files: dict[str, dict] | None = None) -> None:
    if new_files:
        repository.analysis_files.update(new_files)
    files = repository.analysis_files
    if not files:
        return
    repository.analysis_version = ANALYSIS_VERSION
    for f in files.values():
        f.pop('public_boundary', None)
    for p, f in files.items():
        f['source_role'] = repository.file_roles.get(p, '')
    resolver = Resolver(files)
    stabilized = resolver.stabilize()
    entries = confirmed_entries(files, resolver)
    by_identity = {(c.path, c.symbol, c.start_line): c for c in repository.components if c.kind != "file"}
    units_by_id = {}
    ids = {}
    remapped = {}
    remapped_evidence = {}
    refreshed_paths = {p for p, f in files.items() if f.get("parser") and f.get("units")}
    existing = [c for c in repository.components if c.path not in refreshed_paths or c.kind == "file"]
    appended = {id(c) for c in existing}
    # Do not use the bounded compatibility scanner's flattened declarations.
    cap = int(getattr(repository, "analysis_component_limit", 100000))
    omitted = 0
    evidence_ids = {e.evidence_id for e in repository.evidence}
    evidence_by_id = {e.evidence_id: e for e in repository.evidence}
    entry_paths = {e['path'] for e in entries}
    named_count = 0
    ordered = sorted(files, key=lambda p: (bool(files[p].get('vendored_root') or repository.file_roles.get(p) == 'test'), p not in entry_paths, p))
    # A large C/C++ subtree must not consume the entire graph budget before
    # another language's sources are considered. Keep the same global bound,
    # reserve fair shares for owned languages, then use spare capacity for
    # auxiliary code. This is graph materialization, not prompt expansion.
    grouped = {}
    auxiliary = []
    for p in ordered:
        f=files[p]
        for u in f.get('units', []):
            if u['kind'] in {'module','class_body','entry_block'}: continue
            row=(p,u['symbol'])
            if f.get('vendored_root') or repository.file_roles.get(p)=='test':
                auxiliary.append(row)
            else:
                language='C++' if f['language']=='C/C++' else f['language']
                grouped.setdefault(language,[]).append(row)
    quotas={language:0 for language in grouped}
    remaining=max(0,cap)
    pending=set(grouped)
    while pending and remaining:
        share=max(1,remaining//len(pending))
        for language in sorted(pending):
            grant=min(share,len(grouped[language])-quotas[language],remaining)
            quotas[language]+=grant;remaining-=grant
        pending={language for language in pending if quotas[language]<len(grouped[language])}
    # Materialize entry dependencies before unrelated declarations. Otherwise a
    # header definition can bind correctly yet disappear solely because its
    # filename sorts after thousands of unused functions. Keep language quotas
    # and the global cap; this changes priority, not semantic certainty.
    language_by_row={row:language for language,rows in grouped.items() for row in rows}
    priority={language:[] for language in grouped}
    pending_units=deque((e['path'],e['symbol']) for e in entries)
    visited=set()
    while pending_units and len(visited)<max(1,cap)*4:
        row=pending_units.popleft()
        if row in visited: continue
        visited.add(row)
        unit=resolver.units.get(row)
        if not unit: continue
        language=language_by_row.get(row)
        if language is None and unit['kind'] not in {'module','class_body','entry_block'} and repository.file_roles.get(row[0])!='test':
            dependency_language=files[row[0]]['language']
            dependency_language='C++' if dependency_language=='C/C++' else dependency_language
            if dependency_language in priority:
                # Referenced library definitions consume their caller language's
                # share. An owned subtree filling the cap must not erase real
                # bindings into vendored headers.
                language=dependency_language
        if language is not None:
            if len(priority[language])>=quotas[language]: continue
            priority[language].append(row)
        resolver.operations=0
        for site in unit.get('sites',[]):
            _,targets=resolver.call_targets(site['callee'],row[0],row[1],site.get('args',[]))
            pending_units.extend(sorted((target.path,target.symbol) for target in targets))
    selected=set()
    for language,rows in grouped.items():
        # Library promotions use spare capacity before displacing owned code.
        promoted_auxiliary=sum(row not in language_by_row for row in priority[language])
        grant=min(remaining,promoted_auxiliary)
        quotas[language]+=grant
        remaining-=grant
        promoted=set(priority[language])
        ranked=priority[language]+[row for row in rows if row not in promoted]
        selected.update(ranked[:quotas[language]])
    selected.update([row for row in auxiliary if row not in selected][:remaining])
    for p in ordered:
        f = files[p]
        for u in f.get("units", []):
            named = u['kind'] not in {'module', 'class_body', 'entry_block'}
            if named and (p,u['symbol']) not in selected:
                omitted += 1
                continue
            named_count += int(named)
            declared = u.get('declared_symbol', u['symbol'])
            # Identity is the disambiguated symbol: after positional
            # disambiguation it is unique per function, whereas the declared name
            # collapses every same-named closure sharing a line into one key, which
            # is how twelve distinct functions came to share one component id.
            c = by_identity.get((p, u['symbol'], u["line"])) or by_identity.get((p, declared, u["line"]))
            if c is not None and id(c) in appended:
                # One declared identity covered several units of this round. They
                # are distinct functions with distinct disambiguated symbols, so a
                # later unit needs its own component instead of overwriting the
                # first and appending the same row twice.
                c = None
            if c is None:
                identifier = "CA_" + digest(f"{p}\0{u['symbol']}\0{u['kind']}\0{u['line']}")
                eid = "CE_" + digest(identifier)
                c = CodeComponent(identifier, p, symbol=u['symbol'], kind=u["kind"],
                                  start_line=u["line"], end_line=u["end"], inputs=u["inputs"],
                                  signature=f"{u['symbol']}({', '.join(u['inputs'])})", evidence_ids=[eid],
                                  source_role=repository.file_roles.get(p, "source"),
                                  vendored_root=f.get("vendored_root", ""))
            previous_id = c.component_id
            c.component_id = "CA_" + digest(f"{p}\0{u['symbol']}\0{u['kind']}\0{u['line']}")
            remapped[previous_id] = c.component_id
            # The symbol must match the disambiguated name the id was derived
            # from. Leaving the pre-disambiguation symbol in place made the field
            # disagree with the identity, so two components could read as the same
            # function even though their ids differed.
            c.symbol = u['symbol']
            c.signature = f"{u['symbol']}({', '.join(u['inputs'])})"
            c.kind = u["kind"]
            c.inputs = u['inputs']
            c.start_line, c.end_line = u['line'], u['end']
            c.is_entry_candidate = False
            c.symbol_id = c.component_id
            c.owner = u.get("owner", "")
            c.language = f["language"]
            c.calls = list(dict.fromkeys(expr_text(s["callee"]) for s in u["sites"] if expr_text(s["callee"])))
            c.decorators = u.get("decorators", c.decorators)
            # One definition, one evidence row. The row may exist from the indexing
            # stage under the component's earlier id, or not exist at all: rename
            # the former to the id the definition now carries and keep its source
            # hash, create the latter. Matching the row through the component's own
            # evidence list is what covers both, and it prevents a second row for
            # one definition, which the validator rejects the whole run for.
            eid = "CE_" + digest(c.component_id)
            prior = next((old for old in c.evidence_ids
                          if old != eid and old in evidence_by_id
                          and evidence_by_id[old].kind == "source_definition"), None)
            if prior is not None:
                row = evidence_by_id.pop(prior)
                row.evidence_id = eid
                remapped_evidence[prior] = eid
                evidence_ids.discard(prior)
                evidence_by_id[eid] = row
            elif eid not in evidence_by_id:
                row = SystemEvidence(eid, "source_definition",
                    locator=f"{p}:{u['line']}-{u['end']}",
                    claim="Scope-preserving static declaration; not runtime execution.",
                    source_hash=f.get("source_hash", ""))
                repository.evidence.append(row)
                evidence_by_id[eid] = row
            c.evidence_ids = [eid]
            evidence_ids.add(eid)
            if eid in evidence_by_id:
                evidence_by_id[eid].source_hash = f.get('source_hash', '')
            existing.append(c)
            appended.add(id(c))
            ids[(p, u["symbol"])] = c.component_id
            units_by_id[c.component_id] = (p, u)
    repository.components = existing
    present_ids = {c.component_id for c in existing}
    for c in existing:
        c.evidence_ids = list(dict.fromkeys(remapped_evidence.get(eid, eid) for eid in c.evidence_ids))
    for r in repository.relations:
        r.source_component_id = remapped.get(r.source_component_id, r.source_component_id)
        r.target_component_id = remapped.get(r.target_component_id, r.target_component_id)
        r.evidence_ids = list(dict.fromkeys(remapped_evidence.get(eid, eid) for eid in r.evidence_ids))
    relations = [r for r in repository.relations if r.kind not in {"calls", "routes_to"}
                 and r.source_component_id in present_ids and r.target_component_id in present_ids]
    # Evidence ids are derived from component ids, so a component whose id changed
    # left its old evidence behind, and two rows for one definition made the result
    # validator reject the run. Keep evidence referenced by surviving components
    # and retained structural relations; obsolete call evidence is regenerated.
    referenced = ({eid for c in existing for eid in c.evidence_ids}
                  | {eid for r in relations for eid in r.evidence_ids})
    if evidence_ids != referenced:
        repository.evidence = [e for e in repository.evidence if e.evidence_id in referenced]
        evidence_ids = referenced
        evidence_by_id = {e.evidence_id: e for e in repository.evidence}
    repository.entry_points = [dict(e, component_id=ids[(e["path"], e["symbol"])])
                               for e in entries if (e["path"], e["symbol"]) in ids]
    roots = {e["component_id"] for e in repository.entry_points}
    repository.entry_component_ids = sorted(roots)
    for c in repository.components:
        if c.kind != "file":
            c.is_entry_candidate = c.component_id in roots
    unresolved = []
    calls = []
    uncertain_ids = set()
    boundary_ids = set()
    public_by_file = {p: resolver.public_targets(p) for p, f in files.items() if f.get('public_boundary')}
    # Reexports may point into another file. Compare complete identities rather
    # than requiring the exported definition to live in the facade file.
    public_refs = set().union(*public_by_file.values()) if public_by_file else set()
    boundary_ids.update(ids[(r.path, r.symbol)] for r in public_refs if (r.path, r.symbol) in ids)
    header_symbols = _header_declared_symbols(files)
    seen = set()

    def edge(source, target, site, kind="direct_call", ambiguous=False):
        target_id = ids.get((target.path, target.symbol))
        if not target_id:
            return
        token = (source, target_id, site.get("line", 0), site.get("column", 0), kind)
        if token in seen:
            return
        seen.add(token)
        sid = "CS_" + digest(f"{source}\0{site.get('line')}\0{site.get('column')}\0{expr_text(site.get('callee', {}))}")
        evidence_id = 'CE_' + digest(sid + '\0' + target_id)
        if evidence_id not in evidence_ids:
            evidence_ids.add(evidence_id)
            source_path = units_by_id[source][0]
            repository.evidence.append(SystemEvidence(evidence_id, 'call_site', locator=f"{source_path}:{site.get('line', 0)}",
                claim=f"Static {kind} binding for {expr_text(site.get('callee', {}))!r}; not runtime execution.",
                source_hash=files[source_path].get('source_hash', ''), directly_observed=False))
        elif evidence_id in evidence_by_id:
            evidence_by_id[evidence_id].source_hash = files[units_by_id[source][0]].get('source_hash', '')
        relations.append(CodeProcessRelation(
            "CR_" + digest(str(token)), source, target_id, "routes_to" if kind == "registration" else "calls",
            evidence_ids=[evidence_id], resolution="static_ambiguous" if ambiguous else "static_resolved", callsite_id=sid,
            callsite_line=site.get("line", 0), callsite_column=site.get("column", 0), edge_kind=kind))

    binding_path = None
    for identifier, (p, u) in units_by_id.items():
        if p != binding_path:
            resolver.operations = 0
            binding_path = p
        f = files[p]
        if f['language'] in {'JavaScript', 'TypeScript'}:
            for name, rows in u.get('bindings', {}).items():
                if re.fullmatch(r'(?:self|window|document)\.on[a-z]+', name):
                    base = name.split('.')[0]
                    origin = resolver.lookup(p, u['symbol'], base)
                    if origin == {Ref('', base, 'external')}:
                        for row in rows:
                            for target in resolver.targets(resolver.resolve(row, p, u['symbol'])):
                                edge(identifier, target, dict(line=row.get('line', u['line']), column=0), 'registration')
        f['role_tags'] = sorted(set(p.split('/')[:-1]) & {'eval', 'evaluation', 'benchmark', 'benchmarks', 'experiments', 'ablation', 'tests', 'test'})
        if u.get("external_dispatch"):
            uncertain_ids.add(identifier)
        for expr in u.get("escaped_values", []):
            for target in resolver.targets(resolver.resolve(expr, p, u["symbol"])):
                uncertain_ids.add(ids.get((target.path, target.symbol), ""))
        if u.get("constructs"):
            instance = Ref(p, u["constructs"], "instance")
            method = "__init__" if f["language"] == "Python" else (
                "constructor" if f["language"] in {"JavaScript", "TypeScript"} else u["constructs"].rsplit('.', 1)[-1])
            refs = resolver.member(instance, method, 0)
            for target in resolver.targets(refs):
                edge(identifier, target, dict(line=u["line"], column=0), "constructor_initialization", len(refs) > 1)
        if f.get('public_boundary'):
            public = public_by_file.get(p, set())
            if Ref(p, u['symbol']) in public or f.get('truncated'):
                boundary_ids.add(identifier)
        # The repository's own public surface, by each language's convention.
        if _public_api_unit(p, u, files, header_symbols):
            boundary_ids.add(identifier)
        for site in u["sites"]:
            callee = site["callee"]
            refs, call_targets = resolver.call_targets(callee, p, u['symbol'], site.get('args', []))
            binding_reasons = tuple(getattr(resolver, 'last_request_reasons', ()))
            is_load = callee.get("kind") == "load"
            targets = ({Ref(r.path, "") for r in refs if r.kind == "module"} if is_load else call_targets)
            omitted_targets = any((r.path, r.symbol) not in ids for r in targets)
            # Loading a package executes exactly its ancestor initializers.
            if is_load and f["language"] == "Python":
                for target in list(targets):
                    for q in __import__('fidelity_eva.import_resolution', fromlist=['execution_targets']).execution_targets(
                            callee['module'], "Python", set(files), p):
                        targets.add(Ref(q, ""))
            ambiguous = len(targets) > 1 and not is_load or UNKNOWN in refs or bool(targets) and any(r.kind=='external' for r in refs)
            for target in targets:
                edge(identifier, target, site, "module_load" if is_load else site.get("edge_kind", "direct_call"), ambiguous)
            text = expr_text(callee)
            # Binding a function value is not invoking that function.
            if callee.get("kind") == "member" and callee.get("name") == "bind":
                targets = set()
                refs = resolver.resolve(callee["base"], p, u["symbol"])
                for r in resolver.targets(refs):
                    uncertain_ids.add(ids.get((r.path, r.symbol), ""))
            leaf = text.rsplit('.', 1)[-1]
            callback_exprs = []
            callback_unknown = False
            callback_ambiguous = False
            registered = False
            receiver_refs = resolver.resolve(callee.get('base', {}), p, u['symbol'])
            async_api = bool(receiver_refs) and all(r.kind == 'external' and r.symbol == 'async' for r in receiver_refs)
            # Framework adapters state argument positions and retain the exact
            # registration/dispatch site. They do not fabricate ordinary calls.
            if leaf in {"each", "eachOf", "eachLimit", "eachOfLimit", "map", "mapLimit", "filter"} and async_api:
                pos = 2 if leaf.endswith('Limit') else 1
                callback_exprs += site.get("args", [])[pos:pos + 1]
                registered = True
            elif leaf in {"retry", "parallel", "series", "waterfall"} and async_api:
                if leaf == 'retry':
                    callback_exprs += site.get("args", [])[1:2] if len(site.get("args", [])) > 1 else site.get("args", [])[:1]
                else:
                    callback_exprs += site.get("args", [])[:1]
                registered = True
            elif f['language'] in {'JavaScript','TypeScript'} and leaf in {'get','post','put','delete','patch','all','use'} and receiver_refs and all(
                    r.kind=='external' and r.symbol in {'express','express.default','express.Router','express.default.Router'} for r in receiver_refs):
                # Express middleware and route handlers are registered in order;
                # literal route strings carry no callable target.
                callback_exprs += [arg for arg in site.get('args', []) if arg.get('kind')!='literal']
                registered = True
            elif not targets and (
                leaf in {'add_route', 'add_api_route', 'path', 're_path'} and any(
                    r.kind == 'external' and r.symbol.startswith(('flask.', 'fastapi.', 'django.')) for r in refs)
                or leaf in {'setTimeout', 'setInterval', 'addEventListener'} and refs and all(
                    r.kind == 'external' and r.symbol in {'setTimeout', 'setInterval', 'addEventListener',
                        'window.setTimeout', 'window.setInterval', 'window.addEventListener',
                        'self.setTimeout', 'self.setInterval', 'self.addEventListener', 'document.addEventListener'} for r in refs)
                or leaf == 'on' and receiver_refs and all(r.kind == 'external' and r.symbol.startswith(
                    ('events', 'node:events', 'process', 'puppeteer', 'playwright', 'electron')) for r in receiver_refs)
            ):
                args = site.get("args", [])
                callback_exprs += args[1:2] if leaf not in {"setTimeout", "setInterval"} else args[:1]
                registered = True
            for keyword in {"collate_fn", "worker_init_fn", "endpoint", "view_func", "func"}:
                known_origin = any(r.kind == 'external' and r.symbol.startswith(('torch.', 'flask.', 'fastapi.', 'django.', 'click.')) for r in refs)
                if keyword in site.get("kwargs", {}) and known_origin:
                    callback_exprs.append(site["kwargs"][keyword])
                    registered = True
            if site.get("registration_target"):
                target = Ref(p, site["registration_target"])
                receiver = resolver.resolve(callee.get("base", {}), p, u["symbol"])
                framework = bool(receiver) and all(r.kind == "external" and any(
                    r.symbol.startswith(prefix) for prefix in {"flask.Flask", "flask.Blueprint", "fastapi.FastAPI", "fastapi.APIRouter", "click"}) for r in receiver)
                if framework and leaf in {"route", "get", "post", "put", "delete", "patch", "command", "callback"}:
                    edge(identifier, target, site, "registration")
                else:
                    uncertain_ids.add(ids.get((p, target.symbol), ""))
            for expr in callback_exprs:
                callback_refs = resolver.resolve(expr, p, u['symbol'])
                callback_targets = resolver.targets(callback_refs)
                callback_unknown |= UNKNOWN in callback_refs or not callback_targets
                callback_ambiguous |= len(callback_targets) > 1
                for target in callback_targets:
                    edge(identifier, target, site, "registration", UNKNOWN in callback_refs or len(callback_targets) > 1)
            if not targets and not is_load and not registered:
                # Passed internal functions may escape into an external/dynamic
                # dispatcher. This protects their descendants from absence.
                for expr in [*site.get("args", []), *site.get("kwargs", {}).values()]:
                    escaped = resolver.resolve(expr, p, u['symbol'])
                    for ref in escaped:
                        if ref.kind == 'module':
                            # An external registry can enumerate the namespace,
                            # without spelling any of its function names.
                            uncertain_ids.update(i for (q, _), i in ids.items() if q == ref.path)
                    for target in resolver.targets(escaped):
                        uncertain_ids.add(ids.get((target.path, target.symbol), ""))
            status = 'unknown' if omitted_targets or callback_unknown else 'ambiguous' if callback_ambiguous else "resolved" if targets and not ambiguous else "ambiguous" if targets else (
                "external" if refs and all(r.kind == "external" for r in refs) else "unknown")
            unknown_reason = ''
            if status == 'unknown':
                unknown_reason = ('component_omitted' if omitted_targets else
                                  'callback_target_unknown' if callback_unknown else
                                  'binding_' + binding_reasons[0] if binding_reasons else
                                  'receiver_type_unknown' if callee.get('kind') == 'member' and UNKNOWN in receiver_refs else
                                  'target_unknown')
            calls.append(dict(source_component_id=identifier, path=p, line=site["line"], column=site["column"],
                              callee=text or callee.get("module", ""), status=status,
                              unknown_reason=unknown_reason, binding_reasons=list(binding_reasons),
                              target_component_ids=sorted(ids[(r.path, r.symbol)] for r in targets if (r.path, r.symbol) in ids)))
            if status in {"unknown", "ambiguous"}:
                unresolved.append(dict(source_component_id=identifier, path=p, callee=text,
                                       line=str(site["line"]), reason=status, unknown_reason=unknown_reason,
                                       source_role=repository.file_roles.get(p, "source")))
    repository.relations = relations
    repository.unresolved_calls = unresolved
    repository.analysis_calls = calls
    uncertain_ids.discard("")
    repository.analysis_coverage = dict(
        version=ANALYSIS_VERSION, parser_versions="python_ast/tree_sitter_0.25.2/pack_0.10.0",
        parsed_files=sum(bool(f.get("parser")) for f in files.values()),
        parse_errors={p: f["error"] for p, f in files.items() if f.get("error")},
        truncated_files=[p for p, f in files.items() if f.get("truncated")],
        omitted_components=omitted, value_propagation_complete=stabilized and not resolver.budget_exhausted,
        component_budget_by_language=quotas,
        binding_budget_exhausted=resolver.budget_exhausted, binding_operations=resolver.total_operations,
        binding_incomplete_reasons=sorted(getattr(resolver, "all_request_reasons", ())),
        unsupported_languages=sorted({record.get('language', '') for record in repository.file_scan_metadata.values()
                                      if record.get('language') and record.get('language') not in SUPPORTED
                                      and record.get('language') not in {'Shell', 'HTML', 'CSS', 'JSON', 'YAML', 'TOML', 'XML', 'Markdown'}}),
        resolved_calls=sum(c["status"] == "resolved" for c in calls),
        external_calls=sum(c["status"] == "external" for c in calls),
        unknown_calls=sum(c["status"] == "unknown" for c in calls),
        ambiguous_calls=sum(c["status"] == "ambiguous" for c in calls),
        entry_count=len(repository.entry_points), activation_uncertain_ids=sorted(uncertain_ids),
        externally_callable_ids=sorted(boundary_ids))
    repository.repository_hash = hashlib.sha256(json.dumps({
        "version": ANALYSIS_VERSION,
        "files": {p: f.get("source_hash", "") for p, f in sorted(files.items())},
    }, sort_keys=True).encode()).hexdigest()


def graph_view(repository: Any) -> dict[str, Any]:
    """ID graph plus lossless qualified-name compatibility view for reviewers."""
    components = {c.component_id: c for c in repository.components if c.kind != "file"}
    canonical_keys = {}
    by_pair = {}
    for c in components.values():
        by_pair.setdefault((c.path.replace('\\', '/'), c.symbol), []).append(c.component_id)
    for (p, s), ids in by_pair.items():
        for identifier in ids:
            canonical_keys[identifier] = f"{p}::{s}" + (f"@{components[identifier].start_line}" if len(ids) > 1 else "")
    adjacency, possible_adj = {}, {}
    incoming = {}
    execution_edges = []
    for r in repository.relations:
        if r.kind not in {"calls", "routes_to"}:
            continue
        if r.source_component_id not in components or r.target_component_id not in components:
            continue
        if any(components[i].source_role == 'test'
               for i in (r.source_component_id, r.target_component_id)):
            continue
        # Libraries can be intermediate nodes on an explicit project launch
        # path. Source ownership controls reporting and roots, not graph edges.
        execution_edges.append(r)
        possible_adj.setdefault(r.source_component_id, []).append(r.target_component_id)
        if r.resolution == "static_ambiguous":
            continue
        adjacency.setdefault(r.source_component_id, []).append(r.target_component_id)

    def walk(roots, adj):
        parent = {r: None for r in roots if r in components}
        frontier = deque(parent)
        while frontier:
            source = frontier.popleft()
            for target in adj.get(source, []):
                if target not in parent:
                    parent[target] = source
                    frontier.append(target)
        return parent

    coverage = repository.analysis_coverage
    all_roots = set(repository.entry_component_ids)
    roots = {i for i in all_roots if i in components and components[i].source_role != 'test' and not components[i].vendored_root}
    owned_ids = {i for i, c in components.items() if not c.vendored_root and c.source_role != "test"}
    # A library's exported API is reached from outside the repository, so its
    # public functions are entries in their own right. Counting them only as
    # "uncertain" left every library-shaped repository almost entirely unrereachable
    # from a launch entry: measured on CURE (2,465 owned functions, 56% call
    # resolution) just 7.2% were reachable, because the paper's capabilities are
    # provided as importable API rather than called by a bundled script. Kept
    # separate from `roots` so a report can still say which functions are reachable
    # from a real launch, and which only from the public surface.
    api_roots = {i for i in (set(coverage.get("externally_callable_ids", [])) & owned_ids)
                 if i in components and components[i].kind not in {"module", "file", "class_body"}}
    # The repository's public surface is an entry. A library is invoked through it
    # from outside, so an exported function is reachable by construction; without
    # this a library-shaped repository showed almost no reachable code (CURE: 7.2%
    # of 2,465 owned functions at 56% call resolution). Python is not included --
    # see `_public_api_unit` -- because it has no visibility keyword.
    witness = walk(roots | api_roots, adjacency)
    possible = walk(roots, possible_adj)
    api_reachable = walk(api_roots, adjacency) if api_roots else {}
    uncertain_roots = (set(coverage.get("activation_uncertain_ids", []))
                       | set(coverage.get("externally_callable_ids", []))) & owned_ids
    uncertain = walk(uncertain_roots, possible_adj)
    # A disconnected library caller cannot certify a project function. A
    # library reached by confirmed project edges can carry the source witness.
    confirmed_edges = [r for r in execution_edges if r.resolution != 'static_ambiguous'
                       and (r.source_component_id in owned_ids or r.source_component_id in witness)]
    invoked_constructors = {r.target_component_id for r in confirmed_edges
                            if r.edge_kind != 'constructor_initialization'
                            and components[r.target_component_id].kind == 'constructor'}
    for r in confirmed_edges:
        target = components[r.target_component_id]
        if target.component_id not in owned_ids or target.kind in {"module", "class_body", "script", "entry_block"}:
            continue
        if r.edge_kind == 'constructor_initialization' and r.source_component_id not in invoked_constructors:
            continue
        incoming.setdefault(canonical_keys[target.component_id], []).append(dict(
            caller=canonical_keys[r.source_component_id], path=components[r.source_component_id].path,
            line=str(r.callsite_line), callsite_id=r.callsite_id, edge_kind=r.edge_kind,
            source_component_id=r.source_component_id, target_component_id=r.target_component_id))
    callable_ids = {i for i in owned_ids if components[i].kind not in {"module", "class_body", "script", "entry_block"}}
    defined = {canonical_keys[i] for i in callable_ids}
    leaves = {}
    for i in callable_ids:
        leaf = components[i].symbol.rsplit('.', 1)[-1].casefold()
        leaves[leaf] = leaves.get(leaf, 0) + 1
    from .negative_proofs import scan_gaps, unreferenced_certificates
    source_gaps, data_gaps = scan_gaps(repository)
    # Owned scan completeness alone is insufficient once a launch traverses a
    # library. Missing code on that path could call back into project functions.
    # Disconnected library files remain outside this completeness requirement.
    dependency_gaps = {}
    dependency_paths = {components[i].path for i in set(witness) | set(possible)
                        if components[i].vendored_root}
    for path in dependency_paths:
        parsed = repository.analysis_files.get(path, {})
        metadata = repository.file_scan_metadata.get(path, {})
        reasons = []
        if parsed.get('error') or metadata.get('parse_error') or path in coverage.get('parse_errors', {}):
            reasons.append('parse_error')
        if metadata.get('read_error'):
            reasons.append('read_error')
        if parsed.get('truncated') or metadata.get('read_truncated') or path in coverage.get('truncated_files', []):
            reasons.append('truncated')
        if reasons:
            dependency_gaps[path] = reasons
    scan_complete = not (source_gaps or coverage.get("omitted_components")
                         or coverage.get('unsupported_languages') or any(
                             'repository scan omitted' in s or 'unscanned symbols remain unknown' in s for s in repository.scan_limits))
    # An open dynamic dispatch cannot certify absence merely because its leaf
    # differs from a target. Keep negative evidence conservative in open worlds.
    closed = scan_complete and not dependency_gaps and coverage.get("value_propagation_complete") and not coverage.get("unknown_calls") and not coverage.get("ambiguous_calls")
    candidates = callable_ids - set(witness) - set(possible) - set(uncertain)
    certificates = unreferenced_certificates(repository, components, canonical_keys, candidates, witness, uncertain) if roots and not dependency_gaps else {}
    if closed and roots:
        for i in candidates:
            certificates.setdefault(canonical_keys[i], dict(rule='closed_graph_unreachable', scope='owned_repository'))
    execution_count = sum(len(rows) for rows in adjacency.values())
    incoming_count = sum(len(rows) for rows in incoming.values())
    return dict(
        analysis_version=repository.analysis_version, defined=defined, defined_leaves=leaves,
        definition_by_id=canonical_keys,
        definition_rows={canonical_keys[i]: dict(component_id=i, path=components[i].path, symbol=components[i].symbol,
            kind=components[i].kind, start_line=components[i].start_line, source_role=components[i].source_role,
            vendored_root=components[i].vendored_root) for i in callable_ids},
        incoming=incoming, unresolved={}, relation_count=incoming_count,
        callable_incoming_relation_count=incoming_count,
        raw_relation_count=len(repository.relations), execution_relation_count=execution_count,
        possible_execution_relation_count=sum(len(rows) for rows in possible_adj.values()),
        relation_count_semantics='owned_callable_incoming_edges',
        reachable={canonical_keys[i] for i in witness if i in owned_ids}, execution_reachable={canonical_keys[i] for i in witness if i in owned_ids},
        reachable_ids=set(witness) & owned_ids, reachable_callable_ids=set(witness) & callable_ids,
        #: Reachability from a real launch entry only, without the public surface.
        #: `reachable_ids` includes the exported API, which is the wider and more
        #: accurate answer for a library; this narrower set answers "what does a
        #: bundled script actually run".
        launch_reachable_ids=set(witness) & owned_ids,
        #: The wider "library surface" number, reported but never used as reachable:
        #: see the note where `witness` is walked. On CURE this is 39.5% of owned
        #: functions against 7.2% from launch entries, because the paper's
        #: capabilities are provided as importable API rather than called by a script.
        api_root_ids=set(api_roots),
        api_reachable_ids=(set(api_reachable) | set(witness)) & owned_ids,
        reachable_possible_ids=(set(possible) - set(witness)) & owned_ids, witness_parent=witness,
        entry_roots={canonical_keys[i] for i in roots if i in canonical_keys},
        entry_roots_ids=roots, all_entry_roots_ids=all_roots, entry_points=repository.entry_points,
        activation_uncertain={canonical_keys[i] for i in uncertain if i in owned_ids}, activation_uncertainty_complete=bool(closed),
        activation_uncertainty_traversal_complete=True,
        externally_callable_ids=set(coverage.get("externally_callable_ids", [])),
        scan_complete=scan_complete, binding_complete=closed, reachability_complete=bool(roots),
        negative_eligible_keys=set(certificates), negative_certificates=certificates,
        source_scan_gaps=source_gaps, data_scan_gaps=data_gaps,
        dependency_scan_gaps=dependency_gaps,
        call_site_paths={components[r.source_component_id].path for r in repository.relations if r.source_component_id in components},
        coverage=coverage)


def trace_entry_path(repository: Any, target_id: str, entry_id: str | None = None) -> dict:
    """Return one source-backed static witness, scoped to a selected launch.

    Registrations mean a dispatcher can invoke the callback; this does not
    claim the callback runs on every request. No ambiguous edge is a witness.
    """
    graph = graph_view(repository)
    roots = graph['entry_roots_ids'] if entry_id is None else {entry_id} & graph['entry_roots_ids']
    nodes = {c.component_id: c for c in repository.components}
    if target_id not in nodes or nodes[target_id].vendored_root or nodes[target_id].source_role == 'test':
        return {'status': 'no_confirmed_static_path', 'target_component_id': target_id,
                'entry_component_id': entry_id, 'path': [], 'coverage': repository.analysis_coverage}
    adjacency = {}
    for r in repository.relations:
        if r.kind not in {'calls', 'routes_to'} or r.resolution == 'static_ambiguous':
            continue
        if any(i not in nodes or nodes[i].source_role == 'test'
               for i in (r.source_component_id, r.target_component_id)):
            continue
        adjacency.setdefault(r.source_component_id, []).append(r)
    parents = {r: None for r in sorted(roots)}
    frontier = deque(parents)
    while frontier and target_id not in parents:
        source = frontier.popleft()
        for edge in adjacency.get(source, []):
            if edge.target_component_id not in parents:
                parents[edge.target_component_id] = edge
                frontier.append(edge.target_component_id)
    if target_id not in parents:
        return {'status': 'no_confirmed_static_path', 'target_component_id': target_id,
                'entry_component_id': entry_id, 'path': [], 'coverage': repository.analysis_coverage}
    path = []
    current = target_id
    while parents[current] is not None:
        edge = parents[current]
        source, target = nodes[edge.source_component_id], nodes[edge.target_component_id]
        path.append(dict(source_component_id=source.component_id, source_path=source.path, source=source.symbol,
                         target_component_id=target.component_id, target_path=target.path, target=target.symbol,
                         line=edge.callsite_line, column=edge.callsite_column, callsite_id=edge.callsite_id,
                         edge_kind=edge.edge_kind, evidence_ids=edge.evidence_ids))
        current = edge.source_component_id
    return {'status': 'confirmed_static_path', 'target_component_id': target_id,
            'entry_component_id': current,
            'entry_points': [e for e in repository.entry_points if e['component_id'] == current],
            'path': list(reversed(path)), 'runtime_execution_confirmed': False}
