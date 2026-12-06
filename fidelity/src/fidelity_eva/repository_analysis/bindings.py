"""Language-aware lexical/import/receiver binding over serialized syntax facts."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import posixpath
import json
import hashlib
from typing import Any

from fidelity_eva import import_resolution
from .parsers import expr_text, value


@dataclass(frozen=True)
class Ref:
    path: str
    symbol: str
    kind: str = "symbol"


UNKNOWN = Ref("", "", "unknown")

#: Functions the C and C++ standard libraries, POSIX, and the usual Linux headers
#: declare. A repository contains no definition for any of them, so a call to one
#: is external evidence, never a missing implementation.
C_SYSTEM_FUNCTIONS = frozenset({
    # ISO C: stdio
    "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf", "vsnprintf",
    "scanf", "fscanf", "sscanf", "fopen", "fclose", "fread", "fwrite", "fseek",
    "ftell", "rewind", "fflush", "fgets", "fputs", "fputc", "fgetc", "puts",
    "putchar", "getchar", "perror", "remove", "rename", "tmpfile", "setvbuf",
    # ISO C: memory and strings
    "malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset", "memcmp",
    "memchr", "strlen", "strcpy", "strncpy", "strcat", "strncat", "strcmp",
    "strncmp", "strchr", "strrchr", "strstr", "strtok", "strdup", "strerror",
    "strspn", "strcspn", "strpbrk", "strcoll", "strxfrm",
    # ISO C: conversion, search, arithmetic, control
    "atoi", "atol", "atoll", "atof", "strtol", "strtoul", "strtoll", "strtoull",
    "strtod", "strtof", "qsort", "bsearch", "rand", "srand", "random", "abs",
    "labs", "llabs", "div", "ldiv", "exit", "abort", "atexit", "getenv", "setenv",
    "unsetenv", "system", "assert", "signal", "raise", "setjmp", "longjmp",
    # ISO C: time and locale
    "time", "clock", "difftime", "mktime", "localtime", "gmtime", "strftime",
    "setlocale", "localeconv", "clock_gettime", "gettimeofday", "nanosleep",
    "sleep", "usleep",
    # POSIX / Linux: files, descriptors, process
    "open", "close", "read", "write", "pread", "pwrite", "lseek", "ioctl", "fcntl",
    "stat", "fstat", "lstat", "unlink", "link", "symlink", "readlink", "mkdir",
    "rmdir", "chdir", "getcwd", "dup", "dup2", "pipe", "truncate", "ftruncate",
    "fsync", "sync", "fork", "execv", "execve", "execvp", "wait", "waitpid",
    "getpid", "getppid", "getuid", "geteuid", "getgid", "getegid", "kill", "raise",
    # POSIX / Linux: memory mapping, sockets, threads, synchronisation
    "mmap", "munmap", "mprotect", "msync", "brk", "sbrk", "posix_memalign",
    "aligned_alloc", "socket", "socketpair", "bind", "listen", "accept", "connect",
    "send", "recv", "sendto", "recvfrom", "sendmsg", "recvmsg", "shutdown",
    "setsockopt", "getsockopt", "getsockname", "getpeername", "select", "poll",
    "epoll_create", "epoll_create1", "epoll_ctl", "epoll_wait", "eventfd",
    "pthread_create", "pthread_join", "pthread_exit", "pthread_detach",
    "pthread_mutex_init", "pthread_mutex_lock", "pthread_mutex_unlock",
    "pthread_mutex_destroy", "pthread_cond_init", "pthread_cond_wait",
    "pthread_cond_signal", "pthread_cond_broadcast", "pthread_cond_destroy",
    "pthread_self", "sem_init", "sem_wait", "sem_post", "sem_destroy",
    "atomic_load", "atomic_store", "atomic_fetch_add", "atomic_exchange",
    # C++ standard library, commonly reached without a std:: qualifier
    "cout", "cerr", "cin", "clog", "endl", "flush", "getline", "to_string",
    "stoi", "stol", "stod", "stof", "move", "forward", "swap", "make_pair",
    "make_shared", "make_unique", "min", "max", "sort", "find", "accumulate",
    "static_cast", "dynamic_cast", "const_cast", "reinterpret_cast",
})


class Resolver:
    MAX_DEPTH = 24
    MAX_REFS = 32
    MAX_OPERATIONS = 300_000
    MAX_REQUEST_OPERATIONS = 4_096
    MAX_CACHE_ENTRIES = 30_000
    #: A dynamic language gives one parameter many runtime types, so a cap tuned
    #: for static ones saturates on ordinary code and then marks the whole run's
    #: binding incomplete. Measured on a Next.js project, the parameter cap was
    #: what set ``budget_exhausted`` after only 13,804 resolver operations —
    #: nowhere near the operation budget.
    DYNAMIC_LANGUAGE_REFS = 256
    DYNAMIC_LANGUAGES = frozenset({"JavaScript", "TypeScript", "Ruby", "PHP", "Python"})

    def _reference_cap(self, path: str) -> int:
        """How many distinct values one reference may hold, by the file's language."""
        language = str(self.files.get(path, {}).get("language", ""))
        return self.DYNAMIC_LANGUAGE_REFS if language in self.DYNAMIC_LANGUAGES else self.MAX_REFS

    def __init__(self, files: dict[str, dict]):
        self.files = files
        self.units = {(p, u["symbol"]): u for p, f in files.items() for u in f.get("units", [])}
        self.by_name: dict[tuple[str, str], list[Ref]] = {}
        self.free_functions = {}
        for (p, s), u in self.units.items():
            self.by_name.setdefault((p, u.get('declared_symbol', s)), []).append(Ref(p, s))
            if u['kind'] == 'function' and not u.get('owner'):
                self.free_functions.setdefault((files[p]['language'], u.get('declared_symbol', s)), set()).add(Ref(p, s))
        self.parameters: dict[tuple[str, str, str], set[Ref]] = {}
        self.cache: dict[tuple, set[Ref]] = {}
        self.active: set[tuple] = set()
        self.module_cache: dict[tuple[str, str], list[str]] = {}
        self.operations = 0
        self.total_operations = 0
        self.budget_exhausted = False
        #: Every incompleteness reason seen across all requests. The per-request
        #: set is cleared at each boundary, so without an aggregate the run only
        #: reports *that* binding was cut short, never which limit cut it.
        self.all_request_reasons: set[str] = set()
        self.incomplete_generation = 0
        self.request_depth = 0
        self.request_reasons: set[str] = set()
        self.last_request_reasons: tuple[str, ...] = ()
        self.last_request_truncated = False
        self.objects: dict[Ref, tuple[str, dict]] = {}
        self.header_users = None
        self.include_cache = {}
        self.inferred_include_targets = set()
        self.rust_implementation_members = None
        self.inferred_python_targets = set()
        self.python_launch_roots = {posixpath.dirname(p) for p,f in files.items()
                                    if f.get('language')=='Python' and any(u.get('entry_reason') for u in f.get('units',[]))}
        self.native_roots={}
        self.container_metadata={}
        self.build_configs={p:f for p,f in files.items() if f.get('native_build_context')}
        self.parameter_languages={files[p]['language'] for (p,_),u in self.units.items()
                                  if any(row.get('kind')=='parameter' for rows in u.get('bindings',{}).values() for row in rows)}

    def includes(self, path: str) -> set[str]:
        if path in self.include_cache:
            return self.include_cache[path]
        seen={path}; pending=[path]
        while pending and len(seen)<=512:
            current=pending.pop()
            for spec in self.files[current].get('imports',[]):
                for target in self.modules(spec,current):
                    if current in self.inferred_include_targets:
                        self.inferred_include_targets.add(target)
                    if target not in seen:
                        seen.add(target); pending.append(target)
        if pending:
            self.budget_exhausted=True
            self._mark_incomplete('include_cap')
        self.include_cache[path]=seen
        return seen

    def rust_modules(self, spec: str, path: str) -> list[str]:
        """Resolve declared crate roots/local Cargo paths, never leaf-name search."""
        known=set(self.files)
        parent=posixpath.dirname(path)
        while parent and posixpath.join(parent, 'Cargo.toml') not in known:
            parent=posixpath.dirname(parent)
        manifest=posixpath.join(parent, 'Cargo.toml')
        cfg=self.files.get(manifest, {}).get('cargo', {})
        source=posixpath.join(parent, 'src')
        parts=spec.split('::')
        def crate_root(directory, tail):
            cargo=self.files.get(posixpath.join(directory, 'Cargo.toml'), {}).get('cargo', {})
            if not tail:
                candidates=[posixpath.join(directory, cargo.get('lib', {}).get('path', 'src/lib.rs'))]
                return [p for p in candidates if p in known]
            stem=posixpath.join(directory, 'src', *tail)
            return [p for p in (stem+'.rs',stem+'/mod.rs') if p in known][:1]
        if parts[0]=='crate':
            return crate_root(parent,parts[1:])
        if parts[0] in {'self','super'}:
            # foo.rs owns foo/*; lib.rs/main.rs/mod.rs own their directory.
            directory=posixpath.dirname(path) if posixpath.basename(path) in {'lib.rs','main.rs','mod.rs'} else posixpath.splitext(path)[0]
            if parts[0]=='self': parts=parts[1:]
            while parts and parts[0]=='super':
                directory=posixpath.dirname(directory); parts=parts[1:]
            if not parts:
                candidates=[directory+'.rs',directory+'/mod.rs',directory+'/lib.rs']
            else:
                stem=posixpath.join(directory,*parts); candidates=[stem+'.rs',stem+'/mod.rs']
            return [p for p in candidates if p in known][:1]
        if parts[0]==cfg.get('package',{}).get('name','').replace('-','_'):
            return crate_root(parent,parts[1:])
        declarations=self.units.get((path,''),{}).get('bindings',{}).get(parts[0],[])
        for row in declarations:
            declared=row.get('module','')
            if row.get('kind')=='import' and not row.get('member') and declared.startswith('self::'):
                return self.rust_modules(declared+('::'+'::'.join(parts[1:]) if len(parts)>1 else ''),path)
        dependencies=cfg.get('dependencies',{})
        dep=next((v for k,v in dependencies.items() if k.replace('-','_')==parts[0]),None)
        if isinstance(dep,dict) and isinstance(dep.get('path'),str):
            directory=posixpath.normpath(posixpath.join(parent,dep['path']))
            return crate_root(directory,parts[1:])
        return []

    def modules(self, spec: str, path: str) -> list[str]:
        key = (spec, path)
        if key in self.module_cache:
            return self.module_cache[key]
        lang = self.files[path]["language"]
        if not lang and self.files[path].get('console_scripts'):
            lang='Python'
        known = set(self.files)
        found = self.rust_modules(spec, path) if lang=='Rust' else import_resolution.target_candidates(spec, lang, known, path)
        if lang in {'C','C++','C/C++'} and not found:
            from .context import include_roots
            if path not in self.native_roots:self.native_roots[path]=include_roots(self.build_configs,path)
            for root in self.native_roots[path]:
                candidate=posixpath.normpath(posixpath.join(root,spec))
                if candidate in known:found=[candidate];break
        if lang in {'C','C++','C/C++'} and not found and not spec.startswith(('/', '..')):
            # Conventional nested include roots supply candidates, not proof
            # of compiler flags. Never join headers by their leaf filename.
            parent=posixpath.dirname(path)
            candidates=[]
            while parent:
                candidate=posixpath.normpath(posixpath.join(parent,'include',spec))
                if candidate in known and candidate not in candidates:
                    candidates.append(candidate)
                parent=posixpath.dirname(parent)
            found=candidates
            self.inferred_include_targets.update(found)
        if lang=='Python' and spec and not spec.startswith('.'):
            parent=posixpath.dirname(path)
            while True:
                cfg=self.files.get(posixpath.join(parent,'pyproject.toml'))
                if cfg:
                    stem=spec.replace('.','/')
                    directories=cfg.get('python_source_dirs', ['src', '.'])
                    local=[posixpath.normpath(posixpath.join(parent,d,stem)+suffix)
                           for d in directories for suffix in ('/__init__.py','.py')]
                    found=next(([p] for p in local if p in known), found)
                    break
                if not parent: break
                parent=posixpath.dirname(parent)
        if lang == "Python" and spec and not spec.startswith('.') and not found:
            import sys
            # Search ancestor launch roots using the full module path only.
            # A root without launch evidence supplies ambiguous candidates.
            parent = posixpath.dirname(path)
            while parent and spec.split('.')[0] not in sys.stdlib_module_names:
                stem=posixpath.join(parent,spec.replace('.','/'))
                candidates=[p for p in (stem+'/__init__.py',stem+'.py') if p in known]
                if candidates:
                    found=candidates[:1]
                    direct_script = parent == posixpath.dirname(path) and parent+'/__init__.py' not in known
                    if parent not in self.python_launch_roots and not direct_script:
                        self.inferred_python_targets.update(found)
                    break
                parent=posixpath.dirname(parent)
        if lang in {'JavaScript', 'TypeScript'} and not found:
            def candidate(stem):
                for ext in ('', '.ts', '.tsx', '.js', '.mjs', '.cjs', '/index.ts', '/index.js'):
                    p = posixpath.normpath(stem + ext)
                    if p in known and self.files[p].get('units'):
                        return [p]
                return []
            if spec.startswith('.'):
                directory = posixpath.normpath(posixpath.join(posixpath.dirname(path), spec))
                pkg = self.files.get(directory + '/package.json', {}).get('config', {})
                if isinstance(pkg.get('main'), str):
                    found = candidate(posixpath.join(directory, pkg['main']))
            else:
                # Resolve only project-declared paths and packages. Bare npm
                # names never fall back to unrelated same-name source files.
                ancestors = []
                parent = posixpath.dirname(path)
                while True:
                    ancestors.append(parent)
                    if not parent:
                        break
                    parent = posixpath.dirname(parent)
                for parent in ancestors:
                    cfg = next((self.files.get(posixpath.join(parent, name), {}).get('config')
                                for name in ('tsconfig.json', 'jsconfig.json') if posixpath.join(parent, name) in self.files), None)
                    if not cfg:
                        continue
                    opts = cfg.get('compilerOptions', {})
                    base = posixpath.join(parent, opts.get('baseUrl', '.'))
                    for pattern, replacements in opts.get('paths', {}).items():
                        pre, star, post = pattern.partition('*')
                        if (not star and spec != pattern) or (star and not (spec.startswith(pre) and spec.endswith(post))):
                            continue
                        middle = spec[len(pre):len(spec) - len(post) if post else None] if star else ''
                        for replacement in replacements:
                            found = candidate(posixpath.join(base, replacement.replace('*', middle)))
                            if found:
                                break
                        if found:
                            break
                    if not found and opts.get('baseUrl'):
                        found = candidate(posixpath.join(base, spec))
                    if found:
                        break
                if not found:
                    for p, f in self.files.items():
                        pkg = f.get('config', {})
                        name = pkg.get('name')
                        if not isinstance(name, str) or not (spec == name or spec.startswith(name + '/')):
                            continue
                        suffix = spec[len(name):].strip('/')
                        exports = pkg.get('exports', {})
                        target = exports if isinstance(exports, str) and not suffix else exports.get('./' + suffix if suffix else '.', '') if isinstance(exports, dict) else ''
                        if isinstance(target, dict):
                            target = next((target[k] for k in ('import', 'require', 'default') if isinstance(target.get(k), str)), '')
                        if not target:
                            target = suffix or pkg.get('main', 'index.js')
                        if isinstance(target, str):
                            found = candidate(posixpath.join(posixpath.dirname(p), target))
                        if found:
                            break
        if lang in {"Java", "Kotlin", "C#"} and not found:
            logical = spec.replace('.', '/')
            candidates = [p for p in known if p.endswith('/' + logical + '.java') or p == logical + '.java']
            if len(candidates) == 1:
                found = candidates
            if not found:
                found = [p for p, f in self.files.items() if f.get('package') == spec and f.get('language') == lang]
            found=[p for p in found if self.same_jvm_source_set(path,p)]
        if lang == "Go" and not found:
            # Only a declared local module prefix may bind an absolute Go import.
            manifests=[(p,f['go_module']) for p,f in self.files.items() if f.get('go_module')
                       and (not posixpath.dirname(p) or path.startswith(posixpath.dirname(p)+'/'))]
            manifest,module=max(manifests,key=lambda x:len(x[0]),default=('', ''))
            if module and (spec == module or spec.startswith(module + '/')):
                directory = posixpath.normpath(posixpath.join(posixpath.dirname(manifest),spec[len(module):].strip('/'))).strip('.')
                found = [p for p in known if posixpath.dirname(p) == directory and p.endswith('.go')]
        self.module_cache[key] = found
        return found

    @staticmethod
    def same_jvm_source_set(path: str, target: str) -> bool:
        # Android/Maven/Gradle source sets delimit independent applications.
        def root(p):
            import re
            m=re.search(r'^(.*?/)?src/(?:main|test|androidTest)/(?:java|kotlin)/',p)
            return m.group(0) if m else None
        a,b=root(path),root(target)
        return a==b if a or b else True

    def lookup(self, path: str, scope: str, name: str, depth=0, at_line=0) -> set[Ref]:
        if depth > self.MAX_DEPTH:
            self._mark_incomplete('depth')
            return {UNKNOWN}
        u = self.units.get((path, scope))
        if not u:
            return {UNKNOWN}
        redirect = u.get("redirects", {}).get(name)
        if redirect:
            return self.lookup(path, "" if redirect == "global" else (u.get("parent") or ""), name, depth + 1)
        rows = u["bindings"].get(name)
        if rows is not None:
            # Module initialization obeys assignment order. Function bodies
            # close over bindings, not the textual line of their declaration.
            selected = [r for r in rows if not at_line or not r.get("line") or r["line"] <= at_line]
            if selected:
                latest = max(r.get("line", 0) for r in selected)
                rows = [r for r in selected if r.get("line", 0) == latest]
                if any(r.get('branch_group') for r in rows):
                    group = rows[-1]['branch_group']
                    alternatives = [r for r in selected if r.get('branch_group') == group]
                    prior = [r for r in selected if r.get('line', 0) < group]
                    rows = alternatives
                    if len({r['branch_arm'] for r in alternatives}) < alternatives[-1]['branch_total']:
                        if prior:
                            before = max(r.get('line', 0) for r in prior)
                            rows += [r for r in prior if r.get('line', 0) == before]
                        else:
                            rows += [{'kind': 'unknown'}]
            else:
                return {UNKNOWN}
            refs: set[Ref] = set()
            for row in rows:
                if row["kind"] == "parameter":
                    default = u.get("defaults", {}).get(name)
                    actual = self.parameters.get((path, scope, name))
                    if actual is None:
                        actual = self.resolve(default, path, u.get("parent") or "", depth + 1) if default else {UNKNOWN}
                    annotation = row.get('annotation')
                    if UNKNOWN in actual and annotation and annotation.get('kind') != 'unknown':
                        declared = self.resolve(annotation, path, u.get('parent') or '', depth + 1)
                        actual = (actual - {UNKNOWN}) | declared
                    refs.update(actual)
                else:
                    refs.update(self.resolve(row, path, scope, depth + 1))
            return refs or {UNKNOWN}
        inherited_external = None
        if u.get("owner"):
            if name == "super":
                if self.files[path]['language']=='Python':
                    return {Ref('', 'super', 'external')}
                return self.bases(path, u["owner"], depth + 1)
            if self.files[path]["language"] in {"Java", "Kotlin", "C#", "C++", "C/C++", "PHP", "Ruby"}:
                member = self.member(Ref(path, u["owner"], "instance"), name, depth + 1)
                if member=={UNKNOWN} and self.files[path]['language'] in {'C++','C/C++'}:
                    enclosing=u['owner'].rsplit('.',1)[0] if '.' in u['owner'] else ''
                    while enclosing and member=={UNKNOWN}:
                        member=self.member(Ref(path,enclosing,'instance'),name,depth+1)
                        enclosing=enclosing.rsplit('.',1)[0] if '.' in enclosing else ''
                if member != {UNKNOWN} and any(r.kind != 'external' for r in member):
                    return member
                if member != {UNKNOWN}:
                    # An opaque base can have arbitrary members. It must not
                    # shadow a real lexical/import/package declaration.
                    inherited_external = member
        if self.files[path]['language'] in {'C++', 'C/C++'} and u['kind'] == 'module' and scope.startswith('<namespace:'):
            # A reopened namespace sees declarations from its included headers.
            # The member query stays within the exact namespace and include graph.
            visible = self.member(Ref(path, scope, 'namespace'), name, depth + 1)
            if visible != {UNKNOWN}:
                return visible
        if u.get("parent") is not None:
            lexical = self.lookup(path, u["parent"], name, depth + 1)
            return inherited_external if lexical == {UNKNOWN} and inherited_external else lexical
        # File-scope C-family declarations have language linkage, not arbitrary
        # cross-language names. Only a unique free function with that spelling.
        lang = self.files[path]["language"]
        wildcard = u.get('bindings', {}).get('*', [])
        wildcard_refs = set()
        for e in wildcard:
            for mod in self.modules(e.get('module', ''), path):
                exports = self.units.get((mod, ''), {}).get('bindings', {}).get('__all__', [])
                if lang == 'Python' and exports:
                    literal_names = {item.get('value') for row in exports if row.get('kind') in {'collection','container'}
                                     for item in row.get('items', []) if item.get('kind') == 'literal'}
                    if name not in literal_names:
                        continue
                wildcard_refs.update(self.member(Ref(mod, '', 'module'), name, depth + 1))
        wildcard_refs.discard(UNKNOWN)
        if wildcard_refs and not name.startswith('_'):
            return wildcard_refs
        if lang == 'Kotlin':
            same_package = {Ref(p, s) for (p, s), unit in self.units.items() if s == name and unit['kind'] == 'function'
                            and self.files[p].get('language') == lang
                            and self.files[p].get('package') == self.files[path].get('package')}
            if same_package:
                return same_package
        if lang in {"C", "C++", "C/C++", "Go"}:
            if lang=='Go':
                candidates={r for r in self.free_functions.get((lang,name),set()) if posixpath.dirname(r.path)==posixpath.dirname(path)}
            else:
                visible=self.includes(path)
                all_refs=set().union(*(self.free_functions.get((family,name),set()) for family in {'C','C++','C/C++'}))
                candidates={r for r in all_refs if r.path in visible}
                if not candidates:
                    declarations={p for p in visible if name in self.units.get((p,''),{}).get('declared_functions',[])}
                    # Link a header declaration only to implementations that
                    # include that same header. Unrelated same-name functions
                    # elsewhere are not proof of C/C++ linkage.
                    candidates={r for r in all_refs if not self.units[(r.path,r.symbol)].get('file_local')
                                and declarations & self.includes(r.path)}
            if candidates:
                return candidates
        if lang in {"C++", "C/C++", "Java", "Kotlin", "C#", "Go", "Rust"}:
            allowed = {path}
            if lang in {"C++", "C/C++"}:
                allowed.update(self.includes(path))
            elif lang in {"Java", "Kotlin", "C#", "Go"}:
                allowed.update(p for p, f in self.files.items() if f.get('package') == self.files[path].get('package')
                               and f.get('language') == lang and (lang not in {'Java','Kotlin'} or self.same_jvm_source_set(path,p)))
            refs = {Ref(p, name, 'class') for p in allowed if name in self.files[p].get('classes', {})}
            if refs:
                if any(r.path in self.inferred_include_targets for r in refs):
                    refs.add(UNKNOWN)
                return refs
            if lang in {'C++', 'C/C++'}:
                declared = {r for p in allowed - {path}
                            for row in self.units.get((p, ''), {}).get('bindings', {}).get(name, [])
                            for r in self.resolve(row, p, '', depth + 1)}
                if declared:
                    declared={Ref(path,r.symbol,'namespace') if r.kind=='namespace' else r for r in declared}
                    if any(r.path in self.inferred_include_targets for r in declared if r.kind!='namespace'):
                        declared.add(UNKNOWN)
                    return declared
        if name in __import__('builtins').__dict__ and lang == "Python":
            return {Ref("", name, "external")}
        if lang=='Rust':
            # Rust 2018 extern prelude exposes declared dependency crates even
            # without an explicit `use crate_name;` declaration.
            crates=self.modules(name,path)
            if crates:
                return {Ref(p,'','module') for p in crates}
        if lang in {'JavaScript', 'TypeScript'} and name in {'setTimeout', 'setInterval', 'addEventListener', 'self', 'window', 'document', 'process'}:
            return {Ref('', name, 'external')}
        if lang in {'C', 'C++', 'C/C++'} and name in C_SYSTEM_FUNCTIONS:
            # A call to a standard or POSIX function is external by construction:
            # its definition lives in a system header the repository does not
            # contain, so it can never be a missing implementation. Without this
            # branch every such call was counted "unknown": measured on a C
            # repository, 3,795 of 4,249 unresolved sites were libc calls.
            return {Ref('', name, 'external')}
        return {UNKNOWN}

    def bases(self, path: str, owner: str, depth: int) -> set[Ref]:
        cls = self.files.get(path, {}).get("classes", {}).get(owner, {})
        return {ref for expr in cls.get("bases", [])
                for ref in self.resolve(expr, path, cls.get("context", ""), depth + 1)}

    def rust_members(self) -> dict[tuple[str, str], set[tuple[str, str]]]:
        if self.rust_implementation_members is not None:
            return self.rust_implementation_members
        # Declaration indexing is independent of the depth/active expressions
        # of the call that first needs it. A separate resolver also prevents
        # incomplete declaration lookups from entering the caller's cache.
        index = Resolver(self.files)
        index.MAX_OPERATIONS = self.MAX_OPERATIONS
        index.MAX_REQUEST_OPERATIONS = self.MAX_REQUEST_OPERATIONS
        index.MAX_DEPTH = self.MAX_DEPTH
        index.parameters = self.parameters
        index.rust_implementation_members = {}  # No recursive index build.
        members: dict[tuple[str, str], set[tuple[str, str]]] = {}
        reasons = set()
        for path, facts in self.files.items():
            for impl in facts.get('implementations', []):
                refs = index.resolve(impl['target'], path, impl['context'])
                reasons.update(index.last_request_reasons)
                for target in refs:
                    if target.kind == 'class':
                        members.setdefault((target.path, target.symbol), set()).add((path, impl['owner']))
        self.total_operations += index.total_operations
        self.budget_exhausted |= index.budget_exhausted
        if reasons:
            for reason in reasons:
                self._mark_incomplete(reason)
        else:
            self.rust_implementation_members = members
        return members

    def member(self, ref: Ref, name: str, depth: int, *, builtin_class: bool = True) -> set[Ref]:
        if depth > self.MAX_DEPTH:
            self._mark_incomplete('depth')
            return {UNKNOWN}
        if ref.kind == "external":
            if len(ref.symbol) + len(name) > 512:
                self.budget_exhausted = True
                self._mark_incomplete('external_name_cap')
                return {UNKNOWN}
            return {Ref("", ref.symbol + '.' + name, "external")}
        if ref.kind == 'object':
            scope, members = self.objects.get(ref, ('', {}))
            return self.resolve(members.get(name, {}), ref.path, scope, depth + 1)
        if ref.kind == 'cpp_pointer':
            return {Ref('', 'standard_pointer.' + name, 'external')} if name in {'get', 'reset', 'release', 'swap', 'use_count', 'unique'} else {UNKNOWN}
        if ref.kind in {'container','mapping'} and self.files[ref.path]['language']=='Python':
            allowed={'append','extend','insert','pop','remove','clear','copy','count','index','add','discard','sort','reverse'} if ref.kind=='container' else {'get','items','values','keys','update','pop','setdefault','clear','copy'}
            return {Ref('','builtins.'+ref.kind+'.'+name,'external')} if name in allowed else {UNKNOWN}
        if ref.kind=='container' and self.files[ref.path]['language'] in {'C++','C/C++','Rust','Java'}:
            return {Ref('','standard_container.'+name,'external')} if name in {'size','len','empty','is_empty','push','push_back','pop','front','back','at','get','iter','iter_mut','into_iter','begin','end','iterator'} else {UNKNOWN}
        if ref.kind == 'namespace':
            if self.files[ref.path]['language'] in {'C++','C/C++'}:
                result=set()
                for p in self.includes(ref.path):
                    unit=self.units.get((p,ref.symbol))
                    if unit and name in unit.get('bindings',{}):
                        refs=self.lookup(p,ref.symbol,name,depth+1)
                        result.update(refs)
                        if p in self.inferred_include_targets:
                            result.add(UNKNOWN)
                return result or {UNKNOWN}
            return self.lookup(ref.path, ref.symbol, name, depth + 1)
        if ref.kind == "module":
            p = ref.path
            f = self.files[p]
            root = self.units.get((p, ""), {})
            bindings = root.get("bindings", {})
            for key in (name, "exports." + name, "module.exports." + name):
                if key in bindings:
                    return {r for e in bindings[key] for r in self.resolve(e, p, "", depth + 1)}
            if (p, name) in self.units:
                return {Ref(p, name)}
            # A from-package import can name an actual submodule.
            spec = '.' + name if f["language"] == "Python" else 'self::' + name if f['language']=='Rust' else './' + name
            found = self.modules(spec, p)
            return {Ref(q, "", "module") for q in found} or {UNKNOWN}
        if ref.kind in {"class", "instance"}:
            q = ref.symbol + '.' + name
            if self.files[ref.path]['language'] in {'C++','C/C++'}:
                nested={Ref(p,q,'class') for p in self.includes(ref.path) if q in self.files[p].get('classes',{})}
                if nested:
                    if any(r.path in self.inferred_include_targets for r in nested):nested.add(UNKNOWN)
                    return nested
            members = set(self.by_name.get((ref.path, q), []))
            if self.files[ref.path]['language']=='Rust':
                for p,owner in self.rust_members().get((ref.path,ref.symbol),set()):
                    members.update(self.by_name.get((p,owner+'.'+name),[]))
            if self.files[ref.path]['language'] in {'C++', 'C/C++'}:
                if self.header_users is None:
                    self.header_users = {}
                    for p, f in self.files.items():
                        if f['language'] in {'C++', 'C/C++'}:
                            for spec in f.get('imports', []):
                                for header in self.modules(spec, p):
                                    self.header_users.setdefault(header, set()).add(p)
                for p in self.header_users.get(ref.path, set()):
                    members.update(self.by_name.get((p, q), []))
            if members:
                return members
            cls = self.files[ref.path].get("classes", {}).get(ref.symbol, {})
            class_path = ref.path
            if not cls and self.files[ref.path]['language'] in {'C++', 'C/C++'}:
                declarations = [(p, self.files[p].get('classes', {}).get(ref.symbol))
                                for spec in self.files[ref.path].get('imports', []) for p in self.modules(spec, ref.path)]
                declarations = [(p, c) for p, c in declarations if c]
                if len(declarations) == 1:
                    class_path, cls = declarations[0]
            rows = cls.get("fields", {}).get(name, [])
            if rows:
                return {r for e in rows for r in self.resolve(e, class_path, e.get("context", cls.get("context", "")), depth + 1)}
            if builtin_class and name == '__class__' and ref.kind == 'instance' and self.files[ref.path]['language'] == 'Python':
                # An instance's builtin descriptor names its class, not a method
                # named __class__. Explicit members/assignments above take
                # precedence, and a class receiver does not name itself here.
                overridden = {r for base in self.bases(class_path, ref.symbol, depth + 1)
                              for r in self.member(base, name, depth + 1, builtin_class=False)}
                if overridden and overridden != {UNKNOWN}:
                    return overridden
                return {Ref(class_path, ref.symbol, 'class')}
            bases = self.bases(class_path, ref.symbol, depth + 1)
            return {r for base in bases for r in self.member(base, name, depth + 1, builtin_class=builtin_class)} or {UNKNOWN}
        return {UNKNOWN}

    def exports(self, path: str, depth: int) -> set[Ref]:
        for name in ("module.exports", "default"):
            rows = self.units.get((path, ""), {}).get("bindings", {}).get(name)
            if rows:
                return {ref for row in rows for ref in self.resolve(row, path, "", depth + 1)}
        return {Ref(path, "", "module")}

    def public_targets(self, path: str) -> set[Ref]:
        root = self.units.get((path, ''), {})
        exprs = list(root.get('exported_exprs', []))
        for key, rows in root.get('bindings', {}).items():
            if key in {'module.exports', 'default'} or key.startswith(('exports.', 'module.exports.')):
                exprs.extend(rows)
        refs = {r for e in exprs for r in self.resolve(e, path, '')}
        out = self.targets(refs)
        pending = list(refs)
        visited = set()
        while pending:
            r = pending.pop()
            if r in visited:
                continue
            visited.add(r)
            out.update(self.targets({r}))
            if r.kind == 'object':
                scope, members = self.objects.get(r, ('', {}))
                pending.extend(ref for e in members.values() for ref in self.resolve(e, r.path, scope))
            if r.kind == 'class':
                out.update(Ref(p, s) for (p, s), u in self.units.items() if p == r.path and u.get('owner') == r.symbol)
        return out

    def _mark_incomplete(self, reason: str):
        self.incomplete_generation += 1
        self.request_reasons.add(reason)

    @contextmanager
    def request(self):
        """Bound one query without letting earlier call sites consume its budget."""
        if not self.request_depth:
            self.operations = 0
            self.request_reasons = set()
        self.request_depth += 1
        try:
            yield
        finally:
            self.request_depth -= 1
            if not self.request_depth:
                self.last_request_reasons = tuple(sorted(self.request_reasons))
                self.last_request_truncated = bool(self.request_reasons)
                self.all_request_reasons |= self.request_reasons

    def resolve(self, expr: dict, path: str, scope: str, depth=0) -> set[Ref]:
        if not self.request_depth and not self.active:
            with self.request():
                return self.resolve(expr, path, scope, depth)
        if not expr:
            return {UNKNOWN}
        key = (path, scope, json.dumps(expr, sort_keys=True))
        # A result completed at a shallower depth remains valid when reused.
        # Cache hits and atomic declarations never need recursive expansion.
        if key in self.cache:
            return self.cache[key]
        if expr.get('kind') in {'unknown', 'parameter', 'literal', 'symbol', 'class', 'instance', 'namespace'}:
            result = self._resolve(expr, path, scope, 0)
            if len(self.cache) < self.MAX_CACHE_ENTRIES:
                self.cache[key] = result
            return result
        if depth > self.MAX_DEPTH:
            self._mark_incomplete('depth')
            return {UNKNOWN}
        if key in self.active:
            self._mark_incomplete('cycle')
            return {UNKNOWN}
        self.operations += 1
        self.total_operations += 1
        if self.operations > min(self.MAX_OPERATIONS, self.MAX_REQUEST_OPERATIONS):
            self.budget_exhausted = True
            self._mark_incomplete('budget')
            return {UNKNOWN}
        generation = self.incomplete_generation
        self.active.add(key)
        try:
            result = self._resolve(expr, path, scope, depth)
            reference_cap = self._reference_cap(path)
            if len(result) > reference_cap:
                self.budget_exhausted = True
                self._mark_incomplete('reference_cap')
                result = set(sorted(result, key=lambda r: (r.path, r.symbol, r.kind))[:reference_cap]) | {UNKNOWN}
            # Failed lookup is useful negative knowledge only when all branches
            # completed. A cycle/depth/budget cutoff must not poison later queries.
            if generation == self.incomplete_generation and len(self.cache) < self.MAX_CACHE_ENTRIES:
                self.cache[key] = result
            return result
        finally:
            self.active.remove(key)

    def _resolve(self, expr: dict, path: str, scope: str, depth=0) -> set[Ref]:
        if depth > self.MAX_DEPTH:
            return {UNKNOWN}
        kind = expr.get("kind")
        if kind in {"unknown", "parameter", "literal"}:
            return {UNKNOWN}
        if kind == "symbol":
            return set(self.by_name.get((path, expr['symbol']), [])) or {UNKNOWN}
        if kind=='context_enter':
            return self.resolve({'kind':'call','callee':{'kind':'member','base':expr['base'],'name':'__enter__'},'args':[]},path,scope,depth+1)
        if kind in {"class", "instance", "namespace"}:
            return {Ref(path, expr["symbol"], kind)}
        if kind == "name":
            return self.lookup(path, scope, expr["name"], depth + 1, expr.get("at_line", 0))
        if kind == 'annotated':
            actual=self.resolve(expr['actual'],path,scope,depth+1)
            declared=self.resolve(expr['annotation'],path,scope,depth+1)
            if declared=={UNKNOWN}:return actual
            if actual=={UNKNOWN}:return declared
            def derives(child,parent):
                pending=[child];seen=set()
                while pending and len(seen)<self.MAX_DEPTH:
                    ref=pending.pop();key=(ref.path,ref.symbol)
                    if key==(parent.path,parent.symbol):return True
                    if key in seen:continue
                    seen.add(key);pending.extend(self.bases(ref.path,ref.symbol,depth+1))
                return False
            refined=set()
            for ref in actual:
                if ref.kind in {'container','mapping'}:
                    refined.update({ref}if self.objects[ref][1]else declared)
                    continue
                if ref.kind!='instance':refined.update(declared);continue
                for annotation in declared:
                    if annotation.kind!='instance':refined.add(ref)
                    elif derives(ref,annotation):refined.add(ref)
                    elif derives(annotation,ref):refined.add(annotation)
                    else:refined.add(UNKNOWN)
            return refined or {UNKNOWN}
        if kind in {'container','mapping'}:
            ref=Ref(path,'<'+kind+':'+hashlib.sha256(json.dumps(expr,sort_keys=True).encode()).hexdigest()[:16]+':'+scope+'>',kind)
            self.objects[ref]=(scope,expr.get('items',[]) if kind=='container' else expr.get('entries',[]))
            self.container_metadata[ref]=expr
            return {ref}
        if kind=='slice':return self.resolve(expr['base'],path,scope,depth+1)
        if kind == 'element':
            result=set()
            base=expr['base'];index=expr.get('index')
            if base.get('kind')=='call' and index is not None and expr.get('iterate'):
                callee=self.resolve(base['callee'],path,scope,depth+1)
                arguments=base.get('args',[])
                if callee=={Ref('','zip','external')}and index<len(arguments):
                    return self.resolve({'kind':'element','base':arguments[index]},path,scope,depth+1)
                if callee=={Ref('','enumerate','external')}and index==1 and arguments:
                    return self.resolve({'kind':'element','base':arguments[0]},path,scope,depth+1)
            for ref in self.resolve(expr['base'],path,scope,depth+1):
                if ref.kind=='mapping':
                    context,entries=self.objects[ref];key=expr.get('key',{})
                    selected=[e for e in entries if key.get('kind')!='literal' or e['key'].get('kind')!='literal' or e['key'].get('value')==key.get('value')]
                    # Iterating a mapping yields its keys; subscription yields values.
                    result.update(r for e in selected for r in self.resolve(e['value'] if key else e['key'],ref.path,context,depth+1))
                    continue
                if ref.kind=='container':
                    context,items=self.objects[ref]
                    key=expr.get('key',{})
                    if isinstance(key.get('value'),int):index=key['value']
                    if index is not None and not self.container_metadata[ref].get('uniform'):
                        position=index if index>=0 else len(items)+index
                        items=items[position:position+1] if position>=0 else []
                    result.update(r for item in items for r in self.resolve(item,ref.path,context,depth+1))
                else:result.add(UNKNOWN)
            return result or {UNKNOWN}
        if kind == "typed":
            type_name=expr['name'].strip(':*& ')
            import re
            language=self.files[path]['language']
            generic=re.fullmatch(r'([\w:.]+)\s*<(.+)>',type_name)
            if generic:
                wrapper,payload=generic.groups();ordinary=False
                if language in {'C++', 'C/C++'} and wrapper in {'std::unique_ptr', 'std::shared_ptr'}:
                    level = 0
                    for i, char in enumerate(payload):
                        level += (char == '<') - (char == '>')
                        if char == ',' and level == 0:
                            payload = payload[:i]
                            break
                    ref = Ref(path, scope + ':' + type_name, 'cpp_pointer')
                    self.objects[ref] = (scope, {'kind': 'typed', 'name': payload.strip()})
                    return {ref}
                if language in {'C++','C/C++'}:ordinary=wrapper in {'std::vector','std::list','std::deque','std::array','std::set'}
                elif language=='Rust':ordinary=wrapper=='std::vec::Vec' or wrapper=='Vec' and self.lookup(path,scope,'Vec',depth+1)=={UNKNOWN}
                elif language=='Java':ordinary=wrapper in {'java.util.List','java.util.Set','java.util.Collection'} or self.lookup(path,scope,wrapper,depth+1) in [{Ref('',name,'external')} for name in ['java.util.List','java.util.Set','java.util.Collection']]
                if ordinary:
                    level=0
                    for i,char in enumerate(payload):
                        level+=(char=='<')-(char=='>')
                        if char==',' and level==0:payload=payload[:i];break
                    return self.resolve({'kind':'container','items':[{'kind':'typed','name':payload}],'uniform':True},path,scope,depth+1)
            if self.files[path]['language'] in {'C','C++','C/C++'}:
                import re
                type_name=re.sub(r'\b(?:const|volatile|struct|class|enum|union)\b','',type_name).strip(':*& ')
            if self.files[path]['language'] in {'Rust','Java'}:
                import re
                if self.files[path]['language']=='Rust':
                    wrapper=re.fullmatch(r'(Option|Result|std::option::Option|std::result::Result|anyhow::Result)\s*<(.+)>',type_name)
                    if wrapper and (wrapper[1].startswith(('std::','anyhow::')) or self.lookup(path,scope,wrapper[1],depth+1)=={UNKNOWN}):
                        inner=wrapper[2];level=0
                        for i,char in enumerate(inner):
                            level+=(char=='<')-(char=='>')
                            if char==',' and level==0:inner=inner[:i];break
                        ref=Ref(path,scope+':'+type_name,'rust_wrapper')
                        self.objects[ref]=(scope,{'kind':'typed','name':inner.strip()})
                        return {ref}
                # Resolve the declared generic receiver, never its type
                # arguments (Vec<Worker> is a Vec, not a Worker).
                previous=None
                while previous!=type_name:
                    previous=type_name
                    type_name=re.sub(r'<[^<>]*>','',type_name)
                if self.files[path]['language']=='Rust':
                    type_name=re.sub(r"^(?:'\w+\s+)?(?:mut\s+)?",'',type_name)
            parts = type_name.replace('::', '.').split('.')
            refs = self.lookup(path, scope, parts[0], depth + 1)
            for member in parts[1:]:
                refs = {r for base in refs for r in self.member(base, member, depth + 1)}
            if language in {'C++', 'C/C++'}:
                typed_refs = set()
                for ref in refs:
                    declaration = self.units.get((ref.path, ref.symbol), {})
                    owner = declaration.get('owner', '')
                    constructor = owner + '.' + owner.rsplit('.', 1)[-1] if owner else ''
                    if (ref.kind == 'symbol' and owner in self.files.get(ref.path, {}).get('classes', {})
                            and declaration.get('declared_symbol', ref.symbol) == constructor):
                        # C++ injects a class name into its own/inherited scope.
                        # In a type expression it denotes the class, even when
                        # ordinary member lookup finds its constructor body.
                        typed_refs.add(Ref(ref.path, owner, 'class'))
                    else:
                        typed_refs.add(ref)
                refs = typed_refs
            return {Ref(r.path, r.symbol, "instance") if r.kind == "class" else r for r in refs}
        if kind in {"import", "load"}:
            modules = self.modules(expr["module"], path)
            if self.files[path]["language"] in {"Java", "Kotlin", "C#"} and expr.get('member'):
                qualified = self.modules(expr['module'] + '.' + expr['member'], path)
                if qualified:
                    modules = qualified
            if not modules:
                member = expr.get("member", "")
                return {Ref("", expr["module"] + ('.' + member if member else ''), "external")}
            refs = {Ref(p, "", "module") for p in modules}
            member = expr.get("member", "")
            if member == "default":
                return {r for p in modules for r in self.exports(p, depth + 1)}
            if member and member != '*':
                targets={r for base in refs for r in self.member(base, member, depth + 1)}
                if any(p in self.inferred_python_targets for p in modules):targets.add(UNKNOWN)
                return targets
            if any(p in self.inferred_python_targets for p in modules):refs.add(UNKNOWN)
            return refs
        if kind == "member":
            text = expr_text(expr)
            bindings = self.units.get((path, scope), {}).get("bindings", {})
            if text in bindings:
                rows = bindings[text]
                return {r for row in rows for r in self.resolve(row, path, scope, depth + 1)}
            bases = self.resolve(expr['base'], path, scope, depth + 1)
            if expr.get('indirect') and self.files[path]['language'] in {'C++', 'C/C++'}:
                bases = {v for base in bases
                         for v in (self.resolve(self.objects[base][1], base.path, self.objects[base][0], depth + 1)
                                   if base.kind == 'cpp_pointer' else {base})}
            return {r for b in bases
                    for r in self.member(b, expr["name"], depth + 1)}
        if kind in {"call", "construct"}:
            callee = expr["callee"]
            txt = expr_text(callee)
            if txt=='super' and self.files[path]['language']=='Python' and self.resolve(callee,path,scope,depth+1)=={Ref('', 'super', 'external')}:
                # super() creates a dispatch proxy, not a base-class instance.
                owner=self.units.get((path,scope),{}).get('owner','')
                bases=self.bases(path,owner,depth+1)
                if expr.get('args'):
                    classes=self.resolve(expr['args'][0],path,scope,depth+1)
                    bases={r for cls in classes if cls.kind=='class' for r in self.bases(cls.path,cls.symbol,depth+1)} or {UNKNOWN}
                return {Ref(r.path,r.symbol,'instance') if r.kind=='class' else r for r in bases} or {UNKNOWN}
            if txt in {"require", "import"}:
                spec = expr.get("args", [{}])[0].get("value") if expr.get("args") else None
                found = self.modules(spec, path) if isinstance(spec, str) else []
                return {r for p in found for r in self.exports(p, depth + 1)} or {Ref("", str(spec), "external")}
            if callee.get("kind") == "member" and callee.get("name") in {"bind", "partial"}:
                return self.resolve(callee["base"], path, scope, depth + 1)
            targets = self.resolve(callee, path, scope, depth + 1)
            if self.files[path]['language'] in {'C++', 'C/C++'} and callee.get('kind') == 'member' and callee.get('name') == 'get' and not callee.get('indirect'):
                pointers = self.resolve(callee['base'], path, scope, depth + 1)
                if pointers and all(r.kind == 'cpp_pointer' for r in pointers):
                    return {v for r in pointers for v in self.resolve(self.objects[r][1], r.path, self.objects[r][0], depth + 1)} or {UNKNOWN}
            if self.files[path]['language'] in {'C++','C/C++','Rust','Java'} and callee.get('kind')=='member':
                bases=self.resolve(callee['base'],path,scope,depth+1)
                if bases and all(r.kind=='container' for r in bases):
                    if callee['name'] in {'iter','iter_mut','into_iter','iterator'}:return bases
                    if callee['name'] in {'front','back','at','get'} and self.files[path]['language']!='Rust':
                        return {v for r in bases for e in self.objects[r][1] for v in self.resolve(e,r.path,self.objects[r][0],depth+1)} or {UNKNOWN}
            if self.files[path]['language']=='Python' and callee.get('kind')=='member':
                bases=self.resolve(callee['base'],path,scope,depth+1);method=callee.get('name');args=expr.get('args',[])
                if bases and all(r.kind=='mapping' for r in bases) and method in {'get','values','keys','items'}:
                    result=set()
                    for r in bases:
                        context,entries=self.objects[r]
                        if method=='get':
                            key=args[0] if args else {};selected=[e for e in entries if key.get('kind')!='literal' or e['key'].get('kind')!='literal' or key.get('value')==e['key'].get('value')]
                            result.update(v for e in selected for v in self.resolve(e['value'],r.path,context,depth+1))
                            if len(args)>1:result.update(self.resolve(args[1],path,scope,depth+1))
                        else:
                            items=[{'kind':'container','items':[e['key'],e['value']],'tuple':True} if method=='items' else e['value'] if method=='values' else e['key'] for e in entries]
                            result.update(self.resolve({'kind':'container','items':items},r.path,context,depth+1))
                    return result or {UNKNOWN}
            if self.files[path]['language']=='Rust' and callee.get('kind')=='member' and callee.get('name') in {'unwrap','expect'}:
                bases=self.resolve(callee['base'],path,scope,depth+1)
                if bases and all(r.kind=='rust_wrapper' for r in bases):
                    return {v for r in bases for v in self.resolve(self.objects[r][1],r.path,self.objects[r][0],depth+1)}
            if self.files[path]['language']=='Python':
                args=expr.get('args',[])
                if targets=={Ref('','zip','external')}:
                    return self.resolve({'kind':'container','items':[{'kind':'container','items':[{'kind':'element','base':a} for a in args]}]},path,scope,depth+1)
                if targets=={Ref('','enumerate','external')} and args:
                    return self.resolve({'kind':'container','items':[{'kind':'container','items':[{'kind':'literal'},{'kind':'element','base':args[0]}]}]},path,scope,depth+1)
                if len(args)==1 and any(targets=={Ref('',name,'external')} for name in ['list','tuple','iter','reversed']):
                    return self.resolve(args[0],path,scope,depth+1)
            out: set[Ref] = set()
            for ref in targets:
                if ref.kind == "class":
                    out.add(Ref(ref.path, ref.symbol, "instance"))
                elif ref.kind == "external":
                    out.add(ref)
                elif ref.kind == "symbol":
                    u = self.units.get((ref.path, ref.symbol), {})
                    returned=set()
                    for e in u.get("returns", []):
                        returned.update(self.resolve(e, ref.path, ref.symbol, depth + 1))
                    annotation=u.get('return_annotation', {})
                    if (not returned or UNKNOWN in returned or all(r.kind == 'external' for r in returned)) and annotation.get('kind') not in {None, 'unknown'}:
                        annotation_scope=ref.symbol if self.files[ref.path]['language']=='Rust' else u.get('parent') or ''
                        declared = self.resolve(annotation, ref.path, annotation_scope, depth + 1)
                        if declared != {UNKNOWN}:
                            # Opaque library return values do not override an
                            # explicit repository-defined return type.
                            returned = {r for r in returned if r.kind != 'external' and r != UNKNOWN}
                            returned.update(declared)
                    out.update(returned)
            return out or {UNKNOWN}
        if kind == "collection":
            return {r for e in expr.get("items", []) for r in self.resolve(e, path, scope, depth + 1)} or {UNKNOWN}
        if kind == 'object':
            ref = Ref(path, scope + ':' + hashlib.sha256(json.dumps(expr, sort_keys=True).encode()).hexdigest()[:16], 'object')
            self.objects[ref] = (scope, expr.get('members', {}))
            return {ref}
        return {UNKNOWN}

    def targets(self, refs: set[Ref]) -> set[Ref]:
        out = set()
        for ref in refs:
            if ref.kind in {"symbol", "class"} and (ref.path, ref.symbol) in self.units:
                out.add(Ref(ref.path, ref.symbol))
            elif ref.kind == "module":
                for exported in self.exports(ref.path, 0):
                    if exported.kind == "symbol":
                        out.add(exported)
        return out

    def call_targets(self, expr: dict, path: str, scope: str, args: list) -> tuple[set[Ref], set[Ref]]:
        with self.request():
            return self._call_targets(expr, path, scope, args)

    def _call_targets(self, expr: dict, path: str, scope: str, args: list) -> tuple[set[Ref], set[Ref]]:
        refs = self.resolve(expr, path, scope)
        if self.files[path]['language']=='Python':
            dispatched=set()
            for ref in refs:
                if ref.kind!='instance':dispatched.add(ref);continue
                call=self.member(ref,'__call__',0)
                if call and all(r.kind=='external' and r.symbol in {'torch.nn.Module.__call__','torch.nn.modules.module.Module.__call__'} for r in call):
                    call=self.member(ref,'forward',0)
                dispatched.update(call)
            refs=dispatched or {UNKNOWN}
        targets = self.targets(refs)
        if len(targets) > 1:
            # Arity can disambiguate fixed signatures; equal-arity overloads
            # remain candidates until a type backend can bind them.
            compatible = set()
            for target in targets:
                u = self.units[(target.path, target.symbol)]
                count = len(u['inputs']) - (1 if u['inputs'] and u['inputs'][0] in {'self', 'cls'} else 0)
                if count == len(args) or u.get('constructs'):
                    compatible.add(target)
            if compatible:
                targets = compatible
        return refs, targets

    def propagate_arguments(self, path: str, scope: str, site: dict, target: Ref) -> bool:
        u = self.units.get((target.path, target.symbol))
        if not u:
            return False
        if u.get("constructs"):
            init = next((x for x in self.member(Ref(target.path, target.symbol, "instance"), "__init__", 0) if x.kind == "symbol"), None)
            if init:
                return self.propagate_arguments(path, scope, site, init)
        names = u["inputs"]
        if u["owner"] and names and names[0] in {"self", "cls"}:
            names = names[1:]
        changed = False
        arguments = dict(zip(names, site.get("args", [])))
        arguments.update(site.get("kwargs", {}))
        for name, expr in arguments.items():
            refs = self.resolve(expr, path, scope)
            key = (target.path, target.symbol, name)
            old = self.next_parameters.setdefault(key, set())
            size = len(old)
            if len(old | refs) > self._reference_cap(target.path):
                # One parameter accepting more values than the cap is a local
                # saturation, and it is recorded as such: the run was previously
                # reporting only "binding budget exhausted" with no reason, which
                # made this invisible for dynamic languages where a parameter
                # legitimately sees many types.
                self.budget_exhausted = True
                self._mark_incomplete('parameter_cap')
                old.add(UNKNOWN)
            else:
                old.update(refs)
            changed |= len(old) != size
        return changed

    def stabilize(self) -> bool:
        for _ in range(8):
            self.operations = 0
            self.cache.clear()
            self.next_parameters = {}
            previous_path=None
            for (path, scope), u in self.units.items():
                if self.files[path].get('vendored_root') or self.files[path].get('source_role') == 'test' or self.files[path]['language'] not in self.parameter_languages or self.files[path]['language'] in {'C','C++','C/C++','Rust'}:
                    continue
                if path!=previous_path:
                    self.operations=0
                    previous_path=path
                for site in u["sites"]:
                    if not site.get('args') and not site.get('kwargs'):continue
                    _, targets = self.call_targets(site['callee'], path, scope, site.get('args', []))
                    for target in targets:
                        if self.files[target.path].get('source_role') != 'test':
                            self.propagate_arguments(path, scope, site, target)
            changed = self.parameters != self.next_parameters
            self.parameters = self.next_parameters
            self.cache.clear()
            if not changed:
                return not self.budget_exhausted
        return False
