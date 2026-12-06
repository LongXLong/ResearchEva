"""Target-scoped certificates, separate from whole-graph binding completeness."""
from __future__ import annotations

from collections import Counter
import posixpath
import re

from .parsers import expr_text


PASSIVE_LANGUAGES = {'', 'CSS', 'JSON', 'YAML', 'TOML', 'XML', 'Markdown'}
ACTIVATION_CONFIGS = {'package.json', 'pyproject.toml', 'setup.cfg', 'setup.py',
                      'tsconfig.json', 'jsconfig.json', 'Cargo.toml', 'go.mod',
                      'AndroidManifest.xml', 'build.gradle', 'build.gradle.kts'}


def scan_gaps(repository):
    """Keep source/activation gaps separate from ordinary data truncation."""
    coverage = repository.analysis_coverage
    files = repository.analysis_files
    metadata = repository.file_scan_metadata
    source, data = {}, {}
    gap_paths = (set(coverage.get('parse_errors', {})) | set(coverage.get('truncated_files', []))
                 | {p for p, m in metadata.items() if m.get('read_error') or m.get('parse_error') or m.get('read_truncated')})
    for path in gap_paths:
        f = files.get(path, {})
        meta = metadata.get(path, {})
        lang = f.get('language') or meta.get('language', '')
        if f.get('vendored_root') or meta.get('vendored_root') or repository.file_roles.get(path) == 'test':
            continue
        reasons = []
        if path in coverage.get('parse_errors', {}) or meta.get('parse_error'):
            reasons.append('parse_error')
        if meta.get('read_error'):
            reasons.append('read_error')
        if path in coverage.get('truncated_files', []) or meta.get('read_truncated'):
            reasons.append('truncated')
        relevant = (lang not in PASSIVE_LANGUAGES or posixpath.basename(path) in ACTIVATION_CONFIGS
                    or posixpath.splitext(path)[1] in {'.html', '.htm', '.sh', '.bash'})
        (source if relevant else data)[path] = reasons
    return source, data


def unreferenced_certificates(repository, components, keys, candidates, witness, uncertain):
    """Certify only unique named free functions with a complete reference inventory.

    Unknown calls elsewhere do not imply a reference to every local definition.
    A reference anywhere (including strings/comments), an export, reflection,
    a source gap, or an unproven module activation prevents this certificate.
    This proves absence of a project reference, not arbitrary external execution.
    """
    files = repository.analysis_files
    cov = repository.analysis_coverage
    if cov.get('omitted_components') or any('repository scan omitted' in s or 'unscanned symbols remain unknown' in s
                                           for s in repository.scan_limits):
        return {}
    owned = {p: f for p, f in files.items()
             if not f.get('vendored_root') and repository.file_roles.get(p) != 'test'}
    if any(posixpath.basename(p) in ACTIVATION_CONFIGS and (f.get('error') or f.get('truncated'))
           for p, f in owned.items()):
        return {}
    groups = {'Python': {'Python'}, 'JavaScript': {'JavaScript', 'TypeScript'}}
    result = {}
    active_files = {components[i].path for i in witness if components[i].kind in {'module', 'entry_block'}}
    uncertain_files = {components[i].path for i in uncertain if i in components and components[i].kind == 'module'}
    for family, languages in groups.items():
        pool = {p: f for p, f in owned.items() if f.get('language') in languages}
        if not pool or any(f.get('error') or f.get('truncated') or 'identifier_counts' not in f for f in pool.values()):
            continue
        # Missing/unparsed files cannot silently disappear from the inventory.
        if any(m.get('language') in languages and p not in pool and not m.get('vendored_root')
               and repository.file_roles.get(p) != 'test' for p, m in repository.file_scan_metadata.items()):
            continue
        counts = Counter()
        dynamic_files = set()
        dynamic_project = False
        exported_names = set()
        for p, f in pool.items():
            counts.update(f['identifier_counts'])
            for u in f.get('units', []):
                for e in u.get('exported_exprs', []):
                    exported_names.add(expr_text(e))
                for site in u.get('sites', []):
                    callee = expr_text(site['callee'])
                    args = site.get('args', [])
                    if callee in {'eval', 'exec', 'globals', 'locals', 'vars', 'dir'}:
                        dynamic_files.add(p)
                        dynamic_project |= family == 'Python'
                    if family == 'Python' and (callee in {'getattr', 'setattr', '__import__'} or callee.endswith('.__getattribute__')):
                        if len(args) < 2 or args[1].get('kind') != 'literal':
                            dynamic_project = True
            if family == 'Python' and any(n in f['identifier_counts'] for n in ('__dict__', '__getattr__', '__getattribute__')):
                dynamic_project = True
        if dynamic_project:
            continue
        for identifier in candidates:
            c = components[identifier]
            if c.path not in pool or c.path not in active_files or c.path in uncertain_files or c.path in dynamic_files:
                continue
            if c.kind != 'function' or c.owner or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', c.symbol):
                continue
            if counts[c.symbol] != 1 or c.symbol in exported_names or c.decorators:
                continue
            # Browser script globals may be referenced from HTML attributes.
            if family == 'JavaScript':
                root = next((u for u in pool[c.path].get('units', []) if u['symbol'] == ''), {})
                is_module = any(s['callee'].get('kind') == 'load' for s in root.get('sites', [])) or any(
                    n.startswith(('module.exports', 'exports.')) for n in root.get('bindings', {}))
                if not is_module or any(e['path'] == c.path and e.get('mode') == 'browser' for e in repository.entry_points):
                    continue
            result[keys[identifier]] = dict(rule='no_project_reference', scope='owned_language_sources',
                language_family=family, definition_path=c.path, definition_line=c.start_line,
                symbol=c.symbol, occurrence_count=1, inspected_files=sorted(pool),
                basis='Only the declaration names this function; module activation is confirmed; no export or dynamic namespace access.')
    return result
