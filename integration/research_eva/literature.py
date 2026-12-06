"""Local scholarly-service configuration, encrypted keys and explicit network checks.

Scope notes kept true to what is actually implemented:

* Keys for OpenAlex / Semantic Scholar / IEEE are sealed with the same cipher
  as model credentials and are never returned to a browser in clear text.
* ``UNPAYWALL_EMAIL`` is a contact address (not a secret); it is still only
  echoed back to the local management page, never to anonymous readers.
* A saved-but-cleared key deliberately shadows the environment variable, so a
  user who clears a key in the UI does not silently fall back to an inherited
  ``OPENALEX_API_KEY`` etc.
* ``check()`` probes only the *selected* retrieval sources with fixed, small
  requests.  It never calls an LLM, never counts as a full-text guarantee, and
  never validates Unpaywall (the downloader resolves OA copies per paper).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from xml.etree import ElementTree

import requests

from . import storage as s, credentials

SOURCES = {'openalex': 'OpenAlex', 'semantic_scholar': 'Semantic Scholar', 'arxiv': 'arXiv', 'ieee': 'IEEE'}
KEY_ENV = {'openalex': 'OPENALEX_API_KEY', 'semantic_scholar': 'S2_API_KEY', 'ieee': 'IEEE_API_KEY'}
# Keep common retrieval sources enabled by default; IEEE requires a separate key and is opt-in.
DEFAULT_DATABASES = ['openalex', 'semantic_scholar', 'arxiv']

# save() and check_and_save() mutate the same single row; the lock serialises
# them so a finished network probe can never republish an older configuration.
_lock = threading.Lock()


def init():
    with s.connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS literature_settings (id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL)')


def _stored():
    init()
    with s.connect() as db:
        row = db.execute('SELECT config FROM literature_settings WHERE id=1').fetchone()
    try:
        value = json.loads(row['config']) if row else {}
    except json.JSONDecodeError:
        value = {}
    return value if isinstance(value, dict) else {}


def resolve():
    """Effective configuration for one new run: saved values first, then env."""
    saved = _stored()
    keys = {}
    origins = {}
    for source, env in KEY_ENV.items():
        entry = saved.get('keys', {}).get(source)
        if entry:
            keys[source] = credentials.unseal(bytes.fromhex(entry['sealed']), entry['cipher'])
            origins[source] = 'saved' if keys[source] else 'cleared'
        else:
            keys[source] = os.getenv(env, '').strip()
            origins[source] = 'environment' if keys[source] else 'anonymous'
    email_entry = saved.get('unpaywall_email_cleared')
    email = saved.get('unpaywall_email', '')
    email_origin = 'saved' if email else 'cleared' if email_entry else ('environment' if os.getenv('UNPAYWALL_EMAIL', '').strip() else 'unset')
    if not email and not email_entry:
        email = os.getenv('UNPAYWALL_EMAIL', '').strip()
    return {
        'databases': list(saved.get('databases') or DEFAULT_DATABASES),
        'start_year': int(saved.get('start_year') or 2018),
        'end_year': int(saved.get('end_year') or date.today().year),
        'unpaywall_email': email.strip(),
        'unpaywall_origin': email_origin,
        'keys': keys, 'key_origins': origins,
    }


def errors(config):
    """Static (offline) configuration problems; safe to call on every readiness poll."""
    result = []
    if 'ieee' in config['databases'] and not config['keys'].get('ieee'):
        result.append('IEEE retrieval requires an IEEE API key; configure it under Model connections > Literature services.')
    return result


def snapshot(config, *, captured=''):
    """Non-sensitive record of the literature facts one run actually used."""
    return {'recorded': True,
            'databases': list(config['databases']),
            'database_labels': [SOURCES[name] for name in config['databases']],
            'start_year': config['start_year'], 'end_year': config['end_year'],
            'unpaywall_enabled': bool(config['unpaywall_email']),
            'credentials': {name: {'key_set': bool(config['keys'].get(name)),
                                   'source': config['key_origins'].get(name, 'anonymous'),
                                   'source_label': _origin_label(config['key_origins'].get(name, 'anonymous'))}
                            for name in KEY_ENV},
            'effective_scope': 'Used for new landscape builds and frozen at run start; later changes do not affect active runs',
            'captured': captured}


def _origin_label(origin):
    return {'saved': 'Key saved in the interface', 'cleared': 'Cleared in the interface', 'environment': 'Backend environment settings',
            'anonymous': 'Not configured (anonymous access may be rate limited)', 'unset': 'Not provided'}.get(origin, origin)


def _signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def public():
    """Browser-safe view: key-set flags and origins only, never key values."""
    config = resolve()
    stored = _stored()
    check = stored.get('check')
    if stored.get('check_signature') != _signature(config):
        check = None
    return {'databases': list(config['databases']),
            'database_labels': [SOURCES[name] for name in config['databases']],
            'start_year': config['start_year'], 'end_year': config['end_year'],
            'unpaywall_email': config['unpaywall_email'],
            'unpaywall_origin': config['unpaywall_origin'],
            'unpaywall_enabled': bool(config['unpaywall_email']),
            'credentials': {name: {'key_set': bool(config['keys'].get(name)),
                                   'source': config['key_origins'].get(name, 'anonymous'),
                                   'source_label': _origin_label(config['key_origins'].get(name, 'anonymous'))}
                            for name in KEY_ENV},
            'errors': errors(config),
            'check': check,
            'network_status': 'checked' if check else 'not_checked',
            'notes': [
                'Literature service credentials are separate from LLM credentials. OpenAlex and Semantic Scholar keys are optional; IEEE requires its own API key.',
                'Without keys, access is anonymous and may be rate limited. API access does not guarantee full-text downloads, and keys do not grant access to paywalled articles.',
                'Saved keys are encrypted locally; the interface shows configuration status without revealing plaintext. Interface settings override environment variables; clearing a key does not restore an old environment value.',
                'Check literature services probes retrieval APIs only. Successful retrieval does not guarantee sufficient full text; actual builds determine availability.',
                'Changes apply to the next landscape build. Active and historical runs retain their own settings snapshots. Reusing a landscape does not repeat retrieval.',
            ]}


def save(body):
    """Validate and atomically store one complete configuration snapshot."""
    allowed = {'databases', 'start_year', 'end_year', 'unpaywall_email', 'keys', 'clear_keys', 'clear_unpaywall_email'}
    if not isinstance(body, dict) or set(body) - allowed:
        raise ValueError('Unknown literature service configuration fields')
    with _lock:
        saved = _stored()
        current = resolve()
        databases = body.get('databases', current['databases'])
        if not isinstance(databases, list) or not databases or any(x not in SOURCES for x in databases):
            raise ValueError('Select at least one supported literature source')
        try:
            start, end = int(body.get('start_year', current['start_year'])), int(body.get('end_year', current['end_year']))
        except (TypeError, ValueError):
            raise ValueError('Publication years must be integers') from None
        if not 1800 <= start <= end <= date.today().year:
            raise ValueError(f'Publication years must be between 1800 and {date.today().year}, with start no later than end')
        # Persist a cleared Unpaywall email across unrelated settings changes.
        # Do not restore an old environment email. Change this state only when the user explicitly
        # submits a new email, chooses Clear, or submits an empty value.
        saved_cleared = bool(saved.get('unpaywall_email_cleared'))
        explicit_email = body.get('unpaywall_email')
        if body.get('clear_unpaywall_email') is True:
            if str(explicit_email or '').strip():
                raise ValueError('Cannot both set and clear the Unpaywall email')
            email, cleared_email = '', True
        elif explicit_email is not None:
            email = str(explicit_email or '').strip()
            cleared_email = not email
            if email and (len(email) > 254 or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email)):
                raise ValueError('Enter a valid Unpaywall contact email, or leave empty to disable')
        else:
            email = current['unpaywall_email']
            cleared_email = saved_cleared
        incoming, clear = body.get('keys', {}), body.get('clear_keys', [])
        if not isinstance(incoming, dict) or set(incoming) - set(KEY_ENV) or not isinstance(clear, list) or any(k not in KEY_ENV for k in clear):
            raise ValueError('Unsupported literature credential field')
        keys = dict(saved.get('keys', {}))
        for source in KEY_ENV:
            value = incoming.get(source, '')
            if not isinstance(value, str) or len(value) > 4096 or any(ord(c) < 32 for c in value):
                raise ValueError('Invalid literature credential format')
            if source in clear and value.strip():
                raise ValueError('Cannot both replace and clear the same key')
            if value.strip() or source in clear:
                # Clearing stores an empty sealed value so the cleared state
                # shadows any inherited environment variable.
                sealed, cipher = credentials.seal(value.strip() if source not in clear else '')
                keys[source] = {'sealed': sealed.hex(), 'cipher': cipher}
        # Validate IEEE against the proposed values; never publish partial edits.
        ieee = keys.get('ieee')
        ieee_key = credentials.unseal(bytes.fromhex(ieee['sealed']), ieee['cipher']) if ieee else current['keys']['ieee']
        if 'ieee' in databases and not ieee_key:
            raise ValueError('An IEEE API key is required when IEEE is selected')
        payload = {'databases': list(dict.fromkeys(databases)), 'start_year': start, 'end_year': end,
                   'unpaywall_email': email, 'unpaywall_email_cleared': bool(cleared_email), 'keys': keys}
        with s.connect() as db:
            db.execute('INSERT OR REPLACE INTO literature_settings(id,config) VALUES(1,?)', (json.dumps(payload, ensure_ascii=False),))
    return public()


def child_environment(config):
    """Variables for the novelty child process.  Empty values are intentional:
    the worker turns them into removals so a cleared key never leaks from a
    stale inherited environment variable."""
    return {**{env: config['keys'].get(source, '') for source, env in KEY_ENV.items()},
            'UNPAYWALL_EMAIL': config['unpaywall_email']}


def _probe_url(source, default):
    """Test-only endpoint override.  Accepts only loopback http URLs supplied
    through RESEARCH_EVA_LIT_PROBE_URLS so acceptance suites can answer the
    probes locally; production behaviour is untouched."""
    raw = os.getenv('RESEARCH_EVA_LIT_PROBE_URLS', '')
    if not raw:
        return default
    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError:
        return default
    url = mapping.get(source) if isinstance(mapping, dict) else None
    if isinstance(url, str) and url.startswith('http://127.0.0.1'):
        return url
    return default


def _probe(source, config):
    """One fixed, small request per selected source. No LLM, no full-text check."""
    key = config['keys'].get(source, '')
    if source == 'ieee' and not key:
        return {'source': source, 'label': SOURCES[source], 'status': 'missing_key',
                'detail': 'IEEE requires a separate API key under Model connections > Literature services'}
    if source == 'openalex':
        url, params, headers = _probe_url(source, 'https://api.openalex.org/works'), {'search': 'machine learning', 'per-page': 1}, {'Authorization': f'Bearer {key}'} if key else {}
    elif source == 'semantic_scholar':
        url, params, headers = _probe_url(source, 'https://api.semanticscholar.org/graph/v1/paper/search'), {'query': 'machine learning', 'limit': 1, 'fields': 'title'}, {'x-api-key': key} if key else {}
    elif source == 'arxiv':
        url, params, headers = _probe_url(source, 'https://export.arxiv.org/api/query'), {'search_query': 'all:machine learning', 'max_results': 1}, {}
    else:
        url, params, headers = _probe_url(source, 'https://ieeexploreapi.ieee.org/api/v1/search/articles'), {'apikey': key, 'format': 'json', 'querytext': 'machine learning', 'max_records': 1}, {}
    try:
        # allow_redirects=False: the IEEE key travels in the query string and
        # must not be forwarded to whatever host a redirect points at.
        response = requests.get(url, params=params, headers=headers, timeout=(4, 8), allow_redirects=False)
        code = response.status_code
        if code in (401, 403):
            status, detail = 'authentication_failed', 'Authentication or access failed; check the key and service permissions'
        elif code == 429:
            status, detail = 'rate_limited', 'Service rate limited; retry later or configure a dedicated key'
        elif code == 404:
            status, detail = 'http_error', 'Service returned HTTP 404; the endpoint may have changed'
        elif code != 200:
            status, detail = 'http_error', f'Service returned HTTP {code}'
        else:
            if source == 'arxiv':
                root = ElementTree.fromstring(response.content)
                valid = root.tag == '{http://www.w3.org/2005/Atom}feed' and not any('api/errors' in (item.text or '') for item in root.iter('{http://www.w3.org/2005/Atom}id'))
            else:
                payload = response.json()
                field = {'openalex': 'results', 'semantic_scholar': 'data', 'ieee': 'articles'}[source]
                valid = isinstance(payload, dict) and isinstance(payload.get(field), list)
            # HTTP 200 alone proves nothing: require the documented result list.
            status, detail = ('available', 'Retrieval API reachable with a valid response structure; full-text access not tested') if valid else ('invalid_response', 'Response does not match the expected paper retrieval structure')
        return {'source': source, 'label': SOURCES[source], 'status': status, 'http_status': code, 'detail': detail}
    except requests.Timeout:
        return {'source': source, 'label': SOURCES[source], 'status': 'timeout', 'detail': 'Request timed out; check backend connectivity and retry'}
    except requests.RequestException:
        return {'source': source, 'label': SOURCES[source], 'status': 'network_error', 'detail': 'Connection failed; check backend network, proxy, or certificates'}
    except (ValueError, ElementTree.ParseError):
        return {'source': source, 'label': SOURCES[source], 'status': 'invalid_response', 'detail': 'Cannot parse the service response'}


def check(config=None):
    """Probe the selected retrieval sources. Returns a per-source report that
    never includes key values, URLs with credentials or raw response bodies."""
    config = config or resolve()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda source: _probe(source, config), config['databases']))
    available = [x for x in results if x['status'] == 'available']
    partial = bool(available) and len(available) < len(results)
    report = {'checked_at': s.now(),
              'available': bool(available),
              'partial': partial,
              'results': results,
              'scope': 'selected_search_sources_only',
              'unpaywall': {'enabled': bool(config['unpaywall_email']), 'checked': False},
              'note': 'Tests retrieval API reachability and response structure only; no LLM call, full-text download, email validation, or corpus-size verification. Success does not guarantee sufficient full text.'}
    if partial:
        report['warning'] = 'Only some selected sources are reachable, which may limit candidate coverage. Failed sources remain selected.'
    return report


def check_and_save():
    """User-triggered probe; stores the report only if the configuration did
    not change while the requests were in flight."""
    config = resolve()
    signature = _signature(config)
    report = check(config)
    with _lock:
        if _signature(resolve()) != signature:
            report['config_changed'] = True
            report['stored'] = False
            report['note'] += ' Settings changed during the check; result not saved. Run the check again.'
            return report
        init()
        with s.connect() as db:
            row = db.execute('SELECT config FROM literature_settings WHERE id=1').fetchone()
            try:
                saved = json.loads(row['config']) if row else {}
            except json.JSONDecodeError:
                saved = {}
            saved = saved if isinstance(saved, dict) else {}
            saved.update(check=report, check_signature=signature)
            db.execute('INSERT OR REPLACE INTO literature_settings(id,config) VALUES(1,?)', (json.dumps(saved, ensure_ascii=False),))
    report['stored'] = True
    return report
