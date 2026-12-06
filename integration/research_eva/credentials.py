"""Server-side model credential store.

A credential is a stable internal record ``(id, name, base_url, secret, active)``.
The secret is sealed at rest and is only decrypted inside the API/supervisor
process when a run is actually launched.  Nothing in this module ever returns
plaintext to a browser, and no public view carries the key value or its suffix.

Sealing:
* Windows: DPAPI (``CryptProtectData``), bound to the current user account.
* Other platforms: Fernet with a 0600 key file next to the database.

Both paths fail loudly.  If neither is available the store refuses to save a
credential instead of silently writing the key in clear text.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import stat
from ctypes import wintypes
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from . import storage as s

MAX_NAME = 60
MAX_URL = 500
MAX_MODEL = 200
MAX_MODELS = 20
MAX_CATALOG = 200
CATALOG_SOURCES = ("discovered", "manual")


# --------------------------------------------------------------------------
# sealing
# --------------------------------------------------------------------------

class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    blob = _Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, max(len(data), 1)),
                                        ctypes.POINTER(ctypes.c_char)))
    out = _Blob()
    if protect:
        fn = crypt32.CryptProtectData
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        ok = fn(ctypes.byref(blob), None, None, None, None, 0, ctypes.byref(out))
    else:
        fn = crypt32.CryptUnprotectData
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        ok = fn(ctypes.byref(blob), None, None, None, None, 0, ctypes.byref(out))
    if not ok:
        raise OSError(ctypes.get_last_error() or -1, "Windows DPAPI call failed")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def _key_file() -> Path:
    path = s.DATA / "secret.key"
    if not path.exists():
        from cryptography.fernet import Fernet
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(Fernet.generate_key())
        os.replace(tmp, path)
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
    return path


def _fernet():
    from cryptography.fernet import Fernet
    return Fernet(_key_file().read_bytes().strip())


def seal(value: str) -> tuple[bytes, str]:
    data = value.encode("utf-8")
    if os.name == "nt":
        try:
            return _dpapi(data, True), "dpapi"
        except OSError:
            pass
    try:
        return _fernet().encrypt(data), "fernet"
    except Exception as exc:  # pragma: no cover - only without a usable cipher
        raise ValueError("No local key-encryption backend is available; refusing plaintext credential storage") from exc


def unseal(blob: bytes, cipher: str) -> str:
    if not blob:
        return ""
    if cipher == "dpapi":
        return _dpapi(bytes(blob), False).decode("utf-8")
    if cipher == "fernet":
        return _fernet().decrypt(bytes(blob)).decode("utf-8")
    raise ValueError("Unknown credential sealing method: " + str(cipher))


# --------------------------------------------------------------------------
# validation / public views
# --------------------------------------------------------------------------

def safe_url(value: str) -> str:
    """Strip userinfo, query and fragment so an address can be shown safely."""
    if not value:
        return ""
    try:
        parts = urlsplit(value)
    except ValueError:
        return "[unparseable address]"
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        port = ""
    path = (parts.path or "").rstrip("/")
    if not parts.scheme and not host:
        return "[relative address hidden]"
    return urlunsplit((parts.scheme, host + port, path, "", "")) or "[empty address]"


def normalize_base_url(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Enter a model service endpoint")
    if len(raw) > MAX_URL:
        raise ValueError("Model service endpoint is too long")
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise ValueError("Cannot parse the model service endpoint") from exc
    if parts.scheme not in {"http", "https"}:
        raise ValueError("Model service endpoint must start with http:// or https://")
    if not parts.hostname:
        raise ValueError("Model service endpoint has no hostname")
    if parts.username or parts.password:
        raise ValueError("Model service endpoint cannot contain a username or password")
    if parts.query or parts.fragment:
        raise ValueError("Model service endpoint cannot contain query parameters or a fragment")
    return urlunsplit((parts.scheme, parts.netloc, (parts.path or "").rstrip("/"), "", ""))


def normalize_name(value: str) -> str:
    name = " ".join(str(value or "").split())
    if not name:
        raise ValueError("Enter a credential name")
    if len(name) > MAX_NAME:
        raise ValueError(f"Credential name must not exceed {MAX_NAME} characters")
    return name


def normalize_models(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [item for item in values.replace("\n", ",").split(",")]
    result = []
    for item in list(values)[:MAX_MODELS]:
        text = str(item or "").strip()
        if text and len(text) <= MAX_MODEL and text not in result:
            result.append(text)
    return result


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------

def init():
    with s.connect() as db:
        db.executescript('''CREATE TABLE IF NOT EXISTS model_credentials (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL,
            base_url TEXT NOT NULL, secret BLOB, cipher TEXT DEFAULT '',
            key_set INTEGER DEFAULT 0, models TEXT DEFAULT '[]',
            active INTEGER DEFAULT 1, created TEXT, updated TEXT, sort INTEGER DEFAULT 0);
          CREATE UNIQUE INDEX IF NOT EXISTS one_credential_name ON model_credentials(name_key);
          CREATE TABLE IF NOT EXISTS model_defaults (
            scope TEXT PRIMARY KEY, config TEXT NOT NULL, updated TEXT);''')
        # Columns added after the first release: a successful connectivity test is
        # tied to one address + key generation + model, so editing any of them
        # Invalidates the result instead of leaving a stale successful-test status.
        existing = {row["name"] for row in db.execute("PRAGMA table_info(model_credentials)")}
        for name, sql in (
            ("key_gen", "ALTER TABLE model_credentials ADD COLUMN key_gen INTEGER DEFAULT 0"),
            ("verified_model", "ALTER TABLE model_credentials ADD COLUMN verified_model TEXT DEFAULT ''"),
            ("verified_at", "ALTER TABLE model_credentials ADD COLUMN verified_at TEXT DEFAULT ''"),
            ("verified_url", "ALTER TABLE model_credentials ADD COLUMN verified_url TEXT DEFAULT ''"),
            ("verified_keygen", "ALTER TABLE model_credentials ADD COLUMN verified_keygen INTEGER DEFAULT 0"),
            # Model-catalog metadata: which address + key generation produced the
            # stored discovery, when, and how the last attempt ended.  A config
            # A change marks the saved catalog as needing refresh without erasing it.
            ("catalog_status", "ALTER TABLE model_credentials ADD COLUMN catalog_status TEXT DEFAULT ''"),
            ("catalog_at", "ALTER TABLE model_credentials ADD COLUMN catalog_at TEXT DEFAULT ''"),
            ("catalog_error", "ALTER TABLE model_credentials ADD COLUMN catalog_error TEXT DEFAULT ''"),
            ("catalog_base", "ALTER TABLE model_credentials ADD COLUMN catalog_base TEXT DEFAULT ''"),
            ("catalog_keygen", "ALTER TABLE model_credentials ADD COLUMN catalog_keygen INTEGER DEFAULT 0"),
        ):
            if name not in existing:
                db.execute(sql)
        # Per-connection model catalog.  “discovered” rows come from the remote
        # /models listing and are replaced wholesale on each successful refresh;
        # “manual” rows are user-entered IDs that survive every refresh.
        db.execute('''CREATE TABLE IF NOT EXISTS model_catalog (
            credential_id TEXT NOT NULL, model TEXT NOT NULL, source TEXT NOT NULL,
            added TEXT, PRIMARY KEY(credential_id, model));''')
        # One-off migration: models that predate the catalog table were hand-typed
        # candidates; they keep working as manual entries.
        for row in db.execute("SELECT id, models FROM model_credentials").fetchall():
            try:
                legacy = json.loads(row["models"] or "[]")
            except json.JSONDecodeError:
                legacy = []
            for model in legacy:
                if isinstance(model, str) and model.strip():
                    db.execute("INSERT OR IGNORE INTO model_catalog(credential_id,model,source,added) VALUES(?,?,'manual',?)",
                               (row["id"], model.strip(), s.now()))


_ready = {"path": None}


def ensure() -> None:
    """Create the schema once per (data directory, process) pair."""
    current = str(s.DATA.absolute())
    if _ready["path"] != current:
        init()
        _ready["path"] = current


def _catalog_rows(cid: str) -> list[dict]:
    ensure()
    with s.connect() as db:
        rows = db.execute("SELECT model, source, added FROM model_catalog WHERE credential_id=? "
                          "ORDER BY rowid LIMIT ?", (cid, MAX_CATALOG)).fetchall()
    return [{"model": row["model"], "source": row["source"], "added": row["added"]} for row in rows]


def _catalog_view(row) -> dict:
    """Browser-safe catalog state for one credential row.

    Effective status: “fresh” for the last successful listing, “failed” when the
    latest attempt errored (previous models are kept), and “stale” whenever the
    stored catalog was produced by a different address or key generation.
    """
    status = row["catalog_status"] or ""
    at = row["catalog_at"] or ""
    config_changed = at and ((row["catalog_base"] or "") != row["base_url"]
                             or int(row["catalog_keygen"] or 0) != int(row["key_gen"] or 0))
    if config_changed:
        status = "stale"
    return {
        "status": status,
        "fetched_at": at,
        "error": row["catalog_error"] or "",
        "models": _catalog_rows(row["id"]),
    }


def _row_view(row, *, include_secret_owner: bool = False) -> dict:
    models = []
    try:
        models = json.loads(row["models"] or "[]")
    except json.JSONDecodeError:
        models = []
    verified = None
    if row["verified_model"] and row["verified_url"] == row["base_url"] \
            and (row["verified_keygen"] or 0) == (row["key_gen"] or 0):
        verified = {"model": row["verified_model"], "at": row["verified_at"] or ""}
    view = {
        "id": row["id"],
        "name": row["name"],
        "base_url": safe_url(row["base_url"]),
        "active": bool(row["active"]),
        "key_set": bool(row["key_set"]),
        "key_generation": int(row["key_gen"] or 0),
        "models": [str(item) for item in models if isinstance(item, str)],
        "catalog": _catalog_view(row),
        "verified": verified,
        "created": row["created"],
        "updated": row["updated"],
    }
    if include_secret_owner:
        view["raw_base_url"] = row["base_url"]
        view["cipher"] = row["cipher"] or ""
        view["verified_model"] = row["verified_model"] or ""
        view["verified_url"] = row["verified_url"] or ""
        view["verified_keygen"] = int(row["verified_keygen"] or 0)
        view["key_gen"] = int(row["key_gen"] or 0)
    return view


def public_list() -> list[dict]:
    ensure()
    with s.connect() as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM model_credentials ORDER BY sort, created, id")]
    return [_row_view(row) for row in rows]


def by_id(cid: str) -> dict | None:
    if not cid:
        return None
    ensure()
    with s.connect() as db:
        row = db.execute("SELECT * FROM model_credentials WHERE id=?", (cid,)).fetchone()
    return _row_view(dict(row), include_secret_owner=True) if row else None


def lookup_public(cid: str) -> dict | None:
    """Browser-safe record, or None. Never includes the raw address or key."""
    item = by_id(cid)
    if not item:
        return None
    item.pop("raw_base_url", None)
    item.pop("cipher", None)
    return item


def secret_of(cid: str) -> str:
    """Decrypt the stored key. Server-side only; callers must never echo it."""
    if not cid:
        return ""
    ensure()
    with s.connect() as db:
        row = db.execute("SELECT secret, cipher, key_set FROM model_credentials WHERE id=?", (cid,)).fetchone()
    if not row or not row["key_set"]:
        return ""
    return unseal(row["secret"], row["cipher"])


def _name_key(name: str) -> str:
    return name.casefold()


def _check_name_free(name: str, cid: str = "") -> None:
    ensure()
    with s.connect() as db:
        row = db.execute("SELECT id FROM model_credentials WHERE name_key=?", (_name_key(name),)).fetchone()
    if row and row["id"] != cid:
        raise ValueError("A credential with this name already exists; choose another name")


def create(body: dict) -> dict:
    ensure()
    name = normalize_name(body.get("name", ""))
    base_url = normalize_base_url(body.get("base_url", ""))
    api_key = str(body.get("api_key") or "").strip()
    if not api_key:
        raise ValueError("Enter an API key")
    if len(api_key) > 4096:
        raise ValueError("API key is too long")
    models = normalize_models(body.get("models"))
    _check_name_free(name)
    blob, cipher = seal(api_key)
    cid = "cred_" + uuid4().hex
    stamp = s.now()
    with s.connect() as db:
        next_sort = db.execute("SELECT COALESCE(MAX(sort),0)+1 FROM model_credentials").fetchone()[0]
        db.execute('INSERT INTO model_credentials(id,name,name_key,base_url,secret,cipher,key_set,models,active,created,updated,sort) '
                   'VALUES(?,?,?,?,?,?,1,?,1,?,?,?)',
                   (cid, name, _name_key(name), base_url, blob, cipher, json.dumps(models), stamp, stamp, next_sort))
    return by_id(cid)


def update(cid: str, body: dict) -> dict:
    ensure()
    item = by_id(cid)
    if not item:
        raise ValueError("Credential not found")
    name = normalize_name(body["name"]) if "name" in body else item["name"]
    base_url = normalize_base_url(body["base_url"]) if "base_url" in body else item["raw_base_url"]
    if name != item["name"]:
        _check_name_free(name, cid)
    fields = {"name": name, "name_key": _name_key(name), "base_url": base_url,
              "updated": s.now()}
    if "models" in body:
        fields["models"] = json.dumps(normalize_models(body.get("models")))
    if "active" in body:
        fields["active"] = 1 if body.get("active") is not False else 0
    # An empty key means "keep the existing secret"; a supplied key replaces it.
    api_key = str(body.get("api_key") or "").strip()
    url_changed = base_url != item["raw_base_url"]
    if api_key:
        if len(api_key) > 4096:
            raise ValueError("API key is too long")
        blob, cipher = seal(api_key)
        fields.update(secret=blob, cipher=cipher, key_set=1,
                      key_gen=int(item.get("key_gen") or 0) + 1)
    if api_key or url_changed:
        # A test result only describes the exact address + key it ran against.
        fields.update(verified_model="", verified_at="", verified_url="", verified_keygen=0,
                      # The catalog stays for selection, but the stored failure
                      # text described the previous address/key combination.
                      catalog_error="")
    with s.connect() as db:
        db.execute("UPDATE model_credentials SET " + ",".join(f"{k}=?" for k in fields) + " WHERE id=?",
                   (*fields.values(), cid))
    return by_id(cid)


def remember_model(cid: str, model: str) -> None:
    """Append a model name to the credential's candidate list after a good test."""
    model = str(model or "").strip()
    if not cid or not model or len(model) > MAX_MODEL:
        return
    item = by_id(cid)
    if not item:
        return
    models = item["models"]
    if model in models:
        return
    update(cid, {"models": (models + [model])[-MAX_MODELS:]})


def clear_verified(cid: str) -> None:
    """Forget a previous test result, e.g. before testing another model."""
    if not cid:
        return
    ensure()
    with s.connect() as db:
        db.execute("UPDATE model_credentials SET verified_model='', verified_at='', "
                   "verified_url='', verified_keygen=0 WHERE id=?", (cid,))


def mark_verified(cid: str, model: str) -> None:
    """Record that address + current key generation + this model answered."""
    model = str(model or "").strip()
    if not cid or not model:
        return
    item = by_id(cid)
    if not item:
        return
    ensure()
    with s.connect() as db:
        db.execute("UPDATE model_credentials SET verified_model=?, verified_at=?, "
                   "verified_url=?, verified_keygen=? WHERE id=?",
                   (model[:MAX_MODEL], s.now(), item["raw_base_url"], int(item.get("key_gen") or 0), cid))


# --------------------------------------------------------------------------
# per-connection model catalog
# --------------------------------------------------------------------------

def _config_unchanged(db, cid: str, base_url: str, key_gen: int) -> bool:
    """True when the credential still uses the address/key the fetch started with.

    A refresh that started before an edit must not publish its result onto the
    new combination, so the commit is refused instead.
    """
    row = db.execute("SELECT base_url, key_gen FROM model_credentials WHERE id=?", (cid,)).fetchone()
    return bool(row) and row["base_url"] == base_url and int(row["key_gen"] or 0) == int(key_gen)


def commit_catalog(cid: str, models: list[str], base_url: str, key_gen: int) -> bool:
    """Store a successful /models listing unless the config changed mid-fetch.

    Discovered rows are replaced wholesale; manual rows survive.  An empty
    listing is a legitimate result and is stored the same way.
    """
    if not cid:
        return False
    ensure()
    clean = []
    for model in models[:MAX_CATALOG]:
        text = str(model or "").strip()
        if text and len(text) <= MAX_MODEL and text not in clean:
            clean.append(text)
    stamp = s.now()
    with s.connect() as db:
        if not _config_unchanged(db, cid, base_url, key_gen):
            return False
        db.execute("DELETE FROM model_catalog WHERE credential_id=? AND source='discovered'", (cid,))
        for model in clean:
            db.execute("INSERT OR IGNORE INTO model_catalog(credential_id,model,source,added) VALUES(?,?,'discovered',?)",
                       (cid, model, stamp))
        db.execute("UPDATE model_credentials SET catalog_status='fresh', catalog_at=?, catalog_error='', "
                   "catalog_base=?, catalog_keygen=? WHERE id=?", (stamp, base_url, int(key_gen), cid))
    return True


def mark_catalog_failed(cid: str, detail: str, base_url: str, key_gen: int) -> bool:
    """Record that this address + key combination failed to list models.

    The previous successful catalog is kept untouched so the user can still
    choose from it; only the status/error describe the failed attempt.
    """
    if not cid:
        return False
    ensure()
    stamp = s.now()
    with s.connect() as db:
        if not _config_unchanged(db, cid, base_url, key_gen):
            return False
        db.execute("UPDATE model_credentials SET catalog_status='failed', catalog_at=?, catalog_error=?, "
                   "catalog_base=?, catalog_keygen=? WHERE id=?",
                   (stamp, str(detail or "")[:600], base_url, int(key_gen), cid))
    return True


def add_manual_model(cid: str, model: str) -> list[dict]:
    """Record a user-entered model ID; manual entries survive remote refreshes."""
    model = str(model or "").strip()
    if not model:
        raise ValueError("Enter the model ID to add manually")
    if len(model) > MAX_MODEL:
        raise ValueError(f"Model ID must not exceed {MAX_MODEL} characters")
    if not by_id(cid):
        raise ValueError("Credential not found")
    ensure()
    with s.connect() as db:
        db.execute("INSERT OR IGNORE INTO model_catalog(credential_id,model,source,added) VALUES(?,?,'manual',?)",
                   (cid, model, s.now()))
    return _catalog_rows(cid)


def catalog_of(cid: str) -> dict:
    item = by_id(cid)
    if not item:
        raise ValueError("Credential not found")
    return item["catalog"]


# --------------------------------------------------------------------------
# per-direction defaults
# --------------------------------------------------------------------------

DEFAULT_SCOPES = {"fidelity", "effectiveness", "novelty.reasoning", "novelty.construction"}


def public_defaults() -> dict:
    ensure()
    with s.connect() as db:
        rows = {r["scope"]: r["config"] for r in db.execute("SELECT scope,config FROM model_defaults")}
    result = {}
    for scope in DEFAULT_SCOPES:
        try:
            value = json.loads(rows.get(scope) or "{}")
        except json.JSONDecodeError:
            value = {}
        result[scope] = {"credential_id": str(value.get("credential_id") or ""),
                         "model": str(value.get("model") or "")}
    return result


def save_defaults(body: dict) -> dict:
    ensure()
    if not isinstance(body, dict):
        raise ValueError("Default selection must be an object")
    unknown = set(body) - DEFAULT_SCOPES
    if unknown:
        raise ValueError("Unknown default selection scope")
    values = {}
    for scope, raw in body.items():
        if raw is None:
            continue
        if not isinstance(raw, dict):
            raise ValueError("Default selection must be an object")
        cid = str(raw.get("credential_id") or "").strip()
        model = str(raw.get("model") or "").strip()
        if cid:
            item = by_id(cid)
            if not item:
                raise ValueError("Default selection references a nonexistent credential")
            if not model:
                raise ValueError("Enter a model for the selected credential before saving it as this module's default")
        values[scope] = json.dumps({"credential_id": cid, "model": model}, ensure_ascii=False)
    with s.connect() as db:
        for scope, value in values.items():
            db.execute("INSERT INTO model_defaults(scope,config,updated) VALUES(?,?,?) "
                       "ON CONFLICT(scope) DO UPDATE SET config=excluded.config,updated=excluded.updated",
                       (scope, value, s.now()))
    return public_defaults()
