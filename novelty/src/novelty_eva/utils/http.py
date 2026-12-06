"""Credential-safe HTTP for scholarly services, shared by retrieval and download code.

Retrieval keys travel in headers (OpenAlex ``Authorization``/Bearer, Semantic
Scholar ``x-api-key``) or, for IEEE, in the ``apikey`` query parameter.  Any
server along the path may answer with a redirect, and ``requests`` follows
redirects by default — replaying the full credentialed request verbatim.  A
cross-host hop would therefore hand the key to whatever host the Location
header names (publisher login pages, mirrors, error pages on another domain).

``credential_safe_request`` never lets ``requests`` follow redirects on its
own.  Each hop is followed explicitly and the credential headers/parameters
are stripped as soon as a hop leaves the host of the original request.  A
same-host hop keeps the credentials, because the key belongs to that service.
"""
from __future__ import annotations

from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

CREDENTIAL_HEADERS = ("authorization", "x-api-key")
CREDENTIAL_PARAMS = ("apikey", "api_key")
# 301/302/303 turn a POST into a GET without a body; 307/308 re-send both.
BODY_DROPPING_REDIRECTS = (301, 302, 303)


def _strip_query_credentials(url: str) -> str:
    parts = urlsplit(url)
    if not parts.query:
        return url
    kept = [pair for pair in parts.query.split("&")
            if pair.partition("=")[0].casefold() not in CREDENTIAL_PARAMS]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "&".join(kept), parts.fragment))


def _strip_header_credentials(headers: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items()
            if name.casefold() not in CREDENTIAL_HEADERS}


def credential_safe_request(
    method: str,
    url: str,
    *,
    session: requests.Session | None = None,
    params: dict | None = None,
    headers: dict[str, str] | None = None,
    json: object | None = None,
    timeout: float | tuple | None = None,
    max_hops: int = 5,
):
    """Send one request and follow redirects hop by hop, stripping credentials
    from any hop that leaves the original host or downgrades HTTPS to HTTP.

    Preserve credentials only on same-host redirects without a protocol downgrade. Cross-host redirects
    disclose keys to another service; HTTPS-to-HTTP downgrades expose them in transit. Strip credentials in both cases."""
    send = session.request if session is not None else requests.request
    origin_parts = urlsplit(url)
    origin = origin_parts.netloc.casefold()
    origin_secure = origin_parts.scheme.casefold() == "https"
    current_url = url
    current_headers = dict(headers or {})
    current_params = params
    current_json = json
    current_method = method.upper()
    response = None
    for _ in range(max_hops + 1):
        response = send(
            current_method,
            current_url,
            params=current_params,
            headers=current_headers,
            json=current_json,
            timeout=timeout,
            allow_redirects=False,
        )
        if not 300 <= response.status_code < 400:
            return response
        location = (response.headers.get("location") or "").strip()
        if not location:
            return response
        next_url = urljoin(current_url, location)
        next_parts = urlsplit(next_url)
        same_host = next_parts.netloc.casefold() == origin
        downgraded = origin_secure and next_parts.scheme.casefold() != "https"
        if not same_host or downgraded:
            # Cross-host redirects and HTTPS downgrades must not carry the original credentials.
            next_url = _strip_query_credentials(next_url)
            current_headers = _strip_header_credentials(current_headers)
            if current_params:
                current_params = {name: value for name, value in current_params.items()
                                  if name.casefold() not in CREDENTIAL_PARAMS}
        if current_method == "POST" and response.status_code in BODY_DROPPING_REDIRECTS:
            current_method, current_json = "GET", None
        current_url = next_url
    return response
