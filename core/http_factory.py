"""Shared HTTP client factory for JCoder modules."""

from __future__ import annotations

import os
import ssl
from typing import Any
from urllib.parse import urlparse, urlunparse

# NVIDIA filter proxy sets SSLKEYLOGFILE to a device path (\\.\nllMonFltProxy\...)
# that Python's ssl module can't write to, crashing httpx client creation.
# Clear it at process level only — does not touch the system environment.
_keylog = os.environ.get("SSLKEYLOGFILE", "")
if _keylog.startswith(r"\\.\nllMonFltProxy"):
    del os.environ["SSLKEYLOGFILE"]

import httpx

_DEFAULT_USER_AGENT = "JCoder/1.0"
_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1"}


def is_loopback_url(url: str) -> bool:
    """True when ``url`` points at this machine."""
    from core.network_gate import is_loopback_host

    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return False
    return is_loopback_host(host)


def fast_local_url(url: str) -> str:
    """Rewrite ``http://localhost...`` to ``http://127.0.0.1...``.

    On Windows ``localhost`` resolves to ``::1`` first, and local model
    servers (Ollama, llama.cpp, LM Studio, vLLM, Strata) listen on IPv4 only.
    Each *new* connection therefore waits ~2 s for the IPv6 attempt to fail
    (measured on this project: 2050 ms via localhost vs <1 ms via 127.0.0.1).
    Set ``JCODER_KEEP_LOCALHOST=1`` to keep the name untouched.
    """
    if not url or _keep_localhost():
        return url
    try:
        parts = urlparse(url)
    except ValueError:
        return url
    if (parts.hostname or "").lower() != "localhost":
        return url
    netloc = "127.0.0.1" + (f":{parts.port}" if parts.port else "")
    if parts.username:
        cred = parts.username + (f":{parts.password}" if parts.password else "")
        netloc = f"{cred}@{netloc}"
    return urlunparse(parts._replace(netloc=netloc))


def _keep_localhost() -> bool:
    return os.environ.get("JCODER_KEEP_LOCALHOST", "").lower() in ("1", "true", "yes")


class LoopbackIPv4Transport(httpx.HTTPTransport):
    """HTTP transport that dials ``localhost`` as ``127.0.0.1``.

    Doing the rewrite here, rather than in every caller, means every client
    built by :func:`make_client` gets the speed-up (see :func:`fast_local_url`)
    while configured URLs, logs and the ``Host`` header keep saying
    ``localhost``.  If nothing answers on IPv4 the original address is tried
    once, so a server bound only to ``::1`` still works.
    """

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "localhost" or _keep_localhost():
            return super().handle_request(request)
        original = request.url
        request.url = original.copy_with(host="127.0.0.1")
        try:
            return super().handle_request(request)
        except httpx.ConnectError:
            request.url = original
            return super().handle_request(request)


def _resolve_verify_setting(explicit_verify: Any) -> Any:
    """Resolve CA bundle settings from common environment variables."""
    if explicit_verify is not None:
        return explicit_verify

    for env_name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        bundle_path = os.environ.get(env_name, "").strip()
        if bundle_path and os.path.exists(bundle_path):
            return bundle_path
    return True


def _verify_for_httpx(verify: Any) -> Any:
    """Turn a CA bundle path into the ``ssl.SSLContext`` httpx now expects.

    httpx 0.28 deprecated ``verify=<path>`` (it warns, and the string form
    is slated for removal); the supported spelling is an SSL context built
    from the bundle.  ``True``, ``False`` and ready-made contexts pass
    through.  A directory is a ``capath``, a file a ``cafile`` -- the same
    rule httpx applied to the string.
    """
    if not isinstance(verify, str):
        return verify
    if os.path.isdir(verify):
        return ssl.create_default_context(capath=verify)
    return ssl.create_default_context(cafile=verify)


def make_client(
    timeout_s: float = 30.0,
    read_timeout_s: float | None = None,
    retries: int = 2,
    follow_redirects: bool = True,
    trust_env: bool = True,
    verify: Any = None,
    headers: dict[str, str] | None = None,
    connect_timeout_s: float | None = None,
    for_url: str | None = None,
    **kwargs,
) -> httpx.Client:
    """Create a pre-configured httpx.Client with standard retry and timeout settings.

    ``connect_timeout_s`` bounds only connection establishment.  A long
    ``timeout_s`` is right for a slow generation but should not also mean
    waiting minutes to learn that the server is not running.

    ``for_url`` names the one server this client will talk to.  When that is
    a plain-``http://`` loopback address (every local model server) the TLS
    context is skipped: building it loads the whole CA bundle and costs
    ~300 ms per client (measured), for a connection that never uses TLS.
    Redirects are disabled in that mode so the client can never be bounced
    to an unverified ``https://`` location.

    Pass ``trust_env=False`` for clients that only talk to loopback: a system
    HTTP(S)_PROXY must not capture requests meant for a local model server.
    """
    merged_headers = {"User-Agent": _DEFAULT_USER_AGENT}
    if headers:
        merged_headers.update(headers)

    if (verify is None and for_url
            and for_url.lower().startswith("http://") and is_loopback_url(for_url)):
        verify = False
        follow_redirects = False
        trust_env = False

    timeout = httpx.Timeout(timeout_s, read=read_timeout_s or timeout_s)
    if connect_timeout_s is not None:
        timeout = httpx.Timeout(
            timeout_s, read=read_timeout_s or timeout_s, connect=connect_timeout_s,
        )

    # httpx ignores Client(verify=...) when an explicit transport is supplied
    # (Client._init_transport returns the given transport untouched), so the
    # CA bundle has to be handed to the transport itself or a corporate /
    # TLS-inspecting CA configured via REQUESTS_CA_BUNDLE is silently dropped.
    verify_setting = _verify_for_httpx(_resolve_verify_setting(verify))
    return httpx.Client(
        timeout=timeout,
        transport=LoopbackIPv4Transport(
            retries=retries, verify=verify_setting, trust_env=trust_env,
        ),
        follow_redirects=follow_redirects,
        trust_env=trust_env,
        verify=verify_setting,
        headers=merged_headers,
        **kwargs,
    )
