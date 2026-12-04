"""
Network Gate
------------
Enforces network access policy for all outbound HTTP.

Modes:
  offline     -- block everything
  localhost   -- allow only this machine (localhost, ::1, 127.0.0.0/8)
  allowlist   -- allow only the hostnames in the allowlist ("localhost" in
                 the list stands for every loopback address)
"""

import ipaddress
from urllib.parse import urlparse
from typing import List, Optional, Set


def is_loopback_host(host: str) -> bool:
    """True for every address that never leaves this machine.

    ``localhost`` by name, or an IP literal in a loopback range (all of
    127.0.0.0/8, and ``::1``; urlparse hands IPv6 literals back without their
    brackets).  The address is parsed, not prefix-matched: a hostname such as
    ``127.0.0.1.example.com`` is somebody else's server.
    """
    host = (host or "").strip().lower().strip("[]")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_is_loopback = is_loopback_host


class NetworkGate:
    """Single allow(url) method that enforces the active network policy."""

    MODES = ("offline", "localhost", "allowlist")

    def __init__(
        self,
        mode: str = "localhost",
        allowlist: Optional[List[str]] = None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {self.MODES}")
        self.mode = mode
        # Hostnames are case-insensitive; normalise once so "API.Example.com"
        # in the config matches "api.example.com" in a URL.
        self._allowlist: Set[str] = {
            str(h).strip().lower() for h in (allowlist or []) if str(h).strip()
        }

    def allow(self, url: str) -> bool:
        """Return True if the URL is permitted under the current policy."""
        if self.mode == "offline":
            return False

        try:
            host = (urlparse(url).hostname or "").lower()
        except ValueError:
            return False
        if not host:
            return False

        if self.mode == "localhost":
            return _is_loopback(host)

        if self.mode == "allowlist":
            # Exactly what is listed.  "localhost" in the list covers every
            # spelling of this machine (127.0.0.1, ::1), so one entry keeps
            # local model servers reachable next to a remote host.
            if host in self._allowlist:
                return True
            return "localhost" in self._allowlist and _is_loopback(host)

        return False

    def guard(self, url: str):
        """Raise if the URL is not permitted."""
        if not self.allow(url):
            raise PermissionError(
                f"NetworkGate blocked request to {url} (mode={self.mode}). "
                f"To permit it, set network.mode: allowlist and add the host "
                f"to network.allowlist in config/default.yaml."
            )
