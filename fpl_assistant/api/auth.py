"""Authenticated FPL access -- only needed for write actions (lineup,
captain, transfers/waivers); every read-only tool in this project works
without any of this.

FPL migrated login to OIDC (PingOne) at some point in 2026 -- there is no
simple "POST email+password, get a session cookie" flow anymore (that's
what every pre-2026 community write-up on this describes, and it no
longer works). There is also no officially supported API or app-level
credential for this: the only way to get a first token is a real
interactive browser login, then pulling the OIDC refresh token out of
that browser's own localStorage -- see .env.example for the exact steps.
This module picks up from there: it exchanges that refresh token for a
short-lived access token, and persists the *new* refresh token FPL issues
each time (refresh tokens are single-use and rotate on every exchange --
reusing a stale one fails), so the manual browser step should only ever
be needed once, not every run.

Not verified end-to-end against real write endpoints yet (see
ARCHITECTURE.md) -- this module's own scope is deliberately limited to
proving the token bootstrap/refresh/persistence cycle works against a
real account, checked via verify() (a real authenticated read call).
Failure here is deliberately eager, not lazy: verify() exists so a
caller can find out a refresh token has gone stale right at startup,
rather than mid-session when a real write action needs one -- see that
method's docstring.
"""

import json
import time
from pathlib import Path

import requests

TOKEN_ENDPOINT = "https://account.premierleague.com/as/token"
# The same "am I logged in" endpoint community FPL libraries use to
# sanity-check auth before attempting anything else -- used by verify()
# below.
ME_URL = "https://fantasy.premierleague.com/api/me/"

# Real browsers' UA; some FPL endpoints have been observed rejecting
# requests that look scripted (default python-requests UA, no UA at all).
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

DEFAULT_TOKEN_CACHE_PATH = Path(".fpl_token_cache.json")

# Refresh a bit before actual expiry, not right at the edge -- avoids a
# request landing exactly as the token dies mid-flight.
EXPIRY_SAFETY_MARGIN_SECONDS = 30


class FPLAuthError(RuntimeError):
    pass


class FPLAuthManager:
    """Owns one account's OIDC token lifecycle: bootstrap from a refresh
    token, exchange for an access token, persist the rotated refresh
    token FPL issues on every exchange, and reuse a still-valid access
    token instead of refreshing on every single call.

    `client_id`/`bootstrap_refresh_token` seed a fresh cache (see
    .env.example for how to obtain them, a one-time manual browser step)
    -- only used if `token_cache_path` doesn't exist yet. After the first
    successful refresh, everything needed lives in that cache file and
    the .env values are no longer read.
    """

    def __init__(
        self,
        client_id: str | None = None,
        bootstrap_refresh_token: str | None = None,
        token_cache_path: Path = DEFAULT_TOKEN_CACHE_PATH,
        session: requests.Session | None = None,
    ):
        self.client_id = client_id
        self.bootstrap_refresh_token = bootstrap_refresh_token
        self.token_cache_path = token_cache_path
        self.session = session or requests.Session()
        self._access_token: str | None = None
        self._access_token_expires_at: float = 0.0

    def _load_cache(self) -> dict | None:
        if not self.token_cache_path.exists():
            return None
        try:
            return json.loads(self.token_cache_path.read_text())
        except json.JSONDecodeError:
            return None

    def _save_cache(self, client_id: str, refresh_token: str) -> None:
        self.token_cache_path.write_text(
            json.dumps({"client_id": client_id, "refresh_token": refresh_token})
        )
        # Best-effort -- refresh tokens are as sensitive as a password,
        # restrict to owner-only where the platform supports it. Not
        # fatal if this fails (e.g. an unusual filesystem); the file is
        # still gitignored either way.
        try:
            self.token_cache_path.chmod(0o600)
        except OSError:
            pass

    def _current_refresh_state(self) -> tuple[str, str]:
        """(client_id, refresh_token) to use for the next exchange --
        the cache file if one exists, otherwise the constructor's
        bootstrap values.
        """
        cached = self._load_cache()
        if cached is not None:
            return cached["client_id"], cached["refresh_token"]
        if self.client_id and self.bootstrap_refresh_token:
            return self.client_id, self.bootstrap_refresh_token
        raise FPLAuthError(
            "No FPL auth available -- no cached token and no "
            "FPL_CLIENT_ID/FPL_REFRESH_TOKEN bootstrap values given. "
            "See .env.example for the one-time manual browser steps to get these."
        )

    def get_access_token(self) -> str:
        """A currently-valid access token -- reuses the in-memory one if
        it hasn't expired yet, otherwise exchanges the refresh token
        (rotating it, see class docstring) and caches the result.
        """
        if self._access_token and time.time() < self._access_token_expires_at:
            return self._access_token

        client_id, refresh_token = self._current_refresh_state()
        response = self.session.post(
            TOKEN_ENDPOINT,
            data={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "refresh_token": refresh_token,
            },
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": USER_AGENT,
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise FPLAuthError(
                f"Token refresh failed: {response.status_code} {response.text[:300]}. "
                "The cached refresh token may be stale/revoked -- redo the manual "
                "browser bootstrap in .env.example and remove "
                f"{self.token_cache_path} to start over."
            )

        body = response.json()
        new_refresh_token = body.get("refresh_token")
        if not new_refresh_token:
            raise FPLAuthError(
                "Token refresh response had no refresh_token -- FPL's response shape "
                "may have changed. Not caching anything so we don't silently lose "
                "the still-valid old token."
            )

        self._save_cache(client_id, new_refresh_token)
        self._access_token = body["access_token"]
        self._access_token_expires_at = (
            time.time() + body["expires_in"] - EXPIRY_SAFETY_MARGIN_SECONDS
        )
        return self._access_token

    def auth_headers(self) -> dict[str, str]:
        """Headers to attach to an authenticated FPL request. The
        `X-API-Authorization` header name (not the standard
        `Authorization`) is what FPL's own frontend uses -- confirmed by
        network-capture from real logged-in sessions, not guessed.
        """
        return {
            "X-API-Authorization": f"Bearer {self.get_access_token()}",
            "User-Agent": USER_AGENT,
        }

    def verify(self) -> dict:
        """Proactively confirms the current auth state actually works,
        via one real authenticated request -- rather than only finding
        out a refresh token has gone stale when the first real write
        action lazily needs one, potentially mid-session at the worst
        possible moment (e.g. right as a transfer deadline closes).
        Intended to be called eagerly, once, wherever a session that
        will rely on write actions starts up.

        Returns the response body's `player` dict (first_name,
        last_name, entry, etc.) on success. Raises FPLAuthError on any
        failure, whether from the token refresh itself (see
        get_access_token) or the API rejecting a token it did accept.
        """
        headers = self.auth_headers()
        response = self.session.get(ME_URL, headers=headers, timeout=10)
        if response.status_code != 200:
            raise FPLAuthError(
                f"Auth token was obtained but the API rejected it: "
                f"{response.status_code} {response.text[:300]}"
            )
        return response.json().get("player", {})
