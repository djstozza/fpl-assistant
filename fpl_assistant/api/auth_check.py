"""Standalone verification for FPLAuthManager (see auth.py) -- proves the
OIDC token bootstrap/refresh/persistence cycle works against a real FPL
account before anything gets built on top of it.

Deliberately its own small script, not folded into the main CLI: this is
a one-time (or troubleshooting-time) check, not something used during
normal chat sessions.
"""

import os
import sys

from dotenv import load_dotenv

from fpl_assistant.api.auth import DEFAULT_TOKEN_CACHE_PATH, FPLAuthError, FPLAuthManager


def main():
    load_dotenv()

    auth = FPLAuthManager(
        client_id=os.environ.get("FPL_CLIENT_ID"),
        bootstrap_refresh_token=os.environ.get("FPL_REFRESH_TOKEN"),
    )

    print("Verifying against a real authenticated endpoint...")

    try:
        player = auth.verify()
    except FPLAuthError as exc:
        print(f"Auth failed: {exc}", file=sys.stderr)
        sys.exit(1)

    # Only ever prints identity info you already know about your own
    # account -- never the token itself.
    print(
        f"Success -- authenticated as {player.get('first_name')} "
        f"{player.get('last_name')} (entry {player.get('entry')})."
    )
    print(f"Token cache written to: {DEFAULT_TOKEN_CACHE_PATH.resolve()}")


if __name__ == "__main__":
    main()
