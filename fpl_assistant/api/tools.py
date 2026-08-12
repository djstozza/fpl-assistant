"""High-level, agent-facing FPL tools.

Each function here is meant to map directly onto a tool the orchestrator can
call. They compose the low-level FPLClient endpoints and bootstrap-static
lookups into the shapes described in ARCHITECTURE.md.

v1 scope: read-only, public team-ID endpoints only. Anything needing login
(free transfers remaining, in-progress transfers) is flagged rather than
guessed at -- see the auth notes in ARCHITECTURE.md.
"""

import unicodedata

from fpl_assistant.api.client import FPLAPIError, FPLClient

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def _availability_note(element: dict) -> str | None:
    """Human-readable availability concern (injury/suspension/doubt), or
    None if fully available -- surfaced, not baked into any projection: a
    preseason knock doesn't necessarily invalidate a full-season
    projection, and this project doesn't have a backtested basis for how
    much to discount a projection by by availability (see draft/
    valuation.py's module docstring on not trusting an unvalidated
    signal). Explainability over silent adjustment.
    """
    if element["status"] == "a":
        return None
    news = element["news"].strip()
    return news if news else f"status: {element['status']}"


def _set_piece_duties(element: dict) -> list[str]:
    """Which of penalties/free-kicks/corners this player is their club's
    first-choice taker for -- direct from bootstrap-static's *_order
    fields (1 = first choice), not inferred. Informational for
    explainability (ARCHITECTURE.md's "every recommendation should come
    with a short why"), not a scoring input -- last season's raw points
    already reflect whatever set-piece involvement they had.
    """
    duties = []
    if element["penalties_order"] == 1:
        duties.append("penalties")
    if element["direct_freekicks_order"] == 1:
        duties.append("free_kicks")
    if element["corners_and_indirect_freekicks_order"] == 1:
        duties.append("corners")
    return duties


def _normalize_for_search(text: str) -> str:
    """Lowercase and strip accents (e.g. "Guéhi" -> "guehi") so a query
    typed on a plain keyboard still matches -- most players in the pool
    have an accented name (Guéhi, Şeşko, Kadıoğlu, Le Fée, ...) and users
    won't reliably type the accent.

    Turkish dotless/dotted I (ı/İ) are replaced explicitly before the
    NFKD pass -- verified live this is needed, not redundant: unlike an
    accented letter (e.g. é = e + a combining mark NFKD can strip), ı/İ
    are distinct base letters with no such decomposition, so NFKD alone
    leaves "Kadıoğlu" as "kadıoglu", still not matching a plain-keyboard
    "kadioglu".
    """
    text = text.replace("ı", "i").replace("İ", "I")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _current_event(bootstrap: dict) -> int:
    for event in bootstrap["events"]:
        if event["is_current"]:
            return event["id"]
    # Before gameweek 1 kicks off, fall back to the next scheduled event.
    for event in bootstrap["events"]:
        if event["is_next"]:
            return event["id"]
    raise ValueError("Could not determine current gameweek from bootstrap-static")


def _index_by_id(items: list[dict]) -> dict:
    return {item["id"]: item for item in items}


# Below this fraction of a club's squad having a real prior-season points
# total, treat the club as newly promoted for fixture-confidence purposes.
# bootstrap-static's `teams` only lists the current season's 20 clubs (a
# relegated club just isn't in the list at all, not flagged) and exposes no
# promotion/relegation field directly, so this is inferred from player
# data instead. Verified against live data before picking the threshold:
# the 3 actually-promoted clubs sat at 0%/3%/6% returning players, every
# established club sat at 62%+ -- a wide, unambiguous gap, so 30% has
# comfortable margin on both sides rather than being a tight cutoff.
PROMOTED_CLUB_RETURNING_PLAYER_THRESHOLD = 0.3


def _promoted_club_names(bootstrap: dict) -> set[str]:
    """Clubs whose current squad is overwhelmingly new to the Premier
    League -- the signal for "newly promoted" this data actually supports
    (see PROMOTED_CLUB_RETURNING_PLAYER_THRESHOLD).

    Only meaningful pre-season, same limitation as the debutant-flagging
    logic in draft/valuation.py: total_points reflects *last* season right
    up until this season's first gameweek finishes, then starts meaning
    "this season so far" instead -- at which point a low fraction of
    players with points is normal early-season noise for any club, not a
    promotion signal, so this returns an empty set once a season is
    underway rather than producing false positives.
    """
    if any(event["finished"] for event in bootstrap["events"]):
        return set()

    by_team: dict[int, list[dict]] = {}
    for element in bootstrap["elements"]:
        by_team.setdefault(element["team"], []).append(element)

    teams_by_id = _index_by_id(bootstrap["teams"])
    promoted = set()
    for team_id, players in by_team.items():
        if not players:
            continue
        returning_fraction = sum(1 for p in players if p["total_points"] > 0) / len(players)
        if returning_fraction < PROMOTED_CLUB_RETURNING_PLAYER_THRESHOLD:
            promoted.add(teams_by_id[team_id]["name"])
    return promoted


def get_my_team(team_id: int, client: FPLClient | None = None) -> dict:
    """Current squad, bank, and this-gameweek transfer activity for a team.

    Free-transfers-remaining is NOT included: the public API doesn't expose
    it (it lives behind the login-required my-team/{manager_id}/ endpoint).
    """
    client = client or FPLClient()
    bootstrap = client.get_bootstrap_static()
    elements_by_id = _index_by_id(bootstrap["elements"])
    teams_by_id = _index_by_id(bootstrap["teams"])

    entry = client.get_entry(team_id)
    event = entry.get("current_event") or _current_event(bootstrap)
    try:
        picks_data = client.get_entry_picks(team_id, event)
    except FPLAPIError as exc:
        if exc.status_code != 404:
            raise
        # A valid team (get_entry already succeeded) with no picks for this
        # gameweek yet -- most commonly pre-season, before the manager has
        # set a squad for the new season. Real gap this closes: this used
        # to surface as a raw "FPL API request failed: ...404..." tool
        # error instead of an answerable result.
        return {
            "team_id": team_id,
            "team_name": entry.get("name"),
            "event": event,
            "squad": [],
            "bank": None,
            "squad_value": None,
            "transfers_made_this_event": None,
            "transfer_cost_this_event": None,
            "note": f"No squad set for gameweek {event} yet -- this team hasn't picked a squad for it.",
        }

    squad = []
    for pick in picks_data["picks"]:
        element = elements_by_id[pick["element"]]
        squad.append(
            {
                "player_id": element["id"],
                "name": element["web_name"],
                "team": teams_by_id[element["team"]]["name"],
                "position": POSITIONS[element["element_type"]],
                "price": element["now_cost"] / 10,
                "is_captain": pick["is_captain"],
                "is_vice_captain": pick["is_vice_captain"],
                "multiplier": pick["multiplier"],
            }
        )

    entry_history = picks_data.get("entry_history", {})

    return {
        "team_id": team_id,
        "team_name": entry.get("name"),
        "event": event,
        "squad": squad,
        "bank": entry_history.get("bank", 0) / 10,
        "squad_value": entry_history.get("value", 0) / 10,
        "transfers_made_this_event": entry_history.get("event_transfers"),
        "transfer_cost_this_event": entry_history.get("event_transfers_cost"),
        "note": "free-transfers-remaining requires authenticated my-team/ endpoint; not included",
    }


def get_fixtures(team_id: int, num_gameweeks: int = 5, client: FPLClient | None = None) -> dict:
    """Upcoming fixture difficulty for the clubs of players in `team_id`'s squad,
    plus blank/double gameweek detection within that window.
    """
    client = client or FPLClient()
    team = get_my_team(team_id, client=client)
    owned_club_names = {p["team"] for p in team["squad"]}

    bootstrap = client.get_bootstrap_static()
    teams_by_id = _index_by_id(bootstrap["teams"])
    promoted_clubs = _promoted_club_names(bootstrap)

    all_fixtures = client.get_fixtures()
    upcoming = [f for f in all_fixtures if not f["finished"] and f["event"] is not None]
    upcoming.sort(key=lambda f: f["event"])

    current_event = team["event"]
    target_events = set(range(current_event, current_event + num_gameweeks))

    by_club = {name: [] for name in owned_club_names}
    for fixture in upcoming:
        if fixture["event"] not in target_events:
            continue
        home = teams_by_id[fixture["team_h"]]["name"]
        away = teams_by_id[fixture["team_a"]]["name"]
        # A promoted club has no current-season track record, so FPL's own
        # difficulty rating is less reliable for this fixture regardless of
        # which side you own -- your player's own club being newly
        # promoted, or them facing one, are both affected.
        low_confidence = home in promoted_clubs or away in promoted_clubs
        if home in owned_club_names:
            by_club[home].append(
                {
                    "event": fixture["event"],
                    "opponent": away,
                    "venue": "H",
                    "difficulty": fixture["team_h_difficulty"],
                    "low_confidence": low_confidence,
                }
            )
        if away in owned_club_names:
            by_club[away].append(
                {
                    "event": fixture["event"],
                    "opponent": home,
                    "venue": "A",
                    "difficulty": fixture["team_a_difficulty"],
                    "low_confidence": low_confidence,
                }
            )

    # Blank/double detection, not left for the caller to notice by counting
    # entries in fixtures_by_club themselves -- ARCHITECTURE.md's "gameweek
    # blanks/doubles" v2 consideration, and the same "precompute the fact
    # rather than make the model tally a list correctly" pattern the eval
    # harness's LLM-as-judge check already caught real bugs from elsewhere
    # (get_classic_squad_recommendation's club_counts/default_max_per_club).
    # A blank is an owned club with zero fixtures in a gameweek within the
    # window; `upcoming` already excludes postponed-and-not-yet-rescheduled
    # fixtures (event is None until FPL assigns a new gameweek), which is
    # exactly how a real blank shows up here. A double is 2+ fixtures for
    # one club in the same gameweek.
    blank_gameweeks: dict[str, list[int]] = {}
    double_gameweeks: dict[str, list[int]] = {}
    for club, fixtures in by_club.items():
        event_counts: dict[int, int] = {}
        for f in fixtures:
            event_counts[f["event"]] = event_counts.get(f["event"], 0) + 1
        blanks = sorted(e for e in target_events if event_counts.get(e, 0) == 0)
        doubles = sorted(e for e, count in event_counts.items() if count >= 2)
        if blanks:
            blank_gameweeks[club] = blanks
        if doubles:
            double_gameweeks[club] = doubles

    result = {
        "team_id": team_id,
        "from_event": current_event,
        "num_gameweeks": num_gameweeks,
        "fixtures_by_club": by_club,
        "blank_gameweeks": blank_gameweeks,
        "double_gameweeks": double_gameweeks,
        "promoted_clubs": sorted(promoted_clubs),
    }
    if promoted_clubs:
        result["note"] = (
            "Fixtures marked low_confidence involve a newly promoted club "
            "(no current-season track record) -- FPL's own difficulty "
            "rating is less reliable for these than for established teams."
        )
    return result


def get_player_stats(player_id: int, client: FPLClient | None = None) -> dict:
    """Form, expected goals/assists, minutes, recent price movement,
    availability (injury/suspension/doubt), and set-piece duties for one
    player.
    """
    client = client or FPLClient()
    bootstrap = client.get_bootstrap_static()
    elements_by_id = _index_by_id(bootstrap["elements"])
    teams_by_id = _index_by_id(bootstrap["teams"])

    element = elements_by_id[player_id]
    summary = client.get_element_summary(player_id)

    recent_history = [
        {
            "event": gw["round"],
            "opponent_team": gw["opponent_team"],
            "minutes": gw["minutes"],
            "goals": gw["goals_scored"],
            "assists": gw["assists"],
            "expected_goals": gw.get("expected_goals"),
            "expected_assists": gw.get("expected_assists"),
            "points": gw["total_points"],
        }
        for gw in summary["history"][-5:]
    ]

    return {
        "player_id": player_id,
        "name": element["web_name"],
        "team": teams_by_id[element["team"]]["name"],
        "position": POSITIONS[element["element_type"]],
        "price": element["now_cost"] / 10,
        "form": element["form"],
        "total_points": element["total_points"],
        "minutes": element["minutes"],
        "selected_by_percent": element["selected_by_percent"],
        "expected_goals_season": element.get("expected_goals"),
        "expected_assists_season": element.get("expected_assists"),
        "price_change_event": element["cost_change_event"] / 10,
        "price_change_season": element["cost_change_start"] / 10,
        "availability_note": _availability_note(element),
        "set_piece_duties": _set_piece_duties(element),
        "recent_history": recent_history,
    }


def get_price_changes(client: FPLClient | None = None, limit: int = 10) -> dict:
    """Recent price movements across all players, split into risers and fallers.

    Derived from bootstrap-static's cost_change_event field (change since the
    last gameweek), not a dedicated "predicted price changes" endpoint --
    the FPL API doesn't expose predictions, only what has already happened.
    """
    client = client or FPLClient()
    bootstrap = client.get_bootstrap_static()

    changed = [e for e in bootstrap["elements"] if e["cost_change_event"] != 0]
    changed.sort(key=lambda e: e["cost_change_event"], reverse=True)

    def _fmt(element: dict) -> dict:
        return {
            "player_id": element["id"],
            "name": element["web_name"],
            "price": element["now_cost"] / 10,
            "change_event": element["cost_change_event"] / 10,
            "change_season": element["cost_change_start"] / 10,
        }

    risers = [_fmt(e) for e in changed if e["cost_change_event"] > 0][:limit]
    fallers = [_fmt(e) for e in reversed(changed) if e["cost_change_event"] < 0][:limit]

    return {"risers": risers, "fallers": fallers}


def search_players(query: str, client: FPLClient | None = None, limit: int = 10) -> dict:
    """Case- and accent-insensitive substring search over player names,
    returning enough per match (player_id, team, position, price) to
    disambiguate same-name results and to feed straight into tools that
    take a player_id -- get_player_stats, draft's current_roster/
    drafted_players. Closes a real gap: those tools all take an ID, but
    nothing let the agent turn a name the user typed into one.

    Matches against web_name (the short/display name FPL shows -- usually
    a surname, e.g. "Haaland") as well as first_name/second_name (so a
    full-name query like "Erling Haaland" or a first-name-only query still
    matches, not just the display name). Matching against a player's full
    name, not just web_name, worked out to be necessary, not a nicety --
    web_name alone misses e.g. a query for a player commonly known by
    their first name.
    """
    client = client or FPLClient()
    bootstrap = client.get_bootstrap_static()
    teams_by_id = _index_by_id(bootstrap["teams"])

    needle = _normalize_for_search(query.strip())
    matches = []
    for element in bootstrap["elements"]:
        haystacks = [
            element["web_name"],
            element["first_name"],
            element["second_name"],
            f"{element['first_name']} {element['second_name']}",
        ]
        if any(needle in _normalize_for_search(h) for h in haystacks):
            matches.append(
                {
                    "player_id": element["id"],
                    "name": element["web_name"],
                    "team": teams_by_id[element["team"]]["name"],
                    "position": POSITIONS[element["element_type"]],
                    "price": element["now_cost"] / 10,
                }
            )

    return {"query": query, "matches": matches[:limit]}
