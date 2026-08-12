"""Trade evaluation for the draft engine: managers propose trades and need
a grounded way to judge them, not just gut feel.

Deliberately returns facts (VOR/draft_rank deltas, legality, flags), not
a verdict string ("favors you by X") -- there's no live trade data yet to
calibrate what counts as a meaningfully lopsided trade, the same
"verify against real data before trusting a threshold" standard
valuation.py's PRICE_VALUE_GAP_SIGMA was held to before it was picked.
The agent synthesizes a recommendation from these grounded numbers
instead.
"""

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.draft.constraints import (
    DEFAULT_MAX_PER_CLUB,
    club_counts,
    position_counts,
    resolve_roster,
    validate_roster_legality,
)
from fpl_assistant.draft.vor import get_valuations_with_vor


def _total_vor(players: list[dict]) -> float | None:
    """None if any player's vor is None (debutant/high-variance) -- a
    partial sum would imply a confidence the valuation step didn't claim.
    """
    if any(p["vor"] is None for p in players):
        return None
    return sum(p["vor"] for p in players)


def _avg_draft_rank(players: list[dict]) -> float | None:
    ranks = [p["draft_rank"] for p in players if p.get("draft_rank") is not None]
    if not ranks:
        return None
    return sum(ranks) / len(ranks)


def evaluate_trade(
    players_out: list[int],
    players_in: list[int],
    current_roster: list[int],
    league_size: int,
    max_per_club: int = DEFAULT_MAX_PER_CLUB,
    client: FPLClient | None = None,
    draft_client: DraftClient | None = None,
) -> dict:
    """Evaluate a proposed trade: give up `players_out` (must already be on
    `current_roster`), receive `players_in` (must not already be on it).

    Returns grounded facts for the agent to reason from -- VOR and
    draft_rank deltas (positive vor_delta favors the incoming players),
    each traded player's price_value_note if flagged, and whether the
    resulting roster stays legal (squad slots, per-club limit). Doesn't
    return a "favors you"-style verdict -- see module docstring.

    Constructs a real DraftClient by default, like get_draft_recommendation,
    since draft_rank is exactly as relevant to judging a trade as it is to
    judging a draft pick.

    Raises ValueError for malformed input: unknown player_id, duplicate
    ids within players_out/players_in, an id in both, trading away a
    player not on current_roster, or "acquiring" one already on it. Does
    NOT raise if the *resulting* roster would be illegal -- that's the
    actual question a caller is asking, so it comes back as
    roster_legal_after_trade/roster_legality_error instead of blocking
    the whole evaluation.
    """
    if league_size <= 0:
        raise ValueError(f"league_size must be positive, got {league_size}")
    if len(players_out) != len(set(players_out)):
        raise ValueError("players_out contains duplicate player_id")
    if len(players_in) != len(set(players_in)):
        raise ValueError("players_in contains duplicate player_id")
    overlap = set(players_out) & set(players_in)
    if overlap:
        raise ValueError(f"players_out and players_in overlap: {sorted(overlap)}")

    draft_client = draft_client or DraftClient()
    pool = get_valuations_with_vor(league_size, client=client, draft_client=draft_client)
    pool_by_id = {p["player_id"]: p for p in pool}

    current_roster_players = resolve_roster(current_roster, pool_by_id)
    validate_roster_legality(current_roster_players, max_per_club)
    current_roster_ids = set(current_roster)

    not_owned = [pid for pid in players_out if pid not in current_roster_ids]
    if not_owned:
        raise ValueError(f"players_out contains players not on current_roster: {not_owned}")
    already_owned = [pid for pid in players_in if pid in current_roster_ids]
    if already_owned:
        raise ValueError(
            f"players_in contains players already on current_roster: {already_owned}"
        )

    out_players = resolve_roster(players_out, pool_by_id)
    in_players = resolve_roster(players_in, pool_by_id)

    players_out_ids = set(players_out)
    resulting_roster = [
        p for p in current_roster_players if p["player_id"] not in players_out_ids
    ]
    resulting_roster.extend(in_players)

    roster_legality_error = None
    try:
        validate_roster_legality(resulting_roster, max_per_club)
        roster_legal_after_trade = True
    except ValueError as exc:
        roster_legal_after_trade = False
        roster_legality_error = str(exc)

    vor_out_total = _total_vor(out_players)
    vor_in_total = _total_vor(in_players)
    vor_delta = (
        vor_in_total - vor_out_total
        if vor_out_total is not None and vor_in_total is not None
        else None
    )

    return {
        "players_out": out_players,
        "players_in": in_players,
        "vor_out_total": vor_out_total,
        "vor_in_total": vor_in_total,
        "vor_delta": vor_delta,
        "draft_rank_out_avg": _avg_draft_rank(out_players),
        "draft_rank_in_avg": _avg_draft_rank(in_players),
        "roster_legal_after_trade": roster_legal_after_trade,
        "roster_legality_error": roster_legality_error,
        "position_counts_after_trade": position_counts(resulting_roster),
        "club_counts_after_trade": club_counts(resulting_roster),
    }
