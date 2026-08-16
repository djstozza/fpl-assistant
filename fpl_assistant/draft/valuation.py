"""Player valuation for the draft recommendation engine (ARCHITECTURE.md
section 5, step 1: "start simple, don't over-engineer v1").

v1 signal: each player's prior-season total_points, taken directly from
bootstrap-static. FPL carries the *previous* completed season's final
total_points/minutes/clean_sheets in that field right up until the new
season's first gameweek kicks off, then resets it to accumulate the new
season instead (confirmed against the live API ahead of the 2026/27
season -- see _season_has_started). So this is only a valid "last
season" signal pre-season, which is also when a draft actually happens.

v1 limitation, not a bug: once a season is underway, total_points no
longer means "last season" and this module doesn't attempt to re-derive
it (e.g. via per-player element-summary history_past calls) -- every
player is treated as high-variance/no-signal in that case. Revisit if the
draft engine needs to support in-season/mid-season drafts.

For GKP specifically, projected_points is derived from prior clean_sheets
rather than raw prior_points -- validated via
fpl_assistant/draft/backtest.py against real historical season pairs,
not assumed: prior clean_sheets predicted actual next-season points
better than prior raw points at a small sample (r=0.71 vs 0.68) and it
held up re-checked at a larger one (n=41, r=0.76 vs 0.73). Clean-sheet
reliability also makes football sense as a stickier signal than total
points for a keeper -- a defense's clean-sheet rate is tied to team
quality, which persists year to year more than an individual keeper's
bonus-point/save-count luck.

DEF was swapped to the same clean_sheets projection at first (an early,
small-sample backtest run showed r=0.221 vs 0.148 favoring clean_sheets)
but reverted back to raw prior_points after re-running the backtest at a
larger sample (n=76): the edge didn't hold -- r=0.45 (clean_sheets) vs
r=0.46 (points), statistically a tie, not a real win. Concretely, this
was pushing defenders with a strong clean-sheet count but modest bonus
points/goal involvement (e.g. Saliba: 15 clean sheets but only 137 raw
points) above their own actual last-season output on a signal that
turned out not to be reliably better than just using that output
directly. MID/FWD keep raw prior_points too: the same backtest found no
candidate signal (clean_sheets, expected_goal_involvements,
defensive_contribution) that beat it for those positions.

The clean_sheets-derived value is clamped to the range of established
players' own raw points at that position, not left as an unbounded
linear extrapolation -- verified live this was a real problem: an elite
keeper's clean_sheets count sits far enough from the pack that the raw
fit projected them well above anyone's actual best season on record
(e.g. 210 projected points against a real recent-season high of 162),
which in turn broke the separately-validated goalkeeper-draft-timing
penalty in simulate.py (no penalty value produced a sane round
distribution once that inflation was in play). The backtest validated
that clean_sheets *ranks* players better than raw points; it says
nothing about safe absolute magnitudes for a small-sample linear fit
applied at the extreme end of its own input range, which is a separate,
well-known regression pitfall this clamp exists to guard against.

Debutants (new signings, promoted-club players, anyone with no prior PL
season) naturally have no usable prior signal (total_points == 0, so no
clean-sheets/points relationship to derive from either). Per
ARCHITECTURE.md section 5's debutant edge case, they're flagged
high_variance and given the player's official price as the rough
external signal instead (FPL's own staff price new players using
transfer fee/reputation/expected role -- a genuine judgment call worth
surfacing, not stats-derived).

That price signal is made *usable*, not just surfaced: for each
position, a simple linear regression of projected_points on price is
fit from the established (non-high_variance) players in that position
-- using their *final* projected_points, i.e. after the clean-sheets
substitution above for GKP/DEF, so debutants at those positions are
priced against the same improved signal, not the raw one -- then applied
to backfill debutants' projected_points from their price. Verified
against live data this price relationship is real and position-varying,
not noise (r=0.49-0.71 per position pre-clean-sheets-substitution; a
single global fit across all positions was both less accurate and
ignored that GKP/DEF/MID/FWD have different points-per-price shapes).
Debutants stay flagged high_variance=True throughout -- this makes their
number *comparable* to real projections for ranking purposes, it doesn't
claim the same confidence in it.
"""

import statistics

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.api.tools import POSITIONS, _availability_note, _set_piece_duties

# Positions where prior clean_sheets is a validated better predictor of
# next-season points than raw prior_points -- see module docstring. DEF
# was here too until a larger backtest sample showed the edge didn't hold.
CLEAN_SHEET_PROJECTION_POSITIONS = {"GKP"}

# bootstrap-static's status code for a player who has definitively left
# their listed club (permanent transfer out or a season-long loan away) --
# distinct from "i"/"s"/"d" (injured/suspended/doubtful), who are still on
# the club's books and can still be legitimately drafted/selected, just
# with some near-term availability risk (see _availability_note). Verified
# live this was a real bug, not theoretical: Chalobah ("Has joined Como
# permanently") was valued at 136 projected points as a trustworthy
# Chelsea DEF option despite no longer playing in the Premier League at
# all -- bootstrap-static's `removed` field, which would be the more
# obvious flag to check, stays False for these players (FPL hasn't purged
# them from the endpoint), so `status` is the only live signal that
# actually catches this.
DEPARTED_STATUS = "u"

# Below this many prior-season minutes, treat a season as significantly
# disrupted (injury/long absence) rather than a normal season the player
# simply underperformed in -- see _flag_price_value_mismatches. ~2000 of
# a possible ~3420 (38 x 90) leaves room for a genuine most-of-a-season
# player like Palmer (1954 min, confirmed live) while excluding a
# played-almost-every-game case like B.Fernandes (3065 min) -- the
# distinction that actually matters here, confirmed live: Fernandes also
# undershoots his price-implied points by a wide margin, but that's "the
# market overpriced an ordinary season," not "hidden value a truncated
# season is masking."
DISRUPTED_SEASON_MINUTES_THRESHOLD = 2000

# How far below a position's own price->points fit (in standard
# deviations of that fit's residuals) counts as a real gap worth flagging,
# not just normal scatter -- the fit's r is 0.49-0.71 depending on
# position (see debutant price fallback below), so plenty of players
# land 1 sigma either side of the line by chance alone. Verified live at
# 1.5: catches Isak (2.3σ, FWD), Palmer (2.6σ, MID), Maddison (2.7σ,
# MID), Havertz (1.6σ, FWD) -- all real 2025/26 injury-disrupted
# seasons for players with real reputations -- without also catching the
# ordinary ~1σ scatter every position has.
PRICE_VALUE_GAP_SIGMA = 1.5

# Weight given to the price-implied estimate (vs the player's own raw,
# season-truncated points) when a price_value_note fires. A straight
# average, not a full replacement: verified live that a full replacement
# (100% price-implied) is too aggressive -- it put Palmer at 205 projected
# points, ahead of nearly every MID's actual last season, when the goal
# is "make an appearance as a real, flagged possibility," not "assume the
# market's price is more correct than the season that actually happened."
# A 50/50 average of the two real signals (what they actually did in
# limited minutes, and what the market thinks they're worth) lands Isak
# at ~88 points (a plausible mid-round FWD) and Palmer at ~160 (a strong
# but not top-tier MID) instead.
PRICE_VALUE_ADJUSTMENT_WEIGHT = 0.5


def _season_has_started(bootstrap: dict) -> bool:
    return any(event["finished"] for event in bootstrap["events"])


def _fit_linear(xy_pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """Simple linear regression y = slope*x + intercept over `xy_pairs`.
    Returns (slope, intercept); (0.0, mean_y) if there's no x variance to
    fit against, (0.0, 0.0) if there are no pairs at all.
    """
    if not xy_pairs:
        return 0.0, 0.0

    n = len(xy_pairs)
    mean_x = sum(x for x, _ in xy_pairs) / n
    mean_y = sum(y for _, y in xy_pairs) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in xy_pairs)
    variance = sum((x - mean_x) ** 2 for x, _ in xy_pairs)
    if variance == 0:
        return 0.0, mean_y

    slope = covariance / variance
    intercept = mean_y - slope * mean_x
    return slope, intercept


def get_player_valuations(
    client: FPLClient | None = None, draft_client: DraftClient | None = None
) -> list[dict]:
    """One valuation entry per player, ranked by projected_points descending.
    Players who have definitively left their listed club (see
    DEPARTED_STATUS) are excluded entirely, not just flagged.

    Each entry: player_id, name, team, position, price, last_season_points
    (raw total_points signal, None if unavailable -- never backfilled,
    stays honest about what actually happened), last_season_clean_sheets
    (same deal, raw signal), last_season_minutes (same deal), projected_points
    (the value actually used for ranking -- see module docstring for how
    it's derived per position; adjusted, not just raw last_season_points,
    when price_value_note fires -- see PRICE_VALUE_ADJUSTMENT_WEIGHT),
    high_variance, availability_note (injury/suspension/doubt, None if
    fully available -- see _availability_note), set_piece_duties (see
    _set_piece_duties), price_value_note (see
    DISRUPTED_SEASON_MINUTES_THRESHOLD/PRICE_VALUE_GAP_SIGMA -- None unless
    flagged), draft_rank (FPL's own staff-curated overall pre-draft ranking,
    from the Draft API -- None unless `draft_client` is explicitly passed).

    `draft_client` is opt-in, not constructed automatically like `client`:
    fetching it is a second network call this function didn't previously
    make, and every existing caller/test that doesn't pass one should see
    zero behavior change (draft_rank just stays None for everyone) rather
    than a surprise network dependency. See draft/recommend.py for where
    it's actually used to re-rank recommendations.
    """
    client = client or FPLClient()
    bootstrap = client.get_bootstrap_static()
    teams_by_id = {team["id"]: team for team in bootstrap["teams"]}
    pre_season = not _season_has_started(bootstrap)

    if draft_client is None:
        source_elements = bootstrap["elements"]
        draft_ranks: dict[int, int] = {}
        price_by_id = {e["id"]: e["now_cost"] for e in bootstrap["elements"]}
    else:
        # When a draft_client is given, this pool gets looked up by
        # DRAFT-API-sourced element ids (every real caller -- trade.py,
        # recommend.py, state.py -- resolves choices/my-team/waivers ids
        # against it), so identity (id/name/position/team) must come from
        # the Draft API's own bootstrap-static, not be assumed to match
        # Classic's numbering for the same integer. Verified live
        # (league 36593, 2026-08) this assumption breaks for real: a
        # batch of ~27 recently-transferred players had DIVERGED ids
        # between the two APIs (e.g. id 580 was Araujo in Draft's data
        # but a different real person, Charles, in Classic's) -- exactly
        # the kind of player (freshly transferred in) an active Draft
        # roster is actually likely to contain, not an edge case.
        #
        # Draft's own bootstrap-static already carries everything else
        # this function needs (status, news, total_points, minutes,
        # clean_sheets, set-piece order fields, draft_rank) in the same
        # shape Classic's does -- only `now_cost` (price) is Classic-only.
        # That's cross-referenced by `code`, not id -- `code` is a stable
        # Opta-linked player identifier both APIs carry, distinct from
        # `id` (each API's own sequential index into its *current*
        # elements list, which is exactly what silently reassigns when
        # new players are added -- the root cause of the id divergence
        # this whole cross-reference exists to work around). An earlier
        # version of this cross-referenced by (first_name, second_name)
        # instead -- also correct (verified live it matched all 21 real
        # divergent cases at the time), but `code` is strictly more
        # robust: no theoretical risk of two players coincidentally
        # sharing a name, no accent/spelling-variant risk between the
        # two APIs' own text fields.
        draft_bootstrap = draft_client.get_bootstrap_static()
        source_elements = draft_bootstrap["elements"]
        draft_ranks = {e["id"]: e["draft_rank"] for e in draft_bootstrap["elements"]}
        classic_cost_by_code = {e["code"]: e["now_cost"] for e in bootstrap["elements"]}
        price_by_id = {
            e["id"]: classic_cost_by_code[e["code"]]
            for e in draft_bootstrap["elements"]
            if e["code"] in classic_cost_by_code
        }

    valuations = []
    for element in source_elements:
        if element["status"] == DEPARTED_STATUS:
            continue
        price_raw = price_by_id.get(element["id"])
        if price_raw is None:
            # No cross-referenced Classic price for this id (draft_client
            # path only -- e.g. a genuinely new-to-the-game player Classic
            # hasn't listed at all yet) -- can't value what can't be
            # priced, so skip rather than guess.
            continue
        last_season_points = element["total_points"] if pre_season else None
        last_season_clean_sheets = element["clean_sheets"] if pre_season else None
        last_season_minutes = element["minutes"] if pre_season else None
        projected_points = last_season_points or None
        valuations.append(
            {
                "player_id": element["id"],
                "name": element["web_name"],
                "team": teams_by_id[element["team"]]["name"],
                "position": POSITIONS[element["element_type"]],
                "price": price_raw / 10,
                "last_season_points": last_season_points,
                "last_season_clean_sheets": last_season_clean_sheets,
                "last_season_minutes": last_season_minutes,
                "projected_points": projected_points,
                "high_variance": projected_points is None,
                "availability_note": _availability_note(element),
                "set_piece_duties": _set_piece_duties(element),
                "price_value_note": None,
                "draft_rank": draft_ranks.get(element["id"]),
            }
        )

    by_position: dict[str, list[dict]] = {}
    for v in valuations:
        by_position.setdefault(v["position"], []).append(v)

    for position, players in by_position.items():
        if position in CLEAN_SHEET_PROJECTION_POSITIONS:
            established = [p for p in players if p["projected_points"] is not None]
            if established:
                slope, intercept = _fit_linear(
                    [(p["last_season_clean_sheets"], p["projected_points"]) for p in established]
                )
                # Clamped to the observed range of established players' own
                # raw points -- a linear fit extrapolates without limit, and
                # applying it to a player at the extreme end of the
                # clean_sheets distribution (an elite keeper/defender) could
                # project them well above anyone's actual best season on
                # record. Verified live this was a real problem, not a
                # theoretical one: it inflated top-keeper VOR enough to
                # break the separately-validated goalkeeper-draft-timing
                # penalty (no penalty value produced a sane round
                # distribution -- either keepers leaked into round 1, or
                # 90%+ of all keeper picks got shoved into rounds 13-15).
                raw_points = [p["projected_points"] for p in established]
                lower_bound, upper_bound = min(raw_points), max(raw_points)
                for p in established:
                    derived = slope * p["last_season_clean_sheets"] + intercept
                    p["projected_points"] = max(lower_bound, min(derived, upper_bound))

        # Debutant price fallback -- runs for every position, after the
        # clean-sheets substitution above so GKP/DEF debutants get priced
        # against that improved signal, not the raw one.
        established = [p for p in players if p["projected_points"] is not None]
        slope, intercept = _fit_linear([(p["price"], p["projected_points"]) for p in established])
        for p in players:
            if p["projected_points"] is None:
                p["projected_points"] = max(0.0, slope * p["price"] + intercept)

        # Price-value mismatch flag: an established player priced well
        # above what their own last-season output would predict (per this
        # position's own price->points fit, reused from the debutant
        # fallback above) AND with a significantly disrupted season (see
        # DISRUPTED_SEASON_MINUTES_THRESHOLD) -- the combination that
        # distinguishes "hidden value a truncated season is masking" from
        # "the market just overpriced an ordinary season" (verified live:
        # B.Fernandes undershoots his price-implied points by a similar
        # margin to Isak, but played a near-full season -- not the same
        # case). Unlike availability_note, this DOES adjust projected_points
        # (see PRICE_VALUE_ADJUSTMENT_WEIGHT) -- verified live that leaving
        # it purely informational let a real elite-draft_rank player (Isak,
        # FPL's own draft_rank 5) sit at a *negative* VOR, invisible to any
        # ranking that reads projected_points/vor rather than this note.
        if len(established) > 1:
            residuals = [
                (slope * p["price"] + intercept) - p["projected_points"] for p in established
            ]
            residual_stdev = statistics.pstdev(residuals)
            if residual_stdev > 0:
                for p in established:
                    minutes = p["last_season_minutes"]
                    if minutes is None or minutes >= DISRUPTED_SEASON_MINUTES_THRESHOLD:
                        continue
                    implied = slope * p["price"] + intercept
                    raw_points = p["projected_points"]
                    gap = implied - raw_points
                    if gap >= PRICE_VALUE_GAP_SIGMA * residual_stdev:
                        adjusted = (
                            1 - PRICE_VALUE_ADJUSTMENT_WEIGHT
                        ) * raw_points + PRICE_VALUE_ADJUSTMENT_WEIGHT * implied
                        p["projected_points"] = adjusted
                        p["price_value_note"] = (
                            f"Priced at £{p['price']:.1f}m -- well above what last season's "
                            f"{raw_points:.0f} points alone would suggest for this position -- "
                            f"but played only {minutes} minutes. Possibly a season disrupted by "
                            "injury/absence rather than a real decline, so projected_points has "
                            f"been adjusted to {adjusted:.0f} (a straight average of last "
                            f"season's raw {raw_points:.0f} and this price's implied "
                            f"{implied:.0f}) rather than trusting the raw points figure alone."
                        )

    valuations.sort(key=lambda v: v["projected_points"], reverse=True)
    return valuations
