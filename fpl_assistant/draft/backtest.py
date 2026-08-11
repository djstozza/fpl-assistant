"""Backtest the valuation model's core assumption (ARCHITECTURE.md's
"Backtesting the valuation model" v1 consideration): does a player's
prior-season total_points actually predict their following season's
points well enough to trust as a projection? Separate from the
agent-level eval harness (fpl_assistant/eval/) -- this validates the
*projection formula* itself (get_player_valuations' core assumption,
see draft/valuation.py), not whether the assistant uses tools correctly.

Uses the two most recently *completed* consecutive seasons (not the
upcoming one, which hasn't been played) so both "projection" and "actual
outcome" are real, historical fact -- exactly analogous to what the live
model does right now (this season's projection = last season's points).
Sourced from element-summary's history_past field per player (no bulk
historical endpoint exists in the classic FPL API) -- cached locally
since history_past is immutable, so re-running this doesn't repeatedly
hammer the undocumented API.

Simplification, not a bug: "the last two entries" in history_past are
treated as consecutive seasons. A player who dropped out of the top
flight for a season (relegated then promoted back) would have a gap --
still "the two most recent seasons this player was in the game," a
reasonable definition, just not guaranteed back-to-back years.
"""

import math

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.tools import POSITIONS
from fpl_assistant.cache import DEFAULT_CACHE_DIR, FileCache

HISTORY_CACHE_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days -- history_past is immutable
DEFAULT_SAMPLE_SIZE_PER_POSITION = 40
DEFAULT_TOP_N = 20
# prior_saves was tested and dropped (r=0.57 for GKP, weaker than both
# prior_points at 0.68 and prior_clean_sheets at 0.71) -- not included as
# a default candidate.
#
# prior_tackles, prior_recoveries, and prior_cbi are kept as candidates
# for visibility but will always score r=0.00 (zero variance): verified
# live that element-summary's history_past has these hardcoded to 0 for
# every player and every season -- they're only populated as live
# per-gameweek stats for the 2026/27 defensive-contribution scoring rule,
# never backfilled into historical season summaries. Not a real null
# result, just missing data; don't re-test these until FPL backfills
# history_past (if ever).
#
# prior_defensive_contribution IS populated historically and was tested
# properly: at n=75 MID pairs it has the best raw correlation of any MID
# candidate (r=0.52 vs r=0.37 prior_points, r=0.42 prior_clean_sheets),
# but a *worse* top-10 overlap (3/10 vs 4/10 for both) -- the metric that
# actually reflects draft-ranking quality (see score_backtest's
# docstring). Correlation improving while top_n_overlap gets worse is
# exactly the failure mode top_n_overlap exists to catch: not integrated
# into valuation.py on that basis. For DEF/FWD it's not competitive with
# what's already used either. Kept as a candidate here (not dropped)
# since it's real data and a re-check after a full season of the new
# scoring rule feeding into history_past could plausibly change this.
DEFAULT_PREDICTOR_KEYS = (
    "prior_points",
    "prior_xgi",
    "prior_clean_sheets",
    "prior_tackles",
    "prior_recoveries",
    "prior_cbi",
    "prior_defensive_contribution",
)


def _cached_element_summary(client: FPLClient, cache: FileCache, player_id: int) -> dict:
    return cache.get_or_fetch(
        f"element_summary_{player_id}",
        lambda: client.get_element_summary(player_id),
        HISTORY_CACHE_TTL_SECONDS,
    )


def get_backtest_pairs(
    client: FPLClient | None = None,
    cache: FileCache | None = None,
    sample_size_per_position: int = DEFAULT_SAMPLE_SIZE_PER_POSITION,
) -> list[dict]:
    """(prior_points, actual_points) pairs from the two most recently
    completed consecutive seasons, for a sample of established players.

    Sampled by current price (highest first) *within each position*, not
    globally -- goalkeepers are priced far lower than outfield players
    across the board (the live game's most expensive keeper costs less
    than a mid-tier forward), so a single global top-N-by-price sample
    was leaving GKP with essentially zero representation. Established,
    relevant players are what a draft valuation actually needs to get
    right, not fringe players with barely any minutes either season.
    Players with fewer than 2 completed seasons on record (debutants --
    the case this formula was never meant to cover, see valuation.py)
    are skipped.
    """
    client = client or FPLClient()
    cache = cache or FileCache(DEFAULT_CACHE_DIR / "backtest")

    bootstrap = client.get_bootstrap_static()
    teams_by_id = {t["id"]: t for t in bootstrap["teams"]}

    by_position: dict[str, list[dict]] = {}
    for e in bootstrap["elements"]:
        by_position.setdefault(POSITIONS[e["element_type"]], []).append(e)

    elements = []
    for position_elements in by_position.values():
        position_elements.sort(key=lambda e: e["now_cost"], reverse=True)
        elements.extend(position_elements[:sample_size_per_position])

    pairs = []
    for element in elements:
        summary = _cached_element_summary(client, cache, element["id"])
        history_past = summary.get("history_past", [])
        if len(history_past) < 2:
            continue
        prior, actual = history_past[-2], history_past[-1]
        pairs.append(
            {
                "player_id": element["id"],
                "name": element["web_name"],
                "team": teams_by_id[element["team"]]["name"],
                "position": POSITIONS[element["element_type"]],
                "prior_season": prior["season_name"],
                "prior_points": prior["total_points"],
                "prior_minutes": prior["minutes"],
                # expected_goal_involvements (xG + xA) comes back as a
                # string from the API ("12.34"), like the other expected_*
                # fields -- cast once here so every consumer gets a float.
                "prior_xgi": float(prior["expected_goal_involvements"]),
                "prior_clean_sheets": prior["clean_sheets"],
                "prior_tackles": prior["tackles"],
                "prior_recoveries": prior["recoveries"],
                "prior_cbi": prior["clearances_blocks_interceptions"],
                "prior_defensive_contribution": prior["defensive_contribution"],
                "actual_season": actual["season_name"],
                "actual_points": actual["total_points"],
            }
        )
    return pairs


def _correlation(pairs: list[tuple[float, float]]) -> float:
    n = len(pairs)
    if n < 2:
        return 0.0
    mean_x = sum(x for x, _ in pairs) / n
    mean_y = sum(y for _, y in pairs) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    variance_x = sum((x - mean_x) ** 2 for x, _ in pairs)
    variance_y = sum((y - mean_y) ** 2 for _, y in pairs)
    if variance_x == 0 or variance_y == 0:
        return 0.0
    return covariance / math.sqrt(variance_x * variance_y)


def score_backtest(pairs: list[dict], top_n: int = DEFAULT_TOP_N, predictor_key: str = "prior_points") -> dict:
    """Summary stats for how well pairs[predictor_key] predicts actual_points.

    Defaults to "prior_points" -- the current model's actual projection
    formula, used literally (as-is, no rescaling), since that's exactly
    what get_player_valuations does. Pass a different predictor_key (e.g.
    "prior_xgi") to score a *candidate* signal the same way, for a fair,
    like-for-like comparison -- see compare_predictors.

    MAE/RMSE are only meaningful when predictor_key is already on a
    points-like scale (as prior_points is); a rate-based candidate like
    prior_xgi will show a large but not directly interpretable MAE/RMSE
    since its units aren't points -- correlation and top_n_overlap are
    the scale-independent comparisons that matter there.

    top_n_overlap is the draft-relevant metric: of the top-N players by
    the predictor, how many were still top-N by actual next-season
    points -- VOR/draft strategy depends on relative ranking, not exact
    point values, so this matters more than raw prediction error.
    """
    if not pairs:
        return {
            "n": 0,
            "correlation": 0.0,
            "mean_absolute_error": 0.0,
            "rmse": 0.0,
            "top_n": 0,
            "top_n_overlap": 0,
            "top_n_overlap_pct": 0.0,
        }

    xy = [(p[predictor_key], p["actual_points"]) for p in pairs]
    n = len(xy)
    mean_absolute_error = sum(abs(y - x) for x, y in xy) / n
    rmse = math.sqrt(sum((y - x) ** 2 for x, y in xy) / n)

    effective_top_n = min(top_n, n)
    by_predictor = sorted(pairs, key=lambda p: p[predictor_key], reverse=True)[:effective_top_n]
    by_actual = sorted(pairs, key=lambda p: p["actual_points"], reverse=True)[:effective_top_n]
    top_by_predictor_ids = {p["player_id"] for p in by_predictor}
    top_by_actual_ids = {p["player_id"] for p in by_actual}
    overlap = len(top_by_predictor_ids & top_by_actual_ids)

    return {
        "n": n,
        "correlation": _correlation(xy),
        "mean_absolute_error": mean_absolute_error,
        "rmse": rmse,
        "top_n": effective_top_n,
        "top_n_overlap": overlap,
        "top_n_overlap_pct": overlap / effective_top_n if effective_top_n else 0.0,
    }


def compare_predictors(
    pairs: list[dict], predictor_keys: tuple[str, ...] = DEFAULT_PREDICTOR_KEYS, top_n: int = 10
) -> dict:
    """Score multiple candidate predictors against the same actual_points
    outcome, per position -- a fair, like-for-like comparison (same
    players, same seasons, same top_n) rather than separate uncoordinated
    runs. Doesn't fit any new formula/regression on this data (which,
    with only ~30 players per position, would risk overfitting the very
    sample it's being judged against) -- purely compares raw candidate
    signals so a genuinely stronger one can be identified before it's
    trusted enough to build a formula around.
    """
    results: dict[str, dict[str, dict]] = {}
    for position in ["GKP", "DEF", "MID", "FWD"]:
        position_pairs = [p for p in pairs if p["position"] == position]
        if not position_pairs:
            continue
        results[position] = {
            key: score_backtest(position_pairs, top_n=top_n, predictor_key=key)
            for key in predictor_keys
        }
    return results


def print_predictor_comparison(
    pairs: list[dict], predictor_keys: tuple[str, ...] = DEFAULT_PREDICTOR_KEYS, top_n: int = 10
) -> None:
    results = compare_predictors(pairs, predictor_keys=predictor_keys, top_n=top_n)
    if not results:
        print("No backtest pairs available.")
        return

    header = "Position".ljust(10) + "".join(key.ljust(24) for key in predictor_keys)
    print(header)
    print("-" * len(header))
    for position, by_key in results.items():
        row = position.ljust(10)
        for key in predictor_keys:
            stats = by_key[key]
            row += f"r={stats['correlation']:+.2f} top{stats['top_n']}={stats['top_n_overlap']}/{stats['top_n']}".ljust(24)
        print(row)


def print_report(pairs: list[dict]) -> None:
    overall = score_backtest(pairs)
    if overall["n"] == 0:
        print("No backtest pairs available (no players with 2+ completed seasons in the sample).")
        return

    print(
        f"Overall (n={overall['n']}): r={overall['correlation']:.3f}  "
        f"MAE={overall['mean_absolute_error']:.1f}  RMSE={overall['rmse']:.1f}"
    )
    print(
        f"  Top-{overall['top_n']} overlap: {overall['top_n_overlap']}/{overall['top_n']} "
        f"({100 * overall['top_n_overlap_pct']:.0f}%) of last season's top players stayed top"
    )
    print()

    for position in ["GKP", "DEF", "MID", "FWD"]:
        position_pairs = [p for p in pairs if p["position"] == position]
        if not position_pairs:
            continue
        stats = score_backtest(position_pairs, top_n=10)
        print(
            f"{position} (n={stats['n']:3}): r={stats['correlation']:.3f}  "
            f"MAE={stats['mean_absolute_error']:5.1f}  "
            f"top-{stats['top_n']} overlap={stats['top_n_overlap']}/{stats['top_n']}"
        )


def main():
    from dotenv import load_dotenv

    load_dotenv()
    pairs = get_backtest_pairs()
    print_report(pairs)
    print()
    print(f"Candidate predictor comparison ({', '.join(DEFAULT_PREDICTOR_KEYS)}):")
    print_predictor_comparison(pairs)


if __name__ == "__main__":
    main()
