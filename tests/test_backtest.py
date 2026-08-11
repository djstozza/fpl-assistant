from unittest.mock import MagicMock

from fpl_assistant.cache import FileCache
from fpl_assistant.draft.backtest import (
    _correlation,
    compare_predictors,
    get_backtest_pairs,
    print_predictor_comparison,
    print_report,
    score_backtest,
)

TEAMS = [{"id": 1, "name": "Arsenal"}]


def element(id_, name, element_type, now_cost):
    return {"id": id_, "web_name": name, "team": 1, "element_type": element_type, "now_cost": now_cost}


def history_entry(
    season_name,
    total_points,
    minutes=2000,
    expected_goal_involvements="5.00",
    clean_sheets=0,
    tackles=0,
    recoveries=0,
    clearances_blocks_interceptions=0,
    defensive_contribution=0,
):
    return {
        "season_name": season_name,
        "total_points": total_points,
        "minutes": minutes,
        "expected_goal_involvements": expected_goal_involvements,
        "clean_sheets": clean_sheets,
        "tackles": tackles,
        "recoveries": recoveries,
        "clearances_blocks_interceptions": clearances_blocks_interceptions,
        "defensive_contribution": defensive_contribution,
    }


def make_client(elements, summaries):
    """summaries: {player_id: history_past list}"""
    client = MagicMock()
    client.get_bootstrap_static.return_value = {"teams": TEAMS, "elements": elements}
    client.get_element_summary.side_effect = lambda pid: {
        "history_past": summaries.get(pid, [])
    }
    return client


# -- _correlation -------------------------------------------------------


def test_correlation_perfect_positive():
    pairs = [(1, 10), (2, 20), (3, 30), (4, 40)]
    assert _correlation(pairs) > 0.999


def test_correlation_perfect_negative():
    pairs = [(1, 40), (2, 30), (3, 20), (4, 10)]
    assert _correlation(pairs) < -0.999


def test_correlation_no_x_variance_returns_zero():
    pairs = [(5, 10), (5, 20), (5, 30)]
    assert _correlation(pairs) == 0.0


def test_correlation_fewer_than_two_pairs_returns_zero():
    assert _correlation([]) == 0.0
    assert _correlation([(1, 2)]) == 0.0


# -- score_backtest -------------------------------------------------------


def pair(player_id, prior, actual, position="MID", prior_xgi=0.0, prior_clean_sheets=0):
    return {
        "player_id": player_id,
        "name": f"P{player_id}",
        "team": "Arsenal",
        "position": position,
        "prior_season": "2024/25",
        "prior_points": prior,
        "prior_minutes": 2000,
        "prior_xgi": prior_xgi,
        "prior_clean_sheets": prior_clean_sheets,
        "prior_tackles": 0,
        "prior_recoveries": 0,
        "prior_cbi": 0,
        "prior_defensive_contribution": 0,
        "actual_season": "2025/26",
        "actual_points": actual,
    }


def test_score_backtest_empty_returns_zeroed_stats():
    result = score_backtest([])
    assert result["n"] == 0
    assert result["correlation"] == 0.0
    assert result["top_n_overlap"] == 0


def test_score_backtest_computes_mae_and_rmse():
    pairs = [pair(1, 100, 90), pair(2, 50, 60)]  # errors: -10, +10

    result = score_backtest(pairs, top_n=2)

    assert result["n"] == 2
    assert result["mean_absolute_error"] == 10.0
    assert result["rmse"] == 10.0


def test_score_backtest_top_n_overlap_counts_players_who_stayed_top():
    pairs = [
        pair(1, 100, 90),  # top by prior AND top by actual
        pair(2, 90, 95),  # top by prior AND top by actual
        pair(3, 10, 100),  # not top by prior, but top by actual
        pair(4, 5, 5),  # not top by either
    ]

    result = score_backtest(pairs, top_n=2)

    # top-2 by prior: players 1, 2. top-2 by actual: players 3, 2.
    # overlap = {1, 2} & {3, 2} = {2} -> 1
    assert result["top_n_overlap"] == 1
    assert result["top_n_overlap_pct"] == 0.5


def test_score_backtest_top_n_clamped_to_available_pairs():
    pairs = [pair(1, 100, 90), pair(2, 50, 60)]

    result = score_backtest(pairs, top_n=50)

    assert result["top_n"] == 2


# -- get_backtest_pairs -------------------------------------------------------


def test_get_backtest_pairs_skips_players_with_fewer_than_two_seasons():
    elements = [element(1, "NoHistory", 3, 100), element(2, "OneSeason", 3, 90)]
    summaries = {
        1: [],
        2: [history_entry("2025/26", 150)],
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(client=client, cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()))

    assert result == []


def test_get_backtest_pairs_uses_last_two_seasons():
    elements = [element(1, "Veteran", 3, 100)]
    summaries = {
        1: [
            history_entry("2022/23", 50),
            history_entry("2023/24", 80),
            history_entry(
                "2024/25", 120, minutes=2500, expected_goal_involvements="12.34", clean_sheets=9
            ),
            history_entry("2025/26", 140),
        ]
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(client=client, cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()))

    assert len(result) == 1
    assert result[0]["prior_season"] == "2024/25"
    assert result[0]["prior_points"] == 120
    assert result[0]["actual_season"] == "2025/26"
    assert result[0]["actual_points"] == 140
    assert result[0]["name"] == "Veteran"
    assert result[0]["team"] == "Arsenal"
    assert result[0]["position"] == "MID"
    assert result[0]["prior_minutes"] == 2500
    assert result[0]["prior_xgi"] == 12.34
    assert result[0]["prior_clean_sheets"] == 9


def test_get_backtest_pairs_casts_xgi_string_to_float():
    # expected_goal_involvements comes back from the API as a string
    # (e.g. "0.00"), same as the other expected_* fields.
    elements = [element(1, "Player", 4, 100)]
    summaries = {1: [history_entry("2024/25", 50, expected_goal_involvements="7.89"), history_entry("2025/26", 60)]}
    client = make_client(elements, summaries)

    result = get_backtest_pairs(client=client, cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()))

    assert result[0]["prior_xgi"] == 7.89
    assert isinstance(result[0]["prior_xgi"], float)


def test_get_backtest_pairs_respects_sample_size_sorted_by_price():
    elements = [
        element(1, "Cheap", 3, 50),
        element(2, "Expensive", 3, 150),
        element(3, "Mid", 3, 100),
    ]
    summaries = {
        pid: [history_entry("2024/25", 100), history_entry("2025/26", 110)] for pid in (1, 2, 3)
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(
        client=client,
        cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()),
        sample_size_per_position=2,
    )

    assert {r["name"] for r in result} == {"Expensive", "Mid"}


def test_get_backtest_pairs_samples_within_each_position_independently():
    # Regression: sampling "top N by price globally" would leave cheap
    # positions (e.g. GKP, always priced below outfield players)
    # essentially unsampled. Each position must get its own top-N.
    elements = [
        element(1, "ExpensiveFWD", 4, 150),
        element(2, "MidFWD", 4, 120),
        element(3, "CheapGKP", 1, 45),  # cheaper than every FWD above
    ]
    summaries = {
        pid: [history_entry("2024/25", 100), history_entry("2025/26", 110)] for pid in (1, 2, 3)
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(
        client=client,
        cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()),
        sample_size_per_position=1,
    )

    # Top-1 FWD (ExpensiveFWD) and top-1 GKP (CheapGKP, the only one) --
    # not just the top-1 globally, which would exclude the GKP entirely.
    assert {r["name"] for r in result} == {"ExpensiveFWD", "CheapGKP"}


def test_get_backtest_pairs_uses_the_cache_not_a_fresh_fetch_every_time():
    elements = [element(1, "Veteran", 3, 100)]
    summaries = {1: [history_entry("2024/25", 120), history_entry("2025/26", 140)]}
    client = make_client(elements, summaries)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        cache = FileCache(Path(tmp))
        get_backtest_pairs(client=client, cache=cache)
        get_backtest_pairs(client=client, cache=cache)

    assert client.get_element_summary.call_count == 1


# -- print_report -------------------------------------------------------


def test_print_report_handles_empty_pairs_without_crashing(capsys):
    print_report([])
    assert "No backtest pairs available" in capsys.readouterr().out


def test_print_report_prints_overall_and_per_position_stats(capsys):
    pairs = [
        pair(1, 100, 90, position="GKP"),
        pair(2, 150, 140, position="FWD"),
    ]

    print_report(pairs)

    output = capsys.readouterr().out
    assert "Overall (n=2)" in output
    assert "GKP" in output
    assert "FWD" in output


# -- score_backtest predictor_key / compare_predictors -----------------------


def test_score_backtest_can_score_an_alternative_predictor_key():
    pairs = [
        pair(1, prior=100, actual=90, prior_xgi=5.0),
        pair(2, prior=10, actual=95, prior_xgi=50.0),  # bad by points, good by xgi
    ]

    by_points = score_backtest(pairs, top_n=1, predictor_key="prior_points")
    by_xgi = score_backtest(pairs, top_n=1, predictor_key="prior_xgi")

    # top-1 by points is player 1 (misses actual top scorer, player 2) --
    # top-1 by xgi is player 2 (matches the actual top scorer).
    assert by_points["top_n_overlap"] == 0
    assert by_xgi["top_n_overlap"] == 1


def test_compare_predictors_scores_each_predictor_per_position():
    pairs = [
        pair(1, 100, 90, position="FWD", prior_xgi=5.0),
        pair(2, 80, 85, position="FWD", prior_xgi=6.0),
        pair(3, 50, 55, position="DEF", prior_xgi=1.0),
    ]

    results = compare_predictors(pairs, predictor_keys=("prior_points", "prior_xgi"), top_n=1)

    assert set(results.keys()) == {"FWD", "DEF"}
    assert set(results["FWD"].keys()) == {"prior_points", "prior_xgi"}
    assert results["FWD"]["prior_points"]["n"] == 2
    assert results["DEF"]["prior_points"]["n"] == 1


def test_compare_predictors_skips_positions_with_no_pairs():
    pairs = [pair(1, 100, 90, position="MID")]

    results = compare_predictors(pairs)

    assert set(results.keys()) == {"MID"}


def test_print_predictor_comparison_handles_no_pairs(capsys):
    print_predictor_comparison([])
    assert "No backtest pairs available" in capsys.readouterr().out


def test_print_predictor_comparison_prints_a_row_per_position(capsys):
    pairs = [
        pair(1, 100, 90, position="GKP", prior_xgi=1.0),
        pair(2, 80, 70, position="MID", prior_xgi=8.0),
    ]

    print_predictor_comparison(pairs)

    output = capsys.readouterr().out
    assert "GKP" in output
    assert "MID" in output
    assert "prior_points" in output
    assert "prior_xgi" in output
