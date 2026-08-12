from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.vor import (
    blended_effective_vor,
    blended_percentile,
    compute_vor,
    get_valuations_with_vor,
)


def val(player_id, name, position, projected_points, high_variance=False):
    return {
        "player_id": player_id,
        "name": name,
        "team": "Team",
        "position": position,
        "price": 5.0,
        "last_season_points": projected_points,
        "projected_points": projected_points,
        "high_variance": high_variance,
    }


def test_compute_vor_subtracts_replacement_level_points():
    # league_size=1, SQUAD_SLOTS["GKP"]=2 -> replacement_rank=2 -> the 3rd
    # best (index 2) GKP is replacement level.
    valuations = [
        val(1, "Best", "GKP", 100),
        val(2, "Second", "GKP", 80),
        val(3, "Replacement", "GKP", 50),
        val(4, "Worst", "GKP", 10),
    ]

    result = compute_vor(valuations, league_size=1)

    by_name = {v["name"]: v for v in result}
    assert by_name["Best"]["vor"] == 50  # 100 - 50
    assert by_name["Second"]["vor"] == 30  # 80 - 50
    assert by_name["Replacement"]["vor"] == 0  # 50 - 50
    assert by_name["Worst"]["vor"] == -40  # 10 - 50


def test_compute_vor_positions_computed_independently():
    valuations = [
        val(1, "GK1", "GKP", 100),
        val(2, "GK2", "GKP", 10),
        val(3, "GK3", "GKP", 5),
        val(4, "FWD1", "FWD", 200),
        val(5, "FWD2", "FWD", 190),
        val(6, "FWD3", "FWD", 180),
        val(7, "FWD4", "FWD", 5),
    ]
    # league_size=1 -> GKP replacement_rank=2, FWD replacement_rank=3

    result = compute_vor(valuations, league_size=1)

    by_name = {v["name"]: v for v in result}
    assert by_name["GK1"]["vor"] == 95  # replacement = GK3 = 5
    assert by_name["FWD1"]["vor"] == 195  # replacement = FWD4 = 5


def test_compute_vor_falls_back_to_zero_when_position_pool_too_small():
    # Only 2 GKP with a projection but league_size=5 needs 10 -- replacement
    # level can't be determined from the pool, falls back to 0.
    valuations = [val(1, "GK1", "GKP", 100), val(2, "GK2", "GKP", 50)]

    result = compute_vor(valuations, league_size=5)

    assert result[0]["vor"] == 100
    assert result[1]["vor"] == 50


def test_compute_vor_high_variance_players_get_none_and_are_excluded_from_replacement_pool():
    valuations = [
        val(1, "Established", "MID", 100),
        val(2, "Debutant", "MID", None, high_variance=True),
    ]

    result = compute_vor(valuations, league_size=1)

    by_name = {v["name"]: v for v in result}
    assert by_name["Debutant"]["vor"] is None
    # Debutant must not count toward the replacement-level pool for MID --
    # only "Established" has a projection, so with SQUAD_SLOTS["MID"]=5 and
    # league_size=1 (replacement_rank=5), the pool of 1 is smaller than 5,
    # replacement falls back to 0.
    assert by_name["Established"]["vor"] == 100


def test_compute_vor_sorts_descending_with_high_variance_last():
    valuations = [
        val(1, "Debutant", "MID", None, high_variance=True),
        val(2, "Low", "MID", 10),
        val(3, "High", "MID", 100),
    ]

    result = compute_vor(valuations, league_size=1)

    assert [v["name"] for v in result] == ["High", "Low", "Debutant"]


def test_compute_vor_zero_vor_sorts_correctly_not_as_missing():
    # Regression: a real vor of exactly 0 (falsy) must sort by its actual
    # value, not get treated like a None/high-variance entry.
    valuations = [
        val(1, "Negative", "GKP", 10),
        val(2, "Zero", "GKP", 50),
        val(3, "Positive", "GKP", 100),
    ]
    # league_size=1 -> replacement_rank=2 -> replacement = "Negative" (10)
    # so vors: Positive=90, Zero=40, Negative=0

    result = compute_vor(valuations, league_size=1)

    assert [v["name"] for v in result] == ["Positive", "Zero", "Negative"]
    assert result[-1]["vor"] == 0


def test_compute_vor_rejects_non_positive_league_size():
    with pytest.raises(ValueError, match="league_size must be positive"):
        compute_vor([val(1, "A", "GKP", 10)], league_size=0)

    with pytest.raises(ValueError, match="league_size must be positive"):
        compute_vor([val(1, "A", "GKP", 10)], league_size=-3)


def test_get_valuations_with_vor_composes_valuation_and_vor(monkeypatch):
    fake_valuations = [val(1, "A", "GKP", 10), val(2, "B", "GKP", 5)]
    monkeypatch.setattr(
        "fpl_assistant.draft.vor.get_player_valuations",
        lambda client=None, draft_client=None: fake_valuations,
    )

    result = get_valuations_with_vor(league_size=1, client=MagicMock())

    assert result[0]["name"] == "A"
    assert "vor" in result[0]


def candidate(player_id, name, vor, draft_rank=None):
    return {"player_id": player_id, "name": name, "vor": vor, "draft_rank": draft_rank}


def test_blended_percentile_degrades_to_pure_vor_when_no_draft_rank_present():
    # Uniformly halving every percentile would preserve order but distort
    # blended_effective_vor's points-scale remap (see that function's
    # docstring) -- must skip blending entirely instead.
    candidates = [candidate(1, "A", 100), candidate(2, "B", 90), candidate(3, "C", 80)]

    result = blended_percentile(candidates)

    assert result == {1: 1.0, 2: 0.5, 3: 0.0}


def test_blended_percentile_surfaces_hidden_gem():
    # C has only the 3rd-best VOR here but the single best draft_rank --
    # same "Isak" pattern this session found live (VOR-ranked ~106th
    # after an injury-hit season, FPL's own draft_rank 5th).
    candidates = [
        candidate(1, "A", 100, draft_rank=100),
        candidate(2, "B", 90, draft_rank=90),
        candidate(3, "C", 80, draft_rank=1),
        candidate(4, "D", 70, draft_rank=80),
        candidate(5, "E", 60, draft_rank=70),
    ]

    result = blended_percentile(candidates)

    assert result[3] == pytest.approx(0.75)
    assert result[1] == pytest.approx(0.5)
    assert result[2] == pytest.approx(0.5)
    assert max(result, key=result.get) == 3


def test_blended_percentile_missing_draft_rank_on_one_player_gets_worst_case():
    candidates = [candidate(1, "A", 100, draft_rank=1), candidate(2, "B", 50)]

    result = blended_percentile(candidates)

    # A: 0.5*1.0(vor) + 0.5*1.0(draft_rank) = 1.0
    # B: 0.5*0.0(vor) + 0.5*0.0(missing draft_rank) = 0.0
    assert result == {1: 1.0, 2: 0.0}


def test_blended_percentile_single_candidate_is_always_top():
    assert blended_percentile([candidate(1, "A", 100)]) == {1: 1.0}


def test_blended_effective_vor_is_identity_when_no_draft_rank_present():
    candidates = [candidate(1, "A", 100), candidate(2, "B", 90), candidate(3, "C", 80)]

    result = blended_effective_vor(candidates)

    assert result == {1: 100, 2: 90, 3: 80}


def test_blended_effective_vor_remaps_hidden_gem_above_its_raw_vor():
    candidates = [
        candidate(1, "A", 100, draft_rank=100),
        candidate(2, "B", 90, draft_rank=90),
        candidate(3, "C", 80, draft_rank=1),
        candidate(4, "D", 70, draft_rank=80),
        candidate(5, "E", 60, draft_rank=70),
    ]

    result = blended_effective_vor(candidates)

    # C's blended percentile (0.75) maps onto B's raw vor (90) -- boosted
    # above its own raw vor (80), while staying a real value drawn from
    # this candidate set's actual VOR distribution, not an invented number.
    assert result[3] == 90
    assert result[1] == 80  # A's own vor-rank slot is now occupied by C


def test_blended_effective_vor_single_candidate_returns_own_vor():
    assert blended_effective_vor([candidate(1, "A", 42)]) == {1: 42}
