from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.constraints import SQUAD_SLOTS
from fpl_assistant.draft.recommend import (
    DRAFT_RANK_BLEND_WEIGHT,
    _rank_targets_by_blended_score,
    get_draft_recommendation,
)


def player(player_id, name, position, team, vor, draft_rank=None):
    return {
        "player_id": player_id,
        "name": name,
        "position": position,
        "team": team,
        "price": 5.0,
        "last_season_points": vor,
        "projected_points": vor,
        "high_variance": False,
        "vor": vor,
        "draft_rank": draft_rank,
    }


def build_pool(league_size: int) -> list[dict]:
    """Enough players per position, each on a distinct club, that a full
    league_size-team draft completes without exhausting any position or
    hitting the club cap.
    """
    pool = []
    player_id = 1
    for position, slots in SQUAD_SLOTS.items():
        needed = league_size * slots + 10
        for i in range(needed):
            pool.append(
                player(player_id, f"{position}{i}", position, f"{position}Club{i}", 1000 - i)
            )
            player_id += 1
    return sorted(pool, key=lambda p: p["vor"], reverse=True)


def patch_pool(monkeypatch, pool):
    monkeypatch.setattr(
        "fpl_assistant.draft.recommend.get_valuations_with_vor",
        lambda league_size, client=None, draft_client=None: pool,
    )
    # get_draft_recommendation constructs a real DraftClient by default
    # (see module docstring) -- avoid that network dependency in tests
    # that don't care about draft_rank blending specifically.
    monkeypatch.setattr(
        "fpl_assistant.draft.recommend.DraftClient", lambda: MagicMock()
    )


def test_pre_draft_mode_produces_one_entry_per_round(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)

    result = get_draft_recommendation(seed_position=1, league_size=4, client=MagicMock())

    assert len(result) == 15
    assert [r["round"] for r in result] == list(range(1, 16))


def test_first_round_overall_pick_equals_seed_position(monkeypatch):
    pool = build_pool(league_size=6)
    patch_pool(monkeypatch, pool)

    result = get_draft_recommendation(seed_position=4, league_size=6, client=MagicMock())

    assert result[0]["overall_pick"] == 4


def test_targets_ranked_by_vor_and_respect_targets_per_round(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)

    result = get_draft_recommendation(
        seed_position=1, league_size=4, targets_per_round=2, client=MagicMock()
    )

    first_round_targets = result[0]["targets"]
    assert len(first_round_targets) == 2
    assert first_round_targets[0]["vor"] >= first_round_targets[1]["vor"]


def test_mid_draft_mode_starts_at_the_correct_round(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)
    # Already drafted 2 players -> next recommendation should be round 3.
    already_drafted = [pool[0]["player_id"], pool[1]["player_id"]]

    result = get_draft_recommendation(
        seed_position=1,
        league_size=4,
        current_roster=already_drafted,
        drafted_players=already_drafted,
        client=MagicMock(),
    )

    assert result[0]["round"] == 3
    assert [r["round"] for r in result] == list(range(3, 16))


def test_drafted_players_excluded_from_targets_even_if_not_on_current_roster(monkeypatch):
    pool = build_pool(league_size=2)
    patch_pool(monkeypatch, pool)
    top_gkp = next(p for p in pool if p["position"] == "GKP")

    with_top = get_draft_recommendation(seed_position=1, league_size=2, client=MagicMock())
    without_top = get_draft_recommendation(
        seed_position=1,
        league_size=2,
        drafted_players=[top_gkp["player_id"]],
        client=MagicMock(),
    )

    with_names = {t["name"] for t in with_top[0]["targets"]}
    without_names = {t["name"] for t in without_top[0]["targets"]}
    assert top_gkp["name"] in with_names  # sanity: it's the best GKP, should be a top target
    assert top_gkp["name"] not in without_names


def test_current_roster_already_full_returns_empty_list(monkeypatch):
    pool = build_pool(league_size=1)
    patch_pool(monkeypatch, pool)
    full_roster_ids = []
    for position, slots in SQUAD_SLOTS.items():
        candidates = [p for p in pool if p["position"] == position][:slots]
        full_roster_ids.extend(p["player_id"] for p in candidates)

    result = get_draft_recommendation(
        seed_position=1, league_size=1, current_roster=full_roster_ids, client=MagicMock()
    )

    assert result == []


def test_rejects_unknown_player_id_in_current_roster(monkeypatch):
    pool = build_pool(league_size=2)
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="unknown player_id"):
        get_draft_recommendation(
            seed_position=1, league_size=2, current_roster=[999999], client=MagicMock()
        )


def test_rejects_current_roster_with_too_many_of_one_position(monkeypatch):
    pool = build_pool(league_size=2)
    patch_pool(monkeypatch, pool)
    three_gkps = [p["player_id"] for p in pool if p["position"] == "GKP"][:3]

    with pytest.raises(ValueError, match="too many GKP"):
        get_draft_recommendation(
            seed_position=1, league_size=2, current_roster=three_gkps, client=MagicMock()
        )


def test_rejects_current_roster_exceeding_max_per_club(monkeypatch):
    pool = [
        player(1, "A", "GKP", "Arsenal", 100),
        player(2, "B", "DEF", "Arsenal", 90),
        player(3, "C", "MID", "Arsenal", 80),
        player(4, "D", "FWD", "Arsenal", 70),
    ]
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="too many players from Arsenal"):
        get_draft_recommendation(
            seed_position=1,
            league_size=1,
            current_roster=[1, 2, 3, 4],
            max_per_club=3,
            client=MagicMock(),
        )


def test_rejects_seed_position_greater_than_league_size(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="seed_position must be between 1 and league_size"):
        get_draft_recommendation(seed_position=5, league_size=4, client=MagicMock())


def test_rejects_seed_position_below_one(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="seed_position must be between 1 and league_size"):
        get_draft_recommendation(seed_position=0, league_size=4, client=MagicMock())


def test_rejects_non_positive_league_size():
    # Must not fall through to get_valuations_with_vor at all -- there's no
    # pool patched here, so a pass would mean it actually tried a real
    # network/DB call.
    with pytest.raises(ValueError, match="league_size must be positive"):
        get_draft_recommendation(seed_position=1, league_size=0, client=MagicMock())


def test_league_size_error_takes_priority_over_seed_position(monkeypatch):
    # With league_size=0, "seed_position must be between 1 and 0" would
    # blame the wrong parameter -- league_size is the actual problem.
    with pytest.raises(ValueError, match="league_size must be positive"):
        get_draft_recommendation(seed_position=1, league_size=0, client=MagicMock())


def test_rejects_non_positive_targets_per_round(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="targets_per_round must be at least 1"):
        get_draft_recommendation(
            seed_position=1, league_size=4, targets_per_round=0, client=MagicMock()
        )


def test_negative_targets_per_round_rejected_not_silently_sliced(monkeypatch):
    # Regression: targets[:targets_per_round] with a negative value would
    # otherwise silently mean "all but the last N" (Python slice
    # semantics), not "give me fewer targets" -- must be a clear error.
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="targets_per_round must be at least 1"):
        get_draft_recommendation(
            seed_position=1, league_size=4, targets_per_round=-1, client=MagicMock()
        )


def test_rejects_duplicate_player_id_in_current_roster(monkeypatch):
    pool = build_pool(league_size=4)
    patch_pool(monkeypatch, pool)
    some_id = pool[0]["player_id"]

    with pytest.raises(ValueError, match="duplicate player_id"):
        get_draft_recommendation(
            seed_position=1,
            league_size=4,
            current_roster=[some_id, some_id],
            client=MagicMock(),
        )


def test_rejects_current_roster_larger_than_squad_size(monkeypatch):
    pool = build_pool(league_size=1)
    patch_pool(monkeypatch, pool)
    too_many_ids = [p["player_id"] for p in pool[:16]]

    with pytest.raises(ValueError, match="more than 15 players"):
        get_draft_recommendation(
            seed_position=1, league_size=1, current_roster=too_many_ids, client=MagicMock()
        )


def test_rank_targets_by_blended_score_surfaces_hidden_gem_to_top():
    # C has only the 3rd-best VOR in this set but the single best
    # draft_rank -- models a real case this session found (Isak: VOR-
    # ranked ~185th overall after an injury-hit season, FPL's own
    # draft_rank 5th). A pure-VOR ranking would put A first; the blend
    # should surface C instead.
    candidates = [
        player(1, "A", "MID", "ClubA", vor=100, draft_rank=100),
        player(2, "B", "MID", "ClubB", vor=90, draft_rank=90),
        player(3, "C", "MID", "ClubC", vor=80, draft_rank=1),
        player(4, "D", "MID", "ClubD", vor=70, draft_rank=80),
        player(5, "E", "MID", "ClubE", vor=60, draft_rank=70),
    ]

    result = _rank_targets_by_blended_score(candidates)

    assert result[0]["name"] == "C"


def test_rank_targets_by_blended_score_falls_back_to_vor_order_when_no_draft_rank():
    candidates = [
        player(1, "A", "MID", "ClubA", vor=100),
        player(2, "B", "MID", "ClubB", vor=90),
        player(3, "C", "MID", "ClubC", vor=80),
    ]

    result = _rank_targets_by_blended_score(candidates)

    assert [p["name"] for p in result] == ["A", "B", "C"]


def test_rank_targets_by_blended_score_handles_single_candidate():
    candidates = [player(1, "A", "MID", "ClubA", vor=100, draft_rank=1)]

    assert _rank_targets_by_blended_score(candidates) == candidates


def test_get_draft_recommendation_targets_reflect_draft_rank_blend(monkeypatch):
    # Same "hidden gem" shape as the unit test above, but through the real
    # tool: a full legal 15-player pool (one team, league_size=1) where
    # HiddenGem has only the 9th-best VOR but the pool's single best
    # draft_rank. Without the blend, round 1's top target would be
    # GKP_a (the highest raw VOR in the pool).
    pool = [
        player(1, "GKP_a", "GKP", "ClubGKPa", vor=15),
        player(2, "GKP_b", "GKP", "ClubGKPb", vor=14),
        player(3, "DEF_a", "DEF", "ClubDEFa", vor=13),
        player(4, "DEF_b", "DEF", "ClubDEFb", vor=12),
        player(5, "DEF_c", "DEF", "ClubDEFc", vor=11),
        player(6, "DEF_d", "DEF", "ClubDEFd", vor=10),
        player(7, "DEF_e", "DEF", "ClubDEFe", vor=9),
        player(8, "MID_a", "MID", "ClubMIDa", vor=8),
        player(9, "HiddenGem", "MID", "ClubMIDb", vor=7, draft_rank=1),
        player(10, "MID_c", "MID", "ClubMIDc", vor=6),
        player(11, "MID_d", "MID", "ClubMIDd", vor=5),
        player(12, "MID_e", "MID", "ClubMIDe", vor=4),
        player(13, "FWD_a", "FWD", "ClubFWDa", vor=3),
        player(14, "FWD_b", "FWD", "ClubFWDb", vor=2),
        player(15, "FWD_c", "FWD", "ClubFWDc", vor=1),
    ]
    patch_pool(monkeypatch, pool)

    result = get_draft_recommendation(seed_position=1, league_size=1, client=MagicMock())

    assert result[0]["targets"][0]["name"] == "HiddenGem"
