from fpl_assistant.api.identity import cross_reference_classic_field_by_code


def draft_el(id_, code):
    return {"id": id_, "code": code}


def classic_el(code, **fields):
    return {"code": code, **fields}


def test_cross_reference_joins_by_code_not_id():
    # Deliberately mismatched ids (draft id 580 vs classic id 579) for
    # the same real player (code 445087) -- the actual bug this function
    # exists to work around.
    draft_elements = [draft_el(580, code=445087)]
    classic_elements = [classic_el(445087, now_cost=55), classic_el(463210, now_cost=50)]

    result = cross_reference_classic_field_by_code(draft_elements, classic_elements, "now_cost")

    assert result == {580: 55}


def test_cross_reference_skips_draft_elements_with_no_classic_match():
    draft_elements = [draft_el(1, code=100), draft_el(2, code=999)]
    classic_elements = [classic_el(100, now_cost=50)]

    result = cross_reference_classic_field_by_code(draft_elements, classic_elements, "now_cost")

    assert result == {1: 50}
    assert 2 not in result


def test_cross_reference_returns_empty_dict_for_no_matches():
    draft_elements = [draft_el(1, code=100)]
    classic_elements = [classic_el(200, now_cost=50)]

    result = cross_reference_classic_field_by_code(draft_elements, classic_elements, "now_cost")

    assert result == {}


def test_cross_reference_works_with_any_field_name():
    draft_elements = [draft_el(1, code=100)]
    classic_elements = [classic_el(100, total_points=162)]

    result = cross_reference_classic_field_by_code(
        draft_elements, classic_elements, "total_points"
    )

    assert result == {1: 162}
