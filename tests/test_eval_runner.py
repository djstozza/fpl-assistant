from fpl_assistant.eval.runner import score_case


def tool_call(name, result=None):
    return {"tool": name, "input": {}, "result": result or {"ok": True}}


def test_score_case_passes_when_expected_tool_is_called():
    case = {"question": "q", "expected_tools": {"get_my_team"}}
    result = score_case(case, [tool_call("get_my_team")], "answer")

    assert result["passed"] is True
    assert result["missing_expected_tools"] == []


def test_score_case_fails_when_expected_tool_missing():
    case = {"question": "q", "expected_tools": {"get_my_team"}}
    result = score_case(case, [tool_call("get_price_changes")], "answer")

    assert result["passed"] is False
    assert result["missing_expected_tools"] == ["get_my_team"]


def test_score_case_extra_tools_beyond_expected_do_not_fail():
    case = {"question": "q", "expected_tools": {"get_my_team"}}
    result = score_case(case, [tool_call("get_my_team"), tool_call("get_fixtures")], "answer")

    assert result["passed"] is True


def test_score_case_fails_when_forbidden_tool_called():
    case = {"question": "q", "forbidden_tools": {"get_draft_recommendation"}}
    result = score_case(case, [tool_call("get_draft_recommendation")], "answer")

    assert result["passed"] is False
    assert result["called_forbidden_tools"] == ["get_draft_recommendation"]


def test_score_case_fails_on_unexpected_tool_error():
    case = {"question": "q", "expected_tools": {"get_my_team"}}
    result = score_case(case, [tool_call("get_my_team", result={"error": "boom"})], "answer")

    assert result["passed"] is False
    assert len(result["unexpected_tool_errors"]) == 1


def test_score_case_allows_tool_error_when_expected():
    case = {"question": "q", "expected_tools": {"get_my_team"}, "expect_tool_errors": True}
    result = score_case(case, [tool_call("get_my_team", result={"error": "boom"})], "answer")

    assert result["passed"] is True
    assert result["unexpected_tool_errors"] == []


def test_score_case_passes_with_no_expectations_and_no_tool_calls():
    case = {"question": "q"}
    result = score_case(case, [], "answer")

    assert result["passed"] is True
    assert result["called_tools"] == []


def test_score_case_no_calls_but_expected_tools_set_fails():
    case = {"question": "q", "expected_tools": {"search_strategy_corpus"}}
    result = score_case(case, [], "answer")

    assert result["passed"] is False
    assert result["missing_expected_tools"] == ["search_strategy_corpus"]


def test_score_case_records_the_answer_and_called_tools():
    case = {"question": "q"}
    result = score_case(case, [tool_call("get_my_team"), tool_call("get_fixtures")], "final text")

    assert result["answer"] == "final text"
    assert result["called_tools"] == ["get_fixtures", "get_my_team"]
