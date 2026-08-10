from unittest.mock import MagicMock

import fpl_assistant.eval.runner as runner_module
from fpl_assistant.eval.runner import run_eval, score_case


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


def _fake_orchestrator(answer="an answer", tool_calls=None):
    orchestrator = MagicMock()
    orchestrator.send.return_value = answer
    orchestrator.last_tool_calls = tool_calls or []
    return orchestrator


def test_run_eval_does_not_call_judge_by_default(monkeypatch):
    fake_orchestrator = _fake_orchestrator()
    monkeypatch.setattr(runner_module, "Orchestrator", lambda model: fake_orchestrator)
    judge_mock = MagicMock()
    monkeypatch.setattr(runner_module, "judge_grounding", judge_mock)

    run_eval()

    judge_mock.assert_not_called()


def test_run_eval_calls_judge_when_enabled_and_folds_verdict_into_passed(monkeypatch):
    fake_orchestrator = _fake_orchestrator()
    monkeypatch.setattr(runner_module, "Orchestrator", lambda model: fake_orchestrator)
    monkeypatch.setattr(
        runner_module,
        "judge_grounding",
        lambda question, tool_calls, answer, client: {
            "grounded": False,
            "unsupported_claims": ["fabricated stat"],
            "reasoning": "not in tool data",
        },
    )

    results = run_eval(judge=True)

    # Tool-usage scoring alone would pass these (no expected_tools on most
    # cases), but an ungrounded verdict must still fail the case overall.
    assert all(r["passed"] is False for r in results)
    assert all(r["grounding_verdict"]["grounded"] is False for r in results)
    assert all(r["grounding_verdict"]["unsupported_claims"] == ["fabricated stat"] for r in results)


def test_run_eval_grounded_verdict_does_not_override_a_tool_usage_failure(monkeypatch):
    # A case whose tool-usage scoring already failed must stay failed even
    # if the judge says the answer text itself was grounded -- the two
    # checks are independent, neither should mask the other.
    fake_orchestrator = _fake_orchestrator(tool_calls=[])  # missing every case's expected_tools
    monkeypatch.setattr(runner_module, "Orchestrator", lambda model: fake_orchestrator)
    monkeypatch.setattr(
        runner_module,
        "judge_grounding",
        lambda question, tool_calls, answer, client: {
            "grounded": True,
            "unsupported_claims": [],
            "reasoning": "fine",
        },
    )

    results = run_eval(judge=True)

    tool_usage_cases = [r for r in results if r["missing_expected_tools"]]
    assert tool_usage_cases  # sanity: at least one case actually expects a tool
    assert all(r["passed"] is False for r in tool_usage_cases)
