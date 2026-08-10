from types import SimpleNamespace
from unittest.mock import MagicMock

from fpl_assistant.eval.judge import JUDGE_MODEL, SUBMIT_VERDICT_TOOL, judge_grounding


def tool_use_block(name, tool_input):
    return SimpleNamespace(type="tool_use", id="toolu_1", name=name, input=tool_input)


def fake_response(content):
    return SimpleNamespace(content=content)


def test_judge_grounding_returns_the_verdict_tool_input():
    client = MagicMock()
    verdict = {"grounded": True, "unsupported_claims": [], "reasoning": "All claims trace to tool results."}
    client.messages.create.return_value = fake_response([tool_use_block("submit_verdict", verdict)])

    result = judge_grounding("q", [{"tool": "get_my_team", "input": {}, "result": {}}], "answer", client=client)

    assert result == verdict


def test_judge_grounding_forces_the_submit_verdict_tool():
    client = MagicMock()
    verdict = {"grounded": False, "unsupported_claims": ["fabricated stat"], "reasoning": "not in tool data"}
    client.messages.create.return_value = fake_response([tool_use_block("submit_verdict", verdict)])

    judge_grounding("q", [], "answer", client=client)

    _, kwargs = client.messages.create.call_args
    assert kwargs["tool_choice"] == {"type": "tool", "name": "submit_verdict"}
    assert kwargs["tools"] == [SUBMIT_VERDICT_TOOL]


def test_judge_grounding_includes_question_tool_calls_and_answer_in_the_prompt():
    client = MagicMock()
    verdict = {"grounded": True, "unsupported_claims": [], "reasoning": "ok"}
    client.messages.create.return_value = fake_response([tool_use_block("submit_verdict", verdict)])

    judge_grounding(
        "What's my squad?",
        [{"tool": "get_my_team", "input": {"team_id": 1}, "result": {"team_name": "Test FC"}}],
        "Your team is Test FC.",
        client=client,
    )

    _, kwargs = client.messages.create.call_args
    prompt = kwargs["messages"][0]["content"]
    assert "What's my squad?" in prompt
    assert "Test FC" in prompt  # from the tool result
    assert "Your team is Test FC." in prompt  # the answer under review


def test_judge_grounding_defaults_to_a_different_model_than_the_orchestrator():
    # Judged by a different model than the one usually under test (Opus vs
    # Sonnet) so it isn't grading its own homework.
    from fpl_assistant.agent.orchestrator import DEFAULT_MODEL

    assert JUDGE_MODEL != DEFAULT_MODEL


def test_judge_grounding_uses_configured_model_override():
    client = MagicMock()
    verdict = {"grounded": True, "unsupported_claims": [], "reasoning": "ok"}
    client.messages.create.return_value = fake_response([tool_use_block("submit_verdict", verdict)])

    judge_grounding("q", [], "answer", client=client, model="claude-fable-5")

    _, kwargs = client.messages.create.call_args
    assert kwargs["model"] == "claude-fable-5"
