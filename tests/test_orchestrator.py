from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import fpl_assistant.agent.orchestrator as orchestrator_module
from fpl_assistant.agent.orchestrator import _run_tool_loop


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(tool_id, name, tool_input):
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=tool_input)


def fake_response(stop_reason, content):
    return SimpleNamespace(stop_reason=stop_reason, content=content)


def test_run_tool_loop_returns_text_with_no_tool_calls():
    client = MagicMock()
    client.messages.create.return_value = fake_response(
        "end_turn", [text_block("Hello there.")]
    )
    messages = [{"role": "user", "content": "hi"}]

    reply = _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    assert reply == "Hello there."
    assert messages[-1]["role"] == "assistant"


def test_run_tool_loop_executes_tool_then_returns_final_text(monkeypatch):
    client = MagicMock()
    client.messages.create.side_effect = [
        fake_response(
            "tool_use",
            [
                text_block("Let me check."),
                tool_use_block("toolu_1", "get_price_changes", {"limit": 5}),
            ],
        ),
        fake_response("end_turn", [text_block("Here are the risers.")]),
    ]

    monkeypatch.setattr(
        orchestrator_module,
        "execute_tool",
        lambda name, tool_input, fpl_client, retriever, draft_client=None: {"risers": [], "fallers": []},
    )

    messages = [{"role": "user", "content": "who's rising in price?"}]
    reply = _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    assert reply == "Here are the risers."
    # tool_result message was appended between the two assistant turns
    tool_result_message = messages[-2]
    assert tool_result_message["role"] == "user"
    assert tool_result_message["content"][0]["tool_use_id"] == "toolu_1"
    assert tool_result_message["content"][0]["is_error"] is False


def test_run_tool_loop_marks_tool_errors(monkeypatch):
    client = MagicMock()
    client.messages.create.side_effect = [
        fake_response(
            "tool_use",
            [tool_use_block("toolu_1", "get_my_team", {"team_id": -1})],
        ),
        fake_response("end_turn", [text_block("That team ID looks invalid.")]),
    ]

    monkeypatch.setattr(
        orchestrator_module,
        "execute_tool",
        lambda name, tool_input, fpl_client, retriever, draft_client=None: {"error": "team_id must be a positive integer"},
    )

    messages = [{"role": "user", "content": "show my team -1"}]
    _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    tool_result_message = messages[-2]
    assert tool_result_message["content"][0]["is_error"] is True


def test_run_tool_loop_caps_iterations_to_avoid_unbounded_loop(monkeypatch):
    monkeypatch.setattr(orchestrator_module, "MAX_TOOL_ITERATIONS", 2)

    client = MagicMock()
    client.messages.create.return_value = fake_response(
        "tool_use", [tool_use_block("toolu_x", "get_price_changes", {"limit": 5})]
    )
    monkeypatch.setattr(
        orchestrator_module,
        "execute_tool",
        lambda name, tool_input, fpl_client, retriever, draft_client=None: {"risers": [], "fallers": []},
    )

    messages = [{"role": "user", "content": "loop forever?"}]
    reply = _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    assert "too many tool calls" in reply.lower()
    assert client.messages.create.call_count == 2


def test_run_tool_loop_executes_parallel_tool_calls_in_one_turn(monkeypatch):
    # The API allows multiple tool_use blocks in a single assistant turn
    # (parallel tool use, on by default) -- both must run, and both results
    # must land in a single following user message.
    client = MagicMock()
    client.messages.create.side_effect = [
        fake_response(
            "tool_use",
            [
                tool_use_block("toolu_a", "get_price_changes", {"limit": 5}),
                tool_use_block("toolu_b", "get_player_stats", {"player_id": 1}),
            ],
        ),
        fake_response("end_turn", [text_block("Done.")]),
    ]

    calls = []

    def fake_execute(name, tool_input, fpl_client, retriever, draft_client=None):
        calls.append(name)
        return {"ok": name}

    monkeypatch.setattr(orchestrator_module, "execute_tool", fake_execute)

    messages = [{"role": "user", "content": "check prices and player 1"}]
    _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    assert calls == ["get_price_changes", "get_player_stats"]
    tool_result_message = messages[-2]
    assert len(tool_result_message["content"]) == 2
    assert tool_result_message["content"][0]["tool_use_id"] == "toolu_a"
    assert tool_result_message["content"][1]["tool_use_id"] == "toolu_b"


def test_run_tool_loop_handles_empty_content_response():
    client = MagicMock()
    client.messages.create.return_value = fake_response("end_turn", [])
    messages = [{"role": "user", "content": "..."}]

    reply = _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    assert reply == ""


def test_run_tool_loop_does_not_swallow_client_errors():
    # _run_tool_loop only catches tool-execution failures (handled inside
    # execute_tool); an error from the Anthropic client itself should
    # propagate untouched, to be handled by the caller (cli.py's REPL guard).
    client = MagicMock()
    client.messages.create.side_effect = RuntimeError("network boom")
    messages = [{"role": "user", "content": "hi"}]

    try:
        _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")
        assert False, "expected RuntimeError to propagate"
    except RuntimeError as exc:
        assert "network boom" in str(exc)


def test_build_client_raises_clear_error_without_credentials(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="No Anthropic credentials found"):
        orchestrator_module._build_client()


def test_build_client_succeeds_with_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-fake-key")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    client = orchestrator_module._build_client()

    assert client is not None


def test_build_client_succeeds_with_auth_token_only(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "fake-oauth-token")

    client = orchestrator_module._build_client()

    assert client is not None


def test_build_retriever_returns_none_and_warns_when_unavailable(monkeypatch, capsys):
    # RAG is additive -- a broken/missing DATABASE_URL shouldn't stop the
    # rest of the orchestrator (live-data tools) from working.
    def boom():
        raise RuntimeError("DATABASE_URL not set")

    monkeypatch.setattr(orchestrator_module, "Retriever", boom)

    retriever = orchestrator_module._build_retriever()

    assert retriever is None
    assert "strategy corpus search unavailable" in capsys.readouterr().err


def test_build_retriever_returns_instance_when_available(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(orchestrator_module, "Retriever", lambda: sentinel)

    assert orchestrator_module._build_retriever() is sentinel


def test_run_tool_loop_passes_retriever_through_to_execute_tool(monkeypatch):
    client = MagicMock()
    client.messages.create.side_effect = [
        fake_response(
            "tool_use",
            [tool_use_block("toolu_1", "search_strategy_corpus", {"query": "differentials"})],
        ),
        fake_response("end_turn", [text_block("Here's what the corpus says.")]),
    ]

    received = {}

    def fake_execute(name, tool_input, fpl_client, retriever, draft_client=None):
        received["retriever"] = retriever
        return {"results": []}

    monkeypatch.setattr(orchestrator_module, "execute_tool", fake_execute)

    sentinel_retriever = object()
    messages = [{"role": "user", "content": "differential captain advice?"}]
    _run_tool_loop(client, MagicMock(), sentinel_retriever, messages, "claude-sonnet-5")

    assert received["retriever"] is sentinel_retriever


def test_run_tool_loop_records_trace_when_provided(monkeypatch):
    client = MagicMock()
    client.messages.create.side_effect = [
        fake_response(
            "tool_use", [tool_use_block("toolu_1", "get_price_changes", {"limit": 5})]
        ),
        fake_response("end_turn", [text_block("done")]),
    ]
    monkeypatch.setattr(
        orchestrator_module,
        "execute_tool",
        lambda name, tool_input, fpl_client, retriever, draft_client=None: {"risers": [], "fallers": []},
    )

    trace: list = []
    messages = [{"role": "user", "content": "who's rising?"}]
    _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5", trace)

    assert trace == [
        {"tool": "get_price_changes", "input": {"limit": 5}, "result": {"risers": [], "fallers": []}}
    ]


def test_run_tool_loop_trace_defaults_to_none_without_crashing(monkeypatch):
    client = MagicMock()
    client.messages.create.side_effect = [
        fake_response(
            "tool_use", [tool_use_block("toolu_1", "get_price_changes", {"limit": 5})]
        ),
        fake_response("end_turn", [text_block("done")]),
    ]
    monkeypatch.setattr(
        orchestrator_module,
        "execute_tool",
        lambda name, tool_input, fpl_client, retriever, draft_client=None: {"risers": [], "fallers": []},
    )

    messages = [{"role": "user", "content": "who's rising?"}]
    # No trace argument at all -- must behave exactly as before this param existed.
    reply = _run_tool_loop(client, MagicMock(), MagicMock(), messages, "claude-sonnet-5")

    assert reply == "done"


def test_orchestrator_send_populates_last_tool_calls_and_logs_interaction(monkeypatch):
    monkeypatch.setattr(orchestrator_module, "_build_client", lambda: MagicMock())
    monkeypatch.setattr(orchestrator_module, "_build_retriever", lambda: MagicMock())
    monkeypatch.setattr(orchestrator_module, "FPLClient", MagicMock)
    monkeypatch.setattr(orchestrator_module, "DraftClient", MagicMock)
    fake_logger = MagicMock()
    monkeypatch.setattr(orchestrator_module, "InteractionLogger", lambda: fake_logger)

    recorded_call = {"tool": "get_my_team", "input": {"team_id": 1}, "result": {"ok": True}}

    def fake_run_tool_loop(client, fpl_client, retriever, messages, model, trace, draft_client=None):
        trace.append(recorded_call)
        return "final answer"

    monkeypatch.setattr(orchestrator_module, "_run_tool_loop", fake_run_tool_loop)

    orchestrator = orchestrator_module.Orchestrator()
    reply = orchestrator.send("hello")

    assert reply == "final answer"
    assert orchestrator.last_tool_calls == [recorded_call]
    fake_logger.log.assert_called_once_with(
        question="hello", tool_calls=[recorded_call], final_answer="final answer"
    )


def test_orchestrator_send_logs_even_with_no_tool_calls(monkeypatch):
    monkeypatch.setattr(orchestrator_module, "_build_client", lambda: MagicMock())
    monkeypatch.setattr(orchestrator_module, "_build_retriever", lambda: MagicMock())
    monkeypatch.setattr(orchestrator_module, "FPLClient", MagicMock)
    monkeypatch.setattr(orchestrator_module, "DraftClient", MagicMock)
    fake_logger = MagicMock()
    monkeypatch.setattr(orchestrator_module, "InteractionLogger", lambda: fake_logger)
    monkeypatch.setattr(
        orchestrator_module,
        "_run_tool_loop",
        lambda client, fpl_client, retriever, messages, model, trace, draft_client=None: "no tools needed",
    )

    orchestrator = orchestrator_module.Orchestrator()
    orchestrator.send("what is FPL?")

    fake_logger.log.assert_called_once_with(
        question="what is FPL?", tool_calls=[], final_answer="no tools needed"
    )
