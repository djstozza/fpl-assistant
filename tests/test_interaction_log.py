import json

from fpl_assistant.eval.interaction_log import InteractionLogger


def test_log_appends_one_json_line_per_call(tmp_path):
    logger = InteractionLogger(path=tmp_path / "interactions.jsonl")

    logger.log(question="q1", tool_calls=[{"tool": "get_my_team", "input": {}, "result": {}}], final_answer="a1")
    logger.log(question="q2", tool_calls=[], final_answer="a2")

    lines = logger.path.read_text().strip().split("\n")
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["question"] == "q1"
    assert first["final_answer"] == "a1"
    assert first["tool_calls"] == [{"tool": "get_my_team", "input": {}, "result": {}}]
    assert "timestamp" in first


def test_log_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "interactions.jsonl"

    logger = InteractionLogger(path=path)
    logger.log(question="q", tool_calls=[], final_answer="a")

    assert path.exists()


def test_log_never_raises_on_write_failure(tmp_path, monkeypatch, capsys):
    logger = InteractionLogger(path=tmp_path / "interactions.jsonl")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(type(logger.path), "open", boom)

    logger.log(question="q", tool_calls=[], final_answer="a")  # must not raise

    assert "failed to log interaction" in capsys.readouterr().err
