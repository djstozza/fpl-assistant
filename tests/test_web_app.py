from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from fpl_assistant.web.app import app, get_orchestrator


def make_client(fake_orchestrator):
    app.dependency_overrides[get_orchestrator] = lambda: fake_orchestrator
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_index_serves_html_page():
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "FPL Assistant" in response.text


def test_chat_returns_orchestrator_reply():
    fake_orchestrator = MagicMock()
    fake_orchestrator.send.return_value = "Your best pick is Haaland."
    client = make_client(fake_orchestrator)

    response = client.post("/chat", json={"message": "who should I captain?"})

    assert response.status_code == 200
    assert response.json() == {"reply": "Your best pick is Haaland."}
    fake_orchestrator.send.assert_called_once_with("who should I captain?")


def test_chat_strips_whitespace_before_sending():
    fake_orchestrator = MagicMock()
    fake_orchestrator.send.return_value = "ok"
    client = make_client(fake_orchestrator)

    client.post("/chat", json={"message": "  hello  "})

    fake_orchestrator.send.assert_called_once_with("hello")


def test_chat_rejects_empty_message_without_calling_orchestrator():
    fake_orchestrator = MagicMock()
    client = make_client(fake_orchestrator)

    response = client.post("/chat", json={"message": "   "})

    assert response.status_code == 400
    fake_orchestrator.send.assert_not_called()


def test_chat_without_initialized_orchestrator_returns_503():
    client = TestClient(app)  # no dependency override -- exercises the real get_orchestrator

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 503
