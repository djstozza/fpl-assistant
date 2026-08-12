"""Local-only web chat UI for FPL Assistant (v1 UI is the CLI, see
fpl_assistant/cli.py and ARCHITECTURE.md's UI section -- this is v2).

Binds to 127.0.0.1, not 0.0.0.0, and is never intended to be deployed
anywhere reachable over a network -- deliberately scoped that way rather
than as a shared/hosted service. Uses the same ANTHROPIC_API_KEY (from a
local .env, server-side only, via python-dotenv) as the CLI; the browser
never sees the key, and nothing here is designed for -- or safe for --
letting other people use it against your own API key.

Two other UI shapes were considered and rejected for that reason: a
bring-your-own-key browser flow (the key still has to touch the browser
and a server you're trusting at some point, which is a real, avoidable
risk for a personal tool) and a Slack bot (Slack has no natural
per-user-key mechanism, so a shared installation defaults to one API key
everyone's usage bills against -- back to "I pay for other people's
usage," the thing this scope decision exists to avoid). If this project
ever needs to support other people using it, that's a distinct, larger
decision (self-hosted-per-person, or a shared deployment with its own
auth/billing story) -- not something this module quietly grows into.

One global Orchestrator for the process's lifetime, exactly like the
CLI's REPL: single user, single conversation, state lives in that
instance's .messages list between requests -- there's no session/user
concept here, by design.
"""

import sys

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from fpl_assistant.agent.orchestrator import DEFAULT_MODEL, Orchestrator

HOST = "127.0.0.1"
PORT = 8000

app = FastAPI(title="FPL Assistant")

_orchestrator: Orchestrator | None = None


def get_orchestrator() -> Orchestrator:
    """FastAPI dependency -- overridden in tests via
    app.dependency_overrides rather than patching the module global
    directly, so route logic never needs to know it's under test.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Orchestrator not initialized -- server started incorrectly.",
        )
    return _orchestrator


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return CHAT_PAGE


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, orchestrator: Orchestrator = Depends(get_orchestrator)) -> ChatResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message must not be empty")
    reply = orchestrator.send(message)
    return ChatResponse(reply=reply)


CHAT_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL Assistant</title>
<style>
  :root {
    --ground: #f6f7f3;
    --surface: #ffffff;
    --ink: #1a221c;
    --ink-dim: #5b6a5f;
    --border: #dde2d7;
    --accent: #1f7a4d;
    --accent-ink: #ffffff;
    --bubble-user: #1f7a4d;
    --bubble-assistant: #eef1ea;
    --error: #b3372a;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --ground: #10150f;
      --surface: #161d15;
      --ink: #e9ede4;
      --ink-dim: #93a291;
      --border: #2a342a;
      --accent: #4cb37e;
      --accent-ink: #0b1310;
      --bubble-user: #2c6b4c;
      --bubble-assistant: #1c241a;
      --error: #e0736a;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    height: 100vh;
    display: flex;
    flex-direction: column;
    background: var(--ground);
    color: var(--ink);
    font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  header {
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-shrink: 0;
  }
  header h1 {
    font-size: 1rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    margin: 0;
  }
  header span {
    font-size: 0.72rem;
    color: var(--ink-dim);
  }
  #log {
    flex: 1;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .row {
    display: flex;
    max-width: 100%;
  }
  .row.user { justify-content: flex-end; }
  .row.assistant { justify-content: flex-start; }
  .bubble {
    max-width: min(640px, 82%);
    padding: 10px 14px;
    border-radius: 12px;
    line-height: 1.45;
    font-size: 0.92rem;
    white-space: pre-wrap;
    word-wrap: break-word;
  }
  .row.user .bubble {
    background: var(--bubble-user);
    color: var(--accent-ink);
    border-bottom-right-radius: 3px;
  }
  .row.assistant .bubble {
    background: var(--bubble-assistant);
    color: var(--ink);
    border-bottom-left-radius: 3px;
  }
  .row.error .bubble {
    background: transparent;
    color: var(--error);
    border: 1px solid var(--error);
  }
  .bubble b { font-weight: 700; }
  .bubble ul { margin: 4px 0; padding-left: 1.2em; }
  .thinking {
    display: inline-flex;
    gap: 4px;
    padding: 4px 0;
  }
  .thinking span {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--ink-dim);
    animation: pulse 1.1s infinite ease-in-out;
  }
  .thinking span:nth-child(2) { animation-delay: 0.15s; }
  .thinking span:nth-child(3) { animation-delay: 0.3s; }
  @keyframes pulse {
    0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); }
    40% { opacity: 1; transform: scale(1); }
  }
  @media (prefers-reduced-motion: reduce) {
    .thinking span { animation: none; opacity: 0.6; }
  }
  form#composer {
    display: flex;
    gap: 10px;
    padding: 14px 20px;
    border-top: 1px solid var(--border);
    background: var(--surface);
    flex-shrink: 0;
  }
  textarea#input {
    flex: 1;
    resize: none;
    max-height: 140px;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--ground);
    color: var(--ink);
    font: inherit;
    font-size: 0.92rem;
    line-height: 1.4;
  }
  textarea#input:focus {
    outline: 2px solid var(--accent);
    outline-offset: -1px;
  }
  button#send {
    padding: 0 18px;
    border: none;
    border-radius: 8px;
    background: var(--accent);
    color: var(--accent-ink);
    font-weight: 700;
    font-size: 0.85rem;
    cursor: pointer;
  }
  button#send:disabled {
    opacity: 0.5;
    cursor: default;
  }
</style>
</head>
<body>
  <header>
    <h1>FPL Assistant</h1>
    <span>local only &middot; running on your machine</span>
  </header>
  <div id="log"></div>
  <form id="composer">
    <textarea id="input" placeholder="Ask about your squad, fixtures, a draft pick..." rows="1"></textarea>
    <button id="send" type="submit">Send</button>
  </form>

<script>
  const log = document.getElementById("log");
  const form = document.getElementById("composer");
  const input = document.getElementById("input");
  const sendButton = document.getElementById("send");

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  // Minimal, dependency-free formatting: **bold** and leading "- " lines
  // as a bullet list. Not a real markdown renderer -- just enough that
  // the orchestrator's existing reply style (bold labels, bullet lists)
  // reads cleanly instead of showing literal asterisks/dashes.
  function formatMessage(text) {
    const escaped = escapeHtml(text);
    const lines = escaped.split("\\n");
    let html = "";
    let inList = false;
    for (const line of lines) {
      const bulletMatch = line.match(/^[-*]\\s+(.*)/);
      if (bulletMatch) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${bulletMatch[1]}</li>`;
      } else {
        if (inList) { html += "</ul>"; inList = false; }
        html += (html && !html.endsWith("</ul>") ? "\\n" : "") + line;
      }
    }
    if (inList) html += "</ul>";
    return html.replace(/\\*\\*(.+?)\\*\\*/g, "<b>$1</b>");
  }

  function addRow(role, text) {
    const row = document.createElement("div");
    row.className = `row ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = formatMessage(text);
    row.appendChild(bubble);
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  function addThinking() {
    const row = document.createElement("div");
    row.className = "row assistant";
    row.innerHTML = '<div class="bubble thinking"><span></span><span></span><span></span></div>';
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
    return row;
  }

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 140) + "px";
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message) return;

    addRow("user", message);
    input.value = "";
    input.style.height = "auto";
    input.disabled = true;
    sendButton.disabled = true;
    const thinkingRow = addThinking();

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      thinkingRow.remove();
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        addRow("error", body.detail || `Request failed (${response.status})`);
      } else {
        const body = await response.json();
        addRow("assistant", body.reply);
      }
    } catch (err) {
      thinkingRow.remove();
      addRow("error", `Couldn't reach the server: ${err}`);
    } finally {
      input.disabled = false;
      sendButton.disabled = false;
      input.focus();
    }
  });

  input.focus();
</script>
</body>
</html>
"""


def main():
    global _orchestrator

    # Loads ANTHROPIC_API_KEY (etc.) from a local .env file, same as the
    # CLI -- see fpl_assistant/cli.py.
    load_dotenv()

    try:
        _orchestrator = Orchestrator(model=DEFAULT_MODEL)
    except RuntimeError as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"FPL Assistant web UI: http://{HOST}:{PORT} (local only -- not reachable from other machines)")
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
