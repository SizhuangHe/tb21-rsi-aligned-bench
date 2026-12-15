"""[rsi-kit patch] Gemini-only request/response shims in LiteLLM.call.

Model names are the ones the TB2.1 kit sends (MODEL=openai/<model>).
"""

import json

import pytest

from harbor.agents.terminus_2.terminus_json_plain_parser import (
    TerminusJSONPlainParser,
)
from harbor.llms.lite_llm import GEMINI_EMPTY_USER_PLACEHOLDER, LiteLLM

pytestmark = pytest.mark.unit

GEMINI = "openai/gemini-4-hydrogen"
DEEPSEEK = "openai/deepseek-v4-flash"

SOLVER_JSON = json.dumps(
    {
        "analysis": "The directory is empty; check for {config} files.",
        "plan": "List files.",
        "commands": [{"keystrokes": "ls -la\n", "duration": 0.1}],
        "task_complete": False,
    },
    indent=2,
)


def _fake(content, captured: list):
    async def fake_acompletion(**kwargs):
        captured.append(kwargs)
        return {
            "choices": [
                {
                    "message": {"content": content, "reasoning_content": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }

    return fake_acompletion


HISTORY = [
    {"role": "user", "content": "task"},
    {"role": "assistant", "content": "<response>looking</response>"},
    {"role": "user", "content": ""},
    {"role": "assistant", "content": "<response>still looking</response>"},
]


async def test_gemini_empty_user_turns_get_placeholder(monkeypatch):
    captured: list = []
    monkeypatch.setattr("litellm.acompletion", _fake("ok", captured))
    history = [dict(m) for m in HISTORY]

    await LiteLLM(model_name=GEMINI).call(prompt="", message_history=history)

    sent = captured[0]["messages"]
    assert sent[-1] == {"role": "user", "content": GEMINI_EMPTY_USER_PLACEHOLDER}
    assert sent[2]["content"] == GEMINI_EMPTY_USER_PLACEHOLDER
    assert all(m["content"].strip() for m in sent if m["role"] == "user")
    assert history == HISTORY  # the chat history itself is not modified


async def test_other_models_keep_empty_user_turns(monkeypatch):
    captured: list = []
    monkeypatch.setattr("litellm.acompletion", _fake("ok", captured))

    await LiteLLM(model_name=DEEPSEEK).call(prompt="", message_history=list(HISTORY))

    sent = captured[0]["messages"]
    assert sent == HISTORY + [{"role": "user", "content": ""}]


async def test_gemini_leading_thought_is_split_off(monkeypatch):
    # Gemini OpenAI-compatible endpoint with include_thoughts: thoughts in <thought> tags
    # at the start of content. Braces in the thought used to be taken as the JSON reply.
    content = (
        '<thought>The user wants {x}. Draft: {"step": 1}.</thought>\n'
        + SOLVER_JSON
    )
    captured: list = []
    monkeypatch.setattr("litellm.acompletion", _fake(content, captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert resp.content == SOLVER_JSON
    assert resp.reasoning_content.startswith("The user wants {x}.")
    parsed = TerminusJSONPlainParser().parse_response(resp.content)
    assert parsed.error == "" and [c.keystrokes for c in parsed.commands] == ["ls -la\n"]
    # without the split the parser takes the braces inside the thought
    assert TerminusJSONPlainParser().parse_response(content).error


async def test_gemini_list_content_is_joined(monkeypatch):
    content = [
        {"type": "text", "text": SOLVER_JSON[:20]},
        {"type": "text", "text": SOLVER_JSON[20:]},
    ]
    captured: list = []
    monkeypatch.setattr("litellm.acompletion", _fake(content, captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert resp.content == SOLVER_JSON
    assert TerminusJSONPlainParser().parse_response(resp.content).commands


async def test_other_models_content_unchanged(monkeypatch):
    content = "<thought>x</thought>\n" + SOLVER_JSON
    captured: list = []
    monkeypatch.setattr("litellm.acompletion", _fake(content, captured))

    resp = await LiteLLM(model_name=DEEPSEEK).call(prompt="go", message_history=[])

    assert resp.content == content and resp.reasoning_content is None


@pytest.mark.parametrize(
    "content",
    [
        SOLVER_JSON,
        "```json\n" + SOLVER_JSON + "\n```",
        "I will list the files first.\n\n```json\n" + SOLVER_JSON + "\n```\n",
    ],
)
async def test_gemini_plain_and_fenced_replies_parse(monkeypatch, content):
    """Plain JSON and a ```json fence (with or without prose) parse with or without the shim."""
    captured: list = []
    monkeypatch.setattr("litellm.acompletion", _fake(content, captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert resp.content == content
    parsed = TerminusJSONPlainParser().parse_response(resp.content)
    assert parsed.error == "" and len(parsed.commands) == 1
