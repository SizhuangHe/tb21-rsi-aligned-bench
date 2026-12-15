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


# ---------------------------------------------------------------------------
# [rsi-kit patch] Gemini reply schema ({"reply": "<text>"}) and empty-reply retry
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from harbor.agents.terminus_2_modular.modules.tools.editor_file_tools import (  # noqa: E402
    EditorFileTools,
)
from harbor.llms import lite_llm as lite_llm_mod  # noqa: E402
from harbor.llms.base import OutputLengthExceededError  # noqa: E402

CLAUDE = "openai/claude-haiku-5-5"
EDITOR_XML = (
    "<response><analysis>Read the module first.</analysis><plan>Read it.</plan>"
    '<actions><read_file path="tools/baseline.py"/></actions></response>'
)


class _Resp(dict):
    """A dict response with .usage, like litellm's ModelResponse."""


def _resp(content, finish_reason="stop", prompt_tokens=5, completion_tokens=3, cost=0.01):
    r = _Resp(
        choices=[
            {
                "message": {"content": content, "reasoning_content": None},
                "finish_reason": finish_reason,
            }
        ],
        model="m",
    )
    r.usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=None,
    )
    r._hidden_params = {"response_cost": cost}
    return r


def _seq(replies: list, captured: list):
    """Fake endpoint: the k-th request gets replies[k] (the last one repeats)."""

    async def fake_acompletion(**kwargs):
        captured.append(kwargs)
        return replies[min(len(captured) - 1, len(replies) - 1)]

    return fake_acompletion


def _wrapped(text: str) -> str:
    return json.dumps({"reply": text})


@pytest.fixture
def schema_env(monkeypatch):
    monkeypatch.delenv(lite_llm_mod.GEMINI_REPLY_SCHEMA_ENV, raising=False)
    return monkeypatch


@pytest.mark.parametrize("env_value", [None, "auto", " AUTO "])
async def test_gemini_request_gets_reply_schema(schema_env, env_value):
    if env_value is not None:
        schema_env.setenv(lite_llm_mod.GEMINI_REPLY_SCHEMA_ENV, env_value)
    captured: list = []
    schema_env.setattr("litellm.acompletion", _seq([_resp(_wrapped(SOLVER_JSON))], captured))

    resp = await LiteLLM(model_name=GEMINI, temperature=0.0).call(prompt="go", message_history=[])

    fmt = captured[0]["response_format"]
    assert fmt == lite_llm_mod.GEMINI_REPLY_FORMAT
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] == "reply"
    assert fmt["json_schema"]["schema"]["required"] == ["reply"]
    assert captured[0]["temperature"] == 0.0
    # the solver JSON parser sees its own text protocol
    assert resp.content == SOLVER_JSON
    parsed = TerminusJSONPlainParser().parse_response(resp.content)
    assert parsed.error == "" and [c.keystrokes for c in parsed.commands] == ["ls -la\n"]


async def test_gemini_wrapped_editor_xml_is_unwrapped(schema_env):
    captured: list = []
    schema_env.setattr("litellm.acompletion", _seq([_resp(_wrapped(EDITOR_XML))], captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="edit", message_history=[])

    assert resp.content == EDITOR_XML
    parsed = EditorFileTools().parse_llm_response(resp.content)
    assert parsed.error == "" and len(parsed.commands) == 1
    assert json.loads(parsed.commands[0].keystrokes)["action"] == "read_file"


@pytest.mark.parametrize(
    "content",
    ["not json at all", SOLVER_JSON, json.dumps({"reply": 3}), json.dumps(["reply"])],
)
async def test_gemini_reply_without_wrapper_falls_back_to_raw_text(schema_env, content):
    captured: list = []
    schema_env.setattr("litellm.acompletion", _seq([_resp(content)], captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert resp.content == content and len(captured) == 1


async def test_gemini_reply_schema_off(schema_env):
    schema_env.setenv(lite_llm_mod.GEMINI_REPLY_SCHEMA_ENV, "off")
    captured: list = []
    wrapped = _wrapped(SOLVER_JSON)
    schema_env.setattr("litellm.acompletion", _seq([_resp(wrapped)], captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert captured[0]["response_format"] is None
    assert resp.content == wrapped  # not unwrapped either


async def test_gemini_reply_schema_bad_value_is_refused(schema_env):
    schema_env.setenv(lite_llm_mod.GEMINI_REPLY_SCHEMA_ENV, "on")
    assert lite_llm_mod.gemini_reply_schema_on(DEEPSEEK) is False  # never read for other models
    with pytest.raises(ValueError, match="auto or off"):
        lite_llm_mod.gemini_reply_schema_on(GEMINI)


async def test_gemini_caller_format_or_tools_skip_the_wrapper(schema_env):
    caller_fmt = {"type": "json_object"}
    captured: list = []
    schema_env.setattr("litellm.acompletion", _seq([_resp(_wrapped("x"))], captured))
    llm = LiteLLM(model_name=GEMINI)

    r1 = await llm.call(prompt="go", message_history=[], response_format=caller_fmt)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r2 = await llm.call(prompt="go", message_history=[], tools=tools)

    assert captured[0]["response_format"] == caller_fmt
    assert captured[1]["response_format"] is None and captured[1]["tools"] == tools
    assert r1.content == r2.content == _wrapped("x")  # no unwrap without the wrapper


async def test_gemini_empty_reply_retries_twice_then_falls_through(schema_env, caplog):
    captured: list = []
    schema_env.setattr(
        "litellm.acompletion",
        _seq([_resp("", finish_reason="malformed_function_call")], captured),
    )

    with caplog.at_level("WARNING"):
        resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert len(captured) == 1 + lite_llm_mod.GEMINI_EMPTY_REPLY_RETRIES == 3
    assert all(c == captured[0] for c in captured)  # the same request each time
    assert resp.content == ""
    assert TerminusJSONPlainParser().parse_response(resp.content).error  # parse-error path as before
    msgs = [r.getMessage() for r in caplog.records if "gemini empty reply" in r.getMessage()]
    assert msgs == [
        "[rsi-kit] gemini empty reply (finish_reason=malformed_function_call), retry 1/2",
        "[rsi-kit] gemini empty reply (finish_reason=malformed_function_call), retry 2/2",
    ]
    # usage of all three attempts is counted
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (15, 9)
    assert resp.usage.cost_usd == pytest.approx(0.03)


async def test_gemini_empty_reply_then_good_reply(schema_env):
    captured: list = []
    replies = [
        _resp("", finish_reason="malformed_function_call"),
        _resp(_wrapped("   ")),  # an empty unwrapped reply counts as empty too
        _resp(_wrapped(SOLVER_JSON)),
    ]
    schema_env.setattr("litellm.acompletion", _seq(replies, captured))

    resp = await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])

    assert len(captured) == 3 and resp.content == SOLVER_JSON
    assert resp.usage.prompt_tokens == 15


async def test_gemini_empty_reply_at_max_tokens_is_not_retried(schema_env):
    captured: list = []
    schema_env.setattr("litellm.acompletion", _seq([_resp("", finish_reason="length")], captured))

    with pytest.raises(OutputLengthExceededError):
        await LiteLLM(model_name=GEMINI).call(prompt="go", message_history=[])
    assert len(captured) == 1


@pytest.mark.parametrize("model", [DEEPSEEK, CLAUDE])
async def test_other_models_no_schema_no_retry(schema_env, model):
    schema_env.setenv(lite_llm_mod.GEMINI_REPLY_SCHEMA_ENV, "auto")
    captured: list = []
    wrapped = _wrapped(SOLVER_JSON)
    schema_env.setattr("litellm.acompletion", _seq([_resp(""), _resp(wrapped)], captured))
    llm = LiteLLM(model_name=model, temperature=0.0)

    empty = await llm.call(prompt="go", message_history=[{"role": "user", "content": ""}])
    raw = await llm.call(prompt="go", message_history=[])

    assert len(captured) == 2 and empty.content == "" and raw.content == wrapped
    assert captured[0]["response_format"] is None and "tools" not in captured[0]
    if model == DEEPSEEK:  # Claude names get Anthropic cache_control added
        assert captured[0]["messages"] == [
            {"role": "user", "content": ""},
            {"role": "user", "content": "go"},
        ]
    assert set(captured[0]) == {
        "model", "drop_params", "logger_fn", "api_base", "messages",
        "response_format", "reasoning_effort", "temperature",
    }
