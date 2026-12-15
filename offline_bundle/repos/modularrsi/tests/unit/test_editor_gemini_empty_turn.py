"""[rsi-kit patch] Editor + Gemini: no request may end with an empty user turn.

Gemini 4 smoke (kit 8e1b87a): every editor session failed with HTTP 400
"Requests ending with a model turn are not supported". When an editor reply
runs no action, the next prompt is the empty observation
(editor_file_tools.format_continuation_prompt passes it through). The fake
endpoint below behaves like Gemini's OpenAI-compatible endpoint is assumed to:
an empty user turn is dropped, so the request ends with the model turn.
"""

import pytest
from litellm.exceptions import BadRequestError as LiteLLMBadRequestError

from harbor.agents.terminus_2_modular.self_evo import run_editor as re_mod

pytestmark = pytest.mark.unit

NO_ACTION = (
    "<response><analysis>I need to look at the module first.</analysis>"
    "<plan>Read the tools module next.</plan></response>"
)
COMMIT = (
    "<response><analysis>Done.</analysis><plan>Commit.</plan>"
    "<actions><commit_patch/></actions></response>"
)


def _endpoint(replies: list[str], requests: list[list[dict]], gemini_like: bool):
    async def fake_acompletion(**kwargs):
        msgs = kwargs["messages"]
        requests.append([dict(m) for m in msgs])
        kept = [m for m in msgs if not (m["role"] == "user" and not str(m["content"]).strip())]
        if gemini_like and kept[-1]["role"] == "assistant":
            raise LiteLLMBadRequestError(
                message="Requests ending with a model turn are not supported.",
                model="gemini-4-hydrogen",
                llm_provider="openai",
            )
        content = replies[min(len(requests) - 1, len(replies) - 1)]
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


async def _run(tmp_path, monkeypatch, model: str, gemini_like: bool):
    for var in ("HARBOR_EDITOR_MODEL", "HARBOR_EDITOR_API_BASE", "HARBOR_MODEL_INFO"):
        monkeypatch.delenv(var, raising=False)
    requests: list[list[dict]] = []
    monkeypatch.setattr(
        "litellm.acompletion", _endpoint([NO_ACTION, COMMIT], requests, gemini_like)
    )
    staging = tmp_path / "staging"
    (staging / "tools").mkdir(parents=True)
    (staging / "tools" / "baseline.py").write_text("x = 1\n")
    outcome = await re_mod.run_editor(
        staging_dir=staging,
        instruction="Investigate and commit.",
        model_name=model,
        logs_dir=tmp_path / "logs" / "gen_1_candidate_1_contrast_t1",
        max_turns=4,
    )
    return outcome, requests


async def test_gemini_editor_after_no_action_reply(tmp_path, monkeypatch):
    outcome, requests = await _run(
        tmp_path, monkeypatch, "openai/gemini-4-hydrogen", gemini_like=True
    )
    assert len(requests) >= 2
    assert requests[1][-1] == {"role": "user", "content": "(no output)"}
    assert outcome.committed and outcome.error is None, outcome.error
    assert not (outcome.logs_dir / re_mod.EDITOR_ERROR_LOG).exists()


async def test_other_models_still_get_the_empty_turn(tmp_path, monkeypatch):
    outcome, requests = await _run(
        tmp_path, monkeypatch, "openai/deepseek-v4-flash", gemini_like=False
    )
    assert requests[1][-1] == {"role": "user", "content": ""}
    assert outcome.committed


async def test_editor_llm_error_is_kept_in_editor_errors_log(tmp_path, monkeypatch):
    """Without the placeholder (a non-gemini name on a Gemini-like endpoint) the
    request fails; the HTTP error text lands in editor_errors.log."""
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    outcome, requests = await _run(
        tmp_path, monkeypatch, "openai/proxy-model", gemini_like=True
    )
    assert not outcome.committed
    log = (outcome.logs_dir / re_mod.EDITOR_ERROR_LOG).read_text()
    assert "LLM call failed" in log
    assert "Requests ending with a model turn are not supported" in log


async def _no_sleep(*_args, **_kwargs):
    return None
