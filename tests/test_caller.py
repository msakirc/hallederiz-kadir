"""Tests for the main call() function with mocked litellm and backends."""
import sys, os, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unittest.mock import AsyncMock, MagicMock, patch
from hallederiz_kadir.caller import call, _resolve_max_tokens
from hallederiz_kadir.types import CallResult, CallError


# ── max_tokens resolution (reasoning-token starvation fix) ──────────────


def test_resolve_max_tokens_local_uncapped():
    """Local models: no cap — llama-server enforces ctx-size naturally."""
    assert _resolve_max_tokens(
        is_local=True, is_thinking=False,
        model_max_tokens=8192, estimated_output_tokens=500,
    ) is None


def test_resolve_max_tokens_cloud_nonthinking_caps_at_est_x2():
    """Cloud non-thinking: est*2 cost guard (bounded by model cap)."""
    assert _resolve_max_tokens(
        is_local=False, is_thinking=False,
        model_max_tokens=65536, estimated_output_tokens=500,
    ) == 1000


def test_resolve_max_tokens_cloud_nonthinking_floor_256():
    """Cloud non-thinking floor: 256 so Gemini never sees max_tokens=0."""
    assert _resolve_max_tokens(
        is_local=False, is_thinking=False,
        model_max_tokens=65536, estimated_output_tokens=0,
    ) == 256


def test_resolve_max_tokens_cloud_thinking_not_starved_by_est_x2():
    """Cloud THINKING: the est*2 visible-output heuristic must NOT cap the
    call — reasoning tokens count against max_output_tokens on Gemini/OpenAI,
    so est*2 (e.g. 3158 for arch ADR 4.1) gets entirely consumed by reasoning
    (3179 observed) and the structured artifact truncates -> empty-arg
    write_file -> DLQ. Thinking calls use the provider's own max cap instead,
    mirroring the local path.
    """
    cap = _resolve_max_tokens(
        is_local=False, is_thinking=True,
        model_max_tokens=65536, estimated_output_tokens=1579,
    )
    assert cap == 65536  # full provider cap, NOT 1579*2=3158


def test_resolve_max_tokens_cloud_thinking_defaults_cap_when_unknown():
    """Cloud thinking with unknown model cap: fall back to 4096, never est*2."""
    assert _resolve_max_tokens(
        is_local=False, is_thinking=True,
        model_max_tokens=None, estimated_output_tokens=500,
    ) == 4096


def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_model_info(is_local=True, litellm_name="openai/qwen3-30b",
                     name="qwen3-30b", thinking_model=False,
                     supports_function_calling=True, supports_json_mode=False,
                     api_base=None, max_tokens=4096, location="local",
                     provider="llama_cpp", sampling_overrides=None,
                     is_free=False, tokens_per_second=0.0):
    m = MagicMock()
    m.is_local = is_local
    m.litellm_name = litellm_name
    m.name = name
    m.thinking_model = thinking_model
    m.supports_function_calling = supports_function_calling
    m.supports_json_mode = supports_json_mode
    m.api_base = api_base or ("http://localhost:8080" if is_local else None)
    m.max_tokens = max_tokens
    m.location = location
    m.provider = provider
    m.sampling_overrides = sampling_overrides
    m.is_free = is_free
    m.tokens_per_second = tokens_per_second
    m.has_vision = False
    return m


def _make_litellm_response(content="Hello", tool_calls=None,
                           prompt_tokens=10, completion_tokens=5):
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    msg.reasoning_content = None
    msg.thinking = None
    choice = MagicMock()
    choice.message = msg
    choice.finish_reason = "stop"
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = MagicMock()
    resp.usage.prompt_tokens = prompt_tokens
    resp.usage.completion_tokens = completion_tokens
    resp._hidden_params = {}
    return resp


def _local_patches():
    """Common patches for local model tests: no DaLLaMa, mock streaming."""
    resp = _make_litellm_response()
    return (
        resp,
        patch("hallederiz_kadir.caller._get_dallama", return_value=None),
        patch("hallederiz_kadir.caller._stream_with_accumulator",
              new_callable=AsyncMock, return_value=resp),
    )


@patch("hallederiz_kadir.caller.litellm")
def test_call_local_success(mock_litellm):
    """Local model call succeeds — returns CallResult."""
    resp, p_dallama, p_stream = _local_patches()
    with p_dallama, p_stream:
        model = _make_model_info(is_local=True)
        result = run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                               tools=None, timeout=60.0, task="executor",
                               needs_thinking=False, estimated_output_tokens=500))
    assert isinstance(result, CallResult)
    assert result.content == "Hello"
    assert result.is_local is True
    assert result.cost == 0.0


@patch("hallederiz_kadir.caller.litellm")
def test_call_cloud_success(mock_litellm):
    """Cloud model call succeeds — uses KDV pre/post."""
    mock_litellm.acompletion = AsyncMock(return_value=_make_litellm_response())
    model = _make_model_info(is_local=False, litellm_name="groq/llama-8b",
                             name="llama-8b", location="cloud", provider="groq", api_base=None)
    with patch("hallederiz_kadir.caller._kdv_pre_call", return_value=(True, 0.0, False, "", False)), \
         patch("hallederiz_kadir.caller._kdv_post_call"), \
         patch("hallederiz_kadir.caller.litellm.completion_cost", return_value=0.001):
        result = run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                               tools=None, timeout=60.0, task="executor",
                               needs_thinking=False, estimated_output_tokens=500))
    assert isinstance(result, CallResult)
    assert result.is_local is False
    assert result.provider == "groq"


@patch("hallederiz_kadir.caller.litellm")
def test_call_cloud_begin_end_call_lifecycle(mock_litellm):
    """Cloud success path must begin_call after admission grant and
    end_call in the finally block. RPM in-flight reservation invariant —
    handle is held only for the duration of the litellm POST."""
    mock_litellm.acompletion = AsyncMock(return_value=_make_litellm_response())
    model = _make_model_info(is_local=False, litellm_name="cerebras/llama-8b",
                             name="llama-8b", location="cloud", provider="cerebras", api_base=None)
    sentinel_handle = object()
    begin_mock = MagicMock(return_value=sentinel_handle)
    end_mock = MagicMock()
    with patch("hallederiz_kadir.caller._kdv_pre_call", return_value=(True, 0.0, False, "", False)), \
         patch("hallederiz_kadir.caller._kdv_post_call"), \
         patch("hallederiz_kadir.caller._kdv_begin_call", begin_mock), \
         patch("hallederiz_kadir.caller._kdv_end_call", end_mock), \
         patch("hallederiz_kadir.caller.litellm.completion_cost", return_value=0.001):
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=None, timeout=60.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    begin_mock.assert_called_once_with("cerebras", "cerebras/llama-8b")
    end_mock.assert_called_once_with(sentinel_handle)


@patch("hallederiz_kadir.caller.litellm")
def test_call_cloud_end_call_fires_on_failure(mock_litellm):
    """end_call must fire even when the litellm call raises. Without
    finally-block release, a crashing dispatch leaks the in-flight slot
    until the 180s TTL prunes it — leaves selector seeing phantom load."""
    mock_litellm.acompletion = AsyncMock(side_effect=asyncio.TimeoutError)
    model = _make_model_info(is_local=False, litellm_name="cerebras/llama-8b",
                             location="cloud", provider="cerebras", api_base=None)
    sentinel_handle = object()
    begin_mock = MagicMock(return_value=sentinel_handle)
    end_mock = MagicMock()
    with patch("hallederiz_kadir.caller._kdv_pre_call", return_value=(True, 0.0, False, "", False)), \
         patch("hallederiz_kadir.caller._kdv_record_failure"), \
         patch("hallederiz_kadir.caller._kdv_begin_call", begin_mock), \
         patch("hallederiz_kadir.caller._kdv_end_call", end_mock):
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=None, timeout=1.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    begin_mock.assert_called_once()
    end_mock.assert_called_once_with(sentinel_handle)


@patch("hallederiz_kadir.caller.litellm")
def test_call_local_skips_cloud_inflight(mock_litellm):
    """Local calls go through DaLLaMa's begin_inference / end_inference,
    not KDV's begin_call / end_call. Confirm the cloud helpers stay quiet
    on local path so we don't double-wire concurrency tracking."""
    resp = _make_litellm_response()
    stream_mock = AsyncMock(return_value=resp)
    begin_mock = MagicMock()
    end_mock = MagicMock()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch("hallederiz_kadir.caller._stream_with_accumulator", stream_mock), \
         patch("hallederiz_kadir.caller._kdv_begin_call", begin_mock), \
         patch("hallederiz_kadir.caller._kdv_end_call", end_mock):
        model = _make_model_info(is_local=True)
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=None, timeout=60.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    begin_mock.assert_not_called()
    # end_call gets called once with None — the early-init sentinel.
    # _kdv_end_call returns immediately on None; no leak risk.
    end_mock.assert_called_once_with(None)


@patch("hallederiz_kadir.caller.litellm")
def test_call_disables_internal_retries(mock_litellm):
    """num_retries + max_retries must be 0 for both local and cloud paths.
    OpenAI SDK default max_retries=2 — internally retries on 429 with
    same idempotency_key, bypassing pre_call/canary/record_attempt. With
    retry-after of 55s on a rpm=1 cerebras tier, the second internal
    retry burns a guaranteed provider 429 KDV never sees."""
    mock_litellm.acompletion = AsyncMock(return_value=_make_litellm_response())
    model = _make_model_info(is_local=False, litellm_name="cerebras/llama-8b",
                             location="cloud", provider="cerebras", api_base=None)
    with patch("hallederiz_kadir.caller._kdv_pre_call", return_value=(True, 0.0, False, "", False)), \
         patch("hallederiz_kadir.caller._kdv_post_call"), \
         patch("hallederiz_kadir.caller.litellm.completion_cost", return_value=0.001):
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=None, timeout=60.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    kwargs = mock_litellm.acompletion.call_args.kwargs
    assert kwargs.get("num_retries") == 0
    assert kwargs.get("max_retries") == 0


@patch("hallederiz_kadir.caller.litellm")
def test_call_timeout_returns_call_error(mock_litellm):
    """Timeout returns CallError with category='timeout'."""
    mock_litellm.acompletion = AsyncMock(side_effect=asyncio.TimeoutError)
    model = _make_model_info(is_local=False, litellm_name="groq/llama-8b",
                             location="cloud", provider="groq", api_base=None)
    with patch("hallederiz_kadir.caller._kdv_pre_call", return_value=(True, 0.0, False, "", False)), \
         patch("hallederiz_kadir.caller._kdv_record_failure"):
        result = run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                               tools=None, timeout=1.0, task="executor",
                               needs_thinking=False, estimated_output_tokens=500))
    assert isinstance(result, CallError)
    assert result.category == "timeout"
    assert result.retryable is True


@patch("hallederiz_kadir.caller.litellm")
def test_call_sets_api_key_for_local(mock_litellm):
    """Local models get api_key='sk-no-key' in completion_kwargs.

    For local models without tools, streaming is used. The kwargs are passed
    to _stream_with_accumulator which internally calls litellm.acompletion.
    We verify the kwargs via the stream mock.
    """
    resp = _make_litellm_response()
    stream_mock = AsyncMock(return_value=resp)
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch("hallederiz_kadir.caller._stream_with_accumulator", stream_mock):
        model = _make_model_info(is_local=True)
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=None, timeout=60.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    # _stream_with_accumulator receives completion_kwargs as first arg
    kwargs = stream_mock.call_args[0][0]  # first positional arg
    assert kwargs["api_key"] == "sk-no-key"


@patch("hallederiz_kadir.caller.litellm")
def test_call_tools_set_tool_choice(mock_litellm):
    """When tools provided and model supports FC, tool_choice='auto'.

    Local models always stream — tool calls go through _stream_with_accumulator.
    """
    resp = _make_litellm_response()
    stream_mock = AsyncMock(return_value=resp)
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch("hallederiz_kadir.caller._stream_with_accumulator", stream_mock):
        model = _make_model_info(is_local=True, supports_function_calling=True)
        tools = [{"type": "function", "function": {"name": "search"}}]
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=tools, timeout=60.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    kwargs = stream_mock.call_args[0][0]  # completion_kwargs passed to stream accumulator
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == "auto"


@patch("hallederiz_kadir.caller.litellm")
def test_call_json_mode_fallback(mock_litellm):
    """When tools given but model lacks FC, falls back to json_mode.

    No FC means use_tools=None, so local models use streaming path.
    """
    resp = _make_litellm_response()
    stream_mock = AsyncMock(return_value=resp)
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch("hallederiz_kadir.caller._stream_with_accumulator", stream_mock):
        model = _make_model_info(is_local=True, supports_function_calling=False, supports_json_mode=True)
        tools = [{"type": "function", "function": {"name": "search"}}]
        run_async(call(model=model, messages=[{"role": "user", "content": "hello"}],
                       tools=tools, timeout=60.0, task="executor",
                       needs_thinking=False, estimated_output_tokens=500))
    kwargs = stream_mock.call_args[0][0]
    assert "tools" not in kwargs
    assert kwargs["response_format"] == {"type": "json_object"}


# ── response_format (constrained decoding) ─────────────────────────────


_RF_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "test_artifact",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["a", "b"],
            "properties": {"a": {}, "b": {}},
        },
    },
}


def _make_model_info_with_jschema(**kwargs):
    js = kwargs.pop("supports_json_schema", False)
    m = _make_model_info(**kwargs)
    m.supports_json_schema = js
    return m


@patch("hallederiz_kadir.caller.litellm")
def test_response_format_passthrough_when_supported(mock_litellm):
    """Capable model + caller-provided json_schema -> kwargs include it as-is."""
    resp, p_dallama, p_stream = _local_patches()
    stream_mock = p_stream.kwargs["new"] if "new" in p_stream.kwargs else AsyncMock(return_value=resp)
    with p_dallama, patch(
        "hallederiz_kadir.caller._stream_with_accumulator",
        new_callable=AsyncMock, return_value=resp,
    ) as sm:
        model = _make_model_info_with_jschema(
            is_local=True, supports_function_calling=False,
            supports_json_mode=True, supports_json_schema=True,
        )
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            response_format=_RF_JSON_SCHEMA,
        ))
    kwargs = sm.call_args[0][0]
    assert kwargs["response_format"] == _RF_JSON_SCHEMA


@patch("hallederiz_kadir.caller.litellm")
def test_response_format_degrades_to_json_object_when_no_schema(mock_litellm):
    """json_schema requested but model only supports json_mode -> json_object fallback."""
    resp = _make_litellm_response()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch(
            "hallederiz_kadir.caller._stream_with_accumulator",
            new_callable=AsyncMock, return_value=resp,
         ) as sm:
        model = _make_model_info_with_jschema(
            is_local=True, supports_function_calling=False,
            supports_json_mode=True, supports_json_schema=False,
        )
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            response_format=_RF_JSON_SCHEMA,
        ))
    kwargs = sm.call_args[0][0]
    assert kwargs["response_format"] == {"type": "json_object"}


@patch("hallederiz_kadir.caller.litellm")
def test_response_format_dropped_when_no_json_at_all(mock_litellm):
    """Model lacks both json_schema AND json_mode -> response_format dropped entirely."""
    resp = _make_litellm_response()
    mock_litellm.acompletion = AsyncMock(return_value=resp)
    with patch(
        "hallederiz_kadir.caller._kdv_pre_call",
        return_value=(True, 0.0, False, "", False),
    ):
        model = _make_model_info_with_jschema(
            is_local=False, location="cloud", provider="anthropic",
            supports_function_calling=True,
            supports_json_mode=False, supports_json_schema=False,
        )
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            response_format=_RF_JSON_SCHEMA,
        ))
    kwargs = mock_litellm.acompletion.call_args.kwargs
    assert "response_format" not in kwargs


@patch("hallederiz_kadir.caller.litellm")
def test_response_format_ignored_with_function_calling_tools(mock_litellm):
    """When tools+FC active, response_format is suppressed (mutually exclusive)."""
    resp = _make_litellm_response()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch(
            "hallederiz_kadir.caller._stream_with_accumulator",
            new_callable=AsyncMock, return_value=resp,
         ) as sm:
        model = _make_model_info_with_jschema(
            is_local=True, supports_function_calling=True,
            supports_json_mode=True, supports_json_schema=True,
        )
        tools = [{"type": "function", "function": {"name": "search"}}]
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=tools, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            response_format=_RF_JSON_SCHEMA,
        ))
    kwargs = sm.call_args[0][0]
    # tools branch wins; json_schema not propagated (would conflict with tool_choice)
    assert kwargs.get("tools") == tools
    assert kwargs.get("response_format") != _RF_JSON_SCHEMA


# ── task_obj telemetry plumbing ─────────────────────────────────────────


@patch("hallederiz_kadir.caller.litellm")
def test_task_obj_populates_record_call_tokens(mock_litellm):
    """task_obj dict reaches record_call_tokens with non-NULL keys.

    Without this plumbing the B-table rollup filters every row out (it
    requires non-NULL agent_type + workflow_step_id) and calibration
    starves. Verify task.id, task.agent_type, task.context.workflow_step_id,
    task.context.workflow_phase, iteration_n, call_category all flow.
    """
    captured = {}

    async def _capture(**kw):
        captured.update(kw)

    resp = _make_litellm_response()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch(
            "hallederiz_kadir.caller._stream_with_accumulator",
            new_callable=AsyncMock, return_value=resp,
         ), \
         patch("dabidabi.record_call_tokens", new=_capture):
        model = _make_model_info(is_local=True)
        task_obj = {
            "id": 1234,
            "agent_type": "coder",
            "context": {
                "workflow_step_id": "5.4b",
                "workflow_phase": "phase_5",
            },
        }
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            task_obj=task_obj, iteration_n=3, call_category="main_work",
        ))
    assert captured.get("task_id") == 1234
    assert captured.get("agent_type") == "coder"
    assert captured.get("workflow_step_id") == "5.4b"
    assert captured.get("workflow_phase") == "phase_5"
    assert captured.get("iteration_n") == 3
    assert captured.get("call_category") == "main_work"


@patch("hallederiz_kadir.caller.litellm")
def test_task_obj_none_yields_null_keys(mock_litellm):
    """No task_obj (e.g. shopping pipeline) -> NULL keys, no crash.

    Rollup will discard these rows; that's expected. The contract is
    that the call still succeeds and leaves a row with the call_category.
    """
    captured = {}

    async def _capture(**kw):
        captured.update(kw)

    resp = _make_litellm_response()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch(
            "hallederiz_kadir.caller._stream_with_accumulator",
            new_callable=AsyncMock, return_value=resp,
         ), \
         patch("dabidabi.record_call_tokens", new=_capture):
        model = _make_model_info(is_local=True)
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            call_category="overhead",
        ))
    assert captured.get("task_id") is None
    assert captured.get("agent_type") is None
    assert captured.get("workflow_step_id") is None
    assert captured.get("workflow_phase") is None
    assert captured.get("call_category") == "overhead"


@patch("hallederiz_kadir.caller.litellm")
def test_cloud_provider_key_overrides_litellm_env_fallback(mock_litellm, monkeypatch):
    """Explicit api_key arg must override litellm's env-var fallback chain.

    Without this, litellm picks GOOGLE_API_KEY when both GOOGLE_API_KEY and
    GEMINI_API_KEY are set — and if the GOOGLE_API_KEY targets a project
    where Generative Language API is disabled, every gemini call 403s.
    Production triage 2026-04-30: GOOGLE_API_KEY OS env var pointed to
    project 1014325976735 (API disabled); GEMINI_API_KEY in .env pointed
    to a working project. Bot kept hitting 403 until this override landed.
    """
    monkeypatch.setenv("GOOGLE_API_KEY", "WRONG-key-from-os-env")
    monkeypatch.setenv("GEMINI_API_KEY", "RIGHT-key-from-dotenv")
    resp = _make_litellm_response()
    mock_litellm.acompletion = AsyncMock(return_value=resp)
    model = _make_model_info(
        is_local=False, litellm_name="gemini/gemini-flash-latest",
        location="cloud", provider="gemini", api_base=None,
    )
    with patch("hallederiz_kadir.caller._kdv_pre_call", return_value=(True, 0.0, False, "", False)), \
         patch("hallederiz_kadir.caller._kdv_record_attempt"), \
         patch("hallederiz_kadir.caller._kdv_post_call"), \
         patch("hallederiz_kadir.caller.litellm.completion_cost", return_value=0.0):
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
        ))
    kwargs = mock_litellm.acompletion.call_args.kwargs
    assert kwargs["api_key"] == "RIGHT-key-from-dotenv", (
        f"Expected GEMINI_API_KEY override, got {kwargs.get('api_key')}"
    )


@patch("hallederiz_kadir.caller.litellm")
def test_task_obj_context_as_json_string(mock_litellm):
    """task['context'] sometimes stored as JSON string in DB rows. Parse it."""
    import json as _json
    captured = {}

    async def _capture(**kw):
        captured.update(kw)

    resp = _make_litellm_response()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch(
            "hallederiz_kadir.caller._stream_with_accumulator",
            new_callable=AsyncMock, return_value=resp,
         ), \
         patch("dabidabi.record_call_tokens", new=_capture):
        model = _make_model_info(is_local=True)
        task_obj = {
            "id": 999,
            "agent_type": "researcher",
            "context": _json.dumps({"workflow_step_id": "7.6", "workflow_phase": "phase_7"}),
        }
        run_async(call(
            model=model, messages=[{"role": "user", "content": "hi"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
            task_obj=task_obj,
        ))
    assert captured.get("workflow_step_id") == "7.6"
    assert captured.get("workflow_phase") == "phase_7"
