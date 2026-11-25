"""Regression tests: local tok/s must measure generation only.

Before the fix, caller.py divided completion tokens by the wall time of the
whole retry loop (retries + backoff + prompt prefill). Short-output /
long-prompt calls (classifier, grader) read below 2 tok/s and the registry
demoted healthy local models permanently.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from hallederiz_kadir.caller import call, _stream_with_accumulator
from hallederiz_kadir.speed import (
    MIN_SPEED_SAMPLE_TOKENS,
    extract_llama_timings,
    generation_tps,
)
from hallederiz_kadir.types import CallResult



def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_model_info():
    m = MagicMock()
    m.is_local = True
    m.litellm_name = "openai/qwen3-30b"
    m.name = "qwen3-30b"
    m.thinking_model = False
    m.supports_function_calling = True
    m.supports_json_mode = False
    m.api_base = "http://localhost:8080"
    m.max_tokens = 4096
    m.location = "local"
    m.provider = "llama_cpp"
    m.sampling_overrides = None
    m.is_free = False
    m.tokens_per_second = 0.0
    m.has_vision = False
    return m


def _make_litellm_response(completion_tokens):
    msg = MagicMock()
    msg.content = "Hello"
    msg.tool_calls = None
    msg.reasoning_content = None
    msg.thinking = None
    choice = MagicMock()
    choice.message = msg
    choice.finish_reason = "stop"
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = MagicMock()
    resp.usage.prompt_tokens = 9000
    resp.usage.completion_tokens = completion_tokens
    resp._hidden_params = {}
    return resp


# ── generation_tps ──────────────────────────────────────────────────────────

def test_prefers_llama_cpp_predicted_per_second():
    tps = generation_tps(
        200, timings={"predicted_per_second": 41.7}, decode_seconds=100.0,
    )
    assert tps == 41.7


def test_falls_back_to_decode_window():
    # 101 tokens: the first lands at the start of the window, 100 decode in 4s.
    assert generation_tps(101, decode_seconds=4.0) == 25.0


def test_no_reliable_measure_returns_none():
    assert generation_tps(500) is None
    assert generation_tps(500, decode_seconds=0.0) is None
    assert generation_tps(500, timings={"predicted_per_second": 0}) is None


def test_tiny_output_returns_none():
    # Classifier / grader verdicts: a handful of tokens is pure noise.
    small = MIN_SPEED_SAMPLE_TOKENS - 1
    assert generation_tps(small, decode_seconds=0.5) is None
    assert generation_tps(
        small, timings={"predicted_per_second": 40.0},
    ) is None


def test_extract_llama_timings_shapes():
    assert extract_llama_timings(
        SimpleNamespace(timings={"predicted_per_second": 9.0})
    ) == {"predicted_per_second": 9.0}
    assert extract_llama_timings({"timings": {"predicted_per_second": 3}}) == {
        "predicted_per_second": 3,
    }
    assert extract_llama_timings(SimpleNamespace()) is None
    # MagicMock auto-attributes must not be mistaken for timings.
    assert extract_llama_timings(MagicMock()) is None


# ── streaming accumulator records the decode window ────────────────────────

def _chunk(content=None, timings=None, usage=None, finish=None):
    delta = SimpleNamespace(
        content=content, reasoning_content=None, tool_calls=None,
        role="assistant" if content else None,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish)
    c = SimpleNamespace(id="c1", choices=[choice], usage=usage)
    if timings is not None:
        c.timings = timings
    return c


class _Stream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def test_accumulator_captures_timings_and_decode_window():
    chunks = [
        _chunk(content="Hel"),
        _chunk(content="lo"),
        _chunk(finish="stop", timings={"predicted_per_second": 33.3}),
    ]
    speed_ref: dict = {}
    with patch("hallederiz_kadir.caller.litellm.acompletion",
               new=AsyncMock(return_value=_Stream(chunks))):
        run_async(_stream_with_accumulator({}, [""], speed_ref))
    assert speed_ref["timings"] == {"predicted_per_second": 33.3}
    assert speed_ref["decode_seconds"] >= 0.0


# ── call(): what reaches the registry ──────────────────────────────────────

def _run_local_call(stream_side_effect, completion_tokens):
    resp = _make_litellm_response(completion_tokens=completion_tokens)

    async def _stream(kwargs, partial_ref, speed_ref=None):
        stream_side_effect(speed_ref)
        return resp

    update = MagicMock()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch("hallederiz_kadir.caller._stream_with_accumulator",
               new=_stream), \
         patch("hallederiz_kadir.caller._update_measured_speed", new=update), \
         patch("hallederiz_kadir.caller.litellm"):
        result = run_async(call(
            model=_make_model_info(),
            messages=[{"role": "user", "content": "hello"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
        ))
    assert isinstance(result, CallResult)
    return update


def test_call_reports_generation_speed_not_wall_clock():
    def _fill(speed_ref):
        speed_ref["timings"] = {"predicted_per_second": 28.0}
        speed_ref["decode_seconds"] = 999.0

    update = _run_local_call(_fill, completion_tokens=400)
    update.assert_called_once_with("qwen3-30b", 28.0)


def test_call_skips_update_without_reliable_measure():
    # Old behaviour: completion_tokens / whole-call latency was always fed.
    update = _run_local_call(lambda ref: None, completion_tokens=400)
    update.assert_not_called()


def test_call_skips_update_for_tiny_output():
    def _fill(speed_ref):
        speed_ref["decode_seconds"] = 0.2

    update = _run_local_call(_fill, completion_tokens=5)
    update.assert_not_called()


def test_failed_attempt_measure_does_not_leak_into_retry():
    """speed_ref is per attempt: a first failed attempt's data is dropped."""
    resp = _make_litellm_response(completion_tokens=400)
    calls = {"n": 0}

    async def _stream(kwargs, partial_ref, speed_ref=None):
        calls["n"] += 1
        if calls["n"] == 1:
            speed_ref["timings"] = {"predicted_per_second": 0.5}
            raise asyncio.TimeoutError("first attempt hung")
        return resp  # second attempt: no timings, no window

    update = MagicMock()
    with patch("hallederiz_kadir.caller._get_dallama", return_value=None), \
         patch("hallederiz_kadir.caller._stream_with_accumulator",
               new=_stream), \
         patch("hallederiz_kadir.caller._update_measured_speed", new=update), \
         patch("hallederiz_kadir.retry.asyncio.sleep", new=AsyncMock()), \
         patch("hallederiz_kadir.caller.litellm"):
        result = run_async(call(
            model=_make_model_info(),
            messages=[{"role": "user", "content": "hello"}],
            tools=None, timeout=60.0, task="executor",
            needs_thinking=False, estimated_output_tokens=500,
        ))
    assert isinstance(result, CallResult)
    assert calls["n"] == 2
    update.assert_not_called()
