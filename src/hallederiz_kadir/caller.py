"""Main call function — HaLLederiz Kadir's entry point.

Receives a ModelInfo + messages from the dispatcher and handles:
  - completion_kwargs building (sampling, api_base, api_key, tools)
  - local vs cloud routing (DaLLaMa infer / KDV pre/post)
  - litellm.acompletion with streaming
  - response parsing and quality check
  - metrics, audit, logging
"""
from __future__ import annotations
import asyncio
import logging
import time
from typing import Callable
import litellm
from .types import CallResult, CallError
from .response import parse_response
from .retry import execute_with_retry, classify_error
from .speed import extract_llama_timings, generation_tps

litellm.suppress_debug_info = True
litellm.return_response_headers = True
# Use litellm's pooled httpx transport, not its aiohttp transport. The aiohttp
# path (litellm issue #12443) creates ClientSessions whose async close can't run
# from __del__, so aiohttp's finalizer logged "Unclosed client session" at ERROR
# in the orchestrator on every async-client (re)creation. httpx is pooled+closed
# cleanly. See packages/hallederiz_kadir/tests/test_aiohttp_transport.py.
litellm.disable_aiohttp_transport = True

# Silence LiteLLM's Python logger. ``suppress_debug_info=True`` only mutes
# the verbose stdout dump; the logger emits DEBUG events independently
# (HTTP request preview, AiohttpTransport setup, etc.) and they get
# routed into hallederiz_kadir.jsonl + wrapper_restart.out via the
# orchestrator's stdio capture. Production triage 2026-05-01: this
# stream filled 50MB/min and pushed the C: drive to 100% inside hours.
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("litellm").setLevel(logging.WARNING)
logging.getLogger("LiteLLM Router").setLevel(logging.WARNING)
logging.getLogger("LiteLLM Proxy").setLevel(logging.WARNING)
# No global request_timeout — each call passes its own timeout via
# completion_kwargs["timeout"], computed from the dispatcher's budget.
# A global cap here silently truncates long generations (e.g. 300s coder
# calls capped to 120s).


def _http_timeout(timeout: float) -> float | None:
    """Resolve the HTTP timeout handed to litellm for one call.

    A non-positive ``timeout`` is the dispatcher's "no wall-clock cap" sentinel
    for local models (``llm_dispatcher.execute`` passes 0.0 for ``is_local``):
    slow CPU-offloaded / thinking generation must NOT be aborted by a fixed HTTP
    deadline — the stream-inactivity watchdog (INITIAL/INTER_CHUNK_TIMEOUT) is
    what governs genuine hangs. Return ``None`` so litellm imposes no request
    timeout. The old ``max(10.0, timeout - 5.0)`` collapsed the 0.0 sentinel into
    a 10s HTTP timeout and killed legitimate slow local calls (intake #73: a
    model the selector itself estimated at ~100s got a 10s deadline →
    APITimeoutError). For a positive budget, leave 5s headroom (floored at 10s).
    """
    if timeout <= 0:
        return None
    return max(10.0, float(timeout) - 5.0)


def _resolve_max_tokens(
    *,
    is_local: bool,
    is_thinking: bool,
    model_max_tokens: int | None,
    estimated_output_tokens: int,
) -> int | None:
    """Resolve the ``max_tokens`` ceiling for one completion request.

    - Local models: ``None`` — don't cap. llama-server enforces ctx-size
      naturally and the post-execute hook summarizes long artifacts.
    - Cloud THINKING models: the provider's own ``max_output_tokens`` cap.
      Reasoning tokens count against ``max_output_tokens`` on Gemini/OpenAI,
      so the ``est*2`` visible-output heuristic gets entirely consumed by
      reasoning and the structured artifact truncates mid-stream — the
      function-call ``arguments`` JSON then fails to parse and silently
      becomes ``{}``, so ``write_file`` runs arg-less and the step DLQs
      (mission 81 ADR step 4.1: 3179 reasoning tokens > 3158 est*2 cap →
      empty-arg write_file → "tool unavailable" loop → DLQ). Capping at the
      provider max mirrors the local "let the server govern" path.
    - Cloud non-thinking models: ``est*2`` cost guard, floored at 256 (Gemini
      rejects ``max_output_tokens=0``) and bounded by the provider cap.
    """
    if is_local:
        return None
    # model.max_tokens can be None when detect_cloud_model picked up a
    # litellm.get_model_info entry whose `max_output_tokens` key was
    # explicitly None (some openrouter meta-routes do this). Default 4096.
    model_cap = model_max_tokens if model_max_tokens is not None else 4096
    if is_thinking:
        return model_cap
    # Floor at 256: callers that forget to set estimated_output_tokens would
    # otherwise send max_tokens=0, which Gemini rejects with
    # "max_output_tokens must be positive". Cap is still respected.
    return max(256, min(estimated_output_tokens * 2, model_cap))


def _gemini_sanitize_schema(schema):
    """Recursively rewrite a JSON Schema dict for Gemini compatibility.

    Gemini accepts type-unions only when each branch is fully formed:
    `array` requires `items`, `object` requires `properties` /
    `additionalProperties`. Our permissive `_LEAF_VALUE_SCHEMA` emits
    `{"type": ["string","number","boolean","array","object","null"]}`
    which Gemini translates internally to `any_of: [...]` with a bare
    array branch -> `any_of[3].items: missing field` (4+ production
    incidents 2026-05-07, mission 67 steps 0.2, 0.3, 5.x, 9.x). Big
    schemas with this leaf trip the state-machine cap before validation
    even runs ("too many states for serving").

    Strategy: when a `type` key is a list, drop "array" and "object"
    entries (we can't reliably synthesize valid items/properties without
    knowing intended content), keep the scalar branches. Collapse to a
    single string when the list becomes empty as a last-resort fallback
    so the field still parses. Recurses through properties, items,
    any_of/one_of/all_of, $defs, definitions.
    """
    if isinstance(schema, list):
        return [_gemini_sanitize_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, list):
            kept = [t for t in v if t not in ("array", "object")]
            if not kept:
                kept = ["string"]
            v = kept[0] if len(kept) == 1 else kept
        elif isinstance(v, (dict, list)):
            v = _gemini_sanitize_schema(v)
        out[k] = v
    return out


def _gemini_sanitize_response_format(response_format: dict) -> dict:
    """Apply schema sanitization to the json_schema payload."""
    if not isinstance(response_format, dict):
        return response_format
    js = response_format.get("json_schema")
    if not isinstance(js, dict):
        return response_format
    inner = js.get("schema")
    if not isinstance(inner, dict):
        return response_format
    new_inner = _gemini_sanitize_schema(inner)
    return {
        **response_format,
        "json_schema": {**js, "schema": new_inner},
    }


# ─── Lazy singleton accessors ──────────────────────────────────────────────

def _get_logger():
    try:
        from yazbunu import get_logger
        return get_logger("hallederiz_kadir")
    except Exception:
        import logging
        return logging.getLogger("hallederiz_kadir")


def _get_dallama():
    try:
        from src.models.local_model_manager import get_local_manager
        return get_local_manager()
    except Exception:
        return None


def _kdv_pre_call(litellm_name: str, provider: str, estimated_tokens: int):
    """Returns: (allowed, wait_seconds, daily_exhausted, reason, binding_provider)"""
    try:
        from src.core.router import get_kdv
        kdv = get_kdv()
        pre = kdv.pre_call(litellm_name, provider, estimated_tokens)
        return (
            pre.allowed, pre.wait_seconds, pre.daily_exhausted,
            getattr(pre, "reason", ""),
            getattr(pre, "binding_provider", False),
        )
    except Exception:
        return (True, 0.0, False, "", False)


def _kdv_post_call(litellm_name, provider, headers, token_count, reserved_tokens=0):
    try:
        from src.core.router import get_kdv
        get_kdv().post_call(
            litellm_name, provider,
            headers=headers, token_count=token_count,
            reserved_tokens=reserved_tokens,
        )
    except Exception:
        pass


def _kdv_record_attempt(litellm_name, provider, headers=None, estimated_tokens=0):
    """Record an outgoing API attempt with KDV. Reserves TPM provisionally
    so a concurrent admission on the same model sees the reservation and
    refuses if the budget is tight. post_call corrects to actual.
    """
    try:
        from src.core.router import get_kdv
        get_kdv().record_attempt(
            litellm_name, provider,
            headers=headers, estimated_tokens=estimated_tokens,
        )
    except Exception:
        pass


def _kdv_release_reservation(litellm_name, provider, reserved_tokens):
    """Roll back a TPM reservation when the call never produced tokens."""
    try:
        from src.core.router import get_kdv
        get_kdv().release_reservation(litellm_name, provider, reserved_tokens)
    except Exception:
        pass


def _kdv_begin_call(provider, litellm_name):
    """Register a cloud in-flight handle with KDV's InFlightTracker.

    The tracker pushes the count through to nerd_herd via the state-getter
    configured at startup (see src/core/router.py:configure_in_flight_push).
    Pressure signals (S1/S2/S3/S5/S7/S9) read `rl.in_flight` and subtract
    from `remaining` when computing depletion. Selector then ranks against
    effective_remaining so concurrent dispatch on the same provider during
    burst fan-out gets damped without waiting for response headers to land.
    Returns the handle (pass to _kdv_end_call) or None on failure."""
    try:
        from kuleden_donen_var import begin_call
        return begin_call(provider, litellm_name)
    except Exception:
        return None


def _kdv_end_call(handle):
    """Release a cloud in-flight handle. Idempotent (second call no-ops via
    the tracker's token filter). Tracker also has a 180s TTL safety net
    for crashes that prevent a normal end_call."""
    if handle is None:
        return
    try:
        from kuleden_donen_var import end_call
        end_call(handle)
    except Exception:
        pass


def _kdv_record_failure(litellm_name, provider, reason, error_message=""):
    try:
        from src.core.router import get_kdv
        get_kdv().record_failure(
            litellm_name, provider, reason, error_message=error_message,
        )
    except Exception:
        pass


def _get_sampling_params(task, sampling_overrides=None):
    try:
        from fatih_hoca.profiles import get_sampling_params
        return get_sampling_params(task, sampling_overrides=sampling_overrides)
    except Exception:
        return None


def _record_metrics(model_name, cost, latency_ms, tokens):
    try:
        from src.infra.metrics import track_model_call_metrics
        track_model_call_metrics(model=model_name, cost=cost, latency_ms=latency_ms, tokens=tokens)
    except Exception:
        pass


async def _record_audit(agent_type, model_litellm, task, cost, latency):
    try:
        from kara_kutu import audit, ACTOR_AGENT, ACTION_MODEL_CALL
        await audit(actor=f"{ACTOR_AGENT}:{agent_type or 'unknown'}", action=ACTION_MODEL_CALL,
                    target=model_litellm, details=f"task={task} cost=${cost:.4f} latency={latency:.1f}s")
    except Exception:
        pass


def _update_measured_speed(model_name: str, tok_per_sec: float) -> None:
    """Feed a generation-speed sample to the model registry (best-effort)."""
    try:
        from src.models.model_registry import get_registry
        get_registry().update_measured_speed(model_name, tok_per_sec)
    except Exception:
        pass


def _check_quality(content):
    """Returns: (is_ok, reason)"""
    if not content or len(content) < 20:
        return (True, "")
    try:
        from dogru_mu_samet import assess
        result = assess(content)
        if result.is_degenerate:
            return (False, result.summary)
    except Exception:
        pass
    return (True, "")


def _extract_reasoning_tokens(raw_result) -> int:
    """Pull reasoning token count from a litellm response.

    Two locations: top-level ``usage.reasoning_tokens`` (older litellm
    field, deepseek path) and ``usage.completion_tokens_details.reasoning_tokens``
    (OpenAI spec — groq, cerebras, gemini thinking variants). First hit wins.
    """
    usage = getattr(raw_result, "usage", None)
    if usage is None:
        return 0
    top = getattr(usage, "reasoning_tokens", None)
    if top:
        try:
            return int(top)
        except (TypeError, ValueError):
            pass
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        return 0
    nested = getattr(details, "reasoning_tokens", None)
    if nested is None and isinstance(details, dict):
        nested = details.get("reasoning_tokens")
    try:
        return int(nested or 0)
    except (TypeError, ValueError):
        return 0


# ─── Streaming ─────────────────────────────────────────────────────────────


def _streaming_guard_sink(result) -> None:
    """Z1 T5C (B3) — sink for StreamingGuardPipeline.

    Mirrors the default sink's logger.warning behaviour AND schedules a
    fire-and-forget DB row write to ``streaming_guard_log``. ``task_id``
    is resolved from the ``current_task_id`` contextvar; ``mission_id``
    is left NULL (the streaming layer doesn't carry mission context —
    join via tasks.mission_id at query time).

    Errors here are swallowed: telemetry must never abort streaming.
    """
    if result.action not in {"warn", "halt", "fix"}:
        return
    if result.action in {"warn", "halt"}:
        _get_logger().warning(
            f"[streaming_guard:{result.guard_name}] "
            f"{result.action}: {result.note}"
        )
    try:
        import asyncio as _aio
        from src.core.heartbeat import current_task_id as _ctid
        from dabidabi import record_streaming_guard_outcome
        loop = _aio.get_event_loop()
        if loop.is_running():
            loop.create_task(record_streaming_guard_outcome(
                guard_name=result.guard_name or "",
                action=result.action,
                note=result.note or "",
                task_id=_ctid.get(),
            ))
    except Exception:
        pass


async def _stream_with_accumulator(completion_kwargs, partial_content_ref,
                                   speed_ref=None):
    """Call litellm with streaming, accumulate content for partial recovery.

    ``speed_ref`` (optional dict) receives generation-only speed data for
    this attempt: ``decode_seconds`` (first generated token -> last chunk,
    excludes prefill) and llama.cpp ``timings`` when the server sends them.

    Two abort triggers:
      1. Degenerate repetition (dogru_mu_samet streaming callback).
      2. Stream-inactivity watchdog: no chunk in N seconds = hung.

    Replaces the old wall-clock per-call timeout. Healthy slow generation
    keeps producing chunks (or thinking-content deltas) — the watchdog
    only fires on real silence.
    """
    import asyncio as _asyncio
    from dogru_mu_samet.streaming import make_stream_callback
    # Size capping is llama-server's job (ctx-size); we only watch for
    # repetition / low-entropy degeneration during streaming.
    _should_abort = make_stream_callback(max_size=200_000, check_interval=2000)

    # Z1 Tier 5C (B3) — streaming post-processor pipeline. Rule-based
    # guards run on each content delta before it's accumulated. `fix`
    # outcomes rewrite the delta in place; `warn` rows go to the
    # default sink (logger.warning); `halt` aborts the stream. Opt-out
    # via KUTAI_STREAMING_GUARDS=off. Pipeline is no-op if import fails
    # so broken guards never block real LLM work.
    _stream_pipeline = None
    try:
        from hallederiz_kadir.streaming_guards import StreamingGuardPipeline
        _stream_pipeline = StreamingGuardPipeline(sink=_streaming_guard_sink)
    except Exception:
        _stream_pipeline = None

    # First-chunk wait covers prefill (10k-token prompts on 9B ≈ 50s).
    # Inter-chunk wait covers between-token silence (real stream that's
    # alive emits something — content or reasoning_content — every few
    # hundred ms; sustained 20s silence means the server is wedged).
    INITIAL_CHUNK_TIMEOUT = 180.0
    INTER_CHUNK_TIMEOUT = 20.0

    completion_kwargs["stream"] = True
    # Ask OpenAI-compatible providers (groq, openrouter, openai-direct,
    # gemini-via-openai-compat) to include usage in the final chunk. Without
    # this the streamed ModelResponse has usage=None and KDV's post_call
    # falls back to the request-time estimate. With it, KDV reflects actual
    # consumption — important for TPM bucket accuracy on free tiers where
    # estimate-vs-actual gaps cause spurious refusals or admit-and-fail.
    # Anthropic native streams its own usage shape; litellm normalises so
    # this kwarg is safe to pass everywhere.
    completion_kwargs.setdefault("stream_options", {"include_usage": True})
    chunks = []
    accumulated = ""
    accumulated_reasoning = ""
    role = "assistant"
    finish_reason = None
    final_usage = None  # Populated from any chunk that carries usage.
    # Tool call accumulation: {index: {"id": ..., "name": ..., "arguments": ...}}
    tool_call_parts: dict[int, dict] = {}

    stream = await litellm.acompletion(**completion_kwargs)
    stream_iter = stream.__aiter__()
    chunk_timeout = INITIAL_CHUNK_TIMEOUT
    # Heartbeat throttling — bumping a contextvar-backed dict on every
    # token delta is wasteful. Bump at most every 5 seconds.
    HB_INTERVAL = 5.0
    import time as _time
    _last_hb = _time.monotonic()
    _first_tok_t = None   # monotonic time of the first generated token
    _last_tok_t = None
    _timings = None
    while True:
        try:
            chunk = await _asyncio.wait_for(stream_iter.__anext__(), timeout=chunk_timeout)
        except StopAsyncIteration:
            break
        except _asyncio.TimeoutError:
            _get_logger().warning(
                f"stream-inactivity watchdog: no chunk in {chunk_timeout:.0f}s — "
                f"aborting (accumulated {len(accumulated)} chars)"
            )
            raise _asyncio.TimeoutError(
                f"Stream silent for {chunk_timeout:.0f}s"
            )
        # After the first chunk, switch to the tighter inter-chunk window.
        chunk_timeout = INTER_CHUNK_TIMEOUT
        # Heartbeat the orchestrator's no-progress watchdog. Throttled
        # so we don't churn the dict on every token delta — chunks at
        # 50+ tok/s is fine; one bump every 5s is enough.
        _now = _time.monotonic()
        if _now - _last_hb >= HB_INTERVAL:
            _last_hb = _now
            try:
                from src.core import heartbeat as _hb
                _hb.bump()
            except Exception:
                pass
        # Capture usage from any chunk that carries it. Some providers put
        # it on the final chunk (after include_usage), others sprinkle
        # incrementally (Anthropic). Last-write-wins — the final landing
        # is authoritative.
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            final_usage = chunk_usage
        _t = extract_llama_timings(chunk)
        if _t is not None:
            _timings = _t
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and (
            delta.content
            or getattr(delta, "reasoning_content", None)
            or getattr(delta, "tool_calls", None)
        ):
            if _first_tok_t is None:
                _first_tok_t = _now
            _last_tok_t = _now
        if delta:
            if delta.content:
                content_token = delta.content
                # Z1 Tier 5C (B3) — run guards before accumulating.
                if _stream_pipeline is not None:
                    try:
                        outcome = _stream_pipeline.process(content_token)
                        content_token = outcome.text
                        if outcome.halt:
                            _get_logger().warning(
                                "stream aborted: streaming_guard halt"
                            )
                            finish_reason = "length"
                            accumulated += content_token
                            partial_content_ref[0] = accumulated
                            break
                    except Exception:  # never block on guard bugs
                        content_token = delta.content
                accumulated += content_token
                partial_content_ref[0] = accumulated
            # Capture reasoning_content from thinking models (DeepSeek, etc.)
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                accumulated_reasoning += rc
            # Accumulate streamed tool_calls deltas
            if hasattr(delta, "tool_calls") and delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index if hasattr(tc_delta, "index") else 0
                    if idx not in tool_call_parts:
                        tool_call_parts[idx] = {"id": "", "name": "", "arguments": ""}
                    part = tool_call_parts[idx]
                    if hasattr(tc_delta, "id") and tc_delta.id:
                        part["id"] = tc_delta.id
                    fn = getattr(tc_delta, "function", None)
                    if fn:
                        if hasattr(fn, "name") and fn.name:
                            part["name"] = fn.name
                        if hasattr(fn, "arguments") and fn.arguments:
                            part["arguments"] += fn.arguments
            if delta.role:
                role = delta.role
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
        chunks.append(chunk)

        if _should_abort(accumulated):
            _get_logger().warning(
                "stream aborted: degenerate content detected "
                f"at {len(accumulated)} chars"
            )
            finish_reason = "length"
            break

    if speed_ref is not None:
        if _timings is not None:
            speed_ref["timings"] = _timings
        if _first_tok_t is not None and _last_tok_t is not None:
            speed_ref["decode_seconds"] = _last_tok_t - _first_tok_t

    # Z1 Tier 5C (B3) — drain streaming-guard tail (typo carry-over,
    # auto-closed fences) before reasoning rescue.
    if _stream_pipeline is not None:
        try:
            tail = _stream_pipeline.finalize()
            if tail.text:
                accumulated += tail.text
                partial_content_ref[0] = accumulated
        except Exception:
            pass

    # If content is empty but reasoning was captured, rescue it
    if not accumulated.strip() and accumulated_reasoning.strip():
        import re
        accumulated = re.sub(r"</?think>", "", accumulated_reasoning).strip()

    # Reassemble tool calls into the format parse_response expects
    assembled_tool_calls = None
    if tool_call_parts:
        assembled_tool_calls = []
        for idx in sorted(tool_call_parts):
            p = tool_call_parts[idx]
            assembled_tool_calls.append({
                "id": p["id"] or f"call_{idx}",
                "type": "function",
                "function": {"name": p["name"], "arguments": p["arguments"]},
            })

    last = chunks[-1] if chunks else None
    msg_dict: dict = {"role": role, "content": accumulated}
    if assembled_tool_calls:
        msg_dict["tool_calls"] = assembled_tool_calls
    resp = litellm.ModelResponse(
        id=getattr(last, "id", "0"),
        choices=[{"message": msg_dict, "finish_reason": finish_reason or "stop"}],
        usage=final_usage if final_usage is not None else getattr(last, "usage", None),
    )
    return resp


# ─── Main Call Function ────────────────────────────────────────────────────

async def call(
    model,
    messages: list[dict],
    tools: list[dict] | None,
    timeout: float,
    task: str,
    needs_thinking: bool,
    estimated_input_tokens: int = 0,
    estimated_output_tokens: int = 1000,
    response_format: dict | None = None,
    task_obj: dict | None = None,
    iteration_n: int = 0,
    call_category: str = "main_work",
) -> CallResult | CallError:
    """Execute an LLM call against a single model.

    This is HaLLederiz Kadir's main entry point. The dispatcher calls this
    once per candidate model.

    Args:
        model: ModelInfo object from router scoring
        messages: chat messages (already redacted/adapted by dispatcher)
        tools: tool definitions or None
        timeout: seconds (computed by dispatcher)
        task: task label for sampling profile and logging
        needs_thinking: whether to enable thinking for this call
        estimated_output_tokens: for max_tokens calculation
        response_format: optional ``{"type": "json_schema", ...}`` payload
            for token-level constrained decoding. When the model lacks
            json_schema support, gracefully degrades to ``json_object`` if
            json_mode is available, else dropped (no response_format sent).
            Caller is responsible for ensuring the schema is suitable for
            the step (single-shot final-answer flow, no tool iteration).
    """
    logger = _get_logger()
    is_thinking = model.thinking_model and needs_thinking
    is_local = model.is_local
    is_ollama = model.location == "ollama"

    # ── Sampling ──
    if is_thinking:
        sampling_params = None
    else:
        sampling_params = _get_sampling_params(
            task, sampling_overrides=getattr(model, "sampling_overrides", None))

    # ── Max tokens ──
    # See _resolve_max_tokens: local uncapped, cloud-thinking uses the
    # provider cap (reasoning tokens must not starve the artifact), cloud
    # non-thinking keeps the est*2 cost guard.
    _max_tokens = _resolve_max_tokens(
        is_local=is_local,
        is_thinking=is_thinking,
        model_max_tokens=model.max_tokens,
        estimated_output_tokens=estimated_output_tokens,
    )

    # ── Per-request reasoning override ──
    # If a thinking-capable model is loaded with --reasoning on but this
    # call wants thinking OFF (OVERHEAD / grader / classifier), llama-server
    # would otherwise burn thousands of invisible reasoning tokens before
    # emitting content. Sending reasoning_budget=0 + chat_template_kwargs
    # tells the server to skip thinking for this request only — no swap.
    _suppress_reasoning = (
        is_local and model.thinking_model and not is_thinking
    )

    # ── HTTP timeout ──
    http_timeout = _http_timeout(timeout)

    # ── Build completion kwargs ──
    completion_kwargs = dict(
        model=model.litellm_name, messages=messages,
        timeout=http_timeout,
    )
    if _max_tokens is not None:
        completion_kwargs["max_tokens"] = _max_tokens

    if _suppress_reasoning:
        # llama.cpp v8668+: reasoning_budget caps thinking tokens. 0 disables.
        # chat_template_kwargs is a legacy hint — deprecated but harmless,
        # kept for Ollama-served GGUFs that still honor it.
        extra = dict(completion_kwargs.get("extra_body") or {})
        extra["reasoning_budget"] = 0
        extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        completion_kwargs["extra_body"] = extra

    if sampling_params:
        for k, v in sampling_params.items():
            completion_kwargs[k] = v
    elif model.thinking_model and not is_thinking:
        completion_kwargs["temperature"] = 0.3

    if model.api_base:
        completion_kwargs["api_base"] = model.api_base
    # Disable both litellm's `num_retries` AND the underlying SDK's
    # `max_retries` (openai client default is 2). Our retry.py owns
    # retry policy with retry-after awareness, KDV pre_call, canary
    # gate, and record_attempt bookkeeping. Internal SDK retry bypasses
    # all of that — production triage 2026-05-03: cerebras free tier is
    # rpm=1, openai client retried 429 internally with idempotency_key
    # within ~270ms, both HTTPs landed before our canary gate could see
    # the second attempt, the second eats a real provider 429 that KDV
    # never had a chance to suppress.
    completion_kwargs["num_retries"] = 0
    completion_kwargs["max_retries"] = 0
    if is_local and not is_ollama:
        completion_kwargs["api_key"] = "sk-no-key"
    elif not is_local:
        # Explicit per-provider key injection. Without this, litellm walks
        # its own env-var fallback chain (e.g. GOOGLE_API_KEY before
        # GEMINI_API_KEY for the gemini provider) and may pick up an OS
        # env var tied to a different Google Cloud project where the
        # Generative Language API isn't enabled — observed in production
        # as 403 PERMISSION_DENIED on project 1014325976735 even when the
        # .env key targeted a working project. Explicit api_key argument
        # overrides litellm's fallback chain entirely.
        import os as _os
        _provider_key_envs = {
            "gemini":     "GEMINI_API_KEY",
            "groq":       "GROQ_API_KEY",
            "anthropic":  "ANTHROPIC_API_KEY",
            "openai":     "OPENAI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "cerebras":   "CEREBRAS_API_KEY",
            "sambanova":  "SAMBANOVA_API_KEY",
        }
        _env_name = _provider_key_envs.get(model.provider)
        if _env_name:
            _key = _os.getenv(_env_name)
            if _key:
                completion_kwargs["api_key"] = _key
        # Explicit provider forces litellm to use the named backend
        # regardless of which Google env vars happen to be set in the
        # process. Pre-this fix: GOOGLE_API_KEY (set by an unrelated
        # Google tool in the user's shell) was triggering litellm to
        # auto-route gemini/<model> ids to vertex_ai_beta backend
        # instead of the direct Generative Language API. Vertex_ai_beta
        # then 4xx'd with rate-limit shape errors against a project
        # we don't even own. Production triage 2026-05-01: every
        # gemini call returned `vertex_ai_betaException`.
        # custom_llm_provider matches the litellm route prefix; for our
        # ids `gemini/gemini-2.5-flash` it should be "gemini".
        if model.provider in ("gemini", "groq", "anthropic", "openai",
                              "openrouter", "cerebras", "sambanova"):
            completion_kwargs["custom_llm_provider"] = model.provider

    # ── Tools ──
    use_tools = None
    if tools and model.supports_function_calling:
        use_tools = tools
        completion_kwargs["tools"] = tools
        completion_kwargs["tool_choice"] = "auto"
    elif tools and not model.supports_function_calling and model.supports_json_mode:
        completion_kwargs["response_format"] = {"type": "json_object"}

    # ── Response format (constrained decoding) ──
    # Caller-provided response_format wins over the auto-set json_object
    # branch above. Strict json_schema requires the per-model capability
    # flag; otherwise gracefully degrade to json_object when available.
    # Tools + json_schema are mutually exclusive — the response_format
    # forces a single non-tool emission, conflicting with tool_choice.
    if response_format:
        if use_tools is not None:
            logger.debug(
                f"response_format ignored on tool-call path (model={model.name})"
            )
        elif (
            response_format.get("type") == "json_schema"
            and getattr(model, "supports_json_schema", False)
        ):
            # Gemini's schema validator rejects type-unions that include
            # "array"/"object" without an accompanying items/properties
            # field. Our _LEAF_VALUE_SCHEMA emits exactly such a union
            # for legacy item_fields entries (translates to
            # `any_of[3].items: missing field` on Gemini's side) and big
            # schemas trip the "too many states" state-cap before
            # validation. Sanitize the schema for Gemini specifically;
            # other providers accept the full union as-is.
            if model.provider == "gemini":
                response_format = _gemini_sanitize_response_format(
                    response_format
                )
            completion_kwargs["response_format"] = response_format
        elif model.supports_json_mode:
            # Capability gap — drop schema, keep json_object so the model
            # at least emits valid JSON. Validation hook still runs.
            completion_kwargs["response_format"] = {"type": "json_object"}
        # Else: leave whatever was set above (tools branch) or unset.

    # ── Rate limiting (cloud only) ──
    # tpm_reservation tracks the provisional TPM reservation made at
    # admission so the failure path can release it and the success path
    # can correct it to the actual usage. 0 for local calls.
    tpm_reservation: int = 0
    # cloud_inflight tracks the RPM reservation handle for this call. Held
    # from admission grant through response (or failure). Released in the
    # finally block around execute_with_retry below.
    cloud_inflight = None
    if not is_local:
        # KDV TPM gate sees this estimate. Old code: estimated_output_tokens
        # * 3 — a rough total = output * 3 multiplier. Wildly over-estimates
        # for small-TPM tier models: groq's gpt-oss-120b free tier has
        # tpm_limit=8000; a coder task with estimated_output_tokens=10000
        # produced estimate=30000 → tpm_headroom (8000) < 30000 → KDV
        # refused EVERY call as "Rate limited" without ever hitting the
        # provider. Production triage 2026-04-30: groq picks all rate_limited
        # despite zero actual quota burn.
        #
        # Real estimate: estimated_input + estimated_output (plus a small
        # safety margin for tokenizer overhead). When dispatcher doesn't
        # plumb input (legacy callers), fall back to the conservative 3x
        # multiplier.
        if estimated_input_tokens > 0:
            estimated_tokens = (
                estimated_input_tokens + estimated_output_tokens + 256
            )
        else:
            estimated_tokens = estimated_output_tokens * 3
        allowed, wait_secs, daily_exhausted, why, binding_provider = _kdv_pre_call(
            model.litellm_name, model.provider, estimated_tokens)
        if daily_exhausted:
            # retryable=True so dispatcher records this model in failures
            # and reselects. Selector excludes daily-exhausted model two
            # ways: (1) via failures list, (2) via S1 since matrix.rpd
            # is already 0 (pre_call wouldn't have flagged daily_exhausted
            # otherwise). Without retryable=True a single daily-out model
            # killed the whole task — production triage 2026-05-01:
            # "All models failed: Daily limit exhausted for gemini/X"
            # short-circuited before any other candidate was tried.
            try:
                from kara_kutu import record_admission_violation
                _t_id_forensic = task_obj.get("id") if isinstance(task_obj, dict) else None
                _t_agent_forensic = task_obj.get("agent_type") if isinstance(task_obj, dict) else None
                await record_admission_violation(
                    site="daily_exhausted_at_call",
                    phase=call_category,
                    task_id=_t_id_forensic,
                    call_category=call_category,
                    agent_type=_t_agent_forensic or "",
                    model=model.name,
                    provider=model.provider,
                    reason="daily_exhausted",
                    error_category="daily_exhausted",
                    error_message=f"Daily limit exhausted for {model.name}",
                )
            except Exception:
                pass
            return CallError(category="daily_exhausted",
                           message=f"Daily limit exhausted for {model.name}",
                           retryable=True)
        if not allowed:
            # Diagnostic: WHY (which axis is binding) and HOW LONG until
            # recovery. Pool pressure consumers can read pick_log to see
            # if a model keeps getting blocked on rpm vs tpm vs provider-
            # aggregate vs daily.
            scope = "provider" if binding_provider else "model"
            _get_logger().info(
                "kdv refusal | model=%s reason=%s scope=%s wait=%.1fs",
                model.name, why or "rate_limit", scope, wait_secs,
            )
            # Forensics: Beckman admitted, KDV rejected. The pressure model
            # didn't predict this. Capture full context for offline tuning
            # rather than reactively tightening admission knobs.
            try:
                from kara_kutu import record_admission_violation
                _t_id_forensic = task_obj.get("id") if isinstance(task_obj, dict) else None
                _t_agent_forensic = task_obj.get("agent_type") if isinstance(task_obj, dict) else None
                await record_admission_violation(
                    site="kdv_pre_call_refusal",
                    phase=call_category,
                    task_id=_t_id_forensic,
                    call_category=call_category,
                    agent_type=_t_agent_forensic or "",
                    model=model.name,
                    provider=model.provider,
                    reason=why or "rate_limit",
                    wait_seconds=wait_secs,
                    scope=scope,
                    error_category="rate_limited",
                )
            except Exception:
                pass
            # Bounded wait: orchestrator's no-progress watchdog kills tasks
            # at 300s. Daily-quota reset can be 86400s; even minute-window
            # waits stack up. Cap inline sleep at 90s — anything longer
            # returns retryable so dispatcher reselects another model.
            # Production triage 2026-05-01: task #7353 wedged 300s on a
            # KDV refusal sleep, watchdog killed it.
            MAX_INLINE_SLEEP = 90.0
            if 0 < wait_secs <= MAX_INLINE_SLEEP:
                await asyncio.sleep(wait_secs)
            else:
                return CallError(
                    category="rate_limited",
                    message=(
                        f"Rate limited for {model.name} "
                        f"(reason={why or 'rate_limit'}, scope={scope}, "
                        f"wait={wait_secs:.1f}s)"
                    ),
                    retryable=True,
                )
        # Reserve the slot atomically with the admission decision: every
        # outgoing LiteLLM POST below now bumps RPM regardless of outcome,
        # AND reserves estimated_tokens against TPM so a concurrent
        # admission on the same model sees the reservation and refuses if
        # the per-minute budget is tight (closes G6 TPM-leg of the
        # check-and-reserve race). post_call corrects on success;
        # _kdv_release_reservation rolls it back on failure.
        tpm_reservation = estimated_tokens
        _kdv_record_attempt(
            model.litellm_name, model.provider,
            estimated_tokens=tpm_reservation,
        )
        # Cloud RPM reservation: register the in-flight handle so pressure
        # signals see this call as currently-dispatched while waiting on
        # the response. Without this, concurrent fan-out from beckman can
        # admit N calls in <100ms before any response (and its rate-limit
        # headers) lands; selector ranks each on stale `remaining` and the
        # whole burst eats guaranteed 429s. With in_flight populated on
        # the rpm cell, S1 effective_remaining = limit - in_flight - sliding
        # damps further admissions naturally. end_call in the finally block
        # below clears the handle on every exit path.
        cloud_inflight = _kdv_begin_call(model.provider, model.litellm_name)

    # ── Local model manager reference (for health checks, speed tracking) ──
    local_manager = None
    if is_local and not is_ollama:
        local_manager = _get_dallama()

    # ── Streaming decision ──
    # Always stream local models — including tool calls.  Non-streaming +
    # thinking model + tools caused llama-server to silently drop requests
    # (2026-04-15 incident: 190s "all slots idle" while request sat
    # unprocessed).  The accumulator reassembles tool_call deltas.
    #
    # Cloud calls also stream (added 2026-05-01 in response to user feedback
    # "partial responses or streaming chunks not returned from cloud
    # dispatches?"). Benefits:
    # - partial_content_ref captures bytes that landed before any failure,
    #   so a 429/timeout mid-call returns CallError(partial_content=...)
    #   and the dispatcher can salvage the work via the existing partial-
    #   recovery path that local already uses
    # - stream-inactivity watchdog (20s) catches hung cloud calls long
    #   before the 600s wall-clock timeout
    # - per-chunk heartbeat throttled to 5s keeps the 300s no-progress
    #   watchdog satisfied during slow generation (the new keepalive in
    #   src/core/heartbeat.py is a backstop; per-chunk is finer-grained)
    # - degenerate-output detection (dogru_mu_samet) fires mid-stream so
    #   we abort wasted generation before the full payload lands
    # Ollama stays non-streaming — its OpenAI-compat layer historically
    # mishandled tool_calls in stream mode, untouched here.
    use_stream = not is_ollama

    # ── Execute with retry ──
    max_retries = 2 if is_local else 3
    partial_content_ref = [""]
    # Generation-speed data of the attempt that finally succeeded; reset
    # at the start of every attempt so a failed try can't leak into it.
    speed_ref: dict = {}
    call_start = time.time()

    async def _health_check_fn():
        if local_manager:
            return await local_manager._health_check()
        return True

    def _swap_check_fn():
        if local_manager:
            return local_manager.swap_started_at > 0
        return False

    async def _do_call():
        speed_ref.clear()
        if use_stream:
            return await _stream_with_accumulator(
                completion_kwargs, partial_content_ref, speed_ref,
            )
        else:
            resp = await litellm.acompletion(**completion_kwargs)
            _t = extract_llama_timings(resp)
            if _t is not None:
                speed_ref["timings"] = _t
            return resp

    # Mark this call in-flight so DaLLaMa's idle-unload watchdog does not
    # yank the model out from under a long-running inference. Without this,
    # calls exceeding idle_timeout_seconds got cancelled mid-generation
    # (observed 2026-04-22: 97s writer call on Qwen3.5-35B unloaded at
    # 90s, connection_error returned to dispatcher).
    inflight_gen = None
    if local_manager is not None:
        try:
            inflight_gen = local_manager.begin_inference()
        except Exception:
            inflight_gen = None
    try:
        raw_result = await execute_with_retry(
            call_fn=_do_call, max_retries=max_retries, timeout=timeout,
            is_local=is_local, model_name=model.name,
            health_check=_health_check_fn if local_manager else None,
            is_swap_in_progress=_swap_check_fn if local_manager else None,
            partial_content_ref=partial_content_ref,
        )
    finally:
        if inflight_gen is not None and local_manager is not None:
            try:
                local_manager.end_inference(inflight_gen)
            except Exception:
                pass
        # Release cloud RPM reservation regardless of outcome. The handle
        # token de-duplication makes this idempotent if any caller above
        # also fired end_call on a partial-result path.
        _kdv_end_call(cloud_inflight)

    # ── Handle retry failure ──
    if isinstance(raw_result, CallError):
        if not is_local:
            # Roll back the TPM reservation made at admission — a failed
            # call typically produced no completion tokens, so leaving the
            # reservation in place would over-throttle subsequent calls
            # for the next 60 seconds.
            if tpm_reservation > 0:
                _kdv_release_reservation(
                    model.litellm_name, model.provider, tpm_reservation,
                )
            # The request slot itself stays consumed (RPM is one-way, matches
            # what the provider counted). If the provider returned
            # x-ratelimit-* headers, feed them through update_from_headers
            # so KDV's _header_*_remaining + reset clocks track reality.
            # Header-only: do NOT call record_attempt again (would
            # double-bump RPM for one logical attempt).
            if raw_result.headers:
                try:
                    from src.core.router import get_kdv
                    from kuleden_donen_var.header_parser import parse_rate_limit_headers
                    snap = parse_rate_limit_headers(model.provider, raw_result.headers)
                    if snap is not None:
                        get_kdv()._rate_limiter.update_from_headers(
                            model.litellm_name, model.provider, snap,
                        )
                except Exception:
                    pass
            # Some providers (Gemini) carry rate-limit info ONLY in the
            # 429 body — not in headers. Parse the error message and
            # write through to the matrix so S1 depletion fires negative
            # on the next selection (otherwise selector keeps re-trying
            # the same tier-locked model on every new task).
            #
            # Synthetic backoff: when a 429 fires with NEITHER headers
            # NOR a parseable body retry-hint, treat it as "this minute
            # is over for this model" — set _header_rpm_remaining=0 +
            # reset_at=now+60s. Pool pressure's S1 then sees the cell
            # as depleted with a 60s recovery window and selector
            # excludes for that duration. User feedback 2026-05-01:
            # "429 should also be recognized, even if no headers, no
            # point trying it again in same minute".
            if raw_result.category == "rate_limited":
                applied_real_data = False
                try:
                    from src.core.router import get_kdv
                    from kuleden_donen_var.header_parser import parse_429_body
                    body_snap = parse_429_body(
                        model.provider, raw_result.message or "",
                    )
                    if body_snap is not None:
                        get_kdv()._rate_limiter.update_from_headers(
                            model.litellm_name, model.provider, body_snap,
                        )
                        applied_real_data = True
                except Exception:
                    pass
                # Apply 60s synthetic backoff if neither header parser
                # nor body parser landed a real signal. Captures every
                # provider 429 path that doesn't expose headers (e.g.
                # Groq's "Request too large" RateLimitError without
                # x-ratelimit-* in the response).
                if (not applied_real_data and not raw_result.headers):
                    try:
                        from src.core.router import get_kdv
                        from kuleden_donen_var.header_parser import RateLimitSnapshot
                        import time as _t
                        synthetic = RateLimitSnapshot(
                            rpm_remaining=0,
                            rpm_reset_at=_t.time() + 60.0,
                        )
                        get_kdv()._rate_limiter.update_from_headers(
                            model.litellm_name, model.provider, synthetic,
                        )
                        _get_logger().info(
                            "synthetic 60s backoff applied | model=%s "
                            "(429 with no headers/body — assume RPM saturated)",
                            model.name,
                        )
                    except Exception:
                        pass
            # 404 NOT_FOUND: provider retired the model id (Gemini does
            # this with *-preview-MM-DD slugs) or static yaml registered
            # a stale id. mark_dead so selector excludes from candidate
            # pool until rediscovery / TTL expiry.
            #
            # 2026-05-02 transient-vs-permanent refinement: openrouter
            # free-tier returns 404 with body "No endpoints found that
            # support your prompt" when no upstream provider is available
            # right now (rotation, transient outage, account-level cap).
            # Model is fully valid in /v1/models catalog. mark_dead'ing
            # these burned all 33 free-tier ids on first call. Identify
            # by body text and SKIP the mark_dead — let the new rolling
            # success-rate pressure signal (CloudModelState.recent_
            # success_rate fed via KDV.recent_success_rate) downrank
            # them naturally instead. KDV's record_failure already
            # appended a False outcome, so reliability tracking captures
            # the failure.
            if raw_result.category == "model_not_found":
                # Cause/TTL decided by classify_404_cause: genuine no-upstream
                # routing 404s are transient (5min auto-revive); capability
                # 404s ("no endpoints found that support tool use") and retired
                # ids are permanent (24h) — a transient TTL on a capability
                # mismatch just revives the model to be re-picked and 404 again
                # (overnight 2026-06-21: assistant 1.0c looped ~4h on this).
                from hallederiz_kadir.retry import classify_404_cause
                _cause = classify_404_cause(raw_result.message or "")
                try:
                    from src.models.model_registry import get_registry
                    # *_async: the store write blocks on the SQLite write
                    # lock — never on the event loop (registry_store contract).
                    await get_registry().mark_dead_async(
                        model.litellm_name, cause=_cause,
                    )
                except Exception:
                    pass
                if _cause == "404_transient":
                    _get_logger().warning(
                        "404 transient (routing/rotation) on %s — "
                        "marked dead with 5min TTL: %s",
                        model.litellm_name,
                        (raw_result.message or "")[:200],
                    )
                else:
                    _get_logger().warning(
                        "404 permanent (capability/retired) on %s — "
                        "marked dead with 24h TTL: %s",
                        model.litellm_name,
                        (raw_result.message or "")[:200],
                    )
            # auth_failure: per-call evidence is too noisy for provider-
            # wide kill action (federated routing, sub-vendor outages,
            # transient credit walls, gated-model 403s, body-parse
            # heuristics, LiteLLM exception normalization). Pre-2026-05-04
            # this path called mark_provider_dead with no TTL → a single
            # false-positive (one openrouter sub-vendor returning a
            # transient credit error) took 33 models offline until
            # manual /revive. Provider-wide auth state is now owned
            # exclusively by the boot discovery probe in
            # fatih_hoca/__init__.py, which hits /v1/models directly
            # (clean auth signal, no per-model gating, no sub-vendor
            # variance). Runtime stays per-model with adaptive TTL —
            # see CAUSE_POLICY['auth']: 15min base, escalates 2x per
            # remark within 4h window, capped at 4h.
            #
            # 2026-05-02 quota-misclassification guard kept verbatim:
            # Gemini's free-tier RESOURCE_EXHAUSTED comes back as
            # litellm.BadRequestError (status_code 400) with body text
            # mentioning "billing" / "plan" — classify_error's text
            # fallback hits the "billing" branch before the "429"/
            # "resource_exhausted" branch in some payload shapes, so
            # category lands on auth_failure for what is really a
            # transient daily quota. Skip the auth mark when the body
            # looks quota-shaped — KDV's rate-limit / daily-exhausted
            # tracker already handles the cooldown via the
            # _kdv_record_failure call below.
            if raw_result.category == "auth_failure":
                msg_lc = (raw_result.message or "").lower()
                _quota_markers = (
                    "resource_exhausted", "quota exceeded", "quota_exceeded",
                    "exceeded your current quota", "rate limit",
                    "tokens per minute", "tokens per day",
                    "requests per minute", "requests per day",
                    "code\": 429", "code: 429", "code\":429",
                    "ratelimitexceeded",
                )
                is_quota_shaped = any(m in msg_lc for m in _quota_markers)
                if is_quota_shaped:
                    _get_logger().warning(
                        "auth_failure on %s LOOKS LIKE QUOTA — skipping "
                        "auth mark, treating as transient: %s",
                        model.litellm_name, raw_result.message[:200],
                    )
                else:
                    try:
                        from src.models.model_registry import get_registry
                        await get_registry().mark_dead_async(
                            model.litellm_name, cause="auth", actor="caller",
                        )
                        _get_logger().warning(
                            "auth_failure on %s — model marked dead with "
                            "adaptive TTL (provider state untouched): %s",
                            model.litellm_name, raw_result.message[:200],
                        )
                    except Exception:
                        pass
            _kdv_record_failure(
                model.litellm_name, model.provider, raw_result.category,
                error_message=raw_result.message or "",
            )
        return raw_result

    # ── Parse response ──
    call_latency = time.time() - call_start
    parsed = parse_response(raw_result, model_name=model.name,
                           is_local=is_local, is_thinking=is_thinking)

    # ── Cloud: record usage via KDV ──
    if not is_local and raw_result.usage:
        total_tokens = ((raw_result.usage.prompt_tokens or 0)
                       + (raw_result.usage.completion_tokens or 0))
        hidden = getattr(raw_result, "_hidden_params", None)
        headers = {}
        if hidden:
            headers = dict(hidden.get("additional_headers") or hidden.get("headers") or {})
        # Pass tpm_reservation so post_call records (actual - reserved)
        # delta — converges the running TPM to real usage without
        # double-counting the provisional reservation made at admission.
        _kdv_post_call(
            model.litellm_name, model.provider,
            headers=headers, token_count=total_tokens,
            reserved_tokens=tpm_reservation,
        )
    elif not is_local and tpm_reservation > 0:
        # Edge case: LiteLLM returned a result but with no usage object
        # (some streaming paths, some providers). post_call never fired so
        # the TPM reservation is hanging. Release it — without this, every
        # such call leaves a 60s ghost reservation against the model bucket.
        _kdv_release_reservation(
            model.litellm_name, model.provider, tpm_reservation,
        )

    # ── Local: update measured speed ──
    # Generation-only: llama.cpp's decode rate, else the streamed decode
    # window of the successful attempt. Never call_latency — that spans
    # retries, backoff and prompt prefill, and short-output calls read far
    # below the registry's demotion floor (see hallederiz_kadir.speed).
    if is_local and raw_result.usage:
        output_tokens = raw_result.usage.completion_tokens or 0
        tok_per_sec = generation_tps(
            output_tokens,
            timings=speed_ref.get("timings"),
            decode_seconds=speed_ref.get("decode_seconds"),
        )
        if tok_per_sec is not None:
            logger.info("llm performance", model_name=model.name,
                       output_tokens=output_tokens, latency=f"{call_latency:.1f}s",
                       speed=f"{tok_per_sec:.1f} tok/s")
            _update_measured_speed(model.name, tok_per_sec)
            if local_manager and local_manager.runtime_state:
                try:
                    local_manager.runtime_state.measured_tps = tok_per_sec
                except Exception:
                    pass

    # ── Quality check ──
    content = parsed["content"]
    quality_ok, quality_reason = _check_quality(content)
    if not quality_ok:
        logger.warning("quality check failed", model_name=model.name, reason=quality_reason)
        return CallError(category="quality_failure",
                        message=f"Quality check failed: {quality_reason}",
                        retryable=True, partial_content=content)

    # ── Metrics ──
    total_tokens = (parsed["usage"].get("prompt_tokens", 0)
                   + parsed["usage"].get("completion_tokens", 0))
    _record_metrics(model.name, parsed["cost"], call_latency * 1000, total_tokens)

    # Per-call token telemetry (feeds B-table rollup + calibration).
    # task_obj is the agent/workflow Task dict — when present, populates
    # the (agent_type, workflow_step_id, workflow_phase) keys the rollup
    # filters on. Standalone callers (shopping pipeline, ad-hoc) leave
    # task_obj=None; those rows survive in model_call_tokens but the
    # rollup ignores them.
    try:
        _t_ctx = (task_obj.get("context") if isinstance(task_obj, dict) else None) or {}
        if isinstance(_t_ctx, str):
            try:
                import json as _json
                _t_ctx = _json.loads(_t_ctx) or {}
            except Exception:
                _t_ctx = {}
        _t_id = task_obj.get("id") if isinstance(task_obj, dict) else None
        _t_agent = task_obj.get("agent_type") if isinstance(task_obj, dict) else None
        _t_step = _t_ctx.get("workflow_step_id") if isinstance(_t_ctx, dict) else None
        _t_phase = _t_ctx.get("workflow_phase") if isinstance(_t_ctx, dict) else None

        from dabidabi import record_call_tokens, record_call_cost
        await record_call_tokens(
            task_id=_t_id,
            agent_type=_t_agent,
            workflow_step_id=_t_step,
            workflow_phase=_t_phase,
            call_category=call_category,
            model=model.name,
            provider=model.provider,
            is_streaming=use_stream,
            # With include_usage=True wired into the streaming accumulator,
            # streamed responses now carry usage on the final ModelResponse
            # the same way non-streaming does. Read unconditionally — the
            # accumulator falls back to 0 internally when no provider chunk
            # exposed usage (Ollama path, or older OpenRouter routing).
            prompt_tokens=(raw_result.usage.prompt_tokens or 0) if getattr(raw_result, "usage", None) else 0,
            completion_tokens=(raw_result.usage.completion_tokens or 0) if getattr(raw_result, "usage", None) else 0,
            # Reasoning tokens may live at usage.reasoning_tokens (older
            # litellm field) OR usage.completion_tokens_details.reasoning_tokens
            # (OpenAI spec; populated by groq, cerebras, deepseek, gemini
            # thinking variants). Check both — first hit wins, defaults to 0.
            reasoning_tokens=_extract_reasoning_tokens(raw_result),
            total_tokens=total_tokens,
            duration_ms=int(call_latency * 1000),
            iteration_n=int(iteration_n or 0),
            success=True,
        )
        # Z10 T2A: stamp the just-written row with its USD cost AND
        # increment the matching mission's cost_budgets aggregate.
        try:
            await record_call_cost(
                task_id=_t_id,
                cost_usd=float(parsed.get("cost", 0.0) or 0.0),
            )
        except Exception:
            pass
    except Exception:
        pass  # telemetry best-effort

    # ── Audit ──
    try:
        await _record_audit(task, model.litellm_name, task, parsed["cost"], call_latency)
    except Exception:
        pass

    return CallResult(
        content=content, tool_calls=parsed["tool_calls"], thinking=parsed["thinking"],
        usage=parsed["usage"], cost=parsed["cost"], latency=call_latency,
        model=model.litellm_name, model_name=model.name,
        is_local=is_local, provider=model.provider if not is_local else "local", task=task,
        finish_reason=parsed.get("finish_reason"),
    )
