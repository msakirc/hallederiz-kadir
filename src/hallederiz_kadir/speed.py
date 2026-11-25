"""Generation-only throughput measurement for local models.

The registry demotes a local model whose tok/s EMA falls below a floor, so
the number fed to it must be the decode rate, not "tokens / whole call".
Wall-clock over the retry loop counts retries, backoff and prompt prefill;
a 10-token grader verdict after a 9k-token prompt reads ~0.3 tok/s on a
model that decodes at 40.

Sources, best first:
  1. llama.cpp ``timings.predicted_per_second`` (server-side decode rate).
  2. The streamed decode window: first generated token -> last chunk.
Anything else (non-streamed call without timings) is not a reliable
measure and yields ``None`` — the caller then skips the update.
"""
from __future__ import annotations

from typing import Any

# Below this many output tokens the measure is noise (a verdict, a label).
MIN_SPEED_SAMPLE_TOKENS = 32


def extract_llama_timings(obj: Any) -> dict | None:
    """Return llama.cpp's ``timings`` dict from a response/chunk, if any."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        t = obj.get("timings")
    else:
        # Read the instance dict / pydantic extras only, so MagicMock's
        # auto-created attributes are never mistaken for real timings.
        t = None
        d = getattr(obj, "__dict__", None)
        if isinstance(d, dict):
            t = d.get("timings")
        if t is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, dict):
                t = extra.get("timings")
    return t if isinstance(t, dict) else None


def generation_tps(
    output_tokens: int,
    *,
    timings: dict | None = None,
    decode_seconds: float | None = None,
) -> float | None:
    """Decode-only tokens/sec, or ``None`` when there is no reliable measure."""
    if not output_tokens or output_tokens < MIN_SPEED_SAMPLE_TOKENS:
        return None
    if timings:
        try:
            pps = float(timings.get("predicted_per_second") or 0.0)
        except (TypeError, ValueError):
            pps = 0.0
        if pps > 0:
            return pps
    if decode_seconds and decode_seconds > 0:
        # The first token arrives at the start of the window (end of
        # prefill); the remaining N-1 were decoded inside it.
        return (output_tokens - 1) / decode_seconds
    return None
