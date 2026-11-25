"""conftest for hallederiz_kadir tests.

Stubs DB telemetry: record_call_tokens / audit in caller.py would otherwise
open the shared aiosqlite connection against an uninitialised test DB. (The
session-end close that releases its non-daemon worker thread lives in the
repo-root conftest.py for every suite.)
"""
from unittest.mock import AsyncMock, patch
import pytest


@pytest.fixture(autouse=True)
def _no_db_telemetry():
    """Stub out DB telemetry to prevent aiosqlite threads from blocking exit."""
    from unittest.mock import MagicMock
    with patch("dabidabi.record_call_tokens", new=AsyncMock()), \
         patch("dabidabi.audit_log", new=AsyncMock(), create=True), \
         patch("kara_kutu.audit.audit", new=AsyncMock(), create=True), \
         patch("hallederiz_kadir.caller._record_metrics", new=MagicMock()):
        # (patch the package's own metrics seam, not the host app's module, so
        # the suite also runs where the KutAI app is not installed)
        yield
