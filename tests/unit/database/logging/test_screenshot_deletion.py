"""A deleted GUI trace's screenshot leaves S3 once the deletion commits, not before."""

import asyncio

import pytest
from sqlmodel import Session

from database.logging.models import AgentTrace
from s3.utils import S3DeleteError
from settings import S3_BUCKET
from tests.unit.shared.mock_s3 import MockS3Client


def _stored(key: str) -> bool:
    try:
        _ = asyncio.run(MockS3Client.download_bytes(key))
    except KeyError:
        return False
    return True


@pytest.fixture
def bulk_deletes(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The keys of each bulk delete, sorted."""
    calls: list[list[str]] = []
    delete = MockS3Client.bulk_delete_objects

    async def record(keys: list[str], bucket: str = S3_BUCKET) -> None:
        calls.append(sorted(keys))
        await delete(keys, bucket)

    monkeypatch.setattr(MockS3Client, "bulk_delete_objects", staticmethod(record))
    return calls


@pytest.fixture
def screenshots(mock_agent_trace: AgentTrace, make_gui_trace) -> list[str]:  # pyright: ignore[reportMissingParameterType]
    """The sorted screenshot keys of three GUI steps of ``mock_agent_trace``."""
    keys = [
        asyncio.run(MockS3Client.upload_bytes(b"jpeg", "image/jpeg")) for _ in range(3)
    ]
    for key in keys:
        _ = make_gui_trace(agent_trace=mock_agent_trace, screenshot_key=key)
    return sorted(keys)


def test_a_committed_delete_removes_every_screenshot_in_one_bulk_delete(
    session: Session,
    mock_agent_trace: AgentTrace,
    screenshots: list[str],
    bulk_deletes: list[list[str]],
):
    session.delete(mock_agent_trace)
    session.flush()
    assert bulk_deletes == []

    session.commit()

    assert bulk_deletes == [screenshots]
    assert not any(_stored(key) for key in screenshots)


def test_a_rolled_back_delete_keeps_the_screenshots(
    session: Session,
    mock_agent_trace: AgentTrace,
    screenshots: list[str],
    bulk_deletes: list[list[str]],
):
    session.delete(mock_agent_trace)
    session.flush()
    session.rollback()
    session.commit()  # A later commit doesn't delete them either.

    assert bulk_deletes == []
    assert all(_stored(key) for key in screenshots)


@pytest.mark.parametrize(
    ("failure", "logged"),
    [
        (S3DeleteError(["kept"]), ["kept"]),
        (ConnectionError("S3 is down"), None),
    ],
    ids=["s3_kept_some", "request_failed"],
)
def test_a_failed_delete_after_the_commit_keeps_the_deletion_and_logs_the_keys_left(
    session: Session,
    mock_agent_trace: AgentTrace,
    screenshots: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: Exception,
    logged: list[str] | None,
):
    async def fail(keys: list[str], bucket: str = S3_BUCKET) -> None:
        del keys, bucket
        raise failure

    monkeypatch.setattr(MockS3Client, "bulk_delete_objects", staticmethod(fail))
    trace_id = mock_agent_trace.id

    session.delete(mock_agent_trace)
    session.commit()

    assert session.get(AgentTrace, trace_id) is None
    [event] = [
        record
        for record in caplog.records
        if vars(record).get("otel.event.name") == "gui.screenshot_delete_failed"
    ]
    assert vars(event)["gui.screenshot.keys"] == (logged or screenshots)
    assert vars(event)["error.type"] == type(failure).__name__
