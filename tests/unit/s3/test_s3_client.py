"""The S3 client: one client per app, reused by every call, and concurrent bulk downloads."""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import database.logging.models as logging_models
from database.logging.models import GUITrace
from main import app
from s3 import utils as s3_utils
from s3.utils import S3Client, S3DeleteError
from settings import S3_MAX_CONCURRENT_DOWNLOADS


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def read(self) -> bytes:
        return self._data


class _FakeS3:
    """The S3 API the client calls, in memory, with a delay to make downloads overlap."""

    def __init__(self, delay: float = 0.0) -> None:
        self.objects: dict[str, bytes] = {}
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0
        self.delete_requests: list[list[str]] = []
        self.undeletable: set[str] = set()
        self.gate: asyncio.Event | None = None

    async def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        del Bucket
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            return {"Body": _FakeBody(self.objects[Key])}
        finally:
            self.in_flight -= 1

    async def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str):
        del Bucket, ContentType
        self.objects[Key] = Body

    async def delete_objects(
        self, Bucket: str, Delete: dict[str, Any]
    ) -> dict[str, list[dict[str, str]]]:
        """Deletes what it can; S3 reports the rest per key instead of raising."""
        del Bucket
        if self.gate is not None:
            _ = await self.gate.wait()
        keys = [item["Key"] for item in Delete["Objects"]]
        self.delete_requests.append(keys)
        for key in set(keys) - self.undeletable:
            _ = self.objects.pop(key, None)
        failed = [key for key in keys if key in self.undeletable]
        return {"Errors": [{"Key": key, "Code": "AccessDenied"} for key in failed]}


class _FakeSession:
    """Stands in for `aioboto3.Session`, counting sessions and the clients they open."""

    sessions = 0
    clients_opened = 0
    clients_closed = 0
    s3 = _FakeS3()

    def __init__(self) -> None:
        type(self).sessions += 1

    @asynccontextmanager
    async def client(self, *_args: object, **_kwargs: object) -> AsyncIterator[_FakeS3]:
        type(self).clients_opened += 1
        try:
            yield type(self).s3
        finally:
            type(self).clients_closed += 1


@pytest.fixture
def fake_s3(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeS3]:
    _FakeSession.sessions = _FakeSession.clients_opened = (
        _FakeSession.clients_closed
    ) = 0
    _FakeSession.s3 = _FakeS3()
    monkeypatch.setattr(s3_utils.aioboto3, "Session", _FakeSession)
    monkeypatch.setattr(s3_utils, "_clients", s3_utils._Clients())  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(s3_utils, "_sessions", threading.local())
    yield _FakeSession.s3


@pytest.mark.asyncio
async def test_an_open_client_is_created_once_and_reused_by_every_call(
    fake_s3: _FakeS3,
):
    await S3Client.open()
    key = await S3Client.upload_bytes(b"one", "image/jpeg")
    _ = await S3Client.download_bytes(key)
    _ = await S3Client.download_bytes(key)
    _ = await S3Client.bulk_download_bytes([key, key])
    assert (_FakeSession.sessions, _FakeSession.clients_opened) == (1, 1)
    assert _FakeSession.clients_closed == 0

    await S3Client.close()

    assert _FakeSession.clients_closed == 1
    assert fake_s3.objects == {key: b"one"}


@pytest.mark.asyncio
async def test_without_an_open_client_each_call_closes_its_own_from_one_session(
    fake_s3: _FakeS3,
):
    fake_s3.objects["k"] = b"bytes"

    assert await S3Client.download_bytes("k") == b"bytes"
    assert await S3Client.download_bytes("k") == b"bytes"

    assert _FakeSession.sessions == 1
    assert _FakeSession.clients_opened == _FakeSession.clients_closed == 2


@pytest.mark.usefixtures("fake_s3")
def test_the_app_opens_the_client_on_startup_and_closes_it_on_shutdown():
    with TestClient(app):
        assert (_FakeSession.clients_opened, _FakeSession.clients_closed) == (1, 0)

    assert _FakeSession.clients_closed == 1


def test_a_screenshot_upload_on_the_apps_loop_reuses_the_apps_client(
    fake_s3: _FakeS3, monkeypatch: pytest.MonkeyPatch
):
    # The unit tests' autouse fixture swaps the models' S3 client for a mock.
    monkeypatch.setattr(logging_models, "S3Client", S3Client)

    # The portal runs on the loop the app serves its requests and WebSockets on.
    with TestClient(app) as client:
        assert client.portal is not None
        gui_trace = client.portal.call(
            lambda: GUITrace.create(b"screenshot", agent_trace_id=uuid4())
        )
        assert (_FakeSession.clients_opened, _FakeSession.clients_closed) == (1, 0)

    assert gui_trace.screenshot_key is not None
    assert fake_s3.objects == {gui_trace.screenshot_key: b"screenshot"}


def test_each_thread_opens_its_clients_from_a_session_of_its_own(fake_s3: _FakeS3):
    fake_s3.objects["k"] = b"bytes"
    downloaded: list[bytes] = []

    def download() -> None:
        downloaded.append(asyncio.run(S3Client.download_bytes("k")))

    threads = [threading.Thread(target=download) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    download()

    assert downloaded == [b"bytes"] * 3
    assert _FakeSession.sessions == 3


@pytest.mark.usefixtures("fake_s3")
@pytest.mark.asyncio
async def test_a_bulk_download_of_no_keys_opens_no_client():
    assert await S3Client.bulk_download_bytes([]) == {}
    assert _FakeSession.clients_opened == 0


def test_a_client_opened_on_another_event_loop_is_not_reused(fake_s3: _FakeS3):
    fake_s3.objects["k"] = b"bytes"
    asyncio.run(S3Client.open())

    # `asyncio.run` gives this call a new loop, where the open client can't run.
    assert asyncio.run(S3Client.download_bytes("k")) == b"bytes"

    assert _FakeSession.clients_opened == 2


@pytest.mark.asyncio
async def test_bulk_download_overlaps_up_to_the_limit_and_keeps_the_key_order(
    fake_s3: _FakeS3,
):
    fake_s3.delay = 0.01
    keys = [f"key-{i}" for i in range(3 * S3_MAX_CONCURRENT_DOWNLOADS)]
    for key in keys:
        fake_s3.objects[key] = key.encode()

    downloaded = await S3Client.bulk_download_bytes([*keys, keys[0]])

    assert fake_s3.max_in_flight == S3_MAX_CONCURRENT_DOWNLOADS
    assert list(downloaded) == keys
    assert all(downloaded[key] == key.encode() for key in keys)


@pytest.mark.asyncio
async def test_concurrent_bulk_downloads_on_the_open_client_share_the_limit(
    fake_s3: _FakeS3,
):
    fake_s3.delay = 0.01
    keys = [f"key-{i}" for i in range(4 * S3_MAX_CONCURRENT_DOWNLOADS)]
    for key in keys:
        fake_s3.objects[key] = key.encode()
    half = len(keys) // 2
    await S3Client.open()

    _ = await asyncio.gather(
        S3Client.bulk_download_bytes(keys[:half]),
        S3Client.bulk_download_bytes(keys[half:]),
    )

    assert fake_s3.max_in_flight == S3_MAX_CONCURRENT_DOWNLOADS
    await S3Client.close()


@pytest.mark.asyncio
async def test_bulk_download_raises_the_first_failure_once_every_download_ended(
    fake_s3: _FakeS3,
):
    fake_s3.delay = 0.01
    fake_s3.objects["present"] = b"bytes"

    with pytest.raises(KeyError, match="missing"):
        _ = await S3Client.bulk_download_bytes(["present", "missing", "absent"])

    assert fake_s3.in_flight == 0
    assert _FakeSession.clients_opened == _FakeSession.clients_closed == 1


@pytest.mark.asyncio
async def test_a_bulk_delete_sends_at_most_a_thousand_keys_per_request(
    fake_s3: _FakeS3,
):
    keys = [f"key-{i}" for i in range(2500)]
    fake_s3.objects = dict.fromkeys(keys, b"bytes")

    await S3Client.bulk_delete_objects(keys)

    assert [len(request) for request in fake_s3.delete_requests] == [1000, 1000, 500]
    assert fake_s3.objects == {}


@pytest.mark.asyncio
async def test_a_bulk_delete_raises_the_keys_s3_kept_once_every_request_ran(
    fake_s3: _FakeS3,
):
    keys = [f"key-{i}" for i in range(1500)]
    fake_s3.objects = dict.fromkeys(keys, b"bytes")
    fake_s3.undeletable = {"key-3", "key-1200"}

    with pytest.raises(S3DeleteError) as raised:
        await S3Client.bulk_delete_objects(keys)

    assert raised.value.keys == ["key-3", "key-1200"]
    assert fake_s3.objects == {"key-3": b"bytes", "key-1200": b"bytes"}


@pytest.mark.usefixtures("fake_s3")
@pytest.mark.asyncio
async def test_a_bulk_delete_of_no_keys_opens_no_client():
    await S3Client.bulk_delete_objects([])
    assert _FakeSession.clients_opened == 0


def _in_thread[T](run: Callable[[], T]) -> T:
    """``run``'s result, run in a new thread."""
    with ThreadPoolExecutor(max_workers=1) as thread:
        return thread.submit(run).result()


@pytest.fixture
def app_loop(fake_s3: _FakeS3) -> Iterator[asyncio.AbstractEventLoop]:
    """An event loop running in a thread of its own, as the app's does, with the client open."""
    del fake_s3
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    asyncio.run_coroutine_threadsafe(S3Client.open(), loop).result()
    yield loop
    asyncio.run_coroutine_threadsafe(S3Client.close(), loop).result()
    _ = loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


def test_a_background_delete_from_a_thread_runs_on_the_app_loop_without_waiting(
    fake_s3: _FakeS3, app_loop: asyncio.AbstractEventLoop
):
    fake_s3.objects["k"] = b"bytes"
    fake_s3.gate = asyncio.Event()

    deleted = _in_thread(lambda: S3Client.start_bulk_delete(["k"]))

    assert not deleted.done()
    _ = app_loop.call_soon_threadsafe(fake_s3.gate.set)
    deleted.result(timeout=5)
    assert fake_s3.objects == {}
    assert (_FakeSession.sessions, _FakeSession.clients_opened) == (1, 1)


@pytest.mark.asyncio
async def test_a_background_delete_on_a_running_loop_runs_after_the_caller_returns(
    fake_s3: _FakeS3,
):
    fake_s3.objects["k"] = b"bytes"

    deleted = S3Client.start_bulk_delete(["k"])

    assert not deleted.done()
    await asyncio.wrap_future(deleted)
    assert fake_s3.objects == {}


def test_a_background_delete_with_no_app_loop_runs_in_the_thread_on_its_own_session(
    fake_s3: _FakeS3,
):
    fake_s3.objects["k"] = b"bytes"
    asyncio.run(S3Client.open())  # Its loop is closed once `asyncio.run` returns.

    deleted = _in_thread(lambda: S3Client.start_bulk_delete(["k"]))

    assert deleted.done()
    assert fake_s3.objects == {}
    assert (_FakeSession.sessions, _FakeSession.clients_opened) == (2, 2)


def test_a_background_delete_fails_in_its_future_not_in_the_caller(fake_s3: _FakeS3):
    fake_s3.objects["k"] = b"bytes"
    fake_s3.undeletable = {"k"}

    deleted = S3Client.start_bulk_delete(["k"])

    failure = deleted.exception()
    assert isinstance(failure, S3DeleteError)
    assert failure.keys == ["k"]
