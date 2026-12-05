"""A refused Robot key or agent id gets HTTP 403 on the WebSocket handshake.

The Bridges read 403 as a refused key and don't retry it; a 500 looks like the
server being down. ``TestClient`` can't tell the two apart, so these tests run
the app under a real uvicorn server and read the handshake status.
"""

import logging
import threading
import uuid
from collections.abc import Iterator

import pytest
import uvicorn
from fastapi.testclient import TestClient
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from main import app

ROBOT_KEY = "robot-key-0001"


@pytest.fixture
def server_url(client: TestClient) -> Iterator[str]:
    """The app under uvicorn; ``client`` points it at the test database."""
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, lifespan="off", log_config=None
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            pytest.fail("uvicorn did not start")
        threading.Event().wait(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"ws://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def _handshake_status(url: str, headers: dict[str, str]) -> int:
    with pytest.raises(InvalidStatus) as exc, connect(url, additional_headers=headers):
        pass
    return exc.value.response.status_code


@pytest.mark.parametrize("enabled", [None, False], ids=["unknown", "disabled"])
def test_recovery_refuses_a_robot_key_with_403(
    server_url: str,
    make_robot_key,  # pyright: ignore[reportMissingParameterType]
    caplog: pytest.LogCaptureFixture,
    enabled: bool | None,
) -> None:
    if enabled is not None:
        _ = make_robot_key(name="k", enabled=enabled, key_raw=ROBOT_KEY)

    status = _handshake_status(
        f"{server_url}/recovery/robot_exception/ws", {"X-ROBOT-KEY": ROBOT_KEY}
    )

    assert status == 403
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [
        r for r in caplog.records if r.getMessage().startswith("recovery.auth_failed")
    ]


@pytest.mark.parametrize(
    "key_known", [False, True], ids=["unknown key", "unknown agent"]
)
def test_eval_refuses_a_robot_key_or_agent_id_with_403(
    server_url: str,
    make_robot_key,  # pyright: ignore[reportMissingParameterType]
    caplog: pytest.LogCaptureFixture,
    key_known: bool,
) -> None:
    if key_known:
        _ = make_robot_key(name="k", enabled=True, key_raw=ROBOT_KEY)

    status = _handshake_status(
        f"{server_url}/evals/recovery/ws",
        {"X-ROBOT-KEY": ROBOT_KEY, "X-AGENT-ID": str(uuid.uuid4())},
    )

    assert status == 403
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
