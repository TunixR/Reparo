import asyncio
import zipfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from uuid import UUID

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event
from sqlmodel import Session

from database.agents.models import Agent
from database.auth.models import User
from database.logging.models import (
    AgentTrace,
    GUITrace,
    RobotException,
    SubAgentTrace,
    ToolTrace,
)
from database.provider.models import Router
from database.tools.models import Tool
from tests.unit.shared.auth_helpers import make_auth_headers
from tests.unit.shared.mock_s3 import MockS3Client


def test_logging_agent_traces_requires_auth(client: TestClient):
    response = client.get("/logging/agent_traces")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_logging_agent_traces_allows_authenticated_user(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/agent_traces", headers=headers)
    assert response.status_code == status.HTTP_200_OK


def test_logging_robot_exceptions_requires_auth(client: TestClient):
    response = client.get("/logging/robot_exceptions")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_logging_robot_exceptions_allows_authenticated_user(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/robot_exceptions", headers=headers)
    assert response.status_code == status.HTTP_200_OK


def test_logging_gui_traces_requires_auth(client: TestClient):
    response = client.get("/logging/gui_traces")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_logging_gui_traces_allows_authenticated_user(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/gui_traces", headers=headers)
    assert response.status_code == status.HTTP_200_OK


def test_logging_gui_traces_lists_existing_traces(
    session: Session,
    mock_user: User,
    mock_gui_trace: GUITrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/gui_traces", headers=headers)
    assert response.status_code == status.HTTP_200_OK

    payload = response.json()
    got_ids = {item["id"] for item in payload}
    assert str(mock_gui_trace.id) in got_ids


def test_logging_get_gui_trace_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/gui_traces/00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_get_gui_trace_returns_trace(
    session: Session,
    mock_user: User,
    mock_gui_trace: GUITrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(f"/logging/gui_traces/{mock_gui_trace.id}", headers=headers)
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"] == str(mock_gui_trace.id)


@pytest.mark.asyncio
async def test_logging_delete_gui_trace_deletes_trace(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    make_gui_trace: Callable[..., GUITrace],
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)

    # Check screenshot-1 exists in mock S3 before deletion
    key = await MockS3Client.upload_bytes(
        file_bytes=b"jpeg-bytes",
        content_type="image/jpeg",
    )

    mock_gui_trace = make_gui_trace(agent_trace=mock_agent_trace, screenshot_key=key)
    _ = await MockS3Client.download_bytes(key)

    response = client.delete(
        f"/logging/gui_traces/{mock_gui_trace.id}", headers=headers
    )
    assert response.status_code == status.HTTP_204_NO_CONTENT

    with pytest.raises(KeyError):
        _ = await MockS3Client.download_bytes(key)

    response = client.get(f"/logging/gui_traces/{mock_gui_trace.id}", headers=headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_tool_traces_requires_auth(client: TestClient):
    response = client.get("/logging/tool_traces")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_logging_tool_traces_allows_authenticated_user(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/tool_traces", headers=headers)
    assert response.status_code == status.HTTP_200_OK


def test_logging_tool_traces_lists_existing_traces(
    session: Session,
    mock_user: User,
    mock_tool_trace: ToolTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/tool_traces", headers=headers)
    assert response.status_code == status.HTTP_200_OK

    payload = response.json()
    got_ids = {item["id"] for item in payload}
    assert str(mock_tool_trace.id) in got_ids


def test_logging_get_tool_trace_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/tool_traces/00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_get_tool_trace_returns_trace(
    session: Session,
    mock_user: User,
    mock_tool_trace: ToolTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(f"/logging/tool_traces/{mock_tool_trace.id}", headers=headers)
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"] == str(mock_tool_trace.id)


def test_logging_delete_tool_trace_deletes_trace(
    session: Session,
    mock_user: User,
    mock_tool_trace: ToolTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.delete(
        f"/logging/tool_traces/{mock_tool_trace.id}", headers=headers
    )
    assert response.status_code == status.HTTP_204_NO_CONTENT

    response = client.get(f"/logging/tool_traces/{mock_tool_trace.id}", headers=headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_agent_traces_lists_existing_traces(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/agent_traces", headers=headers)
    assert response.status_code == status.HTTP_200_OK

    payload = response.json()
    got_ids = {item["id"] for item in payload}
    assert str(mock_agent_trace.id) in got_ids


def test_logging_get_agent_trace_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/agent_traces/00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_get_agent_trace_returns_trace(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        f"/logging/agent_traces/{mock_agent_trace.id}", headers=headers
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"] == str(mock_agent_trace.id)


def test_logging_delete_agent_trace_deletes_trace(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.delete(
        f"/logging/agent_traces/{mock_agent_trace.id}", headers=headers
    )
    assert response.status_code == status.HTTP_204_NO_CONTENT

    response = client.get(
        f"/logging/agent_traces/{mock_agent_trace.id}", headers=headers
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.asyncio
async def test_logging_delete_agent_trace_deletes_its_gui_traces(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    make_gui_trace: Callable[..., GUITrace],
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    screenshot_keys = [
        await MockS3Client.upload_bytes(
            file_bytes=b"jpeg-bytes", content_type="image/jpeg"
        )
        for _ in range(2)
    ]
    gui_trace_ids = [
        make_gui_trace(agent_trace=mock_agent_trace, screenshot_key=key).id
        for key in screenshot_keys
    ]

    response = client.delete(
        f"/logging/agent_traces/{mock_agent_trace.id}", headers=headers
    )

    assert response.status_code == status.HTTP_204_NO_CONTENT
    for gui_trace_id in gui_trace_ids:
        response = client.get(f"/logging/gui_traces/{gui_trace_id}", headers=headers)
        assert response.status_code == status.HTTP_404_NOT_FOUND
    # The before_delete hook removed each step's screenshot from S3.
    for key in screenshot_keys:
        with pytest.raises(KeyError):
            _ = await MockS3Client.download_bytes(key)


def test_logging_robot_exceptions_lists_existing_exceptions(
    session: Session,
    mock_user: User,
    mock_robot_exception: RobotException,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/logging/robot_exceptions", headers=headers)
    assert response.status_code == status.HTTP_200_OK
    assert any(item["id"] == str(mock_robot_exception.id) for item in response.json())


def test_logging_get_robot_exception_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/robot_exceptions/00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_get_robot_exception_returns_exception(
    session: Session,
    mock_user: User,
    mock_robot_exception: RobotException,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        f"/logging/robot_exceptions/{mock_robot_exception.id}", headers=headers
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"] == str(mock_robot_exception.id)


def test_logging_delete_robot_exception_deletes_exception(
    session: Session,
    mock_user: User,
    mock_robot_exception: RobotException,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.delete(
        f"/logging/robot_exceptions/{mock_robot_exception.id}", headers=headers
    )
    assert response.status_code == status.HTTP_204_NO_CONTENT

    response = client.get(
        f"/logging/robot_exceptions/{mock_robot_exception.id}", headers=headers
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_agent_trace_markdown_returns_markdown(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        f"/logging/markdown/?agent_trace_id={mock_agent_trace.id}", headers=headers
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"].startswith("text/markdown")
    assert "Agent Trace" in response.text


def test_logging_agent_trace_markdown_includes_its_tool_and_sub_agent_traces(
    session: Session,
    mock_user: User,
    mock_agent: Agent,
    mock_router: Router,
    mock_tool: Tool,
    make_agent: Callable[..., Agent],
    make_agent_trace: Callable[..., AgentTrace],
    make_tool_trace: Callable[..., ToolTrace],
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    message = {
        "role": "user",
        "content": [{"text": "hello"}],
        "timestamp": datetime.now(UTC).isoformat(),
    }
    trace = make_agent_trace(agent=mock_agent)
    child = make_agent_trace(agent=make_agent(router=mock_router, name="Sub Agent"))
    for agent_trace in (trace, child):
        agent_trace.messages = [message]
        session.add(agent_trace)
    session.add(SubAgentTrace(parent_trace_id=trace.id, child_trace_id=child.id))
    session.commit()
    _ = make_tool_trace(agent_trace=trace, tool=mock_tool, output="echoed")

    response = client.get(
        f"/logging/markdown/?agent_trace_id={trace.id}", headers=headers
    )

    assert response.status_code == status.HTTP_200_OK
    assert f"- Tool: {mock_tool.name} ({mock_tool.id})" in response.text
    assert "### Sub-Agent Trace: Sub Agent:" in response.text
    assert f"# Agent Trace: {child.id}" in response.text


def test_logging_agent_trace_markdown_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/markdown/?agent_trace_id=00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.asyncio
async def test_logging_exception_ui_log_returns_zip(
    session: Session,
    mock_user: User,
    mock_agent: Agent,
    mock_robot_exception: RobotException,
    make_agent_trace: Callable[..., AgentTrace],
    make_gui_trace: Callable[..., GUITrace],
    client: TestClient,
):
    trace = make_agent_trace(
        agent=mock_agent, robot_exception_id=mock_robot_exception.id
    )

    key = await MockS3Client.upload_bytes(
        file_bytes=b"jpeg-bytes",
        content_type="image/jpeg",
    )

    _ = make_gui_trace(agent_trace=trace, screenshot_key=key)

    headers = make_auth_headers(mock_user, session)
    response = client.get(
        f"/logging/ui_log/?exception_id={mock_robot_exception.id}", headers=headers
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"].startswith("application/zip")

    import zipfile
    from io import BytesIO

    with zipfile.ZipFile(BytesIO(response.content)) as zipf:
        names = set(zipf.namelist())
        assert "ui_log.csv" in names
        assert f"screenshots/{key}.jpeg" in names


def test_logging_exception_ui_log_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/ui_log/?exception_id=00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


# Action type, content, success, and whether the step finished.
_UI_LOG_STEPS: list[tuple[str, dict[str, object], bool, bool]] = [
    ("click", {"start_box": [0.1, 0.2]}, True, True),
    ("type", {"content": "hello"}, True, True),
    ("scroll", {"direction": "down", "start_box": [0.5, 0.5]}, True, True),
    ("drag", {"start_box": [0.1, 0.1], "end_box": [0.9, 0.9]}, True, True),
    ("select", {"start_box": [0.2, 0.3]}, True, True),
    ("wait", {}, True, True),
    ("finish", {"content": "done"}, True, True),
    ("click", {"start_box": [0.7, 0.7]}, False, True),
    ("hotkey", {"content": "ctrl c"}, True, True),
    ("click", {"start_box": [0.4, 0.6]}, True, False),
]


@pytest.mark.asyncio
async def test_logging_exception_ui_log_matches_its_golden_export(
    session: Session,
    mock_user: User,
    mock_agent: Agent,
    make_robot_exception: Callable[..., RobotException],
    make_agent_trace: Callable[..., AgentTrace],
    client: TestClient,
):
    """`golden/ui_log.csv` is the UI log as the endpoint rendered it before it loaded
    the steps in a dependency and built the archive off the event loop."""
    exception = make_robot_exception()
    other_exception = make_robot_exception()
    trace = make_agent_trace(agent=mock_agent, robot_exception_id=exception.id)
    other_trace = make_agent_trace(
        agent=mock_agent, robot_exception_id=other_exception.id
    )
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for i, (action_type, content, success, finished) in enumerate(_UI_LOG_STEPS):
        session.add(
            GUITrace(
                id=UUID(int=100 + i),
                agent_trace_id=trace.id,
                screenshot_key=await MockS3Client.upload_bytes(
                    f"screen-{i}".encode(), "image/jpeg"
                ),
                action_type=action_type,
                action_content=content,
                success=success,
                created_at=start + timedelta(seconds=i),
                finished_at=start + timedelta(seconds=i, milliseconds=500)
                if finished
                else None,
            )
        )
    session.add(
        GUITrace(
            agent_trace_id=other_trace.id,
            screenshot_key=await MockS3Client.upload_bytes(b"other", "image/jpeg"),
            action_type="click",
            action_content={"start_box": [0.3, 0.3]},
            success=True,
        )
    )
    session.commit()

    response = client.get(
        f"/logging/ui_log/?exception_id={exception.id}",
        headers=make_auth_headers(mock_user, session),
    )

    assert response.status_code == status.HTTP_200_OK
    with zipfile.ZipFile(BytesIO(response.content)) as zipf:
        names = zipf.namelist()
        csv = zipf.read("ui_log.csv").decode()
        screenshots = {name: zipf.read(name) for name in names[2:]}
    exported = [i for i, (_, _, success, _) in enumerate(_UI_LOG_STEPS) if success]
    assert csv == (Path(__file__).parent / "golden" / "ui_log.csv").read_text()
    assert names[:2] == ["ui_log.csv", "screenshots/"]
    # The mock store's keys count its uploads: the exception's steps come first.
    assert screenshots == {
        f"screenshots/{i + 1}.jpeg": f"screen-{i}".encode() for i in exported
    }


@pytest.mark.asyncio
async def test_logging_exception_ui_log_reads_only_the_steps_and_their_exception(
    session: Session,
    statements: list[str],
    mock_user: User,
    mock_agent: Agent,
    mock_robot_exception: RobotException,
    make_agent_trace: Callable[..., AgentTrace],
    make_gui_trace: Callable[..., GUITrace],
    client: TestClient,
):
    trace = make_agent_trace(
        agent=mock_agent, robot_exception_id=mock_robot_exception.id
    )
    for i in range(3):
        key = await MockS3Client.upload_bytes(f"screen-{i}".encode(), "image/jpeg")
        _ = make_gui_trace(agent_trace=trace, screenshot_key=key)
    headers = make_auth_headers(mock_user, session)
    statements.clear()

    response = client.get(
        f"/logging/ui_log/?exception_id={mock_robot_exception.id}", headers=headers
    )

    assert response.status_code == status.HTTP_200_OK
    steps = [s for s in statements if s.startswith("SELECT guitrace.")]
    # The join that filters the steps by recovery, and no eager loads.
    assert len(steps) == 1
    assert steps[0].count("JOIN") == 1
    assert "robotexception" in " ".join(statements)


@pytest.fixture
def statements_on_the_loop(engine: Engine) -> Iterator[list[str]]:
    """The SQL statements the engine runs on a thread that runs an event loop."""
    on_the_loop: list[str] = []

    def record(*args: object) -> None:
        try:
            _ = asyncio.get_running_loop()
        except RuntimeError:
            return
        on_the_loop.append(str(args[2]))

    event.listen(engine, "before_cursor_execute", record)
    yield on_the_loop
    event.remove(engine, "before_cursor_execute", record)


@pytest.mark.parametrize("export", ["markdown", "ui_log"])
@pytest.mark.asyncio
async def test_logging_exports_run_no_sql_on_the_event_loop(
    export: str,
    statements_on_the_loop: list[str],
    session: Session,
    mock_user: User,
    mock_agent: Agent,
    mock_robot_exception: RobotException,
    make_agent_trace: Callable[..., AgentTrace],
    make_gui_trace: Callable[..., GUITrace],
    client: TestClient,
):
    trace = make_agent_trace(
        agent=mock_agent, robot_exception_id=mock_robot_exception.id
    )
    key = await MockS3Client.upload_bytes(b"screen", "image/jpeg")
    _ = make_gui_trace(agent_trace=trace, screenshot_key=key)
    headers = make_auth_headers(mock_user, session)
    query = {
        "markdown": f"agent_trace_id={trace.id}",
        "ui_log": f"exception_id={mock_robot_exception.id}",
    }[export]
    statements_on_the_loop.clear()

    response = client.get(f"/logging/{export}/?{query}", headers=headers)

    assert response.status_code == status.HTTP_200_OK
    assert statements_on_the_loop == []
