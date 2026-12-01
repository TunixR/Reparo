import csv
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from io import BytesIO, StringIO

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError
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
from tests.unit.shared.auth_helpers import Headers, make_auth_headers
from tests.unit.shared.mock_s3 import MockS3Client
from tests.unit.shared.sql_statements import recorded_statements, touching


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


TRACE_LISTS = ["agent_traces", "gui_traces", "tool_traces"]


@pytest.mark.parametrize("trace_list", TRACE_LISTS)
def test_logging_trace_list_filtered_by_unknown_robot_exception_is_empty(
    trace_list: str,
    session: Session,
    mock_user: User,
    mock_gui_trace: GUITrace,
    mock_tool_trace: ToolTrace,
    client: TestClient,
):
    response = client.get(
        f"/logging/{trace_list}",
        params={"robot_exception_id": "00000000-0000-0000-0000-000000000000"},
        headers=make_auth_headers(mock_user, session),
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == []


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


def test_an_agent_trace_list_answers_summaries(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)

    [summary] = client.get("/logging/agent_traces", headers=headers).json()

    assert summary["id"] == str(mock_agent_trace.id)
    assert set(summary) == {
        "id",
        "agent_id",
        "robot_exception_id",
        "message_count",
        "cost",
        "created_at",
        "finished_at",
    }


def test_listing_agent_traces_reads_none_of_their_messages_or_inputs(
    engine: Engine,
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)

    with recorded_statements(engine) as statements:
        response = client.get("/logging/agent_traces", headers=headers)

    assert [t["id"] for t in response.json()] == [str(mock_agent_trace.id)]
    reads = touching(statements, "SELECT", "agenttrace")
    assert reads
    assert not [
        s for s in reads if "AGENTTRACE.MESSAGES" in s or "AGENTTRACE.INPUTS" in s
    ]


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


@pytest.mark.usefixtures("foreign_keys")
def test_logging_delete_agent_trace_deletes_its_tool_traces(
    session: Session,
    mock_user: User,
    mock_agent_trace: AgentTrace,
    mock_tool: Tool,
    make_tool_trace: Callable[..., ToolTrace],
    client: TestClient,
):
    headers = make_auth_headers(mock_user, session)
    tool_trace = make_tool_trace(agent_trace=mock_agent_trace, tool=mock_tool)

    response = client.delete(
        f"/logging/agent_traces/{mock_agent_trace.id}", headers=headers
    )

    assert response.status_code == status.HTTP_204_NO_CONTENT
    response = client.get(f"/logging/tool_traces/{tool_trace.id}", headers=headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.usefixtures("foreign_keys")
@pytest.mark.parametrize("deletes_parent", [True, False], ids=["parent", "child"])
def test_logging_delete_agent_trace_unlinks_its_sub_agent_trace(
    session: Session,
    mock_user: User,
    mock_agent: Agent,
    make_agent_trace: Callable[..., AgentTrace],
    make_sub_agent_trace: Callable[..., SubAgentTrace],
    client: TestClient,
    deletes_parent: bool,
):
    headers = make_auth_headers(mock_user, session)
    parent, child = (make_agent_trace(agent=mock_agent) for _ in range(2))
    link_id = make_sub_agent_trace(parent=parent, child=child).id
    deleted, kept = (parent, child) if deletes_parent else (child, parent)

    response = client.delete(f"/logging/agent_traces/{deleted.id}", headers=headers)

    assert response.status_code == status.HTTP_204_NO_CONTENT
    session.expire_all()
    assert session.get(SubAgentTrace, link_id) is None
    # Only the link goes: the trace at its other end is kept.
    response = client.get(f"/logging/agent_traces/{kept.id}", headers=headers)
    assert response.status_code == status.HTTP_200_OK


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

    with zipfile.ZipFile(BytesIO(response.content)) as zipf:
        names = set(zipf.namelist())
        assert "ui_log.csv" in names
        assert f"screenshots/{key}.jpeg" in names


@pytest.mark.asyncio
async def test_logging_exception_ui_log_lists_steps_in_the_order_they_ran(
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
        file_bytes=b"jpeg-bytes", content_type="image/jpeg"
    )
    start = datetime(2026, 1, 1, tzinfo=UTC)
    # Saved out of order: the row inserted first ran second.
    _ = make_gui_trace(
        agent_trace=trace,
        screenshot_key=key,
        action_content={"content": "second"},
        created_at=start + timedelta(seconds=1),
    )
    _ = make_gui_trace(
        agent_trace=trace,
        screenshot_key=key,
        action_content={"content": "first"},
        created_at=start,
    )

    headers = make_auth_headers(mock_user, session)
    response = client.get(
        f"/logging/ui_log/?exception_id={mock_robot_exception.id}", headers=headers
    )
    assert response.status_code == status.HTTP_200_OK

    with zipfile.ZipFile(BytesIO(response.content)) as zipf:
        rows = list(csv.DictReader(StringIO(zipf.read("ui_log.csv").decode())))
    assert [row["text"] for row in rows] == ["first", "second"]


@pytest.mark.asyncio
async def test_logging_exception_ui_log_reads_only_the_steps_and_their_exception(
    statements: list[str],
    user_headers: Headers,
    mock_agent: Agent,
    mock_robot_exception: RobotException,
    make_agent_trace: Callable[..., AgentTrace],
    make_gui_trace: Callable[..., GUITrace],
    client: TestClient,
):
    trace = make_agent_trace(
        agent=mock_agent, robot_exception_id=mock_robot_exception.id
    )
    for _ in range(3):
        _ = make_gui_trace(agent_trace=trace, screenshot_key=None)
    statements.clear()

    response = client.get(
        f"/logging/ui_log/?exception_id={mock_robot_exception.id}",
        headers=user_headers,
    )

    assert response.status_code == status.HTTP_200_OK
    steps = [s for s in statements if s.startswith("SELECT guitrace.")]
    # The join that filters the steps by recovery, and no eager loads.
    assert len(steps) == 1
    assert steps[0].count("JOIN") == 1
    assert "robotexception" in " ".join(statements)


@pytest.mark.asyncio
async def test_logging_exception_ui_log_keeps_a_step_without_a_screenshot(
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
        file_bytes=b"jpeg-bytes", content_type="image/jpeg"
    )
    start = datetime(2026, 1, 1, tzinfo=UTC)
    _ = make_gui_trace(
        agent_trace=trace,
        screenshot_key=None,
        action_content={"content": "no screenshot"},
        created_at=start,
    )
    _ = make_gui_trace(
        agent_trace=trace,
        screenshot_key=key,
        action_content={"content": "with screenshot"},
        created_at=start + timedelta(seconds=1),
    )

    headers = make_auth_headers(mock_user, session)
    response = client.get(
        f"/logging/ui_log/?exception_id={mock_robot_exception.id}", headers=headers
    )
    assert response.status_code == status.HTTP_200_OK

    with zipfile.ZipFile(BytesIO(response.content)) as zipf:
        rows = list(csv.DictReader(StringIO(zipf.read("ui_log.csv").decode())))
        names = set(zipf.namelist())
    assert [(row["text"], row["screenshot"]) for row in rows] == [
        ("no screenshot", ""),
        ("with screenshot", f"{key}.jpeg"),
    ]
    assert {name for name in names if name.startswith("screenshots/")} == {
        "screenshots/",
        f"screenshots/{key}.jpeg",
    }


def test_logging_exception_ui_log_returns_404_for_missing_id(
    session: Session, mock_user: User, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(
        "/logging/ui_log/?exception_id=00000000-0000-0000-0000-000000000000",
        headers=headers,
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_logging_delete_blocked_by_a_referencing_row_is_a_conflict(
    session: Session,
    mock_user: User,
    mock_robot_exception: RobotException,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    headers = make_auth_headers(mock_user, session)

    flush = Session.flush

    def _violate_foreign_key(self: Session, objects: None = None) -> None:
        if self.deleted:
            raise IntegrityError("DELETE", {}, Exception("foreign key violation"))
        flush(self, objects)

    monkeypatch.setattr(Session, "flush", _violate_foreign_key)
    response = client.delete(
        f"/logging/robot_exceptions/{mock_robot_exception.id}", headers=headers
    )

    assert response.status_code == status.HTTP_409_CONFLICT
    assert "foreign key" not in response.text
