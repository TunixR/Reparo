"""The markdown export of a trace tree: its output, the SQL it runs and its downloads.

`golden/` holds the output of the renderer as it was before it loaded the tree up front
and downloaded the images at once; these tests pin that the output didn't change.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
import pytest_asyncio
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlmodel import Session

from database.agents.models import Agent, AgentType
from database.auth.models import User
from database.logging.models import (
    AgentTrace,
    RobotException,
    SubAgentTrace,
    ToolTrace,
)
from database.provider.models import Router
from database.tools.models import Tool
from settings import S3_BUCKET
from tests.unit.shared.auth_helpers import make_auth_headers
from tests.unit.shared.mock_s3 import MockS3Client

GOLDEN = Path(__file__).parent / "golden"
START = datetime(2026, 1, 1, tzinfo=UTC)


def _at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


def _stamp(seconds: float) -> str:
    """A message timestamp, as the agent hooks store it."""
    return _at(seconds).isoformat(timespec="microseconds")


def _id(n: int) -> UUID:
    return UUID(int=n)


@dataclass
class TraceTree:
    """A recovery's agent traces, with sub-agents two levels deep."""

    root_trace_id: UUID
    image_keys: list[str]


async def _upload(content: bytes) -> str:
    return await MockS3Client.upload_bytes(content, "image/jpeg")


def _agent(session: Session, n: int, name: str, router: Router) -> Agent:
    agent = Agent(
        id=_id(n),
        name=name,
        description=f"{name} agent",
        prompt="You are a test agent.",
        input_type=Agent.InputType.TEXT,
        enabled=True,
        router=router,
        type=AgentType.Agent,
        arguments=[],
    )
    session.add(agent)
    return agent


def _trace(
    n: int, agent: Agent, seconds: float, messages: list[dict[str, Any]] | None
) -> AgentTrace:
    return AgentTrace(
        id=_id(n),
        agent_id=agent.id,
        inputs={"task": f"trace {n}"},
        messages=messages,
        cost=0.25 * n,
        created_at=_at(seconds),
        finished_at=_at(seconds + 50),
    )


def _tool_trace(n: int, trace: AgentTrace, tool: Tool, seconds: float) -> ToolTrace:
    return ToolTrace(
        id=_id(n),
        agent_trace_id=trace.id,
        tool_id=tool.id,
        input={"step": n},
        output=f"output {n}",
        success=n % 2 == 0,
        created_at=_at(seconds),
    )


@pytest_asyncio.fixture
async def trace_tree(session: Session, monkeypatch: pytest.MonkeyPatch) -> TraceTree:
    k1, k2, k3, k4 = [
        await _upload(content)
        for content in (b"screen-1", b"screen-2", b"", b"screen-4")
    ]
    monkeypatch.setattr(Tool, "get_tool_function", lambda _self: object())  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    router = Router(
        api_key="k",
        model_name="m",
        api_endpoint="https://api.test/v1",
        provider_type=Router.Provider.OPENAI,
    )
    gateway = _agent(session, 1, "Gateway", router)
    error_agent = _agent(session, 2, "Error Agent", router)
    gui_agent = _agent(session, 3, "GUI Agent", router)
    tool = Tool(id=_id(4), name="click", description="Click", fn_module="tests.x:y")
    exception = RobotException(id=_id(5), exception_details={"msg": "boom"})
    session.add_all([tool, exception])

    root = _trace(
        10,
        gateway,
        0,
        [
            {
                "role": "user",
                "content": [{"text": "Recover the robot"}, {"image": {"uuid": k1}}],
                "timestamp": _stamp(0),
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "toolResult": {
                            "content": [{"text": "clicked"}, {"image": {"uuid": k2}}]
                        }
                    },
                    {"image": {"uuid": "<uuid_pending>"}},
                ],
                "timestamp": _stamp(2),
            },
            {
                "role": "assistant",
                "content": [{"unknown": 1}, {"image": {"uuid": k3}}],
                "timestamp": _stamp(9),
            },
        ],
    )
    root.robot_exception_id = exception.id
    child = _trace(
        11,
        error_agent,
        3,
        [
            {
                "role": "assistant",
                "content": [{"text": "Diagnosed"}, {"image": {"uuid": k4}}],
                "timestamp": _stamp(4),
            }
        ],
    )
    grandchild = _trace(
        12,
        gui_agent,
        5.5,
        [{"role": "assistant", "content": [{"text": "Done"}], "timestamp": _stamp(6)}],
    )
    # A sub-agent without messages: its own sub-agents are not rendered.
    silent = _trace(13, gui_agent, 7, None)
    under_silent = _trace(
        14,
        gui_agent,
        8,
        [{"role": "user", "content": [{"image": {"uuid": "never-fetched"}}]}],
    )
    session.add_all([root, child, grandchild, silent, under_silent])
    session.flush()
    session.add_all(
        [
            _tool_trace(20, root, tool, 1),
            # At the same time as a message: the message comes first.
            _tool_trace(23, root, tool, 2),
            _tool_trace(21, child, tool, 5),
            SubAgentTrace(id=_id(30), parent_trace_id=root.id, child_trace_id=child.id),
            SubAgentTrace(
                id=_id(31), parent_trace_id=child.id, child_trace_id=grandchild.id
            ),
            SubAgentTrace(
                id=_id(32), parent_trace_id=root.id, child_trace_id=silent.id
            ),
            SubAgentTrace(
                id=_id(33), parent_trace_id=silent.id, child_trace_id=under_silent.id
            ),
        ]
    )
    session.commit()
    session.expunge_all()
    return TraceTree(root_trace_id=_id(10), image_keys=[k1, k2, k3, k4])


@pytest.fixture
def export_session(engine: Engine) -> Iterator[Session]:
    """A session of its own, as a request's: nothing of the tree is loaded in it yet."""
    with Session(engine) as session:
        yield session


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The key lists of every bulk download; single downloads fail the test."""
    calls: list[list[str]] = []
    bulk_download = MockS3Client.bulk_download_bytes

    async def record(keys: list[str], bucket: str = S3_BUCKET) -> dict[str, bytes]:
        calls.append(keys)
        return await bulk_download(keys, bucket)

    async def forbidden(key: str, bucket: str = S3_BUCKET) -> bytes:
        raise AssertionError(f"downloaded {key} from {bucket} alone")

    monkeypatch.setattr(MockS3Client, "bulk_download_bytes", staticmethod(record))
    monkeypatch.setattr(MockS3Client, "download_bytes", staticmethod(forbidden))
    return calls


@pytest.mark.asyncio
async def test_rendering_a_loaded_tree_runs_no_sql_and_downloads_its_images_at_once(
    trace_tree: TraceTree,
    export_session: Session,
    statements: list[str],
    downloads: list[list[str]],
):
    trace = AgentTrace.get_with_markdown_tree(export_session, trace_tree.root_trace_id)
    assert trace is not None
    # Per level of agent traces: the traces, their agents, tool traces, tools and
    # sub-traces; the third level has no tool traces, so no tools. It grows with the
    # depth, not the number of traces.
    assert len(statements) == 5 + 5 + 4
    assert not any("JOIN" in statement for statement in statements)
    statements.clear()

    _ = await trace.get_markdown_log()

    assert statements == []
    assert downloads == [trace_tree.image_keys]


@pytest.mark.parametrize("include_subtraces", [True, False])
@pytest.mark.asyncio
async def test_an_agent_trace_downloads_only_the_images_it_renders(
    trace_tree: TraceTree,
    export_session: Session,
    downloads: list[list[str]],
    include_subtraces: bool,
):
    trace = AgentTrace.get_with_markdown_tree(export_session, trace_tree.root_trace_id)
    assert trace is not None

    _ = await trace.get_markdown_log(include_subtraces=include_subtraces)

    k1, k2, k3, k4 = trace_tree.image_keys
    assert downloads == [[k1, k2, k3, k4] if include_subtraces else [k1, k2, k3]]


def test_an_unknown_trace_loads_as_none(export_session: Session):
    assert AgentTrace.get_with_markdown_tree(export_session, _id(999)) is None


@pytest.mark.asyncio
async def test_the_markdown_endpoint_serves_the_export(
    trace_tree: TraceTree, session: Session, mock_user: User, client: TestClient
):
    response = client.get(
        f"/logging/markdown/?agent_trace_id={trace_tree.root_trace_id}",
        headers=make_auth_headers(mock_user, session),
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.text == (GOLDEN / "agent_trace.md").read_text()
