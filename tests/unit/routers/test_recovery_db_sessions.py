"""A recovery holds no database connection while it waits on the robot or the agents.

Each WebSocket lives for minutes; a connection checked out for all of it would let a
handful of concurrent recoveries exhaust the pool for every HTTP request.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event
from sqlalchemy.orm import SessionTransaction
from sqlmodel import Session, select

import routers.evals as evals_module
from database.agents.models import Agent, AgentTool, AgentType, SubAgent
from database.keys.models import RobotKey
from database.logging.models import RecoveryContext, RobotException
from database.provider.models import Router
from database.tools.models import Tool
from routers.recovery import _persist_exception_with_context  # pyright: ignore[reportPrivateUsage]
from tests.unit.shared.sql_statements import recorded_statements, touching

KEY_RAW = "test-robot-key-db-sessions-0001"


class ConnectionHolders:
    """The app's sessions that hold a connection, in a transaction, right now."""

    def __init__(self, fixture_session: Session) -> None:
        self._ignored = fixture_session
        self._holding: set[Session] = set()

    def began(self, session: Session, *_: Any) -> None:
        if session is not self._ignored:
            self._holding.add(session)

    def ended(self, session: Session, transaction: SessionTransaction) -> None:
        if transaction.parent is None:
            self._holding.discard(session)

    def now(self) -> set[Session]:
        return {s for s in self._holding if s.in_transaction()}


@pytest.fixture
def holders(session: Session) -> Iterator[ConnectionHolders]:
    tracked = ConnectionHolders(session)
    event.listen(Session, "after_begin", tracked.began)
    event.listen(Session, "after_transaction_end", tracked.ended)
    yield tracked
    event.remove(Session, "after_begin", tracked.began)
    event.remove(Session, "after_transaction_end", tracked.ended)


@pytest.fixture
def robot_key(make_robot_key) -> None:  # pyright: ignore[reportMissingParameterType]
    _ = make_robot_key(name="DB sessions", enabled=True, key_raw=KEY_RAW)


@pytest.fixture
def gateway(
    robot_key: None,  # pyright: ignore[reportUnusedParameter]
    session: Session,
    make_agent: Callable[..., Agent],
    mock_router: Router,
    mock_tool: Tool,
) -> Agent:
    """The gateway calls Error, which calls a GUI agent with a tool.

    The sub-agent of a sub-agent is past the reach of joined eager loading.
    """
    gateway = make_agent(
        router=mock_router, name="Gateway", type=AgentType.GatewayAgent
    )
    error = make_agent(router=mock_router, name="Error")
    gui = make_agent(router=mock_router, name="GUI")
    session.add_all(
        [
            SubAgent(parent_agent_id=gateway.id, child_agent_id=error.id),
            SubAgent(parent_agent_id=error.id, child_agent_id=gui.id),
            AgentTool(
                agent_id=gui.id, tool_id=mock_tool.id, limit=None, required=False
            ),
        ]
    )
    session.commit()
    return gateway


def _read_like_a_run(agent: Agent) -> list[str]:
    """What a run reads off an agent and every agent below it."""
    return [
        agent.router.model_name,
        *(argument.name for argument in agent.arguments),
        *(tool.name for tool in agent.get_tools()),
        *(name for sub in agent.get_sub_agents() for name in _read_like_a_run(sub)),
    ]


@pytest.fixture
def run_holders(
    holders: ConnectionHolders, monkeypatch: pytest.MonkeyPatch
) -> list[set[Session]]:
    """The connection holders the gateway's run saw; the run reports recovered."""
    seen: list[set[Session]] = []

    async def _run(self: Agent, *_: Any, **__: Any) -> dict[str, Any]:
        # Three agents' routers and the GUI agent's tool.
        assert len(_read_like_a_run(self)) == 4
        seen.append(holders.now())
        return {"success": True}

    monkeypatch.setattr(Agent, "__call__", _run)
    return seen


def test_no_connection_is_held_while_waiting_for_the_payload(
    client: TestClient,
    holders: ConnectionHolders,
    gateway: Agent,  # pyright: ignore[reportUnusedParameter]
    run_holders: list[set[Session]],  # pyright: ignore[reportUnusedParameter]
    valid_recovery_payload: dict[str, Any],
):
    with client.websocket_connect(
        "/recovery/robot_exception/ws", headers={"X-ROBOT-KEY": KEY_RAW}
    ) as ws:
        # Accepted: the robot key was checked, and the payload is awaited.
        assert holders.now() == set()
        ws.send_json(valid_recovery_payload)
        assert ws.receive_json()["type"] == "done"


def test_no_connection_is_held_while_the_gateway_runs(
    client: TestClient,
    session: Session,
    gateway: Agent,  # pyright: ignore[reportUnusedParameter]
    run_holders: list[set[Session]],
    valid_recovery_payload: dict[str, Any],
):
    with client.websocket_connect(
        "/recovery/robot_exception/ws", headers={"X-ROBOT-KEY": KEY_RAW}
    ) as ws:
        ws.send_json(valid_recovery_payload)
        message = ws.receive_json()

    assert message["type"] == "done"
    assert run_holders == [set()]
    session.expire_all()
    exception = session.exec(select(RobotException)).one()
    assert str(exception.id) == message["id"]
    assert exception.infered_success is True
    assert exception.recovery_context.task_name == valid_recovery_payload["task_name"]


def test_no_connection_is_held_while_an_eval_runs(
    client: TestClient,
    holders: ConnectionHolders,
    gateway: Agent,
    valid_recovery_payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    seen: list[set[Session]] = []

    async def _recovery(*args: Any) -> dict[str, Any]:
        agent: Agent = args[3]
        assert len(_read_like_a_run(agent)) == 4
        seen.append(holders.now())
        return {"continuation": 1, "loop_iteration": 0, "variables": {}}

    def _agent_by_uuid(_websocket: Any, session: Session) -> Agent | None:
        # The eval looks its agent up by the header's string, which only Postgres
        # casts to a uuid; a tree with a sub-agent of a sub-agent stands in for it.
        return session.get(Agent, gateway.id)

    monkeypatch.setattr(evals_module, "_get_valid_agent", _agent_by_uuid)
    monkeypatch.setattr(evals_module, "_run_standalone_recovery", _recovery)

    with client.websocket_connect(
        "/evals/recovery/ws",
        headers={"X-ROBOT-KEY": KEY_RAW, "X-AGENT-ID": str(gateway.id)},
    ) as ws:
        assert holders.now() == set()
        ws.send_json(valid_recovery_payload)
        ws.send_json({"recovery_task": "Approve it"})
        message = ws.receive_json()

    assert message["type"] == "eval_result"
    assert seen == [set()]


def test_persisting_reads_the_context_back_for_the_run(
    app_engine: Engine,
    make_robot_key,  # pyright: ignore[reportMissingParameterType]
    valid_recovery_payload: dict[str, Any],
):
    """The gateway prints ``variables`` as Postgres returns them, in JSONB key order."""
    robot_key: RobotKey = make_robot_key(name="Persist", key_raw="persist-key-0001")
    context = RecoveryContext.from_payload(payload=valid_recovery_payload)

    with recorded_statements(app_engine) as statements:
        exception = _persist_exception_with_context(
            valid_recovery_payload, robot_key, context
        )

    assert len(touching(statements, "SELECT", "recoverycontext")) == 1
    assert exception.recovery_context is context
    assert context.task_name == valid_recovery_payload["task_name"]
    assert [e.position for e in context.ui_log_entries] == list(
        range(len(valid_recovery_payload["ui_log"]))
    )
