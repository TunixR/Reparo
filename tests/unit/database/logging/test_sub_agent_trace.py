from collections.abc import Callable
from uuid import uuid4

import pytest
from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from database.agents.models import Agent
from database.logging.models import AgentTrace, SubAgentTrace


@pytest.fixture
def traces(
    mock_agent: Agent, make_agent_trace: Callable[..., AgentTrace]
) -> list[AgentTrace]:
    return [make_agent_trace(agent=mock_agent) for _ in range(3)]


def test_a_trace_cannot_have_two_parents(
    session: Session,
    traces: list[AgentTrace],
    make_sub_agent_trace: Callable[..., SubAgentTrace],
):
    first, second, child = traces
    _ = make_sub_agent_trace(parent=first, child=child)

    session.add(SubAgentTrace(parent_trace_id=second.id, child_trace_id=child.id))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_a_link_can_move_to_another_parent(
    session: Session,
    traces: list[AgentTrace],
    make_sub_agent_trace: Callable[..., SubAgentTrace],
):
    first, second, child = traces
    link = make_sub_agent_trace(parent=first, child=child)

    link.parent_trace_id = second.id
    session.add(link)
    session.commit()

    session.expire_all()
    assert session.get_one(SubAgentTrace, link.id).parent_trace_id == second.id


def test_the_database_rejects_a_trace_as_its_own_sub_trace(
    session: Session, traces: list[AgentTrace]
):
    trace = traces[0]

    # A plain insert, past the model's own check, as any other writer could send.
    with pytest.raises(IntegrityError):
        _ = session.exec(
            insert(SubAgentTrace).values(
                id=uuid4(), parent_trace_id=trace.id, child_trace_id=trace.id
            )
        )
    session.rollback()
