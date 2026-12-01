from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import Engine
from sqlmodel import Session, select
from strands.types.content import ContentBlock

from agent_tools.hooks import AgentLoggingHook
from database.logging.models import AgentTrace, GUITrace, SubAgentTrace
from tests.unit.agent_tools._shared.fakes import (
    FakeBeforeInvocationEvent,
    FakeMessageAddedEvent,
    FakeRegistry,
    is_bound_method_of,
)
from tests.unit.shared.sql_statements import recorded_statements, touching

pytestmark = pytest.mark.usefixtures("app_engine")


def _stored_trace(engine: Engine, trace_id: UUID) -> AgentTrace | None:
    with Session(engine) as session:
        return session.get(AgentTrace, trace_id)


def _stored_gui_traces(engine: Engine, agent_trace_id: UUID) -> list[GUITrace]:
    with Session(engine) as session:
        return list(
            session.exec(
                select(GUITrace).where(GUITrace.agent_trace_id == agent_trace_id)
            ).unique()
        )


# ---------------------------------------------------------------------------
# register_hooks
# ---------------------------------------------------------------------------


def test_register_hooks_adds_callbacks():
    registry = FakeRegistry()
    hook = AgentLoggingHook(agent_id=uuid4(), invocation_state={})

    hook.register_hooks(registry)  # pyright: ignore[reportArgumentType]

    # Should have registered two callbacks
    assert len(registry.callbacks) == 2

    registered_methods = {cb.__name__ for _, cb in registry.callbacks}
    assert "log_start" in registered_methods
    assert "log_message" in registered_methods

    for _, cb in registry.callbacks:
        assert is_bound_method_of(hook, cb)


# ---------------------------------------------------------------------------
# log_start
# ---------------------------------------------------------------------------


def test_log_start_links_the_current_span_to_the_agent_trace():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent_id = uuid4()
    hook = AgentLoggingHook(agent_id=agent_id, invocation_state={})

    with provider.get_tracer("tests").start_as_current_span("invoke_agent"):
        hook.log_start(FakeBeforeInvocationEvent())
    provider.shutdown()

    [span] = exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes["agent.id"] == str(agent_id)
    assert span.attributes["agent_trace.id"] == str(hook.agent_trace_id)


def test_log_start_creates_agent_trace(engine: Engine):
    agent_id = uuid4()
    inputs = {"task": "do something"}
    hook = AgentLoggingHook(agent_id=agent_id, invocation_state={"inputs": inputs})

    evt = FakeBeforeInvocationEvent()
    hook.log_start(evt)

    # An AgentTrace must be stored with the generated agent_trace_id
    trace = _stored_trace(engine, hook.agent_trace_id)
    assert isinstance(trace, AgentTrace)
    assert trace.id == hook.agent_trace_id
    assert trace.agent_id == agent_id
    assert trace.inputs == inputs


def test_log_start_creates_subagent_when_parent_id(engine: Engine):
    parent_id = uuid4()
    hook = AgentLoggingHook(
        agent_id=uuid4(), invocation_state={"inputs": {}}, parent_trace_id=parent_id
    )

    hook.log_start(FakeBeforeInvocationEvent())

    assert isinstance(_stored_trace(engine, hook.agent_trace_id), AgentTrace)
    with Session(engine) as session:
        [sub] = session.exec(
            select(SubAgentTrace).where(
                SubAgentTrace.child_trace_id == hook.agent_trace_id
            )
        ).unique()
    assert sub.parent_trace_id == parent_id


# ---------------------------------------------------------------------------
# log_message and update_trace
# ---------------------------------------------------------------------------


def test_log_message_updates_trace_output_and_finished(engine: Engine):
    hook = AgentLoggingHook(agent_id=uuid4(), invocation_state={"inputs": {}})
    hook.log_start(FakeBeforeInvocationEvent())

    hook.log_message(FakeMessageAddedEvent("assistant", [{"text": "Hello"}]))
    hook.log_message(FakeMessageAddedEvent("user", [{"text": "Hi!"}]))

    trace = _stored_trace(engine, hook.agent_trace_id)
    assert isinstance(trace, AgentTrace)
    assert trace.messages == hook.messages
    assert [m["content"] for m in trace.messages or []] == [
        [{"text": "Hello"}],
        [{"text": "Hi!"}],
    ]
    assert trace.finished_at is None

    hook.update_trace(finished=True, cost=0.25)

    trace = _stored_trace(engine, hook.agent_trace_id)
    assert isinstance(trace, AgentTrace)
    assert trace.finished_at is not None
    assert trace.cost == 0.25
    assert trace.messages == hook.messages


def test_each_message_is_one_update_and_no_select(engine: Engine):
    hook = AgentLoggingHook(agent_id=uuid4(), invocation_state={"inputs": {}})
    hook.log_start(FakeBeforeInvocationEvent())

    with recorded_statements(engine) as statements:
        for n in range(5):
            hook.log_message(FakeMessageAddedEvent("user", [{"text": str(n)}]))
        hook.update_trace(finished=True)

    assert touching(statements, "SELECT", "agenttrace") == []
    assert len(touching(statements, "UPDATE", "agenttrace")) == 6
    assert len(statements) == 6


def test_update_trace_without_its_trace_raises():
    hook = AgentLoggingHook(agent_id=uuid4(), invocation_state={})

    with pytest.raises(LookupError, match="not found"):
        hook.update_trace()


# ---------------------------------------------------------------------------
# register_gui_trace
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_gui_trace_raises_for_non_gui_agent():
    hook = AgentLoggingHook(agent_id=uuid4(), invocation_state={}, is_gui_agent=False)

    with pytest.raises(RuntimeError):
        await hook.register_gui_trace(
            action_type="click",
            action_content={"x": 10, "y": 20},
            screenshot_bytes=b"\x89PNG",
            success=True,
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
        )


@pytest.mark.asyncio
async def test_register_gui_trace_saves_gui_entry_when_gui_agent(engine: Engine):
    hook = AgentLoggingHook(agent_id=uuid4(), invocation_state={}, is_gui_agent=True)

    await hook.register_gui_trace(
        action_type="click",
        action_content={"x": 10, "y": 20},
        screenshot_bytes=b"\x89PNG",
        success=True,
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
    )

    [gui] = _stored_gui_traces(engine, hook.agent_trace_id)
    assert gui.agent_trace_id == hook.agent_trace_id
    assert gui.action_type == "click"
    assert gui.action_content == {"x": 10, "y": 20}
    assert gui.success is True


@pytest.mark.asyncio
async def test_register_gui_trace_fills_the_pending_image(engine: Engine):
    hook = AgentLoggingHook(
        agent_id=uuid4(), invocation_state={"inputs": {}}, is_gui_agent=True
    )
    hook.log_start(FakeBeforeInvocationEvent())
    hook.log_message(
        FakeMessageAddedEvent(
            "user", [{"image": {"format": "jpeg", "source": {"bytes": b"..."}}}]
        )
    )

    await hook.register_gui_trace(
        action_type="click",
        action_content={},
        screenshot_bytes=b"\x89PNG",
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
    )

    [gui] = _stored_gui_traces(engine, hook.agent_trace_id)
    [part] = hook.messages[-1]["content"]
    assert part["image"] == {"uuid": str(gui.screenshot_key)}
    trace = _stored_trace(engine, hook.agent_trace_id)
    assert isinstance(trace, AgentTrace)
    assert trace.messages == hook.messages


def _screenshot_result(tool_use_id: str) -> ContentBlock:
    """A GUI tool's result, as it is logged: the screenshot taken after the action."""
    return {
        "toolResult": {
            "toolUseId": tool_use_id,
            "status": "success",
            "content": [{"image": {"format": "jpeg", "source": {"bytes": b"..."}}}],
        }
    }


async def _register_gui_trace(hook: AgentLoggingHook, action_type: str) -> None:
    await hook.register_gui_trace(
        action_type=action_type,
        action_content={},
        screenshot_bytes=b"\x89PNG",
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
    )


@pytest.mark.asyncio
async def test_the_final_step_links_and_saves_the_last_screenshot(engine: Engine):
    hook = AgentLoggingHook(
        agent_id=uuid4(), invocation_state={"inputs": {}}, is_gui_agent=True
    )
    hook.log_start(FakeBeforeInvocationEvent())
    hook.log_message(FakeMessageAddedEvent("user", [_screenshot_result("click-1")]))

    # The run ends with the `finished` tool: no message follows its GUI trace.
    await _register_gui_trace(hook, "finished")

    [gui] = _stored_gui_traces(engine, hook.agent_trace_id)
    trace = _stored_trace(engine, hook.agent_trace_id)
    assert isinstance(trace, AgentTrace)
    [part] = (trace.messages or [])[-1]["content"]
    assert part["toolResult"]["content"] == [
        {"image": {"uuid": str(gui.screenshot_key)}}
    ]


@pytest.mark.asyncio
async def test_a_screenshot_already_linked_keeps_its_gui_trace(engine: Engine):
    hook = AgentLoggingHook(
        agent_id=uuid4(), invocation_state={"inputs": {}}, is_gui_agent=True
    )
    hook.log_start(FakeBeforeInvocationEvent())
    hook.log_message(FakeMessageAddedEvent("user", [_screenshot_result("click-1")]))
    await _register_gui_trace(hook, "click")
    [first] = _stored_gui_traces(engine, hook.agent_trace_id)

    # A failed action returns no screenshot, so the next step finds none pending.
    await _register_gui_trace(hook, "click")

    [part] = hook.messages[-1]["content"]
    assert part["toolResult"]["content"] == [
        {"image": {"uuid": str(first.screenshot_key)}}
    ]


@pytest.mark.asyncio
async def test_a_gui_step_is_one_insert_and_one_trace_update(engine: Engine):
    hook = AgentLoggingHook(
        agent_id=uuid4(), invocation_state={"inputs": {}}, is_gui_agent=True
    )
    hook.log_start(FakeBeforeInvocationEvent())
    hook.log_message(
        FakeMessageAddedEvent(
            "user", [{"image": {"format": "jpeg", "source": {"bytes": b"..."}}}]
        )
    )

    with recorded_statements(engine) as statements:
        await hook.register_gui_trace(
            action_type="click",
            action_content={},
            screenshot_bytes=b"\x89PNG",
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
        )

    assert touching(statements, "SELECT") == []
    assert len(touching(statements, "INSERT", "guitrace")) == 1
    assert len(touching(statements, "UPDATE", "agenttrace")) == 1
