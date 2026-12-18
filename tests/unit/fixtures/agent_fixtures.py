"""
Agent fixtures for unit tests.
"""

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from sqlmodel import Session

import database.agents.behaviours.default as default_behaviour
from database.agent_graphs.runner import AGENT_GRAPH_CONTEXT_KEY, AgentGraphContext
from database.agents.behaviours import DefaultAgent, behaviour_of
from database.agents.models import Agent, AgentType, SubAgent
from database.agents.specs import FieldSpec, OutputModelSpec, build_output_model
from database.provider.models import Router
from tests.unit.fixtures.agent_graph_fixtures import MakeAgentGraph, Node
from tests.unit.shared.scripted_model import ScriptedModel, Turn


@pytest.fixture
def make_agent(session: Session) -> Callable[..., Agent]:
    """Return a factory that persists an agent wired to the given router."""

    def _make_agent(
        *,
        router: Router,
        input_type: Agent.InputType = Agent.InputType.TEXT,
        name: str = "Test Agent",
        description: str = "A mock agent for testing.",
        prompt: str = "This is a test agent.",
        type: AgentType = AgentType.Agent,
        enabled: bool = True,
        **overrides: Any,
    ) -> Agent:
        agent = Agent(
            id=uuid.uuid4(),
            name=name,
            prompt=prompt,
            input_type=input_type,
            description=description,
            router=router,
            router_id=router.id,
            enabled=enabled,
            type=type,
            **overrides,
        )
        session.add(agent)
        session.commit()
        session.refresh(agent)
        return agent

    return _make_agent


type LinkSubAgent = Callable[[uuid.UUID, uuid.UUID], uuid.UUID]
"""Persists a link from a parent agent to a child agent and returns its id."""


@pytest.fixture
def link_sub_agent(session: Session) -> LinkSubAgent:
    def _link(parent_id: uuid.UUID, child_id: uuid.UUID) -> uuid.UUID:
        link = SubAgent(parent_agent_id=parent_id, child_agent_id=child_id)
        session.add(link)
        session.commit()
        return link.id

    return _link


@pytest.fixture
def mock_agent(make_agent: Callable[..., Agent], mock_router: Router) -> Agent:
    """Create a mock Agent record for testing."""
    return make_agent(router=mock_router)


_RECOVERY_ARGUMENTS = (
    ("process_name", "str"),
    ("platform", "str"),
    ("os", "str"),
    ("variables", "dict"),
    ("ui_log", "list"),
    ("errored_act", "dict"),
    ("model", "str"),
)


def recovery_arguments() -> list[dict[str, Any]]:
    """The seeded gateway's arguments: the seven recovery inputs."""
    return [
        {"name": name, "type": type_, "description": name}
        for name, type_ in _RECOVERY_ARGUMENTS
    ]


@pytest.fixture
def gateway_agent(
    make_agent: Callable[..., Agent],
    mock_router: Router,
    make_agent_graph: MakeAgentGraph,
) -> Agent:
    """Create a Gateway Orchestrator agent, the one node of the default recovery graph."""
    gateway = make_agent(
        router=mock_router,
        name="Gateway Orchestrator",
        description="Routes recovery",
        prompt="prompt",
        type=AgentType.Agent,
        arguments=recovery_arguments(),
    )
    _ = make_agent_graph(Node("gateway", gateway))
    return gateway


type ScriptedAgent = Callable[..., tuple[Agent, ScriptedModel]]
"""Factory returned by ``scripted_agent``: turns in, the agent and its model out."""


SCRIPTED_REPORT = OutputModelSpec(
    name="ScriptedReport",
    description='Output of ``scripted_agent``; a ``ToolCall("ScriptedReport", ...)`` fills it.',
    fields=[FieldSpec(name="done", type="bool", description="Whether it is done.")],
)
ScriptedReport = build_output_model(SCRIPTED_REPORT)
"""The class ``scripted_agent`` reports, built from `SCRIPTED_REPORT`."""


@pytest.fixture
def scripted_agent(
    make_agent: Callable[..., Agent],
    mock_router: Router,
    monkeypatch: pytest.MonkeyPatch,
) -> ScriptedAgent:
    """Return a factory for a real agent whose model replays the given turns.

    The agent takes one ``task`` argument and answers with a ``ScriptedReport``.
    Its logging hooks and screenshots are disabled, so it runs without a robot.
    """

    async def _no_screenshot(_websocket: object) -> bytes:
        return b""

    monkeypatch.setattr(default_behaviour, "screenshot_bytes", _no_screenshot)
    # The logging hooks write audit rows outside the test session.
    monkeypatch.setattr(DefaultAgent, "logging_hooks", lambda _self, _state: [])
    # Strands rejects a blank prompt, and the instruction lists the arguments.
    task = FieldSpec(name="task", type="str", description="Task")
    agent = make_agent(
        router=mock_router,
        arguments=[task],
        output_model=SCRIPTED_REPORT,
    )

    def _scripted(
        *turns: Turn, usage: tuple[int, int] = (12, 4)
    ) -> tuple[Agent, ScriptedModel]:
        model = ScriptedModel(*turns, usage=usage)
        monkeypatch.setattr(Router, "get_model", lambda _self, **_params: model)
        return agent, model

    return _scripted


type EntryPoint = Callable[
    [Agent, dict[str, Any], dict[str, Any]], Awaitable[dict[str, Any]]
]
"""Runs an agent on a state and inputs and returns its structured output as a dict."""


def node_state(inputs: dict[str, Any], **state: Any) -> dict[str, Any]:
    """An invocation state whose graph context holds ``inputs`` as recovery inputs,
    so ``run_node`` binds them by name."""
    return with_graph_context(state, inputs)


def with_graph_context(state: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Put a graph context holding ``inputs`` into ``state`` itself, and return it."""
    state[AGENT_GRAPH_CONTEXT_KEY] = AgentGraphContext(recovery_inputs=inputs)
    return state


async def _via_call(
    agent: Agent, state: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    return await behaviour_of(agent)(invocation_state=state, **inputs)


async def _via_run_node(
    agent: Agent, state: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    return (
        await behaviour_of(agent).run_node(with_graph_context(state, inputs), {})
    ).output.model_dump()


@pytest.fixture(params=[_via_call, _via_run_node], ids=["__call__", "run_node"])
def entry_point(request: pytest.FixtureRequest) -> EntryPoint:
    """Each way to run an agent: standalone ``__call__`` and the graph's ``run_node``."""
    return request.param
