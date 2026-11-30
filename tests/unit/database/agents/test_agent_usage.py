"""Token accounting of ``Agent.__call__`` across its two Strands invocations."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, override

import pytest
from pydantic import BaseModel
from strands.hooks import HookProvider, HookRegistry

import database.agents.models as agent_models
from agent_tools.hooks import AgentLoggingHook
from database.agents.models import Agent, Argument
from database.provider.models import Router
from tests.unit.shared.scripted_model import ScriptedModel, ToolCall, Turn


class _Report(BaseModel):
    done: bool


def _usage_event(caplog: pytest.LogCaptureFixture) -> dict[str, Any]:
    [usage] = [
        r for r in caplog.records if vars(r).get("otel.event.name") == "agent.usage"
    ]
    return vars(usage)


@pytest.fixture
def run_agent(
    make_agent: Callable[..., Agent],
    mock_router: Router,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> Callable[..., Any]:
    """Run ``Agent.__call__`` on a real Strands agent whose model plays ``turns``."""

    async def _no_screenshot(_websocket: object) -> bytes:
        return b""

    monkeypatch.setattr(agent_models, "screenshot_bytes", _no_screenshot)
    monkeypatch.setattr(Agent, "get_pydantic_response_model", lambda _self: _Report)

    async def cost(_self: Router, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * 0.001 + output_tokens * 0.01

    monkeypatch.setattr(Router, "get_conversation_cost", cost)
    # The logging hooks write audit rows to Postgres; this test is about tokens.
    monkeypatch.setattr(Agent, "get_logging_hooks", lambda _self, _state: [])
    caplog.set_level(logging.INFO)
    # Strands rejects a blank prompt, and the instruction lists the arguments.
    task = Argument(name="task", description="Task", type="str", json_type="string")
    agent = make_agent(router=mock_router, arguments=[task])

    async def _run(*turns: Turn) -> tuple[Any, ScriptedModel]:
        model = ScriptedModel(*turns, usage=(100, 10))
        monkeypatch.setattr(Router, "get_model", lambda _self: model)
        result = await agent({"websocket": None}, task="Recover the robot")
        return result, model

    return _run


@pytest.mark.asyncio
async def test_usage_sums_both_invocations(
    run_agent: Callable[..., Any], caplog: pytest.LogCaptureFixture
) -> None:
    # First invocation answers in text, the second fills the report.
    result, model = await run_agent(
        "Looked at the robot.", ToolCall("_Report", {"done": True})
    )

    assert result == {"done": True}
    assert model.calls >= 2
    usage = _usage_event(caplog)
    assert usage["gen_ai.usage.input_tokens"] == 100 * model.calls
    assert usage["gen_ai.usage.output_tokens"] == 10 * model.calls
    assert usage["agent.cost"] == pytest.approx(0.2 * model.calls)


@pytest.mark.asyncio
async def test_usage_is_reported_when_the_second_invocation_fails(
    run_agent: Callable[..., Any], caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(RuntimeError):
        await run_agent("Looked at the robot.", RuntimeError("model unavailable"))

    # Tokens of the first invocation are still accounted for.
    assert _usage_event(caplog)["gen_ai.usage.input_tokens"] == 100


class _RecordingTraceHook(AgentLoggingHook):
    """An agent logging hook that records trace updates instead of writing rows."""

    def __init__(self) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.trace_updates: list[tuple[bool, float]] = []

    @override
    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        return None

    @override
    def update_trace(self, finished: bool = False, cost: float = 0.0) -> None:
        self.trace_updates.append((finished, cost))


@pytest.mark.asyncio
async def test_a_run_cancelled_while_pricing_still_finishes_its_trace(
    run_agent: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pricing = asyncio.Event()

    async def price_forever(_self: Router, _input: int, _output: int) -> float:
        pricing.set()
        _ = await asyncio.Event().wait()
        return 0.0

    hook = _RecordingTraceHook()
    hooks: list[HookProvider] = [hook]
    monkeypatch.setattr(Router, "get_conversation_cost", price_forever)
    monkeypatch.setattr(Agent, "get_logging_hooks", lambda _self, _state: hooks)
    recording = asyncio.create_task(
        run_agent("Looked at the robot.", ToolCall("_Report", {"done": True}))
    )
    _ = await pricing.wait()

    _ = recording.cancel()

    with pytest.raises(asyncio.CancelledError):
        await recording
    assert hook.trace_updates == [(True, -1.0)]
