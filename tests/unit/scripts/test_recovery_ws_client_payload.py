"""What the reference client puts in the payload it sends first."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_tools.utils import CONTINUATION_STATE_KEY, Continuation
from database.agent_graphs.runner import NodeRun
from database.agents.behaviours import AgentBehaviour
from database.agents.models import Agent
from scripts.recovery_ws_client.payloads import load_payload_by_id
from templates.gateway import ResponseToRPA
from templates.recovery_payload import RecoveryPayload

PAYLOAD: dict[str, Any] = {"process_name": "Approve", "model": "<process/>"}


@pytest.fixture
def runner_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # pyautogui needs a display; the payload doesn't.
    for name in ("pyautogui", "pyperclip"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    for name in [m for m in sys.modules if m.startswith("scripts.recovery_ws_client")]:
        monkeypatch.delitem(sys.modules, name)
    return importlib.import_module("scripts.recovery_ws_client.runner")


def _runner(
    runner_module: ModuleType,
    *,
    eval_mode: bool,
    task: str,
    payload: dict[str, Any] = PAYLOAD,
) -> Any:
    from scripts.recovery_ws_client.config import ClientConfig

    config = ClientConfig(
        ws_url="ws://localhost",
        robot_key="key",
        agent_id="agent",
        payload_file=Path("payloads.json"),
        payload_id=0,
        recovery_task=task,
        eval=eval_mode,
    )
    return runner_module.RecoveryWsRunner(config, dict(payload))


def _unversioned(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload without its Contract version, which its own test covers."""
    return {k: v for k, v in payload.items() if k != "contract_version"}


def test_eval_mode_sends_the_recovery_task_in_the_payload(
    runner_module: ModuleType,
) -> None:
    runner = _runner(runner_module, eval_mode=True, task="Approve the request")

    assert _unversioned(runner.initial_payload()) == PAYLOAD | {
        "recovery_task": "Approve the request"
    }


@pytest.mark.parametrize(("eval_mode", "task"), [(False, "Approve"), (True, "")])
def test_payload_has_no_recovery_task_otherwise(
    runner_module: ModuleType, eval_mode: bool, task: str
) -> None:
    runner = _runner(runner_module, eval_mode=eval_mode, task=task)

    assert _unversioned(runner.initial_payload()) == PAYLOAD


@pytest.mark.parametrize(
    "catalog_payload", [PAYLOAD, PAYLOAD | {"contract_version": 1}]
)
def test_payload_speaks_contract_version_3_whatever_the_catalog_holds(
    runner_module: ModuleType, catalog_payload: dict[str, Any]
) -> None:
    runner = _runner(runner_module, eval_mode=False, task="", payload=catalog_payload)

    assert runner.initial_payload()["contract_version"] == 3


CATALOG = Path(__file__).parents[3] / "scripts" / "data" / "payloads.json"
ROBOT_KEY_RAW = "test-robot-key-reference-client-0001"


def _stored_recoveries() -> list[Any]:
    """Every entry of the catalog, in file order (ids repeat, so not by id)."""
    return [
        pytest.param(entry["payload"], id=f"{position}-id{entry['id']}")
        for position, entry in enumerate(json.loads(CATALOG.read_text("utf-8")))
    ]


@pytest.mark.parametrize("stored", _stored_recoveries())
def test_every_stored_recovery_is_sent_as_a_valid_payload(
    runner_module: ModuleType, stored: dict[str, Any]
) -> None:
    runner = _runner(runner_module, eval_mode=False, task="", payload=stored)

    _ = RecoveryPayload.model_validate(runner.initial_payload())


def test_the_server_accepts_a_stored_recovery_and_answers_done(
    runner_module: ModuleType,
    client: TestClient,
    make_robot_key: Callable[..., Any],
    gateway_agent: Agent,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _continue(_self: Any, invocation_state: Any, _input_map: Any) -> NodeRun:
        invocation_state[CONTINUATION_STATE_KEY] = Continuation(
            continue_from_task_id="click_submit"
        )
        return NodeRun(output=ResponseToRPA(success=True))

    monkeypatch.setattr(AgentBehaviour, "run_node", _continue, raising=True)
    _ = make_robot_key(name="Reference", enabled=True, key_raw=ROBOT_KEY_RAW)
    stored = load_payload_by_id(CATALOG, 1)
    runner = _runner(runner_module, eval_mode=False, task="", payload=stored)

    with client.websocket_connect(
        "/recovery/robot_exception/ws", headers={"X-ROBOT-KEY": ROBOT_KEY_RAW}
    ) as ws:
        ws.send_json(runner.initial_payload())
        message = ws.receive_json()

    assert message["type"] == "done", message
    assert message["content"]["continue_from_task_id"] == "click_submit"
