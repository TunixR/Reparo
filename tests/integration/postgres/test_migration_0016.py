"""Migration 0016 moves a database seeded with Contract version 2 data to version 3's names.

Each test migrates a scratch database of its own (``scratch_url``), so the framework's
database is never touched.
"""

from __future__ import annotations

import importlib.util
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, inspect, text

from database.populators.agents import CONFIG_PATH, DEFAULT_PROMPTS_DIR
from tests.integration.postgres.scratch import connect

VERSIONS = Path(__file__).parents[3] / "migrations" / "versions"
GATEWAY = "Gateway Orchestrator"
RECOVERY_INFERER = "Recovery Inferer"
CONTINUATION_INFERER = "Continuation Inferer"
CUSTOM = "Custom Agent"
CUSTOM_PROMPT = (
    "Read `task_name` and each entry's `model_event_id`. Stop when"
    " `continue_from_model_event_id=null` and `failed_model_event_id=x`."
)
# An agent of the Administrator's own that already has the new names next to the old.
BOTH = "Both Names Agent"
BOTH_OUTPUT_MODEL: dict[str, Any] = {
    "name": "BothNames",
    "description": "d",
    "fields": [
        {"name": "failed_model_event_id", "type": "str | None", "description": "Old."},
        {"name": "failed_task_id", "type": "str | None", "description": "New."},
    ],
}

# A payload as a version 2 robot sent it; it must stay exactly as sent.
V2_PAYLOAD: dict[str, Any] = {
    "contract_version": 2,
    "task_name": "Approve spending",
    "platform": "playwright",
    "os": "linux",
    "variables": {},
    "ui_log": [
        {
            "case_id": "1",
            "activity_id": None,
            "activity_name": None,
            "event_id": "0",
            "event_name": "Open the request",
            "model_event_id": "open_request",
            "action_type": "click",
            "application": "Spending",
            "input": None,
            "ui_element_target": None,
            "timestamp": "2026-12-01T10:00:00",
            "previous_state": None,
            "current_state": None,
        }
    ],
    "errored_act": {
        "case_id": "1",
        "activity_id": None,
        "activity_name": None,
        "event_id": "1",
        "event_name": "Click Approve",
        "model_event_id": "click_approve",
        "action_type": "click",
        "application": "Spending",
        "input": None,
        "error_code": "E404",
        "error_description": "Approve not found",
    },
    "model": "<process/>",
}


def _migration(name: str) -> ModuleType:
    """A migration module, for the definitions it froze."""
    (path,) = VERSIONS.glob(f"{name}_*.py")
    spec = importlib.util.spec_from_file_location(f"migration_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seeds() -> dict[str, dict[str, Any]]:
    """Today's seeded agents, by name."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {agent["name"]: agent for agent in config["agents"]}


def _seed_prompt(name: str) -> str:
    return (DEFAULT_PROMPTS_DIR / _seeds()[name]["prompt_file"]).read_text(
        encoding="utf-8"
    )


def _insert_agent(
    connection: Connection,
    router_id: uuid.UUID,
    name: str,
    prompt: str,
    arguments: list[dict[str, Any]],
    output_model: dict[str, Any] | None,
) -> uuid.UUID:
    agent_id = uuid.uuid4()
    _ = connection.execute(
        text(
            "INSERT INTO agent (id, name, description, prompt, input_type, enabled,"
            " router_id, created_at, updated_at, type, arguments, output_model)"
            " VALUES (:id, :name, 'd', :prompt, 'TEXT', true, :router_id, :now, :now,"
            " 'Agent', CAST(:arguments AS jsonb), CAST(:output_model AS jsonb))"
        ),
        {
            "id": agent_id,
            "name": name,
            "prompt": prompt,
            "router_id": router_id,
            "now": datetime.now(UTC),
            "arguments": json.dumps(arguments),
            "output_model": json.dumps(output_model),
        },
    )
    return agent_id


def _seed_version_2(url: str) -> uuid.UUID:
    """The seeded agents as 0008 froze them, a custom agent, a graph binding their old
    names, and a stored recovery; returns the recovery's exception id."""
    v2 = _migration("0008")
    now = datetime.now(UTC)
    with connect(url) as connection:
        router_id = uuid.uuid4()
        _ = connection.execute(
            text(
                "INSERT INTO router (id, api_key, model_name, api_endpoint,"
                " provider_type, capabilities, created_at, updated_at) VALUES"
                " (:id, '', 'm', 'http://x', 'OPENAI', '{}'::jsonb, :now, :now)"
            ),
            {"id": router_id, "now": now},
        )
        gateway = _insert_agent(
            connection,
            router_id,
            GATEWAY,
            v2.GATEWAY_PROMPT,
            v2.RECOVERY_INFERER_ARGUMENTS,
            v2.GATEWAY_OUTPUT_MODEL,
        )
        inferer = _insert_agent(
            connection,
            router_id,
            RECOVERY_INFERER,
            v2.RECOVERY_INFERER_PROMPT,
            v2.RECOVERY_INFERER_ARGUMENTS,
            v2.RECOVERY_INFERER_OUTPUT_MODEL,
        )
        _ = _insert_agent(
            connection,
            router_id,
            CONTINUATION_INFERER,
            v2.CONTINUATION_INFERER_PROMPT,
            v2.CONTINUATION_INFERER_ARGUMENTS,
            v2.CONTINUATION_INFERER_OUTPUT_MODEL,
        )
        custom = _insert_agent(
            connection,
            router_id,
            CUSTOM,
            CUSTOM_PROMPT,
            [
                {"name": "task_name", "type": "str", "description": "Process."},
                {"name": "failed_task", "type": "str | None", "description": "Task."},
            ],
            None,
        )
        both = _insert_agent(
            connection,
            router_id,
            BOTH,
            "Both.",
            [
                {"name": "task_name", "type": "str", "description": "Old."},
                {"name": "process_name", "type": "str", "description": "New."},
            ],
            BOTH_OUTPUT_MODEL,
        )

        graph_id = uuid.uuid4()
        _ = connection.execute(
            text(
                "INSERT INTO agentgraph (id, name, description, enabled,"
                " is_default_recovery, created_at, updated_at) VALUES"
                " (:id, 'Custom', 'd', false, false, :now, :now)"
            ),
            {"id": graph_id, "now": now},
        )
        nodes = {
            "gateway": (gateway, {}),
            "inferer": (inferer, {}),
            "custom": (
                custom,
                {
                    "task_name": "recovery.task_name",
                    "failed_task": "inferer.failed_model_event_id",
                },
            ),
            "both": (
                both,
                {
                    "task_name": "recovery.task_name",
                    "process_name": "recovery.task_name",
                },
            ),
        }
        node_ids: dict[str, uuid.UUID] = {}
        for key, (agent_id, input_map) in nodes.items():
            node_ids[key] = uuid.uuid4()
            _ = connection.execute(
                text(
                    "INSERT INTO agentgraphnode (id, agent_graph_id, key, agent_id,"
                    " is_entry, input_map) VALUES (:id, :graph, :key, :agent,"
                    " :entry, CAST(:input_map AS jsonb))"
                ),
                {
                    "id": node_ids[key],
                    "graph": graph_id,
                    "key": key,
                    "agent": agent_id,
                    "entry": key == "gateway",
                    "input_map": json.dumps(input_map),
                },
            )
        conditions = {
            "inferer": {
                "all": [
                    {"field": "failed_model_event_id", "op": "not_null"},
                    {"not": {"field": "loop_passes", "op": "eq", "value": []}},
                ]
            },
            "both": {"field": "failed_model_event_id", "op": "not_null"},
        }
        for source, condition in conditions.items():
            _ = connection.execute(
                text(
                    "INSERT INTO agentgraphedge (id, agent_graph_id, source_node_id,"
                    " target_node_id, priority, condition) VALUES (:id, :graph,"
                    " :source, :target, 0, CAST(:condition AS jsonb))"
                ),
                {
                    "id": uuid.uuid4(),
                    "graph": graph_id,
                    "source": node_ids[source],
                    "target": node_ids["custom"],
                    "condition": json.dumps(condition),
                },
            )

        exception_id = uuid.uuid4()
        _ = connection.execute(
            text(
                "INSERT INTO robotexception (id, exception_details, infered_success,"
                " reported_success, created_at) VALUES (:id,"
                " CAST(:details AS jsonb), false, false, :now)"
            ),
            {"id": exception_id, "details": json.dumps(V2_PAYLOAD), "now": now},
        )
        context_id = uuid.uuid4()
        _ = connection.execute(
            text(
                "INSERT INTO recoverycontext (id, robot_exception_id, task_name,"
                " platform, os, variables, model, capabilities) VALUES (:id,"
                " :exception, :task_name, 'playwright', 'linux', '{}'::jsonb,"
                " '<process/>', '{}'::jsonb)"
            ),
            {
                "id": context_id,
                "exception": exception_id,
                "task_name": V2_PAYLOAD["task_name"],
            },
        )
        _ = connection.execute(
            text(
                "INSERT INTO recoveryuilogentry (id, recovery_context_id, position,"
                " case_id, event_id, model_event_id, action_type, timestamp) VALUES"
                " (:id, :context, 0, '1', '0', 'open_request', 'click', 't')"
            ),
            {"id": uuid.uuid4(), "context": context_id},
        )
        _ = connection.execute(
            text(
                "INSERT INTO recoveryerroredactivity (id, recovery_context_id,"
                " case_id, event_id, model_event_id, action_type, error_code,"
                " error_description) VALUES (:id, :context, '1', '1', 'click_approve',"
                " 'click', 'E404', 'Approve not found')"
            ),
            {"id": uuid.uuid4(), "context": context_id},
        )
    return exception_id


def _agents(connection: Connection) -> dict[str, dict[str, Any]]:
    rows = connection.execute(text("SELECT * FROM agent")).mappings().all()
    return {row["name"]: dict(row) for row in rows}


def _input_maps(connection: Connection) -> dict[str, dict[str, str]]:
    """Each node's input map, by node key."""
    return dict(
        connection.execute(text("SELECT key, input_map FROM agentgraphnode"))
        .tuples()
        .all()
    )


def _conditions(connection: Connection) -> dict[str, Any]:
    """Each edge's condition, by the key of the node it leaves."""
    return dict(
        connection.execute(
            text(
                "SELECT node.key, edge.condition FROM agentgraphedge AS edge"
                " JOIN agentgraphnode AS node ON node.id = edge.source_node_id"
            )
        )
        .tuples()
        .all()
    )


def _columns(url: str, table: str) -> set[str]:
    with connect(url) as connection:
        return {column["name"] for column in inspect(connection).get_columns(table)}


def test_upgrade_moves_version_2_data_to_version_3_names(
    scratch_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0015")
    exception_id = _seed_version_2(scratch_url)

    command.upgrade(alembic_config, "0016")

    assert {"process_name"} <= _columns(scratch_url, "recoverycontext")
    assert "task_name" not in _columns(scratch_url, "recoverycontext")
    for table in ("recoveryuilogentry", "recoveryerroredactivity"):
        assert "task_id" in _columns(scratch_url, table)
        assert "model_event_id" not in _columns(scratch_url, table)
    with connect(scratch_url) as connection:
        assert (
            connection.execute(
                text("SELECT process_name FROM recoverycontext")
            ).scalar_one()
            == "Approve spending"
        )
        assert (
            connection.execute(
                text("SELECT task_id FROM recoveryuilogentry")
            ).scalar_one()
            == "open_request"
        )
        assert (
            connection.execute(
                text("SELECT task_id FROM recoveryerroredactivity")
            ).scalar_one()
            == "click_approve"
        )
        details = connection.execute(
            text("SELECT exception_details FROM robotexception WHERE id = :id"),
            {"id": exception_id},
        ).scalar_one()
        agents = _agents(connection)
        input_maps = _input_maps(connection)
        conditions = _conditions(connection)

    # The payload stays as the robot sent it.
    assert details == V2_PAYLOAD

    # The seeded agents read and write version 3's names, as today's seeds do.
    seeds = _seeds()
    for name in (GATEWAY, RECOVERY_INFERER, CONTINUATION_INFERER):
        assert agents[name]["prompt"] == _seed_prompt(name), name
    assert agents[RECOVERY_INFERER]["arguments"] == seeds[RECOVERY_INFERER]["arguments"]
    assert (
        agents[RECOVERY_INFERER]["output_model"]
        == seeds[RECOVERY_INFERER]["output_model"]
    )
    assert (
        agents[CONTINUATION_INFERER]["arguments"]
        == seeds[CONTINUATION_INFERER]["arguments"]
    )

    # An agent of the Administrator's own is renamed, and its prompt's field names too.
    assert [field["name"] for field in agents[CUSTOM]["arguments"]] == [
        "process_name",
        "failed_task",
    ]
    assert agents[CUSTOM]["prompt"] == (
        "Read `process_name` and each entry's `task_id`. Stop when"
        " `continue_from_task_id=null` and `failed_task_id=x`."
    )
    assert input_maps["custom"] == {
        "process_name": "recovery.process_name",
        "failed_task": "inferer.failed_task_id",
    }
    assert conditions["inferer"] == {
        "all": [
            {"field": "failed_task_id", "op": "not_null"},
            {"not": {"field": "loop_passes", "op": "eq", "value": []}},
        ]
    }

    # An agent that already has a new name keeps its old field, and what binds it.
    assert agents[BOTH]["arguments"][0]["name"] == "task_name"
    assert agents[BOTH]["output_model"] == BOTH_OUTPUT_MODEL
    assert input_maps["both"] == {
        "task_name": "recovery.process_name",
        "process_name": "recovery.process_name",
    }
    assert conditions["both"] == {"field": "failed_model_event_id", "op": "not_null"}


def test_downgrade_restores_version_2_names(
    scratch_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0015")
    _ = _seed_version_2(scratch_url)
    command.upgrade(alembic_config, "0016")

    command.downgrade(alembic_config, "0015")

    assert "task_name" in _columns(scratch_url, "recoverycontext")
    assert "model_event_id" in _columns(scratch_url, "recoveryuilogentry")
    with connect(scratch_url) as connection:
        agents = _agents(connection)
        input_maps = _input_maps(connection)
    assert [field["name"] for field in agents[CUSTOM]["arguments"]] == [
        "task_name",
        "failed_task",
    ]
    assert [
        field["name"] for field in agents[RECOVERY_INFERER]["output_model"]["fields"]
    ][1] == "failed_model_event_id"
    assert input_maps["custom"] == {
        "task_name": "recovery.task_name",
        "failed_task": "inferer.failed_model_event_id",
    }
    assert input_maps["both"] == {
        "task_name": "recovery.task_name",
        "process_name": "recovery.task_name",
    }
    # `continue_from_task_id=` reads back as the `set_continuation` parameter of
    # version 2, which the seeded prompts use.
    assert agents[CUSTOM]["prompt"] == (
        "Read `task_name` and each entry's `model_event_id`. Stop when"
        " `model_event_id=null` and `failed_model_event_id=x`."
    )
