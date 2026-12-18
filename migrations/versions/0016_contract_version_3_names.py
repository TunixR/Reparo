"""contract version 3 names

Contract version 3 calls the node of a Process a Task and each performance of it an
Event (home's ADR 0005). Three wire fields were renamed: ``task_name`` is now
``process_name``, ``model_event_id`` is now ``task_id`` (in each UI log entry and the
errored activity), and ``done``'s ``continue_from_model_event_id`` is now
``continue_from_task_id``. This revision moves what the database stores to those names:

- the columns ``recoverycontext.task_name`` and ``model_event_id`` of
  ``recoveryuilogentry`` and ``recoveryerroredactivity`` are renamed;
- every agent's arguments and output fields named ``task_name``,
  ``failed_model_event_id`` or ``continue_from_model_event_id`` are renamed to
  ``process_name``, ``failed_task_id`` and ``continue_from_task_id``, unless the agent
  already has a field of the new name; the seeded descriptions of those fields, and of
  the fields that describe the model, get the seeds' new wording;
- every graph node's input map binds the new names, both as the argument it fills and as
  the ``recovery.<field>`` or ``<node>.<field>`` it reads, and every edge condition
  compares the new output field names; a field an agent keeps under its old name stays
  bound by that name;
- every agent's prompt has the old names, and the seeded sentences that explain them,
  replaced with the new ones. A seeded prompt becomes the new seed exactly; an edited one
  keeps its own wording around the renamed fields. ``model_event_id=`` is the
  ``set_continuation`` parameter, now ``continue_from_task_id``; any other
  ``model_event_id`` names a UI log entry's field, now ``task_id``.

The stored payloads (``robotexception.exception_details``) stay as the robot sent them,
and so do the copies of conditions kept with past agent graph traces. The definitions are
frozen below as they were when this revision was written.

The downgrade renames the columns, fields, bindings and conditions back, and turns the
seeded sentences and field names in the prompts back. It reads every
``continue_from_task_id=`` in a prompt as the ``set_continuation`` parameter, so it
becomes ``model_event_id=``.

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-18 10:00:00.000000

"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, NamedTuple

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import Connection

# revision identifiers, used by Alembic.
revision: str = "0016"
down_revision: str | Sequence[str] | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = [
    ("recoverycontext", "task_name", "process_name"),
    ("recoveryuilogentry", "model_event_id", "task_id"),
    ("recoveryerroredactivity", "model_event_id", "task_id"),
]

FIELDS = {
    "task_name": "process_name",
    "failed_model_event_id": "failed_task_id",
    "continue_from_model_event_id": "continue_from_task_id",
}

# Field descriptions, whole: the seeded ones that named the old fields or words.
DESCRIPTIONS = {
    "Name of the task being recovered.": "Name of the Process being recovered, which states its business objective.",
    "Execution platform where the task runs.": "Execution platform where the Process runs.",
    "Runtime variables relevant to the task.": "Runtime variables of the Process.",
    "Process model, in BPMN XML or another textual format, whose task ids are the model event ids that model_event_id refers to.": "Process model, in BPMN XML or another textual format, whose task ids are the Task ids that task_id refers to.",
    "The task id of `model` the failed activity performed; null when it can't be told.": "The Task id of the Task the Errored activity performed; null when it can't be told.",
    "The model event id (a task id of `model`) the robot runs next, as set with `set_continuation`; null when the process is finished or the recovery failed.": "The Task id of the Task the robot runs next, as set with `set_continuation`; null when the process is finished or the recovery failed.",
    "0-based passes of the loops enclosing that task, outermost first, as set with `set_continuation`; [] when there is none.": "0-based passes of the loops enclosing that Task, outermost first, as set with `set_continuation`; [] when there is none.",
}

# The seeded prompts' sentences that explain the old names, in the order they are
# replaced.
PROMPT_SENTENCES = [
    (
        "- `ui_log`: the robot's recent UI activities before the failure, oldest first.",
        "- `ui_log`: the Events the robot performed before the failure, oldest first.",
    ),
    (
        "- `errored_act`: the activity that failed,",
        "- `errored_act`: the Errored activity, the Event that failed,",
    ),
    (
        "- `task_name`: the business task the robot was running.",
        "- `process_name`: the name of the Process the robot was running, which states its business objective.",
    ),
    (
        "whose task ids are model event ids (`model_event_id` in `ui_log` and `errored_act`)",
        "whose task ids are Task ids (`task_id` in `ui_log` and `errored_act`)",
    ),
    ("whose task ids are model event ids.", "whose task ids are Task ids."),
    (
        "- A model event is a task defined in `model`; its model event id is the task's `id`, the same on every run and loop pass.",
        "- A Task is one BPMN task (or one node of an outline) in `model`; its Task id is its `id` there, the same on every run and loop pass.",
    ),
    (
        "- `event_id` (in `ui_log` and `errored_act`) only identifies an occurrence in this run, counting up. It is never a task of `model`.",
        "- Each `ui_log` entry, and `errored_act`, is an Event: one performance of a Task in this run. Its `event_id` only identifies that Event, counting up. It is never a Task id.",
    ),
    (
        "- `model_event_id` (nullable, in `ui_log` and `errored_act`) is the id of the task in `model` that the entry performed. Use it to find the model event an entry performed.",
        "- `task_id` (nullable, in `ui_log` and `errored_act`) is the Task id of the Task the Event performed. Use it to find the Task an Event performed.",
    ),
    ("- Only when `model_event_id` is missing,", "- Only when `task_id` is missing,"),
    ("per loop that encloses the event,", "per loop that encloses its Task,"),
    (
        "no suffix means the event is not inside a loop",
        "no suffix means the Task is not inside a loop",
    ),
    (
        "From `model`, `task_name` and `variables`",
        "From `model`, `process_name` and `variables`",
    ),
    (
        "The failed activity is only one step of `task_name`:",
        "The Errored activity is only one step of the business objective `process_name` states:",
    ),
    (
        "1. Does it name a target state of `task_name`'s current objective?",
        "1. Does it name a target state of the current objective of `process_name`?",
    ),
    (
        "- `failed_model_event_id`: the task id of `model` the failed activity performed, or null if it can't be told. Never a UI log `event_id`.",
        "- `failed_task_id`: the Task id of the Task `errored_act` performed, or null if it can't be told. Never a UI log `event_id`.",
    ),
    (
        "with its `model_event_id` (the task of `model` it performed) when the robot sent it.",
        "with its `task_id` (the Task of `model` it performed) when the robot sent it.",
    ),
    (
        "- otherwise pick the model event to run next from `model`, and call it with that task's id as `model_event_id`, exactly as `model` writes it (e.g. the `id` attribute of a BPMN task), and one 0-based pass per loop enclosing that task, outermost first (`[]` when it is in no loop).",
        "- otherwise pick the Task to run next from `model`, and call it with its Task id as `continue_from_task_id`, exactly as `model` writes it (e.g. the `id` attribute of a BPMN task), and one 0-based pass per loop enclosing that Task, outermost first (`[]` when it is in no loop).",
    ),
    (
        "- otherwise pick the model event to run next from `model`, and call it with that task's id as `model_event_id` and one 0-based pass per loop enclosing that task, outermost first (`[]` when it is in no loop).",
        "- otherwise pick the Task to run next from `model`, and call it with its Task id as `continue_from_task_id` and one 0-based pass per loop enclosing that Task, outermost first (`[]` when it is in no loop).",
    ),
    (
        "it counts occurrences in this run and is never a task of `model`.",
        "it names one Event of this run and is never a Task id.",
    ),
    ("- Naming the errored model event means", "- Naming the errored Task means"),
    (
        '`errored_act` has `model_event_id: "click_approve"`',
        '`errored_act` has `task_id: "click_approve"`',
    ),
]

# What is left of the old names in a prompt, after its seeded sentences, as patterns:
# first the `set_continuation` parameter in a call, then the field names, whole words.
PROMPT_NAMES = [
    ("model_event_id=", "continue_from_task_id="),
    *FIELDS.items(),
    ("model_event_id", "task_id"),
]


def upgrade() -> None:
    """Upgrade schema."""
    for table, old, new in COLUMNS:
        op.alter_column(table, old, new_column_name=new)
    _rewrite_definitions(op.get_bind(), FIELDS, DESCRIPTIONS, _upgrade_prompt)


def downgrade() -> None:
    """Downgrade schema."""
    for table, old, new in COLUMNS:
        op.alter_column(table, new, new_column_name=old)
    _rewrite_definitions(
        op.get_bind(),
        {new: old for old, new in FIELDS.items()},
        {new: old for old, new in DESCRIPTIONS.items()},
        _downgrade_prompt,
    )


def _upgrade_prompt(prompt: str) -> str:
    for old, new in PROMPT_SENTENCES:
        prompt = prompt.replace(old, new)
    return _renamed_words(prompt, PROMPT_NAMES)


def _downgrade_prompt(prompt: str) -> str:
    for old, new in reversed(PROMPT_SENTENCES):
        prompt = prompt.replace(new, old)
    return _renamed_words(prompt, [(new, old) for old, new in PROMPT_NAMES])


def _renamed_words(prompt: str, names: Sequence[tuple[str, str]]) -> str:
    """``prompt`` with each name replaced where it starts and ends a word."""
    for old, new in names:
        end = r"\b" if old[-1].isalnum() or old[-1] == "_" else ""
        prompt = re.sub(rf"\b{re.escape(old)}{end}", new, prompt)
    return prompt


def _rewrite_definitions(
    bind: Connection,
    names: Mapping[str, str],
    descriptions: Mapping[str, str],
    rewrite_prompt: Callable[[str], str],
) -> None:
    """Rename ``names`` in every agent, graph node and edge, and reword their texts.

    A field an agent keeps under its old name, because the new one is taken, stays
    bound by that name in the nodes and conditions that read it.
    """
    kept = _rewrite_agents(bind, names, descriptions, rewrite_prompt)
    nodes = bind.execute(
        sa.text(
            "SELECT id, agent_graph_id, key, agent_id, input_map FROM agentgraphnode"
        )
    ).all()
    outputs = {
        (node.agent_graph_id, node.key): kept[node.agent_id].outputs for node in nodes
    }

    for node in nodes:
        renamed = {
            _renamed(argument, names, kept[node.agent_id].arguments): _renamed_source(
                source, names, outputs, node.agent_graph_id
            )
            for argument, source in node.input_map.items()
        }
        if renamed != node.input_map:
            _ = bind.execute(
                sa.text(
                    "UPDATE agentgraphnode SET input_map = CAST(:input_map AS jsonb)"
                    " WHERE id = :id"
                ),
                {"id": node.id, "input_map": json.dumps(renamed)},
            )

    for edge_id, graph_id, key, condition in bind.execute(
        sa.text(
            "SELECT edge.id, node.agent_graph_id, node.key, edge.condition"
            " FROM agentgraphedge AS edge"
            " JOIN agentgraphnode AS node ON node.id = edge.source_node_id"
            " WHERE edge.condition IS NOT NULL"
        )
    ).tuples():
        renamed = _renamed_condition(condition, names, outputs[(graph_id, key)])
        if renamed != condition:
            _ = bind.execute(
                sa.text(
                    "UPDATE agentgraphedge SET condition = CAST(:condition AS jsonb)"
                    " WHERE id = :id"
                ),
                {"id": edge_id, "condition": json.dumps(renamed)},
            )


class _Fields(NamedTuple):
    """The names an agent's arguments and output fields have once rewritten."""

    arguments: frozenset[str]
    outputs: frozenset[str]


def _rewrite_agents(
    bind: Connection,
    names: Mapping[str, str],
    descriptions: Mapping[str, str],
    rewrite_prompt: Callable[[str], str],
) -> dict[Any, _Fields]:
    """Rewrite every agent; returns each agent's field names, by agent id."""
    now = datetime.now(UTC)
    fields: dict[Any, _Fields] = {}
    for row in bind.execute(
        sa.text("SELECT id, prompt, arguments, output_model FROM agent")
    ).mappings():
        arguments = _renamed_fields(row["arguments"], names, descriptions)
        output_model = row["output_model"]
        if output_model is not None:
            output_model = output_model | {
                "fields": _renamed_fields(
                    output_model.get("fields"), names, descriptions
                )
            }
        fields[row["id"]] = _Fields(
            _names(arguments), _names((output_model or {}).get("fields"))
        )
        prompt = rewrite_prompt(row["prompt"])
        if (arguments, output_model, prompt) == (
            row["arguments"],
            row["output_model"],
            row["prompt"],
        ):
            continue
        _ = bind.execute(
            sa.text(
                "UPDATE agent SET prompt = :prompt,"
                " arguments = CAST(:arguments AS jsonb),"
                " output_model = CAST(:output_model AS jsonb), updated_at = :now"
                " WHERE id = :id"
            ),
            {
                "id": row["id"],
                "prompt": prompt,
                "arguments": json.dumps(arguments),
                "output_model": json.dumps(output_model),
                "now": now,
            },
        )
    return fields


def _names(fields: list[dict[str, Any]] | None) -> frozenset[str]:
    return frozenset(field["name"] for field in fields or [])


def _renamed(name: str, names: Mapping[str, str], kept: frozenset[str]) -> str:
    """``name`` renamed, unless its agent keeps a field of that name."""
    return name if name in kept else names.get(name, name)


def _renamed_fields(
    fields: list[dict[str, Any]] | None,
    names: Mapping[str, str],
    descriptions: Mapping[str, str],
) -> list[dict[str, Any]] | None:
    """The field specs with ``names`` renamed, unless the new name is already taken."""
    if fields is None:
        return None
    taken = {field["name"] for field in fields}
    renamed: list[dict[str, Any]] = []
    for field in fields:
        new = names.get(field["name"])
        description = field.get("description")
        renamed.append(
            field
            | ({"name": new} if new is not None and new not in taken else {})
            | (
                {"description": descriptions[description]}
                if description in descriptions
                else {}
            )
        )
    return renamed


def _renamed_source(
    source: str,
    names: Mapping[str, str],
    outputs: Mapping[tuple[Any, str], frozenset[str]],
    graph_id: Any,
) -> str:
    """An input map's ``recovery.<field>`` or ``<node>.<field>``, renamed."""
    node, _, field = source.partition(".")
    if not field:
        return source
    kept = outputs.get((graph_id, node), frozenset())
    return f"{node}.{_renamed(field, names, kept)}"


def _renamed_condition(
    condition: Any, names: Mapping[str, str], kept: frozenset[str]
) -> Any:
    """An edge condition comparing the renamed output fields of its source node."""
    if isinstance(condition, list):
        return [_renamed_condition(item, names, kept) for item in condition]
    if not isinstance(condition, dict):
        return condition
    return {
        key: (
            _renamed_field_path(value, names, kept)
            if key == "field" and isinstance(value, str)
            else _renamed_condition(value, names, kept)
            if key in ("all", "any", "not")
            else value
        )
        for key, value in condition.items()
    }


def _renamed_field_path(
    path: str, names: Mapping[str, str], kept: frozenset[str]
) -> str:
    """A condition's ``<field>`` or ``<field>.<key>``, its field renamed."""
    field, dot, rest = path.partition(".")
    return f"{_renamed(field, names, kept)}{dot}{rest}"
