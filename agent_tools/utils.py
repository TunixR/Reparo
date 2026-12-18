from collections.abc import MutableMapping
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import InitErrorDetails
from strands import ToolContext, tool

from agent_tools.process_model import (
    Loop,
    TaskIdError,
    check_task_id,
    describe_task,
    enclosing_loops,
)
from observability import attributes as attrs

CONTINUATION_STATE_KEY = "continuation"
# Not "model": Strands puts its own Model object under that key of the state.
PROCESS_MODEL_STATE_KEY = "process_model"


class Continuation(BaseModel):
    """Where the robot continues after a repaired recovery, as validated by `set_continuation`.

    Attributes:
        process_finished: The recovery completed the rest of the process.
        continue_from_task_id: The Task id of the Task the robot runs next;
            `None` when the process is finished.
        loop_iteration: 0-based passes of the loops enclosing that Task,
            outermost first.
    """

    model_config = ConfigDict(frozen=True)

    process_finished: bool = False
    continue_from_task_id: str | None = None
    loop_iteration: list[int] = Field(default_factory=list)


# `set_continuation` stores under CONTINUATION_STATE_KEY a `Continuation` when the
# recovery was repaired, or `None` when it wasn't; the key is absent until it is called.


def stored_continuation(state: MutableMapping[str, Any]) -> Continuation | None:
    """The continuation `set_continuation` accepted; `None` if it wasn't called or the
    recovery wasn't repaired (see `declared_not_recovered`)."""
    continuation = state.get(CONTINUATION_STATE_KEY)
    return continuation if isinstance(continuation, Continuation) else None


def declared_not_recovered(state: MutableMapping[str, Any]) -> bool:
    """Whether `set_continuation` was called with `recovered` false."""
    return CONTINUATION_STATE_KEY in state and state[CONTINUATION_STATE_KEY] is None


def _invalid(field: str, value: object, message: str) -> ValidationError:
    """Build the ValidationError the agent sees; `LimitToolCounts` refunds the call."""
    details: InitErrorDetails = {
        "type": "value_error",
        "loc": (field,),
        "input": value,
        "ctx": {"error": ValueError(message)},
    }
    return ValidationError.from_exception_data("set_continuation", [details])


def _describe_loops(loops: list[Loop]) -> str:
    return ", ".join(
        f"{loop.id} ({loop.name})" if loop.name else loop.id for loop in loops
    )


@tool(
    context=True,
    description=(
        "State whether the recovery repaired the process and, if it did, where the RPA "
        "robot continues. This is the only way to name the continuation, and it must "
        "succeed before you finish.\n"
        "- recovered: false if the recovery failed and the process was not repaired; "
        "pass process_finished false, continue_from_task_id null and loop_iteration "
        "[]; they are ignored and the robot is told the recovery failed.\n"
        "- process_finished: true if the recovery completed the rest of the process, so "
        "the robot has nothing left to run; continue_from_task_id and loop_iteration "
        "are then ignored.\n"
        "- continue_from_task_id: the Task id of the Task in `model` the robot runs "
        "next (the id of its BPMN task, never a UI log event_id, which names one "
        "Event). Naming the errored Task means 'retry it'; naming an earlier one means "
        "'go back'.\n"
        "- loop_iteration: one 0-based pass per loop enclosing that Task, outermost "
        "first; [] when the Task is in no loop.\n"
        "If the continuation is invalid, the error says what is wrong and what is "
        "expected: correct it and call again."
    ),
)
def set_continuation(
    recovered: bool,
    process_finished: bool,
    continue_from_task_id: str | None,
    loop_iteration: list[int],
    tool_context: ToolContext,
) -> str:
    state = tool_context.invocation_state

    if not recovered:
        state[CONTINUATION_STATE_KEY] = None
        return (
            "ok: the recovery failed; the robot is told the process was not repaired."
        )

    if process_finished:
        state[CONTINUATION_STATE_KEY] = Continuation(process_finished=True)
        return "ok: the process is finished; the robot has nothing left to run."

    model = state.get(PROCESS_MODEL_STATE_KEY)
    if not isinstance(model, str):
        raise RuntimeError(  # noqa: TRY004
            "The process model must be provided in the invocation state."
        )

    task_id = _checked_task_id(model, continue_from_task_id)
    loops = _check_loop_iteration(model, task_id, loop_iteration)

    state[CONTINUATION_STATE_KEY] = Continuation(
        continue_from_task_id=task_id, loop_iteration=loop_iteration
    )
    if loops is None:
        trace.get_current_span().add_event(attrs.EVENT_LOOP_DEPTH_UNCHECKED)

    task = describe_task(model, task_id)
    target = f"{task_id} ({task.name})" if task and task.name else task_id
    return (
        f"ok: the robot continues from {target}, "
        f"{_describe_position(loops, loop_iteration)}."
    )


def _checked_task_id(model: str, task_id: str | None) -> str:
    """`task_id`, checked to name a Task of `model`.

    Raises:
        ValidationError: The id is missing or not a Task of the model.
    """
    if task_id is None or not task_id.strip():
        raise _invalid(
            "continue_from_task_id",
            task_id,
            "continue_from_task_id is required unless process_finished is true.",
        )
    try:
        check_task_id(model, task_id)
    except TaskIdError as exc:
        raise _invalid("continue_from_task_id", task_id, str(exc)) from exc
    return task_id


def _check_loop_iteration(
    model: str, task_id: str, loop_iteration: list[int]
) -> list[Loop] | None:
    """Check that `loop_iteration` has one 0-based pass per loop enclosing the Task.

    Returns:
        The enclosing loops, or `None` when their depth can't be read from `model`.

    Raises:
        ValidationError: A pass is negative, or the number of passes is wrong.
    """
    if any(p < 0 for p in loop_iteration):
        raise _invalid(
            "loop_iteration",
            loop_iteration,
            f"loop passes are 0-based and can't be negative, got {loop_iteration}.",
        )

    loops = enclosing_loops(model, task_id)
    if loops is None or len(loops) == len(loop_iteration):
        return loops
    if loops:
        expected = (
            f"{task_id} is inside {len(loops)} "
            f"loop{'s' if len(loops) > 1 else ''} ({_describe_loops(loops)}, "
            f"outermost first), so loop_iteration needs {len(loops)} "
            f"pass{'es' if len(loops) > 1 else ''}"
        )
    else:
        expected = f"{task_id} is in no loop, so loop_iteration must be []"
    raise _invalid(
        "loop_iteration", loop_iteration, f"{expected}, got {loop_iteration}."
    )


def _describe_position(loops: list[Loop] | None, loop_iteration: list[int]) -> str:
    """Where in its enclosing loops the robot continues, for the tool's answer."""
    if loops is None:
        return (
            f"with loop_iteration {loop_iteration} as given (the loop depth can't be "
            "read from this model)"
        )
    if not loops:
        return "in no loop"
    passes = ", ".join(
        f"{loop.id} pass {p}" for loop, p in zip(loops, loop_iteration, strict=True)
    )
    return f"inside {_describe_loops(loops)}: {passes}"


SET_CONTINUATION_FN_MODULE = f"{__name__}.set_continuation"
