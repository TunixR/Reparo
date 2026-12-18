from __future__ import annotations

from datetime import datetime
from typing import Any, Final, Literal

from pydantic import ConfigDict, Field, field_validator

from templates.common import TemplateModel


class _RecoveryEvent(TemplateModel):
    # The fields a UI log entry and the errored activity share, in schema order.
    model_config = ConfigDict(extra="forbid")

    case_id: str
    activity_id: str | None
    activity_name: str | None
    event_id: str
    event_name: str | None
    task_id: str | None = None
    action_type: str
    application: str | None
    input: str | None

    @field_validator("case_id", "event_id", mode="before")
    @classmethod
    def normalize_required_id(cls, value: str | int) -> str:
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("id fields must be non-empty")
            return value
        raise ValueError("id fields must be str or int")

    @field_validator("activity_id", "task_id", mode="before")
    @classmethod
    def normalize_optional_id(cls, value: str | int | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str):
            return value if value.strip() else None
        raise ValueError("optional id fields must be str, int, or null")


class RecoveryUiLogEntry(_RecoveryEvent):
    ui_element_target: str | None
    ui_group: str | None = None
    timestamp: str
    previous_state: str | None
    current_state: str | None

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp_iso8601(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                "timestamp must be a valid ISO-8601 datetime string"
            ) from exc
        return value


class RecoveryErroredAct(_RecoveryEvent):
    error_code: str
    error_description: str


Modality = Literal["vision", "dom", "a11y"]
"""How a GUI agent observes and targets the robot's UI."""


class RecoveryCapabilities(TemplateModel):
    """What the robot can observe and act through.

    `modalities` lists the modalities the robot supports, most preferred first.
    `details` carries modality-specific settings, e.g.
    `{"dom": {"selector_syntax": "css"}}`. Until GUI agents support other
    modalities, they only use `vision`.
    """

    model_config = ConfigDict(extra="forbid")

    modalities: list[Modality] = Field(default_factory=lambda: ["vision"])
    ocr: bool = False
    details: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("modalities")
    @classmethod
    def validate_modalities(cls, value: list[Modality]) -> list[Modality]:
        if not value:
            raise ValueError("modalities must list at least one modality")
        if len(set(value)) != len(value):
            raise ValueError("modalities must not repeat a modality")
        return value


ContractVersion = Literal[3]
"""The one robot contract version Reparo speaks."""

CONTRACT_VERSION: Final[ContractVersion] = 3


class RecoveryPayload(TemplateModel):
    """The one message a robot sends to start a recovery.

    `process_name` names the Process the robot runs. `model` is the Process
    model; its task ids are Task ids. Each UI log entry and the errored activity
    is an Event: it names the Task it performed through `task_id`, while its
    `event_id` identifies that Event, one performance of the Task in this run.

    `contract_version` names the shape of the robot contract the payload follows.
    It is checked before the payload is validated, and only `CONTRACT_VERSION`
    is accepted.

    `recovery_task` is the process author's description of what recovering the
    failing activity should achieve. For now only evals use it; the recovery
    endpoint accepts it and ignores it.
    """

    model_config = ConfigDict(extra="forbid")

    contract_version: ContractVersion
    process_name: str
    platform: str
    os: str
    variables: dict[str, Any] = Field(default_factory=dict)
    ui_log: list[RecoveryUiLogEntry]
    errored_act: RecoveryErroredAct
    model: str
    capabilities: RecoveryCapabilities = Field(default_factory=RecoveryCapabilities)
    recovery_task: str | None = None

    @field_validator("recovery_task")
    @classmethod
    def normalize_blank_recovery_task(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value

    @field_validator("model")
    @classmethod
    def validate_model_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model must be a non-empty string")
        return value


class RecoveryInputs(TemplateModel):
    """What every node of an agent graph can bind from: the recovery payload's
    inputs, as the recovery passes them to the run."""

    model_config = ConfigDict(extra="forbid")

    process_name: str
    platform: str
    os: str
    variables: dict[str, Any]
    ui_log: list[RecoveryUiLogEntry]
    errored_act: RecoveryErroredAct | None
    model: str


__all__ = [
    "CONTRACT_VERSION",
    "Modality",
    "RecoveryCapabilities",
    "RecoveryErroredAct",
    "RecoveryInputs",
    "RecoveryPayload",
    "RecoveryUiLogEntry",
]
