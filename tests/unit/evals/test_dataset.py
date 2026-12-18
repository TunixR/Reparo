"""RecoveryBench cases load only in Contract version 3's names."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evals import dataset


@pytest.fixture
def write_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[dict[str, Any], dict[str, Any]], None]:
    """Writes one task identification case where the loader reads it."""
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)

    def write(payload: dict[str, Any], ground_truth: dict[str, Any]) -> None:
        (tmp_path / "payloads.json").write_text(json.dumps([payload]))
        (tmp_path / "ground_truth.json").write_text(json.dumps([ground_truth]))

    return write


def test_a_version_3_case_loads_with_its_process_name(
    write_dataset: Callable[[dict[str, Any], dict[str, Any]], None],
    valid_recovery_payload: dict[str, Any],
) -> None:
    write_dataset(valid_recovery_payload, {"id": "case-1"})

    (case,) = dataset.load_cases("task_identification")

    assert case.name == "case-1"
    assert case.metadata is not None
    assert case.metadata["process_name"] == "Invoice Processing"


@pytest.mark.parametrize(
    ("where", "old", "field"),
    [
        ("payload", None, "process_name"),
        ("payload", "task_name", "process_name"),
        ("ground_truth", "task_name", "process_name"),
        ("ui_log", "model_event_id", "task_id"),
        ("errored_act", "model_event_id", "task_id"),
    ],
)
def test_a_case_in_version_2_names_is_refused_naming_the_version_3_field(
    write_dataset: Callable[[dict[str, Any], dict[str, Any]], None],
    valid_recovery_payload: dict[str, Any],
    where: str,
    old: str | None,
    field: str,
) -> None:
    """``old`` holds the value of ``field``; with no ``old``, the field is missing."""
    payload = valid_recovery_payload
    ground_truth: dict[str, Any] = {"id": "case-1"}
    holder = {
        "payload": payload,
        "ground_truth": ground_truth,
        "ui_log": payload["ui_log"][0],
        "errored_act": payload["errored_act"],
    }[where]
    value = holder.pop(field, "Invoice Processing")
    if old is not None:
        holder[old] = value
    write_dataset(payload, ground_truth)

    with pytest.raises(ValueError, match=rf"case-1.*`{field}`"):
        _ = dataset.load_cases("task_identification")
