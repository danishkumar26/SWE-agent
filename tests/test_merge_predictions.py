"""Tests for sweagent.run.merge_predictions."""

import json
from pathlib import Path

from sweagent.run.merge_predictions import merge_predictions


def _write_pred(directory: Path, instance_id: str, patch: str = "diff --git a/x b/x\n") -> Path:
    pred = directory / f"{instance_id}.pred"
    pred.write_text(json.dumps({"instance_id": instance_id, "model_patch": patch}))
    return pred


def test_merge_predictions_writes_merged_output(tmp_path: Path) -> None:
    directory = tmp_path / "batch"
    directory.mkdir()
    _write_pred(directory, "inst-1")
    _write_pred(directory, "inst-2")

    merge_predictions([directory])

    output = directory / "preds.json"
    data = json.loads(output.read_text())
    assert set(data) == {"inst-1", "inst-2"}
    assert data["inst-1"]["model_patch"] == "diff --git a/x b/x\n"
    # No temp file left behind after a successful write.
    assert not any(p.name == f".{output.name}.tmp" for p in directory.iterdir())


def test_merge_predictions_preserves_prior_output_on_write_failure(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "batch"
    directory.mkdir()
    _write_pred(directory, "inst-1")
    output = directory / "preds.json"
    output.write_text(json.dumps({"old": {"instance_id": "old", "model_patch": ""}}))

    def boom(*args, **kwargs):
        msg = "no space left on device"
        raise OSError(msg)

    monkeypatch.setattr(Path, "write_text", boom)

    try:
        merge_predictions([directory], output=output)
    except OSError:
        pass
    else:
        msg = "expected OSError to propagate"
        raise AssertionError(msg)

    # The prior aggregate must be intact, and no temp file may remain.
    assert json.loads(output.read_text()) == {"old": {"instance_id": "old", "model_patch": ""}}
    assert not any(p.name == f".{output.name}.tmp" for p in directory.iterdir())


def test_merge_predictions_failed_first_write_leaves_no_output(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "batch"
    directory.mkdir()
    _write_pred(directory, "inst-1")
    output = directory / "preds.json"

    def boom(*args, **kwargs):
        msg = "quota exceeded"
        raise OSError(msg)

    monkeypatch.setattr(Path, "write_text", boom)

    try:
        merge_predictions([directory], output=output)
    except OSError:
        pass
    else:
        msg = "expected OSError to propagate"
        raise AssertionError(msg)

    assert not output.exists()
    assert not any(p.name == f".{output.name}.tmp" for p in directory.iterdir())
