import json
import platform
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nsa.cli import local


def test_offline(monkeypatch, capsys):
    monkeypatch.setattr(local.shutil, "disk_usage", lambda path: SimpleNamespace(free=2**30))
    assert local.main([]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Free disk space: 1.0 GiB",
        "Authorization: disk_space allowed=True",
    ]


def test_denied(monkeypatch, capsys):
    disk = Mock(return_value="unexpected")
    monkeypatch.setattr(local, "disk_space", disk)
    assert local.main(["--deny", "--json"]) == 3
    disk.assert_not_called()
    assert json.loads(capsys.readouterr().out) == {
        "outcome": "denied",
        "max_cycles": 1,
        "cycles_run": 1,
        "result": None,
        "authorizations": [{"target": "disk_space", "allowed": False}],
        "error": None,
    }


@pytest.mark.parametrize(
    "reply, outcome, code",
    [("2", "completed", 0), ("made-up answer", "no_result", 4), (OSError("offline"), "failed", 1)],
)
def test_model(monkeypatch, capsys, reply, outcome, code):
    select = Mock(side_effect=[reply])
    backend = Mock(return_value=local.CallableBackend(select))
    monkeypatch.setattr(local, "OllamaBackend", backend)
    assert local.main(["--model", "stub", "--task", "Which Python?", "--json"]) == code
    backend.assert_called_once_with("stub")
    select.assert_called_once()
    assert "Which Python?" in select.call_args.args[0]
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == outcome
    if code == 0:
        assert report["result"] == f"Python version: {platform.python_version()}"
        assert report["authorizations"] == [{"target": "python_version", "allowed": True}]
    else:
        assert report["result"] is None
        assert report["authorizations"] == []
    if code == 1:
        assert "offline" in report["error"]


@pytest.mark.parametrize("argv", [
    ["--task", "question"], ["--tool", "other"], ["--model", " "],
    ["--save", "one", "--resume", "two"], ["--save"], ["--resume"],
    ["--resume", "one", "--model", "stub", "--task", "replacement"],
])
def test_usage(argv):
    with pytest.raises(SystemExit) as exit_info:
        local.main(argv)
    assert exit_info.value.code == 2


def test_resume_denied_goal(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "check.json")
    disk = Mock(return_value="fresh result")
    monkeypatch.setattr(local, "disk_space", disk)
    assert local.main(["--deny", "--save", path, "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["outcome"] == "denied"
    disk.assert_not_called()
    assert local.main(["--resume", path, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["result"] == "fresh result"
    assert report["authorizations"] == [{"target": "disk_space", "allowed": True}]
    assert local.main(["--resume", path, "--json"]) == 1
    assert "completed" in json.loads(capsys.readouterr().out)["error"]
    disk.assert_called_once()


@pytest.mark.parametrize("status, goal_id, objective", [
    ("running", "system-check", local.OFFLINE_TASK),
    ("failed", "system-check", local.OFFLINE_TASK),
    ("budget_exhausted", "other", local.OFFLINE_TASK),
    ("budget_exhausted", "system-check", "Which Python?"),
])
def test_refuse_replay(tmp_path, monkeypatch, capsys, status, goal_id, objective):
    path = tmp_path / "check.json"
    path.touch()
    checkpoint = SimpleNamespace(status=status, goal=local.PersistentGoal(goal_id, objective))
    runtime = Mock()
    monkeypatch.setattr(local.GovernedCognitiveRuntime, "restore_local",
                        Mock(return_value=(runtime, checkpoint)), raising=False)
    assert local.main(["--resume", str(path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "failed" and report["error"]
    assert report["cycles_run"] == 0 and report["authorizations"] == []
    runtime.monitor.allow_tool.assert_not_called()
    runtime.checkpoint_writer.assert_not_called()


def test_storage_errors(tmp_path, monkeypatch, capsys):
    path = tmp_path / "check.json"
    path.write_text("broken")
    disk = Mock()
    monkeypatch.setattr(local, "disk_space", disk)
    for option, target in [("--save", path), ("--resume", tmp_path / "missing"),
                           ("--resume", tmp_path), ("--resume", path)]:
        assert local.main([option, str(target), "--json"]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["outcome"] == "failed" and report["error"]
    assert path.read_text() == "broken"
    disk.assert_not_called()


def test_wrong_owner(tmp_path, monkeypatch, capsys):
    path = tmp_path / "check.json"
    path.touch()
    restore = Mock(side_effect=PermissionError("wrong owner"))
    monkeypatch.setattr(local.GovernedCognitiveRuntime, "restore_local", restore, raising=False)
    assert local.main(["--resume", str(path), "--json"]) == 1
    assert "wrong owner" in json.loads(capsys.readouterr().out)["error"]


def test_example_denial(monkeypatch, capsys):
    example = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    monkeypatch.setattr(sys, "argv", [str(example), "--deny"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(example), run_name="__main__")
    assert exit_info.value.code == 3
    assert capsys.readouterr().out.splitlines() == [
        "No result: tool denied, unavailable, or no valid selection.",
        "Authorization: disk_space allowed=False",
    ]