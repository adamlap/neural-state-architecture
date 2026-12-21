import json
import re
import subprocess
import sys
from pathlib import Path

from nsa.runtime.goal_store import GoalStore


def _local(*args):
    return subprocess.run(
        [sys.executable, "-m", "nsa.cli.local", "--json", *args],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_denied_goal_resumes_with_fresh_grants(tmp_path):
    path = tmp_path / "goal.json"
    denied = _local("--deny", "--save", path)
    assert denied.returncode == 3, denied
    report = json.loads(denied.stdout)
    assert report["outcome"] == "denied"
    assert report["result"] is None
    assert report["authorizations"] == [{"target": "disk_space", "allowed": False}]
    before, state, governance = GoalStore(path).load()
    assert governance is not None
    assert before.principal_id == "local"
    assert before.goal.goal_id == "system-check"
    assert before.total_cycles == report["cycles_run"] == 1
    assert before.last_revision == state.revision

    resumed = _local("--resume", path)
    assert resumed.returncode == 0, resumed
    report = json.loads(resumed.stdout)
    assert report["outcome"] == "completed"
    assert re.fullmatch(r"Free disk space: \d+\.\d GiB", report["result"])
    assert report["authorizations"] == [{"target": "disk_space", "allowed": True}]
    after, restored, governance = GoalStore(path).load()
    assert governance is not None
    assert after.status == "completed"
    assert after.principal_id == before.principal_id
    assert after.goal == before.goal
    assert report["cycles_run"] == 1
    assert after.total_cycles == before.total_cycles + 1
    assert after.last_revision == restored.revision == state.revision + 1


def test_completed_goal_does_not_replay(tmp_path):
    path = tmp_path / "goal.json"
    saved = _local("--save", path)
    assert saved.returncode == 0, saved
    before, state, _ = GoalStore(path).load()
    assert before.status == "completed"

    resumed = _local("--resume", path)
    assert resumed.returncode >= 0, resumed
    assert "Traceback" not in resumed.stderr + resumed.stdout
    if resumed.returncode == 0 or resumed.stdout.strip():
        report = json.loads(resumed.stdout)
        assert report["cycles_run"] == 0
        assert report["authorizations"] == []
    after, restored, _ = GoalStore(path).load()
    assert after.status == "completed"
    assert after.goal == before.goal
    assert after.total_cycles == before.total_cycles
    assert restored.revision == state.revision


def test_malformed_resume_fails_safely(tmp_path):
    path = tmp_path / "goal.json"
    malformed = b'{"version":'
    path.write_bytes(malformed)
    resumed = _local("--resume", path)
    assert resumed.returncode > 0, resumed
    assert "Traceback" not in resumed.stdout + resumed.stderr
    report = json.loads(resumed.stdout)
    assert report["outcome"] == "failed"
    assert report["error"]
    assert report["cycles_run"] == 0
    assert report["authorizations"] == []
    assert report["result"] is None
    assert path.read_bytes() == malformed