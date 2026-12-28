import os

import pytest

from nsa.core import files


def _refuse(monkeypatch, times, platform):
    calls, real = [], os.replace

    def replace(source, destination):
        calls.append(1)
        if len(calls) <= times:
            raise PermissionError("in use")
        real(source, destination)

    # Only this module's view of ``os`` changes; pathlib must keep the real name.
    monkeypatch.setattr(files, "os", type("Os", (), {"name": platform, "replace": staticmethod(replace)}))
    return calls


def test_a_briefly_locked_file_is_retried_on_windows(tmp_path, monkeypatch):
    (tmp_path / "new").write_text("new")
    (tmp_path / "old").write_text("old")
    calls = _refuse(monkeypatch, 2, "nt")
    files.replace_file(tmp_path / "new", tmp_path / "old")
    assert len(calls) == 3
    assert (tmp_path / "old").read_text() == "new"


@pytest.mark.parametrize("platform, timeout", [("posix", 2.0), ("nt", 0.0)])
def test_a_lasting_refusal_is_raised(tmp_path, monkeypatch, platform, timeout):
    calls = _refuse(monkeypatch, 99, platform)
    with pytest.raises(PermissionError):
        files.replace_file(tmp_path / "a", tmp_path / "b", timeout=timeout)
    assert len(calls) == 1
