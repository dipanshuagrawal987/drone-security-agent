"""git_push against a temporary local "GitHub" (a bare repository): only the run folder goes out,
secrets and size block it, and it never force-pushes."""
import subprocess
from pathlib import Path

import pytest

import src.tools.git_push as gp
from src.tools.git_push import push_run


def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture()
def repos(tmp_path):
    """remote.git (stands in for GitHub) and a clone of it with one commit on main."""
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(remote), str(work))
    git(work, "config", "user.name", "Test")                 # only inside this temporary repository
    git(work, "config", "user.email", "test@example.com")
    git(work, "checkout", "-q", "-b", "main")
    (work / "README.md").write_text("project\n")
    git(work, "add", "README.md")
    git(work, "commit", "-q", "-m", "first")
    git(work, "push", "-q", "origin", "main")
    return remote, work


def make_run(work: Path, name: str, extra: dict | None = None):
    pkg = work / "data" / "uploads" / name
    (pkg / "thumbs").mkdir(parents=True)
    (pkg / "manifest.json").write_text('{"input": {"frame_count": 176, "duration_s": 60.0}}')
    (pkg / "telemetry.csv").write_text("image_name,time\nf.jpg,2019-08-29T09:20:00\n")
    (pkg / "thumbs" / "f00001.jpg").write_bytes(b"\xff\xd8 jpeg bytes")
    for rel, text in (extra or {}).items():
        (pkg / rel).write_text(text)
    return pkg


def remote_files_of_last_commit(remote):
    return git(remote, "show", "--name-only", "--format=%s", "main").splitlines()


def test_only_the_run_folder_is_committed_and_pushed(repos, settings):
    remote, work = repos
    make_run(work, "gate_demo")
    (work / "README.md").write_text("project, edited but not part of the run\n")       # must NOT be pushed
    (work / "notes.txt").write_text("untracked, must not be pushed\n")
    commit = push_run("gate_demo", settings, repo=work, show=False)
    assert commit and commit == git(remote, "rev-parse", "--short", "main")
    lines = remote_files_of_last_commit(remote)
    assert lines[0] == "run: gate_demo (176 frames, 60.0 s)"
    assert sorted(x for x in lines[1:] if x) == ["data/uploads/gate_demo/manifest.json",
                                                "data/uploads/gate_demo/telemetry.csv",
                                                "data/uploads/gate_demo/thumbs/f00001.jpg"]
    status = git(work, "status", "--short")
    assert "M README.md" in status and "?? notes.txt" in status                        # left alone


def test_secret_blocks_the_push_and_unstages(repos, settings):
    remote, work = repos
    before = git(remote, "rev-parse", "main")
    make_run(work, "leaky", {"descriptions.json": '{"note": "AIzaSyD0123456789abcdefghij"}'})
    logs = []
    assert push_run("leaky", settings, repo=work, show=False, log=logs.append) is None
    assert "looks like a secret" in logs[0]
    assert git(remote, "rev-parse", "main") == before                                   # nothing pushed
    assert git(work, "diff", "--cached", "--name-only") == ""                           # unstaged again


def test_size_limits_block_the_push(repos, settings):
    remote, work = repos
    before = git(remote, "rev-parse", "main")
    make_run(work, "big", {"edge_rows.csv": "x" * 200_000})
    small = {**settings, "upload": {**settings["upload"], "max_file_mb": 0.1}}
    logs = []
    assert push_run("big", small, repo=work, show=False, log=logs.append) is None
    assert "no single file may exceed" in logs[0] and git(remote, "rev-parse", "main") == before


def test_catches_up_when_github_moved_on(repos, settings, tmp_path):
    remote, work = repos
    other = tmp_path / "other"                                  # someone else pushes first
    git(tmp_path, "clone", "-q", str(remote), str(other))
    git(other, "config", "user.name", "Other")
    git(other, "config", "user.email", "other@example.com")
    (other / "CHANGELOG.md").write_text("elsewhere\n")
    git(other, "add", "CHANGELOG.md")
    git(other, "commit", "-q", "-m", "other change")
    git(other, "push", "-q", "origin", "main")
    make_run(work, "late_run")
    assert push_run("late_run", settings, repo=work, show=False)
    log = git(remote, "log", "--format=%s", "main").splitlines()
    assert log[:2] == ["run: late_run (176 frames, 60.0 s)", "other change"]          # rebased, nothing lost


def test_refuses_when_other_files_are_staged_or_commits_are_waiting(repos, settings):
    remote, work = repos
    make_run(work, "r1")
    (work / "README.md").write_text("staged by hand\n")
    git(work, "add", "README.md")
    logs = []
    assert push_run("r1", settings, repo=work, show=False, log=logs.append) is None
    assert "already staged" in logs[0]
    git(work, "commit", "-q", "-m", "local only")
    logs.clear()
    assert push_run("r1", settings, repo=work, show=False, log=logs.append) is None
    assert "not on GitHub yet" in logs[0]


def test_wrong_branch_and_missing_run(repos, settings):
    remote, work = repos
    logs = []
    assert push_run("nothing_here", settings, repo=work, show=False, log=logs.append) is None
    assert "no run package" in logs[0]
    git(work, "checkout", "-q", "-b", "feature")
    make_run(work, "r2")
    logs.clear()
    assert push_run("r2", settings, repo=work, show=False, log=logs.append) is None
    assert "not 'main'" in logs[0]


def test_never_force_pushes(repos, settings, monkeypatch):
    remote, work = repos
    make_run(work, "r3")
    calls = []
    real = gp._git

    def spy(repo, *args, check=True):
        calls.append(args)
        return real(repo, *args, check=check)

    monkeypatch.setattr(gp, "_git", spy)
    assert push_run("r3", settings, repo=work, show=False)
    pushes = [a for a in calls if a[0] == "push"]
    assert pushes == [("push", "origin", "main")]
    assert not any(x in ("-f", "--force", "--force-with-lease") or x.startswith("+") for a in calls for x in a)
    assert not any(a[0] in ("config", "add") and ("-A" in a or "--all" in a or a[0] == "config") for a in calls)
