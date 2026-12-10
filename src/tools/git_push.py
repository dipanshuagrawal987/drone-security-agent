"""Commit and push ONE uploaded run, safely, with no Claude Code involved (BUILD_SPEC_V3 Section 6).

Called by scripts/run_folder.py at the end (skip with --no-push; redo with --push-only NAME).
It is made to be run by the user alone, so it is careful:

1. Checks: git is installed; this folder is the project repository; the branch is main;
   a remote "origin" exists; nothing else is already staged; and there are no other local
   commits waiting to be pushed (they would go out with the run).
2. Stages ONLY data/uploads/<name>/ (an explicit path; never "git add -A").
3. Safety checks on the staged files: total under upload.max_package_mb, no file over
   upload.max_file_mb, no secrets (AIza..., api_key, GEMINI_API_KEY with a value, password,
   token). Any failure: the files are unstaged, the reason is printed, nothing is committed.
4. Commits only that folder ("run: <name> (<frames> frames, <duration> s)"), then
   "git pull --rebase --autostash origin main" in case GitHub moved on, then
   "git push origin main".
5. Never force-pushes, never touches other files, never changes git settings. On any error
   it explains in plain words; the run stays on disk; retry with --push-only <name>.
"""
from __future__ import annotations

import gzip
import json
import re
import subprocess
from pathlib import Path
from typing import Callable

from src.config import ROOT, get_settings
from src.tools import console as C

SECRET_PATTERNS = [
    (re.compile(r"AIza[0-9A-Za-z_\-]{10,}"), "a Google API key (AIza...)"),
    (re.compile(r"api[_-]?key", re.I), "the word api_key"),
    (re.compile(r"GEMINI_API_KEY\s*[=:]\s*[\"']?[A-Za-z0-9._\-]{8,}"), "GEMINI_API_KEY with a value"),
    (re.compile(r"password", re.I), "the word password"),
    (re.compile(r"\btoken\b", re.I), "the word token"),
]


class PushError(RuntimeError):
    """Something stopped the push; the message says what and how to fix it."""


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    try:
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        raise PushError("git is not installed or not on the PATH. Install it from https://git-scm.com/downloads, "
                        "open a new terminal, and retry.") from None
    except subprocess.TimeoutExpired:
        raise PushError(f"'git {args[0]}' took longer than 2 minutes (no internet?). Retry later.") from None
    if check and r.returncode != 0:
        raise PushError(f"'git {' '.join(args)}' failed: {(r.stderr or r.stdout).strip()[:400]}")
    return r


def _text_of(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        return ""
    return data.decode("utf-8", errors="replace")


def check_files(files: list[Path], settings: dict) -> None:
    """Size and secret checks. Raises PushError with the reason."""
    u = settings["upload"]
    total = sum(p.stat().st_size for p in files)
    if total > float(u["max_package_mb"]) * 1e6:
        raise PushError(f"the run is {total / 1e6:.1f} MB; the limit is {u['max_package_mb']} MB. "
                        "Make it smaller (e.g. --max-frames) and run again.")
    for p in files:
        if p.stat().st_size > float(u["max_file_mb"]) * 1e6:
            raise PushError(f"{p.name} is {p.stat().st_size / 1e6:.1f} MB; no single file may exceed "
                            f"{u['max_file_mb']} MB.")
        text = _text_of(p)
        for pat, what in SECRET_PATTERNS:
            if pat.search(text):
                raise PushError(f"{p.name} contains {what}, which looks like a secret. It was not pushed. "
                                "Remove it from that file and run --push-only again.")


def push_run(name: str, settings: dict | None = None, repo: Path | None = None, show: bool = True,
             log: Callable[[str], None] | None = None) -> str | None:
    """Commit and push data/uploads/<name>/. Returns the short commit hash, or None if it did not push."""
    s = settings or get_settings()
    repo = Path(repo or ROOT).resolve()
    rel = f"data/uploads/{name}"
    say = (lambda m: C.info(m)) if show else (lambda m: None)
    try:
        # 1. Where are we?
        _git(repo, "--version")
        top = _git(repo, "rev-parse", "--show-toplevel", check=False)
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != repo:
            raise PushError(f"{repo} is not the project's git repository. Run the command from the project folder.")
        branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if branch != "main":
            raise PushError(f"the current branch is '{branch}', not 'main'. Switch with:  git checkout main")
        if _git(repo, "remote", "get-url", "origin", check=False).returncode != 0:
            raise PushError("this repository has no remote called 'origin' (GitHub). Ask whoever set it up to add it.")
        if not (repo / rel).is_dir():
            raise PushError(f"there is no run package at {rel}.")
        staged_before = _git(repo, "diff", "--cached", "--name-only").stdout.split()
        if staged_before:
            raise PushError(f"other files are already staged in git ({', '.join(staged_before[:3])}). This tool only "
                            "pushes runs, so it stopped. Unstage them with  git reset  and retry.")
        _git(repo, "fetch", "origin", "main")
        ahead = int(_git(repo, "rev-list", "--count", "origin/main..HEAD").stdout.strip() or 0)
        if ahead:
            raise PushError(f"this computer has {ahead} commit(s) that are not on GitHub yet. This tool only pushes "
                            "runs, so it stopped rather than push them too. Push or undo them first.")

        # 2. Stage only this run.
        _git(repo, "add", "--", rel)
        staged = _git(repo, "diff", "--cached", "--name-only", "--", rel).stdout.split()
        if not staged:
            say(f"run '{name}' is already on GitHub, unchanged: nothing to push.")
            return _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        say(f"staged:      {len(staged)} file(s) under {rel}/ (nothing else)")

        # 3. Safety checks.
        try:
            check_files([repo / f for f in staged], s)
        except PushError:
            _git(repo, "reset", "-q", "--", rel)
            raise
        mb = sum((repo / f).stat().st_size for f in staged) / 1e6
        say(f"checked:     {mb:.1f} MB, no file over {s['upload']['max_file_mb']} MB, no secrets")

        # 4. Commit only this folder, catch up with GitHub, push.
        man = {}
        if (repo / rel / "manifest.json").exists():
            man = json.loads((repo / rel / "manifest.json").read_text(encoding="utf-8"))
        inp = man.get("input", {})
        msg = f"run: {name} ({inp.get('frame_count', '?')} frames, {inp.get('duration_s', '?')} s)"
        _git(repo, "commit", "-q", "-m", msg, "--", rel)
        pull = _git(repo, "pull", "--rebase", "--autostash", "origin", "main", check=False)
        if pull.returncode != 0:
            _git(repo, "rebase", "--abort", check=False)
            raise PushError("GitHub has changes that clash with this computer's copy, so the run was committed "
                            "locally but not pushed. Ask for help, or retry later with --push-only "
                            f"{name}. ({(pull.stderr or pull.stdout).strip()[:200]})")
        _git(repo, "push", "origin", "main")
        commit = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        if show:
            C.ok(f"pushed as {commit}: \"{msg}\"")
        return commit
    except PushError as exc:
        if show:
            C.fail(f"not pushed: {exc}")
            C.info(f"The run is saved in {rel}/. When fixed, run:  python scripts/run_folder.py --push-only {name}")
        elif log:
            log(str(exc))
        return None
