"""Twelve git commands. They print the command line instead of running it."""

from typing import Literal


def _git(*words: str) -> None:
    print("git", *(f'"{word}"' if " " in word else word for word in words))


def status() -> None:
    """Show which files have changed."""
    _git("status")


def stage(files: list[str] | None = None) -> None:
    """Stage files for the next commit, or all changes if no file is named."""
    _git("add", *(files or ["--all"]))


def commit(message: str, amend: bool = False) -> None:
    """Commit what is staged. With amend, replace the last commit."""
    _git("commit", *(["--amend"] if amend else []), "-m", message)


def push(branch: str | None = None, force: bool = False) -> None:
    """Upload the commits of a branch, by default the current one."""
    _git("push", *(["--force"] if force else []), *(["origin", branch] if branch else []))


def pull(rebase: bool = False) -> None:
    """Download new commits and merge them, or rebase the local ones on top."""
    _git("pull", *(["--rebase"] if rebase else []))


def switch(branch: str, create: bool = False) -> None:
    """Go to another branch. With create, make a new one first."""
    _git("switch", *(["--create"] if create else []), branch)


def merge(branch: str) -> None:
    """Merge a branch into the current one."""
    _git("merge", branch)


def delete_branch(branch: str) -> None:
    """Delete a branch."""
    _git("branch", "--delete", branch)


def log(count: int = 10, author: str | None = None) -> None:
    """List the latest commits, by everybody or by one author."""
    _git("log", "--oneline", f"-{count}", *([f"--author={author}"] if author else []))


def diff(file: str | None = None, staged: bool = False) -> None:
    """Show changes line by line, of one file or of all, unstaged or staged."""
    _git("diff", *(["--staged"] if staged else []), *([file] if file else []))


def stash(action: Literal["save", "pop", "list", "drop"]) -> None:
    """Put changes aside, get them back, list what is put aside, or throw it away."""
    _git("stash", action if action != "save" else "push")


def undo_commits(count: int = 1, keep_changes: bool = True) -> None:
    """Take back the last commits. The changes stay in the files unless keep_changes is False."""
    _git("reset", "--mixed" if keep_changes else "--hard", f"HEAD~{count}")
