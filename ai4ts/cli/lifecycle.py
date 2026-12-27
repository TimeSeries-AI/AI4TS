"""CLI-only, deferred retirement notice for human invocations."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import os
import stat
from contextvars import ContextVar
from pathlib import Path

import click

from ..home_config import _avoids_retired_home, _validate_home_paths
from .agent_contract import ContractGroup, machine_requested

_human = ContextVar("ai4ts_human_invocation", default=False)


def veto_notice():
    """A legacy command can choose piped JSON even without any explicit machine option."""
    _human.set(False)


def _claim_notice():
    state = os.environ.get("XDG_STATE_HOME")
    root = Path(state) if state else Path.home() / ".local" / "state"
    directory = root / "ai4ts"
    if not root.is_absolute() or not _avoids_retired_home(directory):
        return False
    directory = root.resolve() / "ai4ts"
    if directory.is_symlink() or not _avoids_retired_home(directory):
        return False
    filename = "retired-home-notified"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    # Create each missing directory privately; never reopen or replace an existing marker.
    if os.open in os.supports_dir_fd and os.mkdir in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        walk = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(directory.anchor, walk)
        try:
            for name in directory.parts[1:]:
                try:
                    child = os.open(name, walk, dir_fd=fd)
                except FileNotFoundError:
                    try:
                        os.mkdir(name, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass  # A concurrent invocation may have created this directory.
                    child = os.open(name, walk, dir_fd=fd)
                os.close(fd)
                fd = child
            os.close(os.open(filename, flags, 0o600, dir_fd=fd))
        finally:
            os.close(fd)
    else:
        for parent in (*reversed(directory.parents), directory):
            parent.mkdir(mode=0o700, exist_ok=True)
        marker = directory / filename
        if marker.is_symlink():
            return False
        os.close(os.open(marker, flags, 0o600))
    return True


def _notify_retired_home():
    """At most once per writable state root. An optional advisory must not change the command outcome."""
    try:
        entry = (Path.home() / ".ai4ts").lstat()
        _validate_home_paths()
        if _claim_notice():
            advice = "Review anything you need before removing it by hand."
            if stat.S_ISLNK(entry.st_mode):
                advice = "Remove only the link by hand, not its target."
            click.echo(f"~/.ai4ts is retired. {advice}", err=True)
    except (OSError, RuntimeError, ValueError):
        pass  # Missing, unsafe or unavailable: leave everything in place.


class CLIGroup(ContractGroup):
    def main(self, *args, **kwargs):
        token = _human.set(False)
        try:
            return super().main(*args, **kwargs)
        finally:
            eligible = _human.get()
            _human.reset(token)
            if eligible:
                _notify_retired_home()

    def parse_args(self, ctx, args):
        # Eager help exits before the callback; completion and machine requests never arm the notice.
        _human.set(not ctx.resilient_parsing and not machine_requested())
        return super().parse_args(ctx, args)
