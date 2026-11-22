#!/usr/bin/env python3
"""
pretzel_log.py -- one ``log``, for every script in the repo.

Six modules each defined their own two-line ``log``. Five were byte-identical and one
printed to stderr instead of stdout, which is the kind of drift that makes a redirected
run behave differently depending on which script wrote the line.

This file sits under ``modules/`` rather than inside one of the stage directories because
every part of the repo uses it. Putting it in, say, ``config_builders/`` is what forced a
figure script to import from the config builders to get a print statement.

Unbuffered on purpose: every one of these scripts is run with its output redirected to a
log file, and the default block buffering interleaves the lines wrongly when a subprocess
writes to the same file.
"""

from __future__ import annotations

import os
import sys

__all__ = ["default_procs", "log", "warn"]


def log(msg: str) -> None:
    """Print one progress line, unbuffered.

    Progress goes to stdout because that is where these scripts have always written it and
    where the notebook's ``stage()`` helper captures it. Data never goes through here -- a
    script that produces a table writes it to a file and logs the path.
    """
    print(msg, flush=True)


def warn(msg: str) -> None:
    """Print one line to stderr, for a condition the caller is not going to act on.

    Separate from :func:`log` so that a caller redirecting stdout to capture a report does
    not silently swallow the warnings with it.
    """
    print(msg, file=sys.stderr, flush=True)


def default_procs() -> int:
    """Every core the process is actually allowed to use.

    ``sched_getaffinity`` rather than ``cpu_count`` so a ``taskset`` or a cgroup limit is
    respected -- on a shared 128-core box the difference matters.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
