"""Path existence that means what it says on a case-insensitive filesystem.

Lives here rather than in whichever script needed it first because two of them do, and one
importing the other for it produced a circular import: ``check_config_fidelity`` reads
config layouts from ``plot_ligand_rmsd`` and ``plot_ligand_rmsd`` needs this check to
decide which config files are real.
"""
from __future__ import annotations

from pathlib import Path

#: directory -> the names it really holds. One listing per directory, reused, because the
#: callers ask about hundreds of files in the same handful of directories.
_LISTING: dict = {}


def exists_exact(path: Path) -> bool:
    """``path.exists()``, but case-sensitively even on a case-insensitive filesystem.

    mmCIF chain ids are case-sensitive and some entries use both -- 9IFM has chains F and f,
    I and i, and seven more pairs. macOS folds those onto one filename, so copying a config
    set off a Linux box loses one of each pair and ``Path.exists()`` then happily returns the
    *other* chain's config. Auditing chain f against chain F's config would report a
    peptide-shaped set of differences that has nothing to do with either.
    """
    try:
        names = _LISTING[path.parent]
    except KeyError:
        names = _LISTING[path.parent] = ({e.name for e in path.parent.iterdir()}
                                         if path.parent.is_dir() else set())
    return path.name in names
