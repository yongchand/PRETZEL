#!/usr/bin/env python3
"""
cif_values.py -- getting one value out of an mmCIF, with the format's nulls handled.

mmCIF writes "no value here" two ways: ``.`` for *not applicable* and ``?`` for *unknown*.
Neither is a string a caller wants, and a reader that forgets to map them produces the
string ``"?"`` where it expected a number. Every reader in this repo needs the same four
coercions, and before this file three of them had their own copy.

Two null conventions, and the difference is deliberate
------------------------------------------------------
:func:`clean` maps a null to ``None``; :func:`text` maps it to ``""``. Both are in use and
neither is redundant:

* ``clean`` is for a field where absent and present-but-empty mean different things --
  reading the CCD, where a missing ``pdbx_stereo_config`` is not the same as a blank one.
  It also strips the surrounding quotes mmCIF puts around a value containing a space.
* ``text`` is for a field being compared against another string, where ``None`` would
  force every call site to guard -- reading ``_atom_site``, where the question is always
  ``text(row.label_alt_id) == chosen`` and ``""`` is the right spelling of "no altloc".

The quote stripping belongs only to ``clean``: ``_atom_site`` comes through gemmi's
``as_string``, which has already removed them, whereas the CCD reader looks at raw
values.

Not in this file
---------------
``pocketlib`` and ``plot_pocket_tsne`` each hold a function whose name looks like one of
these. Neither is this job: ``pocketlib``'s pair coerce a value already parsed out of a
TSV (no mmCIF nulls to handle, and a non-string input is normal), and
``plot_pocket_tsne``'s fills in a placeholder for a blank axis label. They are named
apart from these so the difference is visible at the call site.

deps: gemmi
"""

from __future__ import annotations

from typing import Any, Optional

import gemmi

__all__ = [
    "as_float",
    "as_float_or",
    "as_int_or",
    "as_int_or_none",
    "clean",
    "comma_list",
    "read_category",
    "text",
]

#: The two spellings of "no value" in mmCIF, plus the empty string a reader may hand over.
NULLS = (".", "?", "")


def clean(value: Optional[str]) -> Optional[str]:
    """An mmCIF value with its nulls mapped to ``None`` and its quotes stripped."""
    if value is None:
        return None
    v = value.strip()
    if v in NULLS:
        return None
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1]
    return v


def text(value: Optional[str]) -> str:
    """An mmCIF value with its nulls mapped to ``""``, for string comparison."""
    if value is None:
        return ""
    v = value.strip()
    return "" if v in NULLS else v


def as_float(value: Optional[str]) -> Optional[float]:
    """A numeric mmCIF field, or ``None`` if it is null or unparseable."""
    v = clean(value)
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def as_float_or(value: Optional[str], default: float) -> float:
    """A numeric mmCIF field, falling back to ``default``.

    For a field with a meaningful default rather than a meaningful absence -- occupancy,
    where an unstated value means 1.0, and a coordinate, where it means the origin.
    """
    v = as_float(value)
    return default if v is None else v


def as_int_or(value: Optional[str], default: int = 0) -> int:
    """An integer mmCIF field, rounded through float, falling back to ``default``.

    Rounds because the CCD writes some integer-valued fields with a decimal point, and
    ``int("2.0")`` raises where ``int(round(float("2.0")))`` does not.
    """
    v = clean(value)
    if v is None:
        return default
    try:
        return int(round(float(v)))
    except ValueError:
        return default


def as_int_or_none(value: Optional[str]) -> Optional[int]:
    """An integer mmCIF field, or ``None``.

    Deliberately strict where :func:`as_int_or` is lenient: this reads ``label_seq_id``
    and ``pdbx_formal_charge``, where a value that is not an integer is a malformed file
    rather than a formatting choice, and ``None`` lets the caller say so.
    """
    v = text(value)
    if not v:
        return None
    try:
        return int(v)
    except ValueError:
        return None


def comma_list(cell: Any) -> list[str]:
    """``'A,C'`` or ``'{A,C}'`` -> ``['A', 'C']``.

    Both mmCIF's ``_entity_poly.pdbx_strand_id`` and the curated CSV's chain columns are
    comma-separated lists of chain ids, the second because it mirrors the first. One
    parser, so they cannot disagree about whitespace or about the braces the CSV
    sometimes carries.
    """
    if cell is None:
        return []
    s = str(cell).strip()
    # a pandas NaN stringifies to "nan"; so would a chain literally named nan, which does
    # not exist -- chain ids are alphanumeric and at most four characters
    if s in NULLS or s.lower() == "nan":
        return []
    return [c.strip() for c in s.strip("{}").split(",") if c.strip()]


def read_category(block, category: str) -> list[dict]:
    """One mmCIF loop as a list of dicts, keyed by tag suffix, nulls mapped to ``None``.

    ``category`` includes its trailing dot (``"_entity_poly."``). A category the file does
    not have yields an empty list rather than raising, because every caller treats an
    absent category and an empty one the same way.
    """
    table = block.find_mmcif_category(category)
    tags = [t[len(category):] for t in table.tags]
    return [{tags[i]: (None if gemmi.cif.is_null(r[i]) else gemmi.cif.as_string(r[i]))
             for i in range(len(tags))} for r in table]
