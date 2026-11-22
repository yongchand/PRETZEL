#!/usr/bin/env python3
"""
Shared builder utilities.

Deliberately small, and smaller than it was. This file used to be five unrelated things at
once -- mmCIF reading, curated-CSV parsing, MSA directory lookup, config writing and a
``log`` -- which meant every directory in the repo imported from ``config_builders/`` to
get one of them. A figure script had to import from the config builders to get a print
statement.

Where the rest went, and why
----------------------------
============================  ==============================================
``CifPolymers``, ``STANDARD_AA3``   ``modules/mmcif_reading/cif_polymers.py`` -- they answer a
                                    question about a deposition, and three directions
                                    of the pipeline ask it
``read_category``, ``parse_list``   ``modules/mmcif_reading/cif_values.py`` -- getting a value
                                    out of an mmCIF, which two other readers also did
``MIN_RESIDUES``, ``fetch_cif``,    ``dataset_curation/characterize_peptides.py`` -- one
``parse_partners``                  consumer each, and all three are curation decisions
                                    rather than shared plumbing
``log``                             ``modules/pretzel_log.py``, because every directory uses it
============================  ==============================================

What is left is what a builder needs and nothing else: a way to write a config out, and
the skeleton all three builders' ``build_all`` share -- see :func:`each_buildable_chain`.

No MSA plumbing. Filling in alignment and template paths is a separate pass over
already-written configs, in ``modules/msa_templates/``; the builders emit bare configs. That
separation is why ``MSA_FILENAMES``, ``resolve_msa`` and ``read_fasta_index`` are not here
any more either.

deps: none
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence, Tuple

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.pretzel_log import log

__all__ = ["BuildTally", "each_buildable_chain", "write_config"]


def write_config(obj, path: Path) -> None:
    """Write a config as indented JSON, creating the directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


# --------------------------------------------------------------------------- #
# The skeleton all three builders share                                       #
# --------------------------------------------------------------------------- #

@dataclass
class BuildTally:
    """What one builder's pass over the manifest did, so every builder counts the same.

    Three builders each kept their own ``written`` / ``skipped`` pair and each incremented
    them slightly differently: all three logged a build failure and then ``continue``d
    *without* counting it, so a chain that raised was neither written nor skipped and the
    two numbers silently stopped adding up to the manifest. ``failed`` is separate for that
    reason -- a build that raised is a different outcome from a chain the characterization
    ruled out, and merging them hides the one you need to act on.
    """

    written: int = 0
    #: rows the characterization already ruled out, or a builder's own eligibility rule
    skipped: int = 0
    #: rows whose build raised. Never silently absorbed into `skipped`.
    failed: int = 0

    @property
    def seen(self) -> int:
        return self.written + self.skipped + self.failed

    def summary(self, model: str, where: Path) -> str:
        bits = [f"{self.written} config(s) written"]
        if self.skipped:
            bits.append(f"{self.skipped} skipped")
        if self.failed:
            bits.append(f"{self.failed} FAILED to build")
        return f"{model}: {', '.join(bits)} under {where}"


def each_buildable_chain(manifest_path: Path, only: Optional[Sequence[str]] = None,
                         eligible: Optional[Callable[[dict], Tuple[bool, str]]] = None
                         ) -> Iterator[Tuple[str, dict, BuildTally]]:
    """Walk a manifest, yielding ``(name, entry, tally)`` for every chain to build.

    The part all three builders had in common, written once: read the manifest, apply
    ``--only``, and skip a row with no ``build`` block **saying why** -- the reason the
    characterization recorded, or that the row is a duplicate copy of another chain. A row
    silently absent from a config set is the thing this exists to prevent; a row skipped
    with a reason is a fact about the deposition.

    ``eligible`` is the model-specific gate, and it is a parameter rather than a branch
    because only AF3 has one (its input format cannot express a peptide that needs a
    user-supplied CCD in certain shapes). It returns ``(ok, reason)`` and the reason is
    logged, so "AF3 has 12 fewer configs than Boltz2" is answerable from the log.

    What is *not* shared: building the config, writing it, and the per-chain log line. Each
    of those is genuinely model-specific -- a different schema, a different serialiser and
    a different set of statistics worth printing -- and folding them in behind a callback
    each would make three readable functions into one unreadable one.
    """
    tally = BuildTally()
    rows = json.loads(Path(manifest_path).read_text())
    log(f"Loaded {len(rows)} rows from {manifest_path}")

    for entry in rows:
        name = f"{entry.get('pdb', '?')}_{entry.get('chain', '?')}"
        if only and not any(o.upper() in (entry.get("pdb", "").upper(), name.upper())
                            for o in only):
            continue
        if "build" not in entry:
            why = (entry.get("excluded_because")
                   or (f"duplicate of chain {entry['duplicate_of_chain']}"
                       if entry.get("duplicate_of_chain") else "not buildable"))
            log(f"[{name}] skipped ({why})")
            tally.skipped += 1
            continue
        if eligible is not None:
            ok, reason = eligible(entry)
            if not ok:
                log(f"[{name}] skipped ({reason})")
                tally.skipped += 1
                continue
        yield name, entry, tally
