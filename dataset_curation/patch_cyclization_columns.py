#!/usr/bin/env python3
"""Recompute the cyclization columns of an existing entry list, in place.

    python3 dataset_curation/patch_cyclization_columns.py \\
        --csv  peptides_list.csv \\
        --cifs ~/Documents/peptide_benchmark_work/cifs_used

The committed ``peptides_list.csv`` was written before ``flag_peptides._classify_chain``
was rewritten (see ``modules/docs/cyclization.md``), so five of its columns describe the old,
wrong classifier. A full ``FETCH=1`` run would fix them, but it would also query RCSB and
come back with a **different, larger entry set** -- which is a separate decision from
fixing a column. This does the narrow thing instead: same rows, same everything else,
five columns recomputed from the mmCIFs that are already on disk.

What it touches
---------------
``is_cyclic``, ``ssbond_chains``, ``headtotail_chains``, ``cyclization_method`` and
``number_of_rings``, by calling the same ``cyclic_checker`` the pipeline calls -- not a
reimplementation of it. Then ``passing`` and ``failure_reason`` are rebuilt with the same
four flags in the same order ``flag_peptides.flag_peptides`` applies them, because a row
that is no longer cyclic must not keep a ``passing`` of True.

**Only rows whose mmCIF is on disk are touched.** A row whose structure is missing keeps
every value it had, and is counted separately. That is deliberate: recomputing from a file
that is not there would set ``is_cyclic`` to "unknown" and silently fail rows that were
passing for good reason.

The one thing this cannot do
----------------------------
It cannot **promote** an entry that is not in the local mirror. The numbering-gap fix (F2a
in ``modules/docs/cyclization.md``) reveals macrocycles the old classifier broke, so an entry that
failed as ``not_cyclic_or_unknown`` may genuinely be cyclic -- and the mirror only holds
entries that already passed. Those can only be found by a full re-run with every mmCIF.
The count is printed so the size of that blind spot is visible rather than assumed.

The previous file is kept, renamed with a ``_deprecated`` suffix, so the change can be
diffed and reversed.

deps: pandas, gemmi, networkx
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_curation.flag_peptides import cyclic_checker  # noqa: E402
from modules.pretzel_shared.data_dir import input_path  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

#: The columns this recomputes. Everything else in the row is carried across untouched.
CYCLIZATION_COLUMNS = ("is_cyclic", "ssbond_chains", "headtotail_chains",
                       "cyclization_method", "number_of_rings")

#: The four flags ``flag_peptides.flag_peptides`` applies, in the order it applies them.
#: Order matters: ``failure_reason`` keeps the last flag that fired, so a row failing two
#: of them reports the later one, and reproducing that exactly is what makes this a patch
#: rather than a second opinion.
FLAGS = (
    ("is_cyclic", lambda s: s != True, "not_cyclic_or_unknown"),            # noqa: E712
    ("has_nucleic_acid", lambda s: s == True, "has_nucleic_acid_entities"),  # noqa: E712
    ("is_best_in_group", lambda s: s == False, "redundant_not_best_in_group"),  # noqa: E712
    ("is_his_tag", lambda s: s == True, "his_tag"),                         # noqa: E712
)


def reapply_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild ``passing`` and ``failure_reason`` from the columns now in the frame."""
    df = df.copy()
    df["passing"] = True
    df["failure_reason"] = None
    for column, test, label in FLAGS:
        if column not in df.columns:
            log(f"  [warn] no {column!r} column; skipping the {label!r} flag")
            continue
        mask = test(df[column])
        df.loc[mask, "passing"] = False
        df.loc[mask, "failure_reason"] = label
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptides_list.csv and related outputs")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--cifs", type=Path, required=True,
                    help="the mmCIF mirror; only rows with a file here are recomputed")
    ap.add_argument("--out", type=Path, default=None,
                    help="where to write (default: over --csv, keeping the old one as "
                         "<name>_deprecated.csv)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would change and write nothing")
    args = ap.parse_args(argv)
    if args.csv is None:
        args.csv = input_path("peptides_list.csv", data_dir=args.data_dir,
                              legacy=Path("peptides_list.csv"))

    if not args.csv.exists():
        return ap.error(f"{args.csv} not found")
    if not args.cifs.is_dir():
        return ap.error(f"--cifs {args.cifs} is not a directory")

    df = pd.read_csv(args.csv)
    have = {p.stem.upper() for p in args.cifs.glob("*.cif")}
    on_disk = df["pdb_id"].astype(str).str.upper().isin(have)
    log(f"{len(df)} row(s); {int(on_disk.sum())} have an mmCIF in {args.cifs}")

    blind = df[(~on_disk) & (df["failure_reason"] == "not_cyclic_or_unknown")]
    if len(blind):
        log(f"  [note] {len(blind)} row(s) failed as not_cyclic_or_unknown and have no "
            f"local mmCIF. The numbering-gap fix could make some of them genuinely "
            f"cyclic; only a full re-run with every structure can tell.")

    before = df.loc[on_disk, list(CYCLIZATION_COLUMNS)].copy()
    recomputed = cyclic_checker(df.loc[on_disk].copy(), str(args.cifs))
    for column in CYCLIZATION_COLUMNS:
        df.loc[on_disk, column] = recomputed[column]

    # Normalised before comparing. The chain-list columns are empty strings in a fresh
    # computation and NaN where pandas read an empty cell, and `astype(str)` renders those
    # as "" and "nan" -- which reported 355 changed rows where 0 had changed. A migration
    # report that overstates what it did is worse than no report.
    def _norm(series):
        return series.map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v))
                          else str(v))

    for column in CYCLIZATION_COLUMNS:
        moved = int((_norm(before[column]) != _norm(df.loc[on_disk, column])).sum())
        log(f"  {column:22} {moved} row(s) changed")

    was_passing = df["passing"].copy()
    df = reapply_flags(df)
    lost = df[(was_passing == True) & (df["passing"] != True)]        # noqa: E712
    gained = df[(was_passing != True) & (df["passing"] == True)]      # noqa: E712
    log(f"\npassing: {int((was_passing == True).sum())} -> {int((df['passing'] == True).sum())}"  # noqa: E712
        f"   ({len(lost)} dropped, {len(gained)} added)")
    if len(lost):
        log("  dropped, now that they are no longer cyclic:")
        for pdb, why in zip(lost["pdb_id"], lost["failure_reason"]):
            log(f"      {pdb}  {why}")
    if len(gained):
        log("  added: " + ", ".join(map(str, gained["pdb_id"])))

    if args.dry_run:
        log("\n--dry-run: nothing written")
        return 0

    out = args.out or args.csv
    if out == args.csv:
        kept = args.csv.with_name(f"{args.csv.stem}_deprecated{args.csv.suffix}")
        shutil.copy2(args.csv, kept)
        log(f"\n[keep]  {kept}   (the pre-patch list, for diffing and for reverting)")
    df.to_csv(out, index=False)
    log(f"[write] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
