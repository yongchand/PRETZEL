#!/usr/bin/env python3
"""Read the release date and UniProt cross-references straight out of the mmCIF mirror.

This exists so the temporal split is taken from *the same files the reference set is built
from*, rather than from the live RCSB web service. The mirror is a fixed snapshot; the web
service is not. Asking the service which entries are post-cutoff answers the question for
today's PDB, and today's PDB contains entries the mirror has never heard of and may have
dropped entries the mirror still holds. Reading the dates out of the mirror makes the split
exact by construction: the only version involved is the one being reported in the paper.

Two tables come out, in the formats ``novelty_search.py`` already reads:

``entry_split.tsv``          pdb_id, release_date, release_class
``null_chain_classes.tsv``   pdb_id, auth_chain, chain_class, detail

**Where the numbers come from, per entry.**  Every field is read from the mmCIF header,
stopping at ``_atom_site`` -- the coordinate table, which is most of a large file's bytes
and none of its metadata:

* release date -- ``_pdbx_audit_revision_history.revision_date`` at ``ordinal 1``, which the
  companion ``_pdbx_audit_revision_details`` block labels "Initial release".  This is the
  same quantity as the web service's ``rcsb_accession_info.initial_release_date``, and *not*
  ``_pdbx_database_status.recvd_initial_deposition_date``, which is the deposit date and can
  be a year or more earlier.
* UniProt accessions -- ``_struct_ref.pdbx_db_accession`` on rows whose ``db_name`` is
  ``UNP``, keyed by ``entity_id``.
* auth chain ids per entity -- ``_entity_poly.pdbx_strand_id``, the comma-separated list.
* sequence length per entity -- the length of ``_entity_poly.pdbx_seq_one_letter_code_can``.

**Re-determination is decided against the mirror too.**  An accession counts as already
solved when it appears on a pre-cutoff entry *in this mirror*, not on a pre-cutoff entry
somewhere in the live PDB. That is the correct question: the reference set is the mirror, so
"had this protein been solved already" has to mean "is it in the reference set".

Usage::

    python3 dataset_curation/mirror_entry_metadata.py \\
        --mmcif /path/to/pdb_dataset/mmCIF \\
        --out-dir /path/to/pdb_dataset \\
        --procs 96
"""

from __future__ import annotations

import argparse
import gzip
import os
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# One process per core already saturates the box; library-level threading on top of that
# just makes the workers fight each other.  Pinned before gemmi is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import gemmi  # noqa: E402

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import default_procs, log  # noqa: E402

try:
    from dataset_curation.find_peptides import CUTOFF_DATE
except Exception:  # pragma: no cover - repo root not importable
    CUTOFF_DATE = "2023-06-01"

#: Sequence length bound for chains the null may draw from.  The benchmark spans 40-405
#: heavy atoms, roughly 5-55 residues; 80 leaves room for a chain whose assembled molecule
#: carries a covalently attached cap or linker on top of the polymer itself.
NULL_MAX_RESIDUES = 80

#: Polymer types that can supply a null candidate, matching novelty_search's peptide pool.
PEPTIDE_POLY_TYPES = ("polypeptide", "cyclic-pseudo-peptide")


# --------------------------------------------------------------------------------------
# reading one entry's header
# --------------------------------------------------------------------------------------


#: Categories dropped while streaming: the per-atom and per-residue tables, which are
#: almost all of a large file's bytes and hold none of the metadata read here.  Everything
#: else is kept, because mmCIF does not fix category order -- on 3 of the 357 files in
#: ``cifs_used`` the revision history sits *after* ``_atom_site``, so stopping at the
#: coordinates rather than skipping past them loses the release date on those entries.
SKIP_CATEGORIES = (
    "_atom_site.",
    "_atom_site_anisotrop.",
    "_pdbx_poly_seq_scheme.",
    "_pdbx_nonpoly_scheme.",
    "_pdbx_branch_scheme.",
)


#: The categories actually read.  Once all three have been seen *and* closed there is
#: nothing further to learn from the file, so the stream stops -- which on a ribosome is the
#: difference between reading a few thousand lines and a few million.
WANTED_CATEGORIES = (
    "_pdbx_audit_revision_history.",
    "_entity_poly.",
    "_struct_ref.",
)


def read_header_text(path: str) -> str:
    """The mmCIF categories this script reads, as a parseable CIF fragment.

    Streams the file, drops the categories in :data:`SKIP_CATEGORIES` -- their tag lines,
    their data rows and the ``loop_`` that introduces them -- and keeps every other
    category wherever it appears.  A category runs until the next ``#`` separator, which is
    how mmCIF closes one.

    Two things this deliberately does not do.  It does not stop at ``_atom_site``: mmCIF
    does not fix category order, and on 3 of the 357 files in ``cifs_used`` the revision
    history sits after the coordinate table, so stopping there loses the release date on
    exactly the entries whose absence would then read as pre-cutoff.  And it does not
    assume ``_struct_ref`` exists -- a purely synthetic construct has no database
    cross-reference at all, and such a file is read to the end rather than being cut short
    on the assumption that a missing category will turn up later.
    """
    opener = gzip.open if path.endswith(".gz") else open
    kept: List[str] = []
    skipping = False
    open_cat: Optional[str] = None
    closed: Set[str] = set()
    with opener(path, "rt", errors="replace") as fh:  # type: ignore[operator]
        for line in fh:
            stripped = line.lstrip()
            bare = stripped.rstrip()
            if skipping:
                # a skipped category ends at its separator; resume keeping after it
                if bare == "#":
                    skipping = False
                    kept.append(line)
                continue
            if stripped.startswith(SKIP_CATEGORIES):
                skipping = True
                # the loop_ that introduced this category was kept a line ago; drop it
                while kept and kept[-1].strip() in ("loop_", ""):
                    kept.pop()
                continue
            kept.append(line)

            if bare == "#":
                if open_cat is not None:
                    closed.add(open_cat)
                    open_cat = None
                if len(closed) == len(WANTED_CATEGORIES):
                    break
            elif open_cat is None:
                for cat in WANTED_CATEGORIES:
                    if stripped.startswith(cat):
                        open_cat = cat
                        break
    # end on a category separator so the fragment cannot stop mid-loop
    while kept and kept[-1].strip() != "#":
        kept.pop()
    return "".join(kept)


def _rows(block: "gemmi.cif.Block", cat: str, tags: Sequence[str]) -> List[List[str]]:
    """``block.find`` results as plain lists, with '?' and '.' turned into ''.

    ``find`` returns nothing unless *every* requested tag is present, which is the behaviour
    we want: a partial category is not usable and should read as absent.
    """
    out: List[List[str]] = []
    table = block.find(cat, list(tags))
    for row in table:
        vals = []
        for i in range(len(tags)):
            raw = row.str(i) if not row.has(i) is False else ""
            raw = "" if raw in ("?", ".") else raw
            vals.append(raw)
        out.append(vals)
    return out


def parse_entry(path: str) -> Dict[str, object]:
    """Release date and per-entity UniProt / chain / length facts for one mmCIF file."""
    pdb_id = os.path.basename(path).split(".")[0].upper()
    out: Dict[str, object] = {"pdb_id": pdb_id, "release_date": "", "entities": {},
                              "status": "ok"}
    try:
        text = read_header_text(path)
        doc = gemmi.cif.read_string(text)
        block = doc.sole_block()
    except Exception as exc:  # noqa: BLE001 - a bad file is data, not a crash
        out["status"] = f"error:{type(exc).__name__}"
        return out

    # ---- initial release date -------------------------------------------------------
    dates: List[Tuple[int, str]] = []
    for ordinal, when in _rows(block, "_pdbx_audit_revision_history.",
                               ["ordinal", "revision_date"]):
        if when:
            try:
                dates.append((int(ordinal or "0"), when[:10]))
            except ValueError:
                dates.append((0, when[:10]))
    if dates:
        ones = [d for o, d in dates if o == 1]
        # ordinal 1 is the initial release; fall back to the earliest recorded revision
        out["release_date"] = ones[0] if ones else min(d for _, d in dates)
    else:
        out["status"] = "error:no_revision_history"
        return out

    # ---- per entity: UniProt, auth chains, sequence length --------------------------
    uniprot: Dict[str, Set[str]] = defaultdict(set)
    for db_name, accession, entity_id in _rows(
        block, "_struct_ref.", ["db_name", "pdbx_db_accession", "entity_id"]
    ):
        if db_name.upper() == "UNP" and accession and entity_id:
            uniprot[entity_id].add(accession)

    entities: Dict[str, dict] = {}
    for entity_id, poly_type, strands, seq in _rows(
        block, "_entity_poly.",
        ["entity_id", "type", "pdbx_strand_id", "pdbx_seq_one_letter_code_can"],
    ):
        if not entity_id:
            continue
        # Auth chain ids are case-SENSITIVE and must be kept verbatim.  A large complex
        # numbers its chains A-Z and then a-z, so entity 1 of 8F1F lists "A,a" -- two
        # different chains.  Upper-casing merges them and hands chain "a" the class that
        # belongs to chain "A".  PDB entry ids are case-insensitive and are upper-cased;
        # chain ids are not.
        chains = [c.strip() for c in strands.split(",") if c.strip()]
        clean = "".join(seq.split())
        entities[entity_id] = {
            "poly_type": poly_type.lower(),
            "chains": chains,
            "length": len(clean),
            "uniprot": sorted(uniprot.get(entity_id, ())),
        }
    out["entities"] = entities
    return out


# --------------------------------------------------------------------------------------
# walking the mirror
# --------------------------------------------------------------------------------------


def find_mmcif_files(root: str) -> List[str]:
    """Every mmCIF under ``root``, whatever the shard layout.

    A divided mirror nests files two levels down (``ab/1abc.cif.gz``); a flat one does not.
    Both are walked the same way rather than assuming either.
    """
    found: List[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            low = name.lower()
            if low.endswith((".cif", ".cif.gz")):
                found.append(os.path.join(dirpath, name))
    return sorted(found)


def scan(paths: Sequence[str], procs: int) -> List[Dict[str, object]]:
    if procs > 1 and hasattr(os, "fork"):
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        with ctx.Pool(procs, maxtasksperchild=500) as pool:
            got: List[Dict[str, object]] = []
            t0 = time.time()
            for i, rec in enumerate(pool.imap_unordered(parse_entry, paths, chunksize=32), 1):
                got.append(rec)
                if i % 20000 == 0:
                    rate = i / max(1e-9, time.time() - t0)
                    log(f"[info] {i}/{len(paths)} entries ({rate:.0f}/s)")
            return got
    return [parse_entry(p) for p in paths]


# --------------------------------------------------------------------------------------
# classifying
# --------------------------------------------------------------------------------------


def is_peptide(poly_type: str) -> bool:
    return any(good in poly_type for good in PEPTIDE_POLY_TYPES)


def classify(records: Sequence[Dict[str, object]], cutoff: str):
    """The two tables, plus a tally for the log."""
    split: List[Tuple[str, str, str]] = []
    pre_accessions: Set[str] = set()
    post: List[Dict[str, object]] = []

    for rec in records:
        if rec["status"] != "ok":
            continue
        released = str(rec["release_date"])
        klass = "post_cutoff" if released >= cutoff else "pre_cutoff"
        split.append((str(rec["pdb_id"]), released, klass))
        if klass == "pre_cutoff":
            for info in rec["entities"].values():  # type: ignore[union-attr]
                pre_accessions.update(info["uniprot"])
        else:
            post.append(rec)

    # One row per (entry, auth chain).  A reference molecule is assembled per auth chain and
    # covers every entity modelled on that chain, so when two entities share a chain id the
    # chain has to take a single class.  The most restrictive one wins: if any entity on the
    # chain is a re-determination, the assembled molecule contains an already-solved protein
    # and does not belong in the null.
    RANK = {"post_redetermination": 2, "post_no_uniprot": 1, "post_new_protein": 1}
    per_chain: Dict[Tuple[str, str], Tuple[str, str]] = {}
    n_shared = 0
    for rec in post:
        for info in rec["entities"].values():  # type: ignore[union-attr]
            if not is_peptide(info["poly_type"]) or info["length"] > NULL_MAX_RESIDUES:
                continue
            accs = info["uniprot"]
            if not accs:
                klass = "post_no_uniprot"
                detail = "no UniProt reference (synthetic or designed)"
            elif any(a in pre_accessions for a in accs):
                hit = [a for a in accs if a in pre_accessions]
                klass = "post_redetermination"
                detail = f"UniProt {','.join(hit[:3])} already on a pre-cutoff mirror entry"
            else:
                klass = "post_new_protein"
                detail = f"UniProt {','.join(accs[:3])} first appears post-cutoff"
            for chain in info["chains"]:
                key = (str(rec["pdb_id"]), chain)
                prev = per_chain.get(key)
                if prev is None:
                    per_chain[key] = (klass, detail)
                    continue
                n_shared += 1
                if RANK[klass] > RANK[prev[0]]:
                    per_chain[key] = (klass, f"{detail} (chain shared with another entity)")

    chain_rows = [(pdb, chain, klass, detail)
                  for (pdb, chain), (klass, detail) in per_chain.items()]
    tally: Dict[str, int] = defaultdict(int)
    for _, _, klass, _ in chain_rows:
        tally[klass] += 1
    if n_shared:
        log(f"[info] {n_shared} entity/chain pairs shared an auth chain id with another "
            f"entity; the chain took the most restrictive class")
    return split, chain_rows, dict(tally), len(pre_accessions)


def write_entry_split(path: str, rows: Sequence[Tuple[str, str, str]], stamp: str,
                      mirror: str) -> None:
    n_pre = sum(1 for _, _, k in rows if k == "pre_cutoff")
    n_post = len(rows) - n_pre
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            f"# cutoff={CUTOFF_DATE} source=mmcif_mirror mirror={mirror} "
            f"field=_pdbx_audit_revision_history.revision_date[ordinal=1] "
            f"post_is='>= cutoff' scanned={stamp} n_pre={n_pre} n_post={n_post}\n"
        )
        fh.write("pdb_id\trelease_date\trelease_class\n")
        for pdb_id, released, klass in sorted(rows):
            fh.write(f"{pdb_id}\t{released}\t{klass}\n")


def write_chain_classes(path: str, rows: Sequence[Tuple[str, str, str, str]], stamp: str,
                        mirror: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            f"# cutoff={CUTOFF_DATE} source=mmcif_mirror mirror={mirror} "
            f"max_residues={NULL_MAX_RESIDUES} scanned={stamp} n_chains={len(rows)}\n"
        )
        fh.write("pdb_id\tauth_chain\tchain_class\tdetail\n")
        for row in sorted(rows):
            fh.write("\t".join(row) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mmcif", required=True, help="root of the mmCIF mirror")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--procs", type=int, default=0,
                    help="worker processes. 0 means every core this process is allowed "
                         "minus --reserve-cores, so a shared box keeps some headroom")
    ap.add_argument("--reserve-cores", type=int, default=16,
                    help="cores to leave for whatever else is running on the box "
                         "(default 16); only applies when --procs is 0")
    ap.add_argument("--limit", type=int, default=0,
                    help="scan only the first N files, for a smoke test")
    opts = ap.parse_args(argv)

    if opts.procs <= 0:
        opts.procs = max(1, default_procs() - max(0, opts.reserve_cores))
    os.makedirs(opts.out_dir, exist_ok=True)

    paths = find_mmcif_files(opts.mmcif)
    if opts.limit:
        paths = paths[: opts.limit]
    if not paths:
        raise SystemExit(f"no .cif or .cif.gz files under {opts.mmcif}")
    log(f"[info] {len(paths)} mmCIF files under {opts.mmcif}, {opts.procs} workers "
        f"({default_procs()} cores visible, {opts.reserve_cores} reserved)")

    t0 = time.time()
    records = scan(paths, opts.procs)
    log(f"[info] read {len(records)} headers in {time.time() - t0:.0f}s")

    bad = [r for r in records if r["status"] != "ok"]
    if bad:
        log(f"[warn] {len(bad)} entries had no usable header; first few: "
            f"{[(r['pdb_id'], r['status']) for r in bad[:5]]}")

    split, chain_rows, tally, n_pre_acc = classify(records, CUTOFF_DATE)
    n_pre = sum(1 for _, _, k in split if k == "pre_cutoff")
    log(f"[info] mirror split at {CUTOFF_DATE}: {n_pre} pre-cutoff, "
        f"{len(split) - n_pre} post-cutoff entries")
    log(f"[info] {n_pre_acc} distinct UniProt accessions appear on pre-cutoff mirror entries")
    total_chains = max(1, sum(tally.values()))
    for klass, n in sorted(tally.items(), key=lambda kv: -kv[1]):
        log(f"[info]   {klass}: {n} chains ({100 * n / total_chains:.1f}%)")

    stamp = date.today().isoformat()
    mirror = os.path.abspath(opts.mmcif)
    split_path = os.path.join(opts.out_dir, "entry_split.tsv")
    chain_path = os.path.join(opts.out_dir, "null_chain_classes.tsv")
    write_entry_split(split_path, split, stamp, mirror)
    write_chain_classes(chain_path, chain_rows, stamp, mirror)
    log(f"[info] wrote {split_path} and {chain_path}")
    if bad:
        report = os.path.join(opts.out_dir, "entry_split_failures.tsv")
        with open(report, "w", encoding="utf-8") as fh:
            fh.write("pdb_id\tstatus\n")
            for r in bad:
                fh.write(f"{r['pdb_id']}\t{r['status']}\n")
        log(f"[warn] failures listed in {report}; these entries are absent from the split, "
            f"and novelty_search treats an absent entry as pre-cutoff -- check the count "
            f"is small before trusting the run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
