#!/usr/bin/env python3
"""
build_fingerprints.py -- SMILES in, count-based ECFP4 fingerprints out.

One script serves both sides of the novelty comparison, on purpose: the benchmark peptides
and the RCSB reference set have to be fingerprinted by identical code with identical
parameters, or the similarities between them mean nothing.

    # the reference set, from the archive pass
    python3 build_fingerprints.py \
        --smiles-tsv /path/to/pdb_dataset/rcsb_smiles \
        --out /path/to/pdb_dataset/rcsb_fp --procs 32

    # the benchmark peptides, from the config manifest
    python3 build_fingerprints.py \
        --manifest <DATA_DIR_PATH>/peptide_manifest.json \
        --out bench_fp

Each run writes two files:

``<out>.npz``
    The fingerprints, CSR-packed by :class:`fplib.CountFPMatrix`.
``<out>.index.tsv.gz``
    One row per fingerprint, in the same order, carrying everything the search and the
    plots need: where the molecule came from, how big it is, and its SMILES.

Deduplication
-------------
The reference set is deduplicated by canonical SMILES by default, which is a large saving
(the PDB holds thousands of copies of the same lysozyme) and costs nothing: identical
molecules have identical fingerprints, so a duplicate can never change a nearest-neighbour
answer.  What it *would* break is provenance, so the index keeps the full list of source
PDB ids per row -- ``novelty_search.py`` needs it to drop a reference molecule only when
*every* entry it came from is excluded.  ``--no-dedupe`` keeps one row per input record.

Memory
------
Deduplication needs a hash of every input SMILES in RAM, and the input is read twice (once
to group, once to fingerprint), so peak usage is roughly 300 bytes per input record --
about 0.5 GB for the whole PDB.  The fingerprints themselves are four bytes per non-zero
bit, so a full RCSB reference set lands around 1-2 GB.

deps: numpy, rdkit.  No scipy, no sklearn.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

# One worker process per core is already the parallelism; letting each worker's numeric
# libraries spawn a thread per core on top of that multiplies the thread count by the core
# count and starves everything else on a shared box.  Set before numpy and rdkit load,
# which is the only point at which they read these.  ``setdefault`` so an explicit value in
# the environment still wins.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataset_curation.pretzel_set import (  # noqa: E402
    DROP_DUPLICATE,
    DROP_EXCLUDED,
    DROP_NO_SMILES,
    manifest_drop_reason,
)
from analysis.novelty.fplib import (  # noqa: E402
    DEFAULT_NBITS,
    DEFAULT_RADIUS,
    CountFPBuilder,
    count_fingerprint,
    open_maybe_gzip,
)
from modules.pretzel_log import default_procs, log  # noqa: E402

INDEX_COLUMNS = [
    "row",
    "pdb_id",
    "chain",
    "comp_id",
    "kind",
    "poly_type",
    "n_residues",
    "n_heavy_atoms",
    "n_records",
    "pdb_ids",
    "smiles",
]

_GEN = None
_NBITS = DEFAULT_NBITS


def _init_worker(radius: int, nbits: int) -> None:
    global _GEN, _NBITS
    from analysis.novelty.fplib import morgan_generator
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _GEN = morgan_generator(radius=radius, nbits=nbits)
    _NBITS = nbits


def _fingerprint(smiles: str) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """SMILES -> (bit indices, counts, heavy atoms), or None if RDKit cannot use it.

    The heavy-atom count comes back with the fingerprint because it is measured on the
    same molecule: it is the size the similarity actually saw, not a number copied from
    an upstream file.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    idx, cnt = count_fingerprint(mol, _GEN, _NBITS)
    if idx.size == 0:
        return None
    return idx, cnt, mol.GetNumHeavyAtoms()


def batched(it: Iterator, size: int) -> Iterator[List]:
    """Fixed-size batches.  Used to throttle the pool: ``imap`` would otherwise pull the
    whole input into the task queue, which for the PDB is gigabytes of SMILES."""
    batch: List = []
    for item in it:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------


def smiles_tsv_paths(target: str) -> List[str]:
    """Accept a single TSV, a directory holding ``rcsb_smiles.tsv.gz``, or a chunk dir.

    The merged file wins when it exists.  Falling back to the raw chunks is a convenience
    for a partial run; it globs, so a directory holding chunks from two different
    ``--chunk-entries`` settings would double-count.  Merge first if that is a risk.
    """
    if os.path.isfile(target):
        return [target]
    merged = os.path.join(target, "rcsb_smiles.tsv.gz")
    if os.path.isfile(merged):
        return [merged]
    for sub in ("chunks", "shards"):
        candidate = os.path.join(target, sub)
        if os.path.isdir(candidate):
            root = candidate
            break
    else:
        root = target
    parts = sorted(
        os.path.join(root, f) for f in os.listdir(root) if f.endswith((".tsv.gz", ".tsv"))
    )
    if not parts:
        raise SystemExit(f"no SMILES TSVs found under {target}")
    return parts


def iter_tsv_records(paths: Iterable[str], opts) -> Iterator[Dict[str, str]]:
    """Yield the usable rows of the archive pass, as dicts."""
    for path in paths:
        with open_maybe_gzip(path, "rt") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != len(header):
                    continue
                rec = dict(zip(header, parts))
                if rec.get("status") != "ok" or not rec.get("smiles"):
                    continue
                if opts.kinds and rec.get("kind") not in opts.kinds:
                    continue
                if opts.poly_types and rec.get("kind") == "polymer":
                    ptype = rec.get("poly_type", "")
                    if not any(p in ptype for p in opts.poly_types):
                        continue
                if opts.max_heavy_atoms:
                    try:
                        if int(rec.get("n_heavy_atoms") or 0) > opts.max_heavy_atoms:
                            continue
                    except ValueError:
                        pass
                yield rec




def iter_manifest_records(path: str, opts) -> Iterator[Dict[str, str]]:
    """Yield the benchmark peptides from a ``peptide_manifest.json``.

    The manifest has one record per peptide *chain*, which is not one record per peptide:
    an entry that crystallised four copies of the same macrocycle files four, three of them
    tagged ``duplicate_of_chain`` pointing at the copy the characterization picked as
    representative (which in turn lists ``chosen_among_copies``).  Counting all four would
    put the same molecule into the histogram four times, so only representatives are kept.

    Records carrying ``excluded_because`` are dropped too: those are chains the
    characterization ruled out of the benchmark entirely -- no non-self binding partner, or
    an unmodelled gap inside the sequence.  ``config_not_written`` is *not* a reason to drop
    a record: that flag only means the peptide overran Protenix's token budget, which says
    nothing about its chemistry.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = list(data.values())
    quiet = getattr(opts, "_manifest_reported", False)
    opts._manifest_reported = True  # the caller iterates twice; report the tally once
    n_total = n_dup = n_excluded = n_no_smiles = n_kept = 0
    for rec in data:
        if not isinstance(rec, dict):
            continue
        n_total += 1
        reason = manifest_drop_reason(
            rec,
            include_duplicate_chains=opts.include_duplicate_chains,
            include_excluded=opts.include_excluded,
        )
        if reason == DROP_DUPLICATE:
            n_dup += 1
            continue
        if reason == DROP_EXCLUDED:
            n_excluded += 1
            continue
        if reason == DROP_NO_SMILES:
            n_no_smiles += 1
            continue
        smi = (rec.get("smiles") or "").strip()
        n_kept += 1
        yield {
            "pdb_id": str(rec.get("pdb", rec.get("pdb_id", ""))).upper(),
            "chain": str(rec.get("chain", "")),
            "comp_id": "",
            "kind": "peptide",
            "poly_type": str(rec.get("category", "")),
            "n_residues": "",
            "n_heavy_atoms": "",
            "smiles": smi,
        }
    if not quiet:
        log(
            f"[info] manifest: {n_total} chain records -> {n_kept} peptides "
            f"({n_dup} duplicate copies, {n_excluded} excluded by the characterization, "
            f"{n_no_smiles} with no SMILES)"
        )


def record_key(rec: Dict[str, str]) -> bytes:
    return hashlib.blake2b(rec["smiles"].encode("utf-8"), digest_size=16).digest()


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------


def group_records(records: Iterator[Dict[str, str]], dedupe: bool):
    """First pass: assign a group id per distinct SMILES and collect its provenance."""
    order: Dict[bytes, int] = {}
    n_records: List[int] = []
    pdb_ids: List[List[str]] = []
    seen_pdb: List[set] = []
    n_in = 0
    for rec in records:
        # without dedupe every record gets its own group; the counter is just a unique key
        key = record_key(rec) if dedupe else n_in.to_bytes(8, "big")
        n_in += 1
        gid = order.get(key)
        if gid is None:
            gid = len(n_records)
            order[key] = gid
            n_records.append(0)
            pdb_ids.append([])
            seen_pdb.append(set())
        n_records[gid] += 1
        pid = rec.get("pdb_id", "")
        if pid and pid not in seen_pdb[gid]:
            seen_pdb[gid].add(pid)
            pdb_ids[gid].append(pid)
    return order, n_records, pdb_ids, n_in


def build(records_factory, opts) -> Tuple[int, int, int]:
    """Two passes: group by SMILES, then fingerprint each group's first occurrence."""
    t0 = time.time()
    order, n_records, pdb_ids, n_in = group_records(records_factory(), opts.dedupe)
    n_groups = len(n_records)
    log(f"[info] {n_in} records -> {n_groups} distinct molecules ({time.time() - t0:.0f}s)")

    # second pass: the first record of each group is its representative.  Streamed, not
    # materialised -- holding every distinct SMILES of the PDB in a list is gigabytes.
    emitted = np.zeros(n_groups, bool)

    def representatives() -> Iterator[Dict[str, str]]:
        counter = 0
        for rec in records_factory():
            key = record_key(rec) if opts.dedupe else counter.to_bytes(8, "big")
            counter += 1
            gid = order[key]
            if emitted[gid]:
                continue
            emitted[gid] = True
            rec["_gid"] = str(gid)
            yield rec

    builder = CountFPBuilder(opts.nbits)
    index_path = f"{opts.out}.index.tsv.gz"
    n_ok = n_bad = 0
    failed: List[Tuple[str, str, str, str]] = []
    t1 = time.time()

    with gzip.open(index_path, "wt", encoding="utf-8") as idx_fh:
        idx_fh.write("\t".join(INDEX_COLUMNS) + "\n")

        def consume(rec: Dict[str, str], fp) -> None:
            nonlocal n_ok, n_bad
            if fp is None:
                n_bad += 1
                failed.append(
                    (rec.get("pdb_id", ""), rec.get("auth_chain", rec.get("chain", "")),
                     rec.get("comp_id", ""), rec["smiles"][:200])
                )
                return
            gid = int(rec["_gid"])
            builder.add(fp[0], fp[1])
            n_heavy = fp[2]
            idx_fh.write(
                "\t".join(
                    [
                        str(n_ok),
                        rec.get("pdb_id", ""),
                        rec.get("auth_chain", rec.get("chain", "")),
                        rec.get("comp_id", ""),
                        rec.get("kind", ""),
                        rec.get("poly_type", ""),
                        rec.get("n_residues", ""),
                        str(n_heavy),
                        str(n_records[gid]),
                        ",".join(pdb_ids[gid]),
                        rec["smiles"],
                    ]
                )
                + "\n"
            )
            n_ok += 1

        done = 0
        if opts.procs > 1:
            import multiprocessing as mp

            ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
            batch_size = max(opts.procs * opts.chunksize * 8, 1000)
            with ctx.Pool(
                opts.procs, initializer=_init_worker, initargs=(opts.radius, opts.nbits)
            ) as pool:
                for batch in batched(representatives(), batch_size):
                    fps = pool.map(
                        _fingerprint, [r["smiles"] for r in batch], chunksize=opts.chunksize
                    )
                    for rec, fp in zip(batch, fps):
                        consume(rec, fp)
                    done += len(batch)
                    log(f"[info] fingerprinted {done}/{n_groups} ({time.time() - t1:.0f}s)")
        else:
            _init_worker(opts.radius, opts.nbits)
            for rec in representatives():
                consume(rec, _fingerprint(rec["smiles"]))
                done += 1
                if done % 20000 == 0:
                    log(f"[info] fingerprinted {done}/{n_groups} ({time.time() - t1:.0f}s)")

    if failed:
        with open(f"{opts.out}.failed.tsv", "w", encoding="utf-8") as fh:
            fh.write("pdb_id\tchain\tcomp_id\tsmiles_head\n")
            for row in failed:
                fh.write("\t".join(row) + "\n")
        log(f"[warn] {len(failed)} SMILES RDKit could not parse -> {opts.out}.failed.tsv")

    mat = builder.finish()
    mat.save(f"{opts.out}.npz")
    log(
        f"[done] {n_ok} fingerprints ({n_bad} unparseable), {mat.nnz} non-zero bits, "
        f"{time.time() - t0:.0f}s"
    )
    log(f"[done] wrote {opts.out}.npz and {index_path}")
    return n_in, n_ok, n_bad


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles-tsv", help="rcsb_extract_smiles.py output: file or directory")
    src.add_argument("--manifest", help="peptide_manifest.json from the config build")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--nbits", type=int, default=DEFAULT_NBITS)
    ap.add_argument("--radius", type=int, default=DEFAULT_RADIUS, help="2 == ECFP4")
    ap.add_argument("--procs", type=int, default=0,
                    help="worker processes; 0 (the default) uses every available core "
                         "minus --reserve-cores")
    ap.add_argument("--reserve-cores", type=int, default=16,
                    help="cores to leave for whatever else is running on the box "
                         "(default 16); only applies when --procs is 0")
    ap.add_argument("--chunksize", type=int, default=64)
    ap.add_argument("--dedupe", dest="dedupe", action="store_true", default=None,
                    help="one row per distinct SMILES (default for --smiles-tsv)")
    ap.add_argument("--no-dedupe", dest="dedupe", action="store_false",
                    help="one row per input record (default for --manifest)")
    ap.add_argument("--kinds", default="", help="comma list to keep, e.g. 'polymer' or 'ligand'")
    ap.add_argument("--poly-types", default="",
                    help="comma list of substrings, e.g. 'polypeptide' to drop nucleic acids")
    ap.add_argument("--max-heavy-atoms", type=int, default=0,
                    help="skip molecules above this size (0 keeps everything)")
    ap.add_argument("--include-duplicate-chains", action="store_true",
                    help="--manifest: keep chains tagged duplicate_of_chain as well as the "
                         "representative the characterization chose")
    ap.add_argument("--include-excluded", action="store_true",
                    help="--manifest: keep chains the characterization excluded from the "
                         "benchmark (excluded_because)")
    opts = ap.parse_args(argv)

    if opts.procs <= 0:
        visible = default_procs()
        opts.procs = max(1, visible - max(0, opts.reserve_cores))
        log(f"[info] {opts.procs} workers ({visible} cores visible, "
            f"{opts.reserve_cores} reserved for other jobs)")
    opts.kinds = {k.strip() for k in opts.kinds.split(",") if k.strip()}
    opts.poly_types = [p.strip() for p in opts.poly_types.split(",") if p.strip()]

    if opts.manifest:
        # the query side keeps one row per peptide chain: two entries depositing the same
        # molecule are two benchmark cases, and the histogram is over cases
        if opts.dedupe is None:
            opts.dedupe = False
        opts.kinds = set()
        opts.poly_types = []
        factory = lambda: iter_manifest_records(opts.manifest, opts)  # noqa: E731
    else:
        if opts.dedupe is None:
            opts.dedupe = True
        paths = smiles_tsv_paths(opts.smiles_tsv)
        log(f"[info] reading {len(paths)} SMILES file(s)")
        factory = lambda: iter_tsv_records(paths, opts)  # noqa: E731

    build(factory, opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
