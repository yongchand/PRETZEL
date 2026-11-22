#!/usr/bin/env python3
"""
rcsb_extract_smiles.py -- one canonical SMILES per molecule, for every entry in the
RCSB mmCIF mirror.

This is the expensive half of the novelty analysis and it is meant to be run exactly once.
Everything downstream (fingerprints, nearest-neighbour search, t-SNE) reads its output and
never touches the archive again.

What counts as "a molecule"
---------------------------
An mmCIF entry is a bag of entities, not a bag of molecules, so the two have to be
reconciled:

* **Polymer entities** are emitted through :func:`mmcif_reading.peptide_chain_smiles.chain_to_smiles`
  -- the same function that produced the benchmark peptides' SMILES.  That matters: it
  walks the covalent graph out from the polymer, so a chain with a covalently attached
  cofactor, a stapling linker or a terminal cap comes out as *one* molecule, exactly as the
  benchmark peptides did.  Comparing like with like is the whole point of the reference set.

* **Auth chains, not entities, are the unit of assembly**, because that is what
  ``chain_to_smiles`` selects on and because two polymer entities sharing one auth chain are
  usually one covalent molecule.  Every chain carrying polymer residues is assembled, even
  when several are copies of the same entity: copies are *not* reliably the same molecule
  once covalent attachments are included -- one copy of a peptide can carry a bonded ligand
  its twin does not, and measured on the benchmark entries 15 of 55 such copies differed
  from their twin by more than 0.3 Tanimoto.  Identical results collapse later, in
  ``build_fingerprints.py``, which deduplicates by canonical SMILES and keeps the
  provenance.  ``--collapse-chain-copies`` restores the cheaper one-per-entity-group pass
  for a fast survey, at the cost of those variants.

* **Free non-polymer entities** -- ligands, ions, buffer components -- are emitted from the
  CCD's own SMILES, which needs no assembly.  A non-polymer that is covalently attached to a
  polymer is *not* emitted separately: it was already consumed into that polymer's molecule,
  and emitting it again would put a fragment of a molecule into the reference set alongside
  the whole.

* **Branched entities** (oligosaccharides) are skipped unless ``--include-branched`` is
  given; they are recorded as skipped either way, so the omission is visible rather than
  silent.

Deliberate omissions, all of them recorded in the ``status`` column:

* Chains above ``--max-residues`` (default 3000) are counted but not assembled.  This is
  safe for a nearest-neighbour search -- the MinMax bound in ``fplib`` proves a molecule
  that large cannot be the closest match to a peptide -- but it does mean the reference set
  is not a complete census of very large assemblies.
* A free ligand made of several CCDs bonded to each other, and to nothing else, is emitted
  as its separate components.
* Waters are dropped everywhere.

Running it on many cores
------------------------
The work unit is a *chunk* of ``--chunk-entries`` entries, not a whole shard, because the
mirror's shards differ in size by an order of magnitude and a shard-per-task pass leaves
most of a 128-core box waiting on the last big one.  Two other things matter at that width:

* **Worker memory.**  A parsed CCD component costs ~37 kB and the library holds 51k of
  them, so an unbounded cache is ~2 GB *per worker*.  ``--ccd-cache-size`` (default 2000,
  ~80 MB) bounds it; a miss re-parses in 0.3 ms and the standard residues never leave.
* **Library threads.**  BLAS/OpenMP pools are pinned to one thread at import, since one
  process per core already saturates the machine.

    python3 rcsb_extract_smiles.py \
        --mmcif /path/to/pdb_dataset/mmCIF \
        --components /path/to/pdb_dataset/components.cif \
        --out /path/to/pdb_dataset/rcsb_smiles \
        --procs 0 --merge

``--procs 0`` uses every core the process is allowed (``sched_getaffinity``, so a taskset
or cgroup limit is respected).

Output is one gzipped TSV per chunk under ``<out>/chunks/``, plus a ``.done`` marker, so
the run is restartable: re-running skips finished chunks.  ``--merge`` concatenates the
chunks of the current plan -- and only those -- into ``<out>/rcsb_smiles.tsv.gz``.

deps: gemmi, rdkit (both via the repo helpers).  No scipy, no sklearn.
"""
from __future__ import annotations

import argparse
import gzip
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# one process per core means every library thread pool is oversubscription, so pin them
# before the imports that create them.  Set explicitly in the environment to override.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import gemmi  # noqa: E402

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.pretzel_log import default_procs  # noqa: E402
from modules.mmcif_reading.ccd_library import CCDLibrary, canonical_smiles  # noqa: E402
from modules.mmcif_reading.peptide_chain_smiles import WATER_CODES, chain_to_smiles  # noqa: E402

COLUMNS = [
    "pdb_id",
    "kind",  # polymer | ligand
    "entity_ids",
    "auth_chain",  # polymer rows only: the chain that was assembled
    "comp_id",  # ligand rows only: the CCD code
    "n_copies",  # chain copies this row stands for (>1 only with --collapse-chain-copies)
    "poly_type",
    "n_residues",
    "n_heavy_atoms",
    "n_fragments",
    "bond_orders_authoritative",  # False when connectivity had to be perceived from coords
    "status",
    "smiles",
]

_CCD: Optional[CCDLibrary] = None
_OPTS: Optional[argparse.Namespace] = None
_LIGAND_SMILES: Dict[str, Tuple[Optional[str], int, str]] = {}


class EntryTimeout(Exception):
    pass


def _alarm(signum, frame):  # noqa: ANN001, ARG001
    raise EntryTimeout()


def _s(value) -> str:
    """A cif value as a plain string: quotes stripped, ``.``/``?`` as empty."""
    if value is None:
        return ""
    out = gemmi.cif.as_string(value).strip()
    return "" if out in {".", "?"} else out


def entry_id_from_path(path: str) -> str:
    name = os.path.basename(path)
    for suffix in (".cif.gz", ".cif", ".gz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.upper()


def ligand_smiles(code: str, ccd: CCDLibrary) -> Tuple[Optional[str], int, str]:
    """CCD code -> (smiles, n_heavy_atoms, status), memoised for the worker's lifetime."""
    hit = _LIGAND_SMILES.get(code)
    if hit is not None:
        return hit
    comp = ccd.component(code)
    if comp is None:
        out: Tuple[Optional[str], int, str] = (None, 0, "error:ccd-missing")
    else:
        mol = comp.mol(explicit_h=False)
        if mol is None:
            out = (None, 0, "error:ccd-unbuildable")
        else:
            smi = canonical_smiles(mol, stereo=True)
            n_heavy = mol.GetNumHeavyAtoms()
            out = (smi, n_heavy, "ok") if smi else (None, n_heavy, "error:ccd-smiles-failed")
    _LIGAND_SMILES[code] = out
    return out


def scan_entities(block: gemmi.cif.Block):
    """Read the entity tables and the atom_site chain/entity map in one pass.

    Returns ``(entity_type, poly_type, chain_polymer_entities, entity_asyms, asym_comps)``.
    """
    entity_type: Dict[str, str] = {}
    for row in block.find("_entity.", ["id", "type"]):
        entity_type[_s(row[0])] = _s(row[1]).lower()

    poly_type: Dict[str, str] = {}
    for row in block.find("_entity_poly.", ["entity_id", "type"]):
        poly_type[_s(row[0])] = _s(row[1])

    chain_polymer_entities: Dict[str, Set[str]] = {}
    entity_asyms: Dict[str, Set[str]] = {}
    asym_comps: Dict[str, Set[str]] = {}

    table = block.find(
        "_atom_site.",
        ["label_entity_id", "auth_asym_id", "label_asym_id", "label_comp_id"],
    )
    for row in table:
        ent = _s(row[0])
        comp = _s(row[3]).upper()
        if comp in WATER_CODES:
            continue
        if entity_type.get(ent) == "water":
            continue
        auth = _s(row[1])
        asym = _s(row[2])
        entity_asyms.setdefault(ent, set()).add(asym)
        asym_comps.setdefault(asym, set()).add(comp)
        if entity_type.get(ent) == "polymer":
            chain_polymer_entities.setdefault(auth, set()).add(ent)

    return entity_type, poly_type, chain_polymer_entities, entity_asyms, asym_comps


def entry_records(path: str, ccd: CCDLibrary, opts) -> Tuple[List[List[str]], List[str]]:
    """Every molecule of one mmCIF file, as TSV-ready rows."""
    rows: List[List[str]] = []
    notes: List[str] = []
    pdb_id = entry_id_from_path(path)

    try:
        block = gemmi.cif.read(path).sole_block()
    except Exception as exc:  # noqa: BLE001
        return rows, [f"{pdb_id}\tparse-failed\t{type(exc).__name__}: {exc}"]

    real_id = _s(block.find_value("_entry.id"))
    if real_id:
        pdb_id = real_id.upper()

    ent_type, poly_type, chain_ents, entity_asyms, asym_comps = scan_entities(block)

    # ---- polymers -------------------------------------------------------------------
    # every polymer-bearing chain, unless the caller asked for one per entity group
    groups: Dict[Tuple[str, ...], List[str]] = {}
    for auth, ents in chain_ents.items():
        key = tuple(sorted(ents)) if opts.collapse_chain_copies else (auth,)
        groups.setdefault(key, []).append(auth)

    consumed_asyms: Set[str] = set()
    for key, chains in sorted(groups.items()):
        chains = sorted(chains)
        rep = chains[0]
        ents = tuple(sorted(chain_ents[rep]))
        ptypes = ";".join(sorted({poly_type.get(e, "") for e in ents if poly_type.get(e)}))
        head = [pdb_id, "polymer", ",".join(ents), rep, "", str(len(chains)), ptypes]
        try:
            res = chain_to_smiles(
                path, rep, ccd, block=block, max_residues=opts.max_residues
            )
        except EntryTimeout:
            raise
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{pdb_id}\t{rep}\tassembly-raised\t{type(exc).__name__}: {exc}")
            rows.append(head + ["", "", "", "", f"error:{type(exc).__name__}", ""])
            continue

        n_res = len(res.residues)
        consumed_asyms.update(res.fragments_included)

        if n_res > opts.max_residues:
            rows.append(
                head
                + [str(n_res), "", "", "", f"skipped:over-{opts.max_residues}-residues", ""]
            )
            continue
        if res.error is not None or not res.smiles:
            rows.append(head + [str(n_res), "", "", "", f"error:{res.error or 'no-smiles'}", ""])
            continue

        mol = res.assembly.mol if res.assembly else None
        n_heavy = mol.GetNumHeavyAtoms() if mol is not None else 0
        rows.append(
            head
            + [
                str(n_res),
                str(n_heavy),
                str(res.num_fragments()),
                "1" if res.bond_orders_authoritative else "0",
                "ok",
                res.smiles,
            ]
        )

    # ---- free ligands ---------------------------------------------------------------
    # a non-polymer entity whose atoms were pulled into a polymer's covalent molecule is
    # already represented; only the ones left over are their own molecules
    emitted: Set[str] = set()
    for ent, etype in sorted(ent_type.items()):
        if etype not in {"non-polymer", "branched", "macrolide"}:
            continue
        free_asyms = [a for a in sorted(entity_asyms.get(ent, ())) if a not in consumed_asyms]
        if not free_asyms:
            continue
        if etype != "non-polymer" and not opts.include_branched:
            rows.append([pdb_id, "ligand", ent, "", "", str(len(free_asyms)), "",
                         "", "", "", "", f"skipped:{etype}-entity", ""])
            continue
        codes: Set[str] = set()
        for asym in free_asyms:
            codes.update(asym_comps.get(asym, ()))
        for code in sorted(codes):
            if code in emitted:
                continue
            emitted.add(code)
            smi, n_heavy, status = ligand_smiles(code, ccd)
            rows.append([pdb_id, "ligand", ent, "", code, str(len(free_asyms)), "",
                         "1", str(n_heavy), "1", "1", status, smi or ""])

    return rows, notes


@dataclass(frozen=True)
class Chunk:
    """A unit of work: some of one shard's entries, sized so 128 cores stay busy."""

    chunk_id: str
    shard: str
    paths: Tuple[str, ...]


def plan_chunks(mmcif_root: str, shards: List[str], chunk_entries: int, limit: int) -> List[Chunk]:
    """Split the mirror into equal-sized chunks of entries.

    Shards are wildly uneven -- the biggest holds several hundred entries and the smallest a
    handful -- so a shard-per-task pass leaves most of 128 cores idle waiting on the last
    big shard.  Chunking caps any one task at ``chunk_entries`` entries, which puts the
    tail at about a minute regardless of how the archive is divided.

    The chunk id encodes its own definition (shard, offset, size), so a ``.done`` marker can
    only ever match the exact set of files it was written for; changing ``--chunk-entries``
    between runs produces different ids rather than a silently mismatched restart.
    """
    chunks: List[Chunk] = []
    for shard in shards:
        shard_dir = os.path.join(mmcif_root, shard)
        if not os.path.isdir(shard_dir):
            print(f"[warn] no such shard: {shard_dir}", flush=True)
            continue
        files = sorted(f for f in os.listdir(shard_dir) if f.endswith((".cif.gz", ".cif")))
        if limit:
            files = files[:limit]
        for start in range(0, len(files), chunk_entries):
            part = files[start : start + chunk_entries]
            chunks.append(
                Chunk(
                    chunk_id=f"{shard}_{start:06d}_{len(part)}",
                    shard=shard,
                    paths=tuple(os.path.join(shard_dir, f) for f in part),
                )
            )
    return chunks


def process_chunk(chunk: Chunk) -> Tuple[str, int, int, float, str]:
    """Assemble every entry of one chunk into one gzipped TSV."""
    assert _CCD is not None and _OPTS is not None
    opts = _OPTS
    out_tsv = os.path.join(opts.out, "chunks", f"{chunk.chunk_id}.tsv.gz")
    out_log = os.path.join(opts.out, "chunks", f"{chunk.chunk_id}.log")
    done = os.path.join(opts.out, "chunks", f"{chunk.chunk_id}.done")

    t0 = time.time()
    n_rows = 0
    notes: List[str] = []
    tmp = out_tsv + ".partial"
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            fh.write("\t".join(COLUMNS) + "\n")
            for path in chunk.paths:
                if opts.entry_timeout and hasattr(signal, "SIGALRM"):
                    signal.setitimer(signal.ITIMER_REAL, opts.entry_timeout)
                try:
                    rows, entry_notes = entry_records(path, _CCD, opts)
                except EntryTimeout:
                    notes.append(f"{entry_id_from_path(path)}\ttimeout\t{opts.entry_timeout}s")
                    continue
                except Exception as exc:  # noqa: BLE001
                    notes.append(
                        f"{entry_id_from_path(path)}\tentry-raised\t{type(exc).__name__}: {exc}"
                    )
                    continue
                finally:
                    if opts.entry_timeout and hasattr(signal, "SIGALRM"):
                        signal.setitimer(signal.ITIMER_REAL, 0)
                notes.extend(entry_notes)
                for row in rows:
                    fh.write("\t".join(row) + "\n")
                    n_rows += 1
        os.replace(tmp, out_tsv)
    except Exception:  # noqa: BLE001
        if os.path.exists(tmp):
            os.remove(tmp)
        return chunk.chunk_id, 0, len(chunk.paths), time.time() - t0, traceback.format_exc(limit=3)

    with open(out_log, "w", encoding="utf-8") as fh:
        fh.write("\n".join(notes) + ("\n" if notes else ""))
    Path(done).write_text(f"{len(chunk.paths)} entries\t{n_rows} rows\n", encoding="utf-8")
    return chunk.chunk_id, n_rows, len(chunk.paths), time.time() - t0, ""


def _init_worker(opts) -> None:
    global _CCD, _OPTS
    _OPTS = opts
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm)
    _CCD = CCDLibrary(
        opts.components,
        cache_dir=opts.ccd_cache or None,
        cache_size=opts.ccd_cache_size or None,
    )


def merge_chunks(out_dir: str, chunks: List[Chunk]) -> str:
    """Concatenate this plan's chunk TSVs into one, keeping a single header.

    Driven by the plan rather than a glob so that chunk files left over from a run with a
    different ``--chunk-entries`` cannot silently duplicate entries into the merged file.
    """
    chunk_dir = os.path.join(out_dir, "chunks")
    wanted = [f"{c.chunk_id}.tsv.gz" for c in chunks]
    on_disk = {f for f in os.listdir(chunk_dir) if f.endswith(".tsv.gz")}
    stale = on_disk - set(wanted)
    if stale:
        print(
            f"[warn] {len(stale)} chunk file(s) in {chunk_dir} are not part of this plan "
            f"(a previous --chunk-entries?) and were not merged",
            flush=True,
        )
    merged = os.path.join(out_dir, "rcsb_smiles.tsv.gz")
    missing = 0
    with gzip.open(merged, "wt", encoding="utf-8") as out:
        out.write("\t".join(COLUMNS) + "\n")
        for name in wanted:
            path = os.path.join(chunk_dir, name)
            if not os.path.exists(path):
                missing += 1
                continue
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                next(fh, None)  # drop the per-chunk header
                for line in fh:
                    out.write(line)
    if missing:
        print(f"[warn] {missing} chunk(s) of this plan have no output and were skipped", flush=True)
    return merged


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mmcif", required=True, help="root of the divided mmCIF mirror")
    ap.add_argument("--components", required=True, help="RCSB components.cif")
    ap.add_argument("--ccd-cache", default="", help="dir for the components.cif offset cache")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--procs", type=int, default=0,
                    help="worker processes; 0 (the default) uses every available core")
    ap.add_argument("--chunk-entries", type=int, default=100,
                    help="entries per work unit; smaller balances better, larger has less "
                         "per-task overhead")
    ap.add_argument("--ccd-cache-size", type=int, default=2000,
                    help="parsed CCD components held per worker; 0 means unbounded, which "
                         "grows to ~2 GB per worker over a full archive pass")
    ap.add_argument("--max-tasks-per-child", type=int, default=50,
                    help="recycle a worker after this many chunks; 0 disables")
    ap.add_argument("--max-residues", type=int, default=3000,
                    help="chains longer than this are counted but not assembled")
    ap.add_argument("--entry-timeout", type=float, default=300.0,
                    help="per-entry wall-clock cap in seconds; 0 disables")
    ap.add_argument("--include-branched", action="store_true",
                    help="also emit branched (oligosaccharide) entities")
    ap.add_argument("--collapse-chain-copies", action="store_true",
                    help="assemble one chain per entity group instead of every chain; "
                         "faster, but loses copies that differ in covalent attachments")
    ap.add_argument("--shards", default="", help="comma list, or a file, of shards to do")
    ap.add_argument("--limit-entries", type=int, default=0,
                    help="first N entries per shard (testing)")
    ap.add_argument("--redo", action="store_true", help="ignore .done markers")
    ap.add_argument("--merge", action="store_true", help="concatenate chunks when finished")
    opts = ap.parse_args(argv)

    if opts.procs <= 0:
        opts.procs = default_procs()
    os.makedirs(os.path.join(opts.out, "chunks"), exist_ok=True)

    if opts.shards:
        if os.path.exists(opts.shards):
            wanted = [s.strip() for s in Path(opts.shards).read_text().split() if s.strip()]
        else:
            wanted = [s.strip() for s in opts.shards.split(",") if s.strip()]
    else:
        wanted = sorted(
            d for d in os.listdir(opts.mmcif) if os.path.isdir(os.path.join(opts.mmcif, d))
        )

    t_plan = time.time()
    chunks = plan_chunks(opts.mmcif, wanted, opts.chunk_entries, opts.limit_entries)
    n_entries = sum(len(c.paths) for c in chunks)
    print(
        f"[info] {len(wanted)} shards, {n_entries} entries, {len(chunks)} chunks of up to "
        f"{opts.chunk_entries} ({time.time() - t_plan:.0f}s to plan)",
        flush=True,
    )

    todo = [
        c
        for c in chunks
        if opts.redo or not os.path.exists(os.path.join(opts.out, "chunks", f"{c.chunk_id}.done"))
    ]
    # longest first: with a fixed chunk size only the shards' remainders are short, but
    # dispatching those last still keeps every worker busy right up to the end
    todo.sort(key=lambda c: (-len(c.paths), c.chunk_id))
    print(
        f"[info] {len(todo)} chunks to do ({len(chunks) - len(todo)} already done), "
        f"{opts.procs} workers",
        flush=True,
    )
    if not todo:
        if opts.merge:
            print(f"[done] merged -> {merge_chunks(opts.out, chunks)}", flush=True)
        return 0

    t0 = time.time()
    total_rows = total_entries = 0
    failures = 0

    def report(i: int, chunk_id: str, rows: int, files: int, dt: float, err: str) -> None:
        nonlocal failures
        if err:
            failures += 1
            print(f"[{i}/{len(todo)}] {chunk_id}: FAILED\n{err}", flush=True)
            return
        if i % 25 == 0 or i == len(todo):
            elapsed = time.time() - t0
            rate = total_entries / elapsed if elapsed else 0.0
            left = (n_entries - total_entries) / rate if rate else float("nan")
            print(
                f"[{i}/{len(todo)}] {chunk_id}: {total_entries} entries done, "
                f"{total_rows} molecules, {rate:.0f} entries/s, ~{left / 60:.0f} min left",
                flush=True,
            )

    if opts.procs > 1:
        import multiprocessing as mp

        ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        pool_kwargs = {}
        if opts.max_tasks_per_child > 0:
            pool_kwargs["maxtasksperchild"] = opts.max_tasks_per_child
        with ctx.Pool(
            opts.procs, initializer=_init_worker, initargs=(opts,), **pool_kwargs
        ) as pool:
            for i, (cid, rows, files, dt, err) in enumerate(
                pool.imap_unordered(process_chunk, todo), 1
            ):
                total_rows += rows
                total_entries += files
                report(i, cid, rows, files, dt, err)
    else:
        _init_worker(opts)
        for i, chunk in enumerate(todo, 1):
            cid, rows, files, dt, err = process_chunk(chunk)
            total_rows += rows
            total_entries += files
            report(i, cid, rows, files, dt, err)

    print(
        f"[done] {total_entries} entries -> {total_rows} molecules in "
        f"{time.time() - t0:.0f}s ({failures} chunks failed)",
        flush=True,
    )
    if opts.merge:
        print(f"[done] merged -> {merge_chunks(opts.out, chunks)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
