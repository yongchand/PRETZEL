#!/usr/bin/env python3
"""
extract_pockets.py -- step 1: the pocket of every benchmark system, on disk.

    python3 extract_pockets.py \
        --manifest    /path/peptide_benchmark_work/configs_v8/peptide_manifest.json \
        --annotations /path/peptide_benchmark_work/peptides_list.csv \
        --cif-dir     /path/peptide_benchmark_work/cifs_used \
        --ccd         /path/peptide_benchmark_work/components.cif \
        --out         /path/peptide_benchmark_work/pocket_characterization \
        --no-sdf

What it produces
----------------
``pockets.tsv``     one row per system: the pocket's size, what the single-chain
                    restriction discarded, and every label the figures colour by.
``pockets.json``    the same thing machine-readable, plus the pocket residue *ordinals*
                    that :mod:`similarity` needs to turn a foldseek alignment back into a
                    pocket coverage, and the residues' deposited ``comp_id``, which
                    :mod:`pocket_chemistry` needs and which survives nowhere else on disk.
``receptor/*.pdb``  the whole primary pocket chain.
``pocket/*.pdb``    the pocket residues alone.
``complex/*.pdb``   pocket residues (chain R) + peptide (chain L).
``peptides.sdf``    the peptides with their crystallographic coordinates, for SuCOS.

The pocket definition, the peptide tracing and the reason the files look the way they do
are all in :mod:`pocketlib` -- read its docstring first; this script is the driver.

Why the peptide SDF is optional -- and now usually unwanted
----------------------------------------------------------
Assembling an RDKit molecule per peptide needs ``components.cif`` (~0.5 GB) and is most of
the runtime. The only thing that ever read it was the SuCOS term, which is a *peptide*
shape overlap and carries no pocket information at all; now that the analysis is
pocket-only, nothing downstream wants it, so ``--no-sdf`` is the normal way to run this.
``--ccd`` is still worth passing without it: it is what maps a modified receptor residue
onto its standard parent (MSE to MET, PTR to TYR), and foldseek needs that.

deps: gemmi, numpy, rdkit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gemmi  # noqa: E402

from modules.mmcif_reading.ccd_library import CCDLibrary  # noqa: E402
from modules.pretzel_log import log  # noqa: E402
from analysis.pockets.pocketlib import (  # noqa: E402
    MIN_FOLDSEEK_CA,
    POCKET_RADIUS_A,
    SELECT_MODES,
    build_pocket,
    load_systems,
    peptide_mol_3d,
    write_rows,
    write_structure_sets,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path,
                    help="peptide_manifest.json -- source of target_chains")
    ap.add_argument("--jobs", type=Path, default=None,
                    help="cofold_jobs.csv from a config build -- per-chain figure labels, and the "
                         "set itself under --select jobs")
    ap.add_argument("--annotations", type=Path, default=None,
                    help="the curated entry list (peptides_list.csv) -- per-entry figure labels. Covers "
                         "every entry, so chains outside the job list still get a real "
                         "cyclization label instead of a blank")
    ap.add_argument("--select", choices=SELECT_MODES, default="representatives",
                    help="which chains are the benchmark: 'representatives' (default, 291, "
                         "the same predicate pretzel_set.py uses), 'jobs' (a v7 job list, "
                         "295, superseded -- it misses six real representatives), or 'all' "
                         "(every copy, including redundant ones)")
    ap.add_argument("--cif-dir", required=True, type=Path, help="directory of entry mmCIFs")
    ap.add_argument("--ccd", type=Path, default=None,
                    help="components.cif. Needed for the peptide SDF and for mapping "
                         "modified receptor residues onto their standard parent")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--radius", type=float, default=POCKET_RADIUS_A,
                    help=f"pocket radius in A (default {POCKET_RADIUS_A:g}, PXMeter's)")
    ap.add_argument("--no-sdf", action="store_true", help="skip the peptide SDF")
    ap.add_argument("--limit", type=int, default=0, help="first N systems only (debugging)")
    args = ap.parse_args(argv)

    log(f"loading systems from {args.manifest}")
    systems = load_systems(args.manifest, args.jobs, args.annotations,
                           select=args.select)
    if args.limit:
        systems = systems[: args.limit]
    log(f"  {len(systems)} systems, {len({s.pdb for s in systems})} entries")

    ccd = None
    if args.ccd is not None:
        log(f"loading CCD from {args.ccd}")
        ccd = CCDLibrary(str(args.ccd))
        log(f"  {len(ccd)} components")
    elif not args.no_sdf:
        log("no --ccd given, so no peptide SDF will be written (method A needs it)")

    want_sdf = bool(ccd) and not args.no_sdf
    writer = None
    if want_sdf:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        args.out.mkdir(parents=True, exist_ok=True)
        writer = Chem.SDWriter(str(args.out / "peptides.sdf"))

    rows, detail = [], {}
    failures: Counter = Counter()
    mol_failures = []
    t0 = time.time()

    # One entry can hold several peptide chains, and parsing an mmCIF is the expensive
    # part, so the block is parsed once per entry and handed to every chain of it.
    by_entry: dict = {}
    for s in systems:
        by_entry.setdefault(s.pdb, []).append(s)

    for n, (pdb, group) in enumerate(sorted(by_entry.items()), start=1):
        cif = args.cif_dir / f"{pdb}.cif"
        block = None
        if cif.exists():
            try:
                block = gemmi.cif.read(str(cif)).sole_block()
            except Exception as exc:  # noqa: BLE001
                log(f"  {pdb}: cannot parse mmCIF: {exc}")
        for s in group:
            if not cif.exists():
                pk = build_pocket(s, cif, ccd, radius=args.radius)
                pk.error = f"mmCIF not found: {cif}"
            else:
                pk = build_pocket(s, cif, ccd, radius=args.radius, block=block)
            rows.append(pk.row())
            if pk.error:
                failures[pk.error.split(":")[0][:60]] += 1
            detail[s.sid] = pk.detail()
            if not pk.ok:
                continue
            write_structure_sets(pk, args.out)
            if writer is not None:
                mol, why = peptide_mol_3d(pk, cif, ccd, block=block)
                if mol is None:
                    mol_failures.append((s.sid, why))
                else:
                    writer.write(mol)
        if n % 40 == 0:
            log(f"  {n}/{len(by_entry)} entries, {time.time() - t0:.0f}s")

    if writer is not None:
        writer.close()

    write_rows(args.out / "pockets.tsv", rows)
    (args.out / "pockets.json").write_text(json.dumps(detail, indent=1))
    log(f"  wrote {args.out / 'pockets.json'}")

    # ---- what the reader needs to know before trusting the figures -------------------
    ok = [r for r in rows if r["ok"]]
    log("")
    log(f"{len(ok)}/{len(rows)} systems have a pocket PXMeter would score")
    if failures:
        log("  systems without one:")
        for reason, k in failures.most_common():
            log(f"    {k:4d}  {reason}")
    if mol_failures:
        log(f"  {len(mol_failures)} peptide(s) could not be assembled for SuCOS:")
        for sid, why in mol_failures[:8]:
            log(f"    {sid}: {why}")

    if ok:
        import numpy as np
        pocket = np.array([r["n_pocket_ca"] for r in ok], dtype=float)
        multi = [r for r in ok if r["n_near_chains"] > 1]
        pep = np.array([r["n_peptide_residues_foldseek"] for r in ok], dtype=float)
        stub = [r for r in ok if r["n_peptide_residues_foldseek"] < MIN_FOLDSEEK_CA]
        log("")
        log(f"pocket size: median {np.median(pocket):.0f} CA "
            f"(range {pocket.min():.0f}-{pocket.max():.0f})")
        log(f"the single-chain restriction: {len(multi)}/{len(ok)} systems have CA within "
            f"{args.radius:g} A on more than one declared target chain; over those it keeps "
            f"a median {np.median([r['n_pocket_ca'] / r['n_near_ca'] for r in multi]) * 100:.0f}%"
            f" of the near CA" if multi else
            "the single-chain restriction discards nothing: every pocket lines one chain")
        seg = np.array([r["n_pocket_segments"] for r in ok], dtype=float)
        longest = np.array([r["longest_segment_frac"] for r in ok], dtype=float)
        log(f"pocket topology: median {np.median(seg):.0f} contiguous segment(s), longest "
            f"a median {np.median(longest) * 100:.0f}% of the pocket; "
            f"{int((seg == 1).sum())} pocket(s) are one unbroken stretch")
        log(f"peptide as foldseek sees it: median {np.median(pep):.0f} of "
            f"{np.median([r['n_peptide_residues'] for r in ok]):.0f} residues carry a CA")
        if stub:
            log(f"  {len(stub)} peptide(s) have fewer than {MIN_FOLDSEEK_CA} CA and get no "
                "complex file, so the foldseek methods cannot see them at all:")
            for r in stub[:8]:
                log(f"    {r['sid']}: {r['n_peptide_residues_foldseek']} CA of "
                    f"{r['n_peptide_residues']} residues")
    log(f"\ndone in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
