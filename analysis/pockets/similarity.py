#!/usr/bin/env python3
"""
similarity.py -- step 2: pocket-to-pocket similarity, by each of the three published
recipes, each in a pocket-only and a pocket-plus-peptide form.

    python3 similarity.py --pockets /path/pocket_characterization --method all \
        --foldseek /path/foldseek/bin/foldseek --threads 8

Which recipe is which
=====================

A. ``runsnposes`` -- SuCOS x pocket coverage
--------------------------------------------
Runs N' Poses (bioRxiv 2025.02.03.636309; Nature Struct Mol Biol 2026;
github.com/plinder-org/runs-n-poses) is where the SuCOS-pocket similarity is defined and
released -- it is reproduced here because that is the metric Vilya-2's Fig. 1D uses. Only
Runs N' Poses itself was read for this; the definitions below come from its released
``similarity_scoring.py`` and from PLINDER, not from Vilya-2.

Its headline similarity is the released column
``sucos_shape_pocket_qcov``, and its own README defines it as "Multiplication of the
``sucos`` score and the pocket coverage" -- so it is a *product of a pocket term and a
ligand term*, and neither half is the whole metric. Both halves are transcribed here from
the released ``similarity_scoring.py`` and from PLINDER, which supplies the pocket half:

* **pocket term, ``pocket_qcov``.** PLINDER's
  ``get_similarity_scores.py::get_pocket_pli_scores`` counts the aligned residue pairs
  whose query residue is in the query pocket *and* whose target residue is in the target
  pocket, then divides by the number of pocket residues in the query. The alignment is a
  foldseek structural alignment of the **whole chains**, not of the pockets -- the pocket
  only restricts the counting. That is why :mod:`extract_pockets` writes ``receptor/``
  as well as ``pocket/``.

* **ligand term, ``sucos_shape``.** Crippen O3A alignment followed by
  ``rdShapeAlign.AlignMol``, then SuCOS as
  ``0.5 * featureMapScore + 0.5 * (1 - ShapeProtrudeDist)``, with the feature map built
  over Donor / Acceptor / NegIonizable / PosIonizable / ZnBinder / Aromatic / Hydrophobe /
  LumpedHydrophobe and normalised by ``min(n_features)``. Note what the ligand term is
  *not*: it is not measured in the pocket's frame. Runs N' Poses also publishes a
  ``sucos_protein`` computed after the foldseek transform, but the column its figures use
  is the shape-aligned one, so the peptides are overlaid on each other and the pocket term
  carries all of the "same site" information.

So the two forms this script writes are the metric's own two halves:
``pocket_qcov`` alone, and ``sucos_shape_pocket_qcov`` = ``sucos_shape * pocket_qcov``.
SuCOS is only evaluated for pairs foldseek reported, which is exactly what Runs N' Poses
does -- and is lossless for the product, since a pair with no alignment has
``pocket_qcov = 0`` and therefore a zero product whatever its SuCOS.

B. ``cpsea`` -- foldseek multimer TM-score
------------------------------------------
CPSea (NeurIPS 2025) measures its own diversity and novelty with
``foldseek easy-multimercluster`` and ``easy-multimersearch``, at the flags reproduced in
:data:`CPSEA_CLUSTER_FLAGS`. Its inputs are two-chain complexes, and the receptor chain is
already a pocket: ``Dataset_Curation/FindCP/find_cp.py`` keeps the receptor residues whose
CB lies within 20 Å of the peptide segment (``neighbors_20A = np.where(min_dist < 20)``),
excluding the five residues flanking it. So CPSea is also a pocket-plus-peptide comparison,
on a wider pocket than PXMeter's.

The two forms here change one thing and nothing else -- the same module at the same flags,
run on ``complex/`` (pocket + peptide, two chains) and on ``pocket/`` (pocket alone, one
chain). Similarity is ``complexqtmscore``, the complex TM-score normalised by query length.

C. ``interface`` -- foldseek interface TM-score
-----------------------------------------------
``easy-interfacesearch`` and ``easy-interfacecluster`` are master-only foldseek modules
(release 10 and bioconda predate them). Each extracts the interface from a multimer -- at
its own defaults, residues within 10 Å across the chain pair, minimum four per chain -- and
then runs the multimer search or cluster on the interfaces alone. On a two-chain
pocket+peptide complex that is a pocket-and-peptide comparison by construction, so there is
no pocket-only form of this method: an interface needs two chains.

One thing to know about ``easy-interfacesearch``: it injects
``--multimer-tm-threshold 0.4`` into the inner search regardless of what you asked for, and
on this dataset that alone cut the reported pairs from 191 to 18. It is overridden here.

A note on recall versus definition
==================================
Every threshold this script relaxes -- ``-e``, ``--exhaustive-search``,
``--multimer-tm-threshold`` -- decides *which pairs get reported*, never how a reported
number is computed. On 295 systems an exhaustive all-vs-all is seconds of work, so the
default is full recall: a pair missing from the output would be recorded as similarity zero
and would be indistinguishable from a pair that genuinely does not match.
``--search-preset plinder`` restores PLINDER's production settings (``-e 0.01``,
``--min-seq-id 0.2``, no exhaustive search) for method A, which were chosen for
archive-scale throughput; on the 12-system test slice they found 6 cross-pairs where the
exhaustive search found 66.

deps: numpy, rdkit, foldseek
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.pretzel_log import log  # noqa: E402
from analysis.pockets.pocketlib import (  # noqa: E402
    check_foldseek_lengths,
    foldseek_bin,
    matrix_from_pairs,
    read_tsv,
    require_module,
    run_foldseek,
    save_matrix,
    sid_of,
    write_rows,
)

# --------------------------------------------------------------------------------------
# published flag sets
# --------------------------------------------------------------------------------------

#: PLINDER's foldseek search settings, from ``plinder/data/pipeline/config.py::FoldseekConfig``
#: and ``get_similarity_scores.py::run_alignment``.
PLINDER_SEARCH_FLAGS = [
    "-a",
    "-e", "0.01",
    "-s", "11.0",
    "--max-seqs", "5000",
    "-c", "0.0",
    "--cov-mode", "2",
    "--min-seq-id", "0.2",
    "--sort-by-structure-bits", "0",
]

#: The same, with the throughput cutoffs opened up for an all-vs-all of a few hundred.
RECALL_SEARCH_FLAGS = [
    "-a",
    "-e", "10",
    "-s", "11.0",
    "--max-seqs", "5000",
    "-c", "0.0",
    "--cov-mode", "2",
    "--min-seq-id", "0.0",
    "--sort-by-structure-bits", "0",
    "--exhaustive-search", "1",
]

#: CPSea's clustering flags, verbatim from its README. These *define* a CPSea cluster, so
#: they are not relaxed.
CPSEA_CLUSTER_FLAGS = [
    "--alignment-type", "2",
    "--cov-mode", "0",
    "--min-seq-id", "0",
    "--multimer-tm-threshold", "0.65",
    "--chain-tm-threshold", "0.5",
    "--interface-lddt-threshold", "0.65",
]

#: ``easy-multimercluster`` needs at least two chains per structure: on the one-chain
#: pocket files it silently returns nothing but singletons -- 24HR/24HS/24HT cluster together
#: on the two-chain complexes and do not on the pockets, at pocket TM-scores of 0.92-0.93.
#: So the pocket-only set is clustered with the monomer module at the monomer analogue of
#: CPSea's threshold. This is an adaptation, not something CPSea published, and the output
#: column is named accordingly.
MONOMER_CLUSTER_FLAGS = [
    "--alignment-type", "2",
    "--cov-mode", "0",
    "--min-seq-id", "0",
    "-c", "0.0",
    "--tmscore-threshold", "0.65",
]

#: CPSea's search flags, verbatim, plus the recall settings. The thresholds set to 0 are
#: report filters; the TM-scores themselves are unaffected.
#:
#: ``--min-aligned-chains 2`` is foldseek's own default and is spelled out here because it
#: is the single biggest thing separating the two forms of this method. On a two-chain
#: complex it means a pair is reported only when the pocket *and* the peptide both align --
#: which is what "pocket + peptide similarity" should mean, and is the direct analogue of
#: Runs N' Poses multiplying a pocket term by a ligand term. It is also why the complex
#: matrix comes out roughly ten times sparser than the pocket one, and that gap is a result
#: about the benchmark rather than a tuning artefact. Monomers are exempt
#: (``--monomer-include-mode 0``), so the one-chain pocket run is unaffected. Override with
#: ``--min-aligned-chains 1`` to let a pocket-only match through the complex run.
CPSEA_SEARCH_FLAGS = [
    "--alignment-type", "2",
    "--tmscore-threshold", "0.0",
    "--max-seqs", "1000",
    "--multimer-tm-threshold", "0.0",
    "--chain-tm-threshold", "0.0",
    "--interface-lddt-threshold", "0.0",
    "--min-aligned-chains", "2",
    "-e", "10",
    "--exhaustive-search", "1",
]


def search_flags(min_aligned_chains: int) -> List[str]:
    flags = list(CPSEA_SEARCH_FLAGS)
    flags[flags.index("--min-aligned-chains") + 1] = str(min_aligned_chains)
    return flags

ALN_COLUMNS = [
    "query", "target", "qlen", "tlen", "alnlen", "qstart", "qend", "tstart", "tend",
    "qaln", "taln", "fident", "evalue", "bits", "qcov", "tcov", "lddt", "alntmscore",
    "qtmscore", "ttmscore",
]

#: ``easy-multimersearch``/``easy-interfacesearch`` write a ``_report`` whose first six
#: fields are fixed; this build appends more, so only the prefix is read.
REPORT_QUERY, REPORT_TARGET, REPORT_QTM, REPORT_TTM = 0, 1, 4, 5


# --------------------------------------------------------------------------------------
# SuCOS, transcribed from Runs N' Poses
# --------------------------------------------------------------------------------------

_SUCOS_STATE: dict = {}


def _sucos_setup():
    """Build the RDKit feature factory once. Kept lazy so the foldseek-only methods do not
    pay for it."""
    if _SUCOS_STATE:
        return _SUCOS_STATE
    import os
    from rdkit import RDConfig, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.FeatMaps import FeatMaps

    RDLogger.DisableLog("rdApp.*")
    fdef = AllChem.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    _SUCOS_STATE.update(
        fdef=fdef,
        params={k: FeatMaps.FeatMapParams() for k in fdef.GetFeatureFamilies()},
        families=(
            "Donor", "Acceptor", "NegIonizable", "PosIonizable", "ZnBinder",
            "Aromatic", "Hydrophobe", "LumpedHydrophobe",
        ),
        FeatMaps=FeatMaps,
    )
    return _SUCOS_STATE


def feature_map_score(mol_1, mol_2) -> float:
    st = _sucos_setup()
    FeatMaps = st["FeatMaps"]
    feat_lists = []
    for mol in (mol_1, mol_2):
        feat_lists.append([
            f for f in st["fdef"].GetFeaturesForMol(mol)
            if f.GetFamily() in st["families"]
        ])
    maps = [
        FeatMaps.FeatMap(feats=x, weights=[1] * len(x), params=st["params"])
        for x in feat_lists
    ]
    maps[0].scoreMode = FeatMaps.FeatMapScoreMode.All
    denom = min(maps[0].GetNumFeatures(), len(feat_lists[1]))
    if denom <= 0:
        return 0.0
    return maps[0].ScoreFeats(feat_lists[1]) / denom


def sucos_score(mol_1, mol_2) -> float:
    """SuCOS = half pharmacophore overlap, half shape overlap. Runs N' Poses' own form."""
    from rdkit.Chem import rdShapeHelpers

    fm = float(np.clip(feature_map_score(mol_1, mol_2), 0, 1))
    protrude = float(np.clip(
        rdShapeHelpers.ShapeProtrudeDist(mol_1, mol_2, allowReordering=False), 0, 1
    ))
    return 0.5 * fm + 0.5 * (1 - protrude)


def shape_align(reference, mobile) -> None:
    """Runs N' Poses' ``align_molecules``: Crippen O3A first, then shape alignment.

    Mutates ``mobile``'s conformer, which is why every caller works on a copy.
    """
    from rdkit import Chem
    from rdkit.Chem import rdShapeAlign

    o3a = Chem.rdMolAlign.GetCrippenO3A(mobile, reference, maxIters=100)
    o3a.Align()
    rdShapeAlign.AlignMol(reference, mobile, max_preiters=100, max_postiters=100)


_MOLS: dict = {}


def _sucos_worker_init(sdf_path: str) -> None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    _MOLS.clear()
    for mol in Chem.SDMolSupplier(sdf_path, sanitize=True, removeHs=True):
        if mol is None:
            continue
        _MOLS[mol.GetProp("_Name")] = mol
    _sucos_setup()


def _sucos_pair(pair: Tuple[str, str]) -> Tuple[str, str, Optional[float], str]:
    from rdkit import Chem

    a, b = pair
    ref, mob = _MOLS.get(a), _MOLS.get(b)
    if ref is None or mob is None:
        return a, b, None, "peptide molecule missing"
    try:
        ref = Chem.Mol(ref)
        mob = Chem.Mol(mob)
        shape_align(ref, mob)
        return a, b, float(sucos_score(ref, mob)), ""
    except Exception as exc:  # noqa: BLE001
        return a, b, None, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------------------
# method A: Runs N' Poses
# --------------------------------------------------------------------------------------

def pocket_coverage(row: dict, q_pocket: set, t_pocket: set) -> Optional[float]:
    """PLINDER's ``pocket_qcov`` for one foldseek alignment row.

    Walks the alignment columns, keeping a running residue index on each side, and counts
    the columns where both residues are pocket residues. The index arithmetic is only valid
    because :mod:`extract_pockets` renumbered every written chain ``1..N`` in file order and
    recorded pocket membership as those same ordinals.
    """
    if not q_pocket:
        return None
    qaln, taln = row["qaln"], row["taln"]
    qi, ti = int(row["qstart"]), int(row["tstart"])
    hits = 0
    for qc, tc in zip(qaln, taln):
        if qc != "-" and tc != "-":
            if qi in q_pocket and ti in t_pocket:
                hits += 1
            qi += 1
            ti += 1
        elif qc != "-":
            qi += 1
        elif tc != "-":
            ti += 1
    return hits / len(q_pocket)


def method_runsnposes(args, detail: dict, sids: Sequence[str]) -> None:
    binary = foldseek_bin(args.foldseek)
    work = args.out / "foldseek" / "runsnposes"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    aln = work / "receptor_aln.tsv"
    flags = PLINDER_SEARCH_FLAGS if args.search_preset == "plinder" else RECALL_SEARCH_FLAGS

    log("method A (Runs N' Poses): aligning whole pocket chains with foldseek")
    log(f"  search preset: {args.search_preset}")
    run_foldseek(binary, [
        "easy-search", args.pockets / "receptor", args.pockets / "receptor",
        aln, work / "tmp",
        "--threads", str(args.threads),
        "--format-output", ",".join(ALN_COLUMNS),
        *flags,
    ], log_path=work / "foldseek.log")

    rows = read_tsv(aln, ALN_COLUMNS)
    log(f"  {len(rows)} alignment rows")

    expected = {s: detail[s]["n_receptor_residues"] for s in sids}
    bad = check_foldseek_lengths(rows, expected)
    if bad:
        raise SystemExit(
            "foldseek did not read every residue that was written, so an alignment index "
            "no longer identifies a residue and pocket_qcov would be silently wrong:\n  "
            + "\n  ".join(bad[:10])
        )
    log("  every chain: foldseek read exactly the residues written")

    pockets = {s: set(detail[s]["pocket_ordinals"]) for s in sids}
    keep = set(sids)

    qcov: Dict[Tuple[str, str], float] = {}
    #: 1.0 for every ordered pair foldseek reported an alignment for, whatever the
    #: coverage came out as. This is the layer that separates the two very different
    #: things a ``pocket_qcov`` of zero can mean -- see the ``aligned`` matrix below.
    aligned: Dict[Tuple[str, str], float] = {}
    pair_rows: List[dict] = []
    for r in rows:
        q, t = sid_of(r["query"]), sid_of(r["target"])
        if q not in keep or t not in keep:
            continue
        cov = pocket_coverage(r, pockets[q], pockets[t])
        if cov is None:
            continue
        key = (q, t)
        aligned[key] = 1.0
        if cov > qcov.get(key, -1.0):
            qcov[key] = cov
        pair_rows.append({
            "query": q, "target": t, "pocket_qcov": f"{cov:.5f}",
            "lddt": r["lddt"], "alntmscore": r["alntmscore"],
            "qtmscore": r["qtmscore"], "fident": r["fident"], "evalue": r["evalue"],
        })

    # A self-hit must recover the whole pocket. If it does not, the ordinal bookkeeping is
    # broken and every other number in this method is meaningless.
    selfs = [qcov.get((s, s)) for s in sids]
    missing = [s for s, v in zip(sids, selfs) if v is None]
    imperfect = [(s, v) for s, v in zip(sids, selfs) if v is not None and v < 0.999]
    if missing:
        log(f"  WARNING: {len(missing)} system(s) had no self-hit, e.g. {missing[:4]}")
    if imperfect:
        raise SystemExit(
            "self-alignment does not recover the full pocket, so the alignment-to-residue "
            f"mapping is wrong: {imperfect[:5]}"
        )
    log(f"  self-coverage is 1.000 for all {len(sids) - len(missing)} systems with a self-hit")

    cross = {k: v for k, v in qcov.items() if k[0] != k[1] and v > 0}
    n_ordered = max(1, len(sids) * (len(sids) - 1))
    n_aligned = sum(1 for k in aligned if k[0] != k[1])
    log(f"  {len(cross)} ordered cross-pairs with pocket_qcov > 0 "
        f"({100 * len(cross) / n_ordered:.1f}% of all)")
    # The two kinds of zero, which the similarity matrix alone cannot tell apart. Reported
    # here because they are different statements about the benchmark: "these two proteins
    # are unrelated" and "these two proteins are the same fold with different pockets"
    # both arrive as similarity 0, and only the second is interesting.
    log(f"  of {n_ordered} ordered cross-pairs:")
    log(f"    {n_aligned:6d} ({100 * n_aligned / n_ordered:4.1f}%) foldseek aligned the "
        f"receptor chains")
    log(f"    {len(cross):6d} ({100 * len(cross) / n_ordered:4.1f}%) of those also share "
        f"pocket residues, so pocket_qcov > 0")
    log(f"    {n_aligned - len(cross):6d} ({100 * (n_aligned - len(cross)) / n_ordered:4.1f}%) "
        f"aligned but share no pocket residue -- same fold, different site")
    log(f"    {n_ordered - n_aligned:6d} ({100 * (n_ordered - n_aligned) / n_ordered:4.1f}%) "
        f"no alignment at all -- unrelated, or below foldseek's reporting threshold")

    # ---- the ligand half -------------------------------------------------------------
    sdf = args.pockets / "peptides.sdf"
    sucos: Dict[Tuple[str, str], float] = {}
    if not sdf.exists():
        log(f"  no {sdf}; skipping SuCOS. Re-run extract_pockets.py with --ccd for it.")
    else:
        pairs = sorted(cross)
        log(f"  SuCOS on {len(pairs)} pair(s) with a non-zero pocket term")
        t0 = time.time()
        failures: Counter = Counter()
        if args.threads > 1 and len(pairs) > 64:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=args.threads,
                                     initializer=_sucos_worker_init,
                                     initargs=(str(sdf),)) as pool:
                for i, (a, b, v, why) in enumerate(
                        pool.map(_sucos_pair, pairs, chunksize=32), start=1):
                    if v is None:
                        failures[why] += 1
                    else:
                        sucos[(a, b)] = v
                    if i % 5000 == 0:
                        log(f"    {i}/{len(pairs)}  {time.time() - t0:.0f}s")
        else:
            _sucos_worker_init(str(sdf))
            for a, b in pairs:
                _, _, v, why = _sucos_pair((a, b))
                if v is None:
                    failures[why] += 1
                else:
                    sucos[(a, b)] = v
        log(f"  {len(sucos)} SuCOS values in {time.time() - t0:.0f}s")
        for why, k in failures.most_common(5):
            log(f"    {k} failure(s): {why}")

    for row in pair_rows:
        v = sucos.get((row["query"], row["target"]))
        row["sucos_shape"] = f"{v:.5f}" if v is not None else ""
        row["sucos_shape_pocket_qcov"] = (
            f"{v * float(row['pocket_qcov']):.5f}" if v is not None else ""
        )
    write_rows(args.out / "pairs_runsnposes.tsv", pair_rows)

    m_qcov = matrix_from_pairs(sids, qcov, args.symmetrise)
    m_aligned = matrix_from_pairs(sids, aligned, "max")
    product = {k: sucos[k] * qcov[k] for k in sucos if k in qcov}
    m_prod = matrix_from_pairs(sids, product, args.symmetrise)
    m_sucos = matrix_from_pairs(sids, sucos, args.symmetrise)
    save_matrix(
        args.out / "sim_runsnposes.npz", sids,
        {"pocket_qcov": m_qcov,
         "chains_aligned": m_aligned,
         "sucos_shape_pocket_qcov": m_prod,
         "sucos_shape": m_sucos},
        meta={
            "method": "runsnposes",
            "reference": "Runs N' Poses / PLINDER pocket_qcov x RDKit SuCOS",
            "search_preset": args.search_preset,
            "symmetrise": args.symmetrise,
            "pocket_only_matrix": "pocket_qcov",
            "pocket_plus_peptide_matrix": "sucos_shape_pocket_qcov",
            "chains_aligned_note": (
                "1 where foldseek reported an alignment between the two receptor chains, "
                "0 where it reported none. Always symmetrised by max. This is not a "
                "similarity; it is the mask that says which pocket_qcov zeros are "
                "informative. A zero coverage on an ALIGNED pair means the two proteins "
                "are the same fold with non-overlapping pockets, which is a real and "
                "interesting statement. A zero coverage on an UNALIGNED pair means only "
                "that foldseek found no relation, which is the far commoner case and says "
                "nothing about the sites. Without this mask both are the same number and "
                "a reader cannot tell one from the other."
            ),
            "sucos_shape_note": (
                "sucos_shape is only evaluated where pocket_qcov > 0, which is what Runs "
                "N' Poses does and is lossless for the product. It is therefore NOT an "
                "all-pairs peptide-shape matrix and must not be read as one: an off-"
                "diagonal zero means 'the pockets did not align', not 'the peptides do "
                "not overlap'. For peptide shape on its own, see peptide_characterization."
            ),
        },
    )


# --------------------------------------------------------------------------------------
# methods B and C: foldseek multimer and interface
# --------------------------------------------------------------------------------------

def _read_report(path: Path) -> List[Tuple[str, str, float, float]]:
    out = []
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) <= REPORT_TTM:
            continue
        try:
            out.append((sid_of(parts[REPORT_QUERY]), sid_of(parts[REPORT_TARGET]),
                        float(parts[REPORT_QTM]), float(parts[REPORT_TTM])))
        except ValueError:
            continue
    return out


def _search_and_cluster(binary: str, module: str, cluster_module: Optional[str],
                        struct_dir: Path, work: Path, threads: int,
                        sids: Sequence[str], label: str,
                        cluster_flags: Sequence[str] = CPSEA_CLUSTER_FLAGS,
                        min_aligned_chains: int = 2,
                        ) -> Tuple[Dict[Tuple[str, str], float], List[dict], Dict[str, str]]:
    """One foldseek search plus, when asked, the published clustering of the same inputs."""
    work.mkdir(parents=True, exist_ok=True)
    out_prefix = work / label
    run_foldseek(binary, [
        module, struct_dir, struct_dir, out_prefix, work / f"tmp_{label}",
        "--threads", str(threads),
        "--format-output", "query,target,complexqtmscore,complexttmscore",
        *search_flags(min_aligned_chains),
    ], log_path=work / f"{label}.log")

    report = Path(f"{out_prefix}_report")
    if not report.exists():
        raise SystemExit(f"{module} wrote no report at {report}")
    keep = set(sids)
    pairs: Dict[Tuple[str, str], float] = {}
    rows: List[dict] = []
    for q, t, qtm, ttm in _read_report(report):
        if q not in keep or t not in keep:
            continue
        key = (q, t)
        if qtm > pairs.get(key, -1.0):
            pairs[key] = qtm
        rows.append({"query": q, "target": t, "complexqtmscore": f"{qtm:.5f}",
                     "complexttmscore": f"{ttm:.5f}"})

    clusters: Dict[str, str] = {}
    if cluster_module is not None:
        cl_prefix = work / f"{label}_clu"
        run_foldseek(binary, [
            cluster_module, struct_dir, cl_prefix, work / f"tmp_{label}_clu",
            "--threads", str(threads), *cluster_flags,
        ], log_path=work / f"{label}_cluster.log")
        tsv = Path(f"{cl_prefix}_cluster.tsv")
        if tsv.exists():
            for line in tsv.read_text().splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    clusters[sid_of(parts[1])] = sid_of(parts[0])
        else:
            log(f"  {cluster_module} wrote no {tsv.name}")
    return pairs, rows, clusters


def method_cpsea(args, sids: Sequence[str], cluster_cols: Dict[str, Dict[str, str]]) -> None:
    binary = foldseek_bin(args.foldseek)
    require_module(binary, "easy-multimersearch")
    work = args.out / "foldseek" / "cpsea"
    if work.exists():
        shutil.rmtree(work)

    log("method B (CPSea): foldseek multimer TM-score")
    matrices, meta_pairs = {}, {}
    for label, struct_dir, name, cl_mod, cl_flags, cl_col in [
        ("pocket", args.pockets / "pocket", "pocket_qtm",
         "easy-cluster", MONOMER_CLUSTER_FLAGS, "pocket_tm065_cluster"),
        ("complex", args.pockets / "complex", "complex_qtm",
         "easy-multimercluster", CPSEA_CLUSTER_FLAGS, "cpsea_complex_cluster"),
    ]:
        n_files = len(list(struct_dir.glob("*.pdb")))
        log(f"  {label}: {n_files} structure(s) in {struct_dir}")
        pairs, rows, clusters = _search_and_cluster(
            binary, "easy-multimersearch", cl_mod,
            struct_dir, work, args.threads, sids, label, cluster_flags=cl_flags,
            min_aligned_chains=args.min_aligned_chains,
        )
        cross = sum(1 for (a, b), v in pairs.items() if a != b and v > 0)
        log(f"  {label}: {len(pairs)} reported pair(s), {cross} ordered cross-pairs > 0")
        if clusters:
            log(f"  {label}: {len(set(clusters.values()))} cluster(s) over "
                f"{len(clusters)} structure(s) from {cl_mod}")
            cluster_cols[cl_col] = clusters
        write_rows(args.out / f"pairs_cpsea_{label}.tsv", rows)
        matrices[name] = matrix_from_pairs(sids, pairs, args.symmetrise)
        meta_pairs[name] = cross

    save_matrix(
        args.out / "sim_cpsea.npz", sids, matrices,
        meta={
            "method": "cpsea",
            "reference": "CPSea, foldseek easy-multimersearch / easy-multimercluster",
            "search_flags": search_flags(args.min_aligned_chains),
            "cluster_flags": CPSEA_CLUSTER_FLAGS,
            "symmetrise": args.symmetrise,
            "pocket_only_matrix": "pocket_qtm",
            "pocket_plus_peptide_matrix": "complex_qtm",
            "n_cross_pairs": meta_pairs,
        },
    )


def method_interface(args, sids: Sequence[str],
                     cluster_cols: Dict[str, Dict[str, str]]) -> None:
    binary = foldseek_bin(args.foldseek)
    require_module(binary, "easy-interfacesearch")
    work = args.out / "foldseek" / "interface"
    if work.exists():
        shutil.rmtree(work)

    log("method C (foldseek interface): easy-interfacesearch on the two-chain complexes")
    log("  no pocket-only form: an interface needs two chains")
    pairs, rows, clusters = _search_and_cluster(
        binary, "easy-interfacesearch", "easy-interfacecluster",
        args.pockets / "complex", work, args.threads, sids, "interface",
        min_aligned_chains=args.min_aligned_chains,
    )
    cross = sum(1 for (a, b), v in pairs.items() if a != b and v > 0)
    log(f"  {len(pairs)} reported pair(s), {cross} ordered cross-pairs > 0")
    if clusters:
        log(f"  {len(set(clusters.values()))} interface cluster(s) over {len(clusters)} "
            "structure(s)")
        cluster_cols["interface_cluster"] = clusters
    write_rows(args.out / "pairs_interface.tsv", rows)
    save_matrix(
        args.out / "sim_interface.npz", sids,
        {"interface_qtm": matrix_from_pairs(sids, pairs, args.symmetrise)},
        meta={
            "method": "interface",
            "reference": "foldseek easy-interfacesearch / easy-interfacecluster (master)",
            "search_flags": search_flags(args.min_aligned_chains),
            "cluster_flags": CPSEA_CLUSTER_FLAGS,
            "symmetrise": args.symmetrise,
            "pocket_plus_peptide_matrix": "interface_qtm",
        },
    )


# --------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pockets", required=True, type=Path,
                    help="output directory of extract_pockets.py")
    ap.add_argument("--out", type=Path, default=None,
                    help="where to write matrices (default: --pockets)")
    ap.add_argument("--method", default="all",
                    choices=["all", "runsnposes", "cpsea", "interface"])
    ap.add_argument("--foldseek", default=None, help="path to the foldseek binary")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--search-preset", default="recall", choices=["recall", "plinder"],
                    help="method A's foldseek search settings (default recall)")
    ap.add_argument("--min-aligned-chains", type=int, default=2,
                    help="foldseek's own default of 2 means a complex pair counts only "
                         "when pocket and peptide both align; 1 also reports pocket-only "
                         "matches inside the complex run")
    ap.add_argument("--symmetrise", default="max", choices=["max", "mean", "min"],
                    help="how to fold a directional metric into one number per pair")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = args.pockets

    detail = json.loads((args.pockets / "pockets.json").read_text())
    complex_dir = args.pockets / "complex"
    sids = sorted(s for s, d in detail.items() if d.get("ok"))
    with_complex = sorted(s for s in sids if (complex_dir / f"{s}.pdb").exists())
    log(f"{len(sids)} systems with a pocket; {len(with_complex)} also have a complex file")
    if len(with_complex) < len(sids):
        missing = sorted(set(sids) - set(with_complex))
        log(f"  no complex file (peptide too short for foldseek): {missing}")

    cluster_cols: Dict[str, Dict[str, str]] = {}
    if args.method in ("all", "runsnposes"):
        method_runsnposes(args, detail, sids)
        log("")
    if args.method in ("all", "cpsea"):
        method_cpsea(args, with_complex, cluster_cols)
        log("")
    if args.method in ("all", "interface"):
        method_interface(args, with_complex, cluster_cols)
        log("")

    if cluster_cols:
        # Merge rather than overwrite: running one --method at a time must not wipe the
        # cluster columns another method already wrote.
        existing: Dict[str, dict] = {}
        old_path = args.out / "clusters.tsv"
        if old_path.exists():
            with open(old_path, newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    existing[row["sid"]] = row
        value_cols: List[str] = []
        for row in existing.values():
            value_cols = [c for c in row if c != "sid"]
            break
        for col in cluster_cols:
            if col not in value_cols:
                value_cols.append(col)
        rows = []
        for s in sids:
            prev = existing.get(s, {})
            row = {"sid": s}
            for col in value_cols:
                row[col] = cluster_cols.get(col, {}).get(s, prev.get(col, ""))
            rows.append(row)
        write_rows(old_path, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
