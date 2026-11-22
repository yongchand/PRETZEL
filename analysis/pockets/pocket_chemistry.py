#!/usr/bin/env python3
"""
pocket_chemistry.py -- what each benchmark pocket is *made of*, as size-free descriptors.

    python3 pocket_chemistry.py \
        --pockets /path/peptide_benchmark_work/pocket_characterization \
        --cif-dir /path/peptide_benchmark_work/cifs_used

Reads ``pockets.json`` and the entry mmCIFs; writes ``pocket_chemistry.tsv`` (one row per
system) and ``pocket_chemistry_summary.tsv`` (the distribution of each feature over the
set). The table is the output; nothing in this tree embeds it.

Why this cannot read the PDB files
----------------------------------
It would be natural to point a structure tool at ``pocket/*.pdb`` and measure it. That
gives wrong answers, for two independent reasons, and both are silent:

1. **The files hold at most ``N, CA, C, O, CB``.** There are no side chains, so any
   surface, volume or packing measured on them is a measurement of a poly-alanine
   skeleton, not of the pocket.
2. **Every residue is renamed into the standard 20.** A modified residue goes in under its
   CCD parent where it has one (MSE as MET, PTR as TYR), which is honest, but a residue
   with *no* standard parent is written as ALA when a CB was seen and GLY when it was not.
   Counting those as alanine and glycine would understate how non-canonical the interface
   is, and there is nothing in the file that says it happened.

``pockets.json`` now carries each pocket residue's deposited ``comp_id`` and its CCD
``parent_comp_id`` for exactly this reason, so the composition half of this module needs no
structure file at all. The interface half does need coordinates, and it goes back to the
mmCIF for them.

Size is held out, not used
--------------------------
Every feature here is a **fraction or a ratio**, so the number of residues in the pocket
cancels by construction. That is the same discipline
the peptide-side descriptor work adopted after the count-fingerprint t-SNE
turned out to be four-fifths a molecular-size axis (R^2 = 0.81 regressing log10 heavy atoms
on the two coordinates). ``n_pocket_ca`` is deliberately *not* a feature; it is carried
alongside as the thing any embedding of this table gets checked against.

The pocket-only coverage map does not have that problem -- log10 pocket size recovers
R^2 = 0.06 from its two t-SNE coordinates -- but a descriptor table is a different object
with a different failure mode, and a raw count among fractions would dominate the leading
component whatever the coverage map does.

What the features are
---------------------
*composition* -- eight fractions over the pocket's residues, a partition of the standard 20
    so they sum to one (aliphatic AVLIM / aromatic FWY / positive KRH / negative DE /
    polar STNQ / cysteine C / glycine G / proline P). A residue is classified by its
    deposited ``comp_id`` when that is standard, else by its CCD parent. A residue with
    neither is **excluded from the partition** and counted in ``frac_unclassified``
    instead, because guessing is what the ALA/GLY fallback already does and this table
    exists to avoid it.

*charge* -- ``net_charge_per_residue``, (positive - negative) / classified residues.
    Histidine is counted positive with the other basics, which is the convention that
    makes the number comparable to the usual interface-charge tables; it is a simplification
    at neutral pH and the ``frac_positive`` column is there for anyone who wants to redo it
    without histidine.

*modification* -- ``frac_nonstandard``, the fraction of pocket residues whose deposited
    ``comp_id`` is not one of the 20, and ``frac_unclassified``, the subset of those with no
    CCD parent either. The first says how modified the interface is; the second says how
    much of this table's own chemistry is guesswork.

*topology* -- ``segments_per_residue`` and ``longest_segment_frac``. A PXMeter pocket is
    not a piece of chain: the median pocket is six disjoint runs along the sequence, its
    longest run is a median 33% of it, and only two pockets in the set are one unbroken
    stretch. That is a real property of these binding sites -- a groove lined by several
    loops -- and it is also why the foldseek methods that treat a pocket as its own chain
    misbehave.

*interface* -- ``bsa_A2`` (buried surface area), ``bsa_per_pocket_residue`` and
    ``frac_pocket_surface_buried``. See below.

How the interface area is computed
----------------------------------
Solvent-accessible surface area by Shrake-Rupley, implemented here on numpy over
element-keyed radii rather than taken from a library. That is not reinvention for its own
sake: every SASA implementation that keys atom radii off a *residue template* -- which is
most of them -- has no template for the non-canonical residues, staples and linkers these
peptides are made of, and either drops those atoms or errors. Keying off the element is
well defined for arbitrary chemistry, which is what this set needs.

Buried surface area is the standard difference::

    BSA = (SASA(chain alone) + SASA(peptide alone) - SASA(chain + peptide)) / 2

measured on the **whole primary chain**, not on the pocket crop. Cropping a chain exposes
new surface at the cut points, and while BSA itself is insensitive to that -- only atoms
whose accessibility actually changes contribute, and those are at the interface -- the
denominator of ``frac_pocket_surface_buried`` is not. So the surface is computed in the
intact chain's context and then attributed to pocket residues, which is the only way that
fraction means anything.

Hydrogens and alternate conformations are dropped: hydrogens are absent from most of these
entries anyway, so keeping them where they exist would make two systems incomparable, and
for an altloc the highest-occupancy copy of each atom is kept.

deps: numpy, gemmi
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gemmi  # noqa: E402

from modules.mmcif_reading.peptide_chain_smiles import (  # noqa: E402
    ChainResidue,
    chain_residues,
    load_chain_residues,
)
from modules.mmcif_reading.cif_polymers import STANDARD_AA3  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

# --------------------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------------------

#: A partition of the standard 20 into eight physicochemical classes. Every standard
#: residue is in exactly one, so the eight fractions sum to one over classified residues
#: and there is exactly one linear dependency among them -- PCA absorbs it into a
#: zero-variance direction and the leading components are unaffected.
#:
#: Cysteine, glycine and proline are their own classes rather than being folded into the
#: hydrophobics they are sometimes grouped with. Cysteine because a disulfide is the thing
#: half this benchmark's peptides cyclise through, so a cysteine-lined pocket is a fact
#: worth being able to see; glycine and proline because both are backbone-conformational
#: rather than side-chain-chemical, and both are common in the loops these fragmented
#: pockets are made of.
RESIDUE_CLASSES: Dict[str, Tuple[str, ...]] = {
    "aliphatic": ("ALA", "VAL", "LEU", "ILE", "MET"),
    "aromatic": ("PHE", "TRP", "TYR"),
    "positive": ("LYS", "ARG", "HIS"),
    "negative": ("ASP", "GLU"),
    "polar": ("SER", "THR", "ASN", "GLN"),
    "cysteine": ("CYS",),
    "glycine": ("GLY",),
    "proline": ("PRO",),
}

_CLASS_OF: Dict[str, str] = {
    code: name for name, codes in RESIDUE_CLASSES.items() for code in codes
}

assert set(_CLASS_OF) == set(STANDARD_AA3), (
    "RESIDUE_CLASSES must partition the standard 20 exactly, else the fractions do not "
    f"sum to one; missing {set(STANDARD_AA3) - set(_CLASS_OF)}, "
    f"extra {set(_CLASS_OF) - set(STANDARD_AA3)}"
)

COMPOSITION_FEATURES = tuple(f"frac_{name}" for name in RESIDUE_CLASSES)


def classify_residues(residues: Sequence[dict]) -> Tuple[Counter, int, int]:
    """Count pocket residues by class, and say how many could not be classified.

    Returns ``(counts, n_nonstandard, n_unclassified)``. A residue is classified by its
    deposited ``comp_id`` when that is one of the 20, else by ``parent_comp_id`` from the
    CCD. One with neither is unclassified -- *not* silently counted as the ALA or GLY the
    structure files write it as.
    """
    counts: Counter = Counter()
    n_nonstandard = n_unclassified = 0
    for r in residues:
        comp = (r.get("comp_id") or "").upper()
        if comp in _CLASS_OF:
            counts[_CLASS_OF[comp]] += 1
            continue
        n_nonstandard += 1
        parent = (r.get("parent_comp_id") or "").upper()
        if parent in _CLASS_OF:
            counts[_CLASS_OF[parent]] += 1
        else:
            n_unclassified += 1
    return counts, n_nonstandard, n_unclassified


def composition_features(residues: Sequence[dict]) -> Dict[str, float]:
    """The composition, charge and modification features for one pocket."""
    counts, n_nonstd, n_unclass = classify_residues(residues)
    n_total = len(residues)
    n_classified = sum(counts.values())

    out: Dict[str, float] = {}
    for name in RESIDUE_CLASSES:
        out[f"frac_{name}"] = counts[name] / n_classified if n_classified else 0.0
    out["net_charge_per_residue"] = (
        (counts["positive"] - counts["negative"]) / n_classified if n_classified else 0.0
    )
    out["frac_nonstandard"] = n_nonstd / n_total if n_total else 0.0
    out["frac_unclassified"] = n_unclass / n_total if n_total else 0.0
    out["n_pocket_classified"] = n_classified
    return out


def topology_features(segments: Sequence[int], n_pocket: int) -> Dict[str, float]:
    """Segments per residue and the longest segment's share of the pocket."""
    if not segments or not n_pocket:
        return {"segments_per_residue": 0.0, "longest_segment_frac": 0.0,
                "n_pocket_segments": 0}
    return {
        "segments_per_residue": len(segments) / n_pocket,
        "longest_segment_frac": max(segments) / n_pocket,
        "n_pocket_segments": len(segments),
    }


# --------------------------------------------------------------------------------------
# solvent-accessible surface area
# --------------------------------------------------------------------------------------

#: Van der Waals radii in Angstrom, keyed by element. Bondi (1964) for the organic
#: elements, with the common metals and halogens of this set added. Keyed by *element*
#: rather than by atom type on purpose -- see the module docstring: a residue-template
#: radius set has no entry for a staple or a linker.
VDW_RADII: Dict[str, float] = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98,
    "SE": 1.90, "B": 1.92, "SI": 2.10, "AS": 1.85,
    "NA": 2.27, "MG": 1.73, "K": 2.75, "CA": 2.31, "MN": 2.05, "FE": 2.05,
    "CO": 2.00, "NI": 1.97, "CU": 1.96, "ZN": 2.01, "CD": 2.18, "HG": 2.23,
    "LI": 1.82, "AL": 1.84, "PT": 2.13, "AU": 2.14, "RU": 2.13, "MO": 2.10,
    "W": 2.10, "V": 2.07, "CR": 2.06, "SR": 2.49, "BA": 2.68, "CS": 3.43,
}

#: Radius used for an element the table does not list. Carbon's, and every use is logged
#: rather than passed over, so an unexpected element shows up as a warning instead of as a
#: quietly plausible number.
DEFAULT_RADIUS = 1.70

#: Probe radius: a water molecule, the standard value.
PROBE_RADIUS = 1.40

#: Points per sphere for the Shrake-Rupley numerical integration. 960 is chosen the way
#: FreeSASA's default 100 is not: at 100 points a single atom's area is quantised to ~1% of
#: itself, which is the same order as the buried fractions this module reports for the
#: smaller interfaces. 960 costs about ten times as much and reduces that to ~0.1%.
SPHERE_POINTS = 960


def _fibonacci_sphere(n: int) -> np.ndarray:
    """``n`` roughly-equidistant unit vectors, by the golden-angle spiral.

    Shrake-Rupley's own paper tabulates its test points; a Fibonacci spiral is the standard
    modern substitute and is deterministic, which matters here -- a random point set would
    make two runs of this script disagree in the last digit for no reason.
    """
    i = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    )


_SPHERE = _fibonacci_sphere(SPHERE_POINTS)


def atom_sasa(
    xyz: np.ndarray,
    radii: np.ndarray,
    probe: float = PROBE_RADIUS,
    subset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-atom solvent-accessible surface area, Shrake-Rupley.

    Each atom's expanded sphere (``vdw + probe``) is sampled at :data:`SPHERE_POINTS` fixed
    points; a point is accessible when it falls inside no other atom's expanded sphere. The
    atom's area is its full sphere area times the accessible fraction.

    ``subset`` restricts *which* atoms get an area, while every atom still occludes. This
    is what makes the module affordable: a burial difference only needs areas for atoms
    near the interface plus the pocket's own atoms, a few hundred of a chain's few
    thousand, but leaving any atom out of the occluder set would inflate every area near
    it. Atoms outside the subset come back as 0, so a sum over the whole array is only the
    subset's area -- callers that want a total must ask for the whole thing.

    Neighbours are found by a distance cutoff rather than a tree: these are chains of a few
    thousand atoms, where the pairwise distance matrix is cheap and a tree's setup is not.
    """
    n = len(xyz)
    if n == 0:
        return np.zeros(0)
    expanded = radii + probe
    areas = np.zeros(n)
    want = np.arange(n) if subset is None else np.asarray(subset, dtype=int)
    # two atoms can only occlude each other within the sum of their expanded radii
    reach = expanded.max() * 2.0
    for i in want:
        di = np.linalg.norm(xyz - xyz[i], axis=1)
        cand = np.flatnonzero((di < reach) & (np.arange(n) != i))
        # keep only atoms whose expanded sphere actually reaches atom i's
        cand = cand[di[cand] < expanded[i] + expanded[cand]]
        pts = xyz[i] + _SPHERE * expanded[i]
        if len(cand):
            dist = np.linalg.norm(pts[:, None, :] - xyz[cand][None, :, :], axis=2)
            accessible = np.all(dist >= expanded[cand][None, :], axis=1)
        else:
            accessible = np.ones(len(pts), dtype=bool)
        areas[i] = 4.0 * np.pi * expanded[i] ** 2 * accessible.mean()
    return areas


def _heavy_atoms(
    residues: Sequence[ChainResidue],
) -> Tuple[np.ndarray, np.ndarray, List[int], Counter]:
    """Coordinates, radii and a residue index per atom, hydrogens and altlocs removed.

    For an atom present in several alternate conformations the highest-occupancy copy is
    kept. ``load_chain_residues`` already keys atoms by name, so this mostly guards the
    peptide side, where a staple can arrive as two partial conformers.
    """
    xyz: List[Tuple[float, float, float]] = []
    radii: List[float] = []
    owner: List[int] = []
    unknown: Counter = Counter()
    for ri, res in enumerate(residues):
        best: Dict[str, object] = {}
        for atom in res.atoms.values():
            el = (atom.element or "").upper()
            if el in ("H", "D"):
                continue
            prev = best.get(atom.atom_id)
            if prev is None or atom.occupancy > prev.occupancy:  # type: ignore[union-attr]
                best[atom.atom_id] = atom
        for atom in best.values():
            el = (atom.element or "").upper()  # type: ignore[union-attr]
            r = VDW_RADII.get(el)
            if r is None:
                unknown[el] += 1
                r = DEFAULT_RADIUS
            xyz.append(atom.xyz)  # type: ignore[union-attr]
            radii.append(r)
            owner.append(ri)
    return (
        np.array(xyz, dtype=float).reshape(-1, 3),
        np.array(radii, dtype=float),
        owner,
        unknown,
    )


def interface_features(
    block: gemmi.cif.Block,
    primary_chain: str,
    peptide_chain: str,
    pocket_keys: set,
    cif_path: str = "",
) -> Tuple[Dict[str, float], List[str]]:
    """Buried surface area of the peptide against its primary chain, and the pocket's share.

    ``pocket_keys`` is the set of ``(auth_seq_id, ins_code)`` of the pocket residues, used
    to attribute the chain's per-residue surface to the pocket. The SASA itself is computed
    on the whole chain, so no residue is given an artificial surface at a crop boundary.
    """
    warnings: List[str] = []

    rec = load_chain_residues(block, primary_chain)
    rec_res = [r for r in rec.values()]
    if not rec_res:
        return {}, [f"primary chain {primary_chain}: no residues"]

    traced = chain_residues(cif_path, peptide_chain, block=block)
    if traced.error is not None:
        return {}, [f"peptide: {traced.error}"]
    pep_res = list(traced.residues)

    rec_xyz, rec_rad, rec_owner, rec_unknown = _heavy_atoms(rec_res)
    pep_xyz, pep_rad, _pep_owner, pep_unknown = _heavy_atoms(pep_res)
    for el, k in (rec_unknown + pep_unknown).items():
        warnings.append(f"{k} atom(s) of unlisted element {el!r} given r={DEFAULT_RADIUS}")

    if len(rec_xyz) == 0 or len(pep_xyz) == 0:
        return {}, warnings + ["no heavy atoms on one side"]

    # Per-atom surface is ill-defined for two heavy atoms at the same point -- the union
    # area is one sphere's but splitting it between them is arbitrary -- so say so loudly
    # rather than return a number that looks fine. Real entries do not do this; a partial
    # alternate conformation filed under a second atom name can.
    both_pre = np.vstack([rec_xyz, pep_xyz])
    dd = np.linalg.norm(both_pre[:, None, :] - both_pre[None, :, :], axis=2)
    np.fill_diagonal(dd, np.inf)
    n_coincident = int((dd < 0.5).sum() // 2)
    if n_coincident:
        warnings.append(
            f"{n_coincident} pair(s) of heavy atoms closer than 0.5 A; per-atom SASA is "
            "not well defined for those and the areas below are approximate"
        )

    # Only chain atoms that could possibly be occluded by the peptide can change, so the
    # SASA difference is computed over the chain's atoms near the peptide plus the peptide.
    # Atoms further than (max expanded radius * 2) from every peptide atom have identical
    # accessibility in both states and would contribute exactly zero to the difference.
    reach = (max(rec_rad.max(), pep_rad.max()) + PROBE_RADIUS) * 2.0
    dmin = np.linalg.norm(rec_xyz[:, None, :] - pep_xyz[None, :, :], axis=2).min(axis=1)
    near = dmin < reach

    # Which receptor atoms need an area: those that can change accessibility (near the
    # peptide) and those belonging to pocket residues (for the fraction's denominator).
    pocket_res_idx = {
        ri for ri, r in enumerate(rec_res)
        if (str(r.auth_seq_id), r.ins_code or "") in pocket_keys
    }
    owner_arr = np.array(rec_owner, dtype=int)
    in_pocket_atom = np.isin(owner_arr, list(pocket_res_idx)) if pocket_res_idx \
        else np.zeros(len(rec_xyz), dtype=bool)
    rec_want = np.flatnonzero(near | in_pocket_atom)

    alone_rec = atom_sasa(rec_xyz, rec_rad, subset=rec_want)
    alone_pep = atom_sasa(pep_xyz, pep_rad)

    both_xyz = np.vstack([rec_xyz, pep_xyz])
    both_rad = np.concatenate([rec_rad, pep_rad])
    both = atom_sasa(both_xyz, both_rad,
                     subset=np.concatenate([rec_want, np.arange(len(pep_xyz))
                                            + len(rec_xyz)]))
    complex_rec = both[: len(rec_xyz)]
    complex_pep = both[len(rec_xyz):]

    bsa = (
        (alone_rec.sum() - complex_rec.sum()) + (alone_pep.sum() - complex_pep.sum())
    ) / 2.0

    # attribute the receptor side to residues, then to the pocket
    per_res_alone: Dict[int, float] = {}
    per_res_buried: Dict[int, float] = {}
    for a, (al, cx) in enumerate(zip(alone_rec, complex_rec)):
        ri = rec_owner[a]
        per_res_alone[ri] = per_res_alone.get(ri, 0.0) + al
        per_res_buried[ri] = per_res_buried.get(ri, 0.0) + (al - cx)

    pocket_idx = sorted(pocket_res_idx)
    if not pocket_idx:
        warnings.append(
            "no pocket residue of pockets.json matched a residue of the primary chain by "
            "(auth_seq_id, ins_code); the pocket surface columns are blank"
        )

    pocket_alone = sum(per_res_alone.get(i, 0.0) for i in pocket_idx)
    pocket_buried = sum(per_res_buried.get(i, 0.0) for i in pocket_idx)

    feats: Dict[str, float] = {
        "bsa_A2": bsa,
        "n_pocket_matched": len(pocket_idx),
        "pocket_sasa_alone_A2": pocket_alone,
        "pocket_sasa_buried_A2": pocket_buried,
        "frac_pocket_surface_buried": (
            pocket_buried / pocket_alone if pocket_alone > 0 else 0.0
        ),
        "frac_receptor_burial_in_pocket": (
            pocket_buried / (alone_rec.sum() - complex_rec.sum())
            if (alone_rec.sum() - complex_rec.sum()) > 0 else 0.0
        ),
        "n_receptor_atoms_near_peptide": int(near.sum()),
    }
    if pocket_idx:
        feats["bsa_per_pocket_residue"] = bsa / len(pocket_idx)
    return feats, warnings


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------

#: The size-free feature columns, in the order a descriptor table should read.
FEATURE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "composition": COMPOSITION_FEATURES,
    "charge": ("net_charge_per_residue",),
    "modification": ("frac_nonstandard", "frac_unclassified"),
    "topology": ("segments_per_residue", "longest_segment_frac"),
    "interface": (
        "bsa_per_pocket_residue",
        "frac_pocket_surface_buried",
    ),
}

FEATURES = tuple(c for group in FEATURE_GROUPS.values() for c in group)

#: Carried alongside, never used as a feature: the quantities an embedding of this table
#: has to be checked against, plus the raw counts a reader will want.
HELD_OUT = (
    "n_pocket_ca", "n_pocket_classified", "n_pocket_segments", "n_pocket_matched",
    "bsa_A2", "pocket_sasa_alone_A2", "pocket_sasa_buried_A2",
    # Not a feature: it has essentially no variance (0.92-1.00, median 1.00). It is a
    # *check* -- it says the 10 A CA pocket really does contain all the surface the
    # peptide buries, so "the pocket" and "the interface" are the same residues here and
    # nothing is being measured outside the crop being characterised.
    "frac_receptor_burial_in_pocket",
    "n_receptor_atoms_near_peptide",
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pockets", required=True, type=Path,
                    help="the extract_pockets.py output directory")
    ap.add_argument("--cif-dir", required=True, type=Path, help="directory of entry mmCIFs")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: --pockets)")
    ap.add_argument("--no-interface", action="store_true",
                    help="composition and topology only; skips the SASA pass, which is "
                         "almost all of the runtime")
    ap.add_argument("--limit", type=int, default=0, help="first N systems only (debugging)")
    args = ap.parse_args(argv)
    out_dir = args.out or args.pockets
    # --out may name a directory that does not exist yet; the two write sites at the end
    # of this function would otherwise fail after the whole surface-area pass has run.
    out_dir.mkdir(parents=True, exist_ok=True)

    detail = json.loads((args.pockets / "pockets.json").read_text())
    sids = sorted(s for s, r in detail.items() if r.get("ok"))
    if args.limit:
        sids = sids[: args.limit]
    log(f"{len(sids)} systems with a pocket")

    missing_resid = [s for s in sids if not detail[s].get("pocket_residues")]
    if missing_resid:
        raise SystemExit(
            f"{len(missing_resid)} system(s) in pockets.json carry no 'pocket_residues' "
            "block, so their residue identities are unknown. That file predates this "
            "module; re-run extract_pockets.py to add them.\n  "
            + ", ".join(missing_resid[:8])
        )

    by_entry: Dict[str, List[str]] = {}
    for s in sids:
        by_entry.setdefault(detail[s]["pdb"], []).append(s)

    rows: List[dict] = []
    all_warnings: List[Tuple[str, str]] = []
    t0 = time.time()
    for n, (pdb, group) in enumerate(sorted(by_entry.items()), start=1):
        block = None
        if not args.no_interface:
            cif = args.cif_dir / f"{pdb}.cif"
            try:
                block = gemmi.cif.read(str(cif)).sole_block()
            except Exception as exc:  # noqa: BLE001
                all_warnings.append((pdb, f"cannot parse mmCIF: {exc}"))

        for sid in group:
            rec = detail[sid]
            residues = rec["pocket_residues"]
            row: dict = {"sid": sid, "pdb": rec["pdb"],
                         "peptide_chain": rec["peptide_chain"],
                         "primary_chain": rec["primary_chain"],
                         "n_pocket_ca": len(residues)}
            row.update(composition_features(residues))
            row.update(topology_features(rec.get("pocket_segments") or [], len(residues)))

            if block is not None and rec.get("primary_chain"):
                keys = {(str(r["auth_seq_id"]), r.get("ins_code") or "")
                        for r in residues}
                try:
                    feats, warns = interface_features(
                        block, rec["primary_chain"], rec["peptide_chain"], keys,
                        cif_path=str(cif))
                except Exception as exc:  # noqa: BLE001
                    feats, warns = {}, [f"{type(exc).__name__}: {exc}"]
                row.update(feats)
                for w in warns:
                    all_warnings.append((sid, w))
            rows.append(row)
        if n % 20 == 0:
            log(f"  {n}/{len(by_entry)} entries, {time.time() - t0:.0f}s")

    # stable column order: identity, features by group, then everything held out
    head = ["sid", "pdb", "peptide_chain", "primary_chain"]
    cols = head + [c for c in FEATURES] + [c for c in HELD_OUT]
    cols += [c for r in rows for c in r if c not in cols]

    path = out_dir / "pocket_chemistry.tsv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    log(f"wrote {path}  ({len(rows)} rows, {len(FEATURES)} features)")

    # a summary table, so the distribution of each feature is readable without pandas
    spath = out_dir / "pocket_chemistry_summary.tsv"
    with open(spath, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["group", "feature", "n", "median", "p10", "p90", "min", "max"])
        for group, cs in FEATURE_GROUPS.items():
            for c in cs:
                v = np.array([r[c] for r in rows if isinstance(r.get(c), (int, float))],
                             dtype=float)
                if not len(v):
                    w.writerow([group, c, 0, "", "", "", "", ""])
                    continue
                w.writerow([group, c, len(v)]
                           + [f"{x:.4f}" for x in (np.median(v), np.percentile(v, 10),
                                                   np.percentile(v, 90), v.min(), v.max())])
    log(f"wrote {spath}")

    if all_warnings:
        log("")
        log(f"{len(all_warnings)} warning(s):")
        seen: Counter = Counter()
        for sid, w in all_warnings:
            seen[w.split(";")[0][:70]] += 1
        for w, k in seen.most_common(10):
            log(f"  {k:4d}  {w}")

    log("")
    for group, cs in FEATURE_GROUPS.items():
        parts = []
        for c in cs:
            v = [r[c] for r in rows if isinstance(r.get(c), (int, float))]
            if v:
                parts.append(f"{c.replace('frac_', '')} {np.median(v):.2f}")
        if parts:
            log(f"{group:13s} median: {', '.join(parts)}")
    log(f"\ndone in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
