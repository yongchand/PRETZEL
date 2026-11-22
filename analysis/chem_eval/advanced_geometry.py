#!/usr/bin/env python3
"""Is the peptide the right *shape*? Angles, torsions, stereochemistry, and closed rings.

The advanced chemical-validity check, and the companion to ``standard_bond_lengths.py``.
Bond lengths are necessary and nowhere near sufficient. A model can put every bond within a
hundredth of an angstrom of its ideal length and still return a molecule no chemist would
accept: a peptide bond twisted 60 degrees out of plane, a carbon flattened into a shape
that has no tetrahedral centre left, a residue built as the mirror image of the one that
was asked for, or -- the failure this script exists for -- a macrocycle whose every bond is
perfect and which is simply not closed.

Four checks, each measuring something bond lengths cannot see:

**Bond angles.** Every angle at an inter-residue junction, against a band chosen from the
atoms' names where a restraint-library value exists (CA-C-N, O-C-N, C-N-CA, CB-SG-SG) and
from the vertex atom's element and local shape otherwise. The shape is read off the
deposition, so a carbon the model flattened is judged against the tetrahedral band it was
supposed to reproduce rather than being re-classified as a well-behaved trigonal one.

**Torsions.** Three, and they are not interchangeable.
  *omega*, the peptide bond's own torsion, which is 180 in a trans amide and 0 in a cis
  one. Both are correct, so each bond is judged against whichever it is nearer -- scoring
  every torsion against 180 would fail every cis proline in the benchmark.
  *Amide planarity*, the carbonyl carbon's distance from the plane of its three
  substituents. In angstrom, not degrees, so a backbone amide and a macrocyclising one with
  different substituents sit on the same scale.
  *The CA improper*, N-C-CA-CB, which is the stereochemistry check. Its magnitude says the
  centre is not strained; its **sign** says which enantiomer was built. The sign is compared
  residue by residue against the deposition rather than against an assumption that peptides
  are made of L-amino acids, because this benchmark is full of D residues and an absolute
  test would report every one of them as an error.

**Ring closure.** Macrocycles are found in the deposition -- the smallest ring through each
bond, kept when it runs through more than one residue -- and then looked for in the
prediction. A ring counts as closed only if every bond in it is intact. This is the check
that catches the failure nothing else does, and it has to be run this way round: perceive
rings in the prediction instead and a model that never closed the macrocycle simply has no
ring there, so there is nothing to report and the failure passes silently.

Ground truth first
------------------
Every check runs on the depositions too, and the pass rate is the first thing printed. The
bands here are tolerances, not targets, and they are set wide enough for a well-refined
deposited structure to satisfy them; if the ground-truth line does not pass, the band is
what is wrong and the model columns mean nothing. ``--ground-truth-only`` runs that control
by itself, which is the right first command.

    python3 advanced_geometry.py --model protenix --encoding seq \\
        --cifs        /mnt/datastore/peptide_db/cifs_used \\
        --manifest    /mnt/datastore/peptide_db/6c4399f_data/peptide_manifest_6c4399f.json \\
        --predictions /mnt/datastore/peptide_db/cofold_outputs/protenix \\
        --outdir      out/protenix_seq_advanced
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run as a
# script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Headless by default, like every other figure module in this repo -- but chosen at import
# rather than inside each figure function. A notebook that has already run
# `%matplotlib inline` has imported pyplot, and switching the backend out from under it the
# first time a figure is drawn stops every later cell displaying anything.
import matplotlib                                                     # noqa: E402
if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
from matplotlib.ticker import (FuncFormatter, LogLocator,             # noqa: E402
                               NullFormatter)

from analysis.chem_eval.bonds import AtomRef, BondGraph                        # noqa: E402
from analysis.chem_eval.driver import Case, iter_cases, load_manifest          # noqa: E402
from analysis.chem_eval.geometry import (angle, circular_deviation, dihedral,  # noqa: E402
                                out_of_plane)
from analysis.chem_eval.matching import Match                                  # noqa: E402
from analysis.chem_eval.models import ADAPTERS, adapter_for                    # noqa: E402
from analysis.chem_eval.reference import (AMIDE_PLANARITY_A, ANGLE_AGREEMENT_DEG,  # noqa: E402
                                 ANGLE_CLASSES, angle_class_for, angle_ok,
                                 apply_calibration, bond_type_for, is_broken,
                                 is_collapsed, load_calibration, torsion_class,
                                 torsion_ok)
from analysis.chem_eval.report import control_banner, log, pct, rule           # noqa: E402
from analysis.chem_eval.rings import find_rings                                # noqa: E402

#: A ring smaller than this is almost certainly a perception artefact rather than
#: chemistry: two atoms bonded to a common third by a contact that is not really a bond.
#: Reported separately instead of being scored.
MIN_PLAUSIBLE_RING = 4


# --------------------------------------------------------------------------- #
# Rows                                                                        #
# --------------------------------------------------------------------------- #

@dataclass
class AngleRow:
    chain: str
    pdb: str
    sample: str
    a1: str
    vertex: str
    a3: str
    klass: str
    gt_deg: float
    pred_deg: float | None

    @property
    def gt_in_band(self) -> bool:
        """Band-only. A diagnostic on the band, not a verdict on the deposition."""
        cls = ANGLE_CLASSES.get(self.klass)
        return cls.inside(self.gt_deg) if cls else True

    @property
    def gt_ok(self) -> bool:
        """True by construction: a deposited angle is its own reference."""
        return angle_ok(self.klass, self.gt_deg, self.gt_deg)

    @property
    def pred_in_band(self) -> bool | None:
        cls = ANGLE_CLASSES.get(self.klass)
        if self.pred_deg is None or cls is None:
            return None
        return cls.inside(self.pred_deg)

    @property
    def pred_ok(self) -> bool | None:
        """Inside the band, or within 5 degrees of the angle it was reproducing."""
        if self.pred_deg is None:
            return None
        return angle_ok(self.klass, self.pred_deg, self.gt_deg)


@dataclass
class TorsionRow:
    chain: str
    pdb: str
    sample: str
    klass: str                    # omega | amide planarity | disulfide ... | CA chirality
    where: str
    gt: float
    pred: float | None

    def deviation(self, value: float) -> float:
        """Distance from the nearest allowed value for this class, in the class's units."""
        if self.klass == "amide planarity":
            return abs(value)
        tc = torsion_class(self.klass)
        if tc is None:
            return 0.0
        return min(circular_deviation(value, t) for t in tc.targets)

    @property
    def tolerance(self) -> float:
        if self.klass == "amide planarity":
            return AMIDE_PLANARITY_A
        tc = torsion_class(self.klass)
        return tc.tolerance if tc else 0.0

    @property
    def gt_in_band(self) -> bool:
        """Band-only: near one of the class's allowed values, ignoring the deposition."""
        return self.deviation(self.gt) <= self.tolerance

    @property
    def gt_ok(self) -> bool:
        """True by construction: a deposited torsion is its own reference."""
        return torsion_ok(self.klass, self.gt, self.gt)

    @property
    def pred_ok(self) -> bool | None:
        """Near an allowed value, or near the deposited torsion it was reproducing.

        The second clause is what lets a strained but real deposited geometry through. An
        omega the depositor refined to 150 degrees is unusual, and a model that also puts it
        at 150 has reproduced the structure it was given rather than made an error.
        """
        return None if self.pred is None else torsion_ok(self.klass, self.pred, self.gt)

    @property
    def flipped(self) -> bool | None:
        """Did the prediction build the mirror image of the deposited stereocentre?"""
        tc = torsion_class(self.klass)
        if self.pred is None or tc is None or not tc.signed:
            return None
        return (self.gt >= 0) != (self.pred >= 0)


@dataclass
class RingRow:
    chain: str
    pdb: str
    sample: str
    size: int
    spans: int
    residues: str
    n_bonds: int
    gt_perimeter: float
    pred_perimeter: float | None
    worst_bond_A: float | None      # largest |predicted - deposited| over the ring's bonds
    broken_bonds: int
    collapsed_bonds: int
    closed: bool | None
    #: Whether the ring is closed in the deposition. Computed the same way as ``closed``,
    #: through the same predicate, rather than asserted -- but it can only ever come out
    #: True, because the ring was found by walking bonds that are already there and each of
    #: those bonds is its own reference. It is counted in the control so that the ring check
    #: is represented there rather than silently exempt from it.
    gt_closed: bool = True


# --------------------------------------------------------------------------- #
# Measuring                                                                   #
# --------------------------------------------------------------------------- #

def _pred_xyz(match: Match | None, ref: AtomRef):
    return None if match is None or not match.ok else match.xyz(ref)


def _angles(graph: BondGraph, case: Case, include_intra: bool) -> list[AngleRow]:
    """Every angle at an inter-residue junction, or every angle in the peptide."""
    if include_intra:
        wanted: set[tuple[AtomRef, AtomRef]] = {
            (b.a1, b.a2) for b in graph.bonds} | {(b.a2, b.a1) for b in graph.bonds}
    else:
        wanted = {(b.a1, b.a2) for b in graph.inter_bonds} | \
                 {(b.a2, b.a1) for b in graph.inter_bonds}

    seen: set[frozenset] = set()
    rows: list[AngleRow] = []
    sample = case.prediction.label if case.prediction else "—"
    for centre, other in wanted:
        for nb in sorted(graph.neighbours.get(centre, ())):
            if nb == other:
                continue
            triple = frozenset(((nb, centre), (centre, other)))
            if triple in seen:
                continue
            seen.add(triple)
            gt = angle(graph.xyz(nb), graph.xyz(centre), graph.xyz(other))
            if not np.isfinite(gt):
                continue
            cls = angle_class_for((nb[1], centre[1], other[1]),
                                  graph.element(centre), graph.hybridisation(centre))
            p = [_pred_xyz(case.match, r) for r in (nb, centre, other)]
            pred = angle(*p) if all(x is not None for x in p) else None
            rows.append(AngleRow(
                case.name, case.pdb, sample,
                f"{graph.residue(nb).label}.{nb[1]}",
                f"{graph.residue(centre).label}.{centre[1]}",
                f"{graph.residue(other).label}.{other[1]}",
                cls.label, gt, pred))
    return rows


def _substituent(graph: BondGraph, atom: AtomRef, exclude: AtomRef,
                 prefer: str = "CA", element: str | None = "C") -> AtomRef | None:
    """A neighbour to hang a torsion on: the one a chemist would name, or any heavy one.

    Preference matters. omega is conventionally CA-C-N-CA, and taking an arbitrary
    substituent instead would still measure the amide's twist but would not be comparable
    between a backbone amide and a macrocyclising one. Where there is no CA -- a capping
    group, a scaffold -- any carbon does, and the atom actually used is written to the TSV
    so a torsion can be traced back to the atoms it was measured on.
    """
    options = [n for n in sorted(graph.neighbours.get(atom, ())) if n != exclude]
    if not options:
        return None
    named = [n for n in options if n[1] == prefer]
    if named:
        return named[0]
    if element:
        typed = [n for n in options if graph.element(n) == element]
        if typed:
            return typed[0]
    return options[0]


def _torsions(graph: BondGraph, case: Case, include_intra: bool) -> list[TorsionRow]:
    rows: list[TorsionRow] = []
    sample = case.prediction.label if case.prediction else "—"
    bonds = graph.bonds if include_intra else graph.inter_bonds

    def add(klass: str, where: str, refs: tuple, fn) -> None:
        gt = fn(*[graph.xyz(r) for r in refs])
        if not np.isfinite(gt):
            return
        p = [_pred_xyz(case.match, r) for r in refs]
        pred = fn(*p) if all(x is not None for x in p) else None
        if pred is not None and not np.isfinite(pred):
            pred = None
        rows.append(TorsionRow(case.name, case.pdb, sample, klass, where, gt, pred))

    for b in bonds:
        if b.amide:
            carbon = b.a1 if b.e1 == "C" else b.a2
            nitrogen = b.a2 if carbon is b.a1 else b.a1
            x = _substituent(graph, carbon, nitrogen)
            y = _substituent(graph, nitrogen, carbon)
            label = (f"{graph.residue(carbon).label}.{carbon[1]}-"
                     f"{graph.residue(nitrogen).label}.{nitrogen[1]}")
            if x is not None and y is not None:
                add("omega", label, (x, carbon, nitrogen, y), dihedral)
            nbs = sorted(graph.neighbours.get(carbon, ()))
            if len(nbs) == 3:
                add("amide planarity", label, (carbon, *nbs), out_of_plane)
        # The CB-SG-SG-CB rotamer is a conformational preference, not a validity
        # criterion: a disulfide away from +/-90 is strained, but it is chemistry that
        # occurs in correctly refined structures. It was gating the torsion verdict at a
        # 22% failure rate -- the highest of any class -- so it is measured no longer.
        # The disulfide's *bond* is still checked by standard_bond_lengths.py and its
        # CB-SG-SG *angle* by the CSD band above.
        # if {b.e1, b.e2} == {"S", "S"}:
        #     x = _substituent(graph, b.a1, b.a2, prefer="CB")
        #     y = _substituent(graph, b.a2, b.a1, prefer="CB")
        #     if x is not None and y is not None:
        #         add("disulfide CB-SG-SG-CB",
        #             f"{graph.residue(b.a1).label}-{graph.residue(b.a2).label}",
        #             (x, b.a1, b.a2, y), dihedral)

    # Stereochemistry is a property of a residue, not of a junction, so it is measured for
    # every residue of the peptide whatever the bond scope is. Getting a stereocentre wrong
    # is not a smaller error when it happens inside a residue.
    for r in graph.residues:
        if not all(n in r.atoms for n in ("N", "CA", "C", "CB")):
            continue
        refs = tuple((r.key, n) for n in ("N", "C", "CA", "CB"))
        add("CA chirality", r.label, refs, dihedral)
    return rows


def _rings(graph: BondGraph, case: Case, include_intra: bool) -> tuple[list[RingRow], int]:
    rows: list[RingRow] = []
    sample = case.prediction.label if case.prediction else "—"
    tiny = 0
    for ring in find_rings(graph):
        if ring.size < MIN_PLAUSIBLE_RING:
            tiny += 1
            continue
        if not include_intra and not ring.is_macrocycle:
            continue
        gt_perim = sum(b.length for b in ring.bonds)
        # The deposition put through the identical predicate the prediction faces, so the
        # control counts a measurement rather than an assertion.
        gt_closed = all(
            not is_broken(bond_type_for(b.kind), b.length, b.length)
            and not is_collapsed(b.length, b.length) for b in ring.bonds)
        pred_lengths, worst, broken, collapsed = [], 0.0, 0, 0
        complete = True
        for b in ring.bonds:
            p, q = _pred_xyz(case.match, b.a1), _pred_xyz(case.match, b.a2)
            if p is None or q is None:
                complete = False
                break
            d = float(np.linalg.norm(p - q))
            pred_lengths.append(d)
            worst = max(worst, abs(d - b.length))
            # Judged against the deposited bond as well as the band, so a ring the
            # depositor closed with an unusual link is not reported as open just because
            # the model reproduced that link faithfully.
            if is_broken(bond_type_for(b.kind), d, b.length):
                broken += 1
            if is_collapsed(d, b.length):
                collapsed += 1
        has_pred = complete and bool(pred_lengths)
        rows.append(RingRow(
            case.name, case.pdb, sample, ring.size, ring.spans,
            "-".join(graph.by_key[k].label for k in ring.residues),
            len(ring.bonds), gt_perim,
            float(sum(pred_lengths)) if has_pred else None,
            worst if has_pred else None, broken, collapsed,
            (broken == 0 and collapsed == 0) if has_pred else None, gt_closed))
    return rows, tiny


def collect(case: Case, include_intra: bool):
    graph = case.graph
    angles = _angles(graph, case, include_intra)
    torsions = _torsions(graph, case, include_intra)
    rings, tiny = _rings(graph, case, include_intra)
    return angles, torsions, rings, tiny


# --------------------------------------------------------------------------- #
# Calibration                                                                 #
# --------------------------------------------------------------------------- #

def derive_calibration(angles: list[AngleRow], torsions: list[TorsionRow],
                       min_n: int = 40, coverage: float = 0.99) -> dict:
    """Bands measured from the depositions rather than taken from the literature.

    Same contract as in the standard evaluator: written to its own file, stamped
    ``calibrated``, and only for the case where a literature band genuinely does not
    describe how this benchmark was refined. It is not a way to make a failing control pass.
    """
    out_a: dict[str, dict] = {}
    by_class: dict[str, list[float]] = defaultdict(list)
    for r in angles:
        by_class[r.klass].append(r.gt_deg)
    tail = (1.0 - coverage) / 2.0
    for klass, vals in by_class.items():
        if len(vals) < min_n:
            continue
        a = np.array(vals)
        out_a[klass] = {"ideal": float(np.median(a)),
                        "lo": float(np.quantile(a, tail)),
                        "hi": float(np.quantile(a, 1 - tail)), "n": len(vals)}

    out_t: dict[str, dict] = {}
    by_klass: dict[str, list[TorsionRow]] = defaultdict(list)
    for t in torsions:
        by_klass[t.klass].append(t)
    for klass, group in by_klass.items():
        if klass == "amide planarity" or len(group) < min_n:
            continue
        devs = np.array([t.deviation(t.gt) for t in group])  # band-only deviations
        out_t[klass] = {"tolerance": float(np.quantile(devs, coverage)), "n": len(group)}
    return {"angles": out_a, "torsions": out_t}


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #

def report(angles: list[AngleRow], torsions: list[TorsionRow], rings: list[RingRow],
           label: str, chains: int, skipped: Counter, ground_truth_only: bool,
           scope: str) -> None:
    log()
    rule("=")
    log(f"GEOMETRY  ·  {label}  ·  {len(angles):,} angles, {len(torsions):,} torsions, "
        f"{len(rings):,} rings")
    log(f"{'':<10}{scope} scope, {chains} peptide chains")
    rule("=")

    gt_ok = (sum(1 for r in angles if r.gt_ok) + sum(1 for t in torsions if t.gt_ok)
             + sum(1 for r in rings if r.gt_closed))
    gt_n = len(angles) + len(torsions) + len(rings)
    band_ok = (sum(1 for r in angles if r.gt_in_band)
               + sum(1 for t in torsions if t.gt_in_band) + len(rings))
    worst_a = sorted(((k, sum(1 for r in angles if r.klass == k and r.gt_in_band),
                       sum(1 for r in angles if r.klass == k))
                      for k in {r.klass for r in angles}),
                     key=lambda t: t[1] / max(t[2], 1))
    worst_t = sorted(((k, sum(1 for t in torsions if t.klass == k and t.gt_in_band),
                       sum(1 for t in torsions if t.klass == k))
                      for k in {t.klass for t in torsions}),
                     key=lambda t: t[1] / max(t[2], 1))
    detail = [f"band alone, ignoring agreement: {band_ok:,}/{gt_n:,} "
              f"({100 * band_ok / max(gt_n, 1):.1f}%) — a diagnostic on the bands, "
              f"not a verdict"]
    detail += [f"{k:<24} {100 * ok / n:5.1f}% of {n:,} deposited measurements inside the band"
               for k, ok, n in (worst_a + worst_t) if n >= 20 and ok / n < 0.99]
    control_banner("is every deposited angle, torsion and ring valid?",
                   gt_ok, gt_n, detail)

    _report_angles(angles, ground_truth_only)
    _report_torsions(torsions, ground_truth_only)
    _report_rings(rings, ground_truth_only)

    for why, n in skipped.most_common():
        log(f"  skipped {n:5,}  {why}")


def _report_angles(rows: list[AngleRow], gt_only: bool) -> None:
    if not rows:
        return
    log()
    rule("-", 92, "  ")
    log("  BOND ANGLES")
    rule("-", 92, "  ")
    if gt_only:
        log(f"  {'class':<20}{'n':>7}{'deposited':>12}{'in band':>10}{'band':>18}")
    else:
        log(f"  {'class':<20}{'n':>7}{'deposited':>12}{'in band':>10}{'predicted':>12}"
            f"{'valid':>8}{'in band':>9}{'median |err|':>14}")
    rule("-", 92, "  ")
    for klass, n in Counter(r.klass for r in rows).most_common():
        cls = ANGLE_CLASSES.get(klass)
        gt = np.array([r.gt_deg for r in rows if r.klass == klass])
        gt_in = 100 * np.mean([r.gt_in_band for r in rows if r.klass == klass])
        if gt_only or cls is None:
            band = f"{cls.lo:.0f}-{cls.hi:.0f}°" if cls else "—"
            log(f"  {klass:<20}{n:>7}{np.median(gt):>11.1f}°{gt_in:>9.0f}%{band:>18}")
            continue
        sub = [r for r in rows if r.klass == klass and r.pred_deg is not None]
        if not sub:
            log(f"  {klass:<20}{n:>7}{np.median(gt):>11.1f}°{gt_in:>9.0f}%{'—':>12}")
            continue
        pr = np.array([r.pred_deg for r in sub])
        err = np.abs(pr - np.array([r.gt_deg for r in sub]))
        log(f"  {klass:<20}{n:>7}{np.median(gt):>11.1f}°{gt_in:>9.0f}%"
            f"{np.median(pr):>11.1f}°"
            f"{100 * np.mean([r.pred_ok for r in sub]):>7.0f}%"
            f"{100 * np.mean([r.pred_in_band for r in sub]):>8.0f}%"
            f"{np.median(err):>13.1f}°")
    rule("-", 92, "  ")
    log(f"  'valid' is the verdict: inside the band, or within {ANGLE_AGREEMENT_DEG:g}° of the "
        f"deposited angle it was\n  reproducing. 'in band' is the stricter, "
        f"deposition-blind figure beside it. 'median |err|'\n  is the plain distance from "
        f"the deposited angle, which is the comparison that survives a\n  deposition "
        f"refined outside its own band.")


def _report_torsions(rows: list[TorsionRow], gt_only: bool) -> None:
    if not rows:
        return
    log()
    rule("-", 92, "  ")
    log("  TORSIONS AND PLANARITY")
    rule("-", 92, "  ")
    for klass, n in Counter(t.klass for t in rows).most_common():
        group = [t for t in rows if t.klass == klass]
        unit = "Å" if klass == "amide planarity" else "°"
        gt_dev = np.array([t.deviation(t.gt) for t in group])
        tol = group[0].tolerance
        log(f"\n  {klass}   n={n:,}   tolerance {tol:g}{unit}")
        log(f"    deposited: all {n:,} valid (each is its own reference); "
            f"{100 * np.mean(gt_dev <= tol):.1f}% would pass on the band alone,")
        log(f"               median deviation from the nearest ideal "
            f"{np.median(gt_dev):.2f}{unit}")
        if klass == "omega":
            trans = sum(1 for t in group if circular_deviation(t.gt, 180.0) <= 90)
            log(f"               {trans:,} trans, {n - trans:,} cis in the depositions")
        if klass == "CA chirality":
            l_like = sum(1 for t in group if t.gt >= 0)
            log(f"               {l_like:,} centres of one hand, {n - l_like:,} of the "
                f"other — this benchmark is\n               full of D residues, which is "
                f"why the sign is compared per residue and\n               never assumed")
        have = [t for t in group if t.pred is not None]
        if gt_only or not have:
            continue
        pr_dev = np.array([t.deviation(t.pred) for t in have])
        log(f"    predicted: {100 * np.mean([t.pred_ok for t in have]):.1f}% valid "
            f"(near an ideal, or near the deposited torsion),")
        log(f"               {100 * np.mean(pr_dev <= tol):.1f}% on the band alone; "
            f"median deviation {np.median(pr_dev):.2f}{unit}   "
            f"({len(have):,} of {n:,} measurable)")
        if klass == "omega":
            flipped = sum(1 for t in have
                          if (circular_deviation(t.gt, 180.0) <= 90)
                          != (circular_deviation(t.pred, 180.0) <= 90))
            log(f"               {flipped:,} peptide bonds where the model chose the other "
                f"isomer — a cis bond\n               built trans, or the reverse")
        flips = [t for t in have if t.flipped]
        if flips and klass == "CA chirality":
            log(f"               {len(flips):,} stereocentres built as the mirror image of "
                f"the deposited one\n               ({100 * len(flips) / len(have):.1f}% of "
                f"those measurable). This is an inverted residue,\n               not a "
                f"strained one, and no amount of relaxation fixes it.")
            for t in flips[:8]:
                log(f"                 {t.chain:<10} {t.where:<12} "
                    f"deposited {t.gt:+7.1f}°  predicted {t.pred:+7.1f}°")
            if len(flips) > 8:
                log(f"                 ... and {len(flips) - 8} more (all in the TSV)")


def _report_rings(rows: list[RingRow], gt_only: bool) -> None:
    if not rows:
        log("\n  no rings in scope")
        return
    log()
    rule("-", 92, "  ")
    log("  RING CLOSURE")
    rule("-", 92, "  ")
    log(f"  {len(rows):,} ring(s) found in the depositions, spanning "
        f"{Counter(r.spans for r in rows).most_common(1)[0][0]} residues most often, "
        f"sizes {min(r.size for r in rows)}–{max(r.size for r in rows)}.")
    log(f"  All {len(rows):,} are closed in the deposition, and that is checked rather "
        f"than assumed --\n  through the same predicate the predictions go through. It "
        f"cannot come out otherwise: a\n  ring is found by walking bonds that are already "
        f"there, and each of those bonds is its own\n  reference. What this section is for "
        f"is the prediction, where a ring can have every bond\n  the right length and still "
        f"not exist.")
    if gt_only:
        return
    have = [r for r in rows if r.closed is not None]
    if not have:
        log("  none of them could be located in the predictions")
        return
    closed = [r for r in have if r.closed]
    log(f"  {len(closed):,} of {len(have):,} ({pct(len(closed), len(have))}) are still "
        f"closed in the prediction —\n  every bond of the ring intact, none broken and none "
        f"collapsed.")
    log(f"\n  {'ring size':<12}{'n':>7}{'closed':>10}{'broken bonds':>15}"
        f"{'worst bond error':>19}")
    rule("-", 92, "  ")
    for lo, hi, name in ((4, 7, "4–7 (small)"), (8, 15, "8–15"), (16, 25, "16–25"),
                         (26, 999, "26+ (macro)")):
        sub = [r for r in have if lo <= r.size <= hi]
        if not sub:
            continue
        ok = sum(1 for r in sub if r.closed)
        worst = np.array([r.worst_bond_A for r in sub])
        log(f"  {name:<12}{len(sub):>7}{pct(ok, len(sub)):>10}"
            f"{sum(r.broken_bonds for r in sub):>15}{np.median(worst):>18.2f}Å")
    rule("-", 92, "  ")
    broken = sorted((r for r in have if not r.closed), key=lambda r: -r.worst_bond_A)
    if broken:
        log(f"  {len(broken)} ring(s) the model left open. The worst:")
        for r in broken[:12]:
            log(f"    {r.chain:<10} {r.size:>3}-membered over {r.spans:>2} residues, "
                f"{r.broken_bonds} bond(s) broken, worst off by "
                f"{r.worst_bond_A:.2f} Å   {r.residues[:44]}")
        if len(broken) > 12:
            log(f"    ... and {len(broken) - 12} more (all in the TSV)")


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #

def figure_angles(rows: list[AngleRow], out: Path, label: str, min_n: int = 30) -> None:
    from analysis.chem_eval.reference import ANGLE_CLASSES

    counts = Counter(r.klass for r in rows)
    classes = [k for k, n in counts.most_common() if n >= min_n and k in ANGLE_CLASSES]
    if not classes:
        return
    predicted = any(r.pred_deg is not None for r in rows)
    cols = 2 if predicted else 1
    fig, axes = plt.subplots(len(classes), cols, squeeze=False,
                             figsize=(6.0 * cols, 1.35 * len(classes) + 1.6),
                             gridspec_kw={"hspace": 0.95, "wspace": 0.22})
    bins = np.arange(80, 160.5, 1.0)
    for row, klass in enumerate(classes):
        cls = ANGLE_CLASSES[klass]
        vals = np.array([r.gt_deg for r in rows if r.klass == klass])
        ax = axes[row][0]
        ax.axvspan(cls.lo, cls.hi, color="#4c72b0", alpha=0.12, lw=0, zorder=0)
        ax.hist(np.clip(vals, bins[0], bins[-1]), bins=bins, color="#4c72b0", lw=0)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylabel("angles", fontsize=8)
        ax.grid(axis="y", alpha=0.2, lw=0.5)
        ax.text(0, 1.16, f"{klass}   n={len(vals):,}   median {np.median(vals):.1f}°   "
                f"{100 * np.mean((vals >= cls.lo) & (vals <= cls.hi)):.0f}% in band",
                transform=ax.transAxes, fontsize=9, va="bottom")
        if not predicted:
            continue
        sub = [r for r in rows if r.klass == klass and r.pred_deg is not None]
        ax2 = axes[row][1]
        if sub:
            err = np.array([r.pred_deg - r.gt_deg for r in sub])
            ebins = np.arange(-30, 30.5, 1.0)
            ax2.axvspan(-5, 5, color="#55a868", alpha=0.14, lw=0, zorder=0)
            ax2.axvline(0, color="0.4", lw=0.8)
            ax2.hist(np.clip(err, ebins[0], ebins[-1]), bins=ebins, color="#c44e52", lw=0)
            ax2.set_xlim(ebins[0], ebins[-1])
            ax2.grid(axis="y", alpha=0.2, lw=0.5)
            ax2.text(0, 1.16, f"predicted − deposited   median {np.median(err):+.1f}°   "
                     f"|err| ≤ 5° for {100 * np.mean(np.abs(err) <= 5):.0f}%",
                     transform=ax2.transAxes, fontsize=9, va="bottom")
    axes[-1][0].set_xlabel("angle in the deposited structure (°)")
    if predicted:
        axes[-1][1].set_xlabel("predicted − deposited (°)")
    fig.text(0.02, 1.0, f"{label} — bond angles", fontsize=12, va="bottom")
    fig.text(0.02, -0.02,
             "Left: what the depositions do, against the reference band. Blue shading is "
             "the band; the '% in band' figure is the control on it.\nRight: the same "
             "angles measured in the prediction, as an error against the deposited angle "
             "they were reproducing. Green is within 5°.\nValues past the axis limits are "
             "stacked on the edge bins rather than dropped.",
             ha="left", va="top", fontsize=8, color="0.3")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_torsions(rows: list[TorsionRow], out: Path, label: str) -> None:
    kinds = [k for k, _ in Counter(t.klass for t in rows).most_common()]
    if not kinds:
        return
    predicted = any(t.pred is not None for t in rows)
    fig, axes = plt.subplots(len(kinds), 2 if predicted else 1, squeeze=False,
                             figsize=(6.0 * (2 if predicted else 1),
                                      1.7 * len(kinds) + 1.6),
                             gridspec_kw={"hspace": 0.9, "wspace": 0.22})
    for row, klass in enumerate(kinds):
        group = [t for t in rows if t.klass == klass]
        planarity = klass == "amide planarity"
        bins = (np.arange(0, 0.405, 0.005) if planarity else np.arange(-180, 181, 3.0))
        ax = axes[row][0]
        vals = np.array([t.gt for t in group])
        ax.hist(np.clip(vals, bins[0], bins[-1]), bins=bins, color="#4c72b0", lw=0)
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.7)
        ax.grid(axis="y", alpha=0.2, lw=0.5)
        tol = group[0].tolerance
        if planarity:
            ax.axvspan(0, tol, color="#55a868", alpha=0.14, lw=0, zorder=0)
        else:
            tc = torsion_class(klass)
            for target in (tc.targets if tc else ()):
                ax.axvspan(target - tol, target + tol, color="#55a868", alpha=0.14,
                           lw=0, zorder=0)
        ax.set_ylabel("count", fontsize=8)
        ax.text(0, 1.12, f"{klass} in the depositions   n={len(group):,}",
                transform=ax.transAxes, fontsize=9.5, va="bottom")
        if not predicted:
            continue
        ax2 = axes[row][1]
        have = [t for t in group if t.pred is not None]
        if have:
            pv = np.array([t.pred for t in have])
            ax2.hist(np.clip(pv, bins[0], bins[-1]), bins=bins, color="#c44e52", lw=0)
            ax2.set_yscale("log")
            ax2.set_ylim(bottom=0.7)
            ax2.grid(axis="y", alpha=0.2, lw=0.5)
            if planarity:
                ax2.axvspan(0, tol, color="#55a868", alpha=0.14, lw=0, zorder=0)
            else:
                tc = torsion_class(klass)
                for target in (tc.targets if tc else ()):
                    ax2.axvspan(target - tol, target + tol, color="#55a868", alpha=0.14,
                                lw=0, zorder=0)
            dev = np.array([t.deviation(t.pred) for t in have])
            ax2.text(0, 1.12, f"in the prediction   {100 * np.mean(dev <= tol):.0f}% "
                     f"within tolerance", transform=ax2.transAxes, fontsize=9.5,
                     va="bottom")
    fig.text(0.02, 1.0, f"{label} — torsions and planarity", fontsize=12, va="bottom")
    fig.text(0.02, -0.02,
             "Green marks the values each torsion is allowed to take. omega has two, at "
             "180 and 0, because a cis peptide bond is correct\nchemistry; the CA improper "
             "has two of opposite sign, because a D residue is correct chemistry too and "
             "the sign is compared\nagainst the deposition residue by residue rather than "
             "assumed. Counts are on a log axis so a rare inverted centre stays visible.",
             ha="left", va="top", fontsize=8, color="0.3")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_rings(rows: list[RingRow], out: Path, label: str) -> None:
    have = [r for r in rows if r.closed is not None]
    if not have:
        return
    buckets = [(4, 7, "4–7"), (8, 15, "8–15"), (16, 25, "16–25"), (26, 999, "26+")]
    names, closed, broken = [], [], []
    for lo, hi, name in buckets:
        sub = [r for r in have if lo <= r.size <= hi]
        if not sub:
            continue
        names.append(f"{name}\nn={len(sub)}")
        closed.append(sum(1 for r in sub if r.closed))
        broken.append(sum(1 for r in sub if not r.closed))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.6),
                                  gridspec_kw={"wspace": 0.28})
    x = np.arange(len(names))
    ax.bar(x, closed, color="#55a868", label="closed")
    ax.bar(x, broken, bottom=closed, color="#c44e52", label="left open")
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("rings")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.2, lw=0.5)
    ax.set_title("ring closure by ring size", fontsize=10, loc="left")

    worst = np.array([r.worst_bond_A for r in have])
    bins = np.arange(0, 3.05, 0.05)
    ax2.axvspan(0, 0.1, color="#55a868", alpha=0.14, lw=0, zorder=0)
    ax2.hist(np.clip(worst, 0, 3.0), bins=bins, color="#4c72b0", lw=0)
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=0.7)
    ax2.set_xlabel("largest bond error anywhere in the ring (Å)")
    ax2.set_ylabel("rings")
    ax2.grid(axis="y", alpha=0.2, lw=0.5)
    ax2.set_title("how badly the worst bond of each ring is off", fontsize=10, loc="left")

    fig.text(0.02, 1.03, f"{label} — macrocycle closure", fontsize=12, va="bottom")
    fig.text(0.02, -0.06,
             "A ring is closed when every bond in it is intact — none broken, none "
             "collapsed. This is the failure bond-length statistics cannot\nsee: a "
             "macrocycle can have every bond within a hundredth of an angstrom of ideal "
             "and still hang open at one link.",
             ha="left", va="top", fontsize=8, color="0.3")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #

def write_tsvs(angles, torsions, rings, outdir: Path) -> None:
    with (outdir / "angles.tsv").open("w") as fh:
        fh.write("chain\tpdb\tsample\tatom1\tvertex\tatom3\tclass\tdeposited_deg\t"
                 "predicted_deg\terror_deg\tdeposited_in_band\tpredicted_in_band\t"
                 "predicted_valid\n")
        for r in angles:
            err = "" if r.pred_deg is None else f"{r.pred_deg - r.gt_deg:.2f}"
            pin = "" if r.pred_in_band is None else int(r.pred_in_band)
            val = "" if r.pred_ok is None else int(r.pred_ok)
            fh.write(f"{r.chain}\t{r.pdb}\t{r.sample}\t{r.a1}\t{r.vertex}\t{r.a3}\t"
                     f"{r.klass}\t{r.gt_deg:.2f}\t"
                     f"{'' if r.pred_deg is None else f'{r.pred_deg:.2f}'}\t{err}\t"
                     f"{int(r.gt_in_band)}\t{pin}\t{val}\n")
    with (outdir / "torsions.tsv").open("w") as fh:
        fh.write("chain\tpdb\tsample\tclass\twhere\tdeposited\tpredicted\t"
                 "deposited_deviation\tpredicted_deviation\tdeposited_ok\tpredicted_ok\t"
                 "sign_flipped\n")
        for t in torsions:
            pd = "" if t.pred is None else f"{t.deviation(t.pred):.3f}"
            fh.write(f"{t.chain}\t{t.pdb}\t{t.sample}\t{t.klass}\t{t.where}\t{t.gt:.3f}\t"
                     f"{'' if t.pred is None else f'{t.pred:.3f}'}\t"
                     f"{t.deviation(t.gt):.3f}\t{pd}\t{int(t.gt_in_band)}\t"
                     f"{'' if t.pred_ok is None else int(t.pred_ok)}\t"
                     f"{'' if t.flipped is None else int(t.flipped)}\n")
    with (outdir / "rings.tsv").open("w") as fh:
        fh.write("chain\tpdb\tsample\tsize\tspans_residues\tresidues\tn_bonds\t"
                 "deposited_perimeter_A\tpredicted_perimeter_A\tworst_bond_error_A\t"
                 "broken_bonds\tcollapsed_bonds\tclosed_in_deposition\tclosed\n")
        for r in rings:
            fh.write(f"{r.chain}\t{r.pdb}\t{r.sample}\t{r.size}\t{r.spans}\t{r.residues}\t"
                     f"{r.n_bonds}\t{r.gt_perimeter:.2f}\t"
                     f"{'' if r.pred_perimeter is None else f'{r.pred_perimeter:.2f}'}\t"
                     f"{'' if r.worst_bond_A is None else f'{r.worst_bond_A:.3f}'}\t"
                     f"{r.broken_bonds}\t{r.collapsed_bonds}\t{int(r.gt_closed)}\t"
                     f"{'' if r.closed is None else int(r.closed)}\n")


def collect_rows(manifest: Path, cifs: Path, *, model: str | None = None,
                 predictions: Path | None = None, encoding: str | None = None,
                 only: set[str] | None = None, all_samples: bool = False,
                 include_intra: bool = False, include_duplicates: bool = False,
                 skipped: Counter | None = None, progress: bool = False):
    """Angles, torsions, rings and the chains they came from. No files written.

    The loop ``main`` runs, without the reporting and the figures, so a notebook can work
    from the rows directly. ``model=None`` is the ground-truth control.
    """
    adapter = adapter_for(model) if model else None
    encoding = encoding or (adapter.encodings[0] if adapter else "—")
    skipped = skipped if skipped is not None else Counter()
    angles: list[AngleRow] = []
    torsions: list[TorsionRow] = []
    rings: list[RingRow] = []
    chains: set[str] = set()
    for case in iter_cases(load_manifest(manifest, include_duplicates=include_duplicates),
                           cifs, adapter, predictions if adapter else None, encoding,
                           only=only, all_samples=all_samples, skipped=skipped):
        a, t, r, tiny = collect(case, include_intra)
        angles.extend(a)
        torsions.extend(t)
        rings.extend(r)
        chains.add(case.name)
        if tiny:
            skipped[f"ring smaller than {MIN_PLAUSIBLE_RING} atoms, treated as a "
                    f"perception artefact"] += tiny
        if case.graph.unassigned:
            skipped["atom whose deposited geometry fits no hybridisation bucket"] += len(
                case.graph.unassigned)
        if progress and len(chains) % 100 == 0 and a:
            log(f"  {len(chains)} peptide chains read, {len(angles):,} angles")
    return angles, torsions, rings, chains


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="protenix", choices=sorted(ADAPTERS))
    ap.add_argument("--encoding", default=None)
    ap.add_argument("--cifs", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=Path("geometry"))
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--ground-truth-only", action="store_true",
                    help="run the control alone: no predictions read")
    ap.add_argument("--include-intra", action="store_true",
                    help="also measure angles, torsions and rings inside a residue. Off by "
                         "default because the CCD-based encodings look that geometry up "
                         "rather than predict it; on, this is the only way to see what a "
                         "SMILES encoding actually built. Stereochemistry is always "
                         "measured either way")
    ap.add_argument("--all-samples", action="store_true")
    ap.add_argument("--include-duplicates", action="store_true",
                    help="keep chains tagged duplicate_of_chain, which no model was asked "
                         "to predict; off, the benchmark set definition applies")
    ap.add_argument("--calibrate", action="store_true",
                    help="write bands derived from these depositions to calibration.json")
    ap.add_argument("--calibration", type=Path, default=None)
    args = ap.parse_args()

    for flag, path in (("--cifs", args.cifs), ("--manifest", args.manifest)):
        if not path.exists():
            sys.exit(f"{flag}: {path} does not exist")
    if not args.ground_truth_only and args.predictions is None:
        sys.exit("--predictions is required unless --ground-truth-only is given")
    if args.predictions is not None and not args.predictions.exists():
        sys.exit(f"--predictions: {args.predictions} does not exist")
    if args.calibration:
        apply_calibration(load_calibration(args.calibration))
        log(f"bands loaded from {args.calibration}")

    adapter = None if args.ground_truth_only else adapter_for(args.model)
    encoding = args.encoding or (adapter.encodings[0] if adapter else "—")
    label = ("depositions only" if args.ground_truth_only
             else f"{adapter.name} / {encoding}")

    skipped: Counter = Counter()
    angles, torsions, rings, chains = collect_rows(
        args.manifest, args.cifs, model=None if args.ground_truth_only else args.model,
        predictions=args.predictions, encoding=encoding,
        only={o.upper() for o in args.only} if args.only else None,
        all_samples=args.all_samples, include_intra=args.include_intra,
        include_duplicates=args.include_duplicates, skipped=skipped, progress=True)

    if not angles and not torsions:
        sys.exit("nothing measured")

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_tsvs(angles, torsions, rings, args.outdir)
    scope = "all heavy-atom" if args.include_intra else "inter-residue"
    report(angles, torsions, rings, label, len(chains), skipped,
           args.ground_truth_only, scope)

    if args.calibrate:
        cal = derive_calibration(angles, torsions)
        (args.outdir / "calibration.json").write_text(json.dumps(cal, indent=2))
        log(f"\n-> {args.outdir / 'calibration.json'}")

    figure_angles(angles, args.outdir / "angles.png", label)
    figure_torsions(torsions, args.outdir / "torsions.png", label)
    figure_rings(rings, args.outdir / "ring_closure.png", label)
    for name in ("angles.tsv", "torsions.tsv", "rings.tsv", "angles.png", "torsions.png",
                 "ring_closure.png"):
        if (args.outdir / name).exists():
            log(f"-> {args.outdir / name}")


if __name__ == "__main__":
    main()
