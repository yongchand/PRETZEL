#!/usr/bin/env python3
"""How long is a bond in the deposition, and did the model make it that long?

The standard chemical-validity check. Every heavy-atom bond between two residues of a
benchmark peptide is measured twice -- once in the deposited coordinates, once between the
same two atoms in the prediction -- and the two numbers are put side by side.

Inter-residue bonds, and not the others, for the reason the reference script gave: the
geometry inside a residue is a lookup. A co-folding model handed a component id gets its
bond lengths from a table it did not have to predict, so measuring them says more about the
CCD than about the model. What is actually predicted is what happens *between* residues --
the backbone amides that close the chain, the disulfides that staple it, the covalent links
to a macrocyclising scaffold. Those are the bonds here.

That premise has one exception in this benchmark and the script does not hide it. It holds
for the four layouts that keep CCD component ids -- AlphaFold3, HighFold3, Boltz2, and
Protenix's ``seq`` encoding. It fails completely for Protenix's ``smiles`` encoding, where
the peptide arrives as a bare molecular graph and *every* bond in it is predicted, intra-
residue ones included. Run those with ``--include-intra`` to see the bonds the seq
encodings get for free, and expect a different distribution; the report says which scope it
used.

No CCD
------
Connectivity is perceived from the deposited coordinates, not read from ``components.cif``.
That is a real constraint and it costs one thing: bond orders. Amide typing, which needs
them, falls back to the coordinate test the reference script kept for undefined residues --
a C-N bond is an amide when the carbon carries an O within 1.32 A or an S within 1.75 A.
The consequence is documented rather than hidden: an amide whose C=O refined long is typed
as a plain C-N, and the report names them.

Perception happens in the **deposition only**. The prediction is asked for the atoms the
deposition bonded, never for its own opinion of what is bonded. Let the prediction
re-perceive and a model that pulled a peptide bond to 4 A would be found to have no bond
there, so the bond it broke would never be measured and never counted against it. Deriving
the list from the deposition means a broken bond shows up as the 4 A outlier it is.

Bond typing
-----------
A bond's type is its element pair, with C-N split into amide and non-amide because the two
sit 0.14 A apart -- 1.33 against 1.47 -- and pooling them turns two sharp peaks into one
smear. Each type carries a reference band, and the band is checked as hard as the model is:
the fraction of *deposited* bonds inside it is the first thing the report prints, and a
type where that fraction is low has a mistyped band rather than a wrong deposition.

    python3 standard_bond_lengths.py --model protenix --encoding seq \\
        --cifs        /mnt/datastore/peptide_db/cifs_used \\
        --manifest    /mnt/datastore/peptide_db/6c4399f_data/peptide_manifest_6c4399f.json \\
        --predictions /mnt/datastore/peptide_db/cofold_outputs/protenix \\
        --outdir      out/protenix_seq

One run per model and encoding. ``--ground-truth-only`` skips the predictions entirely and
runs the control on its own, which is the right first command: it says whether the bands
are calibrated before any model is blamed for missing them.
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

from analysis.chem_eval.driver import Case, iter_cases, load_manifest          # noqa: E402
from analysis.chem_eval.models import ADAPTERS, adapter_for                    # noqa: E402
from analysis.chem_eval.reference import (BOND_AGREEMENT_A, COLLAPSED_A,        # noqa: E402
                                 apply_calibration, bond_ok, bond_type_for,
                                 is_broken, is_collapsed, load_calibration)
from analysis.chem_eval.report import control_banner, log, pct, rule           # noqa: E402


@dataclass
class BondRow:
    chain: str
    pdb: str
    category: str
    sample: str
    res1: str
    atom1: str
    res2: str
    atom2: str
    kind: str
    source: str
    intra: bool
    gt_A: float
    pred_A: float | None
    note: str

    @property
    def gt_in_band(self) -> bool:
        """Band-only. A diagnostic on the band, not a verdict on the structure."""
        return bond_type_for(self.kind).inside(self.gt_A)

    @property
    def pred_in_band(self) -> bool | None:
        if self.pred_A is None:
            return None
        return bond_type_for(self.kind).inside(self.pred_A)

    @property
    def gt_valid(self) -> bool:
        """The verdict on the deposited bond. True by construction -- it is its own reference."""
        return bond_ok(self.kind, self.gt_A, self.gt_A)

    @property
    def pred_valid(self) -> bool | None:
        """Inside the band, or within 0.05 Å of the bond it was reproducing."""
        if self.pred_A is None:
            return None
        return bond_ok(self.kind, self.pred_A, self.gt_A)

    @property
    def broken(self) -> bool:
        return (self.pred_A is not None
                and is_broken(bond_type_for(self.kind), self.pred_A, self.gt_A))

    @property
    def collapsed(self) -> bool:
        return self.pred_A is not None and is_collapsed(self.pred_A, self.gt_A)


# --------------------------------------------------------------------------- #
# Collecting                                                                  #
# --------------------------------------------------------------------------- #

def collect(case: Case, include_intra: bool) -> tuple[list[BondRow], Counter]:
    stat: Counter = Counter()
    graph = case.graph
    bonds = graph.bonds if include_intra else graph.inter_bonds
    sample = case.prediction.label if case.prediction else "—"
    rows: list[BondRow] = []
    for b in bonds:
        r1, r2 = graph.residue(b.a1), graph.residue(b.a2)
        kind = b.kind
        pred_A, note = None, ""
        if case.match is not None and case.match.ok:
            p, q = case.match.xyz(b.a1), case.match.xyz(b.a2)
            if p is None or q is None:
                note = "atom absent from the prediction"
                stat[note] += 1
            else:
                pred_A = float(np.linalg.norm(p - q))
        elif case.pred is not None:
            note = case.status
        else:
            note = case.status if case.status != "ok" else "no prediction"
        rows.append(BondRow(
            chain=case.name, pdb=case.pdb, category=case.category, sample=sample,
            res1=r1.label, atom1=b.a1[1], res2=r2.label, atom2=b.a2[1],
            kind=kind, source=b.source, intra=b.intra,
            gt_A=b.length, pred_A=pred_A, note=note))
    if graph.unassigned:
        stat["atom whose deposited geometry fits no hybridisation bucket"] += len(
            graph.unassigned)
    return rows, stat


# --------------------------------------------------------------------------- #
# Calibration                                                                 #
# --------------------------------------------------------------------------- #

def derive_calibration(rows: list[BondRow], min_n: int = 30,
                       coverage: float = 0.995) -> dict:
    """Bands wide enough to admit ``coverage`` of the deposited bonds of each type.

    An empirical band, not a chemical one, and it is written to its own file and stamped
    ``calibrated`` so it can never be mistaken for the literature default. It exists for
    the case where the control run fails: if the depositions really do refine a linkage
    outside the small-molecule range, the honest response is to say so explicitly and score
    against what the depositions do, not to quietly widen the literature band until it
    stops complaining.

    The tails are trimmed symmetrically rather than clipped at min/max, because a single
    misrefined bond would otherwise stretch a band far enough to admit anything.
    """
    out: dict[str, dict] = {}
    by_kind: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_kind[r.kind].append(r.gt_A)
    tail = (1.0 - coverage) / 2.0
    for kind, vals in by_kind.items():
        if len(vals) < min_n:
            continue
        a = np.array(vals)
        out[kind] = {"ideal": float(np.median(a)),
                     "lo": float(np.quantile(a, tail)),
                     "hi": float(np.quantile(a, 1 - tail)),
                     "n": len(vals)}
    return {"bonds": out}


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #

def _loose_chains(rows: list[BondRow], min_bonds: int = 5) -> list[tuple]:
    """Chains whose own deposited bonds mostly miss their own reference band.

    A property of the entry, not of any prediction, and it has to be named: a model scored
    against the band loses points on these chains for agreeing with chemistry instead of
    with the deposition. Judge them against their own deposited distance instead.
    """
    by_chain: dict[str, list[BondRow]] = defaultdict(list)
    for r in rows:
        by_chain[r.chain].append(r)
    out = []
    for chain, sub in by_chain.items():
        if len(sub) < min_bonds:
            continue
        bad = [r for r in sub if not r.gt_in_band]
        if len(bad) > len(sub) / 2:
            out.append((chain, len(sub), len(bad), float(np.median([r.gt_A for r in sub]))))
    return sorted(out, key=lambda t: -t[2] / t[1])


def report(rows: list[BondRow], label: str, chains: int, skipped: Counter,
           ground_truth_only: bool, scope: str) -> bool:
    log()
    rule("=")
    log(f"BOND LENGTHS  ·  {label}  ·  {len(rows):,} {scope} bonds in {chains} peptide chains")
    rule("=")

    # The control is run twice. The raw number includes the chains whose own refinement is
    # out of range, and is the honest headline. The number the bands are judged by excludes
    # them, because a band cannot be calibrated against structures that disagree with
    # themselves -- and those chains are not hidden, they are listed further down by name.
    loose = _loose_chains(rows)
    gt_ok = sum(1 for r in rows if r.gt_valid)
    band_ok = sum(1 for r in rows if r.gt_in_band)
    worst = sorted(
        ((k, sum(1 for r in rows if r.kind == k and r.gt_in_band),
          sum(1 for r in rows if r.kind == k))
         for k in {r.kind for r in rows}),
        key=lambda t: t[1] / max(t[2], 1))
    detail = [f"band alone, ignoring agreement: {band_ok:,}/{len(rows):,} "
              f"({100 * band_ok / max(len(rows), 1):.1f}%) — a diagnostic on the bands, "
              f"not a verdict"]
    if loose:
        detail.append(f"the shortfall is {len(loose)} chain(s) whose own refinement is out "
                      f"of range, named below")
    detail += [f"{k:<15} {100 * ok / n:5.1f}% of {n:,} deposited bonds inside the band"
               for k, ok, n in worst if n >= 10 and ok / n < 0.99]
    calibrated = control_banner("is every deposited bond valid?", gt_ok, len(rows), detail)

    if ground_truth_only:
        _report_types(rows, predicted=False)
        _report_extras(rows, skipped, loose)
        return calibrated

    have = [r for r in rows if r.pred_A is not None]
    log(f"\n  {len(have):,} of {len(rows):,} bonds could be located in the prediction "
        f"({pct(len(have), len(rows))})")
    _report_types(rows, predicted=True)
    _report_sources(rows)
    _report_extras(rows, skipped, loose)
    return calibrated


def _report_types(rows: list[BondRow], predicted: bool) -> None:
    log()
    if predicted:
        log(f"  {'bond type':<14}{'n':>7}{'deposited':>11}{'in band':>9}"
            f"{'predicted':>11}{'valid':>8}{'in band':>9}{'collapsed':>11}{'broken':>8}")
    else:
        log(f"  {'bond type':<14}{'n':>7}{'deposited':>11}{'in band':>9}{'band':>16}")
    rule("-", 92, "  ")
    for kind, n in Counter(r.kind for r in rows).most_common():
        bt = bond_type_for(kind)
        gt = np.array([r.gt_A for r in rows if r.kind == kind])
        gt_in = 100 * np.mean([bt.inside(v) for v in gt])
        if not predicted:
            log(f"  {kind:<14}{n:>7}{np.median(gt):>10.3f}Å{gt_in:>8.0f}%"
                f"{f'{bt.lo:.2f}-{bt.hi:.2f}':>16}")
            continue
        pr = np.array([r.pred_A for r in rows if r.kind == kind and r.pred_A is not None])
        if not pr.size:
            log(f"  {kind:<14}{n:>7}{np.median(gt):>10.3f}Å{gt_in:>8.0f}%{'—':>11}")
            continue
        sub = [r for r in rows if r.kind == kind and r.pred_A is not None]
        log(f"  {kind:<14}{n:>7}{np.median(gt):>10.3f}Å{gt_in:>8.0f}%"
            f"{np.median(pr):>10.3f}Å"
            f"{100 * np.mean([r.pred_valid for r in sub]):>7.0f}%"
            f"{100 * np.mean([bt.inside(v) for v in pr]):>8.0f}%"
            f"{sum(r.collapsed for r in sub):>11}"
            f"{sum(r.broken for r in sub):>8}")
    rule("-", 92, "  ")
    if predicted:
        log(f"  'valid' is the verdict: inside the band, or within {BOND_AGREEMENT_A} Å of the "
            f"deposited bond it\n  was reproducing. 'in band' beside it is the stricter, "
            f"deposition-blind figure, and the gap\n  between the two columns is how much "
            f"of the model's credit comes from matching an unusual\n  deposited bond rather "
            f"than an ordinary one.")
        log(f"  'collapsed' is a predicted bond under {COLLAPSED_A} Å that is also well short of "
            f"the deposited one --\n  fused atoms, not a short bond. 'broken' is more than "
            f"0.5 Å past both the band and the\n  deposition, judged per type so a healthy "
            f"2.33 Å diselenide is never called broken.")
    else:
        log("  'in band' is the fraction inside that type's reference range: a diagnostic on")
        log("  the band, since every deposited bond is valid by being its own reference.")


def _report_sources(rows: list[BondRow]) -> None:
    have = [r for r in rows if r.pred_A is not None and not r.intra]
    if not have:
        return
    log()
    rule("-", 92, "  ")
    log("  THE SAME BONDS, SPLIT BY WHO ASKED FOR THEM")
    rule("-", 92, "  ")
    log("  A backbone bond is one the model makes itself out of the chain it was handed. A")
    log("  declared bond is one the config had to name atom by atom, because no entity layout")
    log("  implies it. The model is answering two different questions and can be good at one.")
    log(f"\n  {'bond type':<14}{'asked by':<11}{'n':>7}{'deposited':>11}{'predicted':>11}"
        f"{'valid':>9}{'collapsed':>12}{'broken':>9}")
    rule("-", 92, "  ")
    for kind, _ in Counter(r.kind for r in have).most_common():
        bt = bond_type_for(kind)
        for name, want in (("backbone", True), ("declared", False)):
            g = [r for r in have if r.kind == kind and (r.source == "backbone") is want]
            if not g:
                continue
            gt = np.array([r.gt_A for r in g])
            pr = np.array([r.pred_A for r in g])
            nc = sum(r.collapsed for r in g)
            log(f"  {kind:<14}{name:<11}{len(g):>7}{np.median(gt):>10.3f}Å"
                f"{np.median(pr):>10.3f}Å"
                f"{100 * np.mean([r.pred_valid for r in g]):>8.0f}%"
                f"{nc:>7} ({100 * nc / len(g):>3.0f}%)"
                f"{sum(r.broken for r in g):>9}")
    rule("-", 92, "  ")


def _report_extras(rows: list[BondRow], skipped: Counter, loose: list[tuple]) -> None:
    if loose:
        log()
        rule("-", 92, "  ")
        log("  DEPOSITIONS WHOSE OWN BONDS ARE OUT OF RANGE")
        rule("-", 92, "  ")
        log(f"  {len(loose)} peptide chain(s) have more than half of their own deposited "
            f"bonds outside the\n  reference band. That is the ground truth being loose, "
            f"not the model being wrong; judge\n  these chains against their own deposited "
            f"distance rather than against the band:")
        for chain, n, out, med in loose[:25]:
            log(f"    {chain:<12} {out:>3}/{n:<3} outside, median {med:.3f} Å")
        if len(loose) > 25:
            log(f"    ... and {len(loose) - 25} more (every bond is in the TSV)")

    odd = [r for r in rows if r.source == "perceived" and not r.gt_in_band]
    if odd:
        log()
        rule("-", 92, "  ")
        log("  CONTACTS PERCEIVED AS BONDS THAT THE DEPOSITION NEVER DECLARED")
        rule("-", 92, "  ")
        log("  Close enough to be inside the covalent-radius cutoff, outside the reference "
            "band for\n  their element pair, and absent from struct_conn. Some are real "
            "covalent links the\n  depositor did not record; some are close contacts that "
            "are not bonds at all. Without a\n  CCD there is no way to tell them apart, so "
            "they are measured like any other bond and\n  named here rather than silently "
            "kept or silently dropped:")
        for r in sorted(odd, key=lambda r: -abs(r.gt_A - bond_type_for(r.kind).ideal))[:20]:
            log(f"    {r.chain:<10} {r.res1}.{r.atom1:<6}-{r.res2}.{r.atom2:<8} "
                f"{r.kind:<14} {r.gt_A:.3f} Å")
        if len(odd) > 20:
            log(f"    ... and {len(odd) - 20} more")

    declared_bad = [r for r in rows if r.source in ("covale", "disulf")
                    and not r.gt_in_band]
    if declared_bad:
        log(f"\n  {len(declared_bad)} bond(s) the deposition explicitly declared are "
            f"themselves outside the reference\n  band. Those are defects in the ground "
            f"truth -- 8TOR declares a 1.33 Å C-S bond, which no\n  C-S bond can be -- and "
            f"a model reproducing the correct length will be scored wrong on\n  them. They "
            f"are in the TSV with source=covale and deposited_in_band=0.")

    log()
    log("  where the deposition records each bond: "
        + ", ".join(f"{v:,}x {k}" for k, v in Counter(r.source for r in rows).most_common()))
    intra_same = sum(1 for r in rows if not r.intra and r.res1 == r.res2)
    if intra_same:
        log(f"  {intra_same} join two atoms of one residue -- a staple no component definition "
            f"carries")
    for why, n in skipped.most_common():
        log(f"  skipped {n:5,}  {why}")


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #

def _log_counts(ax) -> None:
    """Counts on a log axis, floored just under 1.

    Not a stylistic choice. C-N amide outnumbers S-S by more than an order of magnitude,
    and on a linear axis every bond type but the amide is a flat line on the baseline --
    the multi-peak structure the figure exists to show becomes invisible. A log axis puts a
    peak of 120 and a peak of 2,400 on one page at the cost of making neither height
    quantitative, which is the right trade: the question is where the peaks are.
    """
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.7)
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", alpha=0.25, lw=0.5)


def figure_distribution(rows: list[BondRow], out: Path, label: str,
                        min_n: int = 15) -> None:
    """Deposited bond lengths: pooled, then one panel per type against its band."""
    counts = Counter(r.kind for r in rows)
    kinds = [k for k, n in counts.most_common() if n >= min_n]
    dropped = {k: n for k, n in counts.items() if k not in kinds}
    if not kinds:
        return
    lo = max(0.9, min(r.gt_A for r in rows) - 0.04)
    hi = min(3.0, max(r.gt_A for r in rows) + 0.04)
    bins = np.arange(lo, hi + 0.01, 0.01)

    n = len(kinds)
    heights = [2.0] + [1.05] * n
    total = sum(heights) + 1.6
    fig, axes = plt.subplots(n + 1, 1, sharex=True, figsize=(11.5, total),
                             gridspec_kw={"height_ratios": heights, "hspace": 1.15})
    fig.subplots_adjust(left=0.075, right=0.99, top=1 - 0.55 / total, bottom=0.42 / total)

    top = axes[0]
    top.hist([r.gt_A for r in rows], bins=bins, color="0.35", lw=0)
    _log_counts(top)
    top.set_ylabel("bonds")
    top.text(0, 1.20, f"{len(rows):,} deposited bonds in "
             f"{len({r.chain for r in rows})} benchmark peptide chains",
             transform=top.transAxes, fontsize=12, va="bottom")
    top.text(0, 1.04, f"{label} — all types pooled; each peak below is one kind of bond",
             transform=top.transAxes, fontsize=8.5, color="0.35", va="bottom")

    for ax, kind in zip(axes[1:], kinds):
        bt = bond_type_for(kind)
        vals = np.array([r.gt_A for r in rows if r.kind == kind])
        ax.axvspan(bt.lo, bt.hi, color="#4c72b0", alpha=0.10, lw=0, zorder=0)
        ax.hist(vals, bins=bins, color="#4c72b0", lw=0)
        _log_counts(ax)
        ax.set_ylabel("bonds", fontsize=9)
        ax.set_ylim(0.7, max(int(np.histogram(vals, bins=bins)[0].max()), 1) * 2.2)
        inside = 100 * np.mean([bt.inside(v) for v in vals])
        ax.text(0, 1.36, f"{kind}   n={len(vals):,}   median {np.median(vals):.3f} Å",
                transform=ax.transAxes, fontsize=10.5, va="bottom")
        ax.text(0, 1.06, f"{bt.note}  ·  band {bt.lo:.2f}–{bt.hi:.2f} Å ({bt.source})  ·  "
                f"{inside:.0f}% of deposited bonds inside it",
                transform=ax.transAxes, fontsize=8.2, color="0.35", va="bottom")

    axes[-1].set_xlabel("bond length in the deposited structure (Å)")
    axes[0].set_xlim(lo, hi)
    note = ("Counts are on a log axis so a 120-bond peak and a 2,400-bond peak fit on one "
            "page; heights are not comparable, positions are.\nThe faint band on each row "
            "is what that kind of bond measures in small-molecule crystallography. It is a "
            "check on this figure as much as\non the depositions: '% inside' is how often "
            "the ground truth agrees, and a low number means the band is drawn wrong.")
    if dropped:
        listed = ", ".join(f"{k} ({v})" for k, v in sorted(dropped.items(),
                                                          key=lambda kv: -kv[1]))
        note += f"\nTypes with fewer than {min_n} bonds get no panel: {listed}."
    fig.text(0.075, -0.015, note, ha="left", va="top", fontsize=8.5, color="0.3")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_prediction(rows: list[BondRow], out: Path, label: str,
                      min_n: int = 15) -> None:
    """Predicted minus deposited, per bond type. Zero is agreement, not correctness.

    Separate from the distribution figure because it answers a different question. The
    distribution asks what a bond is; this asks whether the model reproduced the particular
    bond in front of it, which is the only comparison that survives a deposition refining
    its amides 0.15 A long.
    """
    have = [r for r in rows if r.pred_A is not None]
    if not have:
        return
    counts = Counter(r.kind for r in have)
    kinds = [k for k, n in counts.most_common() if n >= min_n]
    if not kinds:
        return

    fig, axes = plt.subplots(len(kinds), 1, sharex=True,
                             figsize=(11.0, 1.15 * len(kinds) + 1.8),
                             gridspec_kw={"hspace": 0.95})
    axes = np.atleast_1d(axes)
    bins = np.arange(-0.6, 0.601, 0.01)
    for ax, kind in zip(axes, kinds):
        d = np.array([r.pred_A - r.gt_A for r in have if r.kind == kind])
        clipped = np.clip(d, bins[0], bins[-1])
        ax.axvspan(-0.05, 0.05, color="#55a868", alpha=0.13, lw=0, zorder=0)
        ax.axvline(0, color="0.4", lw=0.8, zorder=1)
        ax.hist(clipped, bins=bins, color="#c44e52", lw=0)
        _log_counts(ax)
        ax.set_ylabel("bonds", fontsize=9)
        within = 100 * np.mean(np.abs(d) <= 0.05)
        ax.text(0, 1.30, f"{kind}   n={len(d):,}   median error "
                f"{np.median(d):+.3f} Å   |error| ≤ 0.05 Å for {within:.0f}%",
                transform=ax.transAxes, fontsize=10, va="bottom")
        beyond = int(np.sum(np.abs(d) > 0.6))
        if beyond:
            ax.text(1.0, 1.30, f"{beyond} beyond ±0.6 Å, stacked on the edges",
                    transform=ax.transAxes, fontsize=8.2, color="0.35", va="bottom",
                    ha="right")
    axes[-1].set_xlabel("predicted − deposited bond length (Å)")
    axes[0].set_xlim(bins[0], bins[-1])
    fig.text(0.07, 1.0, f"{label} — each bond against the deposited bond it was supposed "
             f"to reproduce", fontsize=12, va="bottom")
    fig.text(0.07, -0.02,
             "Green is agreement within 0.05 Å, about the width of a well-refined bond's "
             "own uncertainty. Values past ±0.6 Å are piled on the\nedge bins rather than "
             "dropped, and counted in the corner, so a broken bond stays visible without "
             "flattening the part of the axis\nwhere the chemistry is.",
             ha="left", va="top", fontsize=8.5, color="0.3")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #

def write_tsv(rows: list[BondRow], path: Path) -> None:
    with path.open("w") as fh:
        fh.write("chain\tpdb\tcategory\tsample\tres1\tatom1\tres2\tatom2\tbond_type\t"
                 "source\tintra_residue\tdeposited_A\tpredicted_A\tdelta_A\t"
                 "deposited_in_band\tpredicted_in_band\tpredicted_valid\tcollapsed\t"
                 "broken\tnote\n")
        for r in rows:
            delta = "" if r.pred_A is None else f"{r.pred_A - r.gt_A:.3f}"
            pin = "" if r.pred_in_band is None else int(r.pred_in_band)
            val = "" if r.pred_valid is None else int(r.pred_valid)
            fh.write(f"{r.chain}\t{r.pdb}\t{r.category}\t{r.sample}\t{r.res1}\t{r.atom1}\t"
                     f"{r.res2}\t{r.atom2}\t{r.kind}\t{r.source}\t{int(r.intra)}\t"
                     f"{r.gt_A:.3f}\t{'' if r.pred_A is None else f'{r.pred_A:.3f}'}\t"
                     f"{delta}\t{int(r.gt_in_band)}\t{pin}\t{val}\t{int(r.collapsed)}\t"
                     f"{int(r.broken)}\t{r.note}\n")


def collect_rows(manifest: Path, cifs: Path, *, model: str | None = None,
                 predictions: Path | None = None, encoding: str | None = None,
                 only: set[str] | None = None, all_samples: bool = False,
                 include_intra: bool = False, include_duplicates: bool = False,
                 skipped: Counter | None = None,
                 progress: bool = False) -> tuple[list[BondRow], set[str]]:
    """Every measured bond, and the chains they came from. No files written.

    The loop ``main`` runs, with the reporting and the figures left out, so a notebook can
    hold the rows and ask its own questions of them rather than re-reading a TSV somebody
    else's flags produced. ``model=None`` is the ground-truth control: no predictions are
    read and every deposited bond still comes back.
    """
    adapter = adapter_for(model) if model else None
    encoding = encoding or (adapter.encodings[0] if adapter else "—")
    skipped = skipped if skipped is not None else Counter()
    rows: list[BondRow] = []
    chains: set[str] = set()
    for case in iter_cases(load_manifest(manifest, include_duplicates=include_duplicates),
                           cifs, adapter, predictions if adapter else None, encoding,
                           only=only, all_samples=all_samples, skipped=skipped):
        got, stat = collect(case, include_intra)
        rows.extend(got)
        chains.add(case.name)
        skipped.update(stat)
        if progress and len(chains) % 100 == 0 and got:
            log(f"  {len(chains)} peptide chains read, {len(rows):,} bonds")
    return rows, chains


def rows_to_frame(rows: list[BondRow]):
    """The rows as a DataFrame, with the derived verdicts the TSV carries.

    pandas is imported here rather than at module scope: the evaluator runs as a script on
    machines that need only numpy, and this is the one entry point that wants a frame.
    """
    import pandas as pd

    return pd.DataFrame([{
        "chain": r.chain, "pdb": r.pdb, "category": r.category, "sample": r.sample,
        "res1": r.res1, "atom1": r.atom1, "res2": r.res2, "atom2": r.atom2,
        "bond_type": r.kind, "source": r.source, "intra_residue": r.intra,
        "deposited_A": r.gt_A, "predicted_A": r.pred_A,
        "delta_A": None if r.pred_A is None else r.pred_A - r.gt_A,
        "deposited_in_band": r.gt_in_band, "predicted_in_band": r.pred_in_band,
        "predicted_valid": r.pred_valid, "collapsed": r.collapsed, "broken": r.broken,
        "note": r.note,
    } for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="protenix", choices=sorted(ADAPTERS))
    ap.add_argument("--encoding", default=None,
                    help="config variant to read (default: the model's first)")
    ap.add_argument("--cifs", type=Path, required=True,
                    help="directory of deposited mmCIFs, named <PDB>.cif")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=Path("bond_lengths"))
    ap.add_argument("--only", nargs="+", default=None,
                    help="limit to these PDB ids or PDB_chain stems")
    ap.add_argument("--ground-truth-only", action="store_true",
                    help="run the control alone: no predictions read, bands checked "
                         "against the depositions")
    ap.add_argument("--include-intra", action="store_true",
                    help="also measure bonds inside a residue. Off by default because the "
                         "CCD-based encodings look them up rather than predict them; on, "
                         "this is the only way to see what a SMILES encoding actually built")
    ap.add_argument("--all-samples", action="store_true",
                    help="read all five samples per chain instead of the top-ranked one")
    ap.add_argument("--calibrate", action="store_true",
                    help="write bands derived from these depositions to calibration.json")
    ap.add_argument("--calibration", type=Path, default=None,
                    help="load bands from a calibration.json written by --calibrate")
    ap.add_argument("--include-duplicates", action="store_true",
                    help="keep chains tagged duplicate_of_chain, which no model was asked "
                         "to predict; off, the benchmark set definition applies")
    ap.add_argument("--min-n", type=int, default=15,
                    help="a bond type needs this many bonds to get its own figure panel")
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
    rows, chains = collect_rows(
        args.manifest, args.cifs, model=None if args.ground_truth_only else args.model,
        predictions=args.predictions, encoding=encoding,
        only={o.upper() for o in args.only} if args.only else None,
        all_samples=args.all_samples, include_intra=args.include_intra,
        include_duplicates=args.include_duplicates, skipped=skipped, progress=True)

    if not rows:
        sys.exit("no bonds collected")

    args.outdir.mkdir(parents=True, exist_ok=True)
    scope = "all heavy-atom" if args.include_intra else "inter-residue"
    write_tsv(rows, args.outdir / "bond_lengths.tsv")
    report(rows, label, len(chains), skipped, args.ground_truth_only, scope)

    if args.calibrate:
        cal = derive_calibration(rows)
        (args.outdir / "calibration.json").write_text(json.dumps(cal, indent=2))
        log(f"\n-> {args.outdir / 'calibration.json'}  "
            f"({len(cal['bonds'])} bond types, from the depositions)")

    figure_distribution(rows, args.outdir / "deposited_bond_lengths.png", label,
                        min_n=args.min_n)
    if not args.ground_truth_only:
        figure_prediction(rows, args.outdir / "predicted_minus_deposited.png", label,
                          min_n=args.min_n)
    log(f"\n-> {args.outdir / 'bond_lengths.tsv'}")
    log(f"-> {args.outdir / 'deposited_bond_lengths.png'}")
    if not args.ground_truth_only:
        log(f"-> {args.outdir / 'predicted_minus_deposited.png'}")


if __name__ == "__main__":
    main()
