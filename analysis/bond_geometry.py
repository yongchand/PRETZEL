#!/usr/bin/env python3
"""How long is a bond the CCD does not define, in the deposition and in the prediction?

Every heavy-atom bond inside a residue comes from that residue's CCD component definition,
so a co-folding model gets it for free -- the geometry is looked up, not predicted. The
bonds that are actually *predicted* are the ones **between** residues: the backbone amides
that close the chain, the disulfides that staple it, the covalent links to a macrocyclising
scaffold. This script measures exactly those, and only those.

It answers two questions with one distance:

1. **What does the deposition say a non-CCD bond is?** Every inter-residue bond of every
   benchmark peptide, measured in the deposited coordinates. The distribution is
   multi-modal by construction -- an amide C-N sits near 1.33 A, a disulfide S-S near
   2.04 A -- so the histogram is really several histograms laid on one axis, and the peaks
   are the bond types.

2. **Did the model put the same two atoms the same distance apart?** *Ground truth* below
   always means the deposited PDB structure, which is the name the figures use. The atom
   census in
   ``check_config_fidelity.py`` establishes that Protenix returns every heavy atom the
   config asked for, so both endpoints of a deposited bond can be located in the prediction
   by name. Their separation there is the model's answer for that bond, measured on
   identical terms. A pair that has drifted to 8 A is not a long bond; it is a bond the
   model did not make, and the axis break keeps those from flattening the part of the range
   where the chemistry lives.

Bond typing
-----------
A bond's type is its element pair, with one refinement that matters: a C-N bond is split
into **amide** and **non-amide**, because the two sit 0.14 A apart (1.33 vs 1.47) and
pooling them turns two sharp peaks into one wide smear. Amide is decided from the
deposited coordinates -- the carbon carries an O within 1.32 A or an S within 1.75 A, i.e.
it is a carbonyl (or thiocarbonyl) carbon -- rather than from a CCD bond order, so a
residue whose connectivity had to be perceived from coordinates is typed the same way as
one with an authoritative definition.

Each type carries a reference range from small-molecule crystallography, drawn as a faint
band. The band is a sanity check on the script as much as on the model: the fraction of
*deposited* bonds landing inside it is reported, and a type where that fraction is low has
a mistyped band, not a wrong deposition.

    python3 analysis/bond_geometry.py --model Protenix \\
        --cifs        ~/Documents/peptide_benchmark_work/cifs_used \\
        --manifest    ~/Documents/peptide_benchmark_work/configs_v8/peptide_manifest.json \\
        --configs     ~/Documents/peptide_benchmark_work/models_cofold_inputs_v8/protenix \\
        --components  ~/Documents/peptide_benchmark_work/components.cif \\
        --predictions ~/Documents/peptide_benchmark_work/models_cofold_outputs_v8/protenix \\
        --outdir      ~/Documents/peptide_benchmark_work/bond_geometry_v8/Protenix

One run per model. This script writes the per-bond table and the ground-truth distribution
figure; the model-against-model comparison is
``modules/figures/plot_bond_forest.py``, which reads one of these tables per model
and draws every model on a single forest plot. It lives in its own script because a bond is
a fact about the deposited structure and every model was asked to build the same one,
whereas a model's configs and predictions each sit in their own directory tree and have to
be read one model at a time.

What is left out, and why
-------------------------
* **Bonds to another chain.** ``cross_chain_bonds`` tethers 14 of the benchmark peptides to
  their binding partner. Neither endpoint pair can be seated on shared terms -- the config
  builders do not declare them and the receptor is aligned separately -- so they are
  counted in the report and excluded from the distributions rather than measured on a
  different footing from everything else.
* **Bonds whose endpoint the deposition never modelled.** No coordinate, no distance.
  Counted and named.
* **Hydrogens.** No prediction has any.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import log  # noqa: E402

from dataset_curation.characterize_peptides import plan_chain                        # noqa: E402
from dataset_curation.pretzel_set import manifest_drop_reason                        # noqa: E402
from config_validation.check_config_fidelity import ADAPTERS, read_prediction         # noqa: E402
from modules.mmcif_reading.bond_limits import (BOND_BROKEN_A, BOND_TYPES,        # noqa: E402
                                 BondType, bond_type, type_for)
from modules.mmcif_reading.ccd_library import CCDLibrary                          # noqa: E402
from modules.mmcif_reading.exact_paths import exists_exact                        # noqa: E402
from modules.mmcif_reading.peptide_chain_smiles import chain_to_smiles            # noqa: E402
from modules.mmcif_reading.cif_polymers import CifPolymers  # noqa: E402

#: Fallback carbonyl test, for a residue components.cif does not define: a carbon is a
#: carbonyl carbon when one of its own residue's oxygens is this close. A C=O double bond
#: is 1.23 A and a C-O single bond is 1.43 A, so 1.32 A splits them with room on both
#: sides. Only a fallback because it is a statement about refinement as much as about
#: chemistry -- 9EMZ's ALO refines its backbone C=O out to 1.45 A, and that residue is
#: still an amide.
CARBONYL_O_A = 1.32
#: The same test for a thiocarbonyl: C=S is 1.68 A, C-S single is 1.81 A.
CARBONYL_S_A = 1.75

_HYDROGEN = {"H", "D"}






# --------------------------------------------------------------------------- #
# Collecting the bonds                                                        #
# --------------------------------------------------------------------------- #

@dataclass
class BondRow:
    peptide_chain: str
    pdb: str
    category: str
    res1: str
    atom1: str
    res2: str
    atom2: str
    element1: str
    element2: str
    kind: str                    # bond type label
    source: str                  # backbone | covale | disulf | distance | ...
    intra_residue: bool
    gt_A: float
    pred_A: float | None
    pred_note: str


def _is_carbonyl(residue, atom_id: str, ccd: CCDLibrary, xyz_of) -> bool:
    """Does this carbon carry a double-bonded O (or S) inside its own residue?

    Asked of the CCD component first, because that is a statement about the chemistry and
    the coordinates are a statement about the refinement. Five benchmark amides refine
    their carbonyl out past 1.35 A -- 9EMZ's ALO204 reaches 1.45 A -- and a distance test
    files every one of them as a plain C-N single bond, which then reports a 1.65 A amide
    as a well-behaved amine instead of the outlier it is.

    Coordinates are the fallback, for a residue components.cif does not define.
    """
    comp = ccd.component(residue.comp_id)
    if comp is not None and comp.bonds:
        for b in comp.bonds_of(atom_id):
            other = b.atom_2 if b.atom_1 == atom_id else b.atom_1
            el = next((a.element.upper() for a in comp.atoms if a.atom_id == other), "")
            if el in ("O", "S") and b.order.upper() in ("DOUB", "AROM"):
                return True
        return False

    here = xyz_of(residue, atom_id)
    if here is None:
        return False
    for other in residue.atoms.values():
        if other.atom_id == atom_id:
            continue
        el = other.element.upper()
        limit = CARBONYL_O_A if el == "O" else CARBONYL_S_A if el == "S" else None
        if limit is None:
            continue
        if float(np.linalg.norm(here - np.asarray(other.xyz))) <= limit:
            return True
    return False


def collect_chain(pdb: str, chain: str, entry: dict, adapter, encoding: str, cifs: Path,
                  configs: Path, ccd: CCDLibrary, predictions: Path) -> tuple[list, dict]:
    """Every non-CCD bond of one peptide chain, deposited length and predicted length."""
    stat = Counter()
    cif = cifs / f"{pdb}.cif"
    res = chain_to_smiles(str(cif), chain, ccd)
    if res.error:
        return [], {"status": f"chain_to_smiles: {res.error}"}

    pol = CifPolymers(cif)
    layout = plan_chain(res, pol.sequence(chain), ccd, pol.comp_at(chain))

    # The deposited half of this table needs neither a config nor a prediction -- it is the
    # mmCIF's own geometry -- so a chain with no config still contributes its ground-truth
    # bonds, with the prediction column left empty and the reason recorded. Returning
    # nothing here instead used to drop the chain from the table entirely, and the six
    # chains over Protenix's token cap then had no measured bond in any model's table,
    # which reads downstream as "this chain has no bonds" rather than "no model was asked".
    config = adapter.config_path(configs, pdb, chain, encoding)
    have_config = exists_exact(config)

    cif_pred = (adapter.prediction_cif(predictions, pdb, chain, encoding)
                if have_config else None)
    pred = None
    status = "ok"
    if not have_config:
        status = "no config written"
    elif cif_pred is None:
        status = "no prediction"
    else:
        try:
            pred = read_prediction(cif_pred)
        except Exception as exc:                                    # noqa: BLE001
            status = f"prediction unreadable: {type(exc).__name__}"
    place = adapter.read_layout(config, res, layout, chain, pred) if have_config else None

    by_key = {r.key: r for r in res.residues}

    def xyz_of(residue, atom_id):
        atom = residue.atoms.get(atom_id) if residue is not None else None
        return None if atom is None else np.asarray(atom.xyz, dtype=float)

    def predicted(key, atom_id):
        """Where the prediction put this deposited atom, or why it could not be found."""
        if pred is None or place is None:
            return None, status
        loc = place.where.get(key)
        if loc is None:
            return None, "residue not seated in the config"
        got = pred.chains.get(loc[0], {}).get(loc[1])
        if got is None:
            return None, "residue absent from the prediction"
        xyz = got.atoms.get(atom_id)
        return (xyz, "") if xyz is not None else (None, "atom absent from the prediction")

    rows = []
    for bond in res.inter_bonds:
        r1, r2 = by_key.get(bond.res1), by_key.get(bond.res2)
        p1, p2 = xyz_of(r1, bond.atom1), xyz_of(r2, bond.atom2)
        if p1 is None or p2 is None:
            stat["endpoint not modelled in the deposition"] += 1
            continue
        e1 = r1.atoms[bond.atom1].element.upper()
        e2 = r2.atoms[bond.atom2].element.upper()
        if e1 in _HYDROGEN or e2 in _HYDROGEN:
            stat["hydrogen endpoint"] += 1
            continue

        amide = ((e1, e2) in (("C", "N"), ("N", "C"))
                 and (_is_carbonyl(r1, bond.atom1, ccd, xyz_of) if e1 == "C"
                      else _is_carbonyl(r2, bond.atom2, ccd, xyz_of)))
        kind = bond_type(e1, e2, amide)

        q1, why1 = predicted(bond.res1, bond.atom1)
        q2, why2 = predicted(bond.res2, bond.atom2)
        pred_A = float(np.linalg.norm(q1 - q2)) if q1 is not None and q2 is not None else None
        note = "" if pred_A is not None else (why1 or why2)
        if pred_A is None:
            stat[f"not measurable in the prediction: {note}"] += 1

        rows.append(BondRow(
            peptide_chain=f"{pdb}_{chain}", pdb=pdb, category=entry.get("category", ""),
            res1=r1.label, atom1=bond.atom1, res2=r2.label, atom2=bond.atom2,
            element1=e1, element2=e2, kind=kind.label, source=bond.source or "unrecorded",
            intra_residue=(bond.res1 == bond.res2),
            gt_A=float(np.linalg.norm(p1 - p2)),
            pred_A=pred_A, pred_note=note))

    stat["bonds to another chain (not measured)"] += len(res.cross_chain_bonds)
    return rows, {"status": status, **stat}


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #

def _band(ax, bt: BondType) -> None:
    """The reference range, drawn faintly enough to read the bars through it."""
    ax.axvspan(bt.lo, bt.hi, color="#4c72b0", alpha=0.10, lw=0, zorder=0)


def _log_counts(ax) -> None:
    """Counts on a log axis, floored at 1.

    Not a stylistic choice. C–N amide outnumbers S–S 38 to 1, and on a linear axis every
    bond type but the amide is a flat line on the baseline -- the multi-peak structure this
    figure exists to show is invisible. A log axis puts a peak of 120 and a peak of 2,400
    on the same page at the cost of making neither one's height quantitative, which is the
    right trade here: the question is where the peaks are, not how tall.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.7)
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())            # no 3x10^0 clutter
    ax.grid(axis="y", alpha=0.25, lw=0.5)


def _panel_types(rows: list["BondRow"], min_n: int) -> tuple[list[str], dict[str, int]]:
    counts = Counter(r.kind for r in rows)
    kinds = [k for k, n in counts.most_common() if n >= min_n]
    return kinds, {k: n for k, n in counts.items() if k not in kinds}


def _too_few(dropped: dict[str, int], min_n: int) -> str:
    if not dropped:
        return ""
    listed = ", ".join(f"{k} ({v})" for k, v in sorted(dropped.items(), key=lambda kv: -kv[1]))
    return f"Bond types with fewer than {min_n} bonds get no panel of their own: {listed}."


def figure_ground_truth(rows: list[BondRow], out: Path, min_n: int = 15) -> None:
    """What the depositions say a non-CCD bond measures: pooled, then one type per row."""
    import matplotlib.pyplot as plt

    kinds, dropped = _panel_types(rows, min_n)
    lo = max(0.9, min(r.gt_A for r in rows) - 0.04)
    hi = min(BOND_BROKEN_A, max(r.gt_A for r in rows) + 0.04)
    bins = np.arange(lo, hi + 0.01, 0.01)

    n = len(kinds)
    heights = [2.0] + [1.05] * n
    fig, axes = plt.subplots(n + 1, 1, sharex=True, figsize=(11.5, sum(heights) + 1.6),
                             gridspec_kw={"height_ratios": heights, "hspace": 1.15})
    fig.subplots_adjust(left=0.075, right=0.99, top=1 - 0.55 / (sum(heights) + 1.6),
                        bottom=0.42 / (sum(heights) + 1.6))

    top = axes[0]
    top.hist([r.gt_A for r in rows], bins=bins, color="0.35", lw=0)
    _log_counts(top)
    top.set_ylabel("bonds")
    top.text(0, 1.20, f"{len(rows):,} inter-residue bonds — every bond in "
             f"{len({r.peptide_chain for r in rows})} benchmark peptide chains that no CCD "
             f"component defines", transform=top.transAxes, fontsize=12, va="bottom")
    top.text(0, 1.04, "all types pooled — each peak below is one kind of bond",
             transform=top.transAxes, fontsize=8.5, color="0.35", va="bottom")

    for ax, kind in zip(axes[1:], kinds):
        bt = type_for(kind)
        vals = np.array([r.gt_A for r in rows if r.kind == kind])
        _band(ax, bt)
        ax.hist(vals, bins=bins, color="#4c72b0", lw=0)
        _log_counts(ax)
        ax.set_ylabel("bonds", fontsize=9)
        inside = 100 * ((vals >= bt.lo) & (vals <= bt.hi)).mean()
        ax.set_ylim(0.7, max(vals.size and np.histogram(vals, bins=bins)[0].max(), 1) * 2.2)
        ax.text(0, 1.36, f"{kind}   n={len(vals):,}   median {np.median(vals):.3f} Å",
                transform=ax.transAxes, fontsize=10.5, va="bottom")
        ax.text(0, 1.06,
                f"{bt.note}  ·  reference band {bt.lo:.2f}–{bt.hi:.2f} Å  ·  "
                f"{inside:.0f}% of ground-truth bonds inside it",
                transform=ax.transAxes, fontsize=8.2, color="0.35", va="bottom")

    axes[-1].set_xlabel("bond distance in the ground-truth structure (Å)")
    axes[0].set_xlim(lo, hi)

    note = ("Counts are on a log axis so a 121-bond peak and a 4,654-bond peak fit on one "
            "page; heights are not comparable, positions are.\nThe faint band on each row "
            "is the distance that kind of bond takes in small-molecule crystallography. It "
            "is a check on this figure as much as on the ground truth:\n'% inside' is "
            "how often the ground truth agrees, and a low number means the band is drawn "
            "wrong or that linkage is refined loosely.")
    if dropped:
        note += "\n" + _too_few(dropped, min_n)
    fig.text(0.075, -0.015, note, ha="left", va="top", fontsize=8.5, color="0.3")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #



def report(rows: list[BondRow], model: str, skipped: Counter, chains: int) -> None:
    have = [r for r in rows if r.pred_A is not None]
    log(f"\n{'=' * 90}")
    log(f"NON-CCD BONDS ({model}): {len(rows):,} inter-residue bonds in {chains} peptide chains")
    log("=" * 90)
    log(f"  {len(have):,} of {len(rows):,} could be measured in the prediction as well "
        f"({100 * len(have) / max(len(rows), 1):.1f}%)\n")

    log(f"  {'bond type':<16}{'n':>7}{'ground truth med':>19}{'in band':>9}"
        f"{'predicted median':>19}{'in band':>9}{'> 2.5 Å':>10}")
    log("  " + "-" * 88)
    for kind, n in Counter(r.kind for r in rows).most_common():
        sub = [r for r in have if r.kind == kind]
        bt = type_for(kind)
        gt = np.array([r.gt_A for r in rows if r.kind == kind])
        if not sub:
            log(f"  {kind:<16}{n:>7}{np.median(gt):>18.3f}Å"
                f"{100 * ((gt >= bt.lo) & (gt <= bt.hi)).mean():>8.0f}%{'—':>19}")
            continue
        pr = np.array([r.pred_A for r in sub])
        log(f"  {kind:<16}{n:>7}{np.median(gt):>18.3f}Å"
            f"{100 * ((gt >= bt.lo) & (gt <= bt.hi)).mean():>8.0f}%"
            f"{np.median(pr):>18.3f}Å"
            f"{100 * ((pr >= bt.lo) & (pr <= bt.hi)).mean():>8.0f}%"
            f"{int((pr > BOND_BROKEN_A).sum()):>10}")
    log("  " + "-" * 88)
    log("  'in band' is the fraction inside that type's reference distance range. The "
        "ground-truth\n  column is the control: a low number there means the band is wrong, "
        "not the structure.")

    log(f"\n  {'-' * 88}")
    log("  THE SAME BONDS, SPLIT BY WHO ASKED FOR THEM")
    log(f"  {'-' * 88}")
    log("  A backbone bond is one the model makes itself out of the chain it was handed. A")
    log("  declared bond is one the config had to name atom by atom, because no entity layout")
    log("  implies it. The model is answering two different questions and can be good at one.")
    log(f"\n  {'bond type':<16}{'kind':<11}{'n':>7}{'grnd truth':>12}{'predicted':>12}"
        f"{'in band':>9}{'under 1.25 Å':>14}{'> 2.5 Å':>9}")
    log("  " + "-" * 88)
    for kind, _ in Counter(r.kind for r in rows).most_common():
        bt = type_for(kind)
        for name, want in (("backbone", True), ("declared", False)):
            g = [r for r in have if r.kind == kind and (r.source == "backbone") is want]
            if not g:
                continue
            gt = np.array([r.gt_A for r in g])
            pr = np.array([r.pred_A for r in g])
            log(f"  {kind:<16}{name:<11}{len(g):>7}{np.median(gt):>11.3f}Å"
                f"{np.median(pr):>11.3f}Å"
                f"{100 * ((pr >= bt.lo) & (pr <= bt.hi)).mean():>8.0f}%"
                f"{int((pr < 1.25).sum()):>9} ({100 * (pr < 1.25).mean():>3.0f}%)"
                f"{int((pr > BOND_BROKEN_A).sum()):>9}")
    log("  " + "-" * 88)
    log("  'under 1.25 Å' is a bond the model collapsed: no heavy-atom pair in a peptide is")
    log("  that close, so these are not short bonds but wrong ones.")

    loose = _loose_depositions(rows)
    if loose:
        log(f"\n  {'-' * 88}")
        log("  DEPOSITIONS WHOSE OWN BONDS ARE OUT OF RANGE")
        log(f"  {'-' * 88}")
        log(f"  {len(loose)} peptide chain(s) have more than half of their own ground-truth "
            f"bonds outside the\n  reference band, which is the ground truth being loose "
            f"and not the model being wrong.\n  Judge these chains against their own "
            f"ground-truth distance, not against the band:")
        for chain, n, out, med in loose[:30]:
            log(f"    {chain:<11} {out:>3}/{n:<3} outside, median {med:.3f} Å")
        if len(loose) > 30:
            log(f"    ... and {len(loose) - 30} more (the TSV has every bond)")

    by_source = Counter(r.source for r in rows)
    log("\n  where the deposition records the bond: "
        + ", ".join(f"{v:,}× {k}" for k, v in by_source.most_common()))
    intra = sum(1 for r in rows if r.intra_residue)
    if intra:
        log(f"  {intra} of these join two atoms of the same residue (a staple the CCD "
            f"component does not carry)")
    for why, n in skipped.most_common():
        log(f"  skipped {n:5,}  {why}")


def _loose_depositions(rows: list[BondRow], min_bonds: int = 5) -> list[tuple]:
    """Chains whose *deposited* bonds mostly miss their own reference band.

    Nineteen benchmark chains carry every backbone amide at 1.44--1.52 A, a whole chain's
    worth of peptide bonds refined 0.15 A long. That is a property of the entry, not of any
    prediction, and it has to be named: a model scored against the band loses points on
    these chains for agreeing with chemistry instead of with the deposition.
    """
    by_chain: dict[str, list[BondRow]] = defaultdict(list)
    for r in rows:
        by_chain[r.peptide_chain].append(r)
    out = []
    for chain, sub in by_chain.items():
        if len(sub) < min_bonds:
            continue
        bad = [r for r in sub
               if not (type_for(r.kind).lo <= r.gt_A <= type_for(r.kind).hi)]
        if len(bad) > len(sub) / 2:
            out.append((chain, len(sub), len(bad),
                        float(np.median([r.gt_A for r in sub]))))
    return sorted(out, key=lambda t: -t[2] / t[1])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Protenix", choices=sorted(ADAPTERS))
    ap.add_argument("--cifs", type=Path, required=True,
                    help="directory of deposited mmCIFs, named <PDB>.cif")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--configs", type=Path, required=True)
    ap.add_argument("--components", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--encoding", default=None,
                    help="config variant to read (default: the model's first)")
    ap.add_argument("--outdir", type=Path, default=Path("bond_geometry"))
    ap.add_argument("--only", nargs="+", default=None,
                    help="limit to these PDB ids or PDB_chainID stems")
    ap.add_argument("--min-n", type=int, default=15,
                    help="a bond type needs this many bonds to get its own panel")
    args = ap.parse_args()

    for label, path in (("--cifs", args.cifs), ("--manifest", args.manifest),
                        ("--configs", args.configs), ("--components", args.components),
                        ("--predictions", args.predictions)):
        if not path.exists():
            sys.exit(f"{label}: {path} does not exist")

    adapter = ADAPTERS[args.model]
    encoding = args.encoding or adapter.ENCODINGS[0]
    log(f"indexing CCD from {args.components}")
    ccd = CCDLibrary(str(args.components))
    entries = json.loads(args.manifest.read_text())

    rows: list[BondRow] = []
    skipped: Counter = Counter()
    chains = 0
    for entry in entries:
        pdb, chain = entry["pdb"], entry["chain"]
        if args.only and not any(o.upper() in (pdb.upper(), f"{pdb}_{chain}".upper())
                                 for o in args.only):
            continue
        # The benchmark is defined once, in pretzel_set, and this stage has to use that
        # definition rather than "whatever --configs happens to hold". Pointed at an older
        # config tree it otherwise re-admits chains the exclusion policy removed -- the v8
        # tree still carries configs for 7Y99-B, 7YA5-B and 9L6B-C -- and those rows then
        # reach the notebook's spine as chains with bonds and no molecule.
        drop = manifest_drop_reason(entry)
        if drop:
            skipped[f"not in the benchmark set: {drop}"] += 1
            continue
        try:
            got, stat = collect_chain(pdb, chain, entry, adapter, encoding, args.cifs,
                                      args.configs, ccd, args.predictions)
        except Exception as exc:                                    # noqa: BLE001
            skipped[f"{type(exc).__name__}: {exc}"[:90]] += 1
            continue
        status = stat.pop("status", "ok")
        if status != "ok" and not got:
            skipped[status] += 1
            continue
        if status != "ok":
            skipped[status] += 1
        chains += 1
        rows.extend(got)
        for why, n in stat.items():
            if n:
                skipped[why] += n
        if chains % 50 == 0:
            log(f"  {chains} peptide chains read, {len(rows):,} bonds")

    if not rows:
        sys.exit("no bonds collected")

    args.outdir.mkdir(parents=True, exist_ok=True)
    tsv = args.outdir / "bond_geometry.tsv"
    with tsv.open("w") as fh:
        fh.write("peptide_chain\tpdb\tcategory\tres1\tatom1\tres2\tatom2\telement1\t"
                 "element2\tbond_type\tsource\tintra_residue\tgt_A\tpred_A\tpred_note\n")
        for r in rows:
            fh.write(f"{r.peptide_chain}\t{r.pdb}\t{r.category}\t{r.res1}\t{r.atom1}\t"
                     f"{r.res2}\t{r.atom2}\t{r.element1}\t{r.element2}\t{r.kind}\t"
                     f"{r.source}\t{int(r.intra_residue)}\t{r.gt_A:.3f}\t"
                     f"{'' if r.pred_A is None else f'{r.pred_A:.3f}'}\t{r.pred_note}\n")

    report(rows, args.model, skipped, chains)
    figure_ground_truth(rows, args.outdir / "bond_distances_ground_truth.png",
                        min_n=args.min_n)
    log(f"\n-> {tsv}")
    log(f"-> {args.outdir / 'bond_distances_ground_truth.png'}")
    log("\nThe prediction figure is drawn by modules/figures/plot_bond_forest.py,"
        "\nwhich takes one of these tables per model and puts every model on one forest "
        "plot.")


if __name__ == "__main__":
    main()
