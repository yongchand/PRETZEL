#!/usr/bin/env python3
"""
plot_pocket_chemistry.py -- what the benchmark's pockets are made of, as distributions.

    python3 plot_pocket_chemistry.py --pockets /path/pocket_characterization

Reads ``pocket_chemistry.tsv`` and ``pocket_classes.tsv``; writes four figures to
``<pockets>/figs``. These are distributions, not embeddings: each panel answers one question
about the pocket set directly, with no dimensionality reduction in between. Deliberately the
same shape as ``analysis/dataset_profile.py`` -- same histogram helper, same
median line, same "n=" in the title -- so the pocket-side and peptide-side profiles of the
same benchmark can be read against each other.

``pocket_profile_composition.png``
    The eight residue-class fractions, as a partition of each pocket. What the interface is
    chemically made of.
``pocket_profile_shape.png``
    Size, topology and buried surface area: how big the pocket is, how many disjoint pieces
    of chain it comes in, and how much surface the peptide actually buries.
``pocket_profile_charge_and_modification.png``
    Net charge per residue, and how non-canonical the interface is.
``pocket_profile_protein_class.png``
    Which proteins these pockets belong to, by GO molecular-function class and by Pfam
    family.

Why size appears here but not in the descriptor table
-----------------------------------------------------
``pocket_chemistry.py`` holds ``n_pocket_ca`` out of its feature set on purpose: every
feature there is a fraction or a ratio so that pocket size cancels, which is the discipline
that fixed the peptide-side embedding after size turned out to explain R^2 = 0.81 of it.

That argument is about *embeddings*, not about *description*. A histogram of pocket size is
not at risk of being secretly an axis of something else -- it is the thing itself, and a
reader profiling this benchmark plainly wants it. So the raw counts are plotted here and
still excluded from anything that gets embedded. The two panels next to it, buried surface
area per residue and the buried fraction, are the size-free versions of the same question,
and putting all three in one figure is the point: absolute area scales with pocket size and
the ratios do not.

deps: numpy, matplotlib, seaborn
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from modules.pretzel_log import log  # noqa: E402
from analysis.pockets.pocket_chemistry import RESIDUE_CLASSES  # noqa: E402

#: Residue classes in the order the composition figure draws them: the two hydrophobic
#: classes first, then the two charged, then polar, then the three special cases. Not
#: alphabetical -- a reader comparing pockets wants like next to like.
CLASS_ORDER = ("aliphatic", "aromatic", "positive", "negative",
               "polar", "cysteine", "glycine", "proline")

assert set(CLASS_ORDER) == set(RESIDUE_CLASSES), (
    "CLASS_ORDER must name exactly the classes pocket_chemistry.py defines"
)

#: A one-line gloss per class, so the panel says what it contains instead of assuming the
#: reader holds the three-letter codes in their head.
CLASS_MEMBERS = {name: "/".join(c[0] + c[1:].lower() for c in codes)
                 for name, codes in RESIDUE_CLASSES.items()}


def read_tsv(path: Path) -> List[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _f(row: dict, key: str) -> Optional[float]:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def column(rows: Sequence[dict], key: str) -> np.ndarray:
    """One numeric column, silently dropping rows where it is blank or unparseable."""
    vals = [_f(r, key) for r in rows]
    return np.array([v for v in vals if v is not None], dtype=float)


def _hist(ax, values: Sequence[float], bins, xlabel: str,
          reference: Optional[Tuple[float, str]] = None,
          colour: str = "tab:blue", ylabel: str = "pockets") -> None:
    """One histogram with its median marked, and an optional reference line.

    Transcribed from ``analysis/dataset_profile.py::_hist`` so the two
    profiles of this benchmark look like one document rather than two. The one addition is
    ``colour``, used by the composition figure to keep a class the same colour across its
    eight panels.
    """
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(xlabel)
        return
    ax.hist(values, bins=bins, color=colour, alpha=0.8, edgecolor="white", linewidth=0.4)
    median = float(np.median(values))
    ax.axvline(median, color="black", linewidth=1.2, label=f"median {median:.3g}")
    if reference is not None:
        cut, text = reference
        ax.axvline(cut, color="tab:red", linestyle="--", linewidth=1.2, label=text)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=False)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {path}")


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------

def draw_composition(fig_dir: Path, rows: List[dict]) -> None:
    """The eight residue-class fractions, one panel each.

    A shared x range of 0 to the largest fraction any class reaches would waste most of
    every panel -- cysteine never passes 0.16 while aliphatic reaches 0.62 -- so each panel
    is scaled to its own class and the axis is labelled with the range. What is shared is
    the bin *width*, so bar heights remain comparable between panels.
    """
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.0))
    palette = plt.get_cmap("tab10")
    for i, (name, ax) in enumerate(zip(CLASS_ORDER, axes.ravel())):
        v = column(rows, f"frac_{name}")
        top = max(0.05, float(np.ceil(v.max() * 20) / 20)) if v.size else 0.05
        _hist(ax, v, bins=np.arange(0, top + 0.025, 0.025),
              xlabel=f"fraction of pocket residues", colour=palette(i))
        ax.set_title(f"{name}  ({CLASS_MEMBERS[name]})", fontsize=10)
    fig.suptitle(
        f"What the pockets are made of (n={len(rows)}) — the eight classes partition "
        "each pocket, so a pocket's eight values sum to 1",
        fontsize=13)
    _save(fig, fig_dir / "pocket_profile_composition.png")


def draw_shape(fig_dir: Path, rows: List[dict]) -> None:
    """Size, topology and interface area -- the three things "how big is this pocket" means.

    Absolute size and absolute buried area scale together; the two ratio panels are the
    versions that do not. Putting them in one figure is the point, because a reader who
    takes only the first panel away has learned the least useful of the five.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4))

    size = column(rows, "n_pocket_ca")
    _hist(axes[0, 0], size, bins=np.arange(0, size.max() + 8, 6),
          xlabel="pocket residues (CA within 10 Å)")
    axes[0, 0].set_title("how big", fontsize=10)

    seg = column(rows, "n_pocket_segments")
    _hist(axes[0, 1], seg, bins=np.arange(-0.5, seg.max() + 1.5, 1.0),
          xlabel="contiguous segments along the chain",
          reference=(1.0, f"one unbroken piece ({int((seg == 1).sum())} pockets)"))
    axes[0, 1].set_title("how fragmented", fontsize=10)

    longest = column(rows, "longest_segment_frac")
    _hist(axes[0, 2], longest, bins=np.arange(0, 1.05, 0.05),
          xlabel="longest segment / pocket size")
    axes[0, 2].set_title("how much of it is one piece", fontsize=10)

    bsa = column(rows, "bsa_A2")
    _hist(axes[1, 0], bsa, bins=30, xlabel="buried surface area (Å²)")
    axes[1, 0].set_title("how much surface the peptide buries", fontsize=10)

    per_res = column(rows, "bsa_per_pocket_residue")
    _hist(axes[1, 1], per_res, bins=30,
          xlabel="buried area per pocket residue (Å²)")
    axes[1, 1].set_title("the same, with size divided out", fontsize=10)

    frac = column(rows, "frac_pocket_surface_buried")
    _hist(axes[1, 2], frac, bins=np.arange(0, 0.45, 0.02),
          xlabel="buried / total pocket surface")
    axes[1, 2].set_title("how deeply the peptide sits", fontsize=10)

    fig.suptitle(
        f"Pocket size, shape and interface (n={len(rows)}) — top row is the crop, "
        "bottom row is what the peptide does to it",
        fontsize=13)
    _save(fig, fig_dir / "pocket_profile_shape.png")


def draw_charge_and_modification(fig_dir: Path, rows: List[dict]) -> None:
    """Net charge, and how non-canonical the interface is.

    The modification panels are near-empty and that is the result, so they are drawn rather
    than dropped: the pockets are ordinary protein even though the peptides binding them are
    not. A reader who has just seen the peptide-side profile -- where most peptides carry a
    non-standard monomer -- would otherwise assume the same of the protein side.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    charge = column(rows, "net_charge_per_residue")
    _hist(axes[0], charge, bins=np.arange(-0.25, 0.27, 0.02),
          xlabel="(positive − negative) / residues",
          reference=(0.0, "neutral"))
    axes[0].set_title("net charge per pocket residue", fontsize=10)

    nonstd = column(rows, "frac_nonstandard")
    n_any = int((nonstd > 0).sum())
    _hist(axes[1], nonstd, bins=np.arange(0, max(0.05, nonstd.max() + 0.005), 0.0025),
          xlabel="fraction of residues not one of the 20", colour="tab:orange")
    axes[1].set_yscale("log")
    axes[1].set_title(
        f"modified residues: {n_any} of {len(rows)} pockets have any", fontsize=10)

    unc = column(rows, "frac_unclassified")
    n_unc = int((unc > 0).sum())
    _hist(axes[2], unc, bins=np.arange(0, max(0.05, unc.max() + 0.005), 0.0025),
          xlabel="fraction with no CCD parent either", colour="tab:red")
    axes[2].set_yscale("log")
    axes[2].set_title(
        f"chemistry genuinely unknown: {n_unc} of {len(rows)} pockets", fontsize=10)

    fig.suptitle(
        f"Charge and modification (n={len(rows)}) — the pockets are canonical protein "
        "even where the peptides are not; note the log y axis on the right two",
        fontsize=13)
    _save(fig, fig_dir / "pocket_profile_charge_and_modification.png")


def draw_protein_class(fig_dir: Path, rows: List[dict], classes: Dict[str, dict],
                       top: int = 20) -> None:
    """Which proteins the pockets belong to: functional class, and Pfam family.

    Two panels rather than one because they fail differently. The functional class is a
    closed vocabulary that covers everything, so its bar chart is complete and every system
    is somewhere on it. Pfam is finer and better correlated with the structural metric, but
    it is open-ended and 42 systems carry none, so its panel is a *top-N* and says how much
    it leaves out.
    """
    if not classes:
        log("  no pocket_classes.tsv; skipping the protein-class figure")
        return

    fam_counts = Counter()
    fun_counts = Counter()
    for r in rows:
        rec = classes.get(r["sid"])
        if rec is None:
            fun_counts["unannotated"] += 1
            fam_counts["(no Pfam)"] += 1
            continue
        fun_counts[rec.get("function_class") or "unannotated"] += 1
        fam_counts[rec.get("pfam_name") or "(no Pfam)"] += 1

    fig, axes = plt.subplots(
        1, 2, figsize=(16.5, max(5.4, 0.30 * min(top, len(fam_counts)) + 2.2)))

    # ---- functional class: complete, so ordinary descending order ----
    items = sorted(fun_counts.items(),
                   key=lambda kv: (kv[0] in ("other", "unannotated"), -kv[1], kv[0]))
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colours = ["0.6" if n in ("other", "unannotated") else "tab:blue" for n in names]
    axes[0].barh(range(len(names)), vals, color=colours, alpha=0.85)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlabel("pockets")
    for i, v in enumerate(vals):
        axes[0].text(v + 0.4, i, str(v), va="center", fontsize=7.5)
    axes[0].set_title(
        f"GO molecular-function class — {len(fun_counts)} classes, all "
        f"{len(rows)} pockets placed\n(grey: annotated but unmatched, or not annotated)",
        fontsize=10)

    # ---- Pfam: open-ended, so top-N with the remainder stated ----
    common = fam_counts.most_common(top)
    shown = sum(v for _, v in common if _ != "(no Pfam)")
    n_none = fam_counts.get("(no Pfam)", 0)
    tail = len(rows) - shown - n_none
    fnames = [k if len(k) <= 46 else k[:43] + "…" for k, _ in common][::-1]
    fvals = [v for _, v in common][::-1]
    fcolours = ["0.6" if n.startswith("(no Pfam") else "tab:green" for n in fnames]
    axes[1].barh(range(len(fnames)), fvals, color=fcolours, alpha=0.85)
    axes[1].set_yticks(range(len(fnames)))
    axes[1].set_yticklabels(fnames, fontsize=8)
    axes[1].set_xlabel("pockets")
    for i, v in enumerate(fvals):
        axes[1].text(v + 0.2, i, str(v), va="center", fontsize=7.5)
    axes[1].set_title(
        f"Pfam family — {len([k for k in fam_counts if k != '(no Pfam)'])} distinct, "
        f"top {len(common)} shown\n{tail} pocket(s) in smaller families, "
        f"{n_none} with no Pfam annotation",
        fontsize=10)

    fig.suptitle(
        f"What proteins these pockets belong to (n={len(rows)})", fontsize=13)
    _save(fig, fig_dir / "pocket_profile_protein_class.png")


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pockets", required=True, type=Path,
                    help="directory holding pocket_chemistry.tsv and pocket_classes.tsv")
    ap.add_argument("--out", type=Path, default=None,
                    help="figure directory (default: <pockets>/figs)")
    ap.add_argument("--top-pfam", type=int, default=20,
                    help="how many Pfam families to name before the tail is summarised")
    args = ap.parse_args(argv)
    fig_dir = args.out or (args.pockets / "figs")

    chem_path = args.pockets / "pocket_chemistry.tsv"
    if not chem_path.exists():
        raise SystemExit(f"no {chem_path}; run pocket_chemistry.py first")
    rows = read_tsv(chem_path)
    log(f"{len(rows)} pockets from {chem_path}")

    cls_path = args.pockets / "pocket_classes.tsv"
    classes: Dict[str, dict] = {}
    if cls_path.exists():
        classes = {r["sid"]: r for r in read_tsv(cls_path)}
        log(f"  merged {len(classes)} rows of {cls_path.name}")
    else:
        log(f"  no {cls_path.name}; run fetch_pocket_classes.py for the class figure")

    draw_composition(fig_dir, rows)
    draw_shape(fig_dir, rows)
    draw_charge_and_modification(fig_dir, rows)
    draw_protein_class(fig_dir, rows, classes, top=args.top_pfam)

    # ---- the same numbers as text, so a caption can quote them without reading a figure --
    log("")
    log(f"{'feature':32s} {'median':>9s} {'p10':>9s} {'p90':>9s}")
    for key in [f"frac_{c}" for c in CLASS_ORDER] + [
            "net_charge_per_residue", "frac_nonstandard", "n_pocket_ca",
            "n_pocket_segments", "longest_segment_frac", "bsa_A2",
            "bsa_per_pocket_residue", "frac_pocket_surface_buried"]:
        v = column(rows, key)
        if v.size:
            log(f"{key:32s} {np.median(v):9.3f} {np.percentile(v, 10):9.3f} "
                f"{np.percentile(v, 90):9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
