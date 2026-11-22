#!/usr/bin/env python3
"""
plot_pocket_tsne.py -- step 3: the benchmark's pocket space, as one figure.

    python3 plot_pocket_tsne.py --pockets /path/pocket_characterization --out figs

One figure, ``fig1_pocket_residue_coverage.png``, built on ``pocket_qcov``: the fraction of
a query pocket's residues that align to pocket residues of the target, from a foldseek
structural alignment of the whole receptor chains.

Why only this one, and why it is not called SuCOS
-------------------------------------------------
This script used to draw five. The other four measured pocket **and** peptide, and the
analysis is pocket-only now -- see :data:`RETIRED_FIGURES` for each one and the reason.

The naming needs saying plainly, because the old name was actively misleading. Runs N'
Poses' published "SuCOS-pocket similarity" is a *product of two halves*,
``sucos_shape x pocket_qcov``. ``sucos_shape`` is a shape-and-pharmacophore overlap between
the two **peptides**; it contains no pocket information at all. ``pocket_qcov`` is the
pocket half. So with the peptide dropped, SuCOS drops out entirely and what is left --
this figure -- is a foldseek computation, not a SuCOS one. Calling it "SuCOS-pocket, pocket
only" credited a peptide-shape term that was never in the number.

That is not an argument against the metric. It is the one of the three reproduced methods
whose use of foldseek is sound: the alignment is over whole, continuous receptor chains and
the pocket only restricts which aligned pairs are *counted*, so the fragmentation that
breaks the pocket-as-a-chain methods cannot reach it.

The panels
----------
    top left      the embedding, coloured by the pocket's protein class
    top right     the same embedding, same framing, coloured by pocket size
    bottom left   every pair by what its number means, then the non-zero distribution
    bottom right  how many systems each system is similar to, at three thresholds

**Top left is coloured by protein class, not by cyclization chemistry.** Cyclization is a
property of the peptide and this is a map of pockets, and the difference is large: pairs at
``pocket_qcov`` >= 0.5 share a protein class 76.8% of the time against a 7.6% background,
a tenfold enrichment, where cyclization manages 57.4% against 38.3% -- barely 1.5-fold.
Against the pocket clusters the adjusted mutual information is 0.384 for protein class and
0.108 for cyclization. See :func:`class_groups` for the full comparison, including why
Pfam is not used for the colour despite scoring higher still. The class comes from
``pocket_classes.tsv`` (:mod:`fetch_pocket_classes`), reduced to the commonest
:data:`MAX_CLASSES`; cyclization remains the fallback when that file is absent, and the
panel title says which is in use.

**The two embeddings are the same map twice**, at the same size, framing and aspect, so a
reader can overlay them by eye. The size panel is not decoration: it is the check that the
grouping is not a size axis, and it reports the number outright. Regressing
log10(pocket size) on the two coordinates gives R^2 ~ 0.06 here. The comparison worth
knowing is that the same statistic on the peptide-side count-fingerprint t-SNE was 0.81 --
four fifths of that picture was molecular size, which is why
the peptide-side descriptor work replaced it. This map does not have that
problem, and the panel is how a reader confirms it rather than taking it on trust.

**Bottom left decomposes the zeros, which is the single most important thing about this
metric.** A ``pocket_qcov`` of 0 conflates two unrelated statements: foldseek found no
alignment between the receptor chains at all, or it aligned them and their pockets share no
residue. On the 295-system run those were 78.4% and 9.8% of ordered cross-pairs against
11.8% with non-zero coverage -- so nearly all of the matrix is the first kind, which says
nothing about binding sites, while the second kind ("same fold, different site") is a real
finding buried inside the same number. The mask that separates them is the
``chains_aligned`` matrix from :mod:`similarity`; without it that panel says so rather than
guessing.

How the geometry is built
-------------------------
t-SNE on ``D = 1 - S``, with ``metric="precomputed"``. The distance is the metric's own
similarity and nothing else, so the picture and any number quoted next to it cannot
disagree. ``pocket_qcov`` is directional -- it divides by the query pocket's size --  and
:mod:`similarity` folds each pair to one number before this script sees it. That folding is
by ``max`` and it is nearly harmless here: the median directional disagreement is 0.012,
and of the pairs reaching 0.7 in one direction only 8% fall below 0.5 in the other.

What a sparse matrix does to the picture
----------------------------------------
This is a hit-based metric: a pair the search did not report is a genuine zero, not a
missing value. So ``D`` is mostly exactly 1, and t-SNE's only information is the minority of
pairs that do match. That is the honest geometry of the metric, but it has to be read with
the sparsity in view, which is what the bottom row is for. Perplexity adapts to the median
number of non-zero neighbours the metric actually supplies (see :func:`choose_perplexity`),
and when even that floor exceeds what the data supports the caption says so outright.

The view is framed on the bulk of the embedding at equal aspect. Without that, one system
with no non-zero neighbour at all -- 9B0Z-E in the pocket-coverage map, 100 units out
where every other point sat within 16 -- sets the scale and flattens the rest into a band
that reads as a failed embedding. Anything left outside the frame is named in the panel
instead.

``init="random"`` is not a choice: sklearn cannot run PCA initialisation on a precomputed
distance matrix. The seed is fixed, and the embedding is written out as a TSV beside the
figure so the same layout can be recoloured without recomputing it.

Colours are matplotlib/seaborn defaults throughout.

deps: numpy, matplotlib, seaborn, scikit-learn
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from modules.pretzel_log import log  # noqa: E402
from analysis.pockets.pocketlib import load_matrix  # noqa: E402

#: (npz file, matrix name, figure stem, panel title, what the number is)
#:
#: Titles name the *metric*, not the paper it came from: a reader looking at these five
#: needs to know what was measured, and "CPSea" does not say "foldseek multimer TM-score".
#: The provenance still travels with each figure -- it is on the caption line below the
#: panels -- and the full derivation is in similarity.py and the README.
FIGURES = [
    ("sim_runsnposes.npz", "pocket_qcov", "fig1_pocket_residue_coverage",
     "Pocket residue coverage",
     "aligned pocket-to-pocket residue pairs / query pocket size (PLINDER pocket_qcov, "
     "computed from a foldseek whole-chain alignment of the receptors)"),
]

#: The four figures this script used to draw, and why they are gone.
#:
#: They were ``fig2_sucos_pocket_pocket_peptide`` (sucos_shape x pocket_qcov),
#: ``fig3``/``fig4`` (foldseek multimer TM over the pocket alone and the pocket+peptide
#: complex) and ``fig5`` (foldseek interface TM). Two separate reasons:
#:
#: * **The analysis is pocket-only now.** fig2, fig4 and fig5 all measure pocket *and*
#:   peptide. In particular the SuCOS half of fig2 is a shape-and-pharmacophore overlap of
#:   the two *peptides* and carries no pocket information whatever, so with the peptide
#:   dropped there is no SuCOS left to plot -- which is also why the surviving figure is no
#:   longer named after it. What "SuCOS-pocket" contributed to the pocket question was
#:   always its other half, ``pocket_qcov``.
#: * **fig3 was measurably unsound.** It fed the pocket to foldseek as though it were a
#:   chain, and a PXMeter pocket is a median six disjoint segments. On 1078 pairs whose
#:   receptors are the same fold and whose pockets are demonstrably the same site, that
#:   scored <= 0.7 on 29%, <= 0.5 on 15%, and reported no hit at all on 3.6%. The surviving
#:   figure does not have that failure mode: its alignment is over whole continuous
#:   receptor chains and the pocket only restricts which aligned pairs get counted, so
#:   fragmentation cannot reach it.
#:
#: ``similarity.py`` still computes all of them -- the matrices are cheap and the
#: comparison is in the README -- so restoring a figure is a matter of adding its tuple
#: back to :data:`FIGURES`.
RETIRED_FIGURES = (
    "fig2_sucos_pocket_pocket_peptide",
    "fig3_foldseek_multimer_pocket_only",
    "fig4_foldseek_multimer_pocket_peptide",
    "fig5_foldseek_interface_pocket_peptide",
)

#: How many protein classes get their own colour before the tail is lumped into "other".
#: The set has 22 distinct functional classes and 89 distinct Pfam families; neither is a
#: legend, so the figure shows the commonest classes by name and says how many systems the
#: remainder covers rather than drawing 22 indistinguishable colours.
MAX_CLASSES = 10

THRESHOLDS = (0.3, 0.5, 0.7)


def read_labels(path: Path, *extra: Path) -> Dict[str, dict]:
    """``pockets.tsv`` plus any further per-system table, merged on ``sid``.

    ``pocket_classes.tsv`` is the one that matters: it supplies ``function_class``, which
    is what the embedding is coloured by. A missing file is not an error -- the figure
    falls back to cyclization chemistry and says so -- because that table needs network
    access to build and this script has to run without it.
    """
    with open(path, newline="") as fh:
        labels = {r["sid"]: dict(r) for r in csv.DictReader(fh, delimiter="\t")}
    for other in extra:
        if not other.exists():
            log(f"  no {other.name}; the figure will fall back to cyclization chemistry")
            continue
        with open(other, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["sid"] in labels:
                    labels[r["sid"]].update(
                        {k: v for k, v in r.items() if k != "sid"})
        log(f"  merged {other.name}")
    return labels


def size_confounding_r2(xy: np.ndarray, size: np.ndarray) -> Optional[float]:
    """Fraction of log10(pocket size) variance recoverable from the two map coordinates.

    The diagnostic that retired the peptide-side fingerprint t-SNE, applied to this map so
    the caption can state it instead of leaving a reader to wonder. There it was 0.81 --
    four fifths of the picture was molecular size -- and the figure was rebuilt on
    size-free descriptors. Here it is around 0.06, so the grouping is not size, and the
    pocket-size panel is what demonstrates that rather than merely decorating it.
    """
    good = np.isfinite(size) & (size > 0)
    if good.sum() < 10:
        return None
    from sklearn.linear_model import LinearRegression
    y = np.log10(size[good])
    return float(LinearRegression().fit(xy[good], y).score(xy[good], y))


def class_groups(
    sids: Sequence[str],
    labels: Dict[str, dict],
) -> Tuple[List[str], str, str]:
    """The colour label per system, the legend title, and which column it came from.

    Prefers ``function_class`` from ``pocket_classes.tsv``. Cyclization chemistry is the
    fallback, and it is only a fallback: it is a property of the *peptide*, and on a map of
    *pockets* it has little reason to group. Measured over the 295 systems that have both
    labels:

    | label | share a label at qcov >= 0.5 | background | AMI with pocket clusters |
    |---|---|---|---|
    | cyclization chemistry | 57.4% | 38.3% | 0.108 |
    | pocket protein class | 76.8% | 7.6% | 0.384 |
    | Pfam family | -- | -- | 0.497 |

    Cyclization enriches similar pairs 1.5-fold over background; protein class enriches
    them 10-fold, and 13-fold at qcov >= 0.7 (93.5% against 7.6%). What little signal
    cyclization has is mostly near-duplicate families, where one paper contributes both
    the site and the chemistry.

    Pfam is the sharpest of the three by AMI -- unsurprising, since it is defined on
    structure and the metric is structural -- but it is not what the figure is coloured
    by: 92 distinct families over 291 systems, 38 of them with no Pfam annotation at all,
    is a table rather than a legend. It is in ``pocket_classes.tsv`` for anyone who wants
    to measure with it.
    """
    have = sum(1 for s in sids if (labels.get(s, {}).get("function_class") or "").strip())
    if have < 0.5 * len(sids):
        return ([_or_blank(labels.get(s, {}).get("cyclization", "")) for s in sids],
                "cyclization chemistry (peptide property -- see docstring)", "cyclization")

    raw = [_or_blank(labels.get(s, {}).get("function_class", ""), "unannotated")
           for s in sids]
    counts = {g: raw.count(g) for g in set(raw)}

    # "other" and "unannotated" are kept as their own entries and never merged into the
    # lumped tail, because they say different things and both are about data quality
    # rather than biology: "other" is a chain that carries GO molecular-function terms
    # none of which matched the vocabulary, "unannotated" is a chain with no GO at all. A
    # legend that shows how much of the map is each is honest; one that buries them in a
    # grey "other" is not.
    reserved = {g for g in ("other", "unannotated") if g in counts}
    real = sorted((g for g in counts if g not in reserved),
                  key=lambda g: (-counts[g], g))
    keep = set(real[:MAX_CLASSES]) | reserved
    tail = sorted(set(raw) - keep)
    out = [g if g in keep else "smaller classes" for g in raw]
    if tail:
        n_tail = sum(counts[g] for g in tail)
        log(f"  {len(tail)} class(es), {n_tail} system(s), lumped as 'smaller classes': "
            f"{', '.join(tail)}")
    return out, "pocket protein class (GO molecular function)", "function_class"


def choose_perplexity(sim: np.ndarray, requested: Optional[float]) -> Tuple[float, int]:
    """Perplexity, capped by how many genuine neighbours the data actually has.

    t-SNE asks each point for roughly ``3 * perplexity`` nearest neighbours. On a hit-based
    metric most of those can be ties at distance 1 -- pairs that simply did not match -- and
    a neighbourhood made of ties is noise the layout then tries to satisfy. So the default
    caps perplexity at a third of the median non-zero degree: for ``pocket_qcov`` (median 42
    real neighbours) that leaves it near 14, and for ``interface_qtm`` (median 2) it drops to
    the floor of 5, which is the honest statement that there is almost nothing to embed.

    Returns the perplexity and the median non-zero degree, so the caller can say in the
    figure whether the layout is supported by real neighbours or not.
    """
    n = sim.shape[0]
    degree = int(np.median((sim > 0).sum(axis=1) - 1))
    ceiling = max(5.0, (n - 1) / 3.0)
    if requested is not None:
        return min(float(requested), ceiling), degree
    return float(np.clip(degree / 3.0, 5.0, min(30.0, ceiling))), degree


def embed(sim: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    from sklearn.manifold import TSNE

    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2.0, 0.0, None)   # TSNE wants exact symmetry
    ts = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        perplexity=perplexity,
        random_state=seed,
        max_iter=2000,
    )
    return ts.fit_transform(dist)


def _or_blank(value: str, blank: str = "unspecified") -> str:
    """A label for the legend, with a placeholder when the annotation is empty.

    Named apart from ``mmcif_reading.cif_values.clean``, which it is unrelated to: that
    one maps an mmCIF null to ``None``, this one maps an empty annotation to a word a
    reader can see in a legend.
    """
    v = (value or "").strip()
    return v if v else blank


def draw(xy: np.ndarray, sim: np.ndarray, sids: Sequence[str], labels: Dict[str, dict],
         title: str, subtitle: str, metric_note: str, out_png: Path,
         aligned: Optional[np.ndarray] = None) -> None:
    """Five panels: the embedding twice, the zeros decomposed, and the two distributions.

    The two embeddings are drawn at the same size, framing and aspect on purpose -- they are
    the same map, and a reader has to be able to overlay them by eye to see whether a
    grouping is about protein class or only about pocket size.

    ``aligned`` is the ``chains_aligned`` mask from :mod:`similarity`: 1 where foldseek
    reported an alignment between the two receptor chains. It is what turns the zero bar
    into two bars, and without it that panel is omitted rather than guessed at.
    """
    off = ~np.eye(len(sids), dtype=bool)
    vals = sim[off]

    # Four rows rather than two. The class legend and the pair-decomposition bar each get
    # their own row instead of being squeezed under a panel: with a dozen classes and a
    # three-part legend, nesting them inside the plot cells collapsed the axes and printed
    # legends on top of neighbouring titles.
    # Height ratios are in rough inches, not arbitrary weights: the two embeddings are
    # drawn at equal aspect, so their row has to be about as tall as a column is wide or
    # the square panels shrink and leave a band of whitespace under them.
    fig = plt.figure(figsize=(15.0, 14.2), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, height_ratios=[6.8, 0.85, 1.35, 4.6])
    ax_main = fig.add_subplot(gs[0, 0])
    ax_size = fig.add_subplot(gs[0, 1])
    ax_legend = fig.add_subplot(gs[1, 0])          # holds ax_main's legend only
    ax_legend.axis("off")
    ax_split = fig.add_subplot(gs[2, :])           # spans both columns: it is a wide bar
    ax_hist = fig.add_subplot(gs[3, 0])
    ax_deg = fig.add_subplot(gs[3, 1])

    # A t-SNE map is a 2-D object and has to be shown as one: with free aspect a single
    # far-flung point flattens the rest into a band that reads as a failed embedding when it
    # is only a scaling artefact. The pocket-coverage map had exactly that -- one system
    # with no non-zero neighbour at all, 100 units out while every other point sat within 16
    # -- so the view is framed on the bulk at equal aspect, and anything left outside is
    # named instead of being allowed to set the scale. A point that far out is a system the
    # metric could not connect to anything, which is a result rather than noise.
    centre = np.median(xy, axis=0)
    radius = np.linalg.norm(xy - centre, axis=1)
    span = max(1.15 * float(np.percentile(radius, 97.5)), 1e-6)
    outside = [i for i in np.argsort(-radius) if radius[i] > span]

    # Systems with no non-zero similarity to anything are drawn hollow, because otherwise
    # they read as a cluster when they are the opposite of one. Every unmatched pair sits at
    # distance exactly 1, so these points are mutually equidistant and equidistant from the
    # connected core; the best a 2-D embedding can do with that is put them on a shell around
    # it. On the two sparsest metrics the resulting ring is 100% isolated systems and 0%
    # connected ones -- it is the metric's zeros made visible, not structure.
    isolated = ((sim > 0).sum(axis=1) - 1) == 0

    # ---- embedding, by what protein the pocket belongs to ---------------------------
    groups, legend_title, group_source = class_groups(sids, labels)
    _tail_last = ("smaller classes", "other", "unannotated", "unspecified")
    order = [g for g, _ in sorted(
        {g: groups.count(g) for g in set(groups)}.items(),
        key=lambda kv: (kv[0] in _tail_last, -kv[1], kv[0]))]
    palette = sns.color_palette("tab20", n_colors=max(3, len(order)))
    for colour, g in zip(palette, order):
        m = np.array([x == g for x in groups])
        filled = m & ~isolated
        hollow = m & isolated
        ax_main.scatter(xy[filled, 0], xy[filled, 1], s=34, alpha=0.85, color=colour,
                        edgecolor="white", linewidth=0.4,
                        label=f"{g} ({int(m.sum())})")
        if hollow.any():
            ax_main.scatter(xy[hollow, 0], xy[hollow, 1], s=34, facecolor="none",
                            edgecolor=colour, linewidth=1.1)
    handles, texts = ax_main.get_legend_handles_labels()
    if isolated.any():
        handles.append(plt.Line2D([], [], marker="o", linestyle="none", markersize=6,
                                  markerfacecolor="none", markeredgecolor="0.35"))
        texts.append(f"hollow: no similarity > 0 to any system ({int(isolated.sum())})")
    ax_legend.legend(handles, texts, title=legend_title, loc="upper center",
                     bbox_to_anchor=(0.5, 1.35), ncol=4, fontsize=8, title_fontsize=9,
                     frameon=False, markerscale=1.1)
    ax_main.set_title(
        (f"by pocket protein class \u2014 all {len(sids)} systems are plotted"
         if group_source == "function_class"
         else f"by cyclization chemistry, no protein classes available "
              f"\u2014 all {len(sids)} systems are plotted"), fontsize=10)

    # ---- embedding, by pocket size --------------------------------------------------
    size = np.array([float(labels.get(s, {}).get("n_pocket_ca") or np.nan) for s in sids])
    sc = ax_size.scatter(xy[~isolated, 0], xy[~isolated, 1], c=size[~isolated], s=34,
                         cmap="viridis", vmin=np.nanmin(size), vmax=np.nanmax(size),
                         edgecolor="white", linewidth=0.4)
    if isolated.any():
        ax_size.scatter(xy[isolated, 0], xy[isolated, 1], c=size[isolated], s=34,
                        cmap="viridis", vmin=np.nanmin(size), vmax=np.nanmax(size),
                        edgecolor="0.25", linewidth=1.1)
    fig.colorbar(sc, ax=ax_size, label="pocket residues (CA)", fraction=0.046)
    r2 = size_confounding_r2(xy, size)
    ax_size.set_title(
        "by pocket size"
        + (f" \u2014 size explains R\u00b2 = {r2:.2f} of this map" if r2 is not None else "")
        + "\n(dark ring: no similarity > 0 to any system)",
        fontsize=10)

    for ax in (ax_main, ax_size):
        ax.set_xlim(centre[0] - span, centre[0] + span)
        ax.set_ylim(centre[1] - span, centre[1] + span)
        # Both axes get the *same* span above, so a square box already means equal data
        # aspect. set_box_aspect is used rather than set_aspect("equal") because the
        # latter resizes the axes inside their gridspec cell to satisfy the data range,
        # which constrained_layout cannot then account for -- the panels collapsed to a
        # third of their cell and left a band of whitespace beneath them.
        ax.set_box_aspect(1)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
    if outside:
        names = ", ".join(sids[i] for i in outside[:6])
        if len(outside) > 6:
            names += f", +{len(outside) - 6} more"
        ax_main.text(0.01, 0.01, f"outside the view, no near neighbour: {names}",
                     transform=ax_main.transAxes, fontsize=7, color="0.35", va="bottom")

    # ---- what every pair actually is: the two kinds of zero, and the rest -----------
    # A pocket_qcov of 0 means one of two completely different things, and the similarity
    # matrix alone cannot tell them apart: either foldseek found no relation between the
    # two receptor chains at all, or it aligned them fine and their pockets share no
    # residue. The first says nothing about binding sites; the second says these are the
    # same fold used in two different places, which is the interesting statement. So they
    # are drawn as separate bars instead of one.
    nonzero = vals[vals > 0]
    n_all = max(1, vals.size)
    if aligned is not None:
        al = aligned[off] > 0
        n_pos = int((vals > 0).sum())
        n_aln_zero = int((al & (vals <= 0)).sum())
        n_unaligned = int((~al).sum())
        parts = [
            (n_unaligned, "no alignment between the receptor chains", "0.72"),
            (n_aln_zero, "chains aligned, pockets share no residue", "0.42"),
            (n_pos, "pocket_qcov > 0", sns.color_palette()[0]),
        ]
        left = 0.0
        for count, label, colour in parts:
            frac = 100.0 * count / n_all
            ax_split.barh(0, frac, left=left, height=0.6, color=colour,
                          edgecolor="white", linewidth=0.8,
                          label=f"{label} ({frac:.1f}%)")
            if frac > 6:
                ax_split.text(left + frac / 2, 0, f"{frac:.1f}%", ha="center",
                              va="center", fontsize=8,
                              color="white" if count == n_unaligned else "white")
            left += frac
        ax_split.set_xlim(0, 100)
        ax_split.set_yticks([])
        ax_split.set_xlabel(
            f"% of the {n_all:,} off-diagonal cells of the folded (symmetric) matrix "
            f"= {n_all // 2:,} system pairs, each counted twice", fontsize=8)
        ax_split.tick_params(labelsize=7)
        # Horizontal, below the bar, and inside the axes' own column span. An outside
        # legend here (bbox_to_anchor past the right edge of an axis that spans the whole
        # figure) makes constrained_layout reserve room for it by shrinking every column
        # in the figure -- it took the two embeddings from 6.5 to 2.3 inches wide.
        ax_split.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.45),
                        ncol=3, frameon=False)
        for side in ("top", "right", "left"):
            ax_split.spines[side].set_visible(False)
        ax_split.set_title(
            "every pair, by what its number means \u2014 folded by max, so a pair counts "
            "as > 0 if either direction is", fontsize=9)
    else:
        ax_split.axis("off")
        ax_split.text(0.5, 0.5,
                      "no chains_aligned mask in the npz, so the two kinds of zero\n"
                      "cannot be separated -- re-run similarity.py to get it",
                      ha="center", va="center", fontsize=8, color="0.4",
                      transform=ax_split.transAxes)

    # ---- similarity distribution, over the non-zero pairs only ----------------------
    if nonzero.size:
        sns.histplot(nonzero, bins=40, ax=ax_hist, color=sns.color_palette()[0])
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("pairwise similarity (off-diagonal, > 0 only)")
    ax_hist.set_ylabel("pairs")
    ax_hist.set_title(
        f"the {100 * nonzero.size / n_all:.1f}% that are > 0; "
        f"median of those {np.median(nonzero) if nonzero.size else float('nan'):.2f}",
        fontsize=10)

    # ---- neighbour counts -----------------------------------------------------------
    for colour, thr in zip(sns.color_palette(n_colors=len(THRESHOLDS)), THRESHOLDS):
        deg = (sim >= thr).sum(axis=1) - 1
        sns.ecdfplot(deg, ax=ax_deg, color=colour,
                     label=f"S >= {thr:g}  (median {np.median(deg):.0f}, "
                           f"{int((deg == 0).sum())} isolated)")
    ax_deg.set_xscale("symlog")
    ax_deg.set_xlabel("number of other systems this system is similar to")
    ax_deg.set_ylabel("fraction of systems")
    ax_deg.legend(fontsize=8, loc="lower right")
    ax_deg.set_title("how connected the set is", fontsize=10)

    # Title on top, the definition and the caveats as a caption underneath -- a reader
    # should not have to take the layout's word for what the axes mean.
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.text(0.5, -0.008, f"{metric_note}\n{subtitle}", ha="center", va="top",
             fontsize=9, color="0.25")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {out_png}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pockets", required=True, type=Path,
                    help="directory holding pockets.tsv and the sim_*.npz files")
    ap.add_argument("--out", type=Path, default=None,
                    help="figure directory (default: <pockets>/figs)")
    ap.add_argument("--perplexity", type=float, default=None,
                    help="fixed perplexity; the default adapts it per matrix to the "
                         "median number of non-zero neighbours (see choose_perplexity)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=None,
                    help="substring of a figure stem, to redraw just one")
    ap.add_argument("--classes", type=Path, default=None,
                    help="pocket_classes.tsv from fetch_pocket_classes.py, the source of "
                         "the protein class the embedding is coloured by (default: "
                         "<pockets>/pocket_classes.tsv when it exists)")
    ap.add_argument("--chemistry", type=Path, default=None,
                    help="pocket_chemistry.tsv from pocket_chemistry.py, merged so its "
                         "columns can be used as labels (default: <pockets>/...)")
    args = ap.parse_args(argv)
    out_dir = args.out or (args.pockets / "figs")

    labels = read_labels(
        args.pockets / "pockets.tsv",
        args.classes or (args.pockets / "pocket_classes.tsv"),
        args.chemistry or (args.pockets / "pocket_chemistry.tsv"),
    )
    summary: List[dict] = []

    for npz_name, matrix, stem, title, note in FIGURES:
        if args.only and args.only not in stem:
            continue
        npz = args.pockets / npz_name
        if not npz.exists():
            log(f"skipping {stem}: no {npz_name} (run similarity.py first)")
            continue
        sids, mats, meta = load_matrix(npz)
        if matrix not in mats:
            log(f"skipping {stem}: {npz_name} has no matrix {matrix!r} "
                f"(has {sorted(mats)})")
            continue
        sim = mats[matrix]
        aligned = mats.get("chains_aligned")
        if aligned is None:
            log("  no 'chains_aligned' matrix: the figure cannot separate 'no alignment' "
                "from 'aligned but different site'. Re-run similarity.py.")
        off = ~np.eye(len(sids), dtype=bool)
        vals = sim[off]
        frac = float((vals > 0).mean())
        log(f"{stem}: {len(sids)} systems, {100 * frac:.1f}% of off-diagonal pairs > 0")

        perp, degree = choose_perplexity(sim, args.perplexity)
        xy = embed(sim, perp, args.seed)
        thin = degree < 3 * perp
        size_all = np.array(
            [float(labels.get(s, {}).get("n_pocket_ca") or np.nan) for s in sids])
        r2 = size_confounding_r2(xy, size_all)
        subtitle = (
            f"{len(sids)} benchmark systems | {100 * frac:.1f}% of pairs > 0 | "
            f"median {degree} non-zero neighbours per system | "
            f"t-SNE on 1 - S, perplexity {perp:.0f}, pairs folded by "
            f"{meta.get('symmetrise', 'max')}"
        )
        if r2 is not None:
            subtitle += (
                f" | pocket size explains R\u00b2 = {r2:.2f} of the layout, so the "
                "grouping is not a size axis"
            )
        tied = float((sim[off] <= 0).mean())
        subtitle += (
            f"\nno system is excluded: every pair is a distance, and the {100 * tied:.0f}% "
            "that never matched sit at exactly 1.0. Those are mutually tied, so clusters "
            "are meaningful and the space between them is not"
        )
        if thin:
            subtitle += (
                f"\nt-SNE wants ~{3 * perp:.0f} neighbours per point and the metric "
                f"supplies {degree}"
            )
        draw(xy, sim, sids, labels, title, subtitle, note, out_dir / f"{stem}.png",
             aligned=aligned)

        emb_path = out_dir / f"{stem}_embedding.tsv"
        with open(emb_path, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["sid", "tsne1", "tsne2"])
            for s, (x, y) in zip(sids, xy):
                w.writerow([s, f"{x:.4f}", f"{y:.4f}"])
        log(f"  wrote {emb_path}")

        nz = vals[vals > 0]
        summary.append({
            "figure": stem,
            "matrix": matrix,
            "n_systems": len(sids),
            "frac_pairs_nonzero": f"{frac:.4f}",
            "median_nonzero_degree": degree,
            "perplexity": f"{perp:.1f}",
            "median_similarity_nonzero": f"{np.median(nz):.4f}" if nz.size else "",
            "p90_similarity_nonzero": f"{np.quantile(nz, 0.90):.4f}" if nz.size else "",
            # over ALL off-diagonal pairs, zeros included -- so on a metric where 99% of
            # pairs are zero this is 0, which is the point rather than a glitch
            "p99_similarity_all_pairs": f"{np.quantile(vals, 0.99):.4f}",
            "max_similarity_offdiag": f"{vals.max():.4f}" if vals.size else "",
            "size_confounding_r2": f"{r2:.4f}" if r2 is not None else "",
            "frac_pairs_chains_aligned": (
                f"{float((aligned[off] > 0).mean()):.4f}" if aligned is not None else ""),
            "frac_pairs_aligned_but_zero": (
                f"{float(((aligned[off] > 0) & (vals <= 0)).mean()):.4f}"
                if aligned is not None else ""),
            **{f"median_neighbours_at_{t:g}": f"{np.median((sim >= t).sum(axis=1) - 1):.0f}"
               for t in THRESHOLDS},
            **{f"isolated_at_{t:g}": int(((sim >= t).sum(axis=1) - 1 == 0).sum())
               for t in THRESHOLDS},
        })

    if summary:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "similarity_summary.tsv"
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0]), delimiter="\t")
            w.writeheader()
            w.writerows(summary)
        log(f"wrote {path}")
        log("")
        for row in summary:
            log(f"{row['figure']:38s} {100 * float(row['frac_pairs_nonzero']):5.1f}% pairs > 0"
                f"   median neighbours at 0.5: {row['median_neighbours_at_0.5']:>4s}"
                f"   isolated at 0.5: {row['isolated_at_0.5']:>4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
