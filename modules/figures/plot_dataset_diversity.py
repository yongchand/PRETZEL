#!/usr/bin/env python3
"""
plot_dataset_diversity.py -- the appendix figure: what is in Pretzel-Set, in one panel row
plus one strip.

Why this replaces six figures
-----------------------------
The dataset profile used to be six separate histograms: molecular weight, cLogP and
topological polar surface area for the peptides, pocket size and buried surface area for
the receptors, and an eight-panel grid of residue-class fractions. Six marginal
distributions is not six facts. Three changes turn them into one figure that says more:

1. **The two peptide axes are drawn jointly, not marginally.** Molecular weight against
   cLogP, coloured by cyclization chemistry, separates the three classes -- head-to-tail
   macrocycles are small and greasy, purely-disulfide peptides are large and polar. A pair
   of marginal histograms cannot show that, because the separation lives in the joint
   distribution. The stacked marginal histograms on the top and right edges are the two
   original figures, unchanged in shape and with the class split added.

2. **Polar surface area is dropped, with a reason.** It correlates with molecular weight
   at Pearson r = 0.97 on this set (and molecular weight with chain length at 0.98), so a
   third panel would redraw the first. Its median and quartiles are reported in the text
   instead.

3. **The eight residue classes are drawn as a composition, not as eight distributions.**
   They partition each pocket and sum to one, so they cannot move independently, and the
   old eight-panel grid -- each class on its own x range, each panel a separate histogram
   -- encodes them as if they could. One full-height stacked column per pocket puts the
   constraint on the page and makes the classes comparable at the same time.

The pocket panel is drawn the same way as the peptide panel and coloured by the same three
classes deliberately, as a control: the peptide chemistries separate, the sites they bind
do not (Kruskal-Wallis p = 0.30 on pocket size). Same encoding, opposite result, and the
reader can see both without being told.

deps: matplotlib, numpy, pandas.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from modules.figures import paper_style as ps
from modules.figures.plot_pocket_chemistry import CLASS_MEMBERS, CLASS_ORDER

#: CLASS_ORDER is "like next to like" -- the two hydrophobic classes, the two charged,
#: polar, then the three residues that are their own case. It is also the stacking order,
#: bottom to top, so the hydrophobic block the columns are sorted by sits at the base and
#: its upper boundary reads as a single rising curve.


def _class_colours(labels: Sequence[str]) -> Dict[str, str]:
    """The cyclization-class colours, assigned exactly as the novelty figure assigns them.

    Same call, same order rule (most populous first), so a class is the same colour in
    every figure in the paper. Keyed by name rather than position for the same reason.
    """
    order = sorted(set(labels), key=lambda g: -list(labels).count(g))
    colours, _ = ps.categorical(order, tail=())
    return colours, order


def _joint_panel(fig, spec, x, y, groups, colours, order, xlabel, ylabel,
                 log_x=False, x_bins=26, y_bins=26, panel_label=""):
    """One scatter with a stacked histogram on each margin.

    The margins are stacked rather than overlaid so that their outline is the total
    distribution -- the same silhouette the standalone histogram had -- while the fill
    shows which class it came from.
    """
    inner = GridSpecFromSubplotSpec(2, 2, subplot_spec=spec,
                                    width_ratios=[4.0, 1.0], height_ratios=[1.0, 4.0],
                                    wspace=0.06, hspace=0.06)
    ax = fig.add_subplot(inner[1, 0])
    ax_top = fig.add_subplot(inner[0, 0], sharex=ax)
    ax_right = fig.add_subplot(inner[1, 1], sharey=ax)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)

    if log_x:
        ax.set_xscale("log")
        xb = np.logspace(np.log10(x.min()), np.log10(x.max()), x_bins)
    else:
        xb = np.linspace(x.min(), x.max(), x_bins)
    yb = np.linspace(y.min(), y.max(), y_bins)

    # Scatter: least populous class last, so the small classes are not buried under the
    # big one. Drawing order is presentation only; the colour mapping is fixed by name.
    for g in reversed(order):
        m = groups == g
        ax.scatter(x[m], y[m], s=17, color=colours[g], alpha=0.78,
                   edgecolor="white", linewidth=0.3, zorder=3,
                   label=f"{g} (n={int(m.sum())})")

    stack_x = [x[groups == g] for g in order]
    stack_y = [y[groups == g] for g in order]
    cols = [colours[g] for g in order]
    ax_top.hist(stack_x, bins=xb, stacked=True, color=cols,
                edgecolor="white", linewidth=0.3)
    ax_right.hist(stack_y, bins=yb, stacked=True, color=cols, orientation="horizontal",
                  edgecolor="white", linewidth=0.3)

    # The set median, marked on the margin rather than ruled across the scatter. It is a
    # property of the one-dimensional distribution, so it belongs on the histogram that
    # shows that distribution; drawn full width it reads as a threshold the data is being
    # judged against, which is not what it is.
    ax_top.plot([float(np.median(x))], [-0.13], marker="v", markersize=4.5,
                color=ps.MEDIAN, clip_on=False, zorder=6,
                transform=ax_top.get_xaxis_transform())
    ax_right.plot([-0.13], [float(np.median(y))], marker="<", markersize=4.5,
                  color=ps.MEDIAN, clip_on=False, zorder=6,
                  transform=ax_right.get_yaxis_transform())

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for a in (ax_top, ax_right):
        a.set_facecolor("none")
        for side in ("top", "right", "left", "bottom"):
            a.spines[side].set_visible(False)
        a.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    if panel_label:
        ax_top.text(-0.13, 1.42, panel_label, transform=ax_top.transAxes,
                    fontsize=12, fontweight="bold", va="top", ha="left")
    return ax, ax_top, ax_right


def _composition_bars(ax, pkt: pd.DataFrame, panel_label=""):
    """Every pocket as one full-height stacked column, ordered by hydrophobic content.

    The eight fractions partition a pocket, so they are a *composition*: they are not eight
    independent quantities and should not be drawn as eight independent distributions. A
    stacked column per pocket puts the constraint on the page --- every column is exactly
    the same height because every pocket's eight values sum to one --- and the ordering
    turns 285 columns into a gradient rather than a texture, so the spread between a
    polar-dominated site and a hydrophobic one is the thing the eye picks up first.

    The reference column on the right is the **mean** composition, not the median. Medians
    of parts do not sum to one (these eight sum to 0.96), so a median column would be the
    one bar in the panel that contradicts the constraint the panel exists to show.
    """
    frac = pkt[[f"frac_{n}" for n in CLASS_ORDER]].to_numpy(float)
    hydrophobic = frac[:, CLASS_ORDER.index("aliphatic")] + frac[:, CLASS_ORDER.index("aromatic")]
    frac = frac[np.argsort(hydrophobic)]

    n = frac.shape[0]
    gap = max(6, n // 40)          # blank columns between the pockets and the reference
    ref_w = max(7, n // 32)        # the reference column, wide enough to read as a block
    x = np.arange(n, dtype=float)
    bottom = np.zeros(n)
    ref_bottom = 0.0
    means = frac.mean(axis=0)

    for i, name in enumerate(CLASS_ORDER):
        v = frac[:, i]
        colour = ps.PALETTE[i]
        ax.bar(x, v, bottom=bottom, width=1.0, color=colour, linewidth=0,
               label=f"{name}  ({CLASS_MEMBERS[name]})")
        bottom += v
        ax.bar([n + gap + ref_w / 2 - 0.5], [means[i]], bottom=[ref_bottom], width=ref_w,
               color=colour, linewidth=0)
        ref_bottom += means[i]

    ax.set_xlim(-0.5, n + gap + ref_w - 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("fraction of pocket residues")
    ax.set_xlabel(f"{n} pockets, ordered by hydrophobic (aliphatic + aromatic) content",
                  labelpad=10)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    ax.text(n + gap + ref_w / 2 - 0.5, -0.035, "mean", fontsize=8.5,
            ha="center", va="top", color="#333333")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.015, 0.5),
              fontsize=8.5, frameon=False, handlelength=1.1, handletextpad=0.5,
              labelspacing=0.55, borderaxespad=0.0)
    if panel_label:
        ax.text(-0.075, 1.12, panel_label, transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="top", ha="left")
    return ({name: float(np.median(pkt[f"frac_{name}"])) for name in CLASS_ORDER},
            {name: float(means[i]) for i, name in enumerate(CLASS_ORDER)})


def draw(fig, pep: pd.DataFrame, pkt: pd.DataFrame,
         class_column: str = "cyclization_method") -> dict:
    """Draw the whole figure into ``fig``. Returns the numbers the caption quotes."""
    colours, order = _class_colours(pep[class_column].tolist())

    # Two grids, not one: the rows have different right margins, because only the bottom
    # one carries a legend outside its axes.
    gs_top = GridSpec(1, 2, figure=fig, wspace=0.24,
                      left=0.075, right=0.972, top=0.960, bottom=0.560)
    # Narrower on the right than the top row: the composition legend sits outside the
    # axes, and eight residue-class names need the room.
    gs_bot = GridSpec(1, 1, figure=fig,
                      left=0.075, right=0.735, top=0.400, bottom=0.115)

    ax_a, *_ = _joint_panel(
        fig, gs_top[0, 0], pep["mw"], pep["logp"], pep[class_column], colours, order,
        xlabel="molecular weight (Da)", ylabel="cLogP",
        log_x=True, panel_label="a")
    ax_a.set_xticks([500, 1000, 2000, 4000])
    ax_a.set_xticklabels(["500", "1000", "2000", "4000"])
    ax_a.minorticks_off()

    _joint_panel(
        fig, gs_top[0, 1], pkt["n_pocket_ca"], pkt["bsa_A2"], pkt[class_column],
        colours, order,
        xlabel="pocket residues (CA within 10 Å)",
        ylabel="buried surface area (Å$^2$)", panel_label="b")

    ax_c = fig.add_subplot(gs_bot[0, 0])
    medians, means = _composition_bars(ax_c, pkt, panel_label="c")

    # One legend for both scatter panels, between the rows: the classes mean the same
    # thing in (a) and (b), and that is the comparison the figure is making.
    handles = [Line2D([], [], marker="o", linestyle="", color=colours[g],
                      markersize=6.5, markeredgecolor="white", markeredgewidth=0.4,
                      label=f"{g}  (n={int((pep[class_column] == g).sum())})")
               for g in order]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.472), ncol=3,
               fontsize=9.5, handletextpad=0.35, columnspacing=2.0, frameon=False)

    return {
        "n_peptides": int(len(pep)),
        "n_pockets": int(len(pkt)),
        "median_mw": float(pep["mw"].median()),
        "median_logp": float(pep["logp"].median()),
        "median_tpsa": float(pep["tpsa"].median()),
        "median_pocket_residues": float(pkt["n_pocket_ca"].median()),
        "median_bsa": float(pkt["bsa_A2"].median()),
        **{f"median_{k}": v for k, v in medians.items()},
        **{f"mean_{k}": v for k, v in means.items()},
    }
