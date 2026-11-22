#!/usr/bin/env python3
"""One forest plot of bond distance: ground truth against every model, per bond type.

A forest plot is the layout meta-analyses use -- one horizontal row per thing being
compared, a dot for its central value and a line for its spread, all rows sharing one x
axis. Here a row is one model's answer for one kind of bond, so a column of dots is a
like-for-like comparison and a row that sits away from the others is a model that got that
bond wrong.

    python3 analysis/bond_geometry.py --model Protenix ... --outdir out/Protenix
    python3 analysis/bond_geometry.py --model AF3      ... --outdir out/AF3
    python3 modules/figures/plot_bond_forest.py \\
        Protenix=out/Protenix/bond_geometry.tsv AF3=out/AF3/bond_geometry.tsv \\
        -o out/bond_distances_prediction.png

Why this is a separate script from ``bond_geometry``
----------------------------------------------------
``bond_geometry`` audits one model per run, because a model's configs and its predictions
each live in their own directory tree. A *bond*, though, is a fact about the deposited
structure, and every model was asked to build the same one. Joining the per-model tables
here is the split the per-model tables already impose: measure per model, compare
across models in a second step. Running this with a single table is fine and gives a
one-model figure.

What each row shows
-------------------
Every row summarises a set of measured distances -- not an estimate with sampling error, so
the line is a *spread* and not a confidence interval. Three marks:

* **dot** -- the median (the middle value once the distances are sorted)
* **thick line** -- the interquartile range, the middle half of the distances
* **thin line** -- the whisker, drawn by whichever rule ``--whiskers`` selects

``--whiskers`` matters more here than it usually would, so it is a flag and not a default
buried in the code. ``tukey`` is the textbook box plot and on these data it is severe: the
amide distributions are only 0.02-0.03 A wide across their middle half, so a fence at 1.5
interquartile ranges excludes over a thousand bonds per model, and those bonds are the
model's mistakes rather than noise. ``percentile`` draws the middle 90% instead, which
discards a fixed tenth of every row whatever its shape and keeps the amide tails on the
figure, at the cost of not being a box plot. See ``WHISKER_MODES``.

Either way the far tail is not drawn -- it runs to 48 A, and letting one bond set the axis
would squeeze the 0.3 A where the chemistry lives down to a few pixels. The counts are
printed in the right-hand columns instead.

The **Ground Truth row is the exception, and deliberately so.** Its dot is not the median of
anything: it is placed at the textbook length for that bond -- 1.33 Å for a peptide amide,
2.04 Å for a disulfide -- so that the eye has a fixed chemical reference to read the model
rows against. Its lines are still the real spread of the deposited distances. The dot is
drawn as an open diamond rather than a filled circle so the two cannot be confused.

Behind every group runs a faint band: the range in which a bond of that type still counts as
correctly built. The numbers beside each row say how much of that row landed inside it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.mmcif_reading.bond_limits import BOND_TYPES, BondType, type_for      # noqa: E402

#: Rows are drawn ground truth first, then the models in this order wherever they are
#: present, so two figures built from different model sets still stack the same way. A
#: label the list does not name is appended after these, alphabetically.
MODEL_ORDER = ["Protenix", "AF3", "HighFold3", "Boltz2", "AF2"]

GROUND_TRUTH = "Ground Truth"

#: Fewest bonds a type needs before it gets a panel. Deliberately loose, because every
#: panel now carries its own ``n`` under the bond name: a reader can discount a thin
#: category themselves, which is better than the figure deciding for them. It was 15, and
#: at that value two real categories vanished the moment the chain set shrank by ten --
#: C–O went 18 -> 14 when a mis-classified glycopeptide left, and C–N non-amide went
#: 15 -> 14 when one excluded chain took its single bond with it. Losing a whole panel to
#: one bond is a threshold artefact, not a finding. 10 keeps N–N (one bond, in every
#: version of this set) out with room to spare.
MIN_BONDS_FOR_PANEL = 10

#: Where the x axis is cut. Left of it, one linear axis at full resolution covering every
#: real bond length in the benchmark; right of it, the same axis compressed so a bond the
#: model left 12 Å apart still appears instead of being silently dropped.
BREAK_AT = 2.6

#: The two ways of drawing the thin line, and what each one costs.
#:
#: ``tukey`` is the textbook box plot: the whisker reaches the furthest bond within 1.5
#: interquartile ranges of the nearer quartile, and everything past it is an outlier. It is
#: the rule a reader expects from a box plot, and on these data it is brutal -- the amide
#: distributions are so tight (interquartile range 0.02-0.03 A) that 1.5 of those is a fence
#: almost nothing stays inside, and HighFold3's amide row sheds 1,181 of its 4,548 bonds.
#: Those discarded bonds are not noise; they are the model's mistakes, which is exactly what
#: the figure is about.
#:
#: ``percentile`` draws the middle 90% instead, 5th to 95th. It always discards a tenth of
#: each row by construction, so a wide row and a tight row are shown on the same terms and
#: the amide tails stay on the figure. The cost is that it is not a box plot and should not
#: be called one.
#:
#: Neither is more correct. They answer different questions -- "which bonds are unusual for
#: this model" against "how wide is this model's spread" -- so the switch is a flag rather
#: than a decision baked in here.
#:
#: One caveat that cuts the other way: on a row with very few bonds the 5th and 95th
#: percentiles are interpolated from almost nothing, so ``percentile`` degenerates into
#: min-to-max. AF2's 7 disulfides are the clearest case -- its whisker reaches 12.2 A
#: because one of the seven is at 12.2 A, where ``tukey`` calls that one bond an outlier and
#: keeps the whisker at 2.05 A. Read a short row's percentile whisker as its range.
WHISKER_MODES = ("tukey", "percentile")

WHISKER_TEXT = {
    "tukey": "box-plot whisker: the furthest bond still within 1.5 interquartile ranges "
             "of the nearer quartile",
    "percentile": "the middle 90% of the bonds, 5th to 95th percentile",
}

#: What to call the count of bonds past the whisker. Under the Tukey rule they are
#: outliers by that rule's own definition; under the percentile rule they are a tenth of
#: the row by construction and calling them outliers would be wrong.
BEYOND_HEAD = {"tukey": "outliers", "percentile": "past whisk"}

#: Bottom of the distance axis. No pair of heavy atoms in a peptide is a bond below this,
#: so a whisker that reaches down here has already said everything it can; the four rows
#: that go lower are drawn with an arrowhead at the floor rather than given a decimetre of
#: empty axis to themselves.
FLOOR = 0.9

#: Colours: ground truth in grey because it is the reference, each model its own hue.
MODEL_COLOUR = {
    GROUND_TRUTH: "0.25",
    "Protenix": "#c44e52",
    "AF3": "#4c72b0",
    "HighFold3": "#8172b3",
    "Boltz2": "#55a868",
    "AF2": "#dd8452",
}
_SPARE = ["#937860", "#da8bc3", "#8c8c8c", "#ccb974"]

#: The correct-bond band behind each group, and the dashed line at the textbook length.
#: Module constants rather than literals at the two draw sites so a caller running under a
#: different palette can retheme them -- the band is a reference mark, not a series, and it
#: must not land on the same hue as one of the model colours or a reader will read it as
#: one. Both draw sites use these; changing one and not the other is how ``figure`` and
#: ``figure_compact`` would come to disagree about what the band means.
BAND_COLOUR = "#4c72b0"
IDEAL_COLOUR = "#3b6098"


def load(runs: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read ``LABEL=TSV`` pairs into one frame with a ``model`` column."""
    frames, labels = [], []
    for spec in runs:
        if "=" not in spec:
            sys.exit(f"expected LABEL=TSV, got {spec!r}")
        label, path = spec.split("=", 1)
        p = Path(path)
        if not p.exists():
            sys.exit(f"{label}: {p} does not exist")
        df = pd.read_csv(p, sep="\t")
        missing = {"bond_type", "gt_A", "pred_A"} - set(df.columns)
        if missing:
            sys.exit(f"{label}: {p} has no {', '.join(sorted(missing))} column")
        frames.append(df.assign(model=label))
        labels.append(label)
    order = ([m for m in MODEL_ORDER if m in labels]
             + sorted(set(labels) - set(MODEL_ORDER)))
    return pd.concat(frames, ignore_index=True), order


def bond_id(df: pd.DataFrame) -> pd.Series:
    """A bond's identity, the same string whichever model's table it came from.

    Needed for the Ground Truth row only, and needed because the model tables overlap
    without being equal: each model's config set covers a different list of peptide chains,
    so the same bond appears in several tables and some bonds appear in only one. Counting
    ground truth without de-duplicating would weight a bond by how many models happened to
    be asked about it.
    """
    return (df["peptide_chain"] + "|" + df["res1"] + "." + df["atom1"]
            + "|" + df["res2"] + "." + df["atom2"])


class Row:
    """One line of the plot: a label, a set of distances, and where to put the dot."""

    def __init__(self, label: str, values: np.ndarray, bt: BondType,
                 dot: float | None = None, is_ground_truth: bool = False,
                 note: str = "", whiskers: str = "tukey"):
        self.label = label
        self.bt = bt
        self.is_ground_truth = is_ground_truth
        self.note = note
        self.whiskers = whiskers
        self.n = len(values)
        self.values = values
        if self.n:
            self.q1, self.median, self.q3 = np.percentile(values, [25, 50, 75])
            if whiskers == "tukey":
                # The standard box-plot rule: the fence sits 1.5 interquartile ranges past
                # each quartile, and the whisker reaches the furthest value still inside
                # the fence rather than the fence itself.
                iqr = self.q3 - self.q1
                lo_fence, hi_fence = self.q1 - 1.5 * iqr, self.q3 + 1.5 * iqr
                keep = values[(values >= lo_fence) & (values <= hi_fence)]
                self.whisk_lo = float(keep.min()) if len(keep) else float(self.q1)
                self.whisk_hi = float(keep.max()) if len(keep) else float(self.q3)
            else:
                lo, hi = np.percentile(values, [5, 95])
                self.whisk_lo, self.whisk_hi = float(lo), float(hi)
            self.n_beyond = int(((values < self.whisk_lo)
                                 | (values > self.whisk_hi)).sum())
            self.inside = float(((values >= bt.lo) & (values <= bt.hi)).mean())
            self.past = int((values > BREAK_AT).sum())
        else:
            self.q1 = self.median = self.q3 = np.nan
            self.whisk_lo = self.whisk_hi = np.nan
            self.n_beyond = 0
            self.inside = np.nan
            self.past = 0
        #: the Ground Truth row overrides the dot with the textbook length
        self.dot = self.median if dot is None else dot


def build_rows(df: pd.DataFrame, order: list[str], kind: str,
               whiskers: str = "tukey") -> list[Row]:
    """The Ground Truth row plus one row per model, for one bond type."""
    g = df[df["bond_type"] == kind]
    bt = type_for(kind) if kind in BOND_TYPES else _bt_from_rows(kind, g)

    truth = g.drop_duplicates(subset="_bond_id")
    rows = [Row(GROUND_TRUTH, truth["gt_A"].to_numpy(), bt, dot=bt.ideal,
                is_ground_truth=True, whiskers=whiskers,
                note="dot = textbook length" + (" (approx.)" if bt.ideal_is_approximate
                                                else ""))]
    for model in order:
        sub = g[(g["model"] == model) & g["pred_A"].notna()]
        asked = int((g["model"] == model).sum())
        missing = asked - len(sub)
        rows.append(Row(model, sub["pred_A"].to_numpy(), bt, whiskers=whiskers,
                        note=f"{missing} not measurable" if missing else ""))
    return rows


def _bt_from_rows(kind: str, g: pd.DataFrame) -> BondType:
    """A band for a type this build of the table does not name -- should not happen."""
    med = float(g["gt_A"].median())
    return BondType(kind, med - 0.09, med + 0.09, med,
                    "type not in the reference table; band is the ground-truth median "
                    "±0.09 Å", ideal_is_approximate=True)


def figure(df: pd.DataFrame, order: list[str], out: Path, min_n: int = MIN_BONDS_FOR_PANEL,
           whiskers: str = "tukey") -> list[str]:
    """Draw the forest plot. Returns the bond types it drew, most bonds first."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    df = df.assign(_bond_id=bond_id(df))
    counts = (df.drop_duplicates(subset=["_bond_id", "bond_type"])
                .groupby("bond_type").size().sort_values(ascending=False))
    kinds = [k for k, n in counts.items() if n >= min_n]
    dropped = {k: int(n) for k, n in counts.items() if n < min_n}
    if not kinds:
        sys.exit(f"no bond type has {min_n} or more bonds")

    groups = [(k, build_rows(df, order, k, whiskers)) for k in kinds]
    n_rows = sum(len(r) for _, r in groups)
    top = max(float(np.ceil(max(r.whisk_hi for _, rs in groups for r in rs
                                if not np.isnan(r.whisk_hi)))), BREAK_AT + 1)

    colours = dict(MODEL_COLOUR)
    for i, m in enumerate(m for m in order if m not in colours):
        colours[m] = _SPARE[i % len(_SPARE)]

    # Three panels sharing one y axis: the bonded range at full resolution, the compressed
    # tail, and an invisible third panel that exists only to hold the numeric columns. The
    # numbers need their own axes because their x positions have to be spaced in a fixed
    # fraction of a known width -- placed as an offset off the tail panel they collapse on
    # top of each other, since that panel is a fifth of the figure wide.
    ROW_H = 0.28
    height = ROW_H * (n_rows + 2.9 * len(groups)) + 2.5
    fig, (axL, axR, axT) = plt.subplots(
        1, 3, figsize=(13.5, height), sharey=True,
        gridspec_kw={"width_ratios": [3.4, 1.05, 2.0], "wspace": 0.035})
    fig.subplots_adjust(left=0.255, right=0.985, top=1 - 0.85 / height,
                        bottom=0.5 / height)

    # Every later loop reads the row positions this loop hands out rather than recomputing
    # them from the group's index. Recomputing is what put the numeric columns three
    # quarters of a row above their own rows and left each group's last row outside its
    # shading: there is only one correct arithmetic and two copies of it will not stay in
    # step through a change to the spacing.
    y = 0.0
    ticks, labels, groups_at = [], [], []
    for kind, rows in groups:
        y -= 2.0
        row_ys: list[float] = []
        groups_at.append((kind, rows[0].bt, rows, row_ys))
        for r in rows:
            y -= 1.0
            row_ys.append(y)
            ticks.append(y)
            labels.append(r.label)
            colour = colours.get(r.label, "0.4")
            if not r.n:
                continue
            wlo, whi, cut_lo, cut_hi = _clipped_ends(r.whisk_lo, r.whisk_hi, 0.8, top)
            for ax in (axL, axR):
                ax.plot([wlo, whi], [y, y], color=colour, lw=1.0,
                        solid_capstyle="butt", zorder=3)
                ax.plot([r.q1, r.q3], [y, y], color=colour, lw=3.4,
                        solid_capstyle="butt", alpha=0.5, zorder=4)
                for cap, cut in ((wlo, cut_lo), (whi, cut_hi)):
                    if cut:
                        ax.plot([cap], [y], marker="<" if cap == wlo else ">", ms=4.5,
                                color=colour, zorder=3)
                    else:
                        ax.plot([cap, cap], [y - 0.26, y + 0.26], color=colour, lw=1.0,
                                zorder=3)
                ax.plot([r.dot], [y], marker="D" if r.is_ground_truth else "o",
                        ms=7 if r.is_ground_truth else 5.5, color=colour,
                        mfc="white" if r.is_ground_truth else colour, mew=1.7, zorder=5)
        y -= 0.4

    # per-group backdrop and reference band, clipped to the group's own rows
    for ax, xlim in ((axL, (0.8, BREAK_AT)), (axR, (BREAK_AT, top)), (axT, (0, 1))):
        for _kind, bt, rows, row_ys in groups_at:
            bottom, span = min(row_ys) - 0.5, max(row_ys) - min(row_ys) + 1.0
            ax.axhspan(bottom, bottom + span, color="0.5", alpha=0.05, lw=0, zorder=0)
            if ax is axT:
                continue
            lo, hi = max(bt.lo, xlim[0]), min(bt.hi, xlim[1])
            if hi > lo:
                ax.add_patch(Rectangle((lo, bottom), hi - lo, span, color=BAND_COLOUR,
                                       alpha=0.13, lw=0, zorder=1))
            if xlim[0] <= bt.ideal <= xlim[1]:
                ax.plot([bt.ideal, bt.ideal], [bottom, bottom + span], color=IDEAL_COLOUR,
                        lw=1.0, ls=(0, (3, 2)), alpha=0.8, zorder=2)

    axL.set_xlim(0.8, BREAK_AT)
    axR.set_xlim(BREAK_AT, top)
    axT.set_xlim(0, 1)
    axL.set_ylim(y, 0)
    axL.set_yticks(ticks)
    axL.set_yticklabels(labels, fontsize=9.5)
    axL.tick_params(axis="y", length=0)
    for ax in (axL, axR):
        ax.grid(axis="x", alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
    axL.spines["right"].set_visible(False)
    axR.spines["left"].set_visible(False)
    axR.tick_params(axis="y", length=0)
    axT.set_xticks([])
    axT.tick_params(axis="y", length=0)
    for side in ("left", "right", "top", "bottom"):
        axT.spines[side].set_visible(False)
    _break_marks(axL, axR)

    axL.set_xlabel("bond distance (Å)", fontsize=10.5)
    axR.set_xlabel("compressed", fontsize=9)

    # Group headings, in the margin left of the row labels. Three short lines rather than
    # two longer ones: the margin is about 100 typographic points wide, and "ideal 1.50 Å ·
    # correct if 1.31-1.61 A" on one line is closer to 170, so it ran across the axes.
    for kind, bt, rows, row_ys in groups_at:
        head = max(row_ys) + 0.5
        axL.text(-0.25, head + 1.02, kind, transform=axL.get_yaxis_transform(),
                 fontsize=11, fontweight="bold", va="center", ha="left")
        axL.text(-0.25, head + 0.50,
                 f"ideal {bt.ideal:.2f} Å" + ("*" if bt.ideal_is_approximate else ""),
                 transform=axL.get_yaxis_transform(), fontsize=7.4, color="0.35",
                 va="center", ha="left")
        axL.text(-0.25, head + 0.10, f"correct {bt.lo:.2f}–{bt.hi:.2f} Å",
                 transform=axL.get_yaxis_transform(), fontsize=7.4, color="0.35",
                 va="center", ha="left")

    # numeric columns, in the third panel
    COLS = [(0.08, "bonds"), (0.30, "median"), (0.52, "in range"),
            (0.73, BEYOND_HEAD[whiskers]), (0.92, "off chart")]
    for x, head_text in COLS:
        axT.text(x, 1.005, head_text, transform=axT.get_xaxis_transform(), fontsize=8.6,
                 fontweight="bold", color="0.15", ha="center", va="bottom")
    for _kind, _bt, rows, row_ys in groups_at:
        for r, yy in zip(rows, row_ys):
            vals = [f"{r.n:,}",
                    "—" if not r.n else f"{r.median:.2f}",
                    "—" if not r.n else f"{100 * r.inside:.0f}%",
                    "—" if not r.n else f"{r.n_beyond:,}",
                    "—" if not r.n else str(r.past)]
            for (x, _h), v in zip(COLS, vals):
                axT.text(x, yy, v, fontsize=8.6, ha="center", va="center",
                         color="0.1" if r.is_ground_truth else "0.3")

    fig.suptitle("Bond distance: ground truth against each model, by bond type",
                 fontsize=13.5, x=0.006, ha="left", y=1.0)
    fig.text(0.006, 1 - 0.34 / height,
             "Only bonds between residues. A bond inside a residue is copied from that "
             "residue's entry in the PDB's Chemical Component Dictionary, so a co-folding "
             "model never predicts it; these are the ones it has to build. Ground Truth means the deposited PDB structure.",
             fontsize=9.2, color="0.35", ha="left", va="top")

    note = (
        "Dot = median, the middle value once that row's distances are sorted. Thick "
        "line = the interquartile range, the middle half of them (25th to 75th "
        f"percentile). Thin line = {WHISKER_TEXT[whiskers]}.\n"
        "These are spreads of measured distances, not confidence intervals — each row "
        "is a set of bonds, not an estimate carrying sampling error. Bonds past the "
        f"whisker are counted in the '{BEYOND_HEAD[whiskers]}'\n"
        "column rather than drawn, because plotting several thousand of them would bury "
        "the figure. 'off chart' counts, separately, the bonds beyond "
        f"{BREAK_AT:g} Å — the ones the model did not build at all.\n"
        "Ground Truth is the one row whose dot is not a median. It is placed at the "
        "textbook length for that bond — also drawn as the dashed line — so every "
        "model row can be read against a fixed\n"
        "chemical reference, and the open diamond marks it as a different kind of "
        "mark. Its lines are still the real spread of the ground-truth distances, "
        "its median is printed in the report\n"
        "the script writes. The shaded band is the range in which a bond of that type "
        "still counts as correctly built, and 'in range' is the share of that row "
        "inside it.\n"
        "* marks a bond type with no single textbook length: C–C covers both a 1.50 Å "
        "single bond and the 1.33 Å carbon-to-carbon double bond left by a "
        "ring-closing metathesis staple, and C–N non-amide\n"
        "covers both a 1.47 Å amine and a 1.40 Å aromatic C–N; the more common of the "
        "two in this benchmark is the one shown.\n"
        "Ground-truth bond counts are de-duplicated across models and so exceed any "
        "single model's count: each model was only asked about the peptide chains its "
        "own config set covers.")
    if dropped:
        note += (f"\nBond types with fewer than {min_n} bonds get no group of "
                 f"their own: "
                 + ", ".join(f"{k} ({v})" for k, v in dropped.items()) + ".")
    fig.text(0.006, -0.012, note, fontsize=8.4, color="0.3", ha="left", va="top")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return kinds


def figure_compact(df: pd.DataFrame, order: list[str], out: Path, min_n: int = MIN_BONDS_FOR_PANEL,
                   whiskers: str = "tukey",
                   width: float = 7.5, height: float = 4.2) -> list[str]:
    """The same data, rotated and stripped, sized for one column of a journal page.

    Three differences from ``figure``, all of them to buy page space:

    * **Rotated.** Bond type runs along the x axis and distance up the y axis, so the
      figure is wide and short instead of tall. The upright version needs a full page
      because 36 stacked rows each need a legible label; here one label serves a group of
      six and the models are told apart by colour.
    * **No prose.** No title, no subtitle, no footnote. Everything they said belongs in the
      paper's own caption, which is where a reader of the published figure will look for
      it. The only text left is what cannot be moved there without making the panel
      unreadable: the axis label, the bond-type names, and the legend.
    * **No numeric table.** The counts, medians, in-range shares and off-chart counts are
      in the table the script prints and belong in a supplementary table, not beside the
      panel.

    Marks are unchanged, so the two figures cannot disagree: dot at the median, thick bar
    across the interquartile range, thin line to the box-plot whisker, open diamond at the
    textbook length for the Ground Truth series, dashed line and shaded band for that bond
    type's ideal length and correct-bond range.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    df = df.assign(_bond_id=bond_id(df))
    counts = (df.drop_duplicates(subset=["_bond_id", "bond_type"])
                .groupby("bond_type").size().sort_values(ascending=False))
    kinds = [k for k, n in counts.items() if n >= min_n]
    if not kinds:
        sys.exit(f"no bond type has {min_n} or more bonds")

    groups = [(k, build_rows(df, order, k, whiskers)) for k in kinds]
    top = max(float(np.ceil(max(r.whisk_hi for _, rs in groups for r in rs
                                if not np.isnan(r.whisk_hi)))), BREAK_AT + 1)

    colours = dict(MODEL_COLOUR)
    for i, m in enumerate(m for m in order if m not in colours):
        colours[m] = _SPARE[i % len(_SPARE)]
    series = [GROUND_TRUTH] + list(order)

    # distance up the y axis, broken so the unbuilt bonds still appear: the lower panel
    # carries the whole of the real chemistry at full scale, the upper one the compressed
    # tail. Height ratio 1:3.4 rather than 1:1 because the tail is four fifths of the
    # numeric range and a twentieth of the interest.
    fig, (axHi, axLo) = plt.subplots(
        2, 1, figsize=(width, height), sharex=True,
        gridspec_kw={"height_ratios": [1, 3.4], "hspace": 0.06})
    fig.subplots_adjust(left=0.085, right=0.995, top=0.905, bottom=0.115)

    half = 0.40
    step = 2 * half / max(len(series) - 1, 1)
    for gi, (kind, rows) in enumerate(groups):
        bt = rows[0].bt
        for ax in (axHi, axLo):
            ax.add_patch(Rectangle((gi - 0.47, bt.lo), 0.94, bt.hi - bt.lo,
                                   color=BAND_COLOUR, alpha=0.13, lw=0, zorder=1))
            ax.plot([gi - 0.47, gi + 0.47], [bt.ideal, bt.ideal], color=IDEAL_COLOUR,
                    lw=0.9, ls=(0, (3, 2)), alpha=0.85, zorder=2)
        for si, r in enumerate(rows):
            if not r.n:
                continue
            x = gi - half + si * step
            colour = colours.get(r.label, "0.4")
            wlo, whi, cut_lo, cut_hi = _clipped_ends(r.whisk_lo, r.whisk_hi, FLOOR, top)
            for ax in (axHi, axLo):
                ax.plot([x, x], [wlo, whi], color=colour, lw=0.9,
                        solid_capstyle="butt", zorder=3)
                ax.plot([x, x], [r.q1, r.q3], color=colour, lw=3.0,
                        solid_capstyle="butt", alpha=0.5, zorder=4)
                for cap, cut in ((wlo, cut_lo), (whi, cut_hi)):
                    if cut:
                        ax.plot([x], [cap], marker="v" if cap == wlo else "^", ms=3.4,
                                color=colour, zorder=3)
                    else:
                        ax.plot([x - 0.028, x + 0.028], [cap, cap], color=colour, lw=0.9,
                                zorder=3)
                ax.plot([x], [r.dot], marker="D" if r.is_ground_truth else "o",
                        ms=4.6 if r.is_ground_truth else 3.8, color=colour,
                        mfc="white" if r.is_ground_truth else colour, mew=1.1, zorder=5)

    axLo.set_ylim(FLOOR, BREAK_AT)
    axHi.set_ylim(BREAK_AT, top)
    axLo.set_xlim(-0.55, len(groups) - 0.45)
    axLo.set_yticks(np.arange(1.0, BREAK_AT + 0.01, 0.2))
    axHi.set_yticks([t for t in (5, 10, 15, 20) if t <= top])
    axLo.set_xticks(range(len(groups)))
    axLo.set_xticklabels([k for k, _ in groups], fontsize=8.5)
    # ``n`` under every bond-type name, not only the thin ones: a count that appears when a
    # category is small reads as an apology for it, where the same count on every panel is
    # just the scale the reader needs to weigh one group against another. Anchored in axes
    # fraction so the broken y axis does not move it.
    for gi, (kind, rows) in enumerate(groups):
        axLo.annotate(f"n = {counts[kind]:,}", xy=(gi, 0), xytext=(gi, -0.085),
                      xycoords=("data", "axes fraction"),
                      textcoords=("data", "axes fraction"),
                      ha="center", va="top", fontsize=7, color="0.45",
                      annotation_clip=False)
    for ax in (axHi, axLo):
        ax.grid(axis="y", alpha=0.2, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        for gi in range(len(groups) - 1):
            ax.axvline(gi + 0.5, color="0.85", lw=0.6, zorder=0)
    axLo.spines["top"].set_visible(False)
    axHi.spines["bottom"].set_visible(False)
    axHi.tick_params(axis="x", length=0)
    _break_marks_y(axHi, axLo)

    axLo.set_ylabel("bond distance (Å)", fontsize=9)
    axLo.yaxis.set_label_coords(-0.062, 0.72)

    handles = [Line2D([], [], color=colours.get(s, "0.4"), lw=2.4,
                      marker="D" if s == GROUND_TRUTH else "o",
                      mfc="white" if s == GROUND_TRUTH else colours.get(s, "0.4"),
                      ms=5 if s == GROUND_TRUTH else 4.2, mew=1.1, label=s)
               for s in series]
    axHi.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=len(series), frameon=False, fontsize=8, handlelength=1.4,
                columnspacing=1.3, handletextpad=0.4)

    # A raster copy for pasting into a draft and a vector copy for the journal. Line art
    # this thin reproduces badly as pixels at print size, and every journal that takes a
    # figure at all takes a PDF.
    fig.savefig(out, dpi=600)
    if out.suffix.lower() != ".pdf":
        fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return kinds


def _clipped_ends(lo: float, hi: float, limit_lo: float, limit_hi: float) -> tuple:
    """``(lo, hi, lo_was_cut, hi_was_cut)`` for an interval drawn into a limited axis.

    Needed because four rows have a whisker below 0.9 Å -- Protenix's C-S reaches 0.50 Å,
    two atoms placed almost on top of each other -- and letting the axis clip them draws a
    line that runs to the edge and stops, which reads as a whisker that happens to end
    there. The caller puts an arrowhead at the limit instead, so a cut end is visibly a cut
    end.
    """
    return (max(lo, limit_lo), min(hi, limit_hi), lo < limit_lo, hi > limit_hi)


def _break_marks_y(axHi, axLo) -> None:
    """The two slashes that say the y axis is cut, one on each facing spine."""
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=6, linestyle="none",
              color="0.4", mec="0.4", mew=1, clip_on=False)
    axHi.plot([0, 1], [0, 0], transform=axHi.transAxes, **kw)
    axLo.plot([0, 1], [1, 1], transform=axLo.transAxes, **kw)


def _break_marks(axL, axR) -> None:
    """The two slashes that say the axis is cut here, one on each facing spine."""
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=7, linestyle="none",
              color="0.4", mec="0.4", mew=1, clip_on=False)
    axL.plot([1, 1], [0, 1], transform=axL.transAxes, **kw)
    axR.plot([0, 0], [0, 1], transform=axR.transAxes, **kw)


def report(df: pd.DataFrame, order: list[str], kinds: list[str],
           whiskers: str = "tukey") -> None:
    df = df.assign(_bond_id=bond_id(df))
    print(f"\n{'=' * 92}")
    print("BOND DISTANCE BY TYPE: GROUND TRUTH AGAINST EACH MODEL")
    print("=" * 92)
    print(f"  {'bond type':<16}{'row':<11}{'n':>7}{'Q1':>7}{'median':>8}{'Q3':>7}"
          f"{'whisker':>15}{'in range':>10}{BEYOND_HEAD[whiskers]:>12}"
          f"{'off chart':>11}")
    print("  " + "-" * 90)
    for kind in kinds:
        for r in build_rows(df, order, kind, whiskers):
            if not r.n:
                print(f"  {kind if r.is_ground_truth else '':<16}{r.label:<11}"
                      f"{0:>7}{'—':>7}{'—':>8}{'—':>7}{'—':>15}{'—':>10}{'—':>12}"
                      f"{'—':>11}")
                continue
            print(f"  {kind if r.is_ground_truth else '':<16}{r.label:<11}{r.n:>7}"
                  f"{r.q1:>7.2f}{r.median:>8.2f}{r.q3:>7.2f}"
                  f"{f'{r.whisk_lo:.2f}–{r.whisk_hi:.2f}':>15}"
                  f"{100 * r.inside:>9.0f}%{r.n_beyond:>12,}{r.past:>11}")
        print("  " + "-" * 90)
    print(f"  'whisker' is {WHISKER_TEXT[whiskers]}")
    print(f"  ('--whiskers {'percentile' if whiskers == 'tukey' else 'tukey'}' switches "
          f"to the other rule). '{BEYOND_HEAD[whiskers]}' counts the bonds past it.")
    print("  'in range' is the share of the row inside the type's correct-bond band, and "
          f"'off chart'\n  the bonds beyond {BREAK_AT:g} Å.")
    print("  The Ground Truth row's plotted dot is the textbook length, not the median "
          "shown here;\n  the median is printed so the two can be compared.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="LABEL=TSV",
                    help="one bond_geometry.tsv per model, labelled with the model name")
    ap.add_argument("-o", "--out", type=Path,
                    default=Path("bond_distances_prediction.png"))
    ap.add_argument("--whiskers", choices=WHISKER_MODES, default="tukey",
                    help="how the thin line is drawn. 'tukey' (default) is the textbook "
                         "box plot: the furthest bond within 1.5 interquartile ranges of "
                         "the nearer quartile, everything past it an outlier — strict, and "
                         "it drops over a thousand real amide bonds per model because "
                         "those distributions are only 0.02-0.03 Å wide. 'percentile' "
                         "draws the middle 90%% (5th to 95th) instead, which discards a "
                         "fixed tenth of every row and keeps the amide tails visible")
    ap.add_argument("--compact-out", type=Path, default=None,
                    help="also write the publication version: rotated, no prose, no "
                         "numeric columns. Defaults to <out> with '_compact' appended")
    ap.add_argument("--no-compact", action="store_true",
                    help="skip the publication version")
    ap.add_argument("--min-n", type=int, default=MIN_BONDS_FOR_PANEL,
                    help="a bond type needs this many bonds to get its own group")
    args = ap.parse_args()

    df, order = load(args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kinds = figure(df, order, args.out, min_n=args.min_n, whiskers=args.whiskers)
    report(df, order, kinds, whiskers=args.whiskers)
    print(f"\n-> {args.out}")
    if not args.no_compact:
        compact = args.compact_out or args.out.with_name(
            f"{args.out.stem}_compact{args.out.suffix}")
        figure_compact(df, order, compact, min_n=args.min_n,
                       whiskers=args.whiskers)
        print(f"-> {compact}   (publication version)")
        if compact.suffix.lower() != ".pdf":
            print(f"-> {compact.with_suffix('.pdf')}   (same figure, vector)")


if __name__ == "__main__":
    main()
