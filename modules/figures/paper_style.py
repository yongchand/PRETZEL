#!/usr/bin/env python3
"""
paper_style.py -- the one palette and the one histogram helper every Pretzel paper figure uses.

Two figures in the same paper must not disagree about what a colour means. So the colour
assignments live here, in one importable module, rather than being retyped in each
notebook cell -- and the model colours are keyed by *model name*, never by position, so a
figure that happens to draw the models in a different order still gives AF3 the same hue.

The palette
-----------
:data:`PALETTE` is the eight-colour house palette, in order. :data:`MODEL_COLORS` reserves
the first four for the four co-folding models in the order the team fixed them:

    AF3  Boltz2  HighFold3  Protenix

AF2 keeps a colour but no paper figure draws it: it was run on 13 chains of what was then
a 301-chain set, too few to read as a distribution beside four models covering all of them.
It has not been re-run against the current config set and has no bond-geometry table, so on
this branch it is not measured either; the entry stays for diagnostic plots.
:data:`MODEL_ORDER` is what gets drawn; :data:`ALL_MODELS` is what has ever had data.

:data:`REFERENCE_SERIES` is the palette's one desaturated entry, ``#5e4c5f``, and it means
one thing across the paper: **the series the others are read against**. That is the Ground
Truth row of the forest plot and the post-cutoff null of the novelty figure -- neither is a
model or a category, both are the baseline. They keep a second, redundant signal too (an
open diamond, a dashed line), so the distinction survives greyscale printing.

A scale with more categories than this palette can separate takes
:func:`high_contrast_categorical` instead, and the figure says so in its caption. The
pocket map is the only one: thirteen classes at 34-point scatter size need thirteen hues,
not eight hues and five lightness variants.

Everything else -- cyclization method, residue class, pocket protein class -- is an
ordinary categorical scale and gets :func:`categorical`, which hands out the palette in
order. Two rules inside it are worth knowing before reading a legend:

* **Catch-all groups get greys, not hues.** "other", "unannotated", "smaller classes" and
  "unspecified" are statements about annotation coverage, not categories of biology, and
  a reader should be able to see at a glance that they are not real classes. Naming them
  in ``tail`` also frees palette colours for the classes that are real.
* **Past eight categories the palette repeats at higher lightness.** The pocket protein
  class scale needs thirteen entries. Rather than importing a second palette, colours 9
  onward are the base eight mixed 45% with white, which keeps the figure inside the house
  colours at the cost of two similar-hue pairs. If that is too many legend entries for the
  page, lower the class cap rather than widening the palette.

deps: matplotlib. numpy only for :func:`hist_panel`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# the palette
# --------------------------------------------------------------------------------------

#: The house palette, in order. Any categorical scale in the paper is drawn from this.
PALETTE = [
    "#8C4A16",  # 1  burnt sienna
    "#E5A80F",  # 2  amber
    "#2E6E9E",  # 3  blue
    "#6FAE8A",  # 4  sage
    "#6E2E6B",  # 5  plum
    "#1D3D27",  # 6  deep green
    "#ffbb6f",  # 7  peach
    "#5e4c5f",  # 8  desaturated mauve-grey
]

#: The models the paper's figures draw, in the order that fixes their colours. Used as the
#: row / legend order too, so a legend reads left to right in palette order.
MODEL_ORDER = ["AF3", "Boltz2", "HighFold3", "Protenix"]

#: Every model that has ever had data. AF2 was run on 13 chains of what was then a
#: 301-chain set -- too few to read as a distribution beside four models covering all of
#: them -- and has no table on this branch. Use this for anything that walks the data; use
#: :data:`MODEL_ORDER` for anything that draws.
ALL_MODELS = MODEL_ORDER + ["AF2"]

GROUND_TRUTH = "Ground Truth"

#: The baseline a figure's other series are read against -- the deposited structure, the
#: post-cutoff null. Not a model and not a category; see the module docstring.
REFERENCE_SERIES = PALETTE[7]

#: model name -> colour. Keyed by name so draw order cannot change what a colour means.
MODEL_COLORS: Dict[str, str] = {
    "AF3": PALETTE[0],
    "Boltz2": PALETTE[1],
    "HighFold3": PALETTE[2],
    "Protenix": PALETTE[3],
    "AF2": PALETTE[5],
    GROUND_TRUTH: REFERENCE_SERIES,
}

#: The correct-bond band and textbook-length line on the forest plot, overriding
#: ``plot_bond_forest``'s defaults. Its stock band is a seaborn blue a shade off
#: :data:`PALETTE`'s blue, which under this palette would read as HighFold3's series
#: rather than as a reference mark. Neutral greys cannot be mistaken for either.
BAND = "#9aa3ab"
BAND_IDEAL = "#5b6570"

#: Greys for groups that are a statement about annotation coverage rather than a category.
#: Assigned in this order to whichever of them a given scale actually contains.
NEUTRALS = ["#8a8a8a", "#b0b0b0", "#cfcfcf"]

#: The labels :func:`categorical` treats as catch-alls unless the caller says otherwise.
DEFAULT_TAIL = ("smaller classes", "other", "unannotated", "unspecified", "unrecorded")

#: Ten hues for a scale this palette cannot carry, used by
#: :func:`high_contrast_categorical`. Paul Tol's "muted" qualitative scheme plus one orange
#: from his "vibrant" scheme, which the muted set has no equivalent of.
#:
#: Two properties matter here and neither holds for matplotlib's ``tab10``. **None of them
#: is grey**, because grey means "not a real category" in every figure in this repo and a
#: real class drawn in tab10's grey reads as one of the catch-alls. And they stay
#: distinguishable under the common forms of colour blindness, which for a ten-way scatter
#: legend is worth more than the extra saturation ``tab10`` buys.
HIGH_CONTRAST = [
    "#332288",  # indigo
    "#88CCEE",  # cyan
    "#44AA99",  # teal
    "#117733",  # green
    "#999933",  # olive
    "#DDCC77",  # sand
    "#CC6677",  # rose
    "#882255",  # wine
    "#AA4499",  # purple
    "#EE7733",  # orange
]

#: A single accent for reference lines and bands -- a Lipinski threshold, a textbook bond
#: length, the "one unbroken piece" marker. Deliberately not one of the categorical
#: colours: a reference line is not a series.
REFERENCE = "#b3261e"
MEDIAN = "#1a1a1a"


def lighten(color: str, amount: float = 0.45) -> str:
    """``color`` mixed with white. ``amount`` is the white fraction."""
    from matplotlib.colors import to_hex, to_rgb

    r, g, b = to_rgb(color)
    return to_hex(tuple(c + (1.0 - c) * amount for c in (r, g, b)))


def palette_n(n: int) -> list:
    """``n`` distinct colours: the palette, then the palette lightened, then again."""
    out = list(PALETTE)
    step = 0
    while len(out) < n:
        step += 1
        out += [lighten(c, min(0.75, 0.45 + 0.15 * (step - 1))) for c in PALETTE]
    return out[:n]


def high_contrast_categorical(
    labels: Sequence[str], tail: Iterable[str] = DEFAULT_TAIL,
    scale: Optional[Sequence[str]] = None, order: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, str], list]:
    """A scale for more categories than the house palette can separate.

    The deliberate exception to "the palette decides every colour", and it exists because
    eight base colours cannot carry a ten-way scatter legibly. :func:`palette_n` will hand
    out ten by lightening the base eight, but two colours that differ only in lightness are
    hard to tell apart as 34-point dots scattered across a map -- which is exactly the
    reading a t-SNE panel asks for. :data:`HIGH_CONTRAST` is ten hues chosen to be separable
    at that size, so the pocket map uses it and says so in its caption.

    The catch-all groups still take :data:`NEUTRALS`, as in :func:`categorical`: whether a
    group is a real category or an annotation gap is a distinction worth keeping whatever
    scale the real categories use. That is also why the real-class scale carries no grey of
    its own -- a grey class would read as one of the catch-alls.

    Past ten real categories this lightens the scale to keep going, and at that point the
    honest fix is fewer categories rather than more colours.
    """
    tail = set(tail)
    counts = {g: list(labels).count(g) for g in set(labels)}
    if order is None:
        order = sorted(counts, key=lambda g: (g in tail, -counts[g], g))
    real = [g for g in order if g not in tail]
    catch = [g for g in order if g in tail]

    base = list(scale or HIGH_CONTRAST)
    step = 0
    while len(base) < len(real):
        step += 1
        base += [lighten(c, min(0.7, 0.35 + 0.15 * (step - 1)))
                 for c in (scale or HIGH_CONTRAST)]
    colours = dict(zip(real, base))
    colours.update({g: NEUTRALS[i % len(NEUTRALS)] for i, g in enumerate(catch)})
    return colours, list(order)


def categorical(labels: Sequence[str], tail: Iterable[str] = DEFAULT_TAIL,
                order: Optional[Sequence[str]] = None) -> Tuple[Dict[str, str], list]:
    """``(label -> colour, draw order)`` for a categorical scale.

    Real categories are ordered most-populous first and take palette colours; the
    catch-alls named in ``tail`` are ordered last and take :data:`NEUTRALS`. Pass ``order``
    to fix the sequence yourself -- the residue-class figure does, because "like next to
    like" beats "biggest first" there.
    """
    tail = set(tail)
    counts = {g: list(labels).count(g) for g in set(labels)}
    if order is None:
        order = sorted(counts, key=lambda g: (g in tail, -counts[g], g))
    real = [g for g in order if g not in tail]
    catch = [g for g in order if g in tail]
    colours = dict(zip(real, palette_n(len(real))))
    colours.update({g: NEUTRALS[i % len(NEUTRALS)] for i, g in enumerate(catch)})
    return colours, list(order)


# --------------------------------------------------------------------------------------
# rcParams
# --------------------------------------------------------------------------------------

def apply_style() -> None:
    """Set the shared rcParams. Call once, at the top of the notebook.

    Deliberately small: the palette as the default property cycle, a consistent type size,
    no top or right spine, and print-resolution output. Everything else stays at
    matplotlib's default, so a reader of the code can see what was changed.
    """
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "axes.prop_cycle": cycler(color=PALETTE),
        "figure.dpi": 110,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "pdf.fonttype": 42,   # embed as TrueType, not Type-3: journals reject Type-3
        "ps.fonttype": 42,
    })


# --------------------------------------------------------------------------------------
# the shared histogram panel
# --------------------------------------------------------------------------------------

def hist_panel(ax, values: Sequence[float], bins, xlabel: str,
               reference: Optional[Tuple[float, str]] = None,
               colour: str = PALETTE[2], ylabel: str = "peptides",
               log_y: bool = False, median_fmt: str = "{:.3g}") -> float:
    """One histogram, its median marked, and an optional reference line. Returns the median.

    The same panel ``analysis/dataset_profile.py`` and
    ``modules/figures/plot_pocket_chemistry.py`` each draw, so the profile figures
    in the paper are visibly one document. The one change from those is the palette.

    ``reference`` is a ``(x, label)`` pair -- a Lipinski threshold, a "neutral" marker. Its
    label gets the share of the distribution below the line appended when that reads as a
    fact about the data ("Ro5: 500 Da (2% below)"); pass a label ending in a bracket to
    suppress that.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(xlabel)
        return float("nan")
    ax.hist(values, bins=bins, color=colour, alpha=0.85, edgecolor="white", linewidth=0.4)
    median = float(np.median(values))
    ax.axvline(median, color=MEDIAN, linewidth=1.2,
               label="median " + median_fmt.format(median))
    if reference is not None:
        cut, text = reference
        if not text.endswith(")"):
            text = f"{text} ({100 * float((values <= cut).mean()):.0f}% below)"
        ax.axvline(cut, color=REFERENCE, linestyle="--", linewidth=1.2, label=text)
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return median


def save(fig, path, also_pdf: bool = True) -> Path:
    """Write the figure, and a vector copy beside it. Returns the raster path.

    Both, always: the PNG is for pasting into a draft and reading on screen, and every
    journal that takes a figure takes a PDF. Line art as thin as the forest plot's
    whiskers reproduces badly as pixels at print size.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if also_pdf and path.suffix.lower() != ".pdf":
        fig.savefig(path.with_suffix(".pdf"))
    return path
