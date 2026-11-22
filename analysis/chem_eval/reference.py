"""What a bond, an angle and a torsion are supposed to measure, and where those numbers came from.

Three sources, in descending order of authority, and the code says which one it used for
every band it draws:

1. **Engh & Huber (1991, 2001)** for the peptide backbone -- the restraint library every
   refinement program in the PDB was built on, so a deposited amide agreeing with it is
   near-tautological and a deposited amide disagreeing with it is a real property of that
   entry.
2. **The Cambridge Structural Database consensus** (Allen et al. 1987) for the linkages
   Engh & Huber never covered: disulfides, thioethers, esters, the C-N bonds that staple a
   macrocycle shut.
3. **The depositions themselves**, when ``--calibrate`` is run. A band derived this way is
   an empirical statement about how the benchmark was refined, not about chemistry, and it
   is stored in a separate JSON so it can never be mistaken for the literature default.

Every band is a *tolerance*, not a target. They are set wide enough that a well-refined
deposited structure passes, because a validator that fails the ground truth is measuring
its own bands rather than the model -- which is why every evaluator here runs the
deposition through the identical check and prints the pass rate as the first thing in its
report. If the ground-truth column is not near 100%, the band is wrong.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ["BondType", "AngleClass", "TorsionClass", "BOND_TYPES", "ANGLE_CLASSES",
           "TORSION_CLASSES", "bond_type_label", "bond_type_for", "angle_class_for",
           "torsion_class", "is_broken", "is_collapsed", "COLLAPSED_A", "bond_ok",
           "angle_ok", "torsion_ok", "BOND_AGREEMENT_A", "ANGLE_AGREEMENT_DEG",
           "PLANARITY_AGREEMENT_A", "load_calibration", "apply_calibration"]

# --------------------------------------------------------------------------- #
# What counts as valid                                                        #
# --------------------------------------------------------------------------- #
#
# A measurement passes if **either** clause holds:
#
#   1. it lands inside the reference band for its type, or
#   2. it reproduces the deposited measurement, within the tolerances below.
#
# The second clause is what makes this a ground-truth-referenced check rather than a
# literature-referenced one, and it is the clause that matters. The depositions are the
# standard being predicted against, so a deposited structure has to pass by construction --
# it is its own reference, its deviation is zero, and it satisfies clause 2 trivially. That
# is not the tautology it looks like. It is the point: without it, a model that faithfully
# reproduces 8TOR's declared 1.33 A C-S bond, or the forty-five chains whose amides refine
# at 1.45-1.53 A, is marked wrong for agreeing with the structure it was asked to predict.
# Those chains are real, they are in the benchmark, and the metric has to be forgiving of
# them rather than quietly scoring the deposition's refinement as the model's error.
#
# Clause 1 is what keeps the check from collapsing into "did you copy the answer". A
# prediction that lands on a perfectly ordinary 1.33 A amide passes whether or not the
# deposition put that particular amide at 1.45, so a model is never punished for being more
# chemically correct than the crystal it is being compared to.
#
# The band-only pass rate is still computed and still printed, as a diagnostic rather than
# a verdict. It is what tells you a band is mistyped, and it is what surfaced 8TOR.

#: How close a bond must sit to the deposited one to count as reproducing it. 0.05 A is
#: about the coordinate uncertainty of a well-refined bond, so agreement inside it is
#: agreement to within what the deposition itself knows.
BOND_AGREEMENT_A = 0.05
#: The same, for an angle. 5 degrees is roughly 2.5 sigma on an Engh & Huber restraint.
ANGLE_AGREEMENT_DEG = 5.0
#: The same, for the out-of-plane distance at an sp2 centre.
PLANARITY_AGREEMENT_A = 0.05

#: A heavy-atom pair closer than this is not a short bond. The tightest real one in the
#: benchmark is a C-F at 1.35 A, so anything under 1.25 A is a prediction that fused two
#: atoms rather than one that made a bond.
COLLAPSED_A = 1.25


@dataclass(frozen=True)
class BondType:
    label: str
    ideal: float
    lo: float
    hi: float
    note: str
    source: str = "literature"

    def inside(self, d: float) -> bool:
        return self.lo <= d <= self.hi


@dataclass(frozen=True)
class AngleClass:
    label: str
    ideal: float
    lo: float
    hi: float
    note: str
    source: str = "literature"

    def inside(self, a: float) -> bool:
        return self.lo <= a <= self.hi


@dataclass(frozen=True)
class TorsionClass:
    label: str
    #: The values this torsion is allowed to take, in degrees. More than one because a
    #: peptide bond is trans or cis and both are correct chemistry; a torsion is judged
    #: against whichever target it is nearest.
    targets: tuple[float, ...]
    tolerance: float
    note: str
    signed: bool = False
    source: str = "literature"


# --------------------------------------------------------------------------- #
# Bonds                                                                       #
# --------------------------------------------------------------------------- #

_BONDS = [
    BondType("C-N amide", 1.336, 1.28, 1.40,
             "peptide bond; Engh & Huber 1.329 +/- 0.014, widened for the modified "
             "residues that carry most of this benchmark"),
    BondType("C-N", 1.470, 1.40, 1.55,
             "amine or N-alkyl single bond; the 0.14 A that separates it from the amide "
             "is why the two are never pooled"),
    BondType("C-C", 1.520, 1.44, 1.62, "single bond between at least one sp3 carbon"),
    BondType("C(sp2)-C(sp2)", 1.430, 1.28, 1.58,
             "a bond between two trigonal carbons, which without bond orders covers three "
             "chemistries at once: an alkene staple at 1.32, a conjugated link at 1.45 and "
             "a biaryl at 1.48. Wide because it has to be -- the CCD would separate them "
             "and coordinates alone cannot"),
    BondType("C-O", 1.420, 1.29, 1.50,
             "ether or ester single bond. The low edge is set by the depsipeptides: an "
             "ester's acyl C-O refines to 1.33 A, and a band starting at 1.35 fails every "
             "one of them"),
    BondType("C-S", 1.800, 1.65, 1.92,
             "thioether at 1.81, thioester at 1.78, sulfur in a thiazole or thiophene ring "
             "at 1.71. Wider than a single chemistry needs because without bond orders "
             "those three cannot be told apart, and splitting them by the carbon's "
             "hybridisation was tried and did not separate the modes"),
    BondType("S-S", 2.040, 1.95, 2.13, "disulfide; CSD consensus 2.038"),
    BondType("C-Se", 1.960, 1.87, 2.05, "selenoether"),
    BondType("Se-Se", 2.330, 2.24, 2.42, "diselenide"),
    BondType("N-N", 1.410, 1.32, 1.50, "hydrazide or azo single bond"),
    BondType("N-O", 1.410, 1.32, 1.50, "hydroxylamine or oxime linkage"),
    BondType("N-S", 1.680, 1.58, 1.79, "sulfonamide or sulfenamide"),
    BondType("O-O", 1.470, 1.38, 1.56, "peroxide"),
    BondType("O-P", 1.600, 1.50, 1.70, "phosphate ester"),
    BondType("N-P", 1.680, 1.58, 1.80, "phosphoramidate"),
    BondType("C-P", 1.830, 1.74, 1.93, "phosphonate"),
    BondType("C-B", 1.580, 1.48, 1.68, "boronate"),
    BondType("C-F", 1.350, 1.28, 1.43, "aryl or alkyl fluoride"),
    BondType("C-Cl", 1.740, 1.65, 1.83, "chloride"),
    BondType("C-Br", 1.900, 1.80, 2.00, "bromide"),
    BondType("C-I", 2.100, 1.99, 2.21, "iodide"),
]
BOND_TYPES: dict[str, BondType] = {b.label: b for b in _BONDS}

#: The catch-all, so an element pair nobody anticipated is measured and reported rather
#: than dropped. Its band is wide on purpose and its 'in band' column means nothing; the
#: report names every bond that landed here so the table can be extended.
UNKNOWN_BOND = BondType("other", 1.60, 1.20, 2.40,
                        "element pair with no reference band -- these are listed by name "
                        "in the report so the table can be extended", source="fallback")


def bond_type_label(e1: str, e2: str, amide: bool = False,
                    hyb1: str = "", hyb2: str = "") -> str:
    """The label for one bond: element pair, split further where the split earns its keep.

    Two splits, each because pooling costs a peak. Amide C-N and plain C-N sit 0.14 A
    apart. A bond between two trigonal carbons runs from 1.32 to 1.48 while one involving a
    tetrahedral carbon sits at 1.52. A third split was tried and dropped: separating C-S by
    the carbon's hybridisation does not separate the modes, because a two-coordinate
    carbon's class has to be guessed from its angle and the guess is too noisy to sort a
    1.71 A thiazole from a 1.81 A thioether.

    Both splits are decided from the deposition's own geometry, never the prediction's,
    for the reason given in bonds.py: a model that flattened a tetrahedral carbon must be
    judged against the tetrahedral band, not quietly re-filed under the trigonal one.
    """
    a, b = sorted((e1.upper(), e2.upper()))
    ha = hyb1 if e1.upper() == a else hyb2
    hb = hyb2 if e1.upper() == a else hyb1
    if (a, b) == ("C", "N") and amide:
        return "C-N amide"
    if (a, b) == ("C", "C") and ha == "sp2" and hb == "sp2":
        return "C(sp2)-C(sp2)"
    return f"{a}-{b}"


def bond_type_for(label: str) -> BondType:
    return BOND_TYPES.get(label, replace(UNKNOWN_BOND, label=label))


def bond_ok(kind: str, value: float, reference: float | None = None) -> bool:
    """Is this bond length valid: inside its band, or reproducing the deposited one?"""
    if bond_type_for(kind).inside(value):
        return True
    return reference is not None and abs(value - reference) <= BOND_AGREEMENT_A


def is_broken(bt: BondType, d: float, reference: float | None = None) -> bool:
    """A distance too long to be the bond it is supposed to be.

    Relative to the type rather than a single global cutoff. The fixed 2.5 A that reads as
    obviously broken for a 1.33 A amide is only 0.17 A past a healthy diselenide, and a
    global cutoff would either call good Se-Se bonds broken or let a 2.4 A "amide" through.

    Relative to the deposition as well, where one is given: a bond the depositor modelled
    at 2.25 A is not broken by a model that also puts it at 2.25 A.
    """
    return d > bt.hi + 0.50 and (reference is None or d > reference + 0.50)


def is_collapsed(d: float, reference: float | None = None) -> bool:
    """Two atoms fused rather than bonded, judged against the deposition where there is one."""
    return d < COLLAPSED_A and (reference is None or d < reference - 0.30)


# --------------------------------------------------------------------------- #
# Angles                                                                      #
# --------------------------------------------------------------------------- #

#: Angles named by the atoms at the junction. Checked before the generic vertex rules
#: because these are the ones with a real restraint-library value behind them.
_NAMED_ANGLES = {
    ("CA", "C", "N"): AngleClass("CA-C-N", 116.2, 108.0, 124.0,
                                 "Engh & Huber 116.2 +/- 2.0"),
    ("O", "C", "N"): AngleClass("O-C-N", 122.7, 115.0, 130.0,
                                "Engh & Huber 122.7 +/- 1.6"),
    ("C", "N", "CA"): AngleClass("C-N-CA", 121.7, 113.0, 130.0,
                                 "Engh & Huber 121.7 +/- 1.8"),
    ("CB", "SG", "SG"): AngleClass("CB-SG-SG", 103.8, 94.0, 114.0,
                                   "CSD consensus for a disulfide, 103.8 +/- 1.8"),
}

#: Everything else, from the vertex atom's element and local shape. The shape is decided
#: in the deposition -- see ``geometry_kind`` in bonds.py -- and the same class is then
#: used to judge the prediction, so a model that flattened a tetrahedral centre is scored
#: against the tetrahedral band it was supposed to reproduce instead of being quietly
#: re-classified as a well-behaved sp2 centre.
_VERTEX_ANGLES = {
    ("C", "sp3"): AngleClass("C sp3 vertex", 109.5, 99.0, 120.0, "tetrahedral carbon"),
    ("C", "sp2"): AngleClass("C sp2 vertex", 120.0, 110.0, 130.0, "trigonal planar carbon"),
    ("C", "sp"): AngleClass("C sp vertex", 180.0, 165.0, 180.0, "linear carbon"),
    ("N", "sp3"): AngleClass("N sp3 vertex", 109.5, 99.0, 120.0, "amine nitrogen"),
    ("N", "sp2"): AngleClass("N sp2 vertex", 120.0, 110.0, 130.0,
                             "amide or aromatic nitrogen"),
    ("O", "sp3"): AngleClass("O sp3 vertex", 111.0, 100.0, 122.0, "ether oxygen"),
    ("S", "sp3"): AngleClass("S sp3 vertex", 100.0, 90.0, 112.0,
                             "divalent sulfur; thioether 99-104, disulfide 103.8"),
    ("SE", "sp3"): AngleClass("Se sp3 vertex", 98.0, 88.0, 110.0, "divalent selenium"),
    ("P", "sp3"): AngleClass("P sp3 vertex", 109.5, 99.0, 120.0, "phosphorus"),
}
ANGLE_CLASSES: dict[str, AngleClass] = {
    **{v.label: v for v in _NAMED_ANGLES.values()},
    **{v.label: v for v in _VERTEX_ANGLES.values()},
}
UNKNOWN_ANGLE = AngleClass("other vertex", 109.5, 85.0, 135.0,
                           "vertex element with no reference band", source="fallback")


def angle_ok(label: str, value: float, reference: float | None = None) -> bool:
    """Is this angle valid: inside its band, or reproducing the deposited one?"""
    cls = ANGLE_CLASSES.get(label)
    if cls is None or cls.inside(value):
        return True
    return reference is not None and abs(value - reference) <= ANGLE_AGREEMENT_DEG


def angle_class_for(names: tuple[str, str, str], vertex_element: str,
                    hybridisation: str) -> AngleClass:
    """The band for one angle: by atom names where a restraint value exists, else by shape."""
    key = (names[0], names[1], names[2])
    if key in _NAMED_ANGLES:
        return _NAMED_ANGLES[key]
    if (key[2], key[1], key[0]) in _NAMED_ANGLES:
        return _NAMED_ANGLES[(key[2], key[1], key[0])]
    return _VERTEX_ANGLES.get((vertex_element.upper(), hybridisation), UNKNOWN_ANGLE)


# --------------------------------------------------------------------------- #
# Torsions                                                                    #
# --------------------------------------------------------------------------- #

_TORSIONS = [
    TorsionClass("omega", (180.0, 0.0), 30.0,
                 "the peptide bond is planar: trans at 180, cis at 0. Both targets are "
                 "offered and the torsion is judged against the nearer one, because a cis "
                 "proline is correct chemistry and scoring it against 180 would fail every "
                 "one of them"),
    TorsionClass("disulfide CB-SG-SG-CB", (90.0, -90.0), 40.0,
                 "the S-S bond has a rotation barrier with minima near +/-90; the two "
                 "signs are distinct rotamers, so the sign is kept", signed=True),
    TorsionClass("CA chirality", (122.0, -122.0), 18.0,
                 "improper N-C-CA-CB. Measured across the benchmark's depositions it sits "
                 "at +122 for an L residue and -122 for a D one -- 2RA in 10SB is the "
                 "clearest case, at -122.5 among a chain of +120s. Both signs are offered "
                 "as targets because both are correct chemistry and this benchmark is full "
                 "of D residues; the magnitude checks that the centre is not strained, and "
                 "the sign, compared against the deposition residue by residue, is the "
                 "enantiomer test", signed=True),
]
TORSION_CLASSES: dict[str, TorsionClass] = {t.label: t for t in _TORSIONS}


def torsion_class(label: str) -> TorsionClass | None:
    return TORSION_CLASSES.get(label)


def torsion_ok(label: str, value: float, reference: float | None = None) -> bool:
    """Valid if the torsion is near one of its allowed values, or near the deposited one.

    Planarity is a distance and is compared linearly; every other torsion is an angle on a
    circle, where -179 is two degrees from 180 and not 359.
    """
    from .geometry import circular_deviation

    if label == "amide planarity":
        if abs(value) <= AMIDE_PLANARITY_A:
            return True
        return reference is not None and abs(value - reference) <= PLANARITY_AGREEMENT_A
    tc = TORSION_CLASSES.get(label)
    if tc is None:
        return True
    if min(circular_deviation(value, t) for t in tc.targets) <= tc.tolerance:
        return True
    return (reference is not None
            and circular_deviation(value, reference) <= tc.tolerance)


#: Amide planarity, measured as the carbonyl carbon's distance from the plane of its three
#: substituents. Angstrom rather than degrees so a peptide bond and a macrocyclising amide
#: with different substituents are on the same scale.
AMIDE_PLANARITY_A = 0.10


# --------------------------------------------------------------------------- #
# Calibration against the depositions                                         #
# --------------------------------------------------------------------------- #

def load_calibration(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def apply_calibration(cal: dict) -> None:
    """Replace literature bands with ones measured from the depositions.

    Mutates the module tables in place, and stamps every replaced band with
    ``source="calibrated"`` so the report can say which rows stopped being a claim about
    chemistry and became a claim about this benchmark's refinement.
    """
    for label, band in cal.get("bonds", {}).items():
        old = BOND_TYPES.get(label)
        BOND_TYPES[label] = BondType(
            label, band["ideal"], band["lo"], band["hi"],
            (old.note if old else "") + f"  [calibrated on {band['n']:,} deposited bonds]",
            source="calibrated")
    for label, band in cal.get("angles", {}).items():
        old = ANGLE_CLASSES.get(label)
        ANGLE_CLASSES[label] = AngleClass(
            label, band["ideal"], band["lo"], band["hi"],
            (old.note if old else "") + f"  [calibrated on {band['n']:,} deposited angles]",
            source="calibrated")
        for key, cls in list(_NAMED_ANGLES.items()):
            if cls.label == label:
                _NAMED_ANGLES[key] = ANGLE_CLASSES[label]
        for key, cls in list(_VERTEX_ANGLES.items()):
            if cls.label == label:
                _VERTEX_ANGLES[key] = ANGLE_CLASSES[label]
    for label, band in cal.get("torsions", {}).items():
        old = TORSION_CLASSES.get(label)
        if old is None:
            continue
        TORSION_CLASSES[label] = replace(
            old, tolerance=band["tolerance"],
            note=old.note + f"  [calibrated on {band['n']:,} deposited torsions]",
            source="calibrated")
