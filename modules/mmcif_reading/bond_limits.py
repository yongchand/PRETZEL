"""Whether a predicted pair of heavy atoms is bonded, and what a good bond of that kind
measures. One table, read by every script that scores a co-folding prediction.

Existence and quality are the same question
--------------------------------------------
There is no bright line between "the model built this bond" and "the model built it well" --
both are cuts on the same distance axis, at different stringency. So this module keeps one
reference table, ``BOND_TYPES``, and derives both from it:

* ``analysis/bond_geometry`` uses the bands as-is, to ask whether a bond is
  *well* built and to draw the reference band on its distributions.
* ``check_config_fidelity`` uses the same bands widened by
  ``BOND_SLACK_A``, to ask whether the bond exists at all.

Deriving one from the other is what keeps them from drifting: refine a band and the
existence test follows, and the only thing anyone has to argue about is the slack.

Why the band and not a covalent-radii rule
-------------------------------------------
The earlier version of this test scaled a single window by the sum of the two covalent
radii. That is better than one flat distance -- it at least gives a disulfide a longer
allowance than an amide -- but it cannot express the distinction that matters most here.
An amide C-N and an ordinary C-N have the *same* two elements, so the radii rule hands both
the same window (1.03-1.91 Å), while resonance actually holds the amide 0.14 Å shorter
(1.33 vs 1.47). Amides are 4654 of the 5007 inter-residue bonds in this benchmark, so that
is the dominant case, and the band table splits it on carbonyl character where a radii sum
structurally cannot. The radii rule was also far too generous on the short side of a long
bond: it accepted a "disulfide" down to 1.47 Å against a real 2.03 Å.

Where the slack comes from
---------------------------
Measured, like the bands. Over the 5007 inter-residue bonds the depositions in this
benchmark carry, widening every band by 0.25 Å leaves **6** outside, and all six are
depositions that are wrong rather than bonds the rule is too tight for: four
``ACE.CH3-CYS.SG`` links recorded at 1.33-1.43 Å where a C-S bond is 1.81 Å (the mmCIF names
the wrong acetyl carbon), and two amides refined to 1.65 and 1.82 Å. Tightening to 0.20 Å
also rejects three legitimate long C-S bonds at 2.12-2.14 Å, so 0.25 is the smallest slack
that keeps every real bond.

0.25 Å is a flat pad rather than a proportional one on purpose: it stands for coordinate
error in a predicted structure, which does not scale with how long the bond is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

#: Covalent radii in Å (Cordero et al. 2008). Only used for an element pair the table below
#: does not name; the named types carry measured bands instead.
COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "SI": 1.11,
    "P": 1.07, "S": 1.05, "CL": 1.02, "SE": 1.20, "BR": 1.20, "I": 1.39,
}

#: How far outside its reference band a predicted bond may fall and still count as built.
#: See the module docstring for the calibration; raising it loosens every existence test in
#: the repo at once, which is the point.
BOND_SLACK_A = 0.25

#: Kept for the places that need one number for an axis limit or a guide line rather than a
#: verdict -- the widest bond this benchmark's chemistry makes, rounded up. Never use it to
#: decide whether a bond formed; call ``bond_verdict``.
BOND_BROKEN_A = 2.5


@dataclass(frozen=True)
class BondType:
    """One row of the reference table: what this kind of bond should measure.

    ``lo``/``hi`` bracket what a correctly built bond of this type looks like in a small
    molecule crystal structure. They are deliberately a little wider than the spread a
    refined structure actually shows, because the band is there to say "this is the right
    bond" and not to grade a deposition's refinement.

    ``ideal`` is the single textbook length for the bond -- 1.33 Å for a peptide amide,
    2.04 Å for a disulfide. It is stated outright rather than taken as the midpoint of
    ``lo``/``hi``, because the two are not the same thing and the midpoint is wrong wherever
    the band was widened asymmetrically: ``C–S`` spans 1.70--1.90 Å to admit both an aryl
    C–S at 1.71 Å and a thioether at 1.81 Å, and its midpoint of 1.80 Å is a value no
    particular C–S bond takes. Any plot that wants to mark "what this bond should be" needs
    the textbook number, not an average of a tolerance window.

    Two types have no single ideal length, and ``ideal_is_approximate`` says so: ``C–C``
    covers both a 1.50 Å single bond and a 1.33 Å ring-closing-metathesis olefin (a carbon
    to carbon double bond formed when two side chains are stitched together), and ``C–N
    non-amide`` covers both a 1.47 Å sp³ amine and a 1.40 Å aromatic C–N. The value given is
    the more common of the two in this benchmark.
    """

    label: str
    lo: float
    hi: float
    ideal: float
    note: str
    ideal_is_approximate: bool = False



#: Keyed by the type name `bond_type` returns. Each band brackets the distances that type
#: takes in small-molecule crystallography, widened where the type genuinely covers more
#: than one bond: the linkage chemistry in this benchmark makes a C–C bond that is
#: sometimes an sp³ single bond and sometimes a ring-closing-metathesis olefin, and one
#: band has to admit both because nothing in an mmCIF says which it is (`_struct_conn`
#: records every one of these as ``SING``, olefin staples included).
#:
#: The amide C–N is kept apart from every other C–N because resonance shortens it to
#: 1.33 Å, 0.14 Å below an ordinary C–N single bond -- pooled, the two sharp peaks become
#: one wide smear and neither can be said to be right or wrong.
BOND_TYPES: dict[str, BondType] = {
    "C–N amide":     BondType("C–N amide", 1.29, 1.38, 1.33,
                              "peptide/amide bond, 1.33 Å — resonance-shortened"),
    "C–N non-amide": BondType("C–N non-amide", 1.38, 1.54, 1.47,
                              "C–N single bond: aryl/ring N 1.40 Å, sp³ amine 1.47 Å",
                              ideal_is_approximate=True),
    "C–C":           BondType("C–C", 1.31, 1.61, 1.50,
                              "spans the metathesis olefin staple C=C 1.33 Å and the "
                              "C–C single bond 1.50 Å; the mmCIF calls both SING",
                              ideal_is_approximate=True),
    "C–O":           BondType("C–O", 1.33, 1.48, 1.42,
                              "ether or ester C–O single bond, 1.42 Å"),
    "C–S":           BondType("C–S", 1.70, 1.90, 1.81,
                              "thioether C–S 1.81 Å, aryl or thiazole C–S 1.71 Å"),
    "S–S":           BondType("S–S", 1.95, 2.13, 2.04, "disulfide bridge, 2.04 Å"),
    "N–N":           BondType("N–N", 1.32, 1.48, 1.40,
                              "N–N single bond, hydrazide or triazole"),
    "N–O":           BondType("N–O", 1.33, 1.47, 1.40,
                              "N–O single bond, oxime or hydroxamate"),
    "N–S":           BondType("N–S", 1.62, 1.80, 1.71, "sulfenamide N–S single bond"),
    "O–S":           BondType("O–S", 1.50, 1.70, 1.60, "sulfonate or sulfonamide O–S"),
    "O–P":           BondType("O–P", 1.52, 1.68, 1.60, "phosphate ester O–P"),
    "C–P":           BondType("C–P", 1.75, 1.91, 1.83, "C–P single bond"),
    "B–C":           BondType("B–C", 1.50, 1.66, 1.58, "C–B single bond"),
    "C–Se":          BondType("C–Se", 1.88, 2.02, 1.95, "C–Se single bond, selenoether"),
    "Se–Se":         BondType("Se–Se", 2.25, 2.42, 2.33, "diselenide bridge"),
    "C–Cl":          BondType("C–Cl", 1.70, 1.83, 1.77, "C–Cl single bond"),
}


def fallback_type(e1: str, e2: str) -> BondType:
    """A band for an element pair the table does not name: covalent radii, ±0.09 A."""
    lo, hi = sorted((e1.upper(), e2.upper()))
    r = COVALENT_RADII.get(lo, 1.2) + COVALENT_RADII.get(hi, 1.2)
    return BondType(f"{_cap(lo)}–{_cap(hi)}", round(r - 0.09, 2), round(r + 0.09, 2),
                    round(r, 2),
                    "no reference value; band is the sum of covalent radii ±0.09 Å",
                    ideal_is_approximate=True)


def _cap(e: str) -> str:
    return e[0] + e[1:].lower()


#: Every type any bond was actually given, so a figure can recover a type's band from its
#: label alone -- including the fallback types, which are not in ``BOND_TYPES``.
_SEEN: dict[str, BondType] = {}


def bond_type(e1: str, e2: str, amide: bool) -> BondType:
    """The type of one bond: its element pair, with C–N split on carbonyl character."""
    pair = "–".join(_cap(x) for x in sorted((e1.upper(), e2.upper())))
    if pair == "C–N":
        pair = "C–N amide" if amide else "C–N non-amide"
    bt = BOND_TYPES.get(pair) or fallback_type(e1, e2)
    _SEEN.setdefault(bt.label, bt)
    return bt


def type_for(label: str) -> BondType:
    """The band for a type, by the label the rows carry."""
    return _SEEN.get(label) or BOND_TYPES[label]



def bond_bounds(element1: str, element2: str, amide: bool = False) -> tuple[float, float]:
    """``(shortest, longest)`` distance at which this bond still counts as built."""
    bt = bond_type(element1, element2, amide)
    return bt.lo - BOND_SLACK_A, bt.hi + BOND_SLACK_A


def bond_verdict(distance: float, element1: str, element2: str,
                 amide: bool = False) -> str:
    """``"ok"``, ``"collapsed"`` or ``"stretched"`` for one predicted bond.

    Three values rather than a boolean because the two failures are different findings and
    a caller may well want to report them apart -- ``collapsed`` says the model put two
    atoms through each other, ``stretched`` says it left them unbonded -- even though both
    mean the bond was not built.
    """
    lo, hi = bond_bounds(element1, element2, amide)
    if distance < lo:
        return "collapsed"
    if distance > hi:
        return "stretched"
    return "ok"


def bond_formed(distance: float, element1: str, element2: str,
                amide: bool = False) -> bool:
    """Did the model build this bond. The single question every scorer here shares."""
    return bond_verdict(distance, element1, element2, amide) == "ok"


def carbonyl_in_ccd(ccd, comp_id: str, atom_id: str) -> bool | None:
    """Does this atom of this CCD component carry a double-bonded O or S?

    ``None`` when the CCD does not define the component, so a caller can fall back rather
    than read the answer as "no".
    """
    comp = ccd.component(comp_id) if ccd is not None else None
    if comp is None or not comp.bonds:
        return None
    for b in comp.bonds_of(atom_id):
        other = b.atom_2 if b.atom_1 == atom_id else b.atom_1
        el = next((a.element.upper() for a in comp.atoms if a.atom_id == other), "")
        if el in ("O", "S") and b.order.upper() in ("DOUB", "AROM"):
            return True
    return False


def carbonyl_in_mol(mol, index: int) -> bool:
    """The same question asked of an assembled molecule, as a fallback only.

    Not the primary route, and the reason is a real trap. ``modules/mmcif_reading/mol_assembly`` strips a
    residue's leaving atoms when it makes an inter-residue bond, and for several components
    the CCD flags the *double-bonded* oxygen as the leaving one -- SOQ's CG keeps OD1
    (single) and loses OD2 (double). The assembled molecule then shows no C=O at a carbon
    that is chemically a carbonyl, and five bonds in this benchmark get typed as ordinary
    C-N instead of amide. One of them, 24HR_I's MLE1.N-SOQ11.CG at 1.10 Å, sits inside the
    amide band and outside the non-amide one, so the mistyping invented a failure.

    Use ``carbonyl_in_ccd`` and fall back here only for a component the CCD does not define.
    """
    atom = mol.GetAtomWithIdx(index)
    if atom.GetSymbol().upper() != "C":
        return False
    label = atom.GetPropsAsDict().get("res_label")
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetPropsAsDict().get("res_label") != label:
            continue                        # a different residue: not this carbon's C=O
        if (other.GetSymbol().upper() in ("O", "S")
                and str(bond.GetBondType()) in ("DOUBLE", "AROMATIC")):
            return True
    return False


def is_amide(end1: tuple, end2: tuple, ccd=None,
             mol=None, carbon_index: int | None = None) -> bool:
    """Is this inter-residue bond a C-N amide rather than an ordinary C-N.

    Each end is ``(element, comp_id, atom_id)``. Carbonyl character is read from the CCD's
    bond *order*, not from the C=O distance: several benchmark amides refine their own
    carbonyl past 1.35 Å, and a geometric test files each of them as a plain amine and then
    reports the 1.65 Å amide that follows as well behaved.
    """
    e1, e2 = (end1[0] or "").upper(), (end2[0] or "").upper()
    if {e1, e2} != {"C", "N"}:
        return False
    _, comp, atom = end1 if e1 == "C" else end2
    got = carbonyl_in_ccd(ccd, comp, atom)
    if got is None and mol is not None and carbon_index is not None:
        return carbonyl_in_mol(mol, carbon_index)
    return bool(got)


# --------------------------------------------------------------------------------------
# Ranking mutually exclusive bonds on an over-subscribed atom
# --------------------------------------------------------------------------------------

#: Below this gap in ideal-length deviation, the geometry has not chosen and saying it has
#: would be dressing up a coin flip. 0.05 Å is set from the three cases we have: the margin
#: is 0.136 Å for 9I97-C (informative), 0.004 Å for 9I95-C and 0.006 Å for 9L6B-C. Anything
#: at the scale of the second two is noise — a 2.30 Å X-ray structure does not place a
#: B ≈ 120 Å² sulfur to six thousandths of an Ångström. A case under the margin is promoted
#: to a named decision rather than decided here.
MIN_EVIDENCE_MARGIN_A = 0.05

#: A disulfide closing a ring this small or smaller is rejected on chemistry rather than on
#: geometry. An i,i+2 disulfide is an 8-membered ring, which is strained and rare; i,i+3 is
#: 11-membered and occurs. This is the criterion that makes 9L6B-C's Cys138–Cys140 wrong for
#: a reason rather than by 0.006 Å.
MIN_DISULFIDE_SEPARATION = 3


@dataclass(frozen=True)
class BondEvidence:
    """How well one candidate bond on an over-subscribed atom is evidenced.

    Ordered so that ``min`` is the best-evidenced candidate. The fields are the criteria,
    in priority order, and each is a number rather than a verdict so that the *margin*
    between two candidates is inspectable — which is the whole point, because a margin
    below :data:`MIN_EVIDENCE_MARGIN_A` means the ranking did not really decide.
    """

    #: 0 for a bond the deposition declared, 1 for one inferred from distance. A
    #: declaration is evidence; a distance is an inference.
    inferred: int
    #: 0 normally, 1 for a disulfide closing a ring below MIN_DISULFIDE_SEPARATION. Ranked
    #: above length because it is a statement about chemistry and length is a measurement.
    strained_ring: int
    #: |measured − the type's textbook length|. Replaces "shorter wins", which is
    #: informative in one of this benchmark's three cases, a 0.004 Å coin flip in another,
    #: and in the third picks the candidate *furthest* from the ideal S–S length.
    ideal_deviation: float
    #: 0 when the measured length is inside the type's band, 1 when it is outside. A
    #: candidate nobody would call a real bond of this type loses to one that is, even if
    #: its deviation happens to be smaller.
    outside_band: int
    #: the type's label and the two atom ids, so the order cannot depend on dict iteration
    type_label: str
    atom1: str
    atom2: str

    def sort_key(self) -> tuple:
        return (self.inferred, self.strained_ring, self.outside_band,
                self.ideal_deviation, self.atom1, self.atom2)


def rank_bond_evidence(
    distance: float,
    element1: str,
    element2: str,
    atom1: str,
    atom2: str,
    declared: bool,
    amide: bool = False,
    sequence_separation: int | None = None,
) -> BondEvidence:
    """Score one candidate bond, for the caller to ``min`` over.

    This replaces "declared beats inferred, then shorter wins". The first half of that was
    sound and is kept as :attr:`BondEvidence.inferred`. The second half was not: measured
    against ``BOND_TYPES``, "shortest" and "closest to the type's ideal length" agree for
    9I97-C with a 0.136 Å margin, agree for 9I95-C by 0.004 Å, and *disagree* for 9L6B-C,
    where "shortest" picks the pairing furthest from the ideal S–S length. A criterion that
    carries the decision in one case out of three should not be stated as a rule.

    ``sequence_separation`` is how many residues apart the two ends are, and is only
    meaningful for a disulfide between two polymer residues. Pass ``None`` when it does not
    apply. It exists so 9L6B-C's i,i+2 pairing is rejected for being an 8-membered ring
    rather than by six thousandths of an Ångström.
    """
    bt = bond_type(element1, element2, amide)
    strained = 0
    if {element1.upper(), element2.upper()} == {"S"} and sequence_separation is not None:
        strained = 1 if sequence_separation < MIN_DISULFIDE_SEPARATION else 0
    return BondEvidence(
        inferred=0 if declared else 1,
        strained_ring=strained,
        ideal_deviation=abs(distance - bt.ideal),
        outside_band=0 if bt.lo <= distance <= bt.hi else 1,
        type_label=bt.label,
        atom1=atom1,
        atom2=atom2,
    )


def evidence_margin(candidates: Sequence[BondEvidence]) -> float | None:
    """The gap in ideal-length deviation between the best two candidates.

    ``None`` when there is nothing to compare, or when the best two are separated by a
    criterion that ranks above length — a declaration or a strained ring — in which case
    the decision did not rest on the measurement and the margin is not what to judge it on.
    """
    if len(candidates) < 2:
        return None
    best, second = sorted(candidates, key=lambda c: c.sort_key())[:2]
    if (best.inferred, best.strained_ring, best.outside_band) != \
       (second.inferred, second.strained_ring, second.outside_band):
        return None
    return abs(second.ideal_deviation - best.ideal_deviation)


def decides_by_geometry(candidates: Sequence[BondEvidence]) -> bool:
    """Did the ranking actually decide, or is this a case for a named decision?

    False when the best two candidates are separated only by a length difference below
    :data:`MIN_EVIDENCE_MARGIN_A`. A caller getting False should promote the case to the
    edge-case catalogue's tier 4 and name the chain, rather than let a coin flip look like
    a rule.
    """
    margin = evidence_margin(candidates)
    return margin is None or margin >= MIN_EVIDENCE_MARGIN_A
