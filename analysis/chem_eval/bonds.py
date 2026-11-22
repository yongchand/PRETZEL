"""Perceiving the bond graph, and typing every atom in it -- from the deposition, once.

The evaluators are told not to consult the CCD, which removes bond orders from the picture.
Everything downstream that would have read an order has to be recovered from geometry
instead, and this module is where that happens:

* a **bond** is a heavy-atom pair inside the covalent-radius sum plus a tolerance;
* an **amide** is a C-N bond whose carbon carries an O within 1.32 A or an S within 1.75 A,
  i.e. a carbonyl carbon, which is the coordinate test the reference script used as its
  fallback and is now the only test available;
* a **hybridisation** is read off the local shape: a three-coordinate centre whose vertex
  sits within 0.25 A of its substituents' plane is trigonal, a four-coordinate one is
  tetrahedral.

All three are decided in the **deposited** structure and then applied unchanged to the
prediction. This is the single most important choice in the package and it is what keeps
the comparison honest. Perceive separately in each and a model that pulled a peptide bond
to 4 A is found to have no bond there at all, so it is never measured and never counted
against it; flatten a tetrahedral carbon and it is quietly re-typed as a trigonal one and
scored against the 120-degree band it now happens to satisfy. Typing from the deposition
means the prediction is always answering the question the deposition asked.

Two-coordinate carbon and nitrogen are the one case geometry cannot settle from the graph
alone -- an aromatic CH and an aliphatic CH2 both have two heavy neighbours, and telling
them apart needs the bond order that is not available. For those the class is taken from
the deposited angle, bucketed to the nearest of 109.5, 120 and 180 degrees. That makes the
check tautological for those vertices *in the deposition* and still meaningful for the
prediction, which is the honest trade; a deposited angle more than 20 degrees from all
three targets is left unassigned and named in the report rather than forced into a bucket.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .elements import METALS, bonded
from .reference import bond_type_label
from .geometry import angle as angle_deg
from .geometry import out_of_plane
from .structure import Residue, ResidueKey, Structure

__all__ = ["AtomRef", "Bond", "BondGraph", "perceive", "CARBONYL_O_A", "CARBONYL_S_A"]

#: A carbon is a carbonyl carbon when an oxygen of its own residue is this close. C=O is
#: 1.23 A and C-O single is 1.43 A, so 1.32 A splits them with room on both sides. The
#: reference script recorded why this is only ever a fallback there and is unavoidable
#: here: it is a statement about refinement as much as about chemistry, and a handful of
#: real amides refine their C=O past it. Those are named in the report.
CARBONYL_O_A = 1.32
#: The same test for a thiocarbonyl: C=S is 1.68 A, C-S single is 1.81 A.
CARBONYL_S_A = 1.75

#: How far a three-coordinate vertex may sit off its substituents' plane and still be
#: called trigonal. A planar amide nitrogen is under 0.05 A; a tetrahedral carbon with one
#: hydrogen is around 0.5 A. 0.25 A is the empty middle.
PLANAR_A = 0.25

#: Bucketing targets for a two-coordinate carbon or nitrogen, and how far the deposited
#: angle may be from one before the vertex is left unassigned.
_BUCKETS = ((109.5, "sp3"), (120.0, "sp2"), (180.0, "sp"))
_BUCKET_TOLERANCE = 20.0

AtomRef = tuple[ResidueKey, str]


@dataclass(frozen=True)
class Bond:
    a1: AtomRef
    a2: AtomRef
    e1: str
    e2: str
    length: float
    intra: bool
    #: backbone | covale | disulf | metalc | perceived
    source: str
    amide: bool
    #: The reference-band label this bond is judged against, decided from the deposition.
    kind: str = ""

    @property
    def atoms(self) -> tuple[AtomRef, AtomRef]:
        return (self.a1, self.a2)


class BondGraph:
    """Every heavy-atom bond among a chosen set of residues, plus the typing of each atom.

    Built once from the deposition. ``hybridisation`` and ``is_carbonyl`` are the typing the
    prediction inherits; ``bonds`` is the list of atom-name pairs it is asked to reproduce.
    """

    def __init__(self, structure: Structure, residues: list[Residue]) -> None:
        self.structure = structure
        self.residues = residues
        self.by_key: dict[ResidueKey, Residue] = {r.key: r for r in residues}
        self.bonds: list[Bond] = []
        self.neighbours: dict[AtomRef, set[AtomRef]] = defaultdict(set)
        self._hyb: dict[AtomRef, str] = {}
        self._carbonyl: dict[AtomRef, bool] = {}
        self.unassigned: list[AtomRef] = []
        self._build()

    # -- construction ------------------------------------------------------- #

    def _build(self) -> None:
        entries = []
        for r in self.residues:
            for name, atom in r.atoms.items():
                entries.append((r.key, name, atom.element, atom.xyz))
        coords = np.array([e[3] for e in entries]) if entries else np.zeros((0, 3))

        # Peptides are small enough that the all-pairs distance matrix is the cheapest
        # correct thing; a 300-atom chain is 90k floats.
        if len(entries) > 1:
            d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
            iu = np.triu_indices(len(entries), k=1)
            for i, j in zip(*iu):
                dist = float(d[i, j])
                if dist > 3.0:                       # nothing covalent is this long
                    continue
                k1, n1, e1, _ = entries[i]
                k2, n2, e2, _ = entries[j]
                if e1 in METALS or e2 in METALS:
                    continue                         # coordination, not a covalent bond
                if not bonded(e1, e2, dist):
                    continue
                self._add(k1, n1, e1, k2, n2, e2, dist)

        # A link the depositor declared is a bond even where the covalent-radius test
        # refuses it. Perceiving in the deposition is the rule everything here rests on,
        # and the depositor had the density where this has only coordinates -- overriding
        # them on a geometry that looks wrong is the selective trust the rule exists to
        # prevent. Clause 2 already handles the consequence: an unusual deposited bond is
        # its own reference, so a model reproducing it passes.
        #
        # One bond in this benchmark: 9B0Z_F's CYS359.SG-CYS373.SG disulfide, declared in
        # struct_conn and refining to 2.934 A. Dropping it removed that chain's only
        # macrocycle, so the chain was scored '-' for ring closure and its three models
        # with clean backbones scored O on bonds and angles they had never been asked for.
        pos = {(k, n): (e, xyz) for k, n, e, xyz in entries}
        have = {frozenset((b.a1, b.a2)) for b in self.bonds}
        for link in self.structure.links:
            if link.kind == "metalc":
                continue                         # coordination, not a covalent bond
            p1, p2 = (link.key1, link.atom1), (link.key2, link.atom2)
            if p1 not in pos or p2 not in pos or frozenset((p1, p2)) in have:
                continue
            (e1, x1), (e2, x2) = pos[p1], pos[p2]
            if e1 in METALS or e2 in METALS:
                continue
            self._add(p1[0], p1[1], e1, p2[0], p2[1], e2,
                      float(np.linalg.norm(np.array(x1) - np.array(x2))))

        for b in self.bonds:
            self.neighbours[b.a1].add(b.a2)
            self.neighbours[b.a2].add(b.a1)
        self._type_atoms()
        # Amide and hybridisation typing both need the atom pass above, so labelling the
        # bonds is a second sweep rather than part of construction.
        self.bonds = [self._label(b) for b in self.bonds]

    def _add(self, k1, n1, e1, k2, n2, e2, dist) -> None:
        intra = k1 == k2
        source = "intra" if intra else self._inter_source(k1, n1, k2, n2, e1, e2)
        self.bonds.append(Bond((k1, n1), (k2, n2), e1, e2, dist, intra, source, False))

    def _inter_source(self, k1, n1, k2, n2, e1, e2) -> str:
        """Who asked for this bond: the sequence, the depositor, or nobody.

        The split the reference script drew, and worth keeping: a backbone bond is one a
        model makes out of the chain it was handed, a declared bond is one that had to be
        named atom by atom in the config, and a model can be good at one and not the other.
        """
        declared = self.structure.declared_kind(k1, n1, k2, n2)
        r1, r2 = self.by_key[k1], self.by_key[k2]
        if {e1, e2} == {"C", "N"} and {n1, n2} == {"C", "N"} \
                and self.structure.adjacent_in_chain(r1, r2):
            return "backbone"
        return declared or "perceived"

    def _label(self, b: Bond) -> Bond:
        amide = False
        if {b.e1, b.e2} == {"C", "N"}:
            amide = self.is_carbonyl(b.a1 if b.e1 == "C" else b.a2)
        kind = bond_type_label(b.e1, b.e2, amide,
                               self.hybridisation(b.a1), self.hybridisation(b.a2))
        return Bond(b.a1, b.a2, b.e1, b.e2, b.length, b.intra, b.source, amide, kind)

    # -- typing ------------------------------------------------------------- #

    def _type_atoms(self) -> None:
        # Hybridisation first: the carbonyl test consults it, because a planar carbon
        # carrying an oxygen is a carbonyl carbon whatever length that C=O refined to.
        for r in self.residues:
            for name, atom in r.atoms.items():
                ref = (r.key, name)
                self._hyb[ref] = self._hybridisation(ref, atom.element)
        for r in self.residues:
            for name, atom in r.atoms.items():
                ref = (r.key, name)
                self._carbonyl[ref] = self._carbonyl_test(ref, atom.element)

    def _carbonyl_test(self, ref: AtomRef, element: str) -> bool:
        """Does this carbon carry a double-bonded O or S?

        Two ways to say yes, and the second one matters. The first is the distance test the
        reference script used: an O within 1.32 A or an S within 1.75 A is a double bond,
        because C=O is 1.23 and C-O single is 1.43. The second catches what that test
        misses -- a *planar* carbon with an oxygen on it is a carbonyl carbon however long
        the C=O happens to have refined. Five benchmark amides push their C=O past 1.35 A,
        one of them to 1.45 A, and on distance alone every one of them is filed as a plain
        C-N single bond, which then reports a 1.65 A amide as a well-behaved amine instead
        of the outlier it is.
        """
        if element != "C":
            return False
        here = self.xyz(ref)
        planar = self._hyb.get(ref) == "sp2"
        for nb in self.neighbours.get(ref, ()):
            nb_el = self.element(nb)
            if nb_el not in ("O", "S"):
                continue
            limit = CARBONYL_O_A if nb_el == "O" else CARBONYL_S_A
            if float(np.linalg.norm(here - self.xyz(nb))) <= limit or planar:
                return True
        return False

    def _hybridisation(self, ref: AtomRef, element: str) -> str:
        nbs = sorted(self.neighbours.get(ref, ()))
        if len(nbs) >= 4:
            return "sp3"
        if len(nbs) == 3:
            oop = out_of_plane(self.xyz(ref), *(self.xyz(n) for n in nbs))
            return "sp2" if oop <= PLANAR_A else "sp3"
        if len(nbs) == 2:
            if element in ("O", "S", "SE"):
                return "sp3"                      # divalent chalcogen, bent either way
            a = angle_deg(self.xyz(nbs[0]), self.xyz(ref), self.xyz(nbs[1]))
            target, label = min(_BUCKETS, key=lambda t: abs(a - t[0]))
            if abs(a - target) > _BUCKET_TOLERANCE:
                self.unassigned.append(ref)
                return "unassigned"
            return label
        return "terminal"

    # -- queries ------------------------------------------------------------ #

    def xyz(self, ref: AtomRef):
        return self.by_key[ref[0]].xyz(ref[1])

    def element(self, ref: AtomRef) -> str:
        return self.by_key[ref[0]].atoms[ref[1]].element

    def name(self, ref: AtomRef) -> str:
        return ref[1]

    def residue(self, ref: AtomRef) -> Residue:
        return self.by_key[ref[0]]

    def hybridisation(self, ref: AtomRef) -> str:
        return self._hyb.get(ref, "terminal")

    def is_carbonyl(self, ref: AtomRef) -> bool:
        return self._carbonyl.get(ref, False)

    @property
    def inter_bonds(self) -> list[Bond]:
        return [b for b in self.bonds if not b.intra]

    @property
    def intra_bonds(self) -> list[Bond]:
        return [b for b in self.bonds if b.intra]


def perceive(structure: Structure, residues: list[Residue]) -> BondGraph:
    return BondGraph(structure, residues)
