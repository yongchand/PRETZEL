"""Reading a deposited structure or a prediction into one shape both evaluators can use.

gemmi does the parsing; this module does the two things gemmi deliberately leaves to the
caller. It picks one position per atom where the depositor modelled several, and it decides
which residues are the thing being evaluated.

**Alternate locations.** A deposited side chain with two conformers has two sets of
coordinates for the same atom name, and a prediction has one. Measuring the deposition's A
conformer against the prediction is a choice, so it is made once, here, and made the same
way everywhere: highest occupancy wins, ties go to the alphabetically first altloc. The
count of atoms where this mattered is reported, because a chain with many alternates is one
whose ground truth is less certain than the single number the table shows.

**Hydrogens.** Dropped on read. No prediction in the benchmark has any, and a bond list
that contains them would be measurable in the deposition and not in the prediction, which
is the one asymmetry these evaluators exist to avoid.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

from .elements import HYDROGEN

__all__ = ["Atom", "Residue", "Link", "Structure", "read_structure", "WATERS"]

#: Residue names that are solvent, not chemistry. Dropped before anything is perceived, so
#: a water 2.6 A from a carbonyl never becomes a bond.
WATERS = {"HOH", "DOD", "WAT", "H2O", "SOL"}

ResidueKey = tuple[str, int, str]


@dataclass
class Atom:
    name: str
    element: str
    xyz: np.ndarray
    occupancy: float = 1.0
    altloc: str = ""


@dataclass
class Residue:
    chain: str
    seqid: int
    icode: str
    comp_id: str
    index: int                       # position in the file, for adjacency
    atoms: dict[str, Atom] = field(default_factory=dict)

    @property
    def key(self) -> ResidueKey:
        return (self.chain, self.seqid, self.icode)

    @property
    def label(self) -> str:
        return f"{self.comp_id}{self.seqid}{self.icode.strip()}"

    def xyz(self, atom_name: str):
        a = self.atoms.get(atom_name)
        return None if a is None else a.xyz


@dataclass(frozen=True)
class Link:
    """A connection the depositor declared, in ``_struct_conn`` or a PDB LINK/SSBOND."""
    key1: ResidueKey
    atom1: str
    key2: ResidueKey
    atom2: str
    kind: str                        # covale | disulf | metalc | ...


@dataclass
class Structure:
    path: Path
    residues: list[Residue]
    links: list[Link]
    #: Atom names whose alternate locations were collapsed, per residue key.
    alternates: Counter = field(default_factory=Counter)
    dropped_hydrogens: int = 0

    def __post_init__(self) -> None:
        self.by_key = {r.key: r for r in self.residues}
        self._link_index: dict[frozenset, str] = {}
        for ln in self.links:
            self._link_index[frozenset(((ln.key1, ln.atom1), (ln.key2, ln.atom2)))] = ln.kind

    def declared_kind(self, k1: ResidueKey, a1: str, k2: ResidueKey, a2: str) -> str | None:
        """How the depositor recorded this bond, if they recorded it at all."""
        return self._link_index.get(frozenset(((k1, a1), (k2, a2))))

    def chain_residues(self, chain: str) -> list[Residue]:
        return [r for r in self.residues if r.chain == chain]

    def adjacent_in_chain(self, r1: Residue, r2: Residue) -> bool:
        """Consecutive residues of one chain -- the bond a model gets from the sequence.

        Adjacency is by position in the file rather than by sequence number, because a
        residue numbered 100A between 100 and 101 is adjacent to both and a numeric
        difference of one would miss it.
        """
        return r1.chain == r2.chain and abs(r1.index - r2.index) == 1


def _pick_altloc(gemmi_residue) -> tuple[dict[str, Atom], int, int]:
    """One position per atom name: highest occupancy, then alphabetically first altloc."""
    best: dict[str, Atom] = {}
    collapsed = 0
    hydrogens = 0
    for a in gemmi_residue:
        el = a.element.name.upper()
        if el in HYDROGEN:
            hydrogens += 1
            continue
        cand = Atom(a.name, el, np.array([a.pos.x, a.pos.y, a.pos.z], float),
                    float(a.occ), a.altloc or "")
        have = best.get(a.name)
        if have is None:
            best[a.name] = cand
            continue
        collapsed += 1
        if (cand.occupancy, have.altloc or "~") > (have.occupancy, cand.altloc or "~"):
            best[a.name] = cand
    return best, collapsed, hydrogens


_KIND = {
    gemmi.ConnectionType.Covale: "covale",
    gemmi.ConnectionType.Disulf: "disulf",
    gemmi.ConnectionType.MetalC: "metalc",
    gemmi.ConnectionType.Hydrog: "hydrog",
    gemmi.ConnectionType.Unknown: "unknown",
}


def read_structure(path: str | Path, model: int = 0) -> Structure:
    """Read one mmCIF or PDB file. Waters and hydrogens are dropped; altlocs collapsed."""
    path = Path(path)
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    if not len(st):
        raise ValueError(f"{path}: no models")
    md = st[model]

    residues: list[Residue] = []
    alternates: Counter = Counter()
    dropped_h = 0
    index = 0
    for chain in md:
        for res in chain:
            if res.name.upper() in WATERS:
                continue
            atoms, collapsed, n_h = _pick_altloc(res)
            dropped_h += n_h
            if not atoms:
                continue
            r = Residue(chain=chain.name, seqid=res.seqid.num,
                        icode=(res.seqid.icode or "").strip(), comp_id=res.name,
                        index=index, atoms=atoms)
            if collapsed:
                alternates[r.key] = collapsed
            residues.append(r)
            index += 1

    keys = {r.key for r in residues}
    links: list[Link] = []
    for c in st.connections:
        if c.type == gemmi.ConnectionType.Hydrog:
            continue
        if c.asu == gemmi.Asu.Different:          # a crystal contact, not a molecule
            continue
        k1 = (c.partner1.chain_name, c.partner1.res_id.seqid.num,
              (c.partner1.res_id.seqid.icode or "").strip())
        k2 = (c.partner2.chain_name, c.partner2.res_id.seqid.num,
              (c.partner2.res_id.seqid.icode or "").strip())
        if k1 not in keys or k2 not in keys:
            continue
        links.append(Link(k1, c.partner1.atom_name, k2, c.partner2.atom_name,
                          _KIND.get(c.type, "unknown")))

    return Structure(path=path, residues=residues, links=links,
                     alternates=alternates, dropped_hydrogens=dropped_h)
