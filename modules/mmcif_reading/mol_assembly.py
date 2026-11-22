"""Shared primitives for assembling a multi-residue molecule into one RDKit ``Mol``.

Both directions of the peptide comparison -- "residues observed in an mmCIF" and
"residues implied by a Protenix config" -- reduce to the same problem: take a list of
residues (each a CCD code plus, optionally, a restricted atom set and coordinates),
take a list of inter-residue bonds, and produce a single connected molecule whose
canonical SMILES can be compared.  Doing it through one code path is what makes the two
SMILES strings comparable at all.

A CCD component is the *free* monomer: TRP carries ``OXT``/``HXT``, SIN carries two 
carboxylic ``O2``/``O4``, KZ0 carries three ``CL`` arms.  When a residue is linked 
those atoms leave.  ``_chem_comp_atom.pdbx_leaving_atom_flag`` marks them, and 
:func:`assemble` uses it via a deterministic "make room" rule (see:func:`_make_room`) 
rather than trying to reason about valences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from rdkit.Geometry import Point3D

from modules.mmcif_reading.bond_limits import (
    MIN_EVIDENCE_MARGIN_A,
    decides_by_geometry,
    evidence_margin,
    rank_bond_evidence,
)
from modules.mmcif_reading.ccd_library import (
    BOND_ORDER_MAP,
    CCDLibrary,
    canonical_smiles,
    element_to_atomic_num,
    sanitize_mol,
)

__all__ = [
    "ResidueSpec",
    "InterBond",
    "Assembly",
    "assemble",
    "canonical_smiles",
]


@dataclass
class ResidueSpec:
    """One residue to place into the assembled molecule.

    ``key``        unique, hashable residue identifier (used by :class:`InterBond`)
    ``ccd_code``   CCD code used to look up atoms and intra-residue bonds
    ``label``      human-readable tag for reports, e.g. ``"TRP/12"``
    ``only_atoms`` if given, restrict to these CCD atom ids -- this is how the mmCIF side
                   reproduces exactly the atoms that were modelled.  ``None`` means "use
                   the whole CCD definition", which is what the config side wants.
    ``coords``     atom_id -> (x, y, z); overrides the CCD ideal coordinates.  Supplying
                   the mmCIF coordinates is what lets stereochemistry be read from the
                   experimental structure rather than from the idealised monomer.
    ``elements``   atom_id -> element symbol; only needed for residues whose CCD is
                   unavailable, where the mmCIF is the sole source of element identity.
    ``drop_atoms`` atom ids to leave out even though the CCD defines them, together with
                   any hydrogens hanging off them.  Used to build a variant without the
                   C-terminal ``OXT``, so a chain terminus that an experiment did not
                   model can be compared against without inventing atoms.
    """

    key: Hashable
    ccd_code: str
    label: str = ""
    only_atoms: Optional[Set[str]] = None
    coords: Optional[Dict[str, Tuple[float, float, float]]] = None
    elements: Optional[Dict[str, str]] = None
    drop_atoms: Optional[Set[str]] = None

    def __post_init__(self) -> None:
        if not self.label:
            self.label = f"{self.ccd_code}/{self.key}"


@dataclass
class InterBond:
    """A bond between two residues (or between two atoms of one residue, e.g. a staple)."""

    res1: Hashable
    atom1: str
    res2: Hashable
    atom2: str
    order: str = "SING"
    source: str = ""

    def as_tuple(self) -> Tuple:
        return (self.res1, self.atom1, self.res2, self.atom2)


@dataclass
class Assembly:
    """Result of :func:`assemble`."""

    mol: Optional[Chem.Mol] = None
    atom_index: Dict[Tuple[Hashable, str], int] = field(default_factory=dict)
    residues: List[ResidueSpec] = field(default_factory=list)
    #: residues whose CCD was not in components.cif and were built from coordinates alone
    ccd_missing: List[str] = field(default_factory=list)
    #: residues built with distance-perceived connectivity (bond orders not authoritative)
    perceived_connectivity: List[str] = field(default_factory=list)
    #: inter-residue bonds that could not be applied, with a reason
    unresolved_bonds: List[Tuple[InterBond, str]] = field(default_factory=list)
    #: atoms deleted to make room for linkage, as "LABEL.ATOM(reason)"
    deleted_atoms: List[str] = field(default_factory=list)
    #: (residue key, atom id) whose hydrogen was replaced by an inter-residue bond.
    #: If such an atom is a stereocentre its configuration is *not* determined by the
    #: inputs -- nothing says which face the incoming bond attacked -- so a stereo
    #: difference there is a limit of the specification, not an error in it.
    hydrogen_replaced: Set[Tuple[Hashable, str]] = field(default_factory=set)
    #: atoms asked to take more bonds than they can hold, with nothing left to displace.
    #: Always a defect in the inputs -- two sources both claiming the same valence slot.
    overvalent_atoms: List[str] = field(default_factory=list)
    #: over-subscribed atoms where the evidence did not separate the candidates, so the
    #: surviving bond was an arbitrary pick. These are the tier 4 promotions: a case here
    #: needs a named decision, not a rule.
    arbitrary_bond_choices: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.mol is not None

    @property
    def bond_orders_authoritative(self) -> bool:
        """False when any residue's connectivity was distance-perceived."""
        return not self.perceived_connectivity

    def smiles(self, stereo: bool = True) -> Optional[str]:
        return canonical_smiles(self.mol, stereo=stereo)

    def num_fragments(self) -> int:
        if self.mol is None:
            return 0
        return len(Chem.GetMolFrags(self.mol))


# --------------------------------------------------------------------------------------
# linkage: the "make room" rule
# --------------------------------------------------------------------------------------


def _hydrogens_on(rw: Chem.RWMol, idx: int) -> List[int]:
    return [
        n.GetIdx()
        for n in rw.GetAtomWithIdx(idx).GetNeighbors()
        if n.GetAtomicNum() == 1
    ]


def _is_leaving(rw: Chem.RWMol, idx: int) -> bool:
    a = rw.GetAtomWithIdx(idx)
    return a.HasProp("ccd_leaving") and a.GetBoolProp("ccd_leaving")


#: Nominal bonding capacity per element, as a function of formal charge.  These are the
#: *neutral monomer* capacities, deliberately tight (S is 2, not 6) so that linking a
#: thiol correctly consumes its hydrogen; genuine hypervalency is handled by taking the
#: atom's already-present valence into account in :func:`_slots_needed`.
def _nominal_cap(atom: Chem.Atom) -> Optional[int]:
    z, q = atom.GetAtomicNum(), atom.GetFormalCharge()
    if z == 1:
        return 1
    if z == 5:  # boron gains a slot when negative (borate)
        return 3 - q
    if z == 6:
        return 4 - abs(q)
    if z in (7, 15):  # N, P: positive charge adds a slot (ammonium, phosphonium)
        return 3 + q
    if z in (8,):
        return 2 + q
    if z in (16, 34):  # S, Se as divalent thiol/thioether
        return 2 + q
    if z == 14:
        return 4
    if z in (9, 17, 35, 53):
        return 1
    return None  # metals and everything else: never make room


def _explicit_valence(rw: Chem.RWMol, idx: int, doomed: Set[int]) -> float:
    total = 0.0
    for bond in rw.GetAtomWithIdx(idx).GetBonds():
        other = bond.GetOtherAtomIdx(idx)
        if other in doomed:
            continue
        total += bond.GetBondTypeAsDouble()
    return total


def _slots_needed(rw: Chem.RWMol, idx: int, n_new: int, doomed: Set[int]) -> int:
    """How many existing bonds must go before ``idx`` can take ``n_new`` more.

    Zero for an atom that already has room -- which is the normal case on the mmCIF side,
    where the leaving atoms were never modelled in the first place.  An atom whose CCD
    definition is already hypervalent for its element (a sulfone S, a phosphate P) is
    measured against its own valence rather than the nominal cap.
    """
    atom = rw.GetAtomWithIdx(idx)
    nominal = _nominal_cap(atom)
    if nominal is None:
        return 0
    current = _explicit_valence(rw, idx, doomed)
    cap = max(float(nominal), current)
    return max(0, int(round(current + n_new - cap)))


def _is_terminal_single(rw: Chem.RWMol, idx: int, parent: int) -> bool:
    """True when ``idx`` hangs off ``parent`` by a single bond and nothing else heavy."""
    bond = rw.GetBondBetweenAtoms(idx, parent)
    if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
        return False
    heavy = [n.GetIdx() for n in rw.GetAtomWithIdx(idx).GetNeighbors() if n.GetAtomicNum() > 1]
    return heavy == [parent]


def _is_displaceable_heavy(rw: Chem.RWMol, idx: int, parent: int) -> bool:
    """A leaving-flagged heavy atom that can actually be displaced by a new bond.

    The single-bond and terminal tests are not belt-and-braces.  Some components flag more
    than one heavy atom as leaving: BB8 marks both its carbonyl ``O`` and its ``OXT``.  Only
    ``OXT`` can leave -- deleting the double-bonded carbonyl oxygen turns an amide into an
    amine and quietly corrupts the molecule.
    """
    return (
        _is_leaving(rw, idx)
        and rw.GetAtomWithIdx(idx).GetAtomicNum() > 1
        and _is_terminal_single(rw, idx, parent)
    )


def _is_hydroxyl(rw: Chem.RWMol, idx: int, parent: int) -> bool:
    """True for an -OH oxygen whose only heavy neighbour is ``parent``.

    Restricted to carbon and phosphorus parents.  A sulfur oxyacid keeps its oxygens and
    simply expands its valence instead -- 8VJP's sulfinic acid A1AJE holds on to ``ODT``.
    """
    if rw.GetAtomWithIdx(parent).GetAtomicNum() not in (6, 15):
        return False
    if rw.GetAtomWithIdx(idx).GetAtomicNum() != 8:
        return False
    return _is_terminal_single(rw, idx, parent)


def _make_room(
    rw: Chem.RWMol,
    idx: int,
    n_new_bonds: int,
    label: str,
    doomed: Set[int],
    deleted_log: List[str],
    h_replaced: Optional[Set[int]] = None,
    overvalent: Optional[List[str]] = None,
) -> None:
    """Mark atoms for deletion so ``idx`` can accept ``n_new_bonds`` more bonds.

    Nothing happens unless the new bonds would actually over-subscribe the atom (see
    :func:`_slots_needed`), so this is a no-op for an mmCIF residue whose leaving atoms
    were never modelled, and does real work for a CCD residue that still carries them.

    When room is needed, atoms are given up in a deterministic priority order chosen to
    reproduce PDB linkage semantics:

      1. a leaving-flagged heavy neighbour   (TRP ``OXT``, SIN ``O2``/``O4``, KZ0 ``CL1``)
      2. a leaving-flagged hydrogen          (backbone ``H2`` on N)
      3. a hydroxyl oxygen                   (carboxylic -OH not flagged as leaving)
      4. any hydrogen                        (Cys ``HG``, a methyl H on an unflagged linker)

    Deleting a heavy atom cascades to the hydrogens attached to it, so no orphan H is
    left behind.  Only as many atoms as needed are released, and if the tiers cannot
    supply enough the shortfall is recorded rather than hidden -- that residue is
    genuinely over-bonded and the caller should know.
    """
    budget = _slots_needed(rw, idx, n_new_bonds, doomed)
    if budget <= 0:
        return
    atom = rw.GetAtomWithIdx(idx)
    neighbours = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in doomed]

    tiers: List[Tuple[str, List[int]]] = [
        ("leaving-heavy", [n for n in neighbours if _is_displaceable_heavy(rw, n, idx)]),
        ("leaving-H", [n for n in neighbours if _is_leaving(rw, n) and rw.GetAtomWithIdx(n).GetAtomicNum() == 1]),
        ("hydroxyl", [n for n in neighbours if _is_hydroxyl(rw, n, idx)]),
        ("hydrogen", [n for n in neighbours if rw.GetAtomWithIdx(n).GetAtomicNum() == 1]),
    ]

    # Order candidates by chemistry, not by the order the CCD happened to list its atoms:
    # oxygen first (it is the leaving atom of a carboxyl or phosphate), then by atom name so
    # the choice is reproducible.  The leaving amine hydrogen is named 'H2' in ALA and CYS
    # but plain 'H' in PRO, HYP and 3WX, so its name can never be hard-coded either.
    def rank(n: int) -> Tuple[int, str]:
        atom = rw.GetAtomWithIdx(n)
        return (0 if atom.GetAtomicNum() == 8 else 1, _atom_id(rw, n))

    for tier_name, candidates in tiers:
        for cand in sorted(candidates, key=rank):
            if budget <= 0:
                return
            if cand in doomed:
                continue
            doomed.add(cand)
            aid = _atom_id(rw, cand)
            deleted_log.append(f"{label}.{aid}({tier_name})")
            if h_replaced is not None and tier_name in ("leaving-H", "hydrogen"):
                h_replaced.add(idx)
            # cascade: hydrogens hanging off a deleted heavy atom must go too
            if rw.GetAtomWithIdx(cand).GetAtomicNum() > 1:
                for h in _hydrogens_on(rw, cand):
                    if h not in doomed:
                        doomed.add(h)
                        deleted_log.append(f"{label}.{_atom_id(rw, h)}(cascade)")
            budget -= 1
    if budget > 0 and overvalent is not None:
        overvalent.append(
            f"{label}: {budget} bond(s) too many -- nothing left to displace"
        )


def _bond_evidence(
    rw: Chem.RWMol,
    entry: Tuple["InterBond", int, int],
    conf_positions: Sequence[Tuple[float, float, float]],
    have_coords: bool,
):
    """How well evidenced one candidate bond on an over-subscribed atom is.

    The criteria and their order live in ``bond_limits.rank_bond_evidence``, beside the
    reference table they are measured against. This function's whole job is to pull the
    four inputs that ranking needs out of the RDKit molecule: the measured length, the two
    elements, whether the deposition declared the bond, and -- for a disulfide -- how far
    apart in sequence its two ends are.

    Sequence separation comes from the residues' author numbering, which is what
    ``InterBond`` carries. It is only consulted for an S-S bond, where an i,i+2 pairing is
    an 8-membered ring and rejectable on chemistry. For anything else it is None.
    """
    bond, i, j = entry
    a, b = rw.GetAtomWithIdx(i), rw.GetAtomWithIdx(j)
    e1, e2 = a.GetSymbol().upper(), b.GetSymbol().upper()
    distance = (math.dist(conf_positions[i], conf_positions[j])
                if have_coords else float("inf"))
    declared = (bond.source or "").strip().lower() != "distance"

    separation = None
    if {e1, e2} == {"S"}:
        separation = _sequence_separation(bond)

    return rank_bond_evidence(
        distance=distance, element1=e1, element2=e2,
        atom1=_atom_id(rw, i), atom2=_atom_id(rw, j),
        declared=declared, amide=False, sequence_separation=separation,
    )


def _sequence_separation(bond: "InterBond") -> Optional[int]:
    """How many residues apart the bond's two ends are, or ``None`` if unanswerable.

    ``InterBond`` keys residues as ``(label_asym_id, auth_seq_id, ins_code)``, so the
    author numbering is what is available. Returns ``None`` when either end has no numeric
    position (a non-polymer fragment) or when the two are in different label chains, where
    a numeric difference means nothing.
    """
    k1, k2 = bond.res1, bond.res2
    if not (isinstance(k1, tuple) and isinstance(k2, tuple) and len(k1) >= 2 and len(k2) >= 2):
        return None
    if k1[0] != k2[0]:
        return None
    try:
        return abs(int(k1[1]) - int(k2[1]))
    except (TypeError, ValueError):
        return None

def _drop_overvalent_bonds(
    rw: Chem.RWMol,
    resolved: List[Tuple["InterBond", int, int]],
    doomed: Set[int],
    conf_positions: Sequence[Tuple[float, float, float]],
    have_coords: bool,
    out: "Assembly",
) -> List[Tuple["InterBond", int, int]]:
    """Drop the inter-residue bonds an endpoint cannot hold, worst-evidenced first.

    :func:`_make_room` frees what it can and records any shortfall in
    :attr:`Assembly.overvalent_atoms`, but recording it is not enough on its own: every
    resolved bond used to be added regardless, which builds an atom carrying more bonds
    than it can have. On carbon RDKit refuses to sanitise the result, so the molecule and
    the SMILES written from it are unusable and the failure at least announces itself. On
    sulfur RDKit accepts it, because S legitimately expands to 4 and 6 -- and that is the
    worse case, because a descriptor table then quietly describes a molecule that cannot
    exist.

    Two sources both claiming the same valence slot is always a defect in the inputs, so
    something has to give. Dropping the least-well-evidenced bond is the only resolution
    that invents no chemistry: it keeps what the deposition declared over what was inferred
    from proximity, and the shorter contact over the longer one. See :func:`_bond_support`.

    Dropping one bond relieves *both* of its endpoints, so this iterates rather than
    deciding per atom in a single pass. It terminates because ``kept`` strictly shrinks.

    Every drop is recorded in :attr:`Assembly.unresolved_bonds`, which the callers already
    surface as a warning, so a corrected molecule never looks like an uncorrected one.
    """
    kept = list(resolved)
    while True:
        incoming: Dict[int, int] = {}
        for _, i, j in kept:
            incoming[i] = incoming.get(i, 0) + 1
            incoming[j] = incoming.get(j, 0) + 1
        over = [idx for idx in sorted(incoming)
                if _slots_needed(rw, idx, incoming[idx], doomed) > 0]
        if not over:
            return kept

        idx = over[0]
        on_atom = [e for e in kept if idx in (e[1], e[2])]
        scored = [(e, _bond_evidence(rw, e, conf_positions, have_coords)) for e in on_atom]
        ranked = sorted(scored, key=lambda pair: pair[1].sort_key())
        victim = ranked[-1][0]
        kept.remove(victim)

        bond, i, j = victim
        atom = rw.GetAtomWithIdx(idx)
        label = atom.GetProp("res_label") if atom.HasProp("res_label") else "?"
        length = (f"{math.dist(conf_positions[i], conf_positions[j]):.2f} A"
                  if have_coords else "length unknown")

        # Whether the ranking actually decided is as much of a finding as which bond won.
        # Below the margin the winner is arbitrary, and saying so here is what lets the
        # edge-case catalogue promote the chain to a named decision instead of presenting
        # a coin flip as the geometry's answer.
        cands = [ev for _, ev in scored]
        decided = decides_by_geometry(cands)
        margin = evidence_margin(cands)
        how = (f"kept the better-evidenced bond on the same atom"
               if decided else
               f"the evidence does not choose: the best two candidates differ by "
               f"{margin:.3f} A in deviation from the ideal "
               f"{cands[0].type_label} length, below the "
               f"{MIN_EVIDENCE_MARGIN_A:.2f} A margin, so the surviving bond is arbitrary")
        out.unresolved_bonds.append((
            bond, f"{label}.{_atom_id(rw, idx)} cannot hold it ({length}); {how}",
        ))
        if not decided:
            out.arbitrary_bond_choices.append(
                f"{label}.{_atom_id(rw, idx)}: "
                f"{', '.join(f'{e.atom1}-{e.atom2} dev {e.ideal_deviation:.3f} A' for e in sorted(cands, key=lambda c: c.sort_key()))}"
                f" (margin {margin:.3f} A < {MIN_EVIDENCE_MARGIN_A:.2f} A)"
            )


def _expand_drop_set(comp, drop_atoms: Optional[Set[str]]) -> Set[str]:
    """``drop_atoms`` plus every hydrogen bonded to one of them, so no orphan H remains."""
    if not drop_atoms:
        return set()
    out = set(drop_atoms)
    hydrogens = {a.atom_id for a in comp.atoms if a.is_hydrogen}
    for bond in comp.bonds:
        for a, b in ((bond.atom_1, bond.atom_2), (bond.atom_2, bond.atom_1)):
            if a in out and b in hydrogens:
                out.add(b)
    return out


def _atom_id(rw: Chem.RWMol, idx: int) -> str:
    a = rw.GetAtomWithIdx(idx)
    return a.GetProp("ccd_atom_id") if a.HasProp("ccd_atom_id") else f"#{idx}"


# --------------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------------


def assemble(
    residues: Sequence[ResidueSpec],
    bonds: Iterable[InterBond],
    ccd: CCDLibrary,
    explicit_h: bool = False,
    assign_stereo_from_coords: bool = True,
) -> Assembly:
    """Build one molecule out of ``residues`` joined by ``bonds``.

    ``explicit_h`` controls whether hydrogens are kept in the output.  The default
    (``False``) yields a heavy-atom graph with implicit hydrogens, which is the right
    basis for comparing an experimental structure (usually no hydrogens) against a
    CCD-derived reconstruction (always hydrogens).  Hydrogens are still used internally
    while linkage and stereo perception happen, then removed.
    """
    out = Assembly(residues=list(residues))
    rw = Chem.RWMol()
    conf_positions: List[Tuple[float, float, float]] = []
    have_any_coords = False

    # ---- 1. lay down each residue -------------------------------------------------
    for spec in residues:
        comp = ccd.component(spec.ccd_code)
        if comp is None or not comp.atoms:
            out.ccd_missing.append(spec.label)
            n_added = _add_residue_without_ccd(rw, spec, conf_positions, out)
            if n_added:
                have_any_coords = True
            continue

        wanted = spec.only_atoms
        # CCD hydrogens are kept while the molecule is built even when the caller wants a
        # heavy-atom graph: they carry the leaving-atom information linkage depends on and
        # let stereo be read off the ideal coordinates.  They come off at the end.
        dropped = _expand_drop_set(comp, spec.drop_atoms)
        for a in comp.atoms:
            if wanted is not None and a.atom_id not in wanted:
                continue
            if a.atom_id in dropped:
                continue
            atom = Chem.Atom(element_to_atomic_num(a.element))
            atom.SetFormalCharge(a.charge)
            if a.element.upper() == "D":
                atom.SetIsotope(2)
            atom.SetProp("ccd_atom_id", a.atom_id)
            atom.SetProp("ccd_code", spec.ccd_code)
            atom.SetProp("res_label", spec.label)
            atom.SetBoolProp("ccd_leaving", a.leaving)
            idx = rw.AddAtom(atom)
            out.atom_index[(spec.key, a.atom_id)] = idx

            xyz = None
            if spec.coords is not None:
                xyz = spec.coords.get(a.atom_id)
            if xyz is None:
                xyz = a.xyz_ideal or a.xyz_model
            if xyz is not None:
                have_any_coords = True
            conf_positions.append(xyz or (0.0, 0.0, 0.0))

        for b in comp.bonds:
            i = out.atom_index.get((spec.key, b.atom_1))
            j = out.atom_index.get((spec.key, b.atom_2))
            if i is None or j is None or i == j:
                continue  # one endpoint was not modelled
            if rw.GetBondBetweenAtoms(i, j) is not None:
                continue
            rw.AddBond(i, j, BOND_ORDER_MAP.get(b.order.upper(), Chem.BondType.SINGLE))

        # A residue can be modelled with atoms the CCD does not define (rare, but it
        # happens with re-refined or renamed atoms).  Record rather than silently drop.
        if wanted is not None:
            unknown = sorted(wanted - set(comp.atom_ids))
            if unknown:
                out.notes.append(
                    f"{spec.label}: {len(unknown)} atom(s) not in CCD {spec.ccd_code}: "
                    f"{','.join(unknown[:8])}"
                )

    # ---- 2. apply inter-residue bonds --------------------------------------------
    bond_list = list(bonds)
    # de-duplicate: the same chemical bond can appear twice in _struct_conn
    seen: Set[Tuple] = set()
    resolved: List[Tuple[InterBond, int, int]] = []
    for bond in bond_list:
        i = out.atom_index.get((bond.res1, bond.atom1))
        j = out.atom_index.get((bond.res2, bond.atom2))
        if i is None or j is None:
            which = []
            if i is None:
                which.append(f"{bond.res1}:{bond.atom1}")
            if j is None:
                which.append(f"{bond.res2}:{bond.atom2}")
            out.unresolved_bonds.append((bond, f"atom not present: {', '.join(which)}"))
            continue
        if i == j:
            out.unresolved_bonds.append((bond, "self-bond"))
            continue
        canon = (min(i, j), max(i, j))
        if canon in seen:
            continue
        if rw.GetBondBetweenAtoms(i, j) is not None:
            # already bonded intra-residue (e.g. struct_conn restating a CCD bond)
            seen.add(canon)
            continue
        seen.add(canon)
        resolved.append((bond, i, j))

    # count how many new bonds each atom receives, so room is freed once, not per bond
    incoming: Dict[int, int] = {}
    for _, i, j in resolved:
        incoming[i] = incoming.get(i, 0) + 1
        incoming[j] = incoming.get(j, 0) + 1

    doomed: Set[int] = set()
    h_replaced_idx: Set[int] = set()
    for idx, count in sorted(incoming.items()):
        label = rw.GetAtomWithIdx(idx).GetProp("res_label") if rw.GetAtomWithIdx(idx).HasProp("res_label") else "?"
        _make_room(
            rw,
            idx,
            count,
            f"{label}.{_atom_id(rw, idx)}"[:64],
            doomed,
            out.deleted_atoms,
            h_replaced_idx,
            out.overvalent_atoms,
        )
    idx_to_key = {v: k for k, v in out.atom_index.items()}
    out.hydrogen_replaced = {idx_to_key[i] for i in h_replaced_idx if i in idx_to_key}

    # Whatever _make_room could not free is a bond that cannot be built. For every chain
    # whose inputs are consistent this is a no-op -- _slots_needed returns 0 everywhere and
    # `resolved` comes back untouched -- so it changes nothing except the handful of chains
    # where two sources claim one valence slot.
    resolved = _drop_overvalent_bonds(
        rw, resolved, doomed, conf_positions, have_any_coords, out
    )

    for bond, i, j in resolved:
        rw.AddBond(i, j, BOND_ORDER_MAP.get(bond.order.upper(), Chem.BondType.SINGLE))

    # ---- 3. drop the atoms that left ---------------------------------------------
    if doomed:
        keep_map = _delete_atoms(rw, doomed, conf_positions, out)
    else:
        keep_map = {i: i for i in range(rw.GetNumAtoms())}

    mol = rw.GetMol()

    # ---- 4. conformer, sanitize, stereo ------------------------------------------
    if have_any_coords and mol.GetNumAtoms() == len(conf_positions):
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.Set3D(True)
        for i, (x, y, z) in enumerate(conf_positions):
            conf.SetAtomPosition(i, Point3D(x, y, z))
        mol.AddConformer(conf, assignId=True)

    mol, note = sanitize_mol(mol)
    if note:
        out.notes.append(note)
    if mol is None:
        out.notes.append("assembly failed: molecule could not be sanitized")
        return out

    if assign_stereo_from_coords and mol.GetNumConformers():
        try:
            Chem.AssignStereochemistryFrom3D(mol)
        except Exception as exc:  # noqa: BLE001
            out.notes.append(f"stereo from 3D failed: {type(exc).__name__}")

    if not explicit_h:
        try:
            mol = Chem.RemoveHs(mol, sanitize=False)
            mol, note2 = sanitize_mol(mol)
            if note2:
                out.notes.append(f"post-RemoveHs {note2}")
        except Exception as exc:  # noqa: BLE001
            out.notes.append(f"RemoveHs failed: {type(exc).__name__}")

    out.mol = mol
    # atom_index refers to pre-deletion indices; remap so callers can still find atoms.
    if keep_map:
        out.atom_index = {
            k: keep_map[v] for k, v in out.atom_index.items() if v in keep_map
        }
    return out


def _delete_atoms(
    rw: Chem.RWMol,
    doomed: Set[int],
    conf_positions: List[Tuple[float, float, float]],
    out: Assembly,
) -> Dict[int, int]:
    """Remove ``doomed`` atoms, keeping ``conf_positions`` aligned. Returns old->new map."""
    keep = [i for i in range(rw.GetNumAtoms()) if i not in doomed]
    keep_map = {old: new for new, old in enumerate(keep)}
    for idx in sorted(doomed, reverse=True):
        rw.RemoveAtom(idx)
    kept_positions = [conf_positions[i] for i in keep]
    conf_positions[:] = kept_positions
    return keep_map


def _add_residue_without_ccd(
    rw: Chem.RWMol,
    spec: ResidueSpec,
    conf_positions: List[Tuple[float, float, float]],
    out: Assembly,
) -> int:
    """Fallback for a residue whose CCD is absent from components.cif.

    Only the mmCIF side can hit this, and only when it supplies coordinates and
    elements.  Connectivity is perceived from interatomic distances and every bond is
    laid down as single, so the result is a connectivity graph, not a bond-order-accurate
    molecule -- recorded in :attr:`Assembly.perceived_connectivity` so callers never
    treat such a SMILES as authoritative.
    """
    if not spec.coords or not spec.elements:
        out.notes.append(
            f"{spec.label}: CCD {spec.ccd_code} unavailable and no coordinates supplied; residue skipped"
        )
        return 0

    atom_ids = [a for a in spec.coords if a in spec.elements]
    if spec.only_atoms is not None:
        atom_ids = [a for a in atom_ids if a in spec.only_atoms]
    if not atom_ids:
        return 0

    sub = Chem.RWMol()
    local: Dict[str, int] = {}
    for aid in atom_ids:
        atom = Chem.Atom(element_to_atomic_num(spec.elements[aid]))
        atom.SetNoImplicit(False)
        local[aid] = sub.AddAtom(atom)
    conf = Chem.Conformer(sub.GetNumAtoms())
    conf.Set3D(True)
    for aid, li in local.items():
        x, y, z = spec.coords[aid]
        conf.SetAtomPosition(li, Point3D(x, y, z))
    submol = sub.GetMol()
    submol.AddConformer(conf, assignId=True)
    try:
        rdDetermineBonds.DetermineConnectivity(submol, useHueckel=False)
    except Exception as exc:  # noqa: BLE001
        out.notes.append(f"{spec.label}: connectivity perception failed ({type(exc).__name__})")

    offset_map: Dict[str, int] = {}
    for aid, li in local.items():
        atom = Chem.Atom(element_to_atomic_num(spec.elements[aid]))
        atom.SetProp("ccd_atom_id", aid)
        atom.SetProp("ccd_code", spec.ccd_code)
        atom.SetProp("res_label", spec.label)
        atom.SetBoolProp("ccd_leaving", False)
        gi = rw.AddAtom(atom)
        offset_map[aid] = gi
        out.atom_index[(spec.key, aid)] = gi
        conf_positions.append(spec.coords[aid])

    inv = {li: aid for aid, li in local.items()}
    for bond in submol.GetBonds():
        a, b = inv[bond.GetBeginAtomIdx()], inv[bond.GetEndAtomIdx()]
        i, j = offset_map[a], offset_map[b]
        if rw.GetBondBetweenAtoms(i, j) is None:
            rw.AddBond(i, j, Chem.BondType.SINGLE)

    out.perceived_connectivity.append(spec.label)
    return len(atom_ids)
