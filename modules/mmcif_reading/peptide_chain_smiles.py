#!/usr/bin/env python3
"""Convert one peptide chain of an mmCIF file into a single canonical SMILES.

Given an mmCIF path and an ``auth_asym_id``, it returns one SMILES covering 
**every atom and bond** of that peptide, canonical or not -- including the 
case where the PDB has split a single chemical entity across several ``label_asym_id`` fragments.

Why fragments matter
--------------------
A chain like 10SB's auth chain ``D`` is deposited as three separate label chains: the
9-residue polymer (``C``), a macrocyclisation scaffold ``A1C8P`` (``E``) and a linker
``GOA`` (``F``).  Chemically it is one molecule.  But sharing an ``auth_asym_id`` is not
sufficient evidence of that -- crystallisation additives (EDO, GOL, SO4) and ions (ZN,
CA, K) are routinely filed under the peptide's auth chain too.  So fragments are pulled
in by **covalent connectivity**: start from the polymer residues and grow through
``_struct_conn`` records of type ``covale``/``disulf``.  ``metalc`` and ``hydrog`` are
deliberately not traversed, so a zinc-coordinating peptide does not swallow the zinc.

Use as a library
----------------
    from modules.mmcif_reading.ccd_library import CCDLibrary
    from modules.mmcif_reading.peptide_chain_smiles import chain_to_smiles

    ccd = CCDLibrary("components.cif")
    res = chain_to_smiles("cifs_used/10SB.cif", "D", ccd)
    res.smiles              # stereo-aware canonical SMILES
    res.smiles_no_stereo    # graph-only canonical SMILES
    res.residue_codes()     # ['SIN', 'ALA', '2RA', ...] in chain order
    res.warnings            # anything the caller should know about

Use from the shell
------------------
    python3 peptide_chain_smiles.py cifs_used/10SB.cif D
    python3 peptide_chain_smiles.py cifs_used/*.cif --chain-from-filename --tsv out.tsv
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import gemmi

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.mmcif_reading.ccd_library import CCDLibrary, canonical_smiles
from modules.mmcif_reading.cif_values import as_float_or, as_int_or_none, text
from modules.mmcif_reading.conformer_choice import RULE as ALTLOC_RULE
from modules.mmcif_reading.conformer_choice import Choice, follow_atoms, pick, rank
from modules.mmcif_reading.mol_assembly import Assembly, InterBond, ResidueSpec, assemble

__all__ = [
    "ChainSmilesResult",
    "ChainResidue",
    "chain_to_smiles",
    "chain_residues",
    "load_chain_residues",
    "WATER_CODES",
]

WATER_CODES = {"HOH", "DOD", "WAT", "H2O"}

#: ``_struct_conn.conn_type_id`` values that represent a real covalent bond.
COVALENT_CONN_TYPES = {"covale", "disulf", "covale_base", "covale_sugar", "covale_phosphate"}

#: Maximum C(i)-N(i+1) distance still treated as a peptide bond.  Real peptide bonds sit
#: at ~1.33 A; a chain break is >3 A.  2.0 A separates them with a wide margin.
PEPTIDE_BOND_MAX_DIST = 2.0

#: An inter-residue contact counts as a covalent bond when it is closer than
#: (r_cov(a) + r_cov(b)) * this factor.  1.25 comfortably admits every real bond
#: (the longest relevant one, C-S at 1.81 A, has a 2.26 A limit) while staying far below
#: the shortest hydrogen bond (~2.4 A against a 1.65 A limit for O...O), so additives and
#: solvent that merely touch the peptide are not welded onto it.
CONTACT_FACTOR = 1.25

#: A ``_struct_conn`` record whose two atoms are further apart than
#: (r_cov(a) + r_cov(b)) * this factor is discarded as a deposition error.  Looser than
#: CONTACT_FACTOR because a deposited bond is asserted rather than inferred -- only
#: outright nonsense should be thrown away.
STRUCT_CONN_MAX_FACTOR = 1.6

#: Only these elements take part in distance-perceived bonding.  Metals are excluded on
#: purpose: a Zn-S coordination contact at 2.3 A is well inside any covalent cutoff, and
#: treating it as a bond would fuse the metal into the peptide.
ORGANIC_ELEMENTS = {"H", "D", "B", "C", "N", "O", "F", "SI", "P", "S", "CL", "SE", "BR", "I"}

_COVALENT_RADII = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 11: 1.66, 12: 1.41,
    13: 1.21, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03, 20: 1.76,
    26: 1.32, 30: 1.22, 34: 1.20, 35: 1.20, 53: 1.39,
}


# --------------------------------------------------------------------------------------
# parsed chain model
# --------------------------------------------------------------------------------------

ResidueKey = Tuple[str, str, str]  # (label_asym_id, auth_seq_id, ins_code)


@dataclass(frozen=True)
class Observation:
    """One structured thing the reader noticed while reading a chain.

    The reader reports; it does not classify. ``kind`` is a stable vocabulary term and
    ``data`` carries the numbers, so ``dataset_curation/edge_cases.py`` can assign a tier
    and an action from its own catalogue without parsing an English sentence back apart.

    That separation is the point. The three mechanisms behind an over-subscribed atom look
    identical in a warning log, and a downstream regex over warning strings would tag all
    three the same way. A ``kind`` cannot be mis-read like that.
    """

    kind: str
    detail: str
    data: Tuple[Tuple[str, str], ...] = ()

    @classmethod
    def of(cls, kind: str, detail: str, **data) -> "Observation":
        return cls(kind, detail, tuple(sorted((k, str(v)) for k, v in data.items())))

    def as_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "detail": self.detail, **dict(self.data)}


@dataclass
class ChainAtom:
    atom_id: str
    element: str
    xyz: Tuple[float, float, float]
    occupancy: float = 1.0
    alt_id: str = ""
    formal_charge: Optional[int] = None


@dataclass
class ChainResidue:
    key: ResidueKey
    comp_id: str
    label_asym_id: str
    auth_seq_id: str
    ins_code: str
    label_seq_id: Optional[int]
    is_polymer: bool
    atoms: Dict[str, ChainAtom] = field(default_factory=dict)

    @property
    def label(self) -> str:
        ins = self.ins_code if self.ins_code else ""
        return f"{self.comp_id}{self.auth_seq_id}{ins}[{self.label_asym_id}]"

    def coords(self) -> Dict[str, Tuple[float, float, float]]:
        return {a.atom_id: a.xyz for a in self.atoms.values()}

    def elements(self) -> Dict[str, str]:
        return {a.atom_id: a.element for a in self.atoms.values()}

    def atom_ids(self) -> Set[str]:
        return set(self.atoms)


@dataclass
class ChainSmilesResult:
    """Everything :func:`chain_to_smiles` learned about one peptide chain."""

    cif_path: str
    entry_id: str
    auth_chain: str
    smiles: Optional[str] = None
    smiles_no_stereo: Optional[str] = None
    residues: List[ChainResidue] = field(default_factory=list)
    #: label_asym_id fragments pulled in, and those rejected as not covalently attached
    fragments_included: List[str] = field(default_factory=list)
    fragments_excluded: List[Tuple[str, List[str]]] = field(default_factory=list)
    inter_bonds: List[InterBond] = field(default_factory=list)
    cross_chain_bonds: List[str] = field(default_factory=list)
    #: bonds found by geometry that ``_struct_conn`` did not record
    distance_bonds: List[str] = field(default_factory=list)
    #: close contacts left unbonded because a partner is a metal
    metal_contacts: List[str] = field(default_factory=list)
    assembly: Optional[Assembly] = None
    #: structured counterparts to ``warnings`` -- see :class:`Observation`. Not every
    #: warning has one: a warning is for a human reading a log, an observation is for
    #: the edge-case catalogue, and only the things the catalogue knows about get both.
    observations: List[Observation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.smiles is not None and self.error is None

    def residue_codes(self) -> List[str]:
        return [r.comp_id for r in self.residues]

    def polymer_residue_codes(self) -> List[str]:
        return [r.comp_id for r in self.residues if r.is_polymer]

    def ccd_missing(self) -> List[str]:
        """CCD codes used by this chain that components.cif does not define."""
        if self.assembly is None:
            return []
        labels = set(self.assembly.ccd_missing)
        return sorted({r.comp_id for r in self.residues if r.label in labels})

    @property
    def bond_orders_authoritative(self) -> bool:
        """False when some residue's connectivity had to be perceived from coordinates.

        The SMILES is still a faithful *connectivity* record, but its bond orders (and
        therefore aromaticity) are guesses, so it must not be compared as if exact.
        """
        return self.assembly.bond_orders_authoritative if self.assembly else False

    def num_fragments(self) -> int:
        return self.assembly.num_fragments() if self.assembly else 0

    @property
    def unresolved_bonds(self) -> List[Tuple[InterBond, str]]:
        """Bonds the assembler refused, with the reason. Delegates to the assembly.

        Here so that a result built from an mmCIF and a job rebuilt from the manifest
        answer the same question the same way. ``manifest_jobs.unbuildable_bond_keys``
        reads this attribute, and until it existed the mmCIF path silently found nothing
        to filter -- so a config built from the mmCIFs declared 9I95-C's impossible
        SG-C02 bond while the same config built from the manifest did not. Byte-identical
        configs from both paths is the layout's central regression, and it was failing on
        exactly the two chains where the filter matters.
        """
        return list(self.assembly.unresolved_bonds) if self.assembly else []

    def summary(self) -> str:
        bits = [
            f"{self.entry_id}:{self.auth_chain}",
            f"{len(self.residues)} residues",
            f"frags={'+'.join(self.fragments_included) or '-'}",
        ]
        if self.assembly and self.assembly.num_fragments() > 1:
            bits.append(f"DISCONNECTED({self.assembly.num_fragments()})")
        if self.ccd_missing():
            bits.append(f"ccd-missing={','.join(self.ccd_missing())}")
        if not self.bond_orders_authoritative:
            bits.append("bond-orders-perceived")
        return " | ".join(bits)


# --------------------------------------------------------------------------------------
# mmCIF parsing
# --------------------------------------------------------------------------------------


_ATOM_COLS = [
    "group_PDB",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "pdbx_formal_charge",
    "auth_seq_id",
    "auth_asym_id",
    "pdbx_PDB_model_num",
]


def load_chain_residues(
    block: gemmi.cif.Block,
    auth_chain: str,
    warnings: Optional[List[str]] = None,
    model_num: Optional[str] = None,
    observations: Optional[List[Observation]] = None,
) -> Dict[ResidueKey, ChainResidue]:
    """Read every non-water residue of ``auth_chain`` from ``_atom_site``.

    Altlocs are collapsed: for each (residue site, atom name) one alternate is kept, by
    ``conformer_choice.rank`` -- highest occupancy, ties to no-altloc then the earliest
    letter. :func:`_struct_conn_bonds` then follows the letters chosen here rather than
    deciding again, which is the fix for the two layers having had two rules.

    If a residue site carries two different ``label_comp_id`` values
    (**microheterogeneity**: one position modelled as two different residues), the comp_id
    with the greater summed occupancy wins and a warning is recorded.
    """
    warnings = warnings if warnings is not None else []
    obs = observations if observations is not None else []
    table = block.find("_atom_site.", _ATOM_COLS)

    # (residue site, atom_id) -> best row, plus per-site comp_id occupancy tallies
    best: Dict[Tuple[ResidueKey, str], ChainAtom] = {}
    site_meta: Dict[ResidueKey, Dict[str, object]] = {}
    comp_occ: Dict[ResidueKey, Dict[str, float]] = {}
    #: every altloc letter seen per atom slot, so the count below can say how many
    #: alternates there were rather than only that the kept one carried a letter
    alt_seen: Dict[Tuple[ResidueKey, str], set] = {}
    chosen_model: Optional[str] = model_num

    for row in table:
        if text(row[14]) != auth_chain:
            continue
        comp_id = text(row[4]).upper()
        if comp_id in WATER_CODES:
            continue
        model = text(row[15]) or "1"
        if chosen_model is None:
            chosen_model = model
        if model != chosen_model:
            continue

        label_asym = text(row[5])
        auth_seq = text(row[13])
        ins = text(row[7])
        key: ResidueKey = (label_asym, auth_seq, ins)
        atom_id = text(row[2])
        if not atom_id:
            continue
        occ = as_float_or(row[11], 1.0)
        alt = text(row[3])

        comp_occ.setdefault(key, {})
        comp_occ[key][comp_id] = comp_occ[key].get(comp_id, 0.0) + occ

        atom = ChainAtom(
            atom_id=atom_id,
            element=text(row[1]) or "X",
            xyz=(as_float_or(row[8], 0.0), as_float_or(row[9], 0.0), as_float_or(row[10], 0.0)),
            occupancy=occ,
            alt_id=alt,
            formal_charge=as_int_or_none(row[12]),
        )
        slot = (key, atom_id)
        prev = best.get(slot)
        alt_seen.setdefault(slot, set()).add(alt)
        if prev is None or rank(occ, alt) < rank(prev.occupancy, prev.alt_id):
            best[slot] = atom
            site_meta.setdefault(key, {})
            site_meta[key]["label_seq_id"] = as_int_or_none(row[6])
            site_meta[key]["is_polymer"] = text(row[6]) != ""
        else:
            site_meta.setdefault(key, {})
            site_meta[key].setdefault("label_seq_id", as_int_or_none(row[6]))
            site_meta[key].setdefault("is_polymer", text(row[6]) != "")

    residues: Dict[ResidueKey, ChainResidue] = {}
    for key, comps in comp_occ.items():
        winner = max(sorted(comps), key=lambda c: comps[c])
        if len(comps) > 1:
            site = f"{key[0]}/{key[1]}{key[2]}"
            warnings.append(
                f"microheterogeneity at {site}: "
                f"{'/'.join(sorted(comps))} -> kept {winner}"
            )
            obs.append(Observation.of(
                "microheterogeneity",
                f"{site} is modelled as {'/'.join(sorted(comps))}; kept {winner} "
                f"on summed occupancy",
                site=site, candidates="/".join(sorted(comps)), kept=winner,
                occupancies="/".join(f"{c}={comps[c]:.2f}" for c in sorted(comps))))
        meta = site_meta.get(key, {})
        residues[key] = ChainResidue(
            key=key,
            comp_id=winner,
            label_asym_id=key[0],
            auth_seq_id=key[1],
            ins_code=key[2],
            label_seq_id=meta.get("label_seq_id"),  # type: ignore[arg-type]
            is_polymer=bool(meta.get("is_polymer")),
        )

    chose_between: Dict[str, int] = {}
    for (key, atom_id), atom in best.items():
        res = residues.get(key)
        if res is None:
            continue
        res.atoms[atom_id] = atom
        if len(alt_seen.get((key, atom_id), ())) > 1:
            chose_between[atom.alt_id or "-"] = chose_between.get(atom.alt_id or "-", 0) + 1
    if chose_between:
        kept = ", ".join(f"{n} from altloc {a}" for a, n in sorted(chose_between.items()))
        n_total = sum(chose_between.values())
        warnings.append(
            f"{n_total} atom(s) had alternate conformations; kept {kept} ({ALTLOC_RULE})"
        )
        obs.append(Observation.of(
            "altloc_atoms",
            f"{n_total} atom(s) modelled in more than one conformation; kept {kept}",
            n_atoms=n_total, kept=kept, rule=ALTLOC_RULE))

    # a microheterogeneous site keeps only the winning comp_id's atoms; the loser's
    # atom names may not exist in the winning CCD, which downstream code reports.
    residues = {k: v for k, v in residues.items() if v.atoms}
    return _collapse_alternative_components(residues, warnings, obs)


#: Two residues whose closest atoms are nearer than this cannot both exist: real
#: non-bonded atoms do not come within half an Angstrom of each other. Generous enough to
#: catch a pair modelled with slightly different geometry, far below any real contact.
ALTERNATIVE_COMPONENT_MAX_A = 0.5


def _collapse_alternative_components(
    residues: Dict[ResidueKey, ChainResidue],
    warnings: List[str],
    obs: List[Observation],
) -> Dict[ResidueKey, ChainResidue]:
    """Keep one of two *components* modelling the same site as alternatives.

    A fourth way of writing a disordered site, and the altloc rule above cannot see it.
    That rule works per (residue site, atom name), and microheterogeneity works per site
    with two ``label_comp_id`` values. This is neither: the deposition gives each
    alternative **its own component id and its own label_asym chain**, and only the altloc
    letter and the occupancies say they are alternatives.

    8QOO's auth chain B is the case. ``WH8`` sits in label chain F at altloc A and
    occupancy 0.34, ``WGN`` in label chain G at altloc B and occupancy 0.67 -- two
    different CCD components for one ligand site, with atoms as close as 0.10 A and
    occupancies summing to 1.01.

    Left alone it is not a cosmetic problem. The distance-bond detector sees two residues
    0.1 A apart and welds them together, which produced 18 impossible bonds and 20
    over-valent atoms on that one chain -- more than every genuine over-valence case in the
    benchmark combined, and all of it an artefact.

    Resolved by the same rule as every other conformer choice: highest occupancy, then the
    earliest altloc letter. Nothing new to decide, because the deposition already said
    which alternative is the major one.
    """
    lettered = [(k, r) for k, r in residues.items()
                if any(a.alt_id for a in r.atoms.values())]
    if len(lettered) < 2:
        return residues

    def centroid(r: ChainResidue) -> Tuple[float, float, float]:
        xs = [a.xyz for a in r.atoms.values()]
        n = len(xs)
        return (sum(x for x, _, _ in xs) / n, sum(y for _, y, _ in xs) / n,
                sum(z for _, _, z in xs) / n)

    def closest(r1: ChainResidue, r2: ChainResidue) -> float:
        return min(_dist(a.xyz, b.xyz)
                   for a in r1.atoms.values() for b in r2.atoms.values())

    # group residues that occupy the same space, by mutual proximity
    groups: List[List[Tuple[ResidueKey, ChainResidue]]] = []
    for key, r in lettered:
        for g in groups:
            if closest(g[0][1], r) <= ALTERNATIVE_COMPONENT_MAX_A:
                g.append((key, r))
                break
        else:
            groups.append([(key, r)])

    drop: Set[ResidueKey] = set()
    for g in groups:
        if len(g) < 2:
            continue
        alts = {a.alt_id for _, r in g for a in r.atoms.values()}
        if len(alts) < 2:
            continue                       # one conformer split across two residues is a
                                           # different problem and not this one
        def occ_of(item: Tuple[ResidueKey, ChainResidue]) -> float:
            vals = [a.occupancy for a in item[1].atoms.values()]
            return sum(vals) / len(vals)

        kept, choice = pick(g, occ_of, lambda item: sorted(
            {a.alt_id for a in item[1].atoms.values()})[0])
        losers = [item for item in g if item[0] != kept[0]]
        drop.update(k for k, _ in losers)
        names = ", ".join(f"{r.comp_id}[{r.label_asym_id}] "
                          f"altloc {sorted({a.alt_id for a in r.atoms.values()})[0] or '-'} "
                          f"occ {occ_of((k, r)):.2f}" for k, r in g)
        warnings.append(
            f"alternative components at one site ({names}); kept "
            f"{kept[1].comp_id}[{kept[1].label_asym_id}] ({ALTLOC_RULE})"
        )
        obs.append(Observation.of(
            "alternative_components",
            f"one site is modelled as {len(g)} different components in different label "
            f"chains, as alternatives ({names}); kept "
            f"{kept[1].comp_id}[{kept[1].label_asym_id}]",
            candidates=names, kept=f"{kept[1].comp_id}[{kept[1].label_asym_id}]",
            closest_a=f"{closest(g[0][1], g[1][1]):.2f}", decided_by=choice.decided_by))

    return {k: v for k, v in residues.items() if k not in drop}


_CONN_COLS = [
    "conn_type_id",
    "ptnr1_label_asym_id",
    "ptnr1_label_comp_id",
    "ptnr1_label_atom_id",
    # The altloc tags are pdbx-prefixed. _CONN_COLS named them "ptnr1_label_alt_id",
    # which no file in this set carries, so _read_struct_conn's "is this column present?"
    # filter dropped them and the bond reader never had an altloc to look at -- which is
    # why its only available tie-break was the order the records were written in.
    "pdbx_ptnr1_label_alt_id",
    "ptnr1_auth_seq_id",
    "pdbx_ptnr1_PDB_ins_code",
    "ptnr2_label_asym_id",
    "ptnr2_label_comp_id",
    "ptnr2_label_atom_id",
    "pdbx_ptnr2_label_alt_id",
    "ptnr2_auth_seq_id",
    "pdbx_ptnr2_PDB_ins_code",
    "ptnr1_symmetry",
    "ptnr2_symmetry",
    "pdbx_value_order",
]


def _read_struct_conn(block: gemmi.cif.Block) -> List[Dict[str, str]]:
    present = [c for c in _CONN_COLS if len(block.find_loop("_struct_conn." + c)) or block.find_value("_struct_conn." + c)]
    if not present:
        return []
    rows: List[Dict[str, str]] = []
    for row in block.find("_struct_conn.", list(present)):
        d: Dict[str, str] = {}
        for i, col in enumerate(present):
            try:
                d[col] = text(row[i])
            except Exception:
                d[col] = ""
        rows.append(d)
    return rows


def _symmetry_ok(value: str) -> bool:
    """Skip symmetry-generated links: they join a molecule to a periodic image, not itself."""
    return value in ("", "1_555")


# --------------------------------------------------------------------------------------
# bond construction
# --------------------------------------------------------------------------------------


def _covalent_radius(element: str) -> float:
    from modules.mmcif_reading.ccd_library import element_to_atomic_num

    return _COVALENT_RADII.get(element_to_atomic_num(element), 1.5)


def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.dist(a, b)


def _backbone_bonds(
    residues: Dict[ResidueKey, ChainResidue],
    already_bonded: Set[frozenset],
    warnings: List[str],
) -> List[InterBond]:
    """Link consecutive polymer residues through their backbone C -> N.

    ``_struct_conn`` lists peptide bonds only when a non-standard residue is involved, so
    standard stretches have to be inferred.  Two conditions must both hold: the residues
    are adjacent in ``label_seq_id``, and the C-N distance is a real bond length.  The
    distance test is what stops a chain break (unmodelled loop) from being welded shut.

    ``already_bonded`` holds residue pairs joined by ``_struct_conn``; those are skipped
    silently, since a cap such as SIN links through ``C1`` rather than a backbone ``C``
    and would otherwise look like a missing atom.
    """
    bonds: List[InterBond] = []
    by_asym: Dict[str, List[ChainResidue]] = {}
    for res in residues.values():
        if res.is_polymer and res.label_seq_id is not None:
            by_asym.setdefault(res.label_asym_id, []).append(res)

    for asym, group in sorted(by_asym.items()):
        group.sort(key=lambda r: r.label_seq_id or 0)
        for prev, nxt in zip(group, group[1:]):
            if frozenset((prev.key, nxt.key)) in already_bonded:
                continue
            if (nxt.label_seq_id or 0) != (prev.label_seq_id or 0) + 1:
                warnings.append(
                    f"sequence gap in {asym}: {prev.label} -> {nxt.label} "
                    f"(label_seq {prev.label_seq_id} -> {nxt.label_seq_id})"
                )
                continue
            c_atom, n_atom = prev.atoms.get("C"), nxt.atoms.get("N")
            if c_atom is None or n_atom is None:
                warnings.append(
                    f"missing backbone atom between {prev.label} and {nxt.label} "
                    f"(C present={c_atom is not None}, N present={n_atom is not None})"
                )
                continue
            d = _dist(c_atom.xyz, n_atom.xyz)
            if d > PEPTIDE_BOND_MAX_DIST:
                warnings.append(
                    f"chain break between {prev.label} and {nxt.label}: C-N = {d:.2f} A"
                )
                continue
            bonds.append(
                InterBond(prev.key, "C", nxt.key, "N", "SING", source="backbone")
            )
    return bonds


def _struct_conn_bonds(
    block: gemmi.cif.Block,
    residues: Dict[ResidueKey, ChainResidue],
    auth_chain: str,
    all_chain_asyms: Set[str],
    result: ChainSmilesResult,
) -> List[InterBond]:
    """Covalent links from ``_struct_conn``, restricted to the target chain.

    Collapsed to one bond per atom pair, because ``_struct_conn`` states one record **per
    alternate conformation** of a bond. 52 atom pairs in the current entry set have more
    than one record, and they are not redundant copies: they differ in
    ``pdbx_ptnr1_label_alt_id`` / ``pdbx_ptnr2_label_alt_id`` and each carries its own
    ``pdbx_dist_value`` (9GRF's four Ser/Thr-to-sugar links are 1.423 A in altloc A and
    1.389 A in altloc B; 9PHD's disulfide 2.026 and 2.023). That is the correct encoding,
    so nothing here is a deposition defect. Every consumer wants one entry per bond:
    ``bond_geometry.py`` measures one row per entry, and the config builders read
    ``build.inter_bonds``, so an uncollapsed pair was measured twice and asked of the model
    twice.

    **Which record survives is not decided here.** :func:`load_chain_residues` has already
    chosen a conformer per atom, by ``conformer_choice.rank``; this keeps the record whose
    altlocs name those same letters, via ``conformer_choice.follow_atoms``. A record naming
    no altloc for a partner applies to every conformer of it and so always matches.

    That replaces "the first record in the file wins", which was not a choice so much as
    the absence of one: ``_CONN_COLS`` asked for ``ptnr1_label_alt_id``, a tag none of
    these files carries, so this function never had an altloc to read. File order and the
    atom reader's occupancy rule pick different conformers for 29 of the 52 pairs -- every
    pair whose alternates have unequal occupancy. ``8G2M``'s Cys134-Cys194 disulfide is the
    one where it shows: altloc B is written first at 37 % occupancy and 2.189 A, altloc A
    second at 63 % and 2.015 A.

    A second record that disagrees about the bond order or the connection type *without*
    being a different conformer is a contradiction in the deposition rather than extra
    information, so it is reported and the first is kept.
    """
    bonds: List[InterBond] = []
    first_seen: Dict[Tuple, InterBond] = {}
    #: per atom pair: did the record we kept name the conformer the atoms came from?
    follows_chosen: Dict[Tuple, bool] = {}
    alts_kept: Dict[Tuple, Tuple[str, str]] = {}
    collapsed: List[str] = []
    replaced: List[str] = []
    for row in _read_struct_conn(block):
        ctype = (row.get("conn_type_id") or "").lower()
        if ctype not in COVALENT_CONN_TYPES:
            continue
        if not _symmetry_ok(row.get("ptnr1_symmetry", "")) or not _symmetry_ok(
            row.get("ptnr2_symmetry", "")
        ):
            ops = f"{row.get('ptnr1_symmetry')}/{row.get('ptnr2_symmetry')}"
            result.warnings.append(f"skipped symmetry-generated {ctype} ({ops})")
            result.observations.append(Observation.of(
                "symmetry_generated_bond",
                f"a {ctype} record crosses a symmetry operation ({ops}); skipped, because "
                f"this characterises the asymmetric unit",
                conn_type=ctype, symmetry_ops=ops))
            continue

        k1 = (row.get("ptnr1_label_asym_id", ""), row.get("ptnr1_auth_seq_id", ""), row.get("pdbx_ptnr1_PDB_ins_code", ""))
        k2 = (row.get("ptnr2_label_asym_id", ""), row.get("ptnr2_auth_seq_id", ""), row.get("pdbx_ptnr2_PDB_ins_code", ""))
        a1 = row.get("ptnr1_label_atom_id", "")
        a2 = row.get("ptnr2_label_atom_id", "")
        in1, in2 = k1 in residues, k2 in residues
        if not in1 and not in2:
            continue
        if not (in1 and in2):
            # one partner lives outside this auth chain: real chemistry, but following it
            # would drag another entity into the "peptide".  Report, do not traverse.
            outside = k2 if in1 else k1
            inside = k1 if in1 else k2
            result.cross_chain_bonds.append(
                f"{ctype}: {residues[inside].label}.{a1 if in1 else a2} -> "
                f"{outside[0]}/{outside[1]}{outside[2]} "
                f"({row.get('ptnr2_label_comp_id') if in1 else row.get('ptnr1_label_comp_id')})"
                f".{a2 if in1 else a1}"
            )
            continue

        # Sanity-check the geometry.  Deposited connectivity records are occasionally
        # wrong -- a stated 1.4 A bond whose atoms sit 17 A apart in the asymmetric unit --
        # and honouring one produces a molecule that never existed.  The threshold is
        # deliberately loose so only nonsense is rejected, not merely strained chemistry.
        r1, r2 = residues[k1].atoms.get(a1), residues[k2].atoms.get(a2)
        if r1 is not None and r2 is not None:
            d = _dist(r1.xyz, r2.xyz)
            limit = (_covalent_radius(r1.element) + _covalent_radius(r2.element)) * STRUCT_CONN_MAX_FACTOR
            if d > limit:
                result.warnings.append(
                    f"ignored implausible {ctype} {residues[k1].label}.{a1} - "
                    f"{residues[k2].label}.{a2}: {d:.2f} A exceeds {limit:.2f} A"
                )
                continue

        order = (row.get("pdbx_value_order") or "").upper() or "SING"
        # One record per alternate conformation of one bond, so the group is collapsed to
        # the conformer load_chain_residues built the molecule from -- see
        # conformer_choice. Record altlocs are read from pdbx_ptnr{1,2}_label_alt_id;
        # a record naming no altloc for a partner applies to every conformer of it.
        canon = (min(k1, k2), max(k1, k2)) + tuple(sorted((a1, a2)))
        chosen_alts = (r1.alt_id if r1 is not None else "",
                       r2.alt_id if r2 is not None else "")
        record_alts = (text(row.get("pdbx_ptnr1_label_alt_id", "")),
                       text(row.get("pdbx_ptnr2_label_alt_id", "")))
        follows = follow_atoms(record_alts, chosen_alts)
        label = f"{residues[k1].label}.{a1} - {residues[k2].label}.{a2}"

        prior = first_seen.get(canon)
        if prior is None:
            bond = InterBond(k1, a1, k2, a2, order, source=ctype)
            first_seen[canon] = bond
            follows_chosen[canon] = follows
            alts_kept[canon] = record_alts
            bonds.append(bond)
            continue

        if (prior.order, prior.source) != (order, ctype) and follows == follows_chosen[canon]:
            # Not two conformers of one bond: two incompatible statements about the same
            # atom pair, which the conformer rule cannot arbitrate. Report, keep the first.
            result.warnings.append(
                f"{label} declared twice with different terms "
                f"({prior.source}/{prior.order} then {ctype}/{order}); kept the first"
            )
            result.observations.append(Observation.of(
                "contradictory_bond_records",
                f"{label} is declared twice with different terms, in the same conformer; "
                f"the conformer rule cannot arbitrate, so the first record is kept",
                bond=label, first=f"{prior.source}/{prior.order}",
                second=f"{ctype}/{order}"))
            continue

        if follows and not follows_chosen[canon]:
            # the stored record describes a conformer whose coordinates were discarded
            prior.order, prior.source = order, ctype
            follows_chosen[canon] = True
            alts_kept[canon] = record_alts
            replaced.append(label)
            continue

        collapsed.append(label)
    if collapsed:
        which = "; ".join(sorted(set(collapsed)))
        result.warnings.append(
            f"{len(collapsed)} bond(s) recorded once per alternate conformation, "
            f"collapsed to the conformer the atoms came from ({ALTLOC_RULE}): {which}"
        )
        result.observations.append(Observation.of(
            "altloc_bond_records",
            f"{len(set(collapsed))} bond(s) have one _struct_conn record per alternate "
            f"conformation; kept the record for the conformer the atoms came from",
            n_bonds=len(set(collapsed)), bonds=which, rule=ALTLOC_RULE))
    if replaced:
        which = "; ".join(sorted(set(replaced)))
        result.warnings.append(
            f"{len(replaced)} bond(s) took a later _struct_conn record because the "
            f"earlier one described a discarded conformer: {which}"
        )
        result.observations.append(Observation.of(
            "altloc_bond_record_out_of_order",
            f"{len(set(replaced))} bond(s) are written with a discarded conformer's "
            f"record first, so the file order and the conformer rule disagree",
            n_bonds=len(set(replaced)), bonds=which, rule=ALTLOC_RULE))
    return bonds


def _connected_component(
    residues: Dict[ResidueKey, ChainResidue],
    bonds: Sequence[InterBond],
    seeds: Iterable[ResidueKey],
) -> Set[ResidueKey]:
    adj: Dict[ResidueKey, Set[ResidueKey]] = {k: set() for k in residues}
    for b in bonds:
        if b.res1 in adj and b.res2 in adj:
            adj[b.res1].add(b.res2)  # type: ignore[arg-type]
            adj[b.res2].add(b.res1)  # type: ignore[arg-type]
    seen: Set[ResidueKey] = set()
    stack = [s for s in seeds if s in adj]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(n for n in adj[cur] if n not in seen)
    return seen


def _distance_bonds(
    residues: Dict[ResidueKey, ChainResidue],
    known: Sequence[InterBond],
    metal_contacts: List[str],
) -> List[InterBond]:
    """Find inter-residue covalent bonds that ``_struct_conn`` did not record.

    This is not belt-and-braces: PDB entries genuinely omit links.  7ZRR deposits its
    C-terminal ``NH2`` amide cap as its own ``label_asym`` fragment with no ``covale``
    record at all, so without this pass the cap would be dropped from the molecule and
    the chain would look like a free acid.

    Contacts involving a metal are collected into ``metal_contacts`` instead of being
    bonded, so nothing is silently discarded.
    """
    known_pairs = {frozenset((b.res1, b.res2)) for b in known}
    grid = _SpatialGrid(cell=3.0)
    for key, res in residues.items():
        for atom in res.atoms.values():
            grid.add(key, atom)

    found: Dict[Tuple, InterBond] = {}
    for (k1, a1), (k2, a2), d in grid.close_pairs(max_dist=3.2):
        if k1 == k2:
            continue
        e1, e2 = a1.element.upper(), a2.element.upper()
        if e1 in ("H", "D") or e2 in ("H", "D"):
            continue
        limit = (_covalent_radius(e1) + _covalent_radius(e2)) * CONTACT_FACTOR
        if d > limit:
            continue
        r1, r2 = residues[k1], residues[k2]
        if e1 not in ORGANIC_ELEMENTS or e2 not in ORGANIC_ELEMENTS:
            metal_contacts.append(
                f"{r1.label}.{a1.atom_id} ... {r2.label}.{a2.atom_id} = {d:.2f} A "
                f"(not bonded: non-organic element)"
            )
            continue
        if frozenset((k1, k2)) in known_pairs:
            continue  # residues already joined; trust _struct_conn for the exact atoms
        canon = (min(k1, k2), max(k1, k2), a1.atom_id, a2.atom_id)
        found.setdefault(
            canon, InterBond(k1, a1.atom_id, k2, a2.atom_id, "SING", source="distance")
        )
    return list(found.values())


class _SpatialGrid:
    """Minimal uniform-grid neighbour search, so bond detection stays linear in atoms."""

    def __init__(self, cell: float = 3.0):
        self.cell = cell
        self.buckets: Dict[Tuple[int, int, int], List[Tuple[ResidueKey, ChainAtom]]] = {}

    def _idx(self, xyz: Tuple[float, float, float]) -> Tuple[int, int, int]:
        return tuple(int(math.floor(c / self.cell)) for c in xyz)  # type: ignore[return-value]

    def add(self, key: ResidueKey, atom: ChainAtom) -> None:
        self.buckets.setdefault(self._idx(atom.xyz), []).append((key, atom))

    def close_pairs(self, max_dist: float):
        seen: Set[Tuple[int, int]] = set()
        for (bx, by, bz), items in self.buckets.items():
            neigh: List[Tuple[ResidueKey, ChainAtom]] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        neigh.extend(self.buckets.get((bx + dx, by + dy, bz + dz), ()))
            for key1, a1 in items:
                for key2, a2 in neigh:
                    if a1 is a2:
                        continue
                    pair = (id(a1), id(a2)) if id(a1) < id(a2) else (id(a2), id(a1))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    d = _dist(a1.xyz, a2.xyz)
                    if d <= max_dist:
                        yield (key1, a1), (key2, a2), d


# --------------------------------------------------------------------------------------
# the public entry point
# --------------------------------------------------------------------------------------


def chain_residues(
    cif_path: str,
    auth_chain: str,
    include_disconnected_fragments: bool = False,
    detect_bonds_by_distance: bool = True,
    block: Optional[gemmi.cif.Block] = None,
) -> ChainSmilesResult:
    """Work out which residues actually make up the peptide of ``auth_chain``.

    This is the front half of :func:`chain_to_smiles` -- parse the mmCIF, find the
    inter-residue bonds, and walk the covalent component out from the polymer -- stopping
    just before the RDKit assembly step.  Everything it does is CCD-free, so callers that
    only need to *know* the peptide's residues and their coordinates (selections,
    residue counts, visualisation) can skip the ~0.5 GB ``components.cif`` load that a
    :class:`CCDLibrary` requires.

    The returned :class:`ChainSmilesResult` has ``residues``, ``inter_bonds``,
    ``fragments_included`` / ``fragments_excluded``, ``distance_bonds``,
    ``metal_contacts`` and ``warnings`` populated; ``smiles`` and ``assembly`` stay
    ``None`` because those are what the CCD is for.

    ``include_disconnected_fragments`` decides what to do with same-auth-chain residues
    that are *not* covalently attached to the polymer.  The default excludes them (they
    are additives and ions), and either way they are listed in
    :attr:`ChainSmilesResult.fragments_excluded`.

    ``detect_bonds_by_distance`` adds covalent bonds that ``_struct_conn`` omitted, which
    is needed for entries that file a terminal cap as an unlinked fragment.  Turn it off
    to trust the deposited connectivity records exclusively.

    ``block`` lets a caller that has already parsed the file hand the parsed block in.
    Callers walking every chain of an entry should use it: without it each chain costs
    another full parse of the mmCIF, which on a 50-chain assembly is the whole runtime.
    ``cif_path`` is then only used for reporting.
    """
    entry_id = os.path.splitext(os.path.basename(cif_path))[0].upper()
    if entry_id.endswith(".CIF"):  # foo.cif.gz -> FOO
        entry_id = entry_id[:-4]
    result = ChainSmilesResult(cif_path=cif_path, entry_id=entry_id, auth_chain=auth_chain)

    if block is None:
        try:
            block = gemmi.cif.read(cif_path).sole_block()
        except Exception as exc:  # noqa: BLE001
            result.error = f"cannot parse mmCIF: {type(exc).__name__}: {exc}"
            return result

    entry = text(block.find_value("_entry.id"))
    if entry:
        result.entry_id = entry.upper()

    residues = load_chain_residues(block, auth_chain, result.warnings,
                                   observations=result.observations)
    if not residues:
        result.error = f"no non-water atoms found for auth chain {auth_chain!r}"
        return result

    all_asyms = {r.label_asym_id for r in residues.values()}

    bonds: List[InterBond] = []
    bonds.extend(_struct_conn_bonds(block, residues, auth_chain, all_asyms, result))
    conn_pairs = {frozenset((b.res1, b.res2)) for b in bonds}
    bonds.extend(_backbone_bonds(residues, conn_pairs, result.warnings))

    if detect_bonds_by_distance:
        extra = _distance_bonds(residues, bonds, result.metal_contacts)
        for b in extra:
            result.distance_bonds.append(
                f"{residues[b.res1].label}.{b.atom1} - {residues[b.res2].label}.{b.atom2}"
            )
        bonds.extend(extra)

    # seed the covalent walk from the polymer; if the chain has no polymer residues at
    # all, fall back to the largest residue group so something sensible still comes out.
    seeds = [k for k, r in residues.items() if r.is_polymer]
    if not seeds:
        by_asym: Dict[str, List[ResidueKey]] = {}
        for k, r in residues.items():
            by_asym.setdefault(r.label_asym_id, []).append(k)
        biggest = max(by_asym.values(), key=len)
        seeds = biggest
        result.warnings.append(
            f"auth chain {auth_chain} has no polymer residues; seeded from "
            f"{residues[seeds[0]].label_asym_id}"
        )

    keep = _connected_component(residues, bonds, seeds)
    dropped = {k: r for k, r in residues.items() if k not in keep}

    if include_disconnected_fragments and dropped:
        keep |= set(dropped)

    excluded_by_asym: Dict[str, List[str]] = {}
    for k, r in dropped.items():
        if k in keep:
            continue
        excluded_by_asym.setdefault(r.label_asym_id, []).append(r.comp_id)
    result.fragments_excluded = sorted(excluded_by_asym.items())
    # Most dropped residues are the expected case and not an edge case at all: additives
    # and ions are routinely filed under the peptide's auth chain, which is the whole
    # reason fragments are pulled in by connectivity rather than by auth chain. Across
    # this set they are BCL, LMT, GOL, SO4, EDO, CA, MG, ZN -- cofactors and
    # cryoprotectants. Their CCD type does not distinguish them from a cap: ACE, NH2, GOL
    # and SO4 are all NON-POLYMER.
    #
    # What *is* an edge case is a dropped residue the deposition itself declares as part
    # of this polymer -- it has a _pdbx_poly_seq_scheme position in this chain, so
    # _entity_poly says "part of the chain" and _struct_conn then does not bond it. 8WTW-B
    # is that: its C-terminal NH2 sits at sequence position 15 with no bond record and its
    # nearest non-NH2 atom 3.26 A away. That is a contradiction inside one deposition,
    # where an unbonded sulfate is not.
    orphaned = sorted(r.label for r in dropped.values()
                      if r.is_polymer and r.label_seq_id is not None)
    if orphaned and not include_disconnected_fragments:
        result.observations.append(Observation.of(
            "detached_fragment",
            f"{len(orphaned)} residue(s) that _entity_poly declares part of this chain "
            f"have no bond to it, deposited or inferable, and were dropped: "
            f"{', '.join(orphaned)}",
            residues=", ".join(orphaned), n_residues=len(orphaned)))

    kept_residues = {k: v for k, v in residues.items() if k in keep}
    result.fragments_included = sorted({r.label_asym_id for r in kept_residues.values()})
    result.inter_bonds = [b for b in bonds if b.res1 in keep and b.res2 in keep]

    # order residues for reporting: polymer order first, then attached non-polymers
    ordered = sorted(
        kept_residues.values(),
        key=lambda r: (
            0 if r.is_polymer else 1,
            r.label_asym_id,
            r.label_seq_id if r.label_seq_id is not None else _sortable(r.auth_seq_id),
            r.ins_code,
        ),
    )
    result.residues = ordered
    return result


def chain_to_smiles(
    cif_path: str,
    auth_chain: str,
    ccd: CCDLibrary,
    include_disconnected_fragments: bool = False,
    detect_bonds_by_distance: bool = True,
    block: Optional[gemmi.cif.Block] = None,
    max_residues: Optional[int] = None,
) -> ChainSmilesResult:
    """Build one canonical SMILES for ``auth_chain`` of ``cif_path``.

    :func:`chain_residues` picks the residues; this adds the CCD-driven assembly that
    turns them into one RDKit molecule.  Both keyword arguments are passed straight
    through -- see that function for what they mean.

    ``max_residues`` bails out before the assembly on a chain longer than the cap, with
    ``error`` set and ``residues`` still populated so the caller can report the size.  The
    assembly is about three quarters of this function's cost, so a caller sweeping an
    archive should set it rather than build a ribosome subunit it is going to discard.
    """
    result = chain_residues(
        cif_path,
        auth_chain,
        include_disconnected_fragments,
        detect_bonds_by_distance,
        block=block,
    )
    if result.error is not None:
        return result
    if max_residues is not None and len(result.residues) > max_residues:
        result.error = (
            f"{len(result.residues)} residues, above the max_residues={max_residues} cap"
        )
        return result
    ordered = result.residues

    specs = [
        ResidueSpec(
            key=r.key,
            ccd_code=r.comp_id,
            label=r.label,
            only_atoms=r.atom_ids(),
            coords=r.coords(),
            elements=r.elements(),
        )
        for r in ordered
    ]

    asm = assemble(specs, result.inter_bonds, ccd, explicit_h=False)
    result.assembly = asm
    result.warnings.extend(asm.notes)
    for bond, reason in asm.unresolved_bonds:
        result.warnings.append(
            f"unapplied {bond.source or 'bond'} {bond.atom1}-{bond.atom2}: {reason}"
        )
    result.observations.extend(_assembly_observations(asm))
    if asm.mol is None:
        result.error = "could not assemble a valid molecule"
        return result

    if asm.num_fragments() > 1:
        result.observations.append(Observation.of(
            "smiles_disconnected",
            f"the assembled molecule is {asm.num_fragments()} disconnected fragments, so "
            f"no single SMILES describes it; encodings that take one connected molecule "
            f"have to be skipped for this chain",
            n_fragments=asm.num_fragments()))

    result.smiles = canonical_smiles(asm.mol, stereo=True)
    result.smiles_no_stereo = canonical_smiles(asm.mol, stereo=False)
    if result.smiles is None:
        result.error = "molecule assembled but SMILES generation failed"
    return result


def _assembly_observations(asm: Assembly) -> List[Observation]:
    """The assembler's structured findings, as catalogue vocabulary.

    ``Assembly`` already records these as typed fields rather than as sentences, so this
    is a rename rather than a parse. Kept here instead of in ``mol_assembly`` so that the
    assembler stays usable without any notion of an edge-case catalogue.
    """
    out: List[Observation] = []
    if asm.deleted_atoms:
        out.append(Observation.of(
            "leaving_atoms",
            f"{len(asm.deleted_atoms)} atom(s) were displaced to make room for a linkage, "
            f"which is what the CCD's leaving-atom convention describes: "
            f"{', '.join(asm.deleted_atoms)}",
            n_atoms=len(asm.deleted_atoms), atoms=", ".join(asm.deleted_atoms)))
    if asm.ccd_missing:
        out.append(Observation.of(
            "ccd_component_missing",
            f"components.cif defines no entry for {', '.join(asm.ccd_missing)}, so those "
            f"residues were built from coordinates alone and their bond orders are "
            f"perceived rather than declared",
            components=", ".join(asm.ccd_missing)))
    if asm.perceived_connectivity:
        out.append(Observation.of(
            "perceived_connectivity",
            f"{len(asm.perceived_connectivity)} residue(s) had their connectivity "
            f"perceived from coordinates: {', '.join(asm.perceived_connectivity)}",
            n_residues=len(asm.perceived_connectivity),
            residues=", ".join(asm.perceived_connectivity)))
    for bond, reason in asm.unresolved_bonds:
        out.append(Observation.of(
            "bond_not_applied",
            f"a declared {bond.source or 'bond'} {bond.atom1}-{bond.atom2} could not be "
            f"applied: {reason}",
            atom1=bond.atom1, atom2=bond.atom2,
            conn_type=bond.source or "", reason=reason))
    if asm.arbitrary_bond_choices:
        out.append(Observation.of(
            "unresolvable_bond_choice",
            f"{len(asm.arbitrary_bond_choices)} over-subscribed atom(s) whose candidate "
            f"bonds the evidence does not separate, so the surviving bond is an arbitrary "
            f"pick: {'; '.join(asm.arbitrary_bond_choices)}",
            n_atoms=len(asm.arbitrary_bond_choices),
            atoms="; ".join(asm.arbitrary_bond_choices)))
    if asm.overvalent_atoms:
        out.append(Observation.of(
            "overvalent_atom",
            f"{len(asm.overvalent_atoms)} atom(s) were asked to hold more bonds than the "
            f"element can, with nothing left to displace: "
            f"{', '.join(asm.overvalent_atoms)}",
            n_atoms=len(asm.overvalent_atoms), atoms=", ".join(asm.overvalent_atoms)))
    return out


def _sortable(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _chain_from_filename(path: str) -> Optional[str]:
    """Recover the chain token from a ``{PDB}_{CHAIN}.cif``-style filename."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    return parts[1] if len(parts) >= 2 and parts[1] else None


def pairs_from_config_dir(config_dir: str, cif_dir: str) -> List[Tuple[str, str]]:
    """Build (cif path, auth chain) pairs from ``{PDB}_{CHAIN}_*.json`` config filenames.

    The mmCIFs here are named ``{PDB}.cif`` with no chain token, so the chain has to come
    from somewhere else; the config directory is the natural source.
    """
    jobs: List[Tuple[str, str]] = []
    for name in sorted(os.listdir(config_dir)):
        if not name.lower().endswith(".json"):
            continue
        parts = os.path.splitext(name)[0].split("_")
        if len(parts) < 2:
            continue
        pdb, chain = parts[0].upper(), parts[1]
        path = os.path.join(cif_dir, f"{pdb}.cif")
        if os.path.exists(path):
            jobs.append((path, chain))
    return jobs


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import csv

    ap = argparse.ArgumentParser(
        description="Convert a peptide chain of an mmCIF into one canonical SMILES."
    )
    ap.add_argument(
        "args",
        nargs="*",
        metavar="CIF...[ CHAIN]",
        help="mmCIF file(s); a trailing non-file argument is taken as the auth_asym_id",
    )
    ap.add_argument("-c", "--chain", help="auth_asym_id to extract")
    ap.add_argument("--components", default="components.cif")
    ap.add_argument(
        "--chain-from-filename",
        action="store_true",
        help="take the chain from a {PDB}_{CHAIN}.cif style filename",
    )
    ap.add_argument(
        "--from-configs",
        metavar="DIR",
        help="process every (cif, chain) pair implied by {PDB}_{CHAIN}_*.json names in DIR "
        "(the mmCIFs here are {PDB}.cif and carry no chain token of their own)",
    )
    ap.add_argument(
        "--cifs",
        default="cifs_used",
        help="directory holding {PDB}.cif, used with --from-configs",
    )
    ap.add_argument(
        "--include-disconnected",
        action="store_true",
        help="also include same-auth-chain fragments with no covalent link to the peptide",
    )
    ap.add_argument("--tsv", help="write a tab-separated report here")
    ap.add_argument("--no-stereo", action="store_true", help="print the graph-only SMILES")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    ccd = CCDLibrary(args.components, verbose=args.verbose)

    # A trailing argument that is not an existing path is the chain id, so both
    # `prog file.cif D` and `prog -c D file.cif` work.
    positional = list(args.args)
    chain = args.chain
    if chain is None and len(positional) > 1 and not os.path.exists(positional[-1]):
        chain = positional.pop()

    jobs: List[Tuple[str, str]] = []
    if args.from_configs:
        jobs = pairs_from_config_dir(args.from_configs, args.cifs)
    for path in positional:
        if chain is not None and not args.chain_from_filename:
            jobs.append((path, chain))
            continue
        ch = _chain_from_filename(path)
        if ch is None:
            print(
                f"! cannot infer a chain from {path} -- pass a chain explicitly, or use "
                f"--from-configs to take chains from config filenames",
                file=sys.stderr,
            )
            continue
        jobs.append((path, ch))
    if not jobs:
        ap.error("no (cif, chain) pairs to process")

    rows = []
    failures = 0
    for path, chain in jobs:
        res = chain_to_smiles(
            path, chain, ccd, include_disconnected_fragments=args.include_disconnected
        )
        smi = res.smiles_no_stereo if args.no_stereo else res.smiles
        if res.ok:
            print(f"{res.entry_id}\t{chain}\t{smi}")
        else:
            failures += 1
            print(f"{res.entry_id}\t{chain}\tERROR: {res.error}", file=sys.stderr)
        if args.verbose:
            print(f"   {res.summary()}", file=sys.stderr)
            for w in res.warnings:
                print(f"   warn: {w}", file=sys.stderr)
        rows.append(
            {
                "entry_id": res.entry_id,
                "auth_chain": chain,
                "n_residues": len(res.residues),
                "residues": " ".join(res.residue_codes()),
                "fragments_included": "+".join(res.fragments_included),
                "fragments_excluded": ";".join(
                    f"{a}:{','.join(c)}" for a, c in res.fragments_excluded
                ),
                "n_inter_bonds": len(res.inter_bonds),
                "ccd_missing": ",".join(res.ccd_missing()),
                "bond_orders_authoritative": res.bond_orders_authoritative,
                "n_mol_fragments": res.num_fragments(),
                "smiles": res.smiles or "",
                "smiles_no_stereo": res.smiles_no_stereo or "",
                "error": res.error or "",
                "warnings": " | ".join(res.warnings),
            }
        )

    if args.tsv:
        with open(args.tsv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.tsv} ({len(rows)} rows)", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
