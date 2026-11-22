"""Indexed random access to the PDB Chemical Component Dictionary (``components.cif``).

``components.cif`` is ~0.5 GB and holds ~49k ``data_<CCD>`` blocks.  Parsing the whole
file with gemmi takes minutes and a lot of RAM, so this module builds a one-time
byte-offset index (``code -> (start, end)``) and then slices out single blocks on
demand.  The index is pickled next to the source file (or in ``cache_dir``) and keyed
on the source's size + mtime, so it is rebuilt automatically if ``components.cif``
changes.

Typical use::

    from modules.mmcif_reading.ccd_library import CCDLibrary
    ccd = CCDLibrary("components.cif")
    comp = ccd.component("TRP")
    mol = comp.mol()                    # RDKit Mol, explicit H, 3D conformer, stereo assigned
    comp.leaving_atoms                  # {'OXT', 'HXT', 'H2', ...}

For "does this chemistry exist anywhere in the CCD?" questions there is a reverse
index from canonical SMILES back to CCD codes::

    idx = ccd.smiles_index()            # built once, cached to disk (slow first time)
    idx.lookup_graph(smiles_without_stereo)   # -> ['TRP', ...]
"""

from __future__ import annotations

import os
import pickle
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem  # noqa: F401  (registers conformer helpers)
from rdkit.Geometry import Point3D

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.mmcif_reading.cif_values import as_float, as_int_or, clean

RDLogger.DisableLog("rdApp.*")

__all__ = [
    "CCDLibrary",
    "CCDComponent",
    "CCDAtom",
    "CCDBond",
    "SmilesIndex",
    "element_to_atomic_num",
    "BOND_ORDER_MAP",
]


# --------------------------------------------------------------------------------------
# element / bond-order helpers
# --------------------------------------------------------------------------------------

_PT = Chem.GetPeriodicTable()

# upper-cased element symbol -> atomic number, built from RDKit's periodic table so we
# do not hand-maintain a table.  mmCIF/CCD write symbols upper-cased ("FE", "CL").
_ELEMENT_BY_UPPER: Dict[str, int] = {}
for _z in range(1, 119):
    try:
        _sym = _PT.GetElementSymbol(_z)
    except Exception:
        continue
    if _sym:
        _ELEMENT_BY_UPPER.setdefault(_sym.upper(), _z)

# Deuterium/tritium are written as their own "element" in the CCD.
_ELEMENT_BY_UPPER["D"] = 1
_ELEMENT_BY_UPPER["T"] = 1
# "X"/"*" appear as placeholders in a handful of components.
_ELEMENT_BY_UPPER["X"] = 0
_ELEMENT_BY_UPPER["*"] = 0


def element_to_atomic_num(symbol: str) -> int:
    """Map an mmCIF/CCD ``type_symbol`` to an atomic number (0 = dummy/unknown)."""
    if not symbol:
        return 0
    return _ELEMENT_BY_UPPER.get(symbol.strip().upper(), 0)


BOND_ORDER_MAP = {
    "SING": Chem.BondType.SINGLE,
    "SINGLE": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "DOUBLE": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
    "TRIPLE": Chem.BondType.TRIPLE,
    "QUAD": Chem.BondType.QUADRUPLE,
    "QUADRUPLE": Chem.BondType.QUADRUPLE,
    "AROM": Chem.BondType.AROMATIC,
    "AROMATIC": Chem.BondType.AROMATIC,
    "DELO": Chem.BondType.SINGLE,  # delocalised; treated as single + aromatic flag
    "PI": Chem.BondType.SINGLE,
    "POLY": Chem.BondType.SINGLE,
}


# --------------------------------------------------------------------------------------
# component data model
# --------------------------------------------------------------------------------------


@dataclass
class CCDAtom:
    atom_id: str
    element: str
    charge: int = 0
    leaving: bool = False
    aromatic: bool = False
    stereo_config: Optional[str] = None
    backbone: bool = False
    n_terminal: bool = False
    c_terminal: bool = False
    xyz_ideal: Optional[Tuple[float, float, float]] = None
    xyz_model: Optional[Tuple[float, float, float]] = None

    @property
    def is_hydrogen(self) -> bool:
        return self.element.upper() in ("H", "D", "T")


@dataclass
class CCDBond:
    atom_1: str
    atom_2: str
    order: str = "SING"
    aromatic: bool = False


@dataclass
class CCDComponent:
    """One ``data_<code>`` block of the CCD, reduced to what molecule building needs."""

    code: str
    name: Optional[str] = None
    comp_type: Optional[str] = None
    formula: Optional[str] = None
    formal_charge: int = 0
    parent: Optional[str] = None  # mon_nstd_parent_comp_id
    one_letter_code: Optional[str] = None
    release_status: Optional[str] = None
    replaced_by: Optional[str] = None
    atoms: List[CCDAtom] = field(default_factory=list)
    bonds: List[CCDBond] = field(default_factory=list)
    descriptors: Dict[str, str] = field(default_factory=dict)

    # -- convenience -------------------------------------------------------------
    @property
    def atom_ids(self) -> List[str]:
        return [a.atom_id for a in self.atoms]

    @property
    def heavy_atom_ids(self) -> List[str]:
        return [a.atom_id for a in self.atoms if not a.is_hydrogen]

    @property
    def leaving_atoms(self) -> set:
        return {a.atom_id for a in self.atoms if a.leaving}

    @property
    def is_peptide_like(self) -> bool:
        t = (self.comp_type or "").upper()
        if "PEPTIDE" in t or "AMINO" in t:
            return True
        # some modified residues are typed NON-POLYMER but carry backbone flags
        return any(a.backbone for a in self.atoms)

    @property
    def n_terminal_link_atom(self) -> Optional[str]:
        """The atom a preceding residue bonds *to*.

        Read from ``pdbx_n_terminal_atom_flag`` rather than assumed to be ``N``: modified
        and cap components name it whatever they like (XT9 uses ``N28``, A1A2I ``NAB``),
        and hard-coding ``N`` silently fails to link them.
        """
        return self._link_atom(n_terminal=True, element="N")

    @property
    def c_terminal_link_atom(self) -> Optional[str]:
        """The carbonyl carbon a following residue bonds to (never ``OXT``)."""
        return self._link_atom(n_terminal=False, element="C")

    def _link_atom(self, n_terminal: bool, element: str) -> Optional[str]:
        flagged = [
            a
            for a in self.atoms
            if (a.n_terminal if n_terminal else a.c_terminal)
            and not a.leaving
            and a.element.upper() == element
        ]
        if not flagged:
            return None
        # prefer the conventional name when several atoms carry the flag
        for a in flagged:
            if a.atom_id == element:
                return a.atom_id
        return flagged[0].atom_id

    def atom(self, atom_id: str) -> Optional[CCDAtom]:
        for a in self.atoms:
            if a.atom_id == atom_id:
                return a
        return None

    def bonds_of(self, atom_id: str) -> List[CCDBond]:
        return [b for b in self.bonds if atom_id in (b.atom_1, b.atom_2)]

    def has_usable_ideal_coords(self) -> bool:
        pts = [a.xyz_ideal for a in self.atoms if a.xyz_ideal is not None]
        if len(pts) < max(2, len(self.atoms) // 2):
            return False
        return not all(abs(x) < 1e-6 and abs(y) < 1e-6 and abs(z) < 1e-6 for x, y, z in pts)

    def has_usable_model_coords(self) -> bool:
        pts = [a.xyz_model for a in self.atoms if a.xyz_model is not None]
        if len(pts) < max(2, len(self.atoms) // 2):
            return False
        return not all(abs(x) < 1e-6 and abs(y) < 1e-6 and abs(z) < 1e-6 for x, y, z in pts)

    # -- molecule ----------------------------------------------------------------
    def mol(
        self,
        explicit_h: bool = True,
        assign_stereo: bool = True,
        sanitize: bool = True,
    ) -> Optional[Chem.Mol]:
        """Build an RDKit ``Mol`` for this component.

        Bond orders come from ``_chem_comp_bond.value_order`` (the CCD stores Kekule
        orders, so aromaticity is left to RDKit's perception).  A conformer is attached
        from the ideal coordinates (falling back to the model coordinates), which is what
        lets ``AssignStereochemistryFrom3D`` recover the correct chirality.

        Every atom carries the property ``ccd_atom_id`` so callers can map back to CCD
        atom names, and ``ccd_leaving`` / ``ccd_code`` for linkage bookkeeping.
        """
        if not self.atoms:
            return None

        rw = Chem.RWMol()
        idx_by_name: Dict[str, int] = {}
        for a in self.atoms:
            z = element_to_atomic_num(a.element)
            atom = Chem.Atom(z)
            atom.SetFormalCharge(a.charge)
            atom.SetNoImplicit(False)
            if a.element.upper() == "D":
                atom.SetIsotope(2)
            elif a.element.upper() == "T":
                atom.SetIsotope(3)
            atom.SetProp("ccd_atom_id", a.atom_id)
            atom.SetProp("ccd_code", self.code)
            atom.SetBoolProp("ccd_leaving", a.leaving)
            idx_by_name[a.atom_id] = rw.AddAtom(atom)

        for b in self.bonds:
            i, j = idx_by_name.get(b.atom_1), idx_by_name.get(b.atom_2)
            if i is None or j is None or i == j:
                continue
            if rw.GetBondBetweenAtoms(i, j) is not None:
                continue
            bt = BOND_ORDER_MAP.get(b.order.upper(), Chem.BondType.SINGLE)
            rw.AddBond(i, j, bt)

        mol = rw.GetMol()

        # attach a conformer so stereo can be read off 3D
        coords = None
        if self.has_usable_ideal_coords():
            coords = [a.xyz_ideal for a in self.atoms]
        elif self.has_usable_model_coords():
            coords = [a.xyz_model for a in self.atoms]
        if coords is not None:
            conf = Chem.Conformer(mol.GetNumAtoms())
            conf.Set3D(True)
            for i, xyz in enumerate(coords):
                x, y, z = xyz if xyz is not None else (0.0, 0.0, 0.0)
                conf.SetAtomPosition(i, Point3D(x, y, z))
            mol.AddConformer(conf, assignId=True)

        if sanitize:
            mol, _ = sanitize_mol(mol)
            if mol is None:
                return None

        if assign_stereo and mol.GetNumConformers():
            try:
                Chem.AssignStereochemistryFrom3D(mol)
            except Exception:
                pass

        if not explicit_h:
            try:
                mol = Chem.RemoveHs(mol, sanitize=False)
                mol, _ = sanitize_mol(mol)
            except Exception:
                return None
        return mol


# --------------------------------------------------------------------------------------
# sanitization with graceful degradation
# --------------------------------------------------------------------------------------

_FULL = Chem.SanitizeFlags.SANITIZE_ALL
_NO_KEKULIZE = _FULL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
_NO_KEK_NO_PROPS = _NO_KEKULIZE ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
_MINIMAL = (
    Chem.SanitizeFlags.SANITIZE_SYMMRINGS
    | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
    | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION
    | Chem.SanitizeFlags.SANITIZE_ADJUSTHS
)


def _repair_hypervalent_n_o(mol: Chem.Mol) -> bool:
    """Give a formal +1 to a neutral N with four bonds or a neutral O with three.

    This repairs a specific and real class of CCD defect rather than papering over bad
    input generally.  ``WGB`` stores its nitro group as ``N02`` with charge -1 bonded
    ``O03`` single, ``O04`` double and ``C09`` single -- four bond orders on a formally
    negative nitrogen, which no valence model accepts, and the component's own
    ``SMILES_CANONICAL`` is invalid in exactly the same way.  Charging the nitrogen
    recovers the intended ``[N+](=O)O``.

    Returns True if anything changed, so the caller can retry a full sanitization instead
    of dropping to a reduced one that would leave implicit hydrogens unassigned.
    """
    changed = False
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() > 0:
            continue
        order = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
        z = atom.GetAtomicNum()
        # set the charge the bond orders imply, rather than nudging by one: WGB stores the
        # nitro nitrogen at -1, so incrementing would only reach neutral and still fail
        if (z == 7 and order == 4) or (z == 8 and order == 3):
            atom.SetFormalCharge(1)
            changed = True
    return changed


def sanitize_mol(mol: Chem.Mol) -> Tuple[Optional[Chem.Mol], Optional[str]]:
    """Sanitize with progressive fallbacks.

    Returns ``(mol, note)``.  ``note`` is ``None`` on a clean full sanitization and
    otherwise describes which fallback tier was needed -- worth recording, because a
    molecule that only survives a reduced sanitization may still produce a usable
    SMILES but is a hint that the input chemistry is odd.
    """
    if mol is None:
        return None, "mol is None"
    for flags, note in (
        (_FULL, None),
        (_FULL, "sanitize: charged a hypervalent neutral N/O"),
        (_NO_KEKULIZE, "sanitize: skipped kekulization"),
        (_NO_KEK_NO_PROPS, "sanitize: skipped kekulization + property checks"),
        (_MINIMAL, "sanitize: minimal only"),
    ):
        m = Chem.Mol(mol)
        if note == "sanitize: charged a hypervalent neutral N/O":
            if not _repair_hypervalent_n_o(m):
                continue  # nothing to repair, so this tier is identical to the first
        try:
            Chem.SanitizeMol(m, sanitizeOps=flags, catchErrors=False)
            return m, note
        except Exception as exc:  # noqa: BLE001 - rdkit raises many types
            last = f"{type(exc).__name__}: {exc}"
    return None, f"sanitize failed: {last}"


def is_delocalised_imine(bond: Chem.Bond) -> bool:
    """True for a C=N inside an amidine or guanidinium, where E/Z has no meaning.

    The group is a delocalised cation; the Kekule structure picks one C=N arbitrarily, so
    the apparent geometry depends on which coordinate set the molecule came from.
    """
    if bond.GetBondType() != Chem.BondType.DOUBLE:
        return False
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    if {a.GetAtomicNum(), b.GetAtomicNum()} != {6, 7}:
        return False
    carbon = a if a.GetAtomicNum() == 6 else b
    return sum(1 for n in carbon.GetNeighbors() if n.GetAtomicNum() == 7) >= 2


def _clear_delocalised_imine_stereo(mol: Chem.Mol) -> None:
    """Drop E/Z stereo from C=N bonds inside amidine/guanidinium groups.

    A guanidinium or amidine is a delocalised cation: the Kekule structure picks one C=N
    arbitrarily, so its apparent E/Z depends on which coordinate set the molecule was built
    from and carries no chemical meaning.  Left in place it produces spurious mismatches
    between an experimental structure and a CCD-derived reconstruction of the same
    molecule.  C=C stereo -- the kind that matters, as in an olefin staple -- is untouched.
    """
    for bond in mol.GetBonds():
        if not is_delocalised_imine(bond):
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        # the SMILES writer also reads E/Z off the directions of the adjacent single
        # bonds, so clearing the stereo flag alone would leave the setting in place
        for neighbour in list(a.GetBonds()) + list(b.GetBonds()):
            if neighbour.GetBondType() == Chem.BondType.SINGLE:
                neighbour.SetBondDir(Chem.BondDir.NONE)


def canonical_smiles(mol: Chem.Mol, stereo: bool = True) -> Optional[str]:
    """Canonical SMILES, optionally stereo-blind.

    Both sides of a comparison must be produced by this same function for string equality
    to be meaningful. That guarantee is why the normalisation steps below are **not**
    wrapped in ``try: ... except Exception: pass``.

    They were. Each of ``RemoveHs``, ``RemoveStereochemistry`` and
    ``_clear_delocalised_imine_stereo`` had its own swallowed exception, and a swallowed
    one does not fail -- it returns a *differently normalised* string, which then compares
    unequal to a string this same function produced from the same molecule. The guard broke
    exactly the property the docstring promises, and silently, which is worse than no guard:
    the failure surfaced as two molecules looking different.

    So they raise. If ``RemoveHs`` cannot run on a molecule, the caller has handed over
    something the rest of the pipeline has no business comparing, and it should hear about
    it here rather than get a string that means something else.

    The one guard that stays is around ``MolToSmiles`` itself, and it is a fallback rather
    than a swallow: a molecule that has not been kekulised raises, and re-sanitising without
    kekulisation is a real second attempt that produces the same canonical form when it
    works. ``None`` is a documented return value, so a caller must already handle it.
    """
    if mol is None:
        return None
    m = Chem.Mol(mol)
    m = Chem.RemoveHs(m, sanitize=False)
    if not stereo:
        Chem.RemoveStereochemistry(m)
    else:
        _clear_delocalised_imine_stereo(m)
    try:
        return Chem.MolToSmiles(m, isomericSmiles=stereo, canonical=True)
    except Exception:  # noqa: BLE001 - rdkit raises several unrelated types here
        Chem.SanitizeMol(m, sanitizeOps=_NO_KEKULIZE, catchErrors=True)
        return Chem.MolToSmiles(m, isomericSmiles=stereo, canonical=True)


def smiles_atom_order(mol: Chem.Mol, expected: str):
    """``(order, mol)`` where output position *j* of ``expected`` is atom ``order[j]``.

    ``None`` when the molecule no longer serialises to the string it is being matched
    against, which is the only thing that makes the order trustworthy.

    Kept beside ``canonical_smiles`` because it has to take the identical route through
    RDKit -- ``RemoveHs``, then ``_clear_delocalised_imine_stereo``, then an isomeric
    canonical ``MolToSmiles``. ``canonical_smiles`` is what wrote the SMILES in a Protenix
    config, and a different route can canonicalise the same molecule to a different atom
    order, which would silently pair every predicted atom with the wrong reference atom.
    Two functions in two files drift apart; two functions in view of each other do not.
    """
    m = Chem.Mol(mol)
    try:
        m = Chem.RemoveHs(m, sanitize=False)
    except Exception:                       # noqa: BLE001
        pass
    try:
        _clear_delocalised_imine_stereo(m)
    except Exception:                       # noqa: BLE001
        pass
    try:
        written = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    except Exception:                       # noqa: BLE001
        return None
    if written != expected:
        return None
    raw = m.GetPropsAsDict(includePrivate=True, includeComputed=True) \
           .get("_smilesAtomOutputOrder")
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = [int(t) for t in raw.strip("[] ,").replace(",", " ").split()]
    return [int(i) for i in raw], m


# --------------------------------------------------------------------------------------
# the library / index
# --------------------------------------------------------------------------------------

_DATA_RE = re.compile(rb"^data_(\S+)\s*$")


class CCDLibrary:
    """Byte-offset indexed reader over ``components.cif``."""

    INDEX_VERSION = 2

    def __init__(
        self,
        path: str,
        cache_dir: Optional[str] = None,
        verbose: bool = False,
        cache_size: Optional[int] = None,
    ):
        """``cache_size`` bounds the parsed-component cache; ``None`` keeps everything.

        A parsed :class:`CCDComponent` costs roughly 37 kB, so a process that walks the
        whole archive ends up holding ~2 GB once it has seen all 51k definitions.  That is
        fine for one process and fatal for 128 of them, so archive-scale callers should
        pass a bound.  A miss re-parses in about 0.3 ms, and the standard residues stay
        resident under any sane bound, so the cost is not measurable in practice.
        """
        self.path = os.path.abspath(path)
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        self.cache_dir = os.path.abspath(cache_dir or os.path.dirname(self.path))
        self.verbose = verbose
        self.cache_size = cache_size
        self._offsets: Dict[str, Tuple[int, int]] = {}
        self._component_cache: "OrderedDict[str, Optional[CCDComponent]]" = OrderedDict()
        self._smiles_index: Optional["SmilesIndex"] = None
        self._load_or_build_index()

    # -- index ------------------------------------------------------------------
    def _cache_path(self, suffix: str) -> str:
        st = os.stat(self.path)
        base = os.path.basename(self.path)
        stamp = f"{st.st_size}_{int(st.st_mtime)}"
        return os.path.join(self.cache_dir, f".{base}.{stamp}.v{self.INDEX_VERSION}.{suffix}")

    def _load_or_build_index(self) -> None:
        cache = self._cache_path("offsets.pkl")
        if os.path.exists(cache):
            try:
                with open(cache, "rb") as fh:
                    self._offsets = pickle.load(fh)
                if self.verbose:
                    print(f"[ccd] loaded index for {len(self._offsets)} components from {cache}")
                return
            except Exception:
                pass
        self._offsets = self._scan_offsets()
        try:
            with open(cache, "wb") as fh:
                pickle.dump(self._offsets, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except OSError:
            pass
        if self.verbose:
            print(f"[ccd] built index for {len(self._offsets)} components")

    def _scan_offsets(self) -> Dict[str, Tuple[int, int]]:
        """Locate every ``data_<code>`` block start.

        A ``data_`` token is only honoured at the start of a line *outside* a
        semicolon-delimited multi-line text field, so text values that happen to
        contain ``data_...`` cannot create phantom blocks.
        """
        offsets: Dict[str, Tuple[int, int]] = {}
        starts: List[Tuple[str, int]] = []
        in_text_field = False
        pos = 0
        with open(self.path, "rb") as fh:
            for raw in fh:
                if raw.startswith(b";"):
                    in_text_field = not in_text_field
                elif not in_text_field:
                    m = _DATA_RE.match(raw)
                    if m:
                        starts.append((m.group(1).decode("ascii", "replace"), pos))
                pos += len(raw)
        total = pos
        for i, (code, start) in enumerate(starts):
            end = starts[i + 1][1] if i + 1 < len(starts) else total
            # last definition wins if a code somehow repeats
            offsets[code] = (start, end)
        return offsets

    # -- access -----------------------------------------------------------------
    def __contains__(self, code: str) -> bool:
        return self._norm(code) in self._offsets

    def __len__(self) -> int:
        return len(self._offsets)

    @staticmethod
    def _norm(code: str) -> str:
        return (code or "").strip().upper()

    def codes(self) -> Iterable[str]:
        return self._offsets.keys()

    def block_text(self, code: str) -> Optional[str]:
        loc = self._offsets.get(self._norm(code))
        if loc is None:
            return None
        start, end = loc
        with open(self.path, "rb") as fh:
            fh.seek(start)
            raw = fh.read(end - start)
        return raw.decode("utf-8", "replace")

    def block(self, code: str) -> Optional[gemmi.cif.Block]:
        text = self.block_text(code)
        if text is None:
            return None
        try:
            return gemmi.cif.read_string(text).sole_block()
        except Exception:
            return None

    def component(self, code: str) -> Optional[CCDComponent]:
        key = self._norm(code)
        if key in self._component_cache:
            if self.cache_size is not None:
                self._component_cache.move_to_end(key)
            return self._component_cache[key]
        comp = self._parse_component(key)
        self._component_cache[key] = comp
        if self.cache_size is not None:
            while len(self._component_cache) > self.cache_size:
                self._component_cache.popitem(last=False)
        return comp

    def _parse_component(self, code: str) -> Optional[CCDComponent]:
        blk = self.block(code)
        if blk is None:
            return None
        comp = CCDComponent(
            code=code,
            name=clean(blk.find_value("_chem_comp.name")),
            comp_type=clean(blk.find_value("_chem_comp.type")),
            formula=clean(blk.find_value("_chem_comp.formula")),
            formal_charge=as_int_or(blk.find_value("_chem_comp.pdbx_formal_charge"), 0),
            parent=clean(blk.find_value("_chem_comp.mon_nstd_parent_comp_id")),
            one_letter_code=clean(blk.find_value("_chem_comp.one_letter_code")),
            release_status=clean(blk.find_value("_chem_comp.pdbx_release_status")),
            replaced_by=clean(blk.find_value("_chem_comp.pdbx_replaced_by")),
        )

        atom_cols = [
            "atom_id",
            "type_symbol",
            "charge",
            "pdbx_leaving_atom_flag",
            "pdbx_aromatic_flag",
            "pdbx_stereo_config",
            "pdbx_backbone_atom_flag",
            "pdbx_n_terminal_atom_flag",
            "pdbx_c_terminal_atom_flag",
            "pdbx_model_Cartn_x_ideal",
            "pdbx_model_Cartn_y_ideal",
            "pdbx_model_Cartn_z_ideal",
            "model_Cartn_x",
            "model_Cartn_y",
            "model_Cartn_z",
        ]
        table = _find_loose(blk, "_chem_comp_atom.", atom_cols)
        for row in table:
            aid = clean(row.get("atom_id"))
            if aid is None:
                continue
            xi, yi, zi = (
                as_float(row.get("pdbx_model_Cartn_x_ideal")),
                as_float(row.get("pdbx_model_Cartn_y_ideal")),
                as_float(row.get("pdbx_model_Cartn_z_ideal")),
            )
            xm, ym, zm = (
                as_float(row.get("model_Cartn_x")),
                as_float(row.get("model_Cartn_y")),
                as_float(row.get("model_Cartn_z")),
            )
            comp.atoms.append(
                CCDAtom(
                    atom_id=aid,
                    element=clean(row.get("type_symbol")) or "X",
                    charge=as_int_or(row.get("charge"), 0),
                    leaving=(clean(row.get("pdbx_leaving_atom_flag")) or "N").upper() == "Y",
                    aromatic=(clean(row.get("pdbx_aromatic_flag")) or "N").upper() == "Y",
                    stereo_config=clean(row.get("pdbx_stereo_config")),
                    backbone=(clean(row.get("pdbx_backbone_atom_flag")) or "N").upper() == "Y",
                    n_terminal=(clean(row.get("pdbx_n_terminal_atom_flag")) or "N").upper() == "Y",
                    c_terminal=(clean(row.get("pdbx_c_terminal_atom_flag")) or "N").upper() == "Y",
                    xyz_ideal=None if None in (xi, yi, zi) else (xi, yi, zi),
                    xyz_model=None if None in (xm, ym, zm) else (xm, ym, zm),
                )
            )

        bond_cols = ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"]
        for row in _find_loose(blk, "_chem_comp_bond.", bond_cols):
            a1, a2 = clean(row.get("atom_id_1")), clean(row.get("atom_id_2"))
            if not a1 or not a2:
                continue
            comp.bonds.append(
                CCDBond(
                    atom_1=a1,
                    atom_2=a2,
                    order=(clean(row.get("value_order")) or "SING").upper(),
                    aromatic=(clean(row.get("pdbx_aromatic_flag")) or "N").upper() == "Y",
                )
            )

        for row in _find_loose(blk, "_pdbx_chem_comp_descriptor.", ["type", "descriptor", "program"]):
            dtype = clean(row.get("type"))
            desc = clean(row.get("descriptor"))
            if dtype and desc:
                comp.descriptors.setdefault(dtype.upper(), desc)
        return comp

    # -- reverse SMILES index ----------------------------------------------------
    def smiles_index(self, rebuild: bool = False, verbose: bool = False) -> "SmilesIndex":
        """Canonical-SMILES -> CCD codes, over every component in the dictionary.

        Building walks all ~49k components through RDKit, so it takes a few minutes the
        first time; the result is pickled and reused.
        """
        if self._smiles_index is not None and not rebuild:
            return self._smiles_index
        cache = self._cache_path("smiles_index.pkl")
        if os.path.exists(cache) and not rebuild:
            try:
                with open(cache, "rb") as fh:
                    payload = pickle.load(fh)
                self._smiles_index = SmilesIndex(**payload)
                return self._smiles_index
            except Exception:
                pass

        by_graph: Dict[str, List[str]] = {}
        by_stereo: Dict[str, List[str]] = {}
        smiles_by_code: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
        failures: List[str] = []
        codes = sorted(self._offsets)
        for n, code in enumerate(codes, 1):
            if verbose and n % 2000 == 0:
                print(f"[ccd] smiles index {n}/{len(codes)}")
            comp = self._parse_component(code)  # bypass the per-object cache
            if comp is None or not comp.atoms:
                failures.append(code)
                continue
            mol = comp.mol(explicit_h=False)
            if mol is None:
                failures.append(code)
                continue
            g = canonical_smiles(mol, stereo=False)
            s = canonical_smiles(mol, stereo=True)
            smiles_by_code[code] = (g, s)
            if g:
                by_graph.setdefault(g, []).append(code)
            if s:
                by_stereo.setdefault(s, []).append(code)
        payload = dict(
            by_graph=by_graph,
            by_stereo=by_stereo,
            smiles_by_code=smiles_by_code,
            failures=failures,
        )
        try:
            with open(cache, "wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except OSError:
            pass
        self._smiles_index = SmilesIndex(**payload)
        return self._smiles_index


@dataclass
class SmilesIndex:
    by_graph: Dict[str, List[str]]
    by_stereo: Dict[str, List[str]]
    smiles_by_code: Dict[str, Tuple[Optional[str], Optional[str]]]
    failures: List[str]

    def lookup_graph(self, smiles: Optional[str]) -> List[str]:
        if not smiles:
            return []
        return list(self.by_graph.get(smiles, []))

    def lookup_stereo(self, smiles: Optional[str]) -> List[str]:
        if not smiles:
            return []
        return list(self.by_stereo.get(smiles, []))


def _find_loose(
    blk: gemmi.cif.Block, prefix: str, columns: Sequence[str]
) -> List[Dict[str, str]]:
    """Read a loop tolerating absent columns (CCD blocks vary in which tags they carry)."""
    present = [c for c in columns if len(blk.find_loop(prefix + c)) or blk.find_value(prefix + c)]
    if not present:
        return []
    # every name in `present` was verified above, so none need the ?optional marker
    # (gemmi additionally forbids an optional tag in first position).
    table = blk.find(prefix, list(present))
    rows: List[Dict[str, str]] = []
    for row in table:
        d: Dict[str, str] = {}
        for i, col in enumerate(present):
            try:
                if row.has(i):
                    d[col] = row[i]
            except Exception:
                continue
        rows.append(d)
    return rows


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Inspect components.cif via the byte-offset index.")
    ap.add_argument("--components", default="components.cif")
    ap.add_argument("codes", nargs="*", help="CCD codes to describe")
    ap.add_argument("--build-smiles-index", action="store_true")
    ap.add_argument("--find-smiles", help="look up CCD codes whose graph matches this SMILES")
    args = ap.parse_args(argv)

    ccd = CCDLibrary(args.components, verbose=True)
    print(f"{len(ccd)} components indexed")

    if args.build_smiles_index or args.find_smiles:
        idx = ccd.smiles_index(verbose=True)
        print(f"smiles index: {len(idx.by_graph)} graph keys, {len(idx.failures)} build failures")
        if args.find_smiles:
            q = Chem.MolFromSmiles(args.find_smiles)
            key = canonical_smiles(q, stereo=False) if q else args.find_smiles
            print("graph matches:", idx.lookup_graph(key))
            print("stereo matches:", idx.lookup_stereo(args.find_smiles))

    for code in args.codes:
        comp = ccd.component(code)
        if comp is None:
            print(f"{code}: NOT IN components.cif")
            continue
        mol = comp.mol(explicit_h=False)
        print(
            f"{code}: {comp.name} | type={comp.comp_type} | parent={comp.parent} "
            f"| {len(comp.heavy_atom_ids)} heavy atoms | leaving={sorted(comp.leaving_atoms)}"
        )
        print(f"   SMILES: {canonical_smiles(mol, stereo=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
