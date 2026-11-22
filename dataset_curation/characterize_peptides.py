#!/usr/bin/env python3
"""
characterize_peptides.py
========================

Read a peptide chain out of an mmCIF and describe it completely enough that a
*model-specific* config builder can be written without touching an mmCIF again.

Why this module exists
----------------------
Protenix, Boltz-2, AF3 and AF2 all want the same facts about a peptide and disagree only
about what they will accept. Deriving those facts once, here, is what stops the repo
growing four near-copies of the same mmCIF reader that drift apart at the first upstream
fix. A builder for one model consumes :class:`ChainCharacterization` and decides; it never
re-reads coordinates.

What is decided here (model-independent)
----------------------------------------
* **Layout.** Which residues can sit inline in one polymer chain, where the chain has to be
  split, which residues have to become their own entity. This depends only on the chemistry
  and on the universal linking rule (consecutive polymer residues bond ``C``->``N``), not
  on any one model's input format.
* **Bonds, classified.** Every inter-residue bond, with both endpoints' molecule types and
  a row of the compatibility table it falls in -- see :class:`BondSpec`.
* **Receptor chains.** The contact rule the reference configs use.
* **Which copy of a duplicated peptide to keep.**
* **How completely the experiment modelled any of it.**

What is *not* decided here
--------------------------
Anything a specific model imposes: chain-id conventions, token budgets, whether a bond it
cannot express is a reason to skip the entry, MSA plumbing. That belongs in
``build_configs_<model>.py``.

Bond compatibility, why every bond is classified
------------------------------------------------
The three models diverge exactly on *which pairs of entity kinds may be bonded*, and their
failure modes differ more than their capabilities:

    bond pair                             AF3     Boltz-2   Protenix
    protein <-> ligand (CCD)              OK      OK        OK
    ligand <-> ligand                     OK      OK        OK
    nucleic <-> ligand                    OK      OK*       OK
    protein <-> protein, same chain       DROP    OK        WEAK**
      head-to-tail cyclization            DROP    cyclic:true   OK (exception)
      intra-chain disulfide               DROP    OK        OK (exception)
      side-chain <-> side-chain           DROP    OK        WEAK
    protein <-> protein, different chain  DROP    OK        WEAK**
    protein <-> nucleic                   DROP    OK*       WEAK
    nucleic <-> nucleic                   DROP    OK*       WEAK

    *  Boltz-2 scopes bonds to "CCD ligands and canonical residues"; nucleic canonical
       residues are not called out explicitly. Verify per case.
    ** Protenix states polymer-polymer bonds are generally unsupported; the named
       exceptions are head-to-tail amide and cysteine disulfide in a cyclic peptide.

    AF3 REMOVES the bond before inference and says so only in a count of "polymer-polymer
    bonds" -- no error, no geometric bias in the output. Protenix KEEPS it, feeds it in, and
    the residues end up near each other but usually not bonded: the output looks like a
    near-miss rather than a category error. Boltz-2 is in scope but the output geometry is
    still worth confirming.

So a builder needs, per bond: both molecule types, whether the two ends land in the same
declared chain, whether the model has to declare it at all, and what kind of linkage it is.
:attr:`BondSpec.requirement` gives the table row directly and
:meth:`ChainCharacterization.bond_requirements` counts them, so a filter reads as
``if c.bond_requirements().get("protein-protein, same chain") and model == "AF3"``.

There is a portable workaround for every DROP/WEAK cell -- split the linking chemistry into
its own ligand entity and declare two polymer<->ligand bonds instead of one
polymer<->polymer bond. It is deliberately **not** applied here: this module reports what
the structure is, and a builder decides what to do about it.

Use as a library
----------------
    from modules.mmcif_reading.ccd_library import CCDLibrary
    from dataset_curation.characterize_peptides import characterize_peptides

    ccd = CCDLibrary("components.cif")
    entries = characterize_peptides(Path("peptides_list.csv"), Path("cifs_used"), ccd)
    for entry in entries:
        for c in entry.buildable:
            c.smiles, c.layout.segments, c.bonds, c.targets.chains

Use from the shell
------------------
    python3 characterize_peptides.py peptides_list.csv --cif-dir cifs_used \
        --components components.cif -o peptide_manifest.json

``peptide_manifest.json`` is a *projection* of the characterization: everything that
serialises, one row per peptide chain considered, readable enough to scan by hand. The
in-memory objects are the API -- they also carry the RDKit molecule and the residue/bond
objects, which JSON cannot hold.

Where the pieces live
---------------------
    modules/pretzel_shared/         shared build- and cyclization-side helpers
    peptide_chain_smiles.py  one auth chain -> residues, bonds, one SMILES
    mol_assembly.py          residues + bonds -> one RDKit molecule
    ccd_library.py           components.cif
    characterize_peptides.py this module: what the peptide *is*
    build_configs_<model>.py what one model will accept

deps: gemmi, pandas, rdkit
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.mmcif_reading.ccd_library import CCDLibrary
from modules.mmcif_reading.cif_polymers import STANDARD_AA3, CifPolymers
from modules.mmcif_reading.cif_values import comma_list
from modules.mmcif_reading.peptide_chain_smiles import (
    Observation,
    chain_to_smiles,
    load_chain_residues,
)
# imported as a module, not by name: this file already has a classify() for
# component chainability, and two functions called classify would be a trap
from dataset_curation import edge_cases
from modules.pretzel_shared.cyclization import (cyclising_subtypes, cyclization_methods,
                                        load_policy, ring_edges)
from modules.pretzel_shared.data_dir import data_path, input_path
from modules.pretzel_log import log


# --------------------------------------------------------------------------- #
# Reading the curated CSV and the files it names                              #
# --------------------------------------------------------------------------- #

#: Fewest resolved residues worth calling a peptide. Same floor as `cyclic_checker`.
MIN_RESIDUES = 3

RCSB_CIF_URL = "https://files.rcsb.org/download/{pdb}.cif"


def parse_partners(cell) -> dict[str, list[str]]:
    """``'G->[A,B]; F->[C]'`` -> ``{'G': ['A','B'], 'F': ['C']}``.

    A chain with an empty partner list is kept as an empty list rather than dropped: "this
    peptide contacts nothing" is a fact worth being able to read back.
    """
    out: dict[str, list[str]] = {}
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return out
    for clause in str(cell).split(";"):
        if "->" not in clause:
            continue
        chain, rest = clause.split("->", 1)
        m = re.search(r"\[(.*?)\]", rest)
        out[chain.strip()] = [t.strip() for t in m.group(1).split(",") if t.strip()] if m else []
    return out


def fetch_cif(pdb: str, cif_dir: Path, overwrite: bool = False,
              retries: int = 3) -> Path | None:
    """Path to ``{pdb}.cif``, downloading it from RCSB only if it is not already there."""
    dest = cif_dir / f"{pdb}.cif"
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest
    cif_dir.mkdir(parents=True, exist_ok=True)
    url = RCSB_CIF_URL.format(pdb=pdb.upper())
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "peptide-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if data:
                dest.write_bytes(data)
                log(f"  downloaded {pdb}.cif ({len(data) // 1024} KB)")
                return dest
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            if attempt == retries:
                log(f"  !! failed to download {pdb}: {e}")
            else:
                time.sleep(1.5 * attempt)
    return None



DEBUG = False

#: Atom pair that links two consecutive residues of a protein polymer. Universal: every
#: model here builds the implicit backbone through the atoms literally named C and N.
BACKBONE_PAIR = ("C", "N")

#: Atom pair for a nucleic-acid backbone, same idea.
NUCLEIC_PAIR = ("O3'", "P")


def dbg(msg: str) -> None:
    if DEBUG:
        print(f"    . {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Molecule types and what can be chained inline                             #
# --------------------------------------------------------------------------- #

def mol_type(comp) -> str:
    """Classify a component from ``_chem_comp.type`` alone: protein, dna, rna or ligand.

    This is the classification the models themselves use, not an interpretation layered on
    top. Protenix's ``ccd.get_mol_type`` is character for character this rule, and it is
    what decides whether Protenix will bond two consecutive residues at all.

    Deliberately ignores ``pdbx_n_terminal_atom_flag`` / ``pdbx_c_terminal_atom_flag``,
    which look like the principled source of linking atoms but which the implementations do
    not read. Modelling the principled rule instead of the implemented one predicts bonds
    that will not be built.
    """
    if comp is None:
        return "ligand"
    t = (comp.comp_type or "").upper()
    if "PEPTIDE" in t and t != "PEPTIDE-LIKE":
        return "protein"
    if "DNA" in t:
        return "dna"
    if "RNA" in t:
        return "rna"
    return "ligand"


@dataclass(frozen=True)
class Chainability:
    """Whether a component can be backbone-linked inline, and why not when it cannot.

    Two gates, both of which have to pass. They are Protenix's
    ``ccd.py::_connect_inter_residue`` verbatim, and they are not Protenix-specific in
    substance: a residue cannot join a polymer chain implicitly in any of these models
    unless it is typed as that polymer and owns the atoms the backbone is made of.

      1. ``get_mol_type`` must return ``protein`` for *both* residues, else ``continue``.
      2. the donor must own an atom literally named ``C`` and the acceptor one named
         ``N``, else ``continue``.

    Gate 2 matters on its own: ``A1A2I``, ``A1ADW`` and ``A1JNX`` are typed
    ``L-peptide linking`` yet link through ``NAB``/``CAH``, so Protenix silently declines
    to bond them. And gate 1 matters on its own: 21 components here are typed
    ``NON-POLYMER``/``peptide-like`` while still carrying ``C`` and ``N`` atoms
    (``0JY``, ``1ZN``, ``BAL`` ...), so a test that only looked for backbone atoms would
    wave every one of them through -- which is exactly how ``0JY`` stayed inline.
    """

    comp_id: str
    comp_type: str
    mol_type: str
    can_donate: bool      # owns an atom named C, so can bond to the next residue
    can_accept: bool      # owns an atom named N, so can bond from the previous one

    @property
    def is_protein(self) -> bool:
        return self.mol_type == "protein"

    @property
    def standalone(self) -> bool:
        """Cannot take part in a backbone bond in either direction -> own entity."""
        return not self.is_protein or not (self.can_donate or self.can_accept)

    @property
    def reason(self) -> str:
        if not self.is_protein:
            return f"type {self.comp_type}"
        return "typed as protein but has no atom named C or N"


def mol_type_of(comp_id: str, ccd: CCDLibrary) -> str:
    """:func:`mol_type` by component id, for callers that hold a name and not a component."""
    return mol_type(ccd.component(comp_id))


def _element_of(comp_id: str, atom_id: str, ccd: CCDLibrary) -> str:
    """The element symbol of one atom of one component, or ``""`` when the CCD cannot say.

    Used to type a bond by chemistry rather than by atom name. ``""`` is a real answer --
    the component is not in ``components.cif``, or it is and does not name this atom -- and
    every caller has to decide what to do with it rather than treat it as a element.
    """
    comp = ccd.component(comp_id)
    if comp is None:
        return ""
    atom = comp.atom(atom_id)
    return (atom.element or "") if atom is not None else ""


def classify(comp_id: str, ccd: CCDLibrary) -> Chainability:
    comp = ccd.component(comp_id)
    ids = comp.atom_ids if comp is not None else set()
    mt = mol_type(comp)
    return Chainability(
        comp_id=comp_id,
        comp_type=(comp.comp_type if comp is not None else "absent from components.cif"),
        mol_type=mt,
        can_donate=mt == "protein" and "C" in ids,
        can_accept=mt == "protein" and "N" in ids,
    )


# --------------------------------------------------------------------------- #
# Step 1: lay one peptide chain out into entities                           #
# --------------------------------------------------------------------------- #

@dataclass
class Segment:
    """One run of consecutive positions that Protenix can chain inline."""

    positions: list[int]                 # label_seq_id values, ascending
    sequence: str = ""                   # one-letter, same order
    modifications: list[tuple[int, str]] = field(default_factory=list)  # (1-based, CCD)
    entity: int | None = None
    chain_id: str = ""


@dataclass
class LigandEntity:
    """A residue Protenix cannot chain inline, carried as its own entity."""

    key: tuple                           # peptide_chain_smiles ResidueKey
    comp_id: str
    position: int | None                 # label_seq_id if it came from the polymer
    entity: int | None = None
    chain_id: str = ""


@dataclass
class ChainLayout:
    segments: list[Segment] = field(default_factory=list)
    ligands: list[LigandEntity] = field(default_factory=list)
    dropped_terminal: dict[int, str] = field(default_factory=dict)
    interior_gap: dict[int, str] = field(default_factory=dict)
    split_junctions: list[str] = field(default_factory=list)
    #: entities dropped because no bond attaches them to the peptide, "COMP@pos" -> why
    unattached: dict[str, str] = field(default_factory=dict)
    #: True when a whole *segment* was unattached, which means the chain is not one peptide
    peptide_disconnected: bool = False
    #: "{comp}@{position}" -> what happened to it and why. One flat record per residue
    #: that needed any handling at all, so a chain's whole story is one dictionary.
    residue_notes: dict[str, str] = field(default_factory=dict)
    metal_contacts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.interior_gap and not self.peptide_disconnected and bool(self.segments)

    @property
    def category(self) -> str:
        """High-level verdict on the peptide, for triaging a benchmark set.

        Deliberately coarse. `multi chain` is terminal and takes no qualifiers: once the
        peptide has to be declared in pieces it is a different kind of candidate, and what
        else is going on inside it does not change that.
        """
        if self.interior_gap:
            return "excluded (unmodelled interior gap)"
        if self.peptide_disconnected:
            return "excluded (peptide in unbonded pieces)"
        if not self.segments:
            return "excluded (no chainable residue)"
        if len(self.segments) > 1:
            return "multi chain"
        bits = ["single chain"]
        if any(s.modifications for s in self.segments):
            bits.append("inline CCD modification")
        if self.ligands:
            bits.append("bonded ligand")
        return ", ".join(bits)


def _runs(positions: list[int], breaks: set[int]) -> list[list[int]]:
    """Split ascending positions into runs, breaking *after* any position in `breaks`."""
    out: list[list[int]] = []
    current: list[int] = []
    for i, p in enumerate(positions):
        current.append(p)
        last = i == len(positions) - 1
        if last or p in breaks or positions[i + 1] != p + 1:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def _prune_unattached(layout: ChainLayout, res, by_pos: dict) -> None:
    """Drop entities no bond attaches to the peptide, and say so.

    Protenix places every entity it is given. An entity with no bond to the peptide is
    therefore not a modification of the peptide -- it is a second molecule floating in the
    same box, positioned by nothing. 8WTW deposits its C-terminal ``NH2`` cap 3.89 A from
    the chain's last carbon, too far for any bond, and the config carried it as a free
    ligand: the mmCIF-derived molecule is two fragments and the config's is one plus
    litter.

    A detached *ligand* is dropped, on the same reasoning as an unmodelled terminal
    residue: nothing connects it to the peptide, so the peptide simply does not include it.
    A detached *segment* is not dropped -- that would throw away polymer -- and marks the
    chain as disconnected so it leaves the benchmark set instead.
    """
    unit_of: dict = {}
    for i, seg in enumerate(layout.segments):
        for p in seg.positions:
            unit_of[by_pos[p].key] = ("seg", i)
    for j, lig in enumerate(layout.ligands):
        unit_of[lig.key] = ("lig", j)

    adj: dict = {u: set() for u in unit_of.values()}
    for b in res.inter_bonds:
        u1, u2 = unit_of.get(b.res1), unit_of.get(b.res2)
        if u1 is None or u2 is None or u1 == u2:
            continue
        adj[u1].add(u2)
        adj[u2].add(u1)

    if not layout.segments:
        return
    root = ("seg", max(range(len(layout.segments)),
                       key=lambda i: len(layout.segments[i].positions)))
    seen = {root}
    stack = [root]
    while stack:
        for nxt in adj[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)

    keep_ligs = []
    for j, lig in enumerate(layout.ligands):
        if ("lig", j) in seen:
            keep_ligs.append(lig)
            continue
        where = lig.position if lig.position is not None else lig.key[1]
        label = f"{lig.comp_id}@{where}"
        layout.unattached[label] = "no bond to the peptide; dropped"
        layout.residue_notes[label] = "no bond to the peptide; dropped"
        dbg(f"{label}: unattached, dropped")
    layout.ligands = keep_ligs

    for i, seg in enumerate(layout.segments):
        if ("seg", i) in seen:
            continue
        layout.peptide_disconnected = True
        label = f"segment {seg.sequence} at {seg.positions}"
        layout.unattached[label] = "no bond to the rest of the chain"
        dbg(f"{label}: unattached segment")


def plan_chain(res, seq: str, ccd: CCDLibrary,
               comp_at: dict[int, str] | None = None) -> ChainLayout:
    """Decide how one peptide chain is laid out across Protenix entities.

    `res` is a :class:`peptide_chain_smiles.ChainSmilesResult`; `seq` is the chain's
    canonical one-letter sequence from ``_entity_poly``; `comp_at` maps sequence position
    to comp id (from ``_pdbx_poly_seq_scheme``) so unmodelled residues can still be named.
    """
    layout = ChainLayout()
    comp_at = comp_at or {}

    layout.metal_contacts = list(res.metal_contacts)
    by_pos = {r.label_seq_id: r for r in res.residues
              if r.is_polymer and r.label_seq_id is not None}
    note = layout.residue_notes

    # ---- unmodelled positions --------------------------------------------------
    # The polymer declares these; the experiment never resolved them. Comp ids come from
    # _pdbx_poly_seq_scheme via CifPolymers.comp_at, so the record names the residue even
    # though no coordinates exist for it.
    unmodelled = [p for p in range(1, len(seq) + 1) if p not in by_pos]
    lead, trail = set(), set()
    p = 1
    while p in unmodelled:
        lead.add(p)
        p += 1
    p = len(seq)
    while p in unmodelled:
        trail.add(p)
        p -= 1
    interior = [q for q in unmodelled if q not in lead and q not in trail]
    layout.dropped_terminal = {q: comp_at.get(q, "UNK") for q in sorted(lead | trail)}
    for q, comp in layout.dropped_terminal.items():
        note[f"{comp}@{q}"] = "unmodelled; terminal, trimmed"
    if interior:
        layout.interior_gap = {q: comp_at.get(q, "UNK") for q in interior}
        for q, comp in layout.interior_gap.items():
            note[f"{comp}@{q}"] = "unmodelled; interior, chain excluded"
        return layout

    live = sorted(by_pos)

    # ---- residues Protenix cannot chain inline in either direction -------------
    calls = {p: classify(by_pos[p].comp_id, ccd) for p in live}
    inline = [p for p in live if not calls[p].standalone]
    for p in live:
        if p in inline:
            continue
        r, c = by_pos[p], calls[p]
        layout.ligands.append(LigandEntity(key=r.key, comp_id=r.comp_id, position=p))
        # Whether pulling this residue out also breaks the chain depends on whether it
        # actually separates two runs -- not on where it sits in the numbering. A residue
        # at position 11 of 12 looks interior, but if position 12 is also being pulled out
        # then nothing is left on its far side and the chain stays in one piece.
        interior_here = any(q < p for q in inline) and any(q > p for q in inline)
        note[f"{r.comp_id}@{p}"] = (
            f"{c.reason}; {'interior, treated as ligand and chain split' if interior_here else 'terminal, treated as ligand'}"
        )
        dbg(f"position {p} ({r.comp_id}): {c.reason}")

    # residues with no polymer position at all: staples, scaffolds, free caps
    for r in res.residues:
        if r.is_polymer and r.label_seq_id is not None:
            continue
        layout.ligands.append(LigandEntity(key=r.key, comp_id=r.comp_id, position=None))
        note[f"{r.comp_id}@{r.auth_seq_id}"] = "non-polymer fragment; bonded ligand entity"

    # ---- junctions between two chainable residues that are not the C->N backbone
    bonded: dict[frozenset, tuple[str, str]] = {}
    key_to_pos = {by_pos[p].key: p for p in live}
    for b in res.inter_bonds:
        p1, p2 = key_to_pos.get(b.res1), key_to_pos.get(b.res2)
        if p1 is None or p2 is None:
            continue
        atoms = (b.atom1, b.atom2) if p1 < p2 else (b.atom2, b.atom1)
        bonded[frozenset((p1, p2))] = atoms

    breaks: set[int] = set()
    for a, b in zip(inline, inline[1:]):
        if b != a + 1:
            continue                      # already discontinuous, _runs handles it
        atoms = bonded.get(frozenset((a, b)))
        linkable = calls[a].can_donate and calls[b].can_accept
        if atoms == BACKBONE_PAIR and linkable:
            continue                      # Protenix will make this bond itself
        breaks.add(a)
        if not linkable:
            why = "donor has no C or acceptor has no N"
        elif atoms:
            why = f"joined by {atoms[0]}-{atoms[1]}, not the backbone C-N"
        else:
            why = "no bond between them in the structure"
        layout.split_junctions.append(f"{a}->{b} ({why})")
        note[f"{by_pos[a].comp_id}@{a}"] = f"{why} (to {by_pos[b].comp_id}@{b}); chain split"
        dbg(f"splitting between positions {a} and {b}: {why}")

    for run in _runs(inline, breaks):
        if not run:
            continue
        seg = Segment(positions=run)
        seg.sequence = "".join(seq[p - 1] for p in run)
        seg.modifications = [
            (i, by_pos[p].comp_id)
            for i, p in enumerate(run, 1)
            if by_pos[p].comp_id.upper() not in STANDARD_AA3
        ]
        layout.segments.append(seg)
        for i, p in enumerate(run, 1):
            comp = by_pos[p].comp_id
            if comp.upper() not in STANDARD_AA3:
                note.setdefault(f"{comp}@{p}", "inline CCD modification")

    _prune_unattached(layout, res, by_pos)
    return layout


# --------------------------------------------------------------------------- #
# Step 2: classify every bond against the model compatibility table           #
# --------------------------------------------------------------------------- #

#: Rows of the compatibility table in the module docstring, keyed the way a builder wants
#: to look them up. ``nucleic`` covers DNA and RNA together: no model in the table
#: distinguishes them for bonding purposes.
REQUIREMENT_ROWS = (
    "protein-ligand",
    "ligand-ligand",
    "nucleic-ligand",
    "protein-protein, same chain",
    "protein-protein, different chain",
    "protein-nucleic",
    "nucleic-nucleic",
)


@dataclass(frozen=True)
class BondSpec:
    """One inter-residue bond, described so a model-specific builder can judge it.

    The fields split into three groups, and the split is the point:

    * **What the structure says** -- ``comp``/``atom``/``position`` for each end, ``order``,
      and ``source`` (a deposited ``struct_conn`` record, the implicit polymer backbone, or
      a bond perceived from interatomic distance). Facts, no interpretation.
    * **What kind of bond it is** -- ``mol_type1``/``mol_type2`` from the CCD, ``subtype``
      naming the linkage (``backbone``, ``head-to-tail``, ``disulfide``, ``side-chain``),
      and ``requirement``, the row of the compatibility table this bond needs a model to
      support.
    * **Whether anyone has to declare it** -- ``implicit`` is True when the bond comes free
      with the polymer declaration, which is most of them. Only explicit bonds can be
      refused by a model, so only they carry a ``requirement``.

    ``same_chain`` is meaningful only for a polymer-polymer bond and is decided by the
    *layout*, not by the mmCIF: two protein residues joined through their side chains stay
    in one declared chain if the layout can keep them there, and end up in different chains
    if the junction forced a split. AF3 drops both cases; Protenix's stated exceptions cover
    only same-chain head-to-tail and disulfide; Boltz-2 accepts both. So the distinction has
    to survive into the builder.
    """

    comp1: str
    atom1: str
    position1: int | None
    comp2: str
    atom2: str
    position2: int | None
    order: str = "SING"
    source: str = ""
    mol_type1: str = "ligand"
    mol_type2: str = "ligand"
    #: element symbol of each bonded atom, from the CCD. Empty when the component is not in
    #: components.cif, which is the case the sulfur test degrades gracefully for.
    elem1: str = ""
    elem2: str = ""
    implicit: bool = False
    same_chain: bool | None = None
    subtype: str = ""
    requirement: str = ""
    #: the two residues, as ``ChainSmilesResult`` keys. ``comp``/``position`` name a residue
    #: readably but not uniquely -- a non-polymer fragment has no position and its component
    #: can repeat -- so anything joining a bond back to a residue keys on these.
    key1: tuple | None = None
    key2: tuple | None = None

    @property
    def label(self) -> str:
        def end(comp, atom, pos):
            return f"{comp}@{pos}.{atom}" if pos is not None else f"{comp}.{atom}"
        return (f"{end(self.comp1, self.atom1, self.position1)}-"
                f"{end(self.comp2, self.atom2, self.position2)}")

    def describe(self) -> str:
        bits = [self.subtype or "bond"]
        if self.implicit:
            bits.append("implicit")
        else:
            bits.append(self.requirement or "unclassified")
        if self.order.upper() not in ("SING", "SINGLE", "1"):
            bits.append(self.order.lower())
        if self.source and self.source != "struct_conn":
            bits.append(f"found by {self.source}")
        return f"{self.label} [{'; '.join(bits)}]"


def _requirement_row(t1: str, t2: str, same_chain: bool | None) -> str:
    """The compatibility-table row a bond between these two molecule types falls in."""
    pair = {"nucleic" if t in ("dna", "rna") else t for t in (t1, t2)}
    if pair == {"protein"}:
        where = "same chain" if same_chain else "different chain"
        return f"protein-protein, {where}"
    if pair == {"nucleic"}:
        return "nucleic-nucleic"
    if pair == {"protein", "nucleic"}:
        return "protein-nucleic"
    if pair == {"ligand"}:
        return "ligand-ligand"
    if pair == {"protein", "ligand"}:
        return "protein-ligand"
    if pair == {"nucleic", "ligand"}:
        return "nucleic-ligand"
    return "unclassified"


def _linkage_subtype(spec: BondSpec, first_pos: int | None, last_pos: int | None,
                     bond_degree: dict | None = None,
                     free_ends: tuple | None = None,
                     on_ring: bool = False, span: tuple | None = None) -> str:
    """Name the linkage: what a chemist would call this bond.

    **A capping amide and a macrocyclising amide are different subtypes.** They were both
    ``amide`` until this split, and nothing downstream could tell "cyclised head to tail"
    from "acetylated at the N terminus" -- which is why the collapsed cyclization class
    could not be computed at all. 9PMW-C is the clean example: its two ``amide`` bonds are
    an N-terminal acetyl (``ACE@1.C-TYR@2.N``) and a C-terminal amide
    (``CYS@18.C-NH2@19.N``), and its only ring comes from the thioether. Called ``amide``,
    those two look exactly like a head-to-tail closure.

    The discriminator is structural rather than a list of known cap components: the bond
    joins a residue **outside the polymer** to a polymer **terminus**, and that outside
    residue has **exactly one** inter-residue bond. One bond makes it a dead end -- it
    terminates the chain. A linker or a scaffold bridging two positions has two or more,
    so it stays a ``linker``/``side-chain`` and is never mistaken for a cap.

    ``head-to-tail`` is singled out because it is the one polymer-polymer bond with
    first-class support somewhere (Boltz-2's ``cyclic: true``), so a builder may want to
    express it differently rather than declare it.

    ``head-to-tail disulfide`` is singled out separately, and the two are deliberately not
    merged. Both close the peptide into a ring, but through different chemistry: the amide
    closes the backbone itself (C-N), while the disulfide leaves the backbone open and
    bridges two terminal cysteine side chains (SG-SG). A model that offers a cyclisation
    switch means the backbone one -- Boltz-2's ``cyclic: true`` builds a C-N bond -- so a
    builder handed the disulfide case has to declare a real bond instead of flipping the
    switch. It is also distinct from an inner disulfide (two cysteines in the interior),
    which is an extra side-chain bridge rather than the bond that makes the ring.
    """
    p1, p2 = spec.position1, spec.position2
    n_uses, c_uses = free_ends if free_ends else ({}, {})

    def _joins_free_termini(c_key, n_key) -> bool:
        """Is this the amide that closes a chain head to tail?

        True when no other peptide bond reaches that N and none leaves that C, so the two
        residues are the chain's actual termini. Not "joins the first and last SEQRES
        position": a cap, a pendant residue or a spliced-in linker all put something else
        at a SEQRES end. See :func:`classify_bonds` for the three chains each case broke.
        """
        if not (n_uses or c_uses):
            return (p1 is not None and p2 is not None
                    and {p1, p2} == {first_pos, last_pos})
        return n_uses.get(n_key, 0) <= 1 and c_uses.get(c_key, 0) <= 1

    #: adjacent positions are settled before the free-ends test is reached: an ordinary
    #: peptide bond between neighbours passes it trivially at the end of a chain, and
    #: 9PMW-C's acetyl would otherwise read as a head-to-tail closure.
    adjacent = p1 is not None and p2 is not None and abs(p1 - p2) == 1

    #: Sulfur by element, not by atom name. ``SG`` is the name a *standard* cysteine gives
    #: its sulfur, and a benchmark of non-canonical peptides is full of residues that do
    #: not: 8FVM-C's YC3 names its sulfur ``S2`` and bonds it to A1BC0's ``SG``, which the
    #: name test read as a side-chain bridge and the deposition records as ``disulf``.
    #: Falls back to the name when the CCD has no element for the atom, so a component
    #: missing from components.cif degrades to the old behaviour instead of failing.
    def _is_sulfur(elem: str, atom: str) -> bool:
        return elem.upper() == "S" if elem else atom.upper() == "SG"

    if _is_sulfur(spec.elem1, spec.atom1) and _is_sulfur(spec.elem2, spec.atom2):
        # a disulfide leaves the backbone open, so the two residues themselves have to be
        # the free termini -- the N of one and the C of the other, in either order
        terminal = (not adjacent and p1 is not None and p2 is not None
                    and ((n_uses.get(spec.key1, 0) == 0 and c_uses.get(spec.key2, 0) == 0)
                         or (n_uses.get(spec.key2, 0) == 0 and c_uses.get(spec.key1, 0) == 0))
                    if (n_uses or c_uses) else
                    (p1 is not None and p2 is not None
                     and {p1, p2} == {first_pos, last_pos}))
        return "head-to-tail disulfide" if terminal else "disulfide"
    amide = ((spec.atom1, spec.atom2) == BACKBONE_PAIR
             or (spec.atom2, spec.atom1) == BACKBONE_PAIR)
    if amide:
        # "backbone" is reserved for an amide between two residues of the *same* polymer
        # class: that is the bond a polymer declaration implies. An amide from a cap or a
        # scaffold sits in the same place chemically but is a polymer<->ligand bond, and
        # calling it backbone would suggest a model builds it for free. It does not.
        both_protein = spec.mol_type1 == spec.mol_type2 == "protein"
        if both_protein and adjacent:
            return "backbone"
        # head-to-tail is a statement about topology, so it is deliberately NOT gated on
        # both ends being CCD-typed as peptide-linking. 25 % of the macrocycles here close
        # onto a component typed `non-polymer` or `peptide-like` -- 9QBS-C's BAL, 8WM0-B's
        # WFZ, 9EMZ-E's 5BV -- and the gate typed every one of them `macrocycle amide`,
        # which the collapse maps to no class at all. Whether a *model* will build the bond
        # for free is a different question, and `requirement` is where that is answered.
        c_key, n_key = ((spec.key1, spec.key2) if spec.atom1 == BACKBONE_PAIR[0]
                        else (spec.key2, spec.key1))
        if not adjacent and on_ring and _joins_free_termini(c_key, n_key):
            return "head-to-tail"
        if not on_ring:
            cap = _cap_end(spec, bond_degree or {}, span)
            return cap or "chain amide"
        # On a ring, and not head-to-tail. Two different bonds hide under that, and the
        # collapse maps them opposite ways, so they get different names -- the same split
        # `amide` needed, for the same reason:
        #
        #   * ADJACENT positions: the polymer's own peptide bond, which only had to be
        #     declared because one end is a component the CCD types `non-polymer` or
        #     `peptide-like`. It lies on the macrocycle; it is not what closes it, and it
        #     votes for no cyclization class. All 101 of this set's cases are these.
        #   * NON-adjacent: a lactam bridge across the chain, which is stapling chemistry
        #     and votes `stapled`. None in this set -- but one arriving and being counted
        #     as an ordinary peptide bond is exactly the silent miss this split prevents.
        return "macrocycle backbone" if adjacent else "macrocycle amide"
    if spec.mol_type1 == "protein" and spec.mol_type2 == "protein":
        return "side-chain"
    return "side-chain" if "protein" in (spec.mol_type1, spec.mol_type2) else "linker"



def _cap_end(spec: BondSpec, bond_degree: dict, span: tuple | None) -> str:
    """``"n-terminal cap"``, ``"c-terminal cap"``, or ``""`` if this amide caps nothing.

    Only called for an amide that is **not** on a ring, so it cannot cyclise anything --
    see :func:`_linkage_subtype`. What is left to decide is whether it terminates the
    chain or continues it.

    Two conditions. The capping residue is not an amino acid and has **exactly one**
    inter-residue bond, so it is a dead end; and its own sequence position is at one end
    of the chain's span, which says which end it caps. Testing the *cap's* position rather
    than its partner's is what catches 9GFK-F, whose C-terminal ``NH2`` hangs off a
    non-canonical residue rather than off an amino acid.

    9PMW-C shows why the ring test has to come first: its acetyl is at position 1 with an
    amide to position 2, which looks exactly like 29QJ-D's cap -- but it also carries the
    thioether that closes the macrocycle, so the amide is part of the ring and the acetyl
    is a bridge rather than a cap.
    """
    if not span:
        return ""
    lo, hi = span
    ends = ((spec.mol_type1, spec.position1, spec.key1),
            (spec.mol_type2, spec.position2, spec.key2))
    for (t_out, pos_out, key_out), (_, _, _) in (ends, ends[::-1]):
        if t_out == "protein" or pos_out is None:
            continue
        if bond_degree.get(key_out, 0) != 1:
            continue
        if pos_out == lo:
            return "n-terminal cap"
        if pos_out == hi:
            return "c-terminal cap"
    return ""

def classify_bonds(res, layout: ChainLayout, ccd: CCDLibrary) -> list[BondSpec]:
    """Describe every inter-residue bond of one chain, in table terms.

    Runs *after* :func:`plan_chain` because two of the answers depend on the layout: which
    bonds a config gets for free (those inside one segment) and, for the rest, whether the
    two ends share a declared chain.
    """
    by_key = {r.key: r for r in res.residues}
    types = {r.key: mol_type_of(r.comp_id, ccd) for r in res.residues}
    positions = sorted(r.label_seq_id for r in res.residues
                       if r.is_polymer and r.label_seq_id is not None)
    first_pos = positions[0] if positions else None
    last_pos = positions[-1] if positions else None

    # Which residue's backbone N, and which residue's backbone C, each peptide bond uses.
    # "Head to tail" is the amide that reaches an N nothing else reaches and leaves a C
    # nothing else leaves -- i.e. it joins the chain's two free termini. Testing that
    # instead of "joins the first and last SEQRES position" is what fixes three things
    # the position test got wrong, each measured rather than assumed:
    #
    #   * a cap occupies a position of its own -- 9PMW-C's acetyl is label_seq_id 1, so
    #     the first position is not the first amino acid;
    #   * a pendant residue can occupy the last one -- 9PUL-E's position 11 hangs off
    #     residue 10's CD, while the macrocycle closes 1 -> 10;
    #   * a linker spliced into the sequence breaks the run without moving the termini --
    #     8ZEB-C's positions 13 and 14 are linkers, and its amide still joins 1 to 15.
    #
    # Counted rather than collected, because the test is "does anything OTHER than this
    # bond use that atom?". The implicit polymer bonds are in ``inter_bonds`` alongside
    # the declared ones, so a chain whose peptide bonds are mostly implicit counts right.
    n_uses: dict = {}
    c_uses: dict = {}
    for b in res.inter_bonds:
        if {b.atom1, b.atom2} != set(BACKBONE_PAIR):
            continue
        c_end, n_end = ((b.res1, b.res2) if b.atom1 == BACKBONE_PAIR[0]
                        else (b.res2, b.res1))
        c_uses[c_end] = c_uses.get(c_end, 0) + 1
        n_uses[n_end] = n_uses.get(n_end, 0) + 1
    free_ends = (n_uses, c_uses)

    # which segment (if any) each residue landed in, and which pairs the polymer
    # declaration bonds by itself
    segment_of: dict = {}
    implicit: set = set()
    pos_key = {r.label_seq_id: r.key for r in res.residues
               if r.is_polymer and r.label_seq_id is not None}
    for i, seg in enumerate(layout.segments):
        for p in seg.positions:
            segment_of[pos_key[p]] = i
        for a, b in zip(seg.positions, seg.positions[1:]):
            implicit.add(frozenset((pos_key[a], pos_key[b])))

    #: inter-residue bonds per residue, so a terminal cap can be told from a linker arm
    bond_degree: dict = {}
    for b in res.inter_bonds:
        bond_degree[b.res1] = bond_degree.get(b.res1, 0) + 1
        bond_degree[b.res2] = bond_degree.get(b.res2, 0) + 1

    # One implementation of the ring rule, shared with modules/pretzel_shared/cyclization.py -- see
    # ring_edges. `implicit` is unioned in rather than assumed to be inside inter_bonds:
    # it is the set of adjacent-position pairs the polymer declaration bonds for free, and
    # without them a head-to-tail closure reads as an open chain.
    on_ring = ring_edges({frozenset((b.res1, b.res2)) for b in res.inter_bonds}
                         | set(implicit))

    out: list[BondSpec] = []
    for b in res.inter_bonds:
        r1, r2 = by_key.get(b.res1), by_key.get(b.res2)
        if r1 is None or r2 is None:
            continue
        t1, t2 = types[b.res1], types[b.res2]
        is_implicit = frozenset((b.res1, b.res2)) in implicit
        s1, s2 = segment_of.get(b.res1), segment_of.get(b.res2)
        same_chain = None
        if t1 == t2 and t1 in ("protein", "dna", "rna"):
            same_chain = s1 is not None and s1 == s2
        spec = BondSpec(
            comp1=r1.comp_id, atom1=b.atom1, position1=r1.label_seq_id,
            comp2=r2.comp_id, atom2=b.atom2, position2=r2.label_seq_id,
            order=b.order, source=b.source,
            mol_type1=t1, mol_type2=t2,
            elem1=_element_of(r1.comp_id, b.atom1, ccd),
            elem2=_element_of(r2.comp_id, b.atom2, ccd),
            implicit=is_implicit, same_chain=same_chain,
            key1=b.res1, key2=b.res2,
        )
        subtype = _linkage_subtype(spec, first_pos, last_pos, bond_degree,
                                   free_ends,
                                   on_ring=frozenset((b.res1, b.res2)) in on_ring,
                                   span=(positions[0], positions[-1]) if positions else None)
        # A bond that comes free with the polymer declaration needs no support from anyone,
        # so it is deliberately left without a requirement row.
        requirement = "" if is_implicit else _requirement_row(t1, t2, same_chain)
        out.append(BondSpec(**{**spec.__dict__, "subtype": subtype,
                               "requirement": requirement}))
    return sorted(out, key=lambda s: (s.position1 is None, s.position1 or 0, s.label))


# --------------------------------------------------------------------------- #
# Crystal packing: when the partner list is a lattice artefact               #
# --------------------------------------------------------------------------- #

#: Two heavy atoms this close are in contact. 5.0 A is the usual interface cutoff: past a
#: van der Waals contact at ~4 A, short of the 8-10 A at which everything in a crystal
#: touches everything. Only used to compare one interface against another, so the exact
#: value matters far less than using the same one for every pair.
INTERFACE_CONTACT_A = 5.0

#: A receptor copy burying at least this fraction of the largest interface is kept as a
#: real partner rather than dropped as a lattice contact.
#:
#: Set from the data, not chosen. Over the 166 peptide-receptor resolutions in this set the
#: ratio of the best interface to the largest rejected one is bimodal with a visible gap:
#: 39 cases sit between 1.0 and 2.5, exactly 1 sits between 2.5 and 3, and 127 sit above 3,
#: with 71 of those above 15. The mass near 1.0 is not lattice noise -- 9LN7-D contacts two
#: receptor copies with 208 and 207 contacts, and 43SN and 9KKU are the same shape. Those
#: peptides genuinely sit at an interface between two copies, and dropping one would remove
#: a real receptor, which is a worse error than the one this correction exists to fix.
#:
#: So the rule is "keep the dominant interfaces", not "keep exactly one partner". A
#: glancing lattice brush is 4-20 % of the real interface; a second real receptor is 80-100 %.
PACKING_KEEP_FRACTION = 1 / 3


@dataclass
class PackingUnit:
    """An entry that is k copies of one simple complex, rather than one big oligomer."""

    copies: int
    #: peptide chain ids, grouped by the entity they are copies of
    peptide_entities: dict[str, list[str]] = field(default_factory=dict)
    #: receptor chain ids, grouped the same way
    receptor_entities: dict[str, list[str]] = field(default_factory=dict)
    #: how many peptide-receptor edges the annotation has, against the k it would have if
    #: it were a clean matching. The gap is the lattice contacts.
    edges: int = 0

    @property
    def excess_edges(self) -> int:
        return self.edges - self.copies * len(self.receptor_entities)


def detect_crystal_packing(model: CifPolymers, peptide_chains: list[str],
                           partners: dict[str, list[str]]) -> PackingUnit | None:
    """``None`` unless the entry looks like *k* copies of one peptide-receptor complex.

    Some entries are not one complicated oligomer but several repeating copies of a simple
    crystallographic unit, and then a peptide appears to bind several receptor chains when
    it is really brushing chains belonging to a neighbouring copy. Taken at face value that
    inflates the token count, changes the pocket definition, and hands the model a complex
    that does not exist in solution.

    9PUZ is the case: three peptide copies E, F, G and three receptor copies A, B, C, with
    the annotation reading ``F->[A,B]; G->[A,B,C]; E->[A]``. If that is three copies of a
    1:1 complex then each peptide has exactly one true partner and the other four edges are
    lattice contacts.

    Three conditions, and all three are needed:

    1. **Equal copy numbers.** Every peptide entity and every receptor entity present has
       the same number of copies, *k* > 1. Two copies of a peptide against one receptor is
       not a repeating unit; it is one receptor with two sites.
    2. **The contact graph is denser than a perfect matching.** *k* copies of a 1:1 complex
       have exactly *k* peptide-receptor edges per receptor entity. More than that means
       some edge is not part of any copy.
    3. **Peptide chains are excluded from the receptor set first.** A partner list can name
       another peptide -- 22IZ reads ``B->[A,C,D]`` where D is itself a peptide -- and
       counting that as a receptor would make every such entry look like a packing artefact.

    24HR is the counter-example this has to leave alone: ``K->[C]; I->[A]; L->[D]; J->[B]``
    is already a clean perfect matching across four copies, so condition 2 fails and
    nothing is changed.
    """
    if len(peptide_chains) < 2:
        return None

    def by_entity(chains: Iterable[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for c in chains:
            seq = model.sequence(c)
            if seq:
                out.setdefault(seq, []).append(c)
        return {k: sorted(v) for k, v in out.items()}

    peptide_ents = by_entity(peptide_chains)
    peptide_seqs = set(peptide_ents)
    if not peptide_ents:
        return None

    # condition 3: receptors are the contacted chains that are polymers and are not
    # themselves a copy of a peptide entity
    receptors: set[str] = set()
    for p in peptide_chains:
        for c in partners.get(p, []):
            if c in peptide_chains:
                continue
            seq = model.sequence(c)
            if seq and seq not in peptide_seqs:
                receptors.add(c)
    receptor_ents = by_entity(receptors)
    if not receptor_ents:
        return None

    # condition 1: one k for everything
    counts = {len(v) for v in (*peptide_ents.values(), *receptor_ents.values())}
    if len(counts) != 1:
        return None
    k = counts.pop()
    if k < 2:
        return None

    # condition 2: denser than a perfect matching
    edges = sum(1 for p in peptide_chains for c in partners.get(p, []) if c in receptors)
    unit = PackingUnit(copies=k, peptide_entities=peptide_ents,
                       receptor_entities=receptor_ents, edges=edges)
    if unit.excess_edges <= 0:
        return None
    return unit


def interface_sizes(block, peptide_chain: str, candidates: Sequence[str]) -> dict[str, int]:
    """Heavy-atom contacts between one peptide chain and each candidate receptor chain.

    The discriminator the plan calls for, and the reason the edge list cannot supply it:
    ``peptide_binding_partners`` is a set of booleans, so a 400-contact interface and a
    3-contact lattice brush are the same entry in it. Counting contacts separates them by
    two orders of magnitude.

    Contacts rather than buried surface area on purpose. Buried area needs a solvent model
    and a surface algorithm, and would be a second implementation of something no other
    part of this repo does; a contact count needs only the coordinates that are already
    loaded and answers the only question being asked -- which of these interfaces is the
    real one.
    """
    import numpy as np

    pep = load_chain_residues(block, peptide_chain)
    pep_xyz = np.array([a.xyz for r in pep.values() for a in r.atoms.values()
                        if a.element.upper() != "H"], dtype=float)
    out: dict[str, int] = {}
    if pep_xyz.size == 0:
        return {c: 0 for c in candidates}

    for cid in candidates:
        res = load_chain_residues(block, cid)
        xyz = np.array([a.xyz for r in res.values() for a in r.atoms.values()
                        if a.element.upper() != "H"], dtype=float)
        if xyz.size == 0:
            out[cid] = 0
            continue
        # one chunked pass rather than a full N*M matrix: a 400-residue receptor against a
        # 3000-atom peptide is 12 million distances, and several candidates per peptide
        n = 0
        for start in range(0, len(pep_xyz), 512):
            block_xyz = pep_xyz[start:start + 512]
            d = np.linalg.norm(block_xyz[:, None, :] - xyz[None, :, :], axis=-1)
            n += int((d <= INTERFACE_CONTACT_A).sum())
        out[cid] = n
    return out


def resolve_packing_partners(block, peptide_chain: str, unit: PackingUnit,
                             candidates: Sequence[str]) -> tuple[list[str], str, bool]:
    """The dominant receptor copies per entity, by interface size.

    Returns the resolved chain ids, a sentence saying what was measured, and whether any
    entity kept more than one copy. The numbers are in the sentence because they are the
    evidence: a lattice brush and a real interface differ by a factor of ten or more, and a
    reader of the edge-case table should be able to see the separation rather than take the
    correction on trust.

    **Not "one partner per copy".** That was the first version and it is wrong for 39 of
    this set's 166 resolutions, where two receptor copies bury interfaces within a factor
    of 2.5 of each other -- 9LN7-D's are 208 and 207 contacts. Those peptides sit at a real
    interface between two copies, and keeping only one would delete a receptor the peptide
    actually touches. See :data:`PACKING_KEEP_FRACTION`.
    """
    sizes = interface_sizes(block, peptide_chain, candidates)
    kept: list[str] = []
    notes: list[str] = []
    shared = False
    for _seq, copies in sorted(unit.receptor_entities.items()):
        present = [c for c in copies if c in sizes]
        if not present:
            continue
        best = max(present, key=lambda c: (sizes[c], c))
        if sizes[best] == 0:
            continue
        floor = sizes[best] * PACKING_KEEP_FRACTION
        keep_here = sorted(c for c in present if sizes[c] >= floor)
        kept.extend(keep_here)
        shared = shared or len(keep_here) > 1
        ranked = ", ".join(f"{c} {sizes[c]}" for c in sorted(present, key=lambda c: -sizes[c]))
        notes.append(f"kept {','.join(keep_here)} of [{ranked}] contacts")
    return sorted(kept), "; ".join(notes), shared


# --------------------------------------------------------------------------- #
# Step 3: receptor chains, by the rule the reference configs follow         #
# --------------------------------------------------------------------------- #


@dataclass
class TargetSet:
    """One peptide chain's receptor chains, and everything needed to emit them."""

    chains: list[str] = field(default_factory=list)
    seqs: list[str] = field(default_factory=list)
    #: chain ids left out, and why -- a peptide-entity copy, or not a polymer
    excluded: dict[str, str] = field(default_factory=dict)
    #: set when the annotation's partner list was a crystal-packing artefact and the true
    #: partner was resolved from interface size instead. Carries what was measured, so the
    #: correction is checkable rather than something to take on trust.
    packing_note: str = ""

    def __len__(self) -> int:
        return len(self.chains)


def select_target_chains(row, model: CifPolymers, peptide_chains: list[str],
                         pdb: str, peptide_chain: str | None = None,
                         packing: "PackingUnit | None" = None) -> TargetSet:
    """The receptor chains one peptide chain is in contact with.

    The rule is ``peptide_binding_partners`` read literally: this peptide chain's own
    partner list, minus the peptide chains, keeping only chains that are polymers.

    **This chain's own contacts, not the entry's union.** An earlier generation of this
    pipeline unioned the partner lists of *every* peptide chain in the entry, which is what
    the reference set ``configs_original_with_MSAs`` had done. That declares receptors the
    peptide never touches: 8G8N's chain C contacts A, B and E, but the entry has six
    peptide chains and their contacts between them cover all twelve non-peptide chains, so
    its config carried all twelve. A config should describe the complex the peptide is
    actually in, so each chain now gets its own list and nothing more.

    Pass ``peptide_chain`` for that chain's own contacts. Omitting it still returns the
    entry-wide union, which :func:`characterize_entry` uses for one narrow purpose -- asking
    whether the entry has *any* receptor at all before it does the per-chain work.

    Two further parts of the rule are easy to get wrong and both matter:

    * **Polymers only.** A partner list can name a chain that is an ion or a ligand with its
      own auth id -- 25II's ``B``, 9PHS's ``I``/``J``/``L`` -- and those have no sequence to
      declare. They account for all eight entries where a chain count alone looked divergent.
    * **A partner that is another copy of the peptide's own entity is excluded**: the list
      names chains, not entities, so 9CQA's second deposited copy of its peptide would
      otherwise come back as a receptor, full-length and untrimmed.

    ``packing`` overrides the annotation for one case it gets wrong. When the entry is k
    copies of one complex -- see :func:`detect_crystal_packing` -- the partner list mixes
    the peptide's real receptor with chains of a neighbouring copy, and the true partner is
    resolved from interface size instead. Only ever applied per chain: the entry-wide union
    is used for one gate and does not need correcting.
    """
    out = TargetSet()
    peptide_seqs = {s for s in (model.sequence(p) for p in peptide_chains) if s}
    partners = parse_partners(row.get("peptide_binding_partners"))
    sources = [peptide_chain] if peptide_chain is not None else peptide_chains
    contacts = sorted({c for p in sources for c in partners.get(p, [])})

    for cid in contacts:
        if cid in peptide_chains:
            continue
        seq = model.sequence(cid)
        if not seq:
            out.excluded[cid] = "not a polymer chain"
            continue
        if seq in peptide_seqs:
            out.excluded[cid] = "copy of the peptide entity"
            continue
        out.chains.append(cid)
        out.seqs.append(seq)

    if packing is not None and peptide_chain is not None and len(out.chains) > 1:
        resolved, note, shared = resolve_packing_partners(model.block, peptide_chain,
                                                          packing, out.chains)
        if shared:
            note += ("; more than one copy of a receptor entity is above the "
                     "keep fraction, so this peptide sits at a real interface between "
                     "copies rather than in one of them")
        if resolved and set(resolved) != set(out.chains):
            for cid in out.chains:
                if cid not in resolved:
                    out.excluded[cid] = "crystal-packing contact, not this copy's partner"
            out.chains = resolved
            out.seqs = [model.sequence(c) or "" for c in resolved]
            out.packing_note = note
    return out


# --------------------------------------------------------------------------- #
# Step 4: how completely the experiment modelled it                         #
# --------------------------------------------------------------------------- #

def residue_completeness(res, ccd: CCDLibrary) -> dict[str, str]:
    """Residues the experiment modelled only in part, as ``"COMP@pos" -> "k/n heavy"``.

    A position with *no* atoms at all is an unmodelled residue and handled elsewhere. This
    is the other half of the same problem, and the half nothing was checking: a residue can
    be present with a fraction of its atoms, and the config will still declare the whole
    component. 7YA5's ``JFF`` is modelled with 16 of its 30 heavy atoms and 7Y99's opening
    ``ALA`` with 2 of 5 -- Protenix will be asked to build atoms the reference structure
    cannot score, which is worth knowing before the peptide goes into a benchmark.

    Leaving atoms are excluded from both sides of the ratio: a CCD component is the free
    monomer and carries an ``OXT`` that a linked residue is not supposed to have, so
    counting it would report every ordinary residue as incomplete.
    """
    out: dict[str, str] = {}
    for r in res.residues:
        comp = ccd.component(r.comp_id)
        if comp is None:
            continue
        expected = {a.atom_id for a in comp.atoms if not a.is_hydrogen and not a.leaving}
        if not expected:
            continue
        got = len(expected & set(r.atom_ids()))
        if got < len(expected):
            where = r.label_seq_id if r.label_seq_id is not None else r.auth_seq_id
            out[f"{r.comp_id}@{where}"] = f"{got}/{len(expected)} heavy atoms modelled"
    return out


# --------------------------------------------------------------------------- #
# The characterization itself                                                 #
# --------------------------------------------------------------------------- #

@dataclass
class ChainCharacterization:
    """Everything known about one peptide chain, model-independent.

    This is the unit a builder consumes. It holds the raw
    :class:`peptide_chain_smiles.ChainSmilesResult` as well as the derived layout and bonds,
    so nothing downstream needs to open the mmCIF again -- including the RDKit molecule,
    which is why the in-memory object and not ``peptide_manifest.json`` is the API.

    ``excluded_because`` is set for a chain that cannot be built at all on
    model-independent grounds (no coordinates, an unmodelled gap in the middle, fewer
    residues than the floor). A model-specific reason -- a token budget, a bond the format
    cannot express -- is *not* recorded here; that is the builder's call to make and to
    report.
    """

    pdb: str
    chain: str
    cif: Path
    #: `_entity_poly` sequence of this chain: the molecule, before trimming
    entity_seq: str = ""
    layout: ChainLayout | None = None
    result: object = None                 # ChainSmilesResult
    bonds: list[BondSpec] = field(default_factory=list)
    incomplete_residues: dict[str, str] = field(default_factory=dict)
    #: the receptor chains *this* peptide chain contacts -- what its config declares
    targets: TargetSet = field(default_factory=TargetSet)
    excluded_because: str = ""
    #: set when this chain was dropped in favour of a better-resolved copy of the same entity
    duplicate_of: str = ""
    #: the copies this chain won against, when it is the one that was kept
    copies_considered: list[str] = field(default_factory=list)
    source_row: dict = field(default_factory=dict)

    # ---- identity -----------------------------------------------------------------
    @property
    def name(self) -> str:
        return f"{self.pdb}_{self.chain}"

    @property
    def smiles(self) -> str | None:
        return self.result.smiles if self.result is not None else None

    @property
    def peptide_seq(self) -> str:
        """One-letter sequence of what was modelled, segments concatenated."""
        return "".join(s.sequence for s in self.layout.segments) if self.layout else ""

    @property
    def n_residues(self) -> int:
        if self.layout is None:
            return 0
        return sum(len(s.positions) for s in self.layout.segments) + len(self.layout.ligands)

    @property
    def buildable(self) -> bool:
        return not self.excluded_because and not self.duplicate_of and self.layout is not None

    # ---- shape --------------------------------------------------------------------
    @property
    def category(self) -> str:
        return self.layout.category if self.layout else f"excluded ({self.excluded_because})"

    @property
    def foldable_as_single_chain(self) -> bool:
        """True when the whole peptide is one polymer chain and nothing else.

        The strongest statement a builder can act on: no extra entities, so no bond needs
        declaring and every model can express the peptide. Inline CCD modifications do not
        break it -- a modified residue that sits in the sequence is still one chain.
        """
        if self.layout is None:
            return False
        return len(self.layout.segments) == 1 and not self.layout.ligands

    @property
    def declared_bonds(self) -> list[BondSpec]:
        """Bonds a config has to spell out, i.e. everything the polymer does not imply."""
        return [b for b in self.bonds if not b.implicit]

    def bond_requirements(self) -> dict[str, int]:
        """How many declared bonds fall in each row of the compatibility table.

        The filter a model-specific builder wants::

            reqs = c.bond_requirements()
            if any(k.startswith("protein-protein") for k in reqs):   # AF3 would drop these
                ...
        """
        out: dict[str, int] = {}
        for b in self.declared_bonds:
            out[b.requirement] = out.get(b.requirement, 0) + 1
        return out

    def bond_subtypes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.declared_bonds:
            out[b.subtype] = out.get(b.subtype, 0) + 1
        return out

    @property
    def head_to_tail(self) -> bool:
        """Cyclised N-to-C. Boltz-2 can express this as ``cyclic: true`` instead of a bond."""
        return any(b.subtype == "head-to-tail" for b in self.bonds)

    @property
    def head_to_tail_disulfide(self) -> bool:
        """Ring closed by an SG-SG bond between the terminal residues, not by the backbone.

        Kept separate from :attr:`head_to_tail` on purpose. Both mean "this peptide is a
        ring", but a cyclisation switch builds the backbone amide, so flipping it here
        would create a C-N bond the structure does not have and still leave the real SG-SG
        bond undeclared. A builder that only needs to know "is it a ring" should test both
        flags; one that is about to emit ``cyclic: true`` must test only the first.
        """
        return any(b.subtype == "head-to-tail disulfide" for b in self.bonds)

    # ---- what the deposition itself got wrong -------------------------------------
    @property
    def mmcif_fragments(self) -> int:
        return self.result.num_fragments() if self.result is not None else 0

    @property
    def overvalent_atoms(self) -> list[str]:
        asm = getattr(self.result, "assembly", None)
        return list(asm.overvalent_atoms) if asm is not None else []


@dataclass
class EntryCharacterization:
    """One PDB entry: its peptide chains, its receptor chains, and what was skipped."""

    pdb: str
    cif: Path | None = None
    #: union of every peptide chain's contacts. Only asks "does this entry have a receptor
    #: at all"; what a config declares is the per-chain `ChainCharacterization.targets`.
    targets: TargetSet = field(default_factory=TargetSet)
    #: every non-peptide polymer chain the entry has, contact or not
    all_polymer_chains: list[str] = field(default_factory=list)
    chains: list[ChainCharacterization] = field(default_factory=list)
    excluded_because: str = ""
    source_row: dict = field(default_factory=dict)

    @property
    def buildable(self) -> list[ChainCharacterization]:
        """The chains a builder should consider: one per peptide entity, none excluded."""
        return [c for c in self.chains if c.buildable]

    def not_declared_for(self, chain: ChainCharacterization) -> list[str]:
        """Polymer chains of this entry that ``chain``'s config leaves out.

        Per peptide chain, because the target list is: a chain another peptide of the entry
        contacts but this one does not belongs here, not in the config.
        """
        return [c for c in self.all_polymer_chains if c not in chain.targets.chains]


# --------------------------------------------------------------------------- #
# Step 5: one chain per peptide entity                                      #
# --------------------------------------------------------------------------- #

def pick_best_copy(candidates: list[ChainCharacterization]) -> dict[str, str]:
    """One chain per peptide *entity*, keeping the copy the experiment resolved best.

    A deposition often contains several copies of the same peptide, and they are not
    equally well resolved. Since terminal unmodelled residues are trimmed away, two copies
    of one molecule can come out as two different peptides: 9GLX resolves 7 residues of its
    16-mer in chain K and 15 in chain Q, and the old key -- the *modelled* sequence -- saw
    those as unrelated and built both. 8SE7 built seven configs of one 40-mer that way,
    each a differently truncated version of the same molecule.

    Grouping on the ``_entity_poly`` sequence instead asks the question that matters: is
    this the same molecule? If it is, the copy with the most resolved residues wins, ties
    broken on chain id so the choice is reproducible.

    Marks the losers in place -- ``duplicate_of`` on each, ``copies_considered`` on the
    winner -- and returns the reasons for logging. Groups are kept separate per entity,
    since an entry can hold copies of two different peptides and merging them would
    misreport both.
    """
    by_entity: dict[str, list[ChainCharacterization]] = {}
    for c in candidates:
        by_entity.setdefault(c.entity_seq or c.peptide_seq, []).append(c)

    dropped: dict[str, str] = {}
    for members in by_entity.values():
        best = max(members, key=lambda c: (c.n_residues, [-ord(x) for x in c.chain]))
        if len(members) > 1:
            best.copies_considered = sorted(c.chain for c in members)
        for c in members:
            if c is best:
                continue
            c.duplicate_of = best.chain
            dropped[c.chain] = (
                f"copy of the same peptide entity as chain {best.chain}, which resolved "
                f"{best.n_residues} residue(s) to this one's {c.n_residues}"
            )
    return dropped


# --------------------------------------------------------------------------- #
# Running the steps over an entry, and over a list                            #
# --------------------------------------------------------------------------- #

def _characterize_chain(pdb: str, pep: str, row, cif, model, peptide_chains,
                        packing, ccd: CCDLibrary, decisions: dict,
                        require_targets: bool) -> ChainCharacterization:
    """One peptide chain: its layout, its bonds, and whether it stays in the set.

    Every ``return`` before the end is an exclusion, and each sets ``excluded_because``
    first -- that field is what :attr:`ChainCharacterization.buildable` reads and what
    :func:`manifest_rows` serialises, so a chain that leaves here leaves with its reason
    attached. The order of the tests is deliberate and is the subject of the comments
    below: structural failures are reported before the cyclicity gate, so a chain that is
    both malformed and acyclic is reported as malformed.

    Split out of :func:`characterize_entry` on 2026-09-15. Byte-identical manifest and
    edge-case table before and after, over all 347 passing entries.
    """
    c = ChainCharacterization(pdb=pdb, chain=pep, cif=cif,
                              source_row=dict(row))
    c.targets = select_target_chains(row, model, peptide_chains, pdb,
                                     peptide_chain=pep, packing=packing)

    seq = model.sequence(pep)
    if not seq:
        c.excluded_because = ("the peptides list names a chain _entity_poly does not "
                              "have")
        log(f"[{pdb}:{pep}] {c.excluded_because}; skipping chain.")
        return c
    c.entity_seq = seq

    if require_targets and not c.targets.chains:
        # The entry has a receptor somewhere, but not one this peptide touches. A
        # config would then be the peptide alone, with nothing to fold against.
        c.excluded_because = ("peptide_binding_partners names no contacting polymer "
                              "chain for this peptide chain")
        log(f"[{pdb}:{pep}] {c.excluded_because}; skipping chain.")
        return c

    # A chain a decision excludes never reaches the builders: no build block, no
    # config. The policy is in edge_case_decisions.yaml and it is absolute -- an edge
    # case with no applied repair means the chain leaves the set, because a config
    # that is knowingly wrong is worse than a missing one. A missing config is visible
    # in a count; a wrong one becomes a prediction someone treats as a measurement.
    if f"{pdb}_{pep}" in edge_cases.excluded_chains(decisions):
        # Short and identical for every excluded chain, because `category` is built
        # from this string and a per-chain sentence in it would give each excluded
        # chain its own category and make the counter useless. The reason lives in
        # the YAML, which is where a reader should be sent anyway.
        c.excluded_because = "excluded by a recorded decision (edge_case_decisions.yaml)"
        why = " ".join((decisions.get(f"{pdb}_{pep}", {}).get("reason") or "").split())
        log(f"[{pdb}:{pep}] {c.excluded_because}: {why[:150]}")
        return c

    try:
        res = chain_to_smiles(str(cif), pep, ccd)
    except Exception as e:    # noqa: BLE001
        c.excluded_because = f"SMILES could not be built: {type(e).__name__}: {e}"
        log(f"[{pdb}:{pep}] {c.excluded_because}")
        return c
    if not res.ok:
        c.excluded_because = f"SMILES could not be built: {res.error}"
        log(f"[{pdb}:{pep}] {c.excluded_because}")
        return c
    c.result = res

    # A per-chain repair from edge_case_decisions.yaml, applied before the layout and
    # the bond classification so the manifest carries it and every builder inherits it.
    moved = edge_cases.apply_bond_redeclaration(pdb, pep, res, decisions)
    if moved:
        log(f"[{pdb}:{pep}] {moved}")
        res.observations.append(Observation.of(
            "label_overstates_chemistry", moved, repair=moved))

    c.layout = plan_chain(res, seq, ccd, model.comp_at(pep))
    c.bonds = classify_bonds(res, c.layout, ccd)
    c.incomplete_residues = residue_completeness(res, ccd)

    if c.layout.interior_gap:
        c.excluded_because = (f"unmodelled residue(s) inside the sequence at "
                              f"{sorted(c.layout.interior_gap)}")
        log(f"[{pdb}:{pep}] !! {c.excluded_because}; excluding this chain.")
        return c
    if c.layout.peptide_disconnected:
        c.excluded_because = (f"the chain is not one bonded molecule "
                              f"({', '.join(c.layout.unattached)})")
        log(f"[{pdb}:{pep}] !! {c.excluded_because}; excluding this chain.")
        return c
    if c.n_residues < MIN_RESIDUES:
        c.excluded_because = f"only {c.n_residues} residue(s)"
        log(f"[{pdb}:{pep}] {c.excluded_because}; skipping.")
        return c

    # `is_cyclic` in the entry list is decided per PDB **entry**, and an entry that is
    # cyclic on one chain used to bring all its other peptide chains in with it. 9IFM
    # names 18 peptide chains and 2 of them are cyclic; 9B0Z's cyclic chain is F and
    # the chain that reached the configs was E. So the entry-level flag is a filter on
    # entries and never an answer about a chain, and the chain has to be asked
    # directly.
    #
    # Asked here with `cyclising_subtypes`, the same function
    # `pretzel_shared.cyclization` uses on the finished manifest, over the same serialised
    # bonds -- so the manifest
    # and the class table cannot disagree about which chains are cyclic. An empty
    # result means nothing in this chain closes a ring: not a missing label, an absent
    # bond. A chain whose ring-closing bonds exist but vote for no class is a different
    # case and stays -- `collapse` reports it rather than dropping it.
    #
    # This drops 26 chains at the entry set of 2026-09-14 and recruits 2 that had been
    # hidden behind a non-cyclic representative, taking n from 315 to 291.
    # Five of the 26 are tethered to another chain by a disulfide the characterization
    # deliberately does not traverse (8ONI-B, 9F6H-A, 9KFI-B, 9KFK-B, 9NCN-C); whether
    # a cross-chain tether makes a peptide cyclic is a curation question, and the
    # answer recorded on 2026-09-14 is no.
    if not cyclising_subtypes({"build": {"inter_bonds": inter_bonds_block(c)}}):
        c.excluded_because = "no bond in this chain closes a ring, so it is not cyclic"
        log(f"[{pdb}:{pep}] {c.excluded_because}; excluding this chain.")
        return c

    # Past every gate: this chain is in the set, and `excluded_because` is still empty,
    # which is what makes `buildable` true for it.
    return c


def characterize_entry(row, cif_dir: Path, ccd: CCDLibrary, overwrite: bool = False,
                       require_targets: bool = True,
                       decisions: dict | None = None) -> EntryCharacterization:
    """Steps 1-5 for one row of the peptides list.

    ``require_targets=False`` characterizes the peptide chains even when the entry has no
    receptor. A config needs something to fold against, so the pipeline keeps the default;
    an interactive look at one chain does not, and would otherwise get nothing back.
    """
    pdb = str(row["pdb_id"]).strip().upper()
    decisions = decisions if decisions is not None else {}
    entry = EntryCharacterization(pdb=pdb, source_row=dict(row))
    peptide_chains = comma_list(row.get("peptide_chains"))

    if not peptide_chains:
        entry.excluded_because = "the peptides list names no peptide chain"
        return entry

    cif = fetch_cif(pdb, cif_dir, overwrite=overwrite)
    if cif is None:
        entry.excluded_because = "the mmCIF could not be fetched or read"
        return entry
    entry.cif = cif
    try:
        model = CifPolymers(cif)   # declared sequences and residue numbering only
    except Exception as e:        # noqa: BLE001
        entry.excluded_because = f"failed to parse the mmCIF: {e}"
        return entry

    # Entry-wide, and used for nothing but the gate below: the per-chain lists are what a
    # config declares. The two agree on emptiness -- the filters are per chain id and do not
    # depend on which peptide named the chain -- so an entry with no receptor anywhere is
    # still caught here, before any per-chain work.
    # Detected once for the entry; applied per chain, because which copy is the true
    # partner is a different answer for each peptide copy.
    packing = detect_crystal_packing(
        model, peptide_chains, parse_partners(row.get("peptide_binding_partners")))
    if packing is not None:
        log(f"[{pdb}] looks like {packing.copies} copies of one complex: "
            f"{packing.edges} peptide-receptor edge(s) where a clean matching has "
            f"{packing.copies * len(packing.receptor_entities)}; resolving each peptide's "
            f"partner from interface size")

    entry.targets = select_target_chains(row, model, peptide_chains, pdb)
    entry.all_polymer_chains = [c for c in comma_list(row.get("all_chain_ids"))
                                if c not in peptide_chains and model.sequence(c)]
    copies = sorted(c for c, why in entry.targets.excluded.items()
                    if why == "copy of the peptide entity")
    if copies:
        log(f"[{pdb}] chain(s) {','.join(copies)} are copies of the peptide entity; "
            f"not receptor chains.")
    if not entry.targets.chains:
        entry.excluded_because = ("no contacting polymer chain that is not the peptide "
                                  "itself")
        if require_targets:
            return entry

    for pep in sorted(peptide_chains):
        entry.chains.append(_characterize_chain(
            pdb, pep, row, cif, model, peptide_chains, packing, ccd, decisions,
            require_targets))

    for chain, why in pick_best_copy([c for c in entry.chains if c.buildable]).items():
        log(f"[{pdb}:{chain}] {why}; skipping.")

    for c in entry.buildable:
        log(f"[{pdb}:{c.chain}] segments={[s.sequence for s in c.layout.segments]} "
            f"ligands={[l.comp_id for l in c.layout.ligands] or 'none'} "
            f"bonds={len(c.bonds)} declared={len(c.declared_bonds)}"
            + (f" split={c.layout.split_junctions}" if c.layout.split_junctions else "")
            + (f" trimmed={sorted(c.layout.dropped_terminal)}"
               if c.layout.dropped_terminal else ""))
    return entry


def characterize_peptides(input_csv: Path, cif_dir: Path, ccd: CCDLibrary,
                          overwrite: bool = False,
                          only: list[str] | None = None,
                          decisions: dict | None = None) -> list[EntryCharacterization]:
    """Characterize every QC-passing entry of a peptides list, in list order."""
    df = pd.read_csv(input_csv)
    df.dropna(subset=["pdb_id"], inplace=True)
    if "passing" in df.columns:
        df = df[df["passing"] == True]  # noqa: E712
    if only:
        want = {p.upper() for p in only}
        df = df[df["pdb_id"].str.upper().isin(want)]
    log(f"{len(df)} QC-passing entries")

    out = []
    for _, row in df.iterrows():
        entry = characterize_entry(row, cif_dir, ccd, overwrite=overwrite,
                                   decisions=decisions)
        if entry.excluded_because:
            log(f"[{entry.pdb}] {entry.excluded_because}; skipping entry.")
        out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# peptide_manifest.json: the part of all this that serialises                  #
# --------------------------------------------------------------------------- #

def _bond_id(b) -> frozenset:
    """A bond's identity: its two (residue, atom) ends, unordered.

    Two residues can carry more than one bond between them, so the residue pair alone does
    not identify one.
    """
    if isinstance(b, BondSpec):
        return frozenset(((b.key1, b.atom1), (b.key2, b.atom2)))
    return frozenset(((b.res1, b.atom1), (b.res2, b.atom2)))


def _bond_class(spec) -> dict:
    """The classification fields of a :class:`BondSpec`, or empty when it has none."""
    if spec is None:
        return {}
    return {"subtype": spec.subtype, "requirement": spec.requirement,
            "implicit": spec.implicit, "same_chain": spec.same_chain,
            "mol_type1": spec.mol_type1, "mol_type2": spec.mol_type2,
            "source": spec.source}


#: The cyclization vocabulary, read once. ``load_policy`` opens a file and validates it,
#: and ``manifest_rows`` asks per chain -- 945 times on this entry set.
_POLICY: dict | None = None


def _policy() -> dict:
    global _POLICY
    if _POLICY is None:
        _POLICY = load_policy()
    return _POLICY


def chain_cyclization_methods(c: ChainCharacterization) -> list[str]:
    """Every cyclization method this chain is closed by, in the entry list's own words.

    The complete answer, and the only place it is written down. The entry list's
    ``cyclization_method`` column is per PDB *entry* and reads ``_struct_conn`` alone;
    this is per chain and covers every bond the characterization found, the ones perceived
    from interatomic distance included. `8FVM-C`, `8V30-F` and `9XMM-E` each carry a
    ring-closing bond the deposition never declared, so each gains a method here that the
    entry list does not name.

    Asked through :func:`cyclising_subtypes` over :func:`inter_bonds_block`, the same
    function and the same serialised bonds the cyclicity gate and
    ``pretzel_shared.cyclization`` uses, so the manifest cannot disagree with either about
    what closes this chain.

    Empty for a chain whose bonds were never traced -- an entry excluded before the
    per-chain work -- and also, legitimately, for a chain whose only ring-closing bond is
    an ordinary peptide bond lying on the macrocycle. The two are told apart by
    ``excluded_because``, which the row already carries.
    """
    if c.result is None or not c.bonds:
        return []
    subtypes = cyclising_subtypes({"build": {"inter_bonds": inter_bonds_block(c)}})
    return cyclization_methods(subtypes, _policy())


def inter_bonds_block(c: ChainCharacterization) -> list[dict]:
    """The ``build.inter_bonds`` list for one chain.

    Split out of :func:`build_block` because the cyclicity test in
    :func:`characterize_entry` has to run *before* the rest of the build block exists, and
    it has to see exactly the bonds a reader of the manifest will see. Two serialisations
    of the same bonds would let "is this chain cyclic" be answered one way here and another
    way by ``pretzel_shared.cyclization``, which is the disagreement this function exists to
    make impossible.
    """
    spec_of = {_bond_id(s): s for s in c.bonds}
    return [
        {"res1": list(b.res1), "atom1": b.atom1,
         "res2": list(b.res2), "atom2": b.atom2, "order": b.order,
         **_bond_class(spec_of.get(_bond_id(b)))}
        for b in c.result.inter_bonds
    ]


def build_block(c: ChainCharacterization) -> dict:
    """The machine-readable half of a manifest row: what a config builder needs.

    Everything else in a row is a *summary* -- prose notes, counts, category labels -- meant
    for a human scanning the file. Builders that read those instead have to recover
    structure from sentences (``"inline CCD modification"`` matched as a substring) and
    invent what the summary omits, and both AF3 and Boltz2 got peptides wrong that way: no
    field states where a segment starts, so each builder guessed the offset between a
    residue's ``label_seq_id`` and its index in the sequence it emits, and guessed wrong for
    every chain whose first declared bond is not at position 1.

    So this block is explicit and positional, never prose. It is the serialised form of
    :class:`ChainCharacterization`'s layout, residues and bonds -- the same objects an
    in-process builder gets -- minus the RDKit molecule, which no config needs.

    Present only for a chain that is actually buildable, which makes ``"build" in row`` the
    single test for "a builder should look at this peptide chain".
    """
    res, layout = c.result, c.layout
    return {
        # Every residue the assembly kept, in the deposition's own order. `key` is the
        # ResidueKey tuple the bonds below refer to; `label_seq_id` is null for a residue
        # that is not part of the polymer.
        "residues": [
            {"key": list(r.key), "label": r.label, "comp_id": r.comp_id,
             "label_seq_id": r.label_seq_id, "is_polymer": r.is_polymer}
            for r in res.residues
        ],
        # Runs of consecutive polymer positions that can be chained inline. `positions` are
        # label_seq_id values; `modifications` index into `sequence`, 1-based, so no
        # consumer has to relate the two coordinate systems itself.
        "segments": [
            {"positions": list(s.positions), "sequence": s.sequence,
             "modifications": [[pos, ccd] for pos, ccd in s.modifications]}
            for s in layout.segments
        ],
        # Residues that cannot be chained inline and travel as their own entity.
        "ligands": [
            {"key": list(l.key), "comp_id": l.comp_id, "position": l.position}
            for l in layout.ligands
        ],
        # Every inter-residue bond, by residue key and atom name, in the mmCIF's own order,
        # each carrying the classification `classify_bonds` already worked out: what kind of
        # linkage it is, which row of the compatibility table it needs, and whether the
        # polymer declaration gives it for free. A builder judges a bond from these rather
        # than re-deriving them from component names -- which is what forced the earlier
        # builders to parse `declared_bonds` prose.
        "inter_bonds": inter_bonds_block(c),
        # Bonds the assembly could not apply -- a deposition defect, correctly absent from
        # the molecule. Carried so a builder does not have to rediscover why a bond in the
        # mmCIF is missing from `inter_bonds`.
        "unresolved_bonds": [
            {"res1": list(b.res1), "atom1": b.atom1, "res2": list(b.res2),
             "atom2": b.atom2, "why": why}
            for b, why in (res.assembly.unresolved_bonds if res.assembly else [])
        ],
        # The receptor chains this peptide contacts, with the sequences a config emits, so
        # the mmCIF is not needed a second time.
        "targets": [{"chain": cid, "sequence": seq}
                    for cid, seq in zip(c.targets.chains, c.targets.seqs)],
        # A peptide whose SMILES is several disconnected molecules cannot be used as a
        # single ligand entity; counted here so the check does not need the RDKit molecule.
        "smiles_fragments": res.num_fragments(),
    }


def manifest_rows(entries: list[EntryCharacterization],
                  decisions: dict | None = None) -> tuple[list[dict], list]:
    """One readable row per peptide chain considered, buildable or not.

    A projection, not the characterization: the RDKit molecule and the residue/bond objects
    stay in memory. The SMILES string *is* included -- it is the exact molecule, it costs
    nothing to carry, and a reader scanning the file for a specific peptide wants it there.

    Fields are conditional on purpose, so scanning the file shows the exceptions rather than
    a wall of empty keys -- and only *declared* bonds are listed, since the implicit backbone
    is the rest of them and says nothing a reader does not already assume.

    Returns the rows and the flat list of :class:`~dataset_curation.edge_cases.EdgeCase`
    they carry, because ``edge_cases.csv`` is the same information keyed the other way and
    deriving it twice is how the two would come to disagree.
    """
    decisions = decisions if decisions is not None else {}
    rows: list[dict] = []
    cases: list = []
    for entry in entries:
        if entry.excluded_because and not entry.chains:
            # a whole entry that never reached the per-chain work still gets rows, so no
            # listed peptide can vanish without a record
            for chain in sorted(comma_list(entry.source_row.get("peptide_chains"))) or ["?"]:
                rows.append({"pdb": entry.pdb, "chain": chain,
                             "category": "excluded (entry)",
                             "excluded_because": entry.excluded_because})
            continue

        for c in entry.chains:
            # Beside `category`, because it is the same kind of thing -- a label for the
            # chain rather than something a builder reads -- and conditional like every
            # other label here, so a chain with no traced bonds shows no empty list.
            methods = chain_cyclization_methods(c)
            row: dict = {
                "pdb": c.pdb,
                "chain": c.chain,
                "category": c.category,
                **({"cyclization_methods": methods} if methods else {}),
                "foldable_as_single_chain": c.foldable_as_single_chain,
                "n_segments": len(c.layout.segments) if c.layout else 0,
                "n_ligand_entities": len(c.layout.ligands) if c.layout else 0,
            }
            if c.excluded_because:
                row["excluded_because"] = c.excluded_because
            if c.duplicate_of:
                row["duplicate_of_chain"] = c.duplicate_of
            if c.copies_considered:
                row["chosen_among_copies"] = c.copies_considered
            if c.layout is not None and c.layout.residue_notes:
                row["residues"] = dict(sorted(c.layout.residue_notes.items()))
            if c.declared_bonds:
                # Only the bonds a config has to spell out. The implicit backbone is every
                # other bond in the chain and listing it would bury the interesting ones --
                # a 46-mer would contribute 45 lines saying "peptide bond, as expected".
                row["bond_requirements"] = c.bond_requirements()
                row["bond_subtypes"] = c.bond_subtypes()
                row["declared_bonds"] = [b.describe() for b in c.declared_bonds]
            if c.bonds:
                row["implicit_backbone_bonds"] = len(c.bonds) - len(c.declared_bonds)
            if c.head_to_tail:
                row["head_to_tail"] = True
            if c.head_to_tail_disulfide:
                row["head_to_tail_disulfide"] = True
            # This chain's own contacts, which is exactly what its config declares.
            row["target_chains"] = c.targets.chains
            if c.targets.excluded:
                row["target_chains_excluded"] = dict(sorted(c.targets.excluded.items()))
            not_declared = entry.not_declared_for(c)
            if not_declared:
                row["non_contacting_chains_not_declared"] = not_declared
            if c.incomplete_residues:
                row["incomplete_residues"] = c.incomplete_residues
            if c.mmcif_fragments > 1:
                row["mmcif_fragments"] = c.mmcif_fragments
            if c.layout is not None and c.layout.metal_contacts:
                # Reported, never bonded, and deliberately kept out of `category`: a metal
                # coordination contact says something about the structure but nothing about
                # whether a config can be built.
                row["metal_contacts"] = c.layout.metal_contacts
            if c.result is not None and c.result.distance_bonds:
                row["bonds_found_by_geometry"] = c.result.distance_bonds
            if c.overvalent_atoms:
                # mol_assembly's own words: "always a defect in the inputs -- two sources
                # both claiming the same valence slot". An over-valent atom is what makes
                # 9I95's SMILES unreadable downstream.
                row["overvalent_atoms"] = c.overvalent_atoms
            if c.layout is not None and c.layout.unattached:
                row["unattached_entities"] = c.layout.unattached
            if c.smiles:
                row["smiles"] = c.smiles
            if c.buildable:
                row["build"] = build_block(c)

            # An empty edge_cases list means an ordinary chain, and that is what keeps the
            # regular manifest-to-config path clean: a builder needs no special knowledge
            # because a chain that needs special treatment says so, here.
            # The reader's observations, plus the ones only this layer can make: a
            # crystal-packing correction is about the entry's chain arrangement, which the
            # per-chain mmCIF reader never sees.
            seen = list(c.result.observations if c.result is not None else ())
            if c.targets.packing_note:
                seen.append(Observation.of(
                    "crystal_packing",
                    f"the annotation's partner list mixes this copy's receptor with "
                    f"chains of a neighbouring copy; resolved from interface size "
                    f"({c.targets.packing_note})",
                    resolution=c.targets.packing_note,
                    target_chains=",".join(c.targets.chains)))
            chain_cases = edge_cases.classify(c.pdb, c.chain, seen, decisions)
            row["edge_cases"] = [e.as_manifest_entry() for e in chain_cases]
            cases.extend(chain_cases)
            rows.append(row)
    return rows, cases


def write_manifest(entries: list[EntryCharacterization], path: Path,
                   decisions: dict | None = None) -> list[dict]:
    """Write ``peptide_manifest.json`` and ``edge_cases.csv`` beside it.

    The two are written together because they are one answer keyed two ways -- per chain
    in the manifest, per flagged chain in the CSV -- and writing them from one pass is
    what stops a count in the paper's edge-case table from disagreeing with the manifest.
    """
    rows, cases = manifest_rows(entries, decisions)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    log(f"peptide categories: {counts} -> {path}")
    # A chain excluded after its layout was planned keeps the layout's category, so the
    # line above cannot show it. Counted separately rather than left to the per-chain log
    # lines: a drop nobody can see in a count is a drop nobody argues with.
    why: dict[str, int] = {}
    for r in rows:
        if "build" not in r and r.get("excluded_because"):
            why[r["excluded_because"]] = why.get(r["excluded_because"], 0) + 1
    if why:
        log("chains with no build block, by reason:")
        for reason, n in sorted(why.items(), key=lambda kv: -kv[1]):
            log(f"  {n:5d}  {reason}")
    edge_cases.write_csv(cases, path.with_name("edge_cases.csv"))
    return rows


def main(argv=None):
    global DEBUG
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[3])
    ap.add_argument("input_csv", type=Path, nargs="?", default=None,
                    help="the curated entry list (default: data_dir/peptides_list.csv)")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptides_list.csv, "
                         "peptide_manifest.json, processed_data/, cofold_inputs/, "
                         "cofold_outputs/, etc")
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--cif-dir", type=Path, default=None)
    ap.add_argument("--components", type=Path, default=Path("components.cif"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)
    DEBUG = args.debug
    if args.input_csv is None:
        args.input_csv = input_path("peptides_list.csv", data_dir=args.data_dir,
                                    legacy=Path("peptides_list.csv"))
    if args.output is None:
        args.output = data_path("peptide_manifest.json", data_dir=args.data_dir,
                                legacy=Path("peptide_manifest.json"))

    if not args.components.exists():
        ap.error(f"--components {args.components} not found")
    log(f"Indexing CCD from {args.components} ...")
    ccd = CCDLibrary(str(args.components))

    decisions = edge_cases.load_decisions()
    log(f"{len(decisions)} per-chain decision(s) from edge_case_decisions.yaml")

    entries = characterize_peptides(args.input_csv, args.cif_dir or args.input_csv.parent,
                                   ccd, overwrite=args.overwrite, only=args.only,
                                   decisions=decisions)
    log("-" * 60)
    buildable = [c for e in entries for c in e.buildable]
    log(f"{len(buildable)} peptide chain(s) characterized as buildable")
    single = sum(1 for c in buildable if c.foldable_as_single_chain)
    log(f"  foldable as a single chain: {single}")
    reqs: dict[str, int] = {}
    for c in buildable:
        for k, v in c.bond_requirements().items():
            reqs[k] = reqs.get(k, 0) + v
    log(f"  declared bonds by table row: {reqs}")
    write_manifest(entries, args.output, decisions)


if __name__ == "__main__":
    sys.exit(main())
