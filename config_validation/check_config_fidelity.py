#!/usr/bin/env python3
"""Compare a co-folding model's prediction against the deposited structure, molecule first.

Answers three questions that are easy to conflate and have different owners:

1. **Did the config express the whole peptide?** Every residue the deposition modelled has
   to reach the model as something -- a position in a polymer chain, an inline CCD
   modification, or a ligand entity -- and every covalent bond between residues has to be
   either declared explicitly or made implicitly by the model along a chain's backbone.
   Anything that falls through is a defect in the *input*, and no amount of model quality
   recovers it.
1.5 **Did the prediction come back with the right number of atoms?** A plain census of the
   peptide's heavy atoms, reference against prediction, in both directions. This needs no
   bond chemistry and no atom-level correspondence beyond residue identity, so every model
   is expected to pass it: a model that drops or invents atoms has not returned the
   molecule at all, whatever its bonds look like. ``OXT`` is excused with a note -- whether
   a terminus carries it is a modelling convention, not a missing piece of the peptide.
2. **Did the prediction form the bonds?** Composition and connectivity of the predicted
   peptide against the reference, reported apart from questions 1 and 1.5 so a model
   failure is never read as a config gap or the other way round. Some bonds no co-folding
   model can express; those are separated out rather than counted against it.

    python3 check_config_fidelity.py --model Protenix \\
        --cifs        <DATA_DIR_PATH>/cifs \\
        --manifest    <DATA_DIR_PATH>/peptide_manifest.json \\
        --configs     <DATA_DIR_PATH>/cofold_inputs/protenix \\
        --components  <PATH_TO_COMPONENTS_CIF> \\
        --predictions <DATA_DIR_PATH>/cofold_outputs/protenix

``--configs`` is one flat directory per model, holding one config per peptide chain named
``<PDB>_<chainID><suffix>``: ``_seq_Protenix.json``, ``_AF3.json``, ``_HighFold3.json``,
``_BOLTZ2.yaml``, or ``.fasta`` for AF2. The as-run trees nested differently for every model and needed a
per-model special case here; they are preserved under ``models_cofold_inputs/raw_configs/``
and nothing reads them any more. ``--predictions`` still points at each model's own output
tree, which is still model-shaped.

Models
------
``--model`` picks an adapter. Each one knows only four things: where its configs and
predictions live, which chains of a prediction hold the peptide, how its config names a
bond, and which bonds its format cannot name at all. Everything else -- the reference
molecule, the bond accounting, the census -- is shared, so the five models are compared on
identical terms and none of them looks better for having a more forgiving adapter.

======== ===================== ========================= =========================
 model    peptide chains        declared bonds            format cannot express
======== ===================== ========================= =========================
Protenix  H, I, J ... plus one  ``covalent_bonds``        nothing
          chain per ligand      (entity, position, atom)
          entity
AF3       the first protein     ``bondedAtomPairs``       a bond within or between
          entity, plus one      (chain, residue, atom)    polymer entities
          chain per ligand
HighFold3 as AF3 -- the        as AF3                    as AF3, assumed; see
          configs are                                    ``HighFold3Adapter``
          AF3-dialect JSON
Boltz2    the deposition's own  ``constraints[].bond``    nothing
          chain id, plus        (chain, residue, atom)
          L1..Ln
AF2       the first chain of    none                      every explicit bond
          the prediction; no
          ligand entities
======== ===================== ========================= =========================

Seating the peptide
-------------------
Only Protenix's numbering is replayed from the builder, because ``_assign_entities`` is a
single fixed rule and the audit can rebuild it exactly. The other three are seated by
aligning the residues the deposition models against the residues the prediction returned,
on residue name.

That is deliberate rather than convenient. The AF3 and Boltz2 configs in this benchmark
were not all written by one generation of their builders -- some cut the ligand positions
out of the peptide chain and renumber, some keep them as ``UNK`` placeholders, some carry
unmodelled termini the deposition never resolved -- so any single arithmetic rule mis-seats
the peptide for configs written by another generation, and then reports every atom of that
chain as wrong. Aligning also keeps the audit independent: it re-derives where the peptide
ended up instead of trusting the builder's own account of where it put it, which is the
only way a builder that miscounts can be caught rather than agreed with.

The alignment is reported, not hidden. A gap in it is a residue one side has and the other
does not; a position where the two names disagree is the config having named the wrong
residue there, which is counted apart from a dropped atom because the fix is in the
builder, not in the model.

Bond accounting
---------------
A bond is identified by its two *atoms*, not just its two residues. Two residues can carry
more than one bond between them -- a staple that bridges a pair twice -- and keying on the
residue pair alone lets an undeclared second bond hide behind a declared first. The same
bond listed twice in one mmCIF, once as a ``covale`` and once from geometry, is counted
once.

Each inter-residue bond in the mmCIF lands in one of six buckets, and the last three are
kept apart because they have different owners -- a ceiling is a fact about the model, a
builder skip is a decision someone can revisit, and an uncovered bond is a bug:

* declared by the config
* implicit along a chain's backbone
* unrepresentable in the assembled molecule (a deposition defect, correctly omitted)
* beyond what this model's input format can express
* the format would carry it and the builder chose not to emit it
* uncovered -- nothing accounts for it

Only AF3 and AF2 have a real ceiling. AF3's input documentation states that "defining
covalent bonds between or within polymer entities is not currently supported", and a FASTA
has nowhere to put a bond at all. **Boltz2 has no such limit**, contrary to what
``build_configs_boltz2`` assumes: its schema parser reads ``atom1``/``atom2`` through its
atom index and tags every constraint ``COVALENT`` without checking entity type, and the
documented restriction is only to "CCD ligands and canonical residues" -- a canonical
protein residue is a legal endpoint. The builder drops polymer-polymer constraints anyway,
calling them a crash source, so for Boltz2 those bonds are a choice and not a law, and they
count against the config.

A seventh bucket runs the other way: bonds the config *creates* that the deposition does not
have, which is what happens when a chain is stitched back together across a position that
was pulled out into a ligand entity.

What counts as expected
-----------------------
Only what the config actually asked for:

* **Hydrogens are excluded.** A few depositions model them and the assembled molecule keeps
  them; no prediction has any. Counting them makes a faithful prediction look short.
* **Residues the layout deliberately dropped are excluded.** ``plan_chain`` records why it
  drops anything -- an unmodelled terminus, a cap the deposition never bonded to the
  peptide -- and a prediction cannot be faulted for lacking a residue that was never in its
  input.

Both were getting counted as model failures before this was tightened, which inflated the
"incomplete molecule" rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import yaml

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import log

from config_builders.build_configs_protenix import ALL_CHAIN_IDS, PEPTIDE_SEGMENT_IDS
from modules.mmcif_reading.bond_limits import (BOND_SLACK_A, BOND_TYPES, bond_bounds,
                                 bond_type, bond_verdict, is_amide)
from modules.mmcif_reading.ccd_library import CCDLibrary, smiles_atom_order
from dataset_curation import edge_cases
from dataset_curation.characterize_peptides import plan_chain
from dataset_curation.pretzel_set import manifest_drop_reason
from modules.mmcif_reading.peptide_chain_smiles import chain_to_smiles
from modules.mmcif_reading.cif_polymers import CifPolymers
from modules.mmcif_reading.exact_paths import exists_exact
from modules.pretzel_shared.data_dir import data_path

# --------------------------------------------------------------------------- #
# Reading a Protenix config back into the chain ids it gave each entity        #
#                                                                             #
# This lived in its own module while three scripts needed it. Two of those --  #
# the ligand-RMSD plot and the ground-truth template builder -- are            #
# prediction-side and out of scope, so this audit is the only caller left and  #
# the indirection no longer buys anything.                                     #
# --------------------------------------------------------------------------- #

@dataclass
class ConfigLayout:
    """Chain ids the config gave to the peptide and to the targets."""

    segment_ids: list[str] = field(default_factory=list)
    segment_seqs: list[str] = field(default_factory=list)
    ligand_ids: list[str] = field(default_factory=list)
    ligand_codes: list[str] = field(default_factory=list)
    target_ids: list[str] = field(default_factory=list)
    target_seqs: list[str] = field(default_factory=list)
    peptide_smiles: str | None = None
    #: the deposition chain each target id stands for, when the config names it outright.
    #: ``None`` means fall back to the manifest's ``target_chains`` in declaration order.
    target_auth: list[str] | None = None


def read_protenix_config(path: Path, n_segments: int) -> ConfigLayout:
    """Split a Protenix config's ``sequences`` back into peptide and target entities.

    ``_assign_entities`` emits them in one fixed order -- peptide segments, then targets,
    then the peptide's ligand entities -- which is what makes this readable without
    guessing: the first ``n_segments`` protein chains are the peptide, the rest are the
    receptor, and every ligand belongs to the peptide. ``n_segments`` is 0 for the smiles
    encoding, whose peptide is a ligand and whose protein chains are therefore all receptor.

    A plain parse, with no check that the ids are the ones ``_assign_entities`` would have
    chosen. A caller about to measure a prediction would add that check, because only a caller
    that is about to measure a prediction needs it. A caller that just wants the config's
    SMILES string or its target list does not.
    """
    cfg = json.loads(path.read_text())[0]
    out = ConfigLayout()
    proteins, ligands = [], []
    for item in cfg["sequences"]:
        if "proteinChain" in item:
            proteins.append(item["proteinChain"])
        elif "ligand" in item:
            ligands.append(item["ligand"])

    for chain in proteins[:n_segments]:
        out.segment_ids.append(chain["id"][0])
        out.segment_seqs.append(chain["sequence"])
    for chain in proteins[n_segments:]:
        out.target_ids.append(chain["id"][0])
        out.target_seqs.append(chain["sequence"])
    for lig in ligands:
        code = lig["ligand"]
        if code.startswith("CCD_"):
            out.ligand_ids.append(lig["id"][0])
            out.ligand_codes.append(code[4:])
        else:
            out.peptide_smiles = code
            out.segment_ids.append(lig["id"][0])   # the smiles encoding's whole peptide
    return out


#: The per-chain judgements, read once. This audit applies the same repairs the
#: characterization does -- see check_config() -- so the two cannot disagree about what the
#: deposition says for a chain a decision touches.
DECISIONS = edge_cases.load_decisions()

TSV_COLUMNS = [
    "peptide_chain", "pdb", "peptide_chain_id", "model", "encoding", "category",
    "duplicate_of_chain", "n_segments", "n_ligand_entities",
    # 0. config self-consistency, judged without the deposition
    "n_self_findings", "self_findings", "self_consistent",
    # 1. config fidelity
    "n_residues", "n_residues_expressed", "residues_dropped_by_design",
    "residues_unexplained",
    "n_ncaa", "ncaa", "ncaa_missing_from_ccd",
    "n_bonds_mmcif", "n_bonds_declared", "n_bonds_implicit", "n_bonds_unapplied",
    "n_bonds_uncovered", "bonds_uncovered", "bond_repaired_by_decision",
    "n_bonds_format_limit", "bonds_format_limit",
    "n_bonds_builder_skipped", "bonds_builder_skipped",
    "n_bonds_invented", "bonds_invented",
    "n_residues_over_declared", "residues_over_declared",
    "smiles_status", "n_atoms_mol", "n_atoms_smiles",
    "n_bonds_to_other_chains", "bonds_to_other_chains",
    "config_faithful", "config_notes",
    # 1.5 atom census
    "census_status", "n_atoms_deposited", "n_atoms_expected", "n_atoms_predicted",
    "n_atoms_missing", "atoms_missing", "n_residues_substituted",
    "residues_substituted", "n_atoms_over_declared",
    "n_atoms_unmodelled", "atoms_unmodelled", "chain_lengths_as_declared",
    "census_excused", "atoms_complete",
    # 2. bonds in the prediction
    "pred_status", "n_atoms_located", "atoms_absent",
    "n_declared_expected", "n_declared_formed", "declared_unformed",
    "n_implicit_expected", "n_implicit_formed", "implicit_unformed",
    "worst_inter_bond_A", "prediction_faithful",
]

#: One row per inter-residue bond per peptide chain, written by ``--bonds-out``. The unit
#: is the bond rather than the chain because that is the unit a failure actually has: a
#: chain row can only say "some declared bond did not form", and the string it packs them
#: into cannot be joined against another model's. Keyed on ``bond_id``, which is built from
#: the *deposition* -- identical whichever model is being audited -- so a cross-model join
#: can line the models up side by side.
BOND_TSV_COLUMNS = [
    "bond_id", "peptide_chain", "pdb", "peptide_chain_id", "category", "model", "encoding",
    "res1", "atom1", "res2", "atom2", "same_residue_pair",
    "coverage", "config_declares_pair", "config_declared_atoms",
    "status", "element1", "element2", "bond_type", "predicted_A",
    "outside_band_A", "formed", "geometry",
]

#: Two-sided read of a predicted bond length, reported *beside* ``status`` rather than
#: folded into it. ``status`` answers "did the model make this bond", which is the question
#: the config audit is about and the one every existing number in this repo counts; a bond
#: at 0.3 Å did make it, into a structure that cannot exist. Collapsing the two would
#: silently redefine every "bonds formed" percentage already published from this table, so
#: they stay separate and a caller decides which it wants.
GEOMETRY_KINDS = ("ok", "collapsed", "stretched")

#: What ``coverage`` can say -- how the *config* accounted for this bond, before any
#: question of whether the model then built it.
COVERAGE_KINDS = ("declared", "implicit", "unapplied", "uncovered",
                  "format_limit", "builder_skipped")

_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

#: Atoms whose presence is a modelling convention rather than a piece of the peptide, so a
#: census difference confined to them is noted and not counted. OXT is the C-terminal
#: second carboxyl oxygen: depositions carry it on a free terminus, predictions vary.
EXCUSED_ATOMS = {"OXT"}

#: The two oxygens a CCD component puts on its carboxyl carbon. Which one survives a peptide
#: bond is a bookkeeping choice, not chemistry -- 8W6Z's BB8 comes back from Protenix with
#: the carbonyl oxygen named OXT at 1.18 A from C, where the deposition named the same atom
#: O. A residue that is short one of these and long the other has not lost an atom.
CARBOXYL_OXYGENS = {"O", "OXT"}

_HYDROGEN = {"H", "D"}




def bond_key(res1, atom1: str, res2, atom2: str) -> frozenset:
    """A bond's identity: the unordered pair of (residue, atom) endpoints.

    Keying on residues alone would let a second, undeclared bond between the same two
    residues be absorbed by the first -- five chains in the current benchmark carry exactly
    that, a ligand stapled to one residue pair at two different atoms.
    """
    return frozenset(((res1, atom1), (res2, atom2)))


# --------------------------------------------------------------------------- #
# Reading a predicted structure, on terms all four models share               #
# --------------------------------------------------------------------------- #

_PRED_COLS = ["label_comp_id", "label_asym_id", "label_seq_id", "label_atom_id",
              "label_alt_id", "type_symbol", "auth_seq_id",
              "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]


@dataclass
class PredResidue:
    comp_id: str
    number: int
    #: atom name -> xyz, heavy atoms only
    atoms: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Prediction:
    """Model 1 of a predicted structure, as chains of numbered residues.

    Every model writes a residue number, but not in the same column: a ligand entity gets a
    real ``label_seq_id`` from Protenix and a ``.`` from AF3 and Boltz2, which put the 1 in
    ``auth_seq_id`` instead. Reading whichever is numeric is what lets one census serve all
    four.
    """

    #: chain id -> residue number -> PredResidue, in file order
    chains: "OrderedDict[str, OrderedDict[int, PredResidue]]"

    def chain_order(self) -> list[str]:
        return list(self.chains)


def read_prediction(path: Path) -> Prediction:
    """Heavy atoms of model 1, first altloc, keyed by chain and residue number."""
    block = gemmi.cif.read(str(path)).sole_block()
    table = block.find("_atom_site.", _PRED_COLS)
    if not table:
        raise ValueError(f"{path}: no usable _atom_site loop")
    chains: OrderedDict = OrderedDict()
    for row in table:
        if row[10] not in ("1", ".", "?"):
            continue                                        # first model only
        if row[4] not in (".", "?", "", "A"):
            continue                                        # first altloc only
        if row[5].strip().upper() in _HYDROGEN:
            continue
        number = _residue_number(row[2], row[6])
        if number is None:
            continue
        res = chains.setdefault(row[1], OrderedDict()).setdefault(
            number, PredResidue(comp_id=row[0], number=number))
        res.atoms.setdefault(
            row[3], np.array([float(row[7]), float(row[8]), float(row[9])]))
    return Prediction(chains=chains)


def _residue_number(label_seq_id: str, auth_seq_id: str) -> int | None:
    for value in (label_seq_id, auth_seq_id):
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def align_residues(reference: list, predicted: list) -> list[tuple[int | None, int | None]]:
    """Needleman-Wunsch over residue names: ``[(reference index, predicted index)]``.

    The configs in this benchmark were not all written by the same generation of the
    builders -- some cut the ligand positions out of the peptide chain and renumber, some
    keep them as ``UNK`` placeholders, some carry unmodelled termini the deposition does
    not have. Replaying any one builder's arithmetic would silently mis-seat the peptide
    for configs written by another, and every atom would then be reported wrong.

    Aligning on the residue names both sides actually carry is generation-independent, and
    where it has to open a gap that gap *is* the finding: a residue one side has and the
    other does not.
    """
    n, m = len(reference), len(predicted)
    GAP = -2

    def score(a: str, b: str) -> int:
        if a == b:
            return 2
        if b in ("UNK", "X") or a in ("UNK", "X"):
            return 1                    # a placeholder matches whatever it stands in for
        return -1

    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        table[i][0] = i * GAP
    for j in range(1, m + 1):
        table[0][j] = j * GAP
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = max(table[i - 1][j - 1] + score(reference[i - 1], predicted[j - 1]),
                              table[i - 1][j] + GAP, table[i][j - 1] + GAP)
    out, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and table[i][j] == table[i - 1][j - 1] + score(reference[i - 1],
                                                                         predicted[j - 1]):
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and table[i][j] == table[i - 1][j] + GAP:
            out.append((i - 1, None))
            i -= 1
        else:
            out.append((None, j - 1))
            j -= 1
    return out[::-1]


# --------------------------------------------------------------------------- #
# Model adapters                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class Layout:
    """Where one config put the peptide, in terms of the *reference* residues.

    ``where`` is the whole answer to question 1: a reference residue that reaches no entity
    is absent from it. It is also what question 2 needs, since every atom lookup in the
    prediction goes through it.
    """

    #: reference residue key -> (chain id in the prediction, residue number)
    where: dict = field(default_factory=dict)
    #: chain ids of the prediction that hold the peptide, in config order
    peptide_chains: list[str] = field(default_factory=list)
    #: the subset of those that are polymer entities rather than ligand entities
    polymer_chains: list[str] = field(default_factory=list)
    #: peptide chain id -> how many residues the config declared in it
    declared_lengths: dict = field(default_factory=dict)
    #: chain ids of the prediction that hold the receptor
    target_chains: list[str] = field(default_factory=list)
    #: bonds the config asked the model to make, as ``bond_key`` values
    declared: set = field(default_factory=set)
    #: bonds the config declared that name nothing in the reference
    unmatched_declarations: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def reverse(self) -> dict:
        return {loc: key for key, loc in self.where.items()}


class Adapter:
    """What one co-folding model's inputs and outputs look like.

    Subclasses answer only what differs between models. The audit itself is shared, which
    is the point: a model must not look better because its own adapter was more forgiving.
    """

    MODEL = ""
    #: config variants this model writes for one peptide chain, "" when there is only one
    ENCODINGS = ("",)
    #: what this model's config file for one peptide chain is called, after the stem
    CONFIG_SUFFIX = ""

    @classmethod
    def config_path(cls, configs: Path, pdb: str, chain: str, encoding: str) -> Path:
        """``<configs>/<PDB>_<chainID><CONFIG_SUFFIX>``.

        One flat directory per model, one file per peptide chain. The as-run trees nest
        differently for every model, and one of AF3's nesting levels holds only half its
        configs while another mixes in 126 duplicate peptide chains -- so they were
        flattened into ``models_cofold_inputs/<model>/`` with the originals kept intact
        under ``models_cofold_inputs/raw_configs/``.
        """
        return configs / f"{pdb}_{chain}{cls.CONFIG_SUFFIX}"

    @classmethod
    def prediction_cif(cls, predictions: Path, pdb: str, chain: str,
                       encoding: str) -> Path | None:
        raise NotImplementedError

    @classmethod
    def read_layout(cls, config: Path, res, layout, chain: str,
                    pred: Prediction | None) -> Layout:
        raise NotImplementedError

    @classmethod
    def undeclarable(cls, place: Layout, key1, key2) -> tuple[str, str] | None:
        """``(kind, reason)`` for a bond this config was never going to carry, or ``None``.

        ``kind`` is ``"format"`` when the model's input format has no way to express the
        bond, and ``"builder"`` when the format accepts it and the builder chooses not to
        emit it. Three buckets rather than two, because the three have different owners: a
        format ceiling is a fact about the model, a builder choice is a decision someone can
        revisit, and an uncovered bond is a bug. Collapsing them lets a real omission hide
        behind a limitation nobody can do anything about.

        Judged from where the two residues ended up, never by replaying the builder's own
        skip conditions, so a builder that skips more than it claims is still caught.
        """
        return None

    # -- helpers shared by the adapters ------------------------------------ #

    @staticmethod
    def _polymer_by_position(res) -> "OrderedDict[int, object]":
        return OrderedDict(
            (r.label_seq_id, r)
            for r in sorted((r for r in res.residues
                             if r.is_polymer and r.label_seq_id is not None),
                            key=lambda r: r.label_seq_id))

    @classmethod
    def _seat_declared(cls, out: "Layout", res, layout, peptide_ids: list,
                       lig_ids: list, lig_codes: list) -> None:
        """Seat the peptide on the entities the config actually declares.

        The builders write a peptide as one polymer entity per layout segment, in order,
        followed by the receptors, followed by one ligand entity per residue that cannot be
        chained -- so position *i* of segment *k* is residue *i* of the config's *k*-th
        peptide entity, and no alignment is needed to find it. Reading it back this way is
        still a check and not a restatement: a config with the wrong number of segments, a
        segment of the wrong length, or its ligands in the wrong order all fail here.
        """
        by_pos = {r.label_seq_id: r for r in res.residues
                  if r.is_polymer and r.label_seq_id is not None}
        if len(peptide_ids) != len(layout.segments):
            out.notes.append(f"config declares {len(peptide_ids)} peptide chain(s) for a "
                             f"layout of {len(layout.segments)} segment(s)")
        for seg, cid in zip(layout.segments, peptide_ids):
            for i, pos in enumerate(seg.positions, 1):
                out.where[by_pos[pos].key] = (cid, i)
        for lig, cid in zip(layout.ligands, lig_ids):
            out.where[lig.key] = (cid, 1)
        got = [c for c in lig_codes]
        want = [lig.comp_id for lig in layout.ligands]
        if got != want:
            out.notes.append(f"config ligand entities {got} do not match the layout's "
                             f"{want}")

    @classmethod
    def _seat_polymer(cls, out: "Layout", res, peptide_id: str,
                      pred: "Prediction | None", skip: set = frozenset()) -> None:
        """Seat the deposition's polymer residues on the prediction's peptide chain.

        ``skip`` names residues the config carried as a ligand entity instead, which the
        caller seats separately. Without a prediction there is nothing to align against, so
        the residues fall back to 1..n and the row says the seating is unverified -- the
        fallback is right for a config whose chain starts at the first modelled residue and
        wrong for one that does not, and saying which is the point.
        """
        polymer = [r for r in cls._polymer_by_position(res).values() if r.key not in skip]
        got = pred.chains.get(peptide_id) if pred is not None else None
        if not got:
            for rank, r in enumerate(polymer, 1):
                out.where[r.key] = (peptide_id, rank)
            if pred is not None:
                out.notes.append(f"prediction has no chain {peptide_id} to seat the "
                                 f"peptide on")
            return
        numbers = sorted(got)
        pairs = align_residues([r.comp_id for r in polymer],
                               [got[n].comp_id for n in numbers])
        seated = 0
        for i, j in pairs:
            if i is not None and j is not None:
                out.where[polymer[i].key] = (peptide_id, numbers[j])
                seated += 1
        if seated < len(polymer):
            out.notes.append(f"{len(polymer) - seated} of {len(polymer)} polymer "
                             f"residue(s) have no counterpart in the predicted chain")
        # A clean config seats residue k of the deposition at position k of the chain.
        # Anything else means the config renumbered, and every position a bond names is
        # then shifted by the same amount.
        if [numbers[j] for i, j in pairs if i is not None and j is not None] != \
                list(range(1, seated + 1)):
            out.notes.append("the predicted chain does not run 1..n over the deposition's "
                             "residues; the config renumbered the peptide")

    @staticmethod
    def _match_ligand_chains(layout, codes: list[str], ids: list[str],
                             notes: list) -> dict:
        """``layout ligand key -> chain id``, pairing on CCD code in declaration order.

        The builders derive their ligand list from the manifest and this audit derives its
        own from ``plan_chain``; pairing on the code rather than on position is what makes
        a disagreement between the two visible instead of silently off by one.
        """
        pool: dict[str, list[str]] = {}
        for code, cid in zip(codes, ids):
            pool.setdefault(code, []).append(cid)
        out = {}
        for lig in layout.ligands:
            got = pool.get(lig.comp_id)
            if got:
                out[lig.key] = got.pop(0)
            else:
                notes.append(f"no ligand entity in the config for {lig.comp_id}")
        left = sorted(c for codes_ in pool.values() for c in codes_)
        if left:
            notes.append(f"{len(left)} ligand entity(ies) in the config match no residue "
                         f"the layout pulled out: {', '.join(left)}")
        return out


def first_cif(root: Path, *patterns: str) -> Path | None:
    """First mmCIF under ``root`` matching any pattern, in sorted order.

    Which sample or seed is immaterial here -- fidelity asks whether the molecule came back,
    not how well it scored -- so the cheapest deterministic pick is the right one.
    """
    for pattern in patterns:
        found = sorted(root.glob(pattern))
        if found:
            return found[0]
    return None


# -- Protenix --------------------------------------------------------------- #

class ProtenixAdapter(Adapter):
    MODEL = "Protenix"
    #: Only the `seq` encoding. The `smiles` variant hands Protenix the whole peptide as a
    #: single SMILES ligand, so it has no per-residue entities to seat and no declared
    #: bonds -- the string carries the chemistry outright. Auditing it means comparing atom
    #: indices through `plot_ligand_rmsd.peptide_smiles_match`, not residues, which is a
    #: different check than the one this script performs; refused rather than approximated.
    ENCODINGS = ("seq",)

    CONFIG_SUFFIX = "_seq_Protenix.json"

    @classmethod
    def config_path(cls, configs, pdb, chain, encoding):
        if encoding != "seq":
            raise ValueError(
                f"Protenix encoding {encoding!r} is not audited by this script: the smiles "
                f"encoding carries the peptide as one SMILES ligand with no per-residue "
                f"entities, so it needs an atom-index comparison rather than a residue one")
        return configs / f"{pdb}_{chain}{cls.CONFIG_SUFFIX}"

    @classmethod
    def prediction_cif(cls, predictions, pdb, chain, encoding):
        root = predictions / f"{pdb}_{chain}_{encoding}_Protenix"
        return first_cif(root, "seed_*/predictions/*_sample_*.cif") if root.is_dir() \
            else None

    @classmethod
    def read_layout(cls, config, res, layout, chain, pred=None):
        cfg = json.loads(config.read_text())[0]
        out = Layout()
        proteins = [s["proteinChain"] for s in cfg["sequences"] if "proteinChain" in s]
        n_seg = len(layout.segments)

        # The receptor count comes from the config being audited, never from the manifest.
        # `_assign_entities` numbers the peptide's ligand entities *after* the receptor, so
        # a manifest that has since been regenerated with a different target selection
        # shifts every ligand entity and turns correctly declared bonds into phantom gaps.
        n_targets = max(len(proteins) - n_seg, 0)
        if len(proteins) < n_seg:
            out.notes.append(f"config has {len(proteins)} protein chain(s) for a layout of "
                             f"{n_seg} segment(s)")
            return out

        seg_ids = list(PEPTIDE_SEGMENT_IDS[:n_seg])
        rest = [c for c in ALL_CHAIN_IDS if c not in seg_ids]
        out.target_chains = rest[:n_targets]
        lig_ids = rest[n_targets:][:len(layout.ligands)]
        out.peptide_chains = seg_ids + lig_ids
        out.polymer_chains = seg_ids

        by_pos = cls._polymer_by_position(res)
        #: (entity number, position) -> reference residue key, for reading the bond list
        back = {}
        for entity, (seg, cid) in enumerate(zip(layout.segments, seg_ids), 1):
            for i, pos in enumerate(seg.positions, 1):
                out.where[by_pos[pos].key] = (cid, i)
                back[(entity, i)] = by_pos[pos].key
        out.declared_lengths = {cid: len(c["sequence"])
                                for cid, c in zip(seg_ids, proteins[:n_seg])}
        out.declared_lengths.update({cid: 1 for cid in lig_ids})
        for j, (lig, cid) in enumerate(zip(layout.ligands, lig_ids)):
            entity = n_seg + n_targets + j + 1
            out.where[lig.key] = (cid, 1)
            back[(entity, 1)] = lig.key

        for b in cfg.get("covalent_bonds", []):
            k1 = back.get((int(b["entity1"]), int(b["position1"])))
            k2 = back.get((int(b["entity2"]), int(b["position2"])))
            if k1 is None or k2 is None:
                out.unmatched_declarations.append(
                    f"entity{b['entity1']}:{b['position1']}.{b['atom1']}-"
                    f"entity{b['entity2']}:{b['position2']}.{b['atom2']}")
                continue
            out.declared.add(bond_key(k1, b["atom1"], k2, b["atom2"]))
        return out


def _both_polymer(place, key1, key2) -> bool:
    polymer = set(place.polymer_chains)
    ends = [place.where.get(key1), place.where.get(key2)]
    return all(loc is not None and loc[0] in polymer for loc in ends)


# -- AF3 --------------------------------------------------------------------- #

class AF3Adapter(Adapter):
    MODEL = "AF3"

    CONFIG_SUFFIX = "_AF3.json"

    @classmethod
    def undeclarable(cls, place, key1, key2):
        # AF3's own input documentation: "Defining covalent bonds between or within polymer
        # entities is not currently supported." `bondedAtomPairs` exists for covalent
        # ligands and multi-CCD ligands, and a head-to-tail closure or a disulfide is
        # neither. This one really is a ceiling.
        if _both_polymer(place, key1, key2):
            return "format", "AF3 does not support a bond within or between polymers"
        return None

    @classmethod
    def prediction_cif(cls, predictions, pdb, chain, encoding):
        return first_cif(predictions, f"cifs/{pdb}_{chain}_model.cif",
                         f"{pdb}_{chain}*/**/*.cif", f"{pdb}_{chain}*.cif")

    @classmethod
    def read_layout(cls, config, res, layout, chain, pred=None):
        cfg = json.loads(config.read_text())
        out = Layout()
        proteins = [e["protein"] for e in cfg["sequences"] if "protein" in e]
        ligands = [e["ligand"] for e in cfg["sequences"] if "ligand" in e]
        if not proteins:
            out.notes.append("config declares no protein chain")
            return out

        n_seg = len(layout.segments)
        peptide_ids = [p["id"] for p in proteins[:n_seg]]
        out.target_chains = [p["id"] for p in proteins[n_seg:]]
        lig_ids = [lig["id"] for lig in ligands]
        out.peptide_chains = peptide_ids + lig_ids
        out.polymer_chains = peptide_ids
        out.declared_lengths = {p["id"]: len(p.get("sequence") or "")
                                for p in proteins[:n_seg]}
        out.declared_lengths.update({cid: 1 for cid in lig_ids})

        cls._seat_declared(out, res, layout, peptide_ids, lig_ids,
                           [(lig.get("ccdCodes") or [""])[0] for lig in ligands])
        for seg, p in zip(layout.segments, proteins):
            cls._check_modifications(p, res, out.where, p["id"], out.notes)

        rev = out.reverse()
        for pair in cfg.get("bondedAtomPairs") or []:
            ends, ok = [], True
            for cid, num, atom in pair:
                key = rev.get((cid, int(num)))
                if key is None:
                    ok = False
                    break
                ends.append((key, atom))
            if ok and len(ends) == 2:
                out.declared.add(bond_key(ends[0][0], ends[0][1],
                                          ends[1][0], ends[1][1]))
            else:
                out.unmatched_declarations.append(
                    "-".join(f"{c}:{n}.{a}" for c, n, a in pair))
        return out

    @staticmethod
    def _check_modifications(protein, res, where, peptide_id, notes) -> None:
        """Every ``ptmPosition`` has to name the residue the deposition has there."""
        at = {loc[1]: key for key, loc in where.items() if loc[0] == peptide_id}
        comp = {r.key: r.comp_id for r in res.residues}
        wrong = []
        for m in protein.get("modifications") or []:
            pos, want = m.get("ptmPosition"), m.get("ptmType")
            got = comp.get(at.get(pos))
            if got != want:
                wrong.append(f"{want}@{pos} (deposition has {got or 'no residue'})")
        if wrong:
            notes.append(f"{len(wrong)} inline modification(s) name the wrong position: "
                         + "; ".join(wrong))


# -- HighFold3 --------------------------------------------------------------- #

class HighFold3Adapter(AF3Adapter):
    """HighFold3: AlphaFold3's input format and output tree, run from its own fork.

    Everything the audit needs is inherited, and that is a finding rather than a shortcut.
    The configs are AF3-dialect JSON -- ``"dialect": "alphafold3"``, the same
    ``sequences``, the same ``bondedAtomPairs``, the same inline ``modifications`` -- and
    they differ from this benchmark's AF3 set in exactly two ways, neither of which
    ``read_layout`` reads: ``userCCD`` is carried inline where AF3 carries ``userCCDPath``,
    and the MSAs arrive as ``unpairedMsaPath``/``pairedMsaPath`` rather than inline. So the
    seating, the modification check and the bond parsing apply verbatim.

    **The polymer-polymer ceiling is inherited, and that is an assumption worth naming.**
    HighFold3 is an AF3 fork whose reason to exist is cyclic peptides, and its
    ``run_alphafold.py`` takes a ``--head_to_tail`` flag AF3 has no equivalent of -- so a
    head-to-tail closure may well be expressible here even though AF3's documentation rules
    it out. Three things say to keep AF3's verdict for now: the flag is a model switch and
    not a ``bondedAtomPairs`` capability, every job in this benchmark ran with
    ``--head_to_tail=False``, and not one config in the set declares a bond between two
    polymer entities. If the fork's input documentation contradicts that, the whole finding
    moves from "the format cannot express this" to "the builder chose not to emit it" --
    which is a different owner -- so it is called out here rather than buried in the
    inheritance.
    """

    MODEL = "HighFold3"

    CONFIG_SUFFIX = "_HighFold3.json"

    @classmethod
    def prediction_cif(cls, predictions, pdb, chain, encoding):
        """``<stem>/<name lowercased>/<name>_model.cif``, the ranked model.

        ``run_alphafold.py --output_dir=<stem>`` writes one directory per job holding the
        ranked ``*_model.cif`` beside one ``seed-*_sample-*/model.cif`` per sample. The
        ranked file is what a single-structure audit should read, so it is matched first
        rather than left to sort order to stumble onto.

        The stem is anchored with no trailing wildcard, unlike AF3's patterns: a bare
        ``{stem}*`` would also match a longer chain id in the same entry, and this tree has
        one directory per chain with nothing to disambiguate them by.
        """
        stem = f"{pdb}_{chain}"
        return first_cif(predictions,
                         f"{stem}/*/*_model.cif",
                         f"{stem}/*/seed-*_sample-*/model.cif",
                         f"{stem}/**/*.cif")


# -- Boltz2 ------------------------------------------------------------------ #

class Boltz2Adapter(Adapter):
    MODEL = "Boltz2"

    CONFIG_SUFFIX = "_BOLTZ2.yaml"

    #: Boltz2's CLI writes one directory per job, named after the *output* prefix it chose
    #: and not after the job: ``boltz_results_<stem>/predictions/<stem>/<stem>_model_0.cif``.
    #:
    #: One pattern, not five. The other four were fallbacks for two hand-collected trees
    #: that do not exist in this repository, and a loose ``{stem}*/**/*.cif`` among them
    #: would match a *neighbouring* chain's directory -- 9IFM has chain ids differing only
    #: in case, so ``9IFM_F*`` also matches ``9IFM_f``'s output and the audit would compare
    #: the wrong prediction without saying so. A single spelled-out pattern that misses is
    #: recoverable; a loose one that matches the wrong file is not.
    CIF_PATTERN = "boltz_results_{stem}_BOLTZ2/predictions/**/*.cif"

    @classmethod
    def prediction_cif(cls, predictions, pdb, chain, encoding):
        stem = f"{pdb}_{chain}"
        found = first_cif(predictions, cls.CIF_PATTERN.format(stem=stem))
        if found is None and predictions.is_dir() and any(predictions.iterdir()):
            # A populated tree with nothing matching is "looked in the wrong place", which
            # reads identically to "the model returned nothing" unless it is said out loud.
            log(f"  [{stem}] no Boltz2 prediction under "
                f"{predictions}/{cls.CIF_PATTERN.format(stem=stem)}")
        return found

    @classmethod
    def read_layout(cls, config, res, layout, chain, pred=None):
        cfg = yaml.safe_load(config.read_text()) or {}
        out = Layout()
        proteins = [e["protein"] for e in cfg.get("sequences", []) if "protein" in e]
        ligands = [e["ligand"] for e in cfg.get("sequences", []) if "ligand" in e]
        if not proteins:
            out.notes.append("config declares no protein chain")
            return out

        n_seg = len(layout.segments)
        peptide_ids = [p["id"] for p in proteins[:n_seg]]
        out.target_chains = [p["id"] for p in proteins[n_seg:]]
        lig_ids = [lig["id"] for lig in ligands]
        out.peptide_chains = peptide_ids + lig_ids
        out.polymer_chains = peptide_ids
        out.declared_lengths = {p["id"]: len(p.get("sequence") or "")
                                for p in proteins[:n_seg]}
        out.declared_lengths.update({cid: 1 for cid in lig_ids})

        cls._seat_declared(out, res, layout, peptide_ids, lig_ids,
                           [lig.get("ccd", "") for lig in ligands])
        for p in proteins[:n_seg]:
            AF3Adapter._check_modifications(
                {"modifications": [{"ptmPosition": m.get("position"),
                                    "ptmType": m.get("ccd")}
                                   for m in p.get("modifications") or []]},
                res, out.where, p["id"], out.notes)

        # `cyclic: true` closes the chain N-to-C without a constraint, so the head-to-tail
        # backbone bond is declared by that flag rather than by an entry in `constraints`.
        cyclic_ids = {p["id"] for p in proteins[:n_seg] if p.get("cyclic")}
        for cid in cyclic_ids:
            seated = sorted(n for c, n in out.where.values() if c == cid)
            if len(seated) > 1:
                rev0 = out.reverse()
                out.declared.add(bond_key(rev0[(cid, seated[-1])], "C",
                                          rev0[(cid, seated[0])], "N"))

        rev = out.reverse()
        for item in cfg.get("constraints") or []:
            bond = item.get("bond") or {}
            pair = [bond.get("atom1"), bond.get("atom2")]
            ends, ok = [], all(isinstance(x, list) and len(x) == 3 for x in pair)
            if ok:
                for cid, num, atom in pair:
                    key = rev.get((cid, int(num)))
                    if key is None:
                        ok = False
                        break
                    ends.append((key, atom))
            if ok and len(ends) == 2:
                out.declared.add(bond_key(ends[0][0], ends[0][1],
                                          ends[1][0], ends[1][1]))
            else:
                out.unmatched_declarations.append(
                    "-".join(f"{x[0]}:{x[1]}.{x[2]}" for x in pair if x))
        return out


#: The four models this benchmark reports. AF2 had an adapter here and is out of scope:
#: it was run on 13 chains of what was then a 301-chain set, too few to read as a
#: distribution beside
#: four models covering all of them, and its FASTA input can express no bond at all.
ADAPTERS = {a.MODEL: a for a in (ProtenixAdapter, AF3Adapter, HighFold3Adapter,
                                 Boltz2Adapter)}


# --------------------------------------------------------------------------- #
# Question 1: is the config faithful to the deposition?                       #
# --------------------------------------------------------------------------- #

def implicit_bonds(place: Layout) -> set:
    """Bonds the model makes itself: consecutive residue numbers in one peptide chain.

    Every model in this comparison chains a polymer entity's neighbours by their backbone
    without being asked, so this is one rule rather than four. What differs is which
    residues ended up next to each other, and that is exactly what makes a chain the config
    stitched across a pulled-out position show up as an invented bond below.
    """
    by_chain: dict[str, dict[int, object]] = {}
    for key, (cid, num) in place.where.items():
        by_chain.setdefault(cid, {})[num] = key
    out = set()
    for cid in place.peptide_chains:
        numbers = sorted(by_chain.get(cid, {}))
        for a, b in zip(numbers, numbers[1:]):
            if b == a + 1:
                out.add(frozenset((by_chain[cid][a], by_chain[cid][b])))
    return out


def check_config(row: dict, res, layout, place: Layout, adapter, smi_path: Path | None,
                 ccd: CCDLibrary) -> tuple[set, set]:
    """Fill the config-fidelity columns; return what questions 2 and the bond table need."""
    notes = list(place.notes)
    where = place.where

    # A residue absent from the config is only a defect when nothing explains it.
    dropped, unexplained = [], []
    for r in res.residues:
        if r.key in where:
            continue
        pos = r.label_seq_id if r.label_seq_id is not None else r.auth_seq_id
        why = layout.residue_notes.get(f"{r.comp_id}@{pos}")
        (dropped if why else unexplained).append(f"{r.label} ({why})" if why else r.label)
    # The other direction: positions the config declared that no deposited residue fills.
    # An unresolved terminus that survives in the SEQRES lands here, and the model will
    # fold it, so the peptide it returns is longer than the one being measured.
    seated = Counter(cid for cid, _n in where.values())
    over = {cid: n - seated.get(cid, 0)
            for cid, n in place.declared_lengths.items() if n > seated.get(cid, 0)}
    row.update(n_residues=len({r.key for r in res.residues}),
               n_residues_expressed=len(where),
               residues_dropped_by_design="; ".join(dropped),
               residues_unexplained="; ".join(unexplained),
               n_residues_over_declared=sum(over.values()),
               residues_over_declared="; ".join(f"{c}:{n}" for c, n in sorted(over.items())))
    if over:
        notes.append(f"{sum(over.values())} declared position(s) the deposition does not "
                     f"model")
    if dropped:
        notes.append(f"dropped by design: {'; '.join(dropped)}")
    if unexplained:
        notes.append(f"{len(unexplained)} residue(s) reach no entity with no reason given")

    ncaa = sorted({r.comp_id for r in res.residues
                   if _THREE_TO_ONE.get(r.comp_id) is None})
    no_ccd = sorted({c for c in ncaa if ccd.component(c) is None})
    row.update(n_ncaa=len(ncaa), ncaa=";".join(ncaa),
               ncaa_missing_from_ccd=";".join(no_ccd))
    if no_ccd:
        notes.append(f"CCD has no entry for {','.join(no_ccd)}")

    unapplied = {bond_key(b.res1, b.atom1, b.res2, b.atom2)
                 for b, _ in res.assembly.unresolved_bonds}
    implicit_pairs = implicit_bonds(place)
    labels = {r.key: r.label for r in res.residues}

    def name(key, atom):
        return f"{labels.get(key, '?')}.{atom}"

    # One mmCIF can list the same bond twice -- once as a `covale` and once from geometry --
    # and counting it twice would inflate both the total and whichever bucket it lands in.
    seen, uncovered, buckets = set(), [], Counter()
    undeclarable = {"format": [], "builder": []}
    matched_implicit = set()
    #: bond -> (coverage kind, the deposition's own names for its two ends). Handed to
    #: `check_entry` so the per-bond table can say how the config accounted for each bond
    #: next to whether the model then built it -- the two halves are decided in different
    #: functions and neither alone is a diagnosis.
    coverage: dict = {}
    for b in res.inter_bonds:
        bond = bond_key(b.res1, b.atom1, b.res2, b.atom2)
        if bond in seen:
            continue
        seen.add(bond)
        pair = frozenset((b.res1, b.res2))
        ends = ((labels.get(b.res1, "?"), b.atom1), (labels.get(b.res2, "?"), b.atom2))
        if bond in unapplied:
            buckets["unapplied"] += 1
            coverage[bond] = ("unapplied", ends)
        elif bond in place.declared:
            buckets["declared"] += 1
            coverage[bond] = ("declared", ends)
        elif pair in implicit_pairs:
            buckets["implicit"] += 1
            matched_implicit.add(pair)
            coverage[bond] = ("implicit", ends)
        else:
            verdict = adapter.undeclarable(place, b.res1, b.res2)
            text = f"{name(b.res1, b.atom1)}-{name(b.res2, b.atom2)}"
            if verdict is None:
                uncovered.append(text)
                coverage[bond] = ("uncovered", ends)
            else:
                kind, why = verdict
                undeclarable[kind].append(f"{text} [{why}]")
                coverage[bond] = ("format_limit" if kind == "format"
                                  else "builder_skipped", ends)

    # Bonds running the other way: the model will chain these two residues because the
    # config made them neighbours, but the deposition has no bond there. Pulling a residue
    # out into a ligand entity and leaving the rest of the chain contiguous does this.
    invented = []
    for pair in implicit_pairs - matched_implicit:
        a, b = sorted(pair, key=lambda k: where.get(k, ("", 0)))
        invented.append(f"{labels.get(a, '?')}-{labels.get(b, '?')}")

    row.update(n_bonds_mmcif=len(seen), n_bonds_declared=buckets["declared"],
               n_bonds_implicit=buckets["implicit"], n_bonds_unapplied=buckets["unapplied"],
               n_bonds_uncovered=len(uncovered), bonds_uncovered=";".join(uncovered),
               n_bonds_format_limit=len(undeclarable["format"]),
               bonds_format_limit=";".join(undeclarable["format"]),
               n_bonds_builder_skipped=len(undeclarable["builder"]),
               bonds_builder_skipped=";".join(undeclarable["builder"]),
               n_bonds_invented=len(invented), bonds_invented=";".join(sorted(invented)))
    if uncovered:
        notes.append(f"{len(uncovered)} bond(s) neither declared nor implicit")
    if undeclarable["format"]:
        notes.append(f"{len(undeclarable['format'])} bond(s) the {adapter.MODEL} format "
                     f"cannot express")
    if undeclarable["builder"]:
        notes.append(f"{len(undeclarable['builder'])} bond(s) the builder skipped that "
                     f"{adapter.MODEL} would have accepted")
    if invented:
        notes.append(f"{len(invented)} backbone bond(s) the deposition does not have")
    if place.unmatched_declarations:
        notes.append(f"{len(place.unmatched_declarations)} declared bond(s) name no "
                     f"reference residue: {'; '.join(place.unmatched_declarations)}")

    # A covalent bond from the peptide to a *different* chain lives in
    # `cross_chain_bonds`, not `inter_bonds`, so the audit above cannot see it -- and no
    # builder iterates it, so none of them declares it either. The peptide's own chemistry
    # is complete; its tether to the receptor is not.
    row["n_bonds_to_other_chains"] = len(res.cross_chain_bonds)
    row["bonds_to_other_chains"] = "; ".join(res.cross_chain_bonds)

    mol = res.assembly.mol
    row["n_atoms_mol"] = mol.GetNumAtoms() if mol is not None else None
    if smi_path is None:
        row["smiles_status"] = "n/a"
    elif not smi_path.exists():
        row["smiles_status"] = "not written"
    else:
        got = smiles_atom_order(
            mol, read_protenix_config(smi_path, 0).peptide_smiles or "") \
            if mol is not None else None
        row["smiles_status"] = "ok" if got else "does not round-trip"
        if got:
            row["n_atoms_smiles"] = len(got[0])
        else:
            notes.append("smiles config does not round-trip to the molecule")

    # A format ceiling does not count against the config -- nobody can write around it.
    # A builder skip does: the format would have taken the bond.
    row["config_faithful"] = (not unexplained and not uncovered and not no_ccd
                              and not invented and not place.unmatched_declarations
                              and not undeclarable["builder"])
    row["config_notes"] = "; ".join(notes)
    return place.declared, implicit_pairs, coverage


# --------------------------------------------------------------------------- #
# Question 1.5: did the prediction come back with the right atoms?            #
# --------------------------------------------------------------------------- #

def check_census(row: dict, res, place: Layout, pred: Prediction) -> None:
    """Count the peptide's heavy atoms on both sides and say where they differ.

    Deliberately blunt. No bond has to be right and no atom has to be in the right place;
    the question is only whether the model was handed a molecule and gave the same one
    back. A model that cannot express a bond still has to pass this.
    """
    heavy = {}
    deposited = 0
    for r in res.residues:
        names = {a.atom_id for a in r.atoms.values()
                 if (a.element or "").strip().upper() not in _HYDROGEN}
        deposited += len(names)
        if r.key in place.where:
            heavy[r.key] = (r.comp_id, names)
    row["n_atoms_deposited"] = deposited
    row["n_atoms_expected"] = sum(len(n) for _c, n in heavy.values())

    labels = {r.key: r.label for r in res.residues}
    missing, over_declared, unmodelled = [], [], []
    excused, wrong_comp = Counter(), []
    claimed: set[tuple[str, int]] = set()

    for key, (comp, names) in heavy.items():
        cid, num = place.where[key]
        got = pred.chains.get(cid, {}).get(num)
        if got is None:
            missing.extend(f"{labels.get(key, '?')}.{a}" for a in sorted(names))
            continue
        claimed.add((cid, num))
        if got.comp_id != comp:
            wrong_comp.append(f"{labels.get(key, '?')} -> {got.comp_id}")
        gone, spare = names - set(got.atoms), set(got.atoms) - names
        # Cancel an O-for-OXT relabelling before either side is counted.
        for _ in range(min(len(gone & CARBOXYL_OXYGENS), len(spare & CARBOXYL_OXYGENS))):
            a, b = sorted(gone & CARBOXYL_OXYGENS)[0], sorted(spare & CARBOXYL_OXYGENS)[0]
            gone.discard(a)
            spare.discard(b)
            excused.update([f"{a}->{b}"])
        for a in sorted(gone):
            (excused.update([a]) if a in EXCUSED_ATOMS
             else missing.append(f"{labels.get(key, '?')}.{a}"))
        # An atom the prediction has and the reference residue does not is the deposition
        # being short, not the model being wrong: a disordered side-chain tip the crystal
        # never resolved, which the model builds because the CCD component has it. Almost
        # every difference in this direction is one of those, so counting it as a model
        # failure would bury the handful that are not.
        for a in sorted(spare):
            (excused.update([a]) if a in EXCUSED_ATOMS
             else unmodelled.append(f"{labels.get(key, '?')}.{a}"))

    # A residue the prediction has that no reference residue claims is the *config* asking
    # for more peptide than the deposition models -- an unresolved terminus that is in the
    # SEQRES, or a placeholder emitted twice. A model cannot add a residue to an entity it
    # was handed, so charging this to the prediction would be charging it for the input.
    # What a model can get wrong is returning a chain of a different length than declared,
    # and that is checked separately below.
    predicted, as_declared = 0, True
    for cid in place.peptide_chains:
        residues = pred.chains.get(cid, {})
        for num, got in residues.items():
            predicted += len(got.atoms)
            if (cid, num) not in claimed:
                over_declared.append(f"{cid}:{num} {got.comp_id}")
        want = place.declared_lengths.get(cid)
        if want is not None and len(residues) != want:
            as_declared = False
    row["n_atoms_predicted"] = predicted

    # A position where the prediction holds a different component than the deposition:
    # the config named the wrong residue there, so the model built the wrong chemistry at
    # a position that still lines up. Counted apart from a dropped atom because the fix is
    # in the builder's sequence handling, not in the model.
    row.update(n_residues_substituted=len(wrong_comp),
               residues_substituted="; ".join(wrong_comp[:20]))
    row.update(n_atoms_missing=len(missing), atoms_missing="; ".join(missing[:40]),
               n_atoms_over_declared=len(over_declared),
               n_atoms_unmodelled=len(unmodelled),
               atoms_unmodelled="; ".join(unmodelled[:40]),
               chain_lengths_as_declared=as_declared,
               census_excused="; ".join(f"{n}x {a}" for a, n in sorted(excused.items())),
               atoms_complete=not missing and not wrong_comp and as_declared,
               census_status="ok")


# --------------------------------------------------------------------------- #
# Question 2: did the prediction form the bonds?                              #
# --------------------------------------------------------------------------- #

def check_bonds(row: dict, res, place: Layout, pred: Prediction,
                declared: set, implicit_pairs: set, ccd: CCDLibrary) -> dict:
    """Fill the prediction columns; return ``bond -> distance`` for the per-bond table."""
    mol = res.assembly.mol
    if mol is None:
        row["pred_status"] = "no assembled molecule"
        return {}

    label_to_key = {r.label: r.key for r in res.residues}
    label_to_comp = {r.label: r.comp_id for r in res.residues}
    found, absent = {}, []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        props = atom.GetPropsAsDict()
        key = label_to_key.get(props.get("res_label"))
        name = props.get("ccd_atom_id")
        loc = place.where.get(key)
        if loc is None or name is None:
            continue
        got = pred.chains.get(loc[0], {}).get(loc[1])
        xyz = got.atoms.get(name) if got is not None else None
        if xyz is None:
            if name not in EXCUSED_ATOMS:
                absent.append(f"{props.get('res_label')}.{name}")
        else:
            found[atom.GetIdx()] = xyz
    row.update(n_atoms_located=len(found), atoms_absent="; ".join(absent[:40]))

    counts = {"declared": [0, 0, []], "implicit": [0, 0, []]}
    #: bond -> distance in the prediction, for every inter-residue bond whose two atoms
    #: were both located. Recorded for *every* such bond, including the ones the config
    #: never covered: a bond nobody declared can still come out at 1.33 Å because the model
    #: chained those residues anyway, and the per-bond table should be able to say so.
    measured: dict = {}
    worst = 0.0
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i not in found or j not in found:
            continue
        pi = mol.GetAtomWithIdx(i).GetPropsAsDict()
        pj = mol.GetAtomWithIdx(j).GetPropsAsDict()
        k1 = label_to_key.get(pi.get("res_label"))
        k2 = label_to_key.get(pj.get("res_label"))
        if k1 is None or k2 is None or k1 == k2:
            continue                                    # inside one residue: CCD geometry
        e1 = mol.GetAtomWithIdx(i).GetSymbol()
        e2 = mol.GetAtomWithIdx(j).GetSymbol()
        # carbonyl character is read off the assembled molecule's CCD bond orders, the same
        # source `bond_geometry` asks, so an amide is scored against the amide band
        amide = is_amide(
            (e1, label_to_comp.get(pi.get("res_label")), pi.get("ccd_atom_id")),
            (e2, label_to_comp.get(pj.get("res_label")), pj.get("ccd_atom_id")),
            ccd, mol, i if e1.upper() == "C" else j)
        this = bond_key(k1, pi.get("ccd_atom_id"), k2, pj.get("ccd_atom_id"))
        # `declared` is tested first and it is keyed on the *atom* pair, while
        # `implicit_pairs` is keyed on the residue pair -- so a bond the config named can
        # never be counted implicit, and a backbone C-N between two residues that also
        # carry a declared staple is still counted implicit. The precedence is the whole
        # reason those two sets are keyed differently.
        kind = ("declared" if this in declared
                else "implicit" if frozenset((k1, k2)) in implicit_pairs else None)
        d = float(np.linalg.norm(found[i] - found[j]))
        worst = max(worst, d)
        verdict = bond_verdict(d, e1, e2, amide)
        measured[this] = (d, e1, e2, amide, verdict)
        if kind is None:
            continue
        counts[kind][0] += 1
        if verdict == "ok":
            counts[kind][1] += 1
        else:
            lo, hi = bond_bounds(e1, e2, amide)
            counts[kind][2].append(
                f"{pi.get('res_label')}.{pi.get('ccd_atom_id')}-"
                f"{pj.get('res_label')}.{pj.get('ccd_atom_id')} "
                f"({d:.2f} Å, {verdict}, {bond_type(e1, e2, amide).label} needs {lo:.2f}-{hi:.2f})")

    row.update(
        n_declared_expected=counts["declared"][0], n_declared_formed=counts["declared"][1],
        declared_unformed="; ".join(counts["declared"][2]),
        n_implicit_expected=counts["implicit"][0], n_implicit_formed=counts["implicit"][1],
        implicit_unformed="; ".join(counts["implicit"][2]),
        worst_inter_bond_A=round(worst, 2), pred_status="ok",
        prediction_faithful=(not absent
                             and counts["declared"][0] == counts["declared"][1]
                             and counts["implicit"][0] == counts["implicit"][1]))
    return measured


# --------------------------------------------------------------------------- #

def bond_rows(row: dict, coverage: dict, measured: dict, declared: set) -> list[dict]:
    """One record per inter-residue bond of this peptide chain, for the cross-model table.

    ``bond_id`` is built from the deposition's own residue labels and atom names, so the
    same bond gets the same id under every model and the tables join. The pair is sorted
    into a canonical order first -- ``inter_bonds`` lists a bond from whichever end it met
    first, and two models can meet it from opposite ends.

    ``config_declares_pair`` is the column that answers "was this really implicit?". A bond
    is classified ``implicit`` when the config declared nothing at those two atoms; if the
    config nevertheless declared *some* bond between the same two residues, the two are
    about the same linkage and the atom names disagree -- which is a config defect wearing
    an implicit bond's clothes, and is worth seeing rather than averaging away.
    """
    #: residue pair -> the atoms the config named there, for the mislabelling check
    declared_by_pair: dict = {}
    for bond in declared:
        (r1, a1), (r2, a2) = sorted(bond, key=lambda e: (str(e[0]), e[1]))
        declared_by_pair.setdefault(frozenset((r1, r2)), []).append(f"{a1}-{a2}")

    out = []
    for bond, (kind, ends) in coverage.items():
        (l1, a1), (l2, a2) = sorted(ends)
        keys = [k for k, _a in bond]
        pair = frozenset(keys)
        named = sorted(declared_by_pair.get(pair, []))
        got = measured.get(bond)
        d, e1, e2, amide, geom = (got if got is not None
                                  else (None, None, None, None, None))
        if row["pred_status"] != "ok":
            status = row["pred_status"] or "no prediction"
        elif kind == "unapplied":
            # the molecule never carried this bond, so there is nothing to measure and the
            # deposition, not the model, is what is short
            status = "not in molecule"
        elif d is None:
            status = "atoms not located"
        else:
            status = "formed" if geom == "ok" else "not formed"
        out.append({
            "bond_id": f"{l1}.{a1}--{l2}.{a2}",
            "peptide_chain": row["peptide_chain"], "pdb": row["pdb"],
            "peptide_chain_id": row["peptide_chain_id"], "category": row["category"],
            "model": row["model"], "encoding": row["encoding"],
            "res1": l1, "atom1": a1, "res2": l2, "atom2": a2,
            "same_residue_pair": len(set(keys)) == 1,
            "coverage": kind,
            "config_declares_pair": bool(named),
            "config_declared_atoms": ";".join(named),
            "status": status,
            "element1": e1, "element2": e2,
            "predicted_A": None if d is None else round(d, 2),
            # d as a multiple of the two covalent radii -- the quantity the verdict is
            # actually taken on, kept so a reader can re-cut it without redoing the audit
            "bond_type": None if d is None else bond_type(e1, e2, amide).label,
            # how far outside its reference band, signed: negative is collapsed, positive
            # stretched, 0 inside. Kept so a reader can re-cut on a different slack without
            # redoing the audit.
            "outside_band_A": (None if d is None else round(
                min(0.0, d - bond_type(e1, e2, amide).lo)
                or max(0.0, d - bond_type(e1, e2, amide).hi), 3)),
            "formed": None if d is None else bool(geom == "ok"),
            "geometry": geom,
        })
    return sorted(out, key=lambda r: r["bond_id"])


#: One :class:`config_selfcheck.Chemistry` for the whole run, built on the CCD this script
#: already has open. Cached at module level because it caches component molecules inside,
#: and rebuilding it per chain would rebuild ALA three hundred times.
_SELFCHECK_CHEM = None


def selfcheck_config(config: Path, ccd_path=None) -> list | None:
    """Part 0 for one config: every way it contradicts itself.

    ``[]`` means checked and consistent. **``None`` means not checkable**, and the two must
    not be collapsed: an AF2 FASTA declares no bonds and names no components, so there is
    nothing here it could contradict, and reporting it as "consistent" would claim a check
    that never ran.

    ``ccd_path`` is the :class:`CCDLibrary` this run already built. The findings come from
    :mod:`config_validation.config_selfcheck`, which parses the config with its own reader rather than
    through this script's adapters -- so a parsing bug in one is visible to the other. That
    independence is the reason to have Part 0 at all.
    """
    global _SELFCHECK_CHEM
    from config_validation import config_selfcheck as SC

    decl = SC.read_config(config)
    if decl is None:
        return None
    if _SELFCHECK_CHEM is None:
        if ccd_path is None:
            return None
        _SELFCHECK_CHEM = SC.Chemistry(ccd_path)
    return SC.check(decl, _SELFCHECK_CHEM)


def check_entry(pdb: str, chain: str, entry: dict, adapter, encoding: str, cifs: Path,
                configs: Path, ccd: CCDLibrary, predictions: Path,
                bonds: list | None = None, ccd_path=None) -> dict:
    row = {c: None for c in TSV_COLUMNS}
    # Carried through so a config set that kept the redundant copies of a peptide stays
    # visible in the output. AF3's protein-protein pass skips the duplicate filter its
    # other pass applies, so 126 of its configs describe a chain Protenix and Boltz2 both
    # dropped; without this column those rows look like ordinary coverage.
    row.update(peptide_chain=f"{pdb}_{chain}", pdb=pdb, peptide_chain_id=chain,
               model=adapter.MODEL, encoding=encoding,
               category=entry.get("category", ""),
               duplicate_of_chain=entry.get("duplicate_of_chain", ""))

    cif = cifs / f"{pdb}.cif"
    res = chain_to_smiles(str(cif), chain, ccd)
    if res.error:
        row.update(config_faithful=False, config_notes=f"chain_to_smiles: {res.error}")
        return row

    # This function re-reads the deposition rather than trusting the manifest, which is the
    # point of it -- but a per-chain repair recorded in edge_case_decisions.yaml is part of
    # what the config was built from, so the comparison has to know about it. Without this,
    # 9PMW-C's redeclared thioether reads as "UNCOVERED -- a real gap in the config": the
    # deposition records it from ACE.C, the config declares it from ACE.CH3, and the audit
    # is right that they differ. Counted in its own bucket below rather than folded into
    # `declared`, because a repaired bond is a third thing and the whole point of the
    # coverage buckets is that a real omission cannot hide in one.
    repaired = edge_cases.apply_bond_redeclaration(pdb, chain, res, DECISIONS)
    row["bond_repaired_by_decision"] = repaired or ""

    pol = CifPolymers(cif)
    layout = plan_chain(res, pol.sequence(chain), ccd, pol.comp_at(chain))
    row.update(n_segments=len(layout.segments), n_ligand_entities=len(layout.ligands))

    config = adapter.config_path(configs, pdb, chain, encoding)
    if not exists_exact(config):
        row.update(config_faithful=False, config_notes="no config written")
        return row

    # Part 0, before anything is compared to anything: does the config contradict itself?
    # Deliberately reads the config with its own parser rather than through the adapter --
    # see config_selfcheck's docstring. It needs the CCD and nothing else, so it also runs
    # standalone as a pre-flight gate before a submission.
    self_findings = selfcheck_config(config, ccd_path=ccd_path)
    if self_findings is None:
        row.update(n_self_findings=None, self_consistent=None,
                   self_findings="not checkable: this format declares no bonds")
    else:
        row.update(n_self_findings=len(self_findings),
                   self_consistent=not self_findings,
                   self_findings="; ".join(f"{f.kind}: {f.detail}" for f in self_findings)
                                 or None)
    # The prediction is read first because it is what seats the peptide: outside Protenix
    # the residue numbering a config uses is only recoverable by matching the residues the
    # model actually returned against the ones the deposition has.
    cif_pred = adapter.prediction_cif(predictions, pdb, chain, encoding)
    pred = None
    if cif_pred is None:
        row["census_status"] = row["pred_status"] = "no prediction"
    else:
        try:
            pred = read_prediction(cif_pred)
        except Exception as exc:                                    # noqa: BLE001
            msg = f"unreadable: {type(exc).__name__}: {exc}"[:120]
            row["census_status"] = row["pred_status"] = msg
    place = adapter.read_layout(config, res, layout, chain, pred)

    smi = configs / f"{pdb}_{chain}_smiles_Protenix.json" \
        if adapter is ProtenixAdapter else None
    declared, implicit_pairs, coverage = check_config(row, res, layout, place, adapter,
                                                      smi, ccd)
    measured = {}
    if pred is not None:
        check_census(row, res, place, pred)
        measured = check_bonds(row, res, place, pred, declared, implicit_pairs,
                               ccd)
    if bonds is not None:
        bonds.extend(bond_rows(row, coverage, measured, declared))
    return row


# --------------------------------------------------------------------------- #

def _report_selfcheck(df: pd.DataFrame, model: str) -> None:
    """Part 0: contradictions inside the configs, found without the deposition.

    Printed before Part 1 because it is the cheaper question and the one with the earlier
    remedy: a config that contradicts itself is wrong before anyone compares it to a
    structure, and could have been rejected before it reached a GPU.
    """
    from config_validation.config_selfcheck import FINDINGS

    log(f"\n{'=' * 78}")
    log(f"PART 0 — CONFIG SELF-CONSISTENCY ({model}): does the config contradict itself?")
    log("=" * 78)
    if "n_self_findings" not in df.columns:
        log("  not run")
        return
    checked = df[df["n_self_findings"].notna()]
    if checked.empty:
        log(f"  not applicable to {model}: this format declares no bonds and names no")
        log("  components, so there is nothing in it to contradict. Nothing was checked —")
        log("  which is not the same as nothing being wrong.")
        return

    skipped = len(df) - len(checked)
    clean = int((checked["n_self_findings"] == 0).sum())
    log(f"  {clean} of {len(checked)} config(s) contradict nothing in themselves "
        f"({100 * clean / max(len(checked), 1):.1f}%)"
        + (f"; {skipped} not checkable" if skipped else ""))
    log("  Judged from the config and the CCD alone -- no mmCIF, no manifest, no")
    log("  prediction. So this says whether the config describes a *possible* molecule,")
    log("  never whether it describes the right one; Part 1 is what answers that.\n")

    per_kind: Counter = Counter()
    examples: dict = defaultdict(list)

    for _, r in checked.iterrows():
        findings = r["self_findings"]

        # A clean check may have None, NaN, or pd.NA instead of text.
        # Do not use `findings or ""`: NaN is truthy.
        if pd.isna(findings):
            findings = ""

        for item in findings.split("; "):
            if not item:
                continue

            kind = item.split(":", 1)[0]
            per_kind[kind] += 1
            examples[kind].append(
                f"{r['peptide_chain']}  {item.split(': ', 1)[-1]}"
            )
    if not per_kind:
        log("  nothing to report — every config is internally consistent.")
        return
    for kind, n in per_kind.most_common():
        chains = len({e.split()[0] for e in examples[kind]})
        log(f"  {n:>5}  {kind} in {chains} chain(s) — {FINDINGS.get(kind, '')}")
    log("")
    for kind, _ in per_kind.most_common():
        for line in examples[kind][:8]:
            log(f"    {line}")
        if len(examples[kind]) > 8:
            log(f"    ... and {len(examples[kind]) - 8} more")


def report(df: pd.DataFrame, model: str) -> None:
    _report_selfcheck(df, model)

    ok = df[df["config_faithful"] == True]                          # noqa: E712
    bad = df[df["config_faithful"] != True]                         # noqa: E712
    noted = df[df["residues_dropped_by_design"].fillna("") != ""]

    log(f"\n{'=' * 78}")
    log(f"PART 1 — CONFIG FIDELITY ({model}): does the input express the whole peptide?")
    log("=" * 78)
    log(f"  {len(ok)} of {len(df)} peptide chains fully expressed "
        f"({100 * len(ok) / max(len(df), 1):.1f}%)\n")
    log(f"  {'category':<52}{'peptide chains faithful':>26}")
    log("  " + "-" * 78)
    for cat, g in df.groupby("category"):
        good = int((g["config_faithful"] == True).sum())            # noqa: E712
        log(f"  {cat:<52}{good:>7} / {len(g):<5}")

    tot = df[["n_bonds_mmcif", "n_bonds_declared", "n_bonds_implicit",
              "n_bonds_unapplied", "n_bonds_uncovered", "n_bonds_format_limit",
              "n_bonds_builder_skipped", "n_bonds_invented"]].sum()
    log(f"\n  inter-residue bonds in the mmCIFs: {int(tot['n_bonds_mmcif'])}")
    log(f"    {int(tot['n_bonds_declared']):5d}  declared in the config")
    log(f"    {int(tot['n_bonds_implicit']):5d}  implicit — the model makes these itself")
    log(f"    {int(tot['n_bonds_unapplied']):5d}  the molecule could not represent "
        f"(deposition defect, correctly omitted)")
    log(f"    {int(tot['n_bonds_format_limit']):5d}  the {model} input format cannot "
        f"express — a ceiling, not a gap")
    log(f"    {int(tot['n_bonds_builder_skipped']):5d}  SKIPPED BY THE BUILDER — "
        f"{model} would have accepted these")
    log(f"    {int(tot['n_bonds_uncovered']):5d}  UNCOVERED — a real gap in the config")
    n_repaired = int((df["bond_repaired_by_decision"].astype(str).str.len() > 0).sum())
    if n_repaired:
        log(f"    {n_repaired:5d}  repaired by a recorded decision — the config declares a "
            f"different atom than the deposition does, on purpose")
    log(f"    {int(tot['n_bonds_invented']):5d}  INVENTED — backbone bonds the config "
        f"creates that the deposition does not have")
    for col, headline in (("n_bonds_format_limit",
                           "lose at least one bond to the format ceiling; their predictions"
                           "\n  cannot close and should not be read as model failures"),
                          ("n_bonds_builder_skipped",
                           "lose at least one bond the builder chose not to declare; the"
                           "\n  format would have carried it, so these are recoverable")):
        lost = df[df[col].fillna(0) > 0]
        if not len(lost):
            continue
        log(f"\n  {len(lost)} of {len(df)} peptide chains {headline}:")
        for _, r in lost.head(15).iterrows():
            log(f"    {r['peptide_chain']:<11} {r[col.replace('n_bonds_', 'bonds_')]}")
        if len(lost) > 15:
            log(f"    ... and {len(lost) - 15} more, in the tsv")

    if len(bad):
        log(f"\n  peptide chains with a gap ({len(bad)}):")
        for _, r in bad.iterrows():
            log(f"    {r['peptide_chain']:<11} {r['config_notes']}")
            for b in filter(None, str(r["bonds_uncovered"] or "").split(";")):
                log(f"      {b}")
    if len(noted):
        log(f"\n  {len(noted)} peptide chain(s) where the deposition is short, not the config — "
            f"dropped deliberately and recorded:")
        for _, r in noted.iterrows():
            log(f"    {r['peptide_chain']:<11} {r['residues_dropped_by_design']}")

    smi = df["smiles_status"].value_counts()
    if len(smi):
        log("\n  smiles encoding round-trip: "
            + ", ".join(f"{v} {k}" for k, v in smi.items()))

    tethered = df[df["n_bonds_to_other_chains"].fillna(0) > 0]
    log(f"\n  {'-' * 74}")
    log("  NOT COVERED BY THE AUDIT ABOVE: covalent bonds from the peptide to another")
    log("  chain. These sit in `cross_chain_bonds`, which neither the config builders nor")
    log("  the bond audit reads, so the peptide is tethered to its partner in the crystal")
    log("  and the config does not say so.")
    log(f"  {'-' * 74}")
    if len(tethered):
        log(f"  {len(tethered)} of {len(df)} peptide chains affected:")
        for _, r in tethered.iterrows():
            log(f"    {r['peptide_chain']:<11} {r['bonds_to_other_chains']}")
    else:
        log("  none in this set.")

    _report_census(df, model)
    _report_bonds(df, model)


def _report_census(df: pd.DataFrame, model: str) -> None:
    c = df[df["census_status"] == "ok"]
    log(f"\n{'=' * 78}")
    log(f"PART 1.5 — ATOM CENSUS ({model}): did every atom come back?")
    log("=" * 78)
    other = df[df["census_status"].notna() & (df["census_status"] != "ok")]
    if len(other):
        log(f"  {len(other)} peptide chain(s) not counted: "
            + ", ".join(f"{v}× {k}" for k, v in other["census_status"].value_counts()
                        .items()))
    if not len(c):
        return
    whole = c[c["atoms_complete"] == True]                           # noqa: E712
    log(f"  {len(whole)} of {len(c)} predictions returned every heavy atom of the peptide "
        f"({100 * len(whole) / len(c):.1f}%)")
    log(f"  atoms the config asked for: {int(c['n_atoms_expected'].sum())};  atoms the "
        f"predictions hold: {int(c['n_atoms_predicted'].sum())}")
    log(f"  {'category':<42}{'n':>4}{'complete':>11}{'dropped':>9}{'short chain':>13}"
        f"{'swapped':>9}{'over-declared':>15}{'unmodelled':>12}")
    log("  " + "-" * 115)
    for cat, g in list(c.groupby("category")) + [("all", c)]:
        if cat == "all":
            log("  " + "-" * 115)
        log(f"  {cat:<42}{len(g):>4}"
            f"{100 * (g['atoms_complete'] == True).mean():>10.1f}%"                 # noqa: E712
            f"{int(g['n_atoms_missing'].sum()):>9}"
            f"{int((g['chain_lengths_as_declared'] != True).sum()):>13}"            # noqa: E712
            f"{int(g['n_residues_substituted'].sum()):>9}"
            f"{int(g['n_atoms_over_declared'].sum()):>15}"
            f"{int(g['n_atoms_unmodelled'].sum()):>12}")
    log("\n  Only the first two columns are the model's to answer for:")
    log("  'dropped'      the config gave the model this atom and the prediction has no")
    log("                 counterpart. This is the column that must stay at zero.")
    log("  'short chain'  chains whose residue count is not the one the config declared.")
    log("  'swapped'      positions where the prediction holds a different component than")
    log("                 the deposition — the config named the wrong residue there.")
    log("  'over-declared'  atoms of residues the CONFIG asked for and the deposition does")
    log("                 not model — an unresolved terminus still in the SEQRES. The model")
    log("                 folded what it was given, so this is an input finding (Part 1).")
    log("  'unmodelled'   the prediction has the atom and the deposition does not: a side")
    log("                 chain the crystal left disordered, which the model builds from")
    log("                 the CCD. Reported so the totals are not mistaken for agreement.")

    excused = Counter()
    for text in c["census_excused"].fillna(""):
        for bit in filter(None, (t.strip() for t in text.split(";"))):
            n, _, name = bit.partition("x ")
            excused[name.strip()] += int(n)
    if excused:
        log("\n  excused as a modelling convention, counted in no column: "
            + ", ".join(f"{v} {k}" for k, v in excused.most_common()))

    short = c[c["atoms_complete"] != True]                           # noqa: E712
    if len(short):
        log(f"\n  {len(short)} prediction(s) did not:")
        for _, r in short.iterrows():
            bits = []
            if r["n_atoms_missing"]:
                bits.append(f"{int(r['n_atoms_missing'])} dropped: {r['atoms_missing']}")
            if r["n_residues_substituted"]:
                bits.append(f"{int(r['n_residues_substituted'])} residue(s) substituted: "
                            f"{r['residues_substituted']}")
            if r["chain_lengths_as_declared"] != True:                       # noqa: E712
                bits.append("a peptide chain is not the length the config declared")
            log(f"    {r['peptide_chain']:<11} {' | '.join(bits)}")


def _report_bonds(df: pd.DataFrame, model: str) -> None:
    p = df[df["pred_status"] == "ok"]
    log(f"\n{'=' * 78}")
    log(f"PART 2 — BONDS IN THE PREDICTION ({model}): did the model build the chemistry?")
    log("=" * 78)
    other = df[df["pred_status"].notna() & (df["pred_status"] != "ok")]
    if len(other):
        log(f"  {len(other)} peptide chain(s) not read: "
            + ", ".join(f"{v}× {k}" for k, v in other["pred_status"].value_counts().items()))
    if not len(p):
        return
    log(f"  {len(p)} predictions compared against their deposited structure\n")
    log(f"  {'category':<52}{'n':>4}{'declared':>11}{'implicit':>11}")
    log("  " + "-" * 78)
    for cat, g in p.groupby("category"):
        d = g["n_declared_expected"].sum()
        i = g["n_implicit_expected"].sum()
        log(f"  {cat:<52}{len(g):>4}"
            f"{100 * g['n_declared_formed'].sum() / max(d, 1):>10.1f}%"
            f"{100 * g['n_implicit_formed'].sum() / max(i, 1):>10.1f}%")
    d, i = p["n_declared_expected"].sum(), p["n_implicit_expected"].sum()
    log("  " + "-" * 78)
    log(f"  {'all':<52}{len(p):>4}"
        f"{100 * p['n_declared_formed'].sum() / max(d, 1):>10.1f}%"
        f"{100 * p['n_implicit_formed'].sum() / max(i, 1):>10.1f}%")
    log(f"\n  'declared' = the {int(d)} bonds the config asked the model to make; "
        f"'implicit' =\n  the {int(i)} backbone bonds it makes itself. A heavy-atom bond "
        f"more than\n  {BOND_SLACK_A:g} Å outside its reference band is counted as "
        f"not formed: too long to be\n  a bond, or so short the two atoms pass through "
        f"each other.")

    unfaithful = p[p["prediction_faithful"] != True]                # noqa: E712
    log(f"\n  {len(p) - len(unfaithful)} of {len(p)} predictions returned the molecule "
        f"exactly; {len(unfaithful)} did not:")
    for _, r in unfaithful.iterrows():
        bits = []
        if r["atoms_absent"]:
            bits.append(f"atoms absent: {r['atoms_absent']}")
        if r["declared_unformed"]:
            bits.append(f"declared bond not formed: {r['declared_unformed']}")
        if r["implicit_unformed"]:
            bits.append(f"backbone bond not formed: {r['implicit_unformed']}")
        log(f"    {r['peptide_chain']:<11} {' | '.join(bits)}")


def report_bonds(bonds: pd.DataFrame, model: str) -> None:
    """Every inter-residue bond, by how the config covered it and whether it then formed."""
    log(f"\n{'=' * 78}")
    log(f"PER-BOND TABLE ({model}): every inter-residue bond, coverage against outcome")
    log("=" * 78)
    if bonds.empty:
        log("  no bonds")
        return

    log(f"  {'coverage':<18}{'bonds':>7}{'formed':>9}{'not formed':>12}"
        f"{'not located':>13}{'no prediction':>15}")
    log("  " + "-" * 76)
    for kind in COVERAGE_KINDS:
        g = bonds[bonds["coverage"] == kind]
        if g.empty:
            continue
        st = g["status"].value_counts()
        log(f"  {kind:<18}{len(g):>7}{st.get('formed', 0):>9}"
            f"{st.get('not formed', 0):>12}{st.get('atoms not located', 0):>13}"
            f"{len(g) - st.get('formed', 0) - st.get('not formed', 0) - st.get('atoms not located', 0):>15}")
    st = bonds["status"].value_counts()
    log("  " + "-" * 76)
    log(f"  {'all':<18}{len(bonds):>7}{st.get('formed', 0):>9}"
        f"{st.get('not formed', 0):>12}{st.get('atoms not located', 0):>13}"
        f"{len(bonds) - st.get('formed', 0) - st.get('not formed', 0) - st.get('atoms not located', 0):>15}")

    # The check the per-chain table cannot make: a bond filed as implicit that the config
    # also names, at different atoms. Implicit means "the model chains these two residues
    # because the config made them neighbours, and nobody had to say so" -- if the config
    # did say so and the audit did not match it, the two disagree about which atoms the
    # linkage runs between, and that is a config defect, not a free backbone bond.
    suspect = bonds[(bonds["coverage"] == "implicit") & bonds["config_declares_pair"]]
    log(f"\n  bonds filed as implicit whose residue pair the config ALSO declares: "
        f"{len(suspect)}")
    if len(suspect):
        for _, r in suspect.head(20).iterrows():
            log(f"    {r['peptide_chain']:<12} {r['bond_id']:<34} "
                f"config names {r['config_declared_atoms']}")
        if len(suspect) > 20:
            log(f"    ... and {len(suspect) - 20} more")
    else:
        log("    none — every implicit bond is one the config left to the model, and no\n"
            "    declared bond was misfiled as one (`declared` is keyed on the atom pair\n"
            "    and tested before `implicit`, which is keyed on the residue pair)")

    # The long-side test above cannot see a bond the model crushed instead of stretching,
    # and those are the worse error: a heavy-atom pair under 1 Å is not a short bond, it is
    # a structure that does not exist. Reported here and deliberately not counted in
    # `prediction_faithful`, which would change the meaning of every existing column.
    collapsed = bonds[bonds["geometry"] == "collapsed"]
    log(f"\n  of those, {len(collapsed)} are COLLAPSED rather than stretched — more "
        f"than {BOND_SLACK_A:g} Å under the band, i.e. the two atoms placed through "
        f"each other")
    if len(collapsed):
        by_chain = collapsed.groupby("peptide_chain").size().sort_values(ascending=False)
        log(f"    across {len(by_chain)} peptide chain(s)")
        for chain, n in by_chain.head(8).items():
            g = collapsed[collapsed["peptide_chain"] == chain]
            worst = g.loc[g["predicted_A"].idxmin()]
            log(f"    {chain:<12} {n:>2} bond(s), shortest {worst['predicted_A']:.2f} Å "
                f"({worst['element1']}-{worst['element2']})")
        if len(by_chain) > 8:
            log(f"    ... and {len(by_chain) - 8} more chain(s)")

    # The upper factor is the one judgement call in this test, and on some models it lands
    # inside a populated part of the distribution rather than an empty one -- Boltz2 settles
    # a large number of *declared* bonds at 1.2-1.4x, so where the line goes moves its score
    # by tens of points. Printed so the headline percentage is never read as the only
    # possible one; the lower factor sits in an empty region and barely moves anything.
    scored = bonds.dropna(subset=["outside_band_A"])
    scored = scored[scored["coverage"].isin(("declared", "implicit"))]
    if not scored.empty:
        log(f"\n  sensitivity — bonds counted as formed at other values of the slack:")
        log(f"    {'slack':>7}{'declared':>11}{'implicit':>11}   amide C-N band / S-S band")
        amide, ss = BOND_TYPES["C–N amide"], BOND_TYPES["S–S"]
        for pad in (0.15, 0.20, 0.25, 0.35, 0.50):
            cells = []
            for kind in ("declared", "implicit"):
                g = scored[scored["coverage"] == kind]
                cells.append(f"{100 * (g['outside_band_A'].abs() <= pad).mean():.1f}%"
                             if len(g) else "-")
            mark = "  <-- in use" if abs(pad - BOND_SLACK_A) < 1e-9 else ""
            log(f"    {pad:>6.2f} Å{cells[0]:>11}{cells[1]:>11}   "
                f"{amide.lo - pad:.2f}-{amide.hi + pad:.2f} / "
                f"{ss.lo - pad:.2f}-{ss.hi + pad:.2f} Å{mark}")

    failed = bonds[bonds["status"] == "not formed"]
    log(f"\n  {len(failed)} bond(s) present in the prediction and not bonded, by coverage "
        f"and direction:")
    log(f"    {'coverage':<18}{'stretched':>10}{'collapsed':>11}")
    for kind, g in failed.groupby("coverage"):
        log(f"    {kind:<18}{int((g['geometry'] == 'stretched').sum()):>10}"
            f"{int((g['geometry'] == 'collapsed').sum()):>11}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Protenix", choices=sorted(ADAPTERS),
                    help="which co-folding model's inputs and outputs to audit")
    ap.add_argument("--cifs", type=Path, required=True,
                    help="directory of deposited mmCIFs, named <PDB>.cif")
    ap.add_argument("--manifest", type=Path, required=True,
                    help="peptide_manifest.json for this config set")
    ap.add_argument("--configs", type=Path, required=True,
                    help="directory of this model's input configs")
    ap.add_argument("--components", type=Path, required=True,
                    help="CCD components.cif")
    ap.add_argument("--predictions", type=Path, default=None,
                    help="root of this model's prediction tree. Optional: without it, "
                         "Part 0 (config self-consistency) and Part 1 (config against the "
                         "deposition) answer in full and the prediction-side parts report "
                         "'no prediction' per chain. That is what lets this run at the "
                         "pipeline's stop, before any GPU time")
    ap.add_argument("--encodings", nargs="+", default=None,
                    help="limit to these config variants (Protenix: seq, smiles)")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding processed_data/, cofold_inputs/, "
                         "cofold_outputs/, peptide_manifest.json, etc")
    ap.add_argument("-o", "--out", type=Path, default=None)
    ap.add_argument("--bonds-out", type=Path, default=None,
                    help="also write one row per inter-residue bond per peptide chain. "
                         "Run it once per model, then join the files with "
                         "join the files for the cross-model table")
    ap.add_argument("--set", choices=("configs", "benchmark"), default="configs",
                    help="which chains this audit is about. 'configs' (the default) audits "
                         "every chain the --configs directory holds a file for, which is "
                         "what you want when auditing an older run: it included chains the "
                         "benchmark has since dropped. 'benchmark' audits only chains the "
                         "manifest still builds, which is what you want when the result "
                         "feeds a table keyed on the benchmark. Either way a chain audited "
                         "from outside the benchmark is named in the report")
    ap.add_argument("--only", nargs="+", default=None,
                    help="limit to these PDB ids or PDB_chainID peptide-chain stems")
    args = ap.parse_args()
    if args.out is None:
        default_out = (f"processed_data/config_fidelity_{args.model}.tsv"
                       if args.model else "processed_data/config_fidelity.tsv")
        args.out = data_path(default_out, data_dir=args.data_dir,
                             legacy=Path("config_fidelity.tsv"))

    for label, path in (("--cifs", args.cifs), ("--manifest", args.manifest),
                        ("--configs", args.configs), ("--components", args.components)):
        if not path.exists():
            sys.exit(f"{label}: {path} does not exist")
    # --predictions is deliberately not in that list. A missing prediction tree is a
    # normal state, not an error: every adapter's prediction_cif returns None for a path
    # that is not there, and check_config() already writes "no prediction" for it.
    if args.predictions is None:
        args.predictions = args.configs / "__no_predictions__"
        log("no --predictions given: reporting the config-side parts only")
    elif not args.predictions.exists():
        sys.exit(f"--predictions: {args.predictions} does not exist")

    adapter = ADAPTERS[args.model]
    encodings = args.encodings or list(adapter.ENCODINGS)
    for encoding in encodings:
        try:
            adapter.config_path(args.configs, "0XXX", "A", encoding)
        except ValueError as exc:
            sys.exit(f"--encodings {encoding}: {exc}")

    log(f"indexing CCD from {args.components}")
    ccd = CCDLibrary(str(args.components))
    entries = json.loads(args.manifest.read_text())

    rows, bonds, skipped = [], ([] if args.bonds_out else None), Counter()
    outside = []
    for entry in entries:
        pdb, chain = entry["pdb"], entry["chain"]
        if args.only and not any(o.upper() in (pdb.upper(), f"{pdb}_{chain}".upper())
                                 for o in args.only):
            continue
        # Which chains is this audit *about*? Two defensible answers, and the choice is
        # deliberate rather than the accident it was until 2026-09-15.
        #
        # `--set configs` (the default) audits whatever the config directory holds, which
        # is what you want when pointing this at an older tree: the question there is "was
        # that run's input faithful", and the run included chains the benchmark has since
        # dropped. `--set benchmark` audits only chains the manifest still builds, which is
        # what you want when the answer feeds a table keyed on the benchmark.
        #
        # The failure mode either way is silence, so a chain audited from outside the
        # benchmark is counted and named below rather than just included.
        drop = manifest_drop_reason(entry)
        if drop:
            if args.set == "benchmark":
                skipped[f"not in the benchmark set: {drop}"] += 1
                continue
        for encoding in encodings:
            path = adapter.config_path(args.configs, pdb, chain, encoding)
            if not exists_exact(path):
                skipped["no config written for this peptide chain"
                        + (" (case-folded away on this filesystem)"
                           if path.exists() else "")] += 1
                continue
            if drop and f"{pdb}_{chain} ({drop})" not in outside:
                outside.append(f"{pdb}_{chain} ({drop})")
            try:
                rows.append(check_entry(pdb, chain, entry, adapter, encoding, args.cifs,
                                        args.configs, ccd, args.predictions, bonds,
                                        ccd_path=ccd))
            except Exception as exc:                                # noqa: BLE001
                skipped[f"check failed: {type(exc).__name__}"] += 1
                rows.append({**{c: None for c in TSV_COLUMNS},
                             "peptide_chain": f"{pdb}_{chain}", "pdb": pdb,
                             "peptide_chain_id": chain,
                             "model": adapter.MODEL, "encoding": encoding,
                             "category": entry.get("category", ""),
                             "config_faithful": False,
                             "config_notes": f"{type(exc).__name__}: {exc}"})
            if len(rows) % 50 == 0:
                log(f"  {len(rows)} peptide chains checked")

    df = pd.DataFrame(rows, columns=TSV_COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    if bonds is not None:
        args.bonds_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(bonds, columns=BOND_TSV_COLUMNS).to_csv(
            args.bonds_out, sep="\t", index=False)
    if outside:
        log(f"  {len(outside)} audited chain(s) are NOT in the benchmark set "
            f"(--set configs); pass --set benchmark to leave them out:")
        for name in outside[:12]:
            log(f"    {name}")
        if len(outside) > 12:
            log(f"    ... and {len(outside) - 12} more")
    for why, n in skipped.most_common():
        log(f"  skipped {n:4d}  {why}")
    report(df, args.model)
    if bonds is not None:
        report_bonds(pd.DataFrame(bonds, columns=BOND_TSV_COLUMNS), args.model)
    log(f"\n-> {args.out}")
    if bonds is not None:
        log(f"-> {args.bonds_out}  ({len(bonds)} bond row(s))")


if __name__ == "__main__":
    main()
