#!/usr/bin/env python3
"""
pretzel_set.py -- one definition of "the Pretzel peptides", shared by every analysis.

Any figure that says *n = 291* has to mean the same 291 molecules as every other figure
that says it, so the filter, the SMILES parse and the sequence read live here rather than
in each script.  Two scripts each deciding for themselves is how a paper ends up with two
different values of n and no way to tell which is right.

No count below is hard-coded anywhere in this module; they are what the committed manifest
gives today (2026-09-15) and :func:`load` prints its own tally on every call, so a changed
entry list shows up as a different line of output rather than a stale docstring.

How the set is defined
----------------------
1. The manifest holds one record per peptide **chain**: 945 of them.  An entry that
   crystallised four copies of one macrocycle files four records, three tagged
   ``duplicate_of_chain``.  :func:`manifest_drop_reason` -- shared with the fingerprint
   build, which is where it used to live -- keeps only representatives and drops chains the
   characterization excluded outright.  That leaves **291**.
2. Every one of the 291 yields a molecule RDKit can read.  Two used not to (9I95 chain C
   and 9I97 chain C, whose SMILES carried a five-bonded carbon), which is why an older
   published Pretzel n was 299 against a 301-chain spine; the over-valent-bond fix in
   ``modules/mmcif_reading/mol_assembly.py`` returned both, and the unparseable branch below is
   kept because it is the only thing that would report the next one.
3. Those 291 rows cover **279 distinct SMILES**: twelve are exact duplicates of another
   row.  They are kept, so a per-chain count matches the novelty figure; :func:`n_distinct`
   is there for when the question is "how many distinct molecules".

The figures draw **285** of the 291.  That is not this module's filter and is deliberately
not applied here: the six chains of ``9PMW``/``9PN0`` left out are dropped because no
co-folding model was given a config for them (their receptors are over Protenix's token
cap), which is a fact about the prediction runs and not about the peptide set.  The list
lives in ``FIGURE_EXCLUDED`` in ``notebooks/pretzel_ground_truth.ipynb``.

Residues and modifications
--------------------------
:attr:`Peptide.sequence` is the one-letter sequence from ``build.segments[].sequence``.  The
manifest writes a modified residue under its **parent** one-letter code -- N-methyl-leucine
(``MLE``) appears as ``L``, sarcosine (``SAR``) as ``G`` -- and uses ``X`` only where no
parent maps.  So the ``X`` count is *not* a measure of how non-canonical a peptide is; it
understates it badly.  :attr:`Peptide.modifications` is the measure, read from
``build.segments[].modifications``.

deps: numpy is not needed here; rdkit and gemmi are imported lazily so a caller that only
wants the metadata does not pay for them.
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import log  # noqa: E402

#: The 20 standard amino acids, by three-letter component id.
CANONICAL_COMP_IDS = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)


#: The three reasons a manifest record is not a benchmark peptide, as strings rather
#: than booleans so a caller can report which one applied. They live here, beside
#: manifest_drop_reason, because they are its return values -- they stayed behind in
#: build_fingerprints.py when the function moved and every caller got a NameError at
#: the first record.
DROP_DUPLICATE = "duplicate"
DROP_EXCLUDED = "excluded"
DROP_NO_SMILES = "no_smiles"


def manifest_drop_reason(
    rec: Dict,
    include_duplicate_chains: bool = False,
    include_excluded: bool = False,
) -> Optional[str]:
    """``None`` if this manifest record is a benchmark peptide, else why it is not.

    Factored out of :func:`iter_manifest_records` because more than one analysis needs
    *which chains are the benchmark* while needing different fields off them: the
    fingerprint build wants only the SMILES, the descriptor analysis wants the whole
    ``build`` block.  Two copies of this predicate would let the figures disagree about
    what "the benchmark" is, so there is one.
    """
    if rec.get("duplicate_of_chain") and not include_duplicate_chains:
        return DROP_DUPLICATE
    if rec.get("excluded_because") and not include_excluded:
        return DROP_EXCLUDED
    if not (rec.get("smiles") or "").strip():
        return DROP_NO_SMILES
    return None


@dataclass
class Peptide:
    """One Pretzel peptide: its manifest record, its parsed molecule, its residues."""

    pdb_id: str
    chain: str
    record: Dict
    mol: object  # rdkit.Chem.Mol -- untyped so this module imports without rdkit
    sequence: str
    modifications: List[Tuple[int, str]] = field(default_factory=list)
    residues: List[str] = field(default_factory=list)
    fragments: List[str] = field(default_factory=list)

    @property
    def n_residues(self) -> int:
        """Residues in the peptide chain, from ``build.residues``.

        Not ``len(sequence)``: the one-letter sequence in ``build.segments`` covers only the
        residues the config models as polymer, and omits any the characterization split out
        and rebuilt as a bonded ligand.  For 10SB chain D that is 6 letters against 9 actual
        residues.  Anything reported as a residue count, or used as a denominator, has to
        use the full chain.
        """
        return len(self.residues)

    @property
    def noncanonical_residues(self) -> List[str]:
        """This chain's residues that are not one of the 20 standard amino acids."""
        return [c for c in self.residues if c not in CANONICAL_COMP_IDS]

    @property
    def n_noncanonical(self) -> int:
        return len(self.noncanonical_residues)

    @property
    def frac_noncanonical(self) -> float:
        """Fraction of this chain's residues that are non-standard."""
        return self.n_noncanonical / self.n_residues if self.n_residues else 0.0

    @property
    def nonstandard_fragments(self) -> List[str]:
        """Non-standard components bonded to the chain but not residues of it.

        These are the ``is_polymer: False`` entries of ``build.residues`` -- covalent
        ligand fragments such as a linker or a capping acid.  They are part of the molecule
        and appear in its SMILES, but they are not amino acids, so they are counted apart
        from :attr:`noncanonical_residues` rather than folded into it.  The curated
        ``has_ncaa`` column does fold them in, which accounts for most of the residual
        disagreement between the two.
        """
        return [c for c in self.fragments if c not in CANONICAL_COMP_IDS]

    @property
    def n_modified(self) -> int:
        """Residues carrying an inline CCD modification, from ``build.segments``.

        A *subset* of :attr:`n_noncanonical`, and not a substitute for it: a non-standard
        residue that was split out as a bonded ligand never appears in a segment's
        modification list.  Across the 291 this measure finds 168 peptides with
        non-standard content where the residue-level measure finds 212.
        """
        return len(self.modifications)

    @property
    def smiles(self) -> str:
        return self.record["smiles"]

    @property
    def n_heavy_atoms(self) -> int:
        return self.mol.GetNumHeavyAtoms()

    @property
    def key(self) -> str:
        return f"{self.pdb_id}/{self.chain}"


def load(manifest: str) -> List[Peptide]:
    """The Pretzel peptides, in manifest order, with a one-line tally of what was dropped."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = list(data.values())

    out: List[Peptide] = []
    n_records = n_filtered = 0
    unparseable: List[str] = []

    for rec in data:
        if not isinstance(rec, dict):
            continue
        n_records += 1
        if manifest_drop_reason(rec) is not None:
            n_filtered += 1
            continue

        pdb_id = str(rec.get("pdb", "")).upper()
        chain = str(rec.get("chain", ""))
        mol = Chem.MolFromSmiles(rec["smiles"])
        if mol is None:
            unparseable.append(f"{pdb_id}/{chain}")
            continue

        build = rec.get("build") or {}
        segments = build.get("segments") or []
        sequence = "".join(str(seg.get("sequence") or "") for seg in segments)
        mods: List[Tuple[int, str]] = []
        for seg in segments:
            for entry in seg.get("modifications") or []:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    mods.append((int(entry[0]), str(entry[1])))

        residues: List[str] = []
        fragments: List[str] = []
        for res in build.get("residues") or []:
            comp_id = str(res.get("comp_id") or "").upper()
            if not comp_id:
                continue
            (residues if res.get("is_polymer") else fragments).append(comp_id)

        out.append(Peptide(pdb_id, chain, rec, mol, sequence, mods, residues, fragments))

    log(f"[info] Pretzel: {n_records} chain records -> {len(out)} peptides "
        f"({n_filtered} not representative or excluded, "
        f"{len(unparseable)} unparseable by RDKit: {', '.join(unparseable) or 'none'})")
    distinct = n_distinct(out)
    if distinct != len(out):
        log(f"[info]   the {len(out)} rows cover {distinct} distinct SMILES -- "
            f"{len(out) - distinct} are exact duplicates of another row, kept so a "
            f"per-chain count matches the novelty figure")
    if not out:
        raise SystemExit("no peptides survived the filter")
    return out


def n_distinct(peptides: List[Peptide]) -> int:
    """How many distinct molecules the rows cover."""
    return len({p.smiles for p in peptides})


def load_annotations(path: str) -> Dict[str, Dict[str, str]]:
    """``pdb_id -> row`` from peptides_list.csv.

    One row per PDB *entry*, so every peptide chain of an entry inherits the entry's
    annotation.  That is exact for single-peptide entries and an approximation for the
    handful that deposited two different macrocycles, which is why callers are expected to
    keep the raw annotation in their output rather than only a colour derived from it.
    """
    out: Dict[str, Dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pdb = str(row.get("pdb_id", "")).strip().upper()
            if pdb:
                out[pdb] = row
    log(f"[info] annotations: {len(out)} entries from {Path(path).name}")
    return out
