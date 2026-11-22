#!/usr/bin/env python3
"""Count the tokens Protenix will build from an input config.

Protenix inherits AlphaFold 3's tokenisation, and the rule is short: a residue of a
*standard* polymer component is one token; anything else is one token **per heavy atom**.
Verified against ``bytedance/Protenix@main``:

  * ``protenix/data/tokenizer.py`` -- one token per residue when the component is in
    ``STD_RESIDUES`` and the chain's ``mol_type`` is not ``ligand``, otherwise one token
    per atom.
  * ``protenix/data/constants.py::STD_RESIDUES`` -- the 20 amino acids plus ``UNK``, the
    four RNA bases plus ``N``, the four DNA bases plus ``DN``. Nothing else.
  * ``protenix/data/inference/json_parser.py`` -- every component is materialised with
    ``get_component_atom_array(..., keep_leaving_atoms=True, keep_hydrogens=False)``, so
    hydrogens never become tokens and leaving atoms are present until a bond consumes
    them; a bare SMILES ligand goes through ``rdkit_mol_to_atom_array(mol, removeHs=True)``.

Why this matters for a peptide benchmark: the two encodings of the same peptide do not
cost the same. A 15-mer of standard residues declared as a ``proteinChain`` is 15 tokens;
the identical molecule declared as one SMILES ligand is ~110. That is the real reason the
encoding choice interacts with the size limit, and it is invisible until counted.

The size limit itself is in ``runner/inference.py::update_inference_configs``:

    if n_token > 2560 and configs.model_name in ["protenix-v2"]:
        raise AssertionError("protenix-v2 model does not support n_token > 2560. ...")

so 2560 is a hard failure for ``protenix-v2`` and a soft one elsewhere -- above 2560 the
runner starts switching AMP off (again at 3840) to survive the memory, which costs speed
rather than correctness.

Accuracy
--------
Leaving atoms are accounted for rather than assumed away. A component's heavy atoms are
counted as the CCD defines them, then the leaving heavy atoms that its bonds consume are
subtracted -- a residue bonded onward through ``C`` gives up its ``OXT``, exactly as
``mol_assembly`` and Protenix both do it. Without that step the count runs one or two
tokens high per non-standard residue, which is immaterial against a 2560 cap but enough to
make the sequence encoding look *more* expensive than the SMILES encoding for a peptide
built mostly of non-standard residues, when it is not.

What remains approximate is a residue whose CCD is absent from ``components.cif``: nothing
can be said about its atom count, so it is listed in ``unresolved`` and contributes zero
rather than a guess.

deps: rdkit (only for SMILES ligands)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.mmcif_reading.ccd_library import CCDLibrary

__all__ = ["STD_RESIDUES", "TOKEN_CAP_V2", "TOKEN_AMP_THRESHOLD",
           "TokenCount", "count_config_tokens"]

#: ``protenix/data/constants.py::STD_RESIDUES``. A component outside this set is
#: tokenised atom by atom even inside a polymer chain.
STD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK",
    "A", "G", "C", "U", "N",
    "DA", "DG", "DC", "DT", "DN",
}

#: hard AssertionError in ``update_inference_configs`` for the protenix-v2 model
TOKEN_CAP_V2 = 2560
#: above this the runner turns AMP off to fit in memory (slower, not incorrect)
TOKEN_AMP_THRESHOLD = 3840

ONE_LETTER_TO_CCD = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    "X": "UNK", "B": "ASX", "Z": "GLX", "U": "SEC", "O": "PYL", "J": "UNK",
}

POLYMER_KINDS = ("proteinChain", "dnaSequence", "rnaSequence")
LIGAND_KINDS = ("ligand", "ion")


@dataclass
class TokenCount:
    """Token total for one config, with the breakdown that explains it."""

    total: int = 0
    #: entity index (1-based) -> tokens contributed, including its ``count`` copies
    per_entity: Dict[int, int] = field(default_factory=dict)
    #: tokens contributed by residues that are not standard components
    non_standard: int = 0
    #: components whose atom count could not be resolved, so they were skipped
    unresolved: List[str] = field(default_factory=list)

    @property
    def over_cap(self) -> bool:
        return self.total > TOKEN_CAP_V2

    def verdict(self) -> str:
        if self.total > TOKEN_AMP_THRESHOLD:
            return f"over {TOKEN_AMP_THRESHOLD}: protenix-v2 refuses, others run with AMP off"
        if self.total > TOKEN_CAP_V2:
            return f"over {TOKEN_CAP_V2}: protenix-v2 refuses this input"
        return "within the 2560-token limit"

    def as_dict(self) -> dict:
        out = {
            "total": self.total,
            "non_standard": self.non_standard,
            "cap": TOKEN_CAP_V2,
            "verdict": self.verdict(),
        }
        if self.unresolved:
            out["unresolved"] = self.unresolved
        return out


def _heavy_atoms(comp_id: str, ccd: CCDLibrary) -> Optional[int]:
    comp = ccd.component(comp_id)
    if comp is None or not comp.atoms:
        return None
    return sum(1 for a in comp.atoms if not a.is_hydrogen)


def _leaving_heavy_off(comp, atom_id: str) -> int:
    """How many leaving *heavy* atoms hang off ``atom_id`` in this component.

    A residue bonded through an atom gives up the leaving atoms on it -- a peptide bond
    through ``C`` takes the ``OXT`` with it. Counting those away is what makes a token
    total the number Protenix ends up with rather than the number it starts from: the
    components are materialised with ``keep_leaving_atoms=True`` and pruned once the
    inter-residue bonds are known.
    """
    heavy_leaving = {a.atom_id for a in comp.atoms if a.leaving and not a.is_hydrogen}
    if not heavy_leaving:
        return 0
    n = 0
    for b in comp.bonds:
        for x, y in ((b.atom_1, b.atom_2), (b.atom_2, b.atom_1)):
            if x == atom_id and y in heavy_leaving:
                n += 1
    return n


def _leaving_lost(comp, link_atoms: set) -> int:
    """Leaving heavy atoms this residue gives up, bonding through ``link_atoms``.

    Capped at the component's total leaving heavy atoms so a residue bonded twice through
    the same atom cannot be charged twice for one oxygen.
    """
    if comp is None or not link_atoms:
        return 0
    total = sum(1 for a in comp.atoms if a.leaving and not a.is_hydrogen)
    if not total:
        return 0
    lost = sum(_leaving_heavy_off(comp, a) for a in link_atoms if a)
    return min(lost, total)


def _smiles_heavy_atoms(smiles: str) -> Optional[int]:
    """Heavy atoms in a SMILES ligand, counted even if it will not sanitise.

    A SMILES that RDKit rejects is a config Protenix cannot run at all -- but that is a
    separate problem from counting, and returning ``None`` here would silently score the
    peptide as zero tokens. So the atoms are counted without sanitisation as a fallback;
    the parse failure itself is caught where it matters, at config-build time.
    """
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 1)


def _strip_prefix(value: str) -> tuple[Optional[str], Optional[str]]:
    """Split a Protenix ligand spec into ``(ccd_code, smiles)``."""
    v = (value or "").strip()
    if v.upper().startswith("CCD_"):
        return v[4:].strip().upper(), None
    if v.upper().startswith("SMILES_"):
        return None, v[7:].strip()
    if len(v) <= 5 and v.replace("_", "").isalnum():
        return v.upper(), None
    return None, v


def _bond_atoms(job: dict) -> Dict[tuple, set]:
    """``(entity, position)`` -> the atom names ``covalent_bonds`` bonds through."""
    out: Dict[tuple, set] = {}
    for b in job.get("covalent_bonds") or job.get("bonded_atom_pairs") or []:
        for e, p, a in (("entity1", "position1", "atom1"), ("entity2", "position2", "atom2")):
            try:
                key = (int(b[e]), int(b[p]))
            except (KeyError, TypeError, ValueError):
                continue
            out.setdefault(key, set()).add(str(b.get(a, "")))
    return out


def count_config_tokens(job: dict, ccd: CCDLibrary) -> TokenCount:
    """Tokens for one Protenix job dict (the element of the config's top-level list)."""
    out = TokenCount()
    bonded_through = _bond_atoms(job)
    for i, item in enumerate(job.get("sequences") or [], start=1):
        if not isinstance(item, dict) or not item:
            continue
        kind = next(iter(item))
        body = item[kind] or {}
        copies = int(body.get("count", 1) or 1)
        tokens = 0

        if kind in POLYMER_KINDS:
            sequence = body.get("sequence") or ""
            mods: Dict[int, str] = {}
            for mod in body.get("modifications") or []:
                ptm = str(mod.get("ptmType") or mod.get("modificationType") or "")
                pos = mod.get("ptmPosition") or mod.get("position")
                code, _ = _strip_prefix(ptm)
                if code is not None and pos is not None:
                    mods[int(pos)] = code
            for pos in range(1, len(sequence) + 1):
                code = mods.get(pos) or ONE_LETTER_TO_CCD.get(sequence[pos - 1].upper())
                if code is None:
                    out.unresolved.append(f"entity{i}:{pos}={sequence[pos - 1]}")
                    continue
                if code in STD_RESIDUES:
                    tokens += 1
                    continue
                n = _heavy_atoms(code, ccd)
                if n is None:
                    out.unresolved.append(f"entity{i}:{pos}={code}")
                    continue
                # a residue is bonded onward through C by the implicit backbone (every
                # position but the last) and through whatever covalent_bonds names
                links = set(bonded_through.get((i, pos), ()))
                if pos < len(sequence):
                    links.add("C")
                n -= _leaving_lost(ccd.component(code), links)
                tokens += n
                out.non_standard += n * copies

        elif kind in LIGAND_KINDS:
            raw = str(body.get(kind) or body.get("ligand") or body.get("ion") or "")
            code, smiles = _strip_prefix(raw)
            n = _heavy_atoms(code, ccd) if code else _smiles_heavy_atoms(smiles or "")
            if n is None:
                out.unresolved.append(f"entity{i}={code or (smiles or '')[:24]}")
            else:
                if code:
                    n -= _leaving_lost(ccd.component(code),
                                       set(bonded_through.get((i, 1), ())))
                tokens += n
                out.non_standard += n * copies
        else:
            continue

        out.per_entity[i] = tokens * copies
        out.total += tokens * copies
    return out


def _main(argv=None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--components", default="components.cif")
    args = ap.parse_args(argv)

    ccd = CCDLibrary(args.components)
    for path in args.configs:
        with open(path) as fh:
            data = json.load(fh)
        job = data[0] if isinstance(data, list) else data
        tc = count_config_tokens(job, ccd)
        flag = "  !! OVER CAP" if tc.over_cap else ""
        print(f"{job.get('name', path)}\t{tc.total}\t{tc.verdict()}{flag}")
        if tc.unresolved:
            print(f"   unresolved: {', '.join(tc.unresolved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
