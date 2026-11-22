#!/usr/bin/env python3
"""
cif_polymers.py -- what one mmCIF *declares* about its polymer chains, before coordinates.

Two questions, both about the gap between the construct that was crystallised and the
experiment that resolved part of it:

* :meth:`CifPolymers.sequence` -- the chain's one-letter sequence from ``_entity_poly``.
  This is the whole construct, expression tags and unresolved termini included, which is
  exactly why it is the right key for "are these two chains the same molecule?".
* :meth:`CifPolymers.comp_at` -- sequence position to component id, from
  ``_pdbx_poly_seq_scheme``. Covers positions the experiment never resolved, so an
  unmodelled residue can still be named in a report.

Why it is only those two
------------------------
An earlier reader carried a whole structure model here -- topology, site enumeration,
modification detection, metal contacts. None of it is used any more: the pipeline derives
topology through ``peptide_chain_smiles.chain_to_smiles``, which reads the same file more
carefully and knows about altlocs. What was left is the part that answers a question
about the *declaration* rather than about the coordinates, which is a genuinely different
question and the reason this class still exists.

deps: gemmi
"""

from __future__ import annotations

from pathlib import Path

import gemmi

from modules.mmcif_reading.cif_values import comma_list, read_category

__all__ = ["STANDARD_AA3", "CifPolymers"]

#: The 20 components that need no ``modifications`` entry to be understood. Everything
#: else in a peptide chain is a non-standard residue, a cap, or a linker, and has to be
#: named to the model explicitly.
STANDARD_AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


class CifPolymers:
    """The ``_entity_poly`` and ``_pdbx_poly_seq_scheme`` categories of one file.

    ``comp_at`` is built from residue keys of ``(auth_seq_id, insertion code)``. Keying on
    the number alone lets a residue carrying an insertion code overwrite its unsuffixed
    neighbour and silently drop it -- 9GXG's chain G numbers residues ``0, 0A, 8, 8A, 10,
    10A``, and a reader keyed on the number alone lost three of them that way.
    """

    def __init__(self, cif_path: Path):
        self.path = Path(cif_path)
        self.block = gemmi.cif.read(str(cif_path)).sole_block()
        self._seqs: dict[str, str] = {}
        self._comp_at: dict[str, dict[int, str]] = {}
        self._read_entity_poly()
        self._read_poly_seq_scheme()

    def _read_entity_poly(self) -> None:
        for rec in read_category(self.block, "_entity_poly."):
            seq = (rec.get("pdbx_seq_one_letter_code_can") or "")
            seq = seq.replace("\n", "").replace(" ", "")
            for chain in comma_list(rec.get("pdbx_strand_id")):
                self._seqs[chain] = seq

    def _read_poly_seq_scheme(self) -> None:
        seen: dict[str, set] = {}
        for r in read_category(self.block, "_pdbx_poly_seq_scheme."):
            chain = r.get("pdb_strand_id") or r.get("asym_id")
            label = r.get("seq_id")
            auth = r.get("pdb_seq_num") or r.get("auth_seq_num")
            if not (chain and label and auth):
                continue
            icode = (r.get("pdb_ins_code") or "").strip()
            key = (auth, icode)
            if key in seen.setdefault(chain, set()):
                continue
            seen[chain].add(key)
            try:
                self._comp_at.setdefault(chain, {})[int(label)] = r.get("mon_id") or ""
            except ValueError:
                continue

    @property
    def chains(self) -> list[str]:
        """Auth chain ids that ``_entity_poly`` declares, i.e. the polymer chains."""
        return sorted(self._seqs)

    def sequence(self, chain: str) -> str | None:
        return self._seqs.get(chain)

    def comp_at(self, chain: str) -> dict[int, str]:
        return dict(self._comp_at.get(chain, {}))
