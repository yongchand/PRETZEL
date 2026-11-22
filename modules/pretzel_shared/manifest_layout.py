#!/usr/bin/env python3
"""Load a characterized peptide chain back out of ``peptide_manifest.json``.

``characterize_peptides.py`` is the single source of truth for what a peptide *is*; the
manifest is its serialised form. Its ``build`` block (written by
``characterize_peptides.build_block``) holds the layout, residues and bonds as data —
positions as numbers, entities as lists, bonds as residue-key/atom pairs — so a builder
loads them rather than re-deriving them.

That distinction is the whole point of this module. The manifest's *other* fields are prose
written for a human scanning the file, and the builders that read those instead had to
recover structure from sentences and invent whatever the prose left out. Both AF3 and
Boltz2 guessed the offset between a residue's ``label_seq_id`` and its index in the sequence
they emit, and got it wrong for every peptide whose first declared bond is not at position
one. Nothing here guesses: a field that is missing raises.

The objects returned are the same dataclasses an in-process builder gets from
``characterize_peptides`` — :class:`Segment`, :class:`LigandEntity`, :class:`InterBond` —
so a builder written against a live characterization works unchanged against a manifest.
Only the RDKit molecule and the coordinates are absent, and no config needs either.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from dataset_curation.characterize_peptides import (
    ChainCharacterization,
    ChainLayout,
    LigandEntity,
    Segment,
    TargetSet,
)
from modules.mmcif_reading.mol_assembly import InterBond


@dataclass
class ManifestResidue:
    """The part of a ``ChainResidue`` an entity layout needs.

    No atoms and no coordinates: a config names residues and bonds, and the atom inventory
    only matters to the structure comparison, which reads the mmCIF anyway.
    """

    key: tuple
    comp_id: str
    label_seq_id: int | None
    is_polymer: bool
    label: str = ""


@dataclass
class ManifestResult:
    """The part of a ``ChainSmilesResult`` a builder reads."""

    residues: list
    inter_bonds: list
    smiles: str | None = None
    unresolved_bonds: list = None                       # type: ignore[assignment]
    fragments: int = 1
    #: bond identity -> the classification `classify_bonds` gave it (subtype, requirement,
    #: implicit, same_chain, molecule types). Keyed by the two (residue, atom) ends because
    #: a residue pair can carry more than one bond.
    bond_class: dict = None                             # type: ignore[assignment]

    def num_fragments(self) -> int:
        return self.fragments

    def classify(self, bond) -> dict:
        """What kind of bond this is, as the characterization decided."""
        key = frozenset(((bond.res1, bond.atom1), (bond.res2, bond.atom2)))
        return (self.bond_class or {}).get(key, {})


def chain_from_manifest(entry: dict) -> ChainCharacterization:
    """Rebuild one :class:`ChainCharacterization` from a manifest row.

    Raises when the row has no ``build`` block, which means either that the chain is not
    buildable — excluded at characterization, or a duplicate copy of another chain — or that
    the manifest predates ``build_block``. Both are worth an error rather than a guess.
    """
    name = f"{entry.get('pdb', '?')}_{entry.get('chain', '?')}"
    build = entry.get("build")
    if not build:
        raise ValueError(
            f"{name}: manifest row has no 'build' block. Either this peptide chain is not "
            f"buildable (excluded, or a duplicate of another copy), or the manifest was "
            f"written by a characterize_peptides older than the block; re-run it.")

    result = ManifestResult(
        residues=[ManifestResidue(key=tuple(r["key"]), comp_id=r["comp_id"],
                                  label_seq_id=r["label_seq_id"],
                                  is_polymer=r["is_polymer"], label=r.get("label", ""))
                  for r in build["residues"]],
        inter_bonds=[InterBond(res1=tuple(b["res1"]), atom1=b["atom1"],
                               res2=tuple(b["res2"]), atom2=b["atom2"],
                               order=b.get("order", "SING"),
                               source=b.get("source", ""))
                     for b in build["inter_bonds"]],
        bond_class={frozenset(((tuple(b["res1"]), b["atom1"]),
                               (tuple(b["res2"]), b["atom2"]))): b
                    for b in build["inter_bonds"]},
        smiles=entry.get("smiles"),
        unresolved_bonds=[(InterBond(res1=tuple(b["res1"]), atom1=b["atom1"],
                                     res2=tuple(b["res2"]), atom2=b["atom2"]), b["why"])
                          for b in build.get("unresolved_bonds", [])],
        fragments=build.get("smiles_fragments", 1),
    )
    layout = ChainLayout(
        segments=[Segment(positions=list(s["positions"]), sequence=s["sequence"],
                          modifications=[(pos, ccd) for pos, ccd in s["modifications"]])
                  for s in build["segments"]],
        ligands=[LigandEntity(key=tuple(lig["key"]), comp_id=lig["comp_id"],
                              position=lig["position"])
                 for lig in build["ligands"]],
    )
    return ChainCharacterization(
        pdb=entry["pdb"], chain=entry["chain"], cif=Path(entry.get("cif", "")),
        layout=layout, result=result,
        targets=TargetSet(chains=[t["chain"] for t in build["targets"]],
                          seqs=[t["sequence"] for t in build["targets"]]),
        source_row=dict(entry.get("source", {})),
    )


def buildable_chains(manifest: Path,
                     only: list[str] | None = None) -> Iterator[tuple[dict, ChainCharacterization]]:
    """``(manifest row, chain)`` for every row a builder should look at.

    A row without a ``build`` block is skipped silently rather than raising: it is a peptide
    chain the characterization already decided against, and every builder would otherwise
    have to repeat the same two checks. A builder that wants to *report* those reads the
    rows itself.
    """
    for entry in json.loads(manifest.read_text()):
        name = f"{entry.get('pdb', '')}_{entry.get('chain', '')}"
        if only and not any(o.upper() in (entry.get("pdb", "").upper(), name.upper())
                            for o in only):
            continue
        if "build" not in entry:
            continue
        yield entry, chain_from_manifest(entry)


# --------------------------------------------------------------------------- #
# Laying a chain's entities out, the same way for every model                 #
# --------------------------------------------------------------------------- #

def seat_entities(result, layout: ChainLayout,
                  segment_ids: list, ligand_ids: list) -> dict:
    """``residue key -> (chain id, 1-based position in that entity)``.

    Every co-folding format is the same shape here -- a peptide is some number of polymer
    entities plus one entity per residue that cannot be chained inline -- so the seating is
    one rule and each model only chooses the ids. The positions come from ``layout``, which
    is the characterization's own output, so nothing is inferred from a sequence index or
    a bond's coordinates.

    This is the step both AF3 and Boltz2 previously did by arithmetic on ``label_seq_id``,
    guessing the offset between a deposition position and an index into the sequence they
    emitted. There is no offset to guess: position *i* of a segment is the *i*-th entry of
    ``seg.positions``, by construction.
    """
    by_pos = {r.label_seq_id: r for r in result.residues
              if r.is_polymer and r.label_seq_id is not None}
    where: dict = {}
    for seg, cid in zip(layout.segments, segment_ids):
        for i, pos in enumerate(seg.positions, 1):
            where[by_pos[pos].key] = (cid, i)
    for lig, cid in zip(layout.ligands, ligand_ids):
        where[lig.key] = (cid, 1)
    return where


def implicit_pairs(result, layout) -> set:
    """Residue-key pairs the model bonds itself: neighbours inside one polymer entity.

    Every model in this comparison chains a polymer entity's consecutive residues by their
    backbone without being asked. A pair that is adjacent in the *entity* but not in the
    deposition is a bond the config invents; callers check for that rather than assuming
    the layout never puts two non-neighbours side by side.
    """
    by_pos = {r.label_seq_id: r for r in result.residues
              if r.is_polymer and r.label_seq_id is not None}
    out = set()
    for seg in layout.segments:
        for a, b in zip(seg.positions, seg.positions[1:]):
            out.add(frozenset((by_pos[a].key, by_pos[b].key)))
    return out


def unbuildable_bond_keys(result) -> set:
    """The ``(residue, atom)`` end pairs of every bond ``mol_assembly`` refused to build.

    ``build.inter_bonds`` deliberately still lists these: it has to keep describing the
    chemistry the deposition declared, which is the question the bond-geometry audit asks.
    A *config* is the other question -- what the model is being asked to build -- and asking
    for a bond that would over-fill an atom is asking for something that cannot exist. So
    the builders drop them here and the audit keeps them there.

    Keyed on the atom pair, not the residue pair: 9I95-C's sulfur is bonded to two
    different carbons of the same linker residue, and only one of the two is impossible.
    """
    out = set()
    for bond, _why in (getattr(result, "unresolved_bonds", None) or []):
        out.add(frozenset(((bond.res1, bond.atom1), (bond.res2, bond.atom2))))
    return out


def cyclisation_switch_bond(result, layout, where: dict, segment_ids: list):
    """The head-to-tail bond a model's cyclisation switch would build, or ``None``.

    Boltz-2's ``cyclic: true`` and HighFold3's ``--head_to_tail=1`` do the same thing: they
    close **one declared polymer chain** from its own first residue's N to its own last
    residue's C. So the switch is only the right way to express a closure when the bond has
    exactly that shape, and "this chain is cyclised head to tail" is not enough to know it.

    The case that makes the difference is a macrocycle whose terminal residue is a component
    the CCD types ``non-polymer`` or ``peptide-like``. It cannot chain inline, so the layout
    gives it its own ligand entity, and the closure then joins two entities rather than the
    two ends of one. Flipping the switch there does two wrong things at once: the model
    builds a bond between the segment's own ends, which the structure does not have, and the
    real closure is dropped because the caller skips declaring it. 9QBS-C, 9QBT-B, 9QDU-B
    and 9EMZ-E are all this shape, and ``config_selfcheck`` reports the invented bond as an
    over-valent atom -- which is how it was found.

    Returns the bond so the caller can skip declaring exactly that one, rather than skipping
    every bond that happens to be typed ``head-to-tail``.
    """
    if len(layout.segments) != 1 or not segment_ids:
        return None
    cid, length = segment_ids[0], len(layout.segments[0].positions)
    if length < 2:
        return None
    for b in bonds_to_declare(result, layout, where):
        if result.classify(b).get("subtype") != "head-to-tail":
            continue
        seats = {where.get(b.res1), where.get(b.res2)}
        if seats == {(cid, 1), (cid, length)}:
            return b
    return None


def bonds_to_declare(result, layout, where: dict) -> list:
    """Inter-residue bonds a config has to spell out, in the mmCIF's own order.

    Everything except the ones the model makes along a chain's backbone, and except the
    ones the molecule could not hold -- see :func:`unbuildable_bond_keys`. A bond touching a
    residue that reached no entity is dropped -- there is nothing to name it with -- and the
    caller is expected to have noticed that residue is missing.
    """
    inline = implicit_pairs(result, layout)
    unbuildable = unbuildable_bond_keys(result)
    out = []
    for b in result.inter_bonds:
        if frozenset((b.res1, b.res2)) in inline:
            continue
        if frozenset(((b.res1, b.atom1), (b.res2, b.atom2))) in unbuildable:
            continue
        if b.res1 not in where or b.res2 not in where:
            continue
        out.append(b)
    return out
