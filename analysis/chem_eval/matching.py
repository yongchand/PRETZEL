"""Finding, in a prediction, the atoms a deposited bond joins.

Every number these evaluators report is a comparison between two structures, so the whole
exercise rests on knowing which predicted atom is which deposited atom. That is not free.
The models seat the same peptide in visibly different ways -- AlphaFold3, HighFold3, Boltz2
and Protenix's ``seq`` encoding split it across a polymer chain per segment plus one chain
per non-standard residue, all with the CCD names intact, while Protenix's ``smiles``
encoding collapses the entire peptide into a single ligand whose atoms are named in SMILES
order and carry no residue identity at all.

Two matchers, then, and the report always says which one ran:

**By residue** (the four name-preserving layouts). The receptor is identified by sequence
similarity to the deposition's other chains and set aside; what remains is the peptide.
Deposited residues are then paired with predicted ones of the same component id, in order.
Order is the assumption doing the work here -- it holds because every config was generated
by walking the deposited chain -- and it is *checked* rather than trusted: the matcher
reports what fraction of the deposition's own inter-residue bonds come back within 0.3 A
under the pairing it chose, and a chain where that fraction is low has a bad match, not a
bad model.

**By graph** (the SMILES layout). The deposited peptide's heavy-atom graph is matched into
the predicted ligand's as a subgraph, elements and connectivity only. A symmetric fragment
-- the two ortho carbons of a phenyl, the two oxygens of a carboxylate -- admits several
equally valid matches, so the matcher enumerates them and keeps the one that best
reproduces the deposition's own bond lengths. Any of them would give the same answer for a
bond length; picking deliberately matters for the torsions, where two automorphic atoms sit
on opposite sides of a ring.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np

from .bonds import AtomRef, BondGraph
from .structure import Residue, ResidueKey, Structure

__all__ = ["Match", "match_by_residue", "match_by_graph", "match", "RECEPTOR_IDENTITY"]

#: How similar a predicted chain's residue sequence must be to one of the deposition's
#: non-peptide chains before it is set aside as receptor. 0.80 is well clear of both
#: outcomes in practice: a receptor chain scores above 0.95 even when the config used a
#: longer construct than the deposition observed, and a peptide chain scores near zero.
RECEPTOR_IDENTITY = 0.80

#: Shortest chain that can be receptor. Below this, sequence similarity is noise.
RECEPTOR_MIN_RESIDUES = 15

#: How much of a candidate receptor chain must line up as one uninterrupted run. Half is
#: far above what a peptide can reach by coincidence and far below what a receptor loses to
#: a construct's insertions.
RECEPTOR_RUN = 0.50

#: A deposited inter-residue bond counts as reproduced, for the purpose of grading the
#: match itself, if the paired atoms come back this close to their deposited separation.
MATCH_CHECK_A = 0.30


@dataclass
class Match:
    """A mapping from deposited atoms to predicted ones, and how much to trust it."""
    how: str                                  # "residue" | "graph" | "none"
    atoms: dict[AtomRef, np.ndarray] = field(default_factory=dict)
    residues: dict[ResidueKey, ResidueKey] = field(default_factory=dict)
    unmatched_residues: list[str] = field(default_factory=list)
    unmatched_atoms: list[str] = field(default_factory=list)
    note: str = ""
    #: Fraction of deposited inter-residue bonds reproduced within MATCH_CHECK_A. Not a
    #: score for the model -- a score for this mapping.
    bond_recovery: float = float("nan")

    def xyz(self, ref: AtomRef):
        return self.atoms.get(ref)

    @property
    def ok(self) -> bool:
        return bool(self.atoms)


# --------------------------------------------------------------------------- #
# Deciding which predicted residues are the peptide                           #
# --------------------------------------------------------------------------- #

def _chain_sequences(residues: list[Residue]) -> dict[str, list[str]]:
    seqs: dict[str, list[str]] = defaultdict(list)
    for r in sorted(residues, key=lambda r: r.index):
        seqs[r.chain].append(r.comp_id)
    return seqs


def _identity(a: list[str], b: list[str]) -> tuple[float, float]:
    """How much of the shorter sequence lines up with the longer one: in total, and in a run.

    Normalised by the shorter length rather than by the pair, because a config routinely
    hands the model a longer construct than the deposition observed -- 10SB's receptor is
    284 residues in the crystal and 308 in every config -- and the symmetric ratio scores
    that perfect correspondence at 0.96 while a genuinely different chain scores similarly.
    Normalising by the shorter side puts the first at 1.00.

    Two numbers, not one, and the second is the one that stops a disaster. Total matched
    length alone says a 17-residue peptide of ordinary amino acids is 82% identical to a
    609-residue receptor, because ALA and SER and LEU occur often enough in any protein
    that a short peptide can be assembled out of scraps of it. That misfiling cost 61 chains
    of this benchmark their entire evaluation: the peptide was removed as receptor, nothing
    recognisable was left, and the match was reported as impossible. The longest single
    block is immune to it -- a real receptor reproduces its deposited chain as one long run,
    where scraps stay scraps.

    ``autojunk`` is off, and it has to be. SequenceMatcher's default heuristic treats any
    element occurring in more than 1% of a sequence longer than 200 as junk, which for a
    300-residue protein is every common amino acid; with it on, a receptor chain matched
    against its own deposited sequence scores 0.06.
    """
    if not a or not b:
        return 0.0, 0.0
    sm = SequenceMatcher(None, a, b, autojunk=False)
    blocks = sm.get_matching_blocks()
    shorter = min(len(a), len(b))
    total = sum(block.size for block in blocks) / shorter
    longest = max((block.size for block in blocks), default=0) / shorter
    return total, longest


def _other_chains(gt: Structure, gt_chain: str) -> dict[str, list[str]]:
    """The deposition's chains that are genuinely not this peptide.

    A sister copy of the peptide is not receptor, and treating it as one is a trap that
    silently deletes the answer. 8BN1 deposits the same 19-residue peptide in chains C and
    D; evaluating chain C, chain D looks like just another chain to align against, the
    predicted peptide matches it perfectly, and the peptide is removed from the prediction
    as though it were the protein it was folded against. Eighteen chains of this benchmark
    failed exactly that way. So anything closely resembling the peptide is excluded from
    the receptor reference set before any comparison is made.
    """
    peptide = [r.comp_id for r in sorted((r for r in gt.residues if r.chain == gt_chain),
                                         key=lambda r: r.index)]
    out = {}
    for chain, seq in _chain_sequences(
            [r for r in gt.residues if r.chain != gt_chain]).items():
        total, longest = _identity(seq, peptide)
        if total >= RECEPTOR_IDENTITY and longest >= RECEPTOR_RUN:
            continue                       # a second copy of the peptide, not receptor
        out[chain] = seq
    return out


def receptor_chains(gt: Structure, gt_chain: str, pred: Structure) -> set[str]:
    """Predicted chains that reproduce one of the deposition's non-peptide chains."""
    gt_seqs = list(_other_chains(gt, gt_chain).values())
    if not gt_seqs:
        return set()
    anchors = _anchor_comps(gt, gt_chain)
    out = set()
    for chain, seq in _chain_sequences(pred.residues).items():
        if len(seq) < RECEPTOR_MIN_RESIDUES:
            continue
        if anchors and any(c in anchors for c in seq):
            continue          # carries a component only the peptide has: not the receptor
        scores = [_identity(seq, g) for g in gt_seqs]
        if any(total >= RECEPTOR_IDENTITY and longest >= RECEPTOR_RUN
               for total, longest in scores):
            out.add(chain)
    return out


def _anchor_comps(gt: Structure, gt_chain: str) -> set[str]:
    """Components that occur in the peptide and nowhere else in the deposition.

    A modified residue, a capping group, a macrocyclising scaffold -- the parts of a
    peptide that cannot be confused with the receptor. Whichever predicted chains contain
    one of these are certainly peptide, which is what makes them useful as a fallback when
    sequence similarity fails to identify the receptor.
    """
    here = {r.comp_id for r in gt.residues if r.chain == gt_chain}
    elsewhere = {c for seq in _other_chains(gt, gt_chain).values() for c in seq}
    return here - elsewhere


def peptide_candidates(gt: Structure, gt_chain: str, pred: Structure) -> list[Residue]:
    """The predicted residues that are the peptide rather than what it was folded against.

    Sequence similarity removes the receptor and is enough on its own for every layout in
    the benchmark. The anchor pass behind it is insurance for the case it cannot cover -- a
    receptor the config rebuilt so heavily that it no longer aligns to the deposition -- and
    it only ever narrows the set, never widens it, so a peptide residue cannot be
    introduced by it.
    """
    drop = receptor_chains(gt, gt_chain, pred)
    kept = [r for r in sorted(pred.residues, key=lambda r: r.index) if r.chain not in drop]
    if not kept:
        # Removing the receptor removed everything, so the removal was wrong. Better to
        # hand back the whole prediction and let the matcher sort it out than to report a
        # chain as unevaluable.
        return sorted(pred.residues, key=lambda r: r.index)

    n_peptide = sum(1 for r in gt.residues if r.chain == gt_chain)
    if len(kept) <= 3 * n_peptide:
        return kept
    anchors = _anchor_comps(gt, gt_chain)
    if not anchors:
        return kept
    anchored = {r.chain for r in kept if r.comp_id in anchors}
    lengths = _chain_sequences(kept)
    keep_chains = anchored | {c for c, seq in lengths.items()
                              if len(seq) <= n_peptide + 5}
    narrowed = [r for r in kept if r.chain in keep_chains]
    return narrowed or kept


# --------------------------------------------------------------------------- #
# Matcher 1: by residue                                                       #
# --------------------------------------------------------------------------- #

def match_by_residue(graph: BondGraph, gt: Structure, gt_chain: str,
                     pred: Structure) -> Match:
    gt_residues = sorted(graph.residues, key=lambda r: r.index)
    candidates = peptide_candidates(gt, gt_chain, pred)

    by_comp: dict[str, list[Residue]] = defaultdict(list)
    for r in candidates:
        by_comp[r.comp_id].append(r)
    cursor: dict[str, int] = defaultdict(int)

    m = Match(how="residue")
    for r in gt_residues:
        pool = by_comp.get(r.comp_id, [])
        i = cursor[r.comp_id]
        if i >= len(pool):
            m.unmatched_residues.append(r.label)
            continue
        cursor[r.comp_id] += 1
        target = pool[i]
        m.residues[r.key] = target.key
        for name in r.atoms:
            got = target.atoms.get(name)
            if got is None:
                m.unmatched_atoms.append(f"{r.label}.{name}")
            else:
                m.atoms[(r.key, name)] = got.xyz
    extra = len(candidates) - len(m.residues)
    m.note = (f"{len(m.residues)}/{len(gt_residues)} residues paired by component id"
              + (f"; {extra} predicted residue(s) left over" if extra > 0 else ""))
    return m


# --------------------------------------------------------------------------- #
# Matcher 2: by graph                                                         #
# --------------------------------------------------------------------------- #

def _rdkit_mol(refs: list[AtomRef], elements: list[str],
               edges: list[tuple[int, int]]):
    from rdkit import Chem
    mol = Chem.RWMol()
    for el in elements:
        a = Chem.Atom(0)
        try:
            a.SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(el.capitalize()))
        except Exception:                                          # noqa: BLE001
            a.SetAtomicNum(0)
        a.SetNoImplicit(True)
        mol.AddAtom(a)
    for i, j in edges:
        if mol.GetBondBetweenAtoms(i, j) is None:
            mol.AddBond(i, j, Chem.BondType.SINGLE)
    m = mol.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m


def match_by_graph(graph: BondGraph, pred: Structure, pred_residues: list[Residue],
                   max_matches: int = 2000) -> Match:
    """Map the deposited peptide onto a predicted ligand by heavy-atom connectivity alone."""
    try:
        from rdkit import Chem                                     # noqa: F401
    except ImportError:
        return Match(how="none", note="graph matching needs rdkit, which is not installed")

    gt_refs: list[AtomRef] = []
    for r in sorted(graph.residues, key=lambda r: r.index):
        for name in sorted(r.atoms):
            gt_refs.append((r.key, name))
    gt_index = {ref: i for i, ref in enumerate(gt_refs)}
    gt_mol = _rdkit_mol(gt_refs, [graph.element(r) for r in gt_refs],
                        [(gt_index[b.a1], gt_index[b.a2]) for b in graph.bonds])

    # The prediction's own connectivity, perceived the same way.
    pred_graph = BondGraph(pred, pred_residues)
    pred_refs: list[AtomRef] = []
    for r in sorted(pred_residues, key=lambda r: r.index):
        for name in sorted(r.atoms):
            pred_refs.append((r.key, name))
    pred_index = {ref: i for i, ref in enumerate(pred_refs)}
    pred_mol = _rdkit_mol(pred_refs, [pred_graph.element(r) for r in pred_refs],
                          [(pred_index[b.a1], pred_index[b.a2]) for b in pred_graph.bonds])

    hits = pred_mol.GetSubstructMatches(gt_mol, uniquify=False, useChirality=False,
                                        maxMatches=max_matches)
    partial = ""
    if not hits:
        # The prediction is missing atoms the deposition has, so nothing contains the whole
        # peptide and exact subgraph matching has nothing to return. Fall back to the
        # largest fragment the two agree on: a prediction four atoms short of the
        # deposition still has 100 atoms worth of geometry that can be measured, and
        # reporting the chain as unevaluable throws all of it away. The atoms outside the
        # common fragment are counted and named as unmatched rather than quietly ignored.
        common, gt_mol_sub = _mcs_submatch(gt_mol, pred_mol)
        if common is None:
            return Match(how="none",
                         note=f"no subgraph of the {pred_mol.GetNumAtoms()}-atom prediction "
                              f"matches the {gt_mol.GetNumAtoms()}-atom deposited peptide, "
                              f"and no common fragment either")
        gt_hits, hits = common
        gt_refs = [gt_refs[i] for i in gt_hits]
        gt_index = {ref: i for i, ref in enumerate(gt_refs)}
        partial = (f"; partial — the prediction is missing "
                   f"{gt_mol.GetNumAtoms() - len(gt_refs)} atom(s) the deposition has, so "
                   f"the largest common fragment was used")

    # Several matches means a symmetric fragment. Keep the one that best reproduces the
    # deposition's own bond lengths -- for a bond length any of them would do, but the
    # torsions in the advanced check are sensitive to which side of a ring an atom is on.
    def cost(hit) -> float:
        total = 0.0
        for b in graph.bonds:
            if b.a1 not in gt_index or b.a2 not in gt_index:
                continue                    # outside the common fragment
            p = pred_refs[hit[gt_index[b.a1]]]
            q = pred_refs[hit[gt_index[b.a2]]]
            d = float(np.linalg.norm(pred_graph.xyz(p) - pred_graph.xyz(q)))
            total += abs(d - b.length)
        return total

    best = min(hits, key=cost) if len(hits) > 1 else hits[0]
    m = Match(how="graph")
    for ref, target in zip(gt_refs, best):
        m.atoms[ref] = pred_graph.xyz(pred_refs[target])
    m.unmatched_atoms = [f"{graph.residue(r).label}.{r[1]}"
                         for r in gt_index if r not in m.atoms]
    m.note = (f"{len(m.atoms)} atoms mapped by subgraph isomorphism"
              + (f"; {len(hits)} symmetry-equivalent mappings, kept the one closest to the "
                 f"deposited bond lengths" if len(hits) > 1 else "") + partial)
    return m


# --------------------------------------------------------------------------- #

def _mcs_submatch(gt_mol, pred_mol, timeout: int = 20):
    """The largest fragment the two molecules share, as (gt atom indices, pred matches)."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    res = rdFMCS.FindMCS([gt_mol, pred_mol], timeout=timeout,
                         atomCompare=rdFMCS.AtomCompare.CompareElements,
                         bondCompare=rdFMCS.BondCompare.CompareAny,
                         ringMatchesRingOnly=False, completeRingsOnly=False)
    if res.canceled and not res.smartsString:
        return None, None
    query = Chem.MolFromSmarts(res.smartsString) if res.smartsString else None
    if query is None:
        return None, None
    gt_hit = gt_mol.GetSubstructMatch(query)
    pred_hits = pred_mol.GetSubstructMatches(query, uniquify=False, maxMatches=2000)
    if not gt_hit or not pred_hits:
        return None, None
    return (gt_hit, pred_hits), query


def grade(match: Match, graph: BondGraph) -> Match:
    """How much of the deposition's own bonding survives the mapping. See Match.bond_recovery."""
    inter = graph.inter_bonds
    if not inter or not match.ok:
        return match
    good = 0
    for b in inter:
        p, q = match.xyz(b.a1), match.xyz(b.a2)
        if p is None or q is None:
            continue
        if abs(float(np.linalg.norm(p - q)) - b.length) <= MATCH_CHECK_A:
            good += 1
    match.bond_recovery = good / len(inter)
    return match


def match(graph: BondGraph, gt: Structure, gt_chain: str, pred: Structure) -> Match:
    """Residue matching where the names survived, graph matching where they did not."""
    candidates = peptide_candidates(gt, gt_chain, pred)
    if not candidates:
        return Match(how="none", note="no predicted residues left after removing the receptor")

    gt_comps = {r.comp_id for r in graph.residues}
    shared = sum(1 for r in candidates if r.comp_id in gt_comps)
    if shared >= max(1, len(graph.residues) // 2):
        return grade(match_by_residue(graph, gt, gt_chain, pred), graph)
    return grade(match_by_graph(graph, pred, candidates), graph)
