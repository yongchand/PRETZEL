"""Finding the rings, and in particular the macrocycles.

A cyclic peptide's defining feature is a ring that runs through several residues, and it is
the one feature a co-folding model can get catastrophically and *silently* wrong: every
bond in the macrocycle can be within a hundredth of an angstrom of its ideal length while
the ring itself hangs open, because the model built a chain and never closed it. Bond
lengths cannot see that. It needs its own check.

Rings are found as the **smallest cycle through each bond**. For every bond in turn, the
bond is removed and the shortest remaining path between its two atoms is sought; that path
plus the bond is the smallest ring the bond belongs to. This is not a minimum cycle basis
and does not claim to be -- a fused bicyclic gives up more rings than its cycle rank -- but
it is the right answer for the question being asked, because "is this bond part of a ring
that is still closed" is asked of every bond, and the smallest ring through it is the one
whose closure that bond is responsible for.

Rings are found in the **deposition**, like everything else here, and then looked up in the
prediction. A model that failed to close a macrocycle has no such ring in its own graph, so
perceiving rings in the prediction would find nothing to report -- which is the exact
failure the check exists to catch.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .bonds import AtomRef, Bond, BondGraph

__all__ = ["Ring", "find_rings"]

#: Rings longer than this are not perceived. The cap exists so a cycle basis does not fill
#: up with enormous cycles that are not chemistry, but it has to be read against the scope
#: it is applied in: ``find_rings`` is only ever handed the *peptide*, never the receptor,
#: so there is no protein-scale cycle to guard against. Inside a peptide a disulfide plus
#: fifty residues of backbone is not a spurious ring -- it is the macrocycle, and it is the
#: thing the model was asked to build.
#:
#: At 40 the cap silently removed 122 of the 500 chains carrying a cross-link from the ring
#: check, folding them into the denominator as though they had no macrocycle: ordinary
#: stapled and disulfide-cyclised peptides needing 43-49 atoms. The benchmark's longest
#: peptide is 50 residues, so the largest macrocycle it can hold is about 150 atoms.
MAX_RING = 160


@dataclass(frozen=True)
class Ring:
    atoms: tuple[AtomRef, ...]
    bonds: tuple[Bond, ...]

    @property
    def size(self) -> int:
        return len(self.atoms)

    @property
    def residues(self) -> tuple:
        seen = []
        for key, _ in self.atoms:
            if key not in seen:
                seen.append(key)
        return tuple(seen)

    @property
    def spans(self) -> int:
        return len(self.residues)

    @property
    def is_macrocycle(self) -> bool:
        """A ring that runs through more than one residue.

        The definition is structural rather than by size on purpose. A 12-membered ring
        inside a single ligand component is looked up from that component, not predicted;
        an 11-membered ring closing three residues is the thing the model had to build.
        """
        return self.spans > 1


def _shortest_path(graph: BondGraph, start: AtomRef, goal: AtomRef,
                   banned: frozenset) -> list[AtomRef] | None:
    prev: dict[AtomRef, AtomRef | None] = {start: None}
    q = deque([(start, 0)])
    while q:
        node, depth = q.popleft()
        if depth >= MAX_RING:
            continue
        # Sorted, because ``neighbours`` is a set: without this the BFS tie-break
        # between two equal-length cycles follows per-process string hashing, and three
        # identical runs over the benchmark returned 485, 483 and 480 rings. bonds.py
        # already sorts for the same reason.
        for nb in sorted(graph.neighbours.get(node, ())):
            if frozenset((node, nb)) == banned or nb in prev:
                continue
            prev[nb] = node
            if nb == goal:
                path = [nb]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append((nb, depth + 1))
    return None


def find_rings(graph: BondGraph) -> list[Ring]:
    """The smallest ring through each bond, deduplicated by the set of bonds it contains."""
    by_pair = {frozenset(b.atoms): b for b in graph.bonds}
    seen: set[frozenset] = set()
    rings: list[Ring] = []
    for bond in graph.bonds:
        pair = frozenset(bond.atoms)
        path = _shortest_path(graph, bond.a1, bond.a2, banned=pair)
        if path is None or len(path) < 3:
            continue
        edges = frozenset(
            [pair] + [frozenset((path[i], path[i + 1])) for i in range(len(path) - 1)])
        if edges in seen:
            continue
        seen.add(edges)
        rings.append(Ring(tuple(path), tuple(by_pair[e] for e in edges if e in by_pair)))
    return sorted(rings, key=lambda r: (-r.spans, r.size))
