#!/usr/bin/env python3
"""
conformer_choice.py -- the one rule for choosing between alternate conformations.

When an atom occupies two positions in the crystal, the deposition models both, tags them
with an **altloc** letter (``A``, ``B``, ...) and gives each a fractional **occupancy**.
A covalent bond involving such an atom gets one ``_struct_conn`` record per altloc, each
with its own measured length.

Reading a chain therefore requires two conformer decisions -- which alternate's
*coordinates* to build the molecule from, and which bond *record* to believe -- and they
have to be the same decision. This module is that decision, so the two readers in
``peptide_chain_smiles.py`` cannot drift apart. They had.

What the two layers used to do, and why it was wrong
----------------------------------------------------
``load_chain_residues`` picked an atom by highest occupancy, breaking a tie on the altloc
letter with ``(occ, alt) > (best_occ, best_alt)`` -- which takes the **last** letter, so a
50/50 pair resolved to ``B``. ``_struct_conn_bonds`` took the **first record in the file**
and never looked at occupancy at all.

Measured over the 52 multi-record atom pairs in the current entry set, those two rules
pick different conformers for **29** of them: every pair whose alternates have unequal
occupancy, because the bond reader could not see the occupancies. The molecule was built
from one conformer and its bond order and connection type read from another. Nothing
failed, which is why it went unnoticed.

The rule
--------
**Highest occupancy; on a tie, no altloc first, then the earliest altloc letter.** One
sentence, applied by :func:`rank` to atoms and by :func:`follow_atoms` to bond records.

Three reasons for "earliest letter" rather than "last":

1. It is the convention the format is written to. Altloc ``A`` is the primary conformer,
   and in all 23 occupancy-tied pairs here it is also the record the depositor wrote
   first -- so the new rule agrees with the old bond reader wherever the old bond reader
   had any basis for its answer.
2. It cannot be stated as "prefer ``A``". ``9FQB`` labels its alternates ``B`` and ``D``
   with no ``A`` anywhere, so the rule has to be about ordering, not about a letter.
3. Occupancy comes first, and that is what actually changes answers. ``8G2M``'s
   Cys134-Cys194 disulfide is recorded twice: altloc ``B`` first at 37 % occupancy and
   2.189 A, then altloc ``A`` at 63 % and 2.015 A. Taking the first record took the
   minority conformer and a strained disulfide; taking the highest occupancy takes the
   majority conformer and a textbook one. ``9FQB``'s backbone amides are the same shape
   at 29.5 % versus 70.5 %.

The choice is a convention, not a chemical judgement, and for a tie it is an arbitrary
one -- so it is recorded rather than assumed. :class:`Choice` is what a caller puts in the
manifest, and ``9GRF`` shows why it is worth recording: its two glycan conformers are
exactly 50/50 at B-factors around 7.5 A^2, a genuinely two-state site in a
high-resolution structure, and their bond lengths differ by up to 0.034 A. That 0.034 A is
the size of the arbitrariness.

deps: none
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence, TypeVar

__all__ = ["RULE", "Choice", "follow_atoms", "pick", "rank"]

#: The rule in one line, for a report or a manifest field. Stated once so a write-up
#: cannot describe a rule the code does not implement -- which is how the last one went
#: wrong.
RULE = "highest occupancy; ties to no-altloc, then the earliest altloc letter"

T = TypeVar("T")


@dataclass(frozen=True)
class Choice:
    """Which conformer was taken, and whether anything was actually decided.

    ``decided_by`` is the point: ``"occupancy"`` means the data chose, ``"altloc letter"``
    means the occupancies were equal and the convention chose. A caller reporting the
    second is reporting an arbitrary pick, and should say so.
    """

    alt_id: str
    occupancy: Optional[float]
    n_candidates: int
    decided_by: str

    @property
    def is_arbitrary(self) -> bool:
        """True when the occupancies could not separate the candidates."""
        return self.n_candidates > 1 and self.decided_by == "altloc letter"

    def __str__(self) -> str:
        if self.n_candidates <= 1:
            return "no alternate conformations"
        occ = "?" if self.occupancy is None else f"{self.occupancy:.2f}"
        return (f"altloc {self.alt_id or '-'} of {self.n_candidates} "
                f"(occupancy {occ}, decided by {self.decided_by})")


def rank(occupancy: Optional[float], alt_id: Optional[str]) -> tuple[float, str]:
    """Sort key for one alternate. **The smallest key is the conformer to keep.**

    Negated occupancy so that ``min`` means "highest occupancy", and the altloc letter
    plain so that ``""`` (no altloc) sorts before ``"A"`` sorts before ``"B"``. An
    unstated occupancy ranks as 0, below any stated one: an alternate the file does not
    quantify is the one to give up first.
    """
    return (-(occupancy if occupancy is not None else 0.0), alt_id or "")


def pick(
    candidates: Sequence[T],
    occupancy_of: Callable[[T], Optional[float]],
    alt_of: Callable[[T], str],
) -> tuple[T, Choice]:
    """The candidate whose conformer wins, and a record of how it was chosen.

    Deterministic for any input order, which is the whole point -- two readers handed the
    same alternates in different orders must return the same one. Raises on an empty
    sequence rather than returning ``None``: there is no such thing as choosing among no
    conformers, and a caller that got here with nothing has a different bug.
    """
    if not candidates:
        raise ValueError("no conformers to choose between")
    best = min(candidates, key=lambda c: rank(occupancy_of(c), alt_of(c)))
    occs = {occupancy_of(c) for c in candidates}
    decided = "occupancy" if len(occs) > 1 else "altloc letter"
    if len(candidates) == 1:
        decided = "only candidate"
    return best, Choice(alt_of(best), occupancy_of(best), len(candidates), decided)


def follow_atoms(record_alts: Iterable[str], chosen_alts: Iterable[str]) -> bool:
    """Does a bond record describe the conformer the atom reader kept?

    This is how the second layer stops being a second rule. The atom reader has already
    applied :func:`rank` and knows which altloc each atom came from; a ``_struct_conn``
    record is about that same conformer when, for each partner, the record either names
    the altloc that was kept or names none at all.

    A record naming no altloc for a partner is not a mismatch -- it is the depositor
    saying the bond holds for every conformer of that atom, which is the usual encoding
    when only one of the two partners is disordered. 30 of this set's 52 multi-record
    pairs are that shape.
    """
    chosen = list(chosen_alts)
    for i, a in enumerate(record_alts):
        if a and i < len(chosen) and a != chosen[i]:
            return False
    return True
