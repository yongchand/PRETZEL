#!/usr/bin/env python3
"""
edge_cases.py -- every chain that needs special treatment, tier by tier.

This file is both the catalogue and the handler, in one piece, deliberately: it is the
artefact the paper's edge-case section is written from, so it has to be readable start to
finish. Read it top to bottom and you have read every special case in the benchmark and
what was done about each.

How it fits together
--------------------
Three layers, and keeping them apart is what stops a warning string from becoming a
finding:

1. **The readers observe.** ``mmcif_reading`` emits an :class:`~mmcif_reading.
   peptide_chain_smiles.Observation` -- a stable ``kind``, a sentence, and the numbers --
   whenever it notices something. It never assigns a tier. That matters because the three
   mechanisms behind an over-subscribed atom look identical in a log, and a regex over log
   lines would tag all three the same way.
2. **This catalogue classifies.** :data:`CATALOGUE` maps each ``kind`` to a tier, a
   description and a default action. Nothing here inspects a structure.
3. **``edge_case_decisions.yaml`` decides the rest.** A case the catalogue cannot settle
   on its own -- a per-chain judgement, an exclusion, a one-atom repair -- is named there
   as data, with its reason and the date it was decided. That file is what a reviewer reads
   to see every judgement in one place.

The tiers, and what the ranking means
-------------------------------------
The tiers are ordered by **how much judgement each needs**, not by how often they occur:

Tier 1
    Encoding conventions. The deposition is correct and using the format as intended; we
    only have to read it the same way everywhere. Common, mechanical, no debate.
Tier 2
    The deposition is complete, its label is not. The atom is already valence-satisfied by
    the atoms that were modelled; the residue or component *label* names atoms the
    chemistry does not have. Uncommon, resolvable, uncontroversial.
Tier 3
    Impossible chemistry, and the evidence picks a winner. The deposition asserts something
    that cannot exist, and the geometry says clearly enough which part to keep.
Tier 4
    Genuinely unresolvable. The geometry does not decide, and no external source settles
    it. These are named per-chain decisions, recorded as data.

**The tiers below are what we have seen, not what exists.** A larger entry set will bring
cases that fit none of them. When one appears: characterise it before classifying it,
assign a tier by how much judgement it needs, add it to the catalogue with its evidence,
and if it needs a per-chain call put that in the YAML. A new tier is fine. Silently forcing
a new case into an existing tier is not.

deps: pyyaml
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import yaml

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import log

__all__ = [
    "ACTIONS",
    "CATALOGUE",
    "DECISIONS_PATH",
    "EDGE_CASE_CSV_COLUMNS",
    "CatalogueEntry",
    "EdgeCase",
    "classify",
    "load_decisions",
    "write_csv",
]

#: Where the per-chain judgements live.
#:
#: Overridable with ``PRETZEL_DECISIONS`` because these are **data about one entry set**,
#: not code: a different set brings different chains and wants its own decisions beside its
#: own configs, where they travel with the run that used them. The copy beside this file is
#: the fallback and the one the tests read.
DECISIONS_PATH = Path(os.environ.get(
    "PRETZEL_DECISIONS", Path(__file__).with_name("edge_case_decisions.yaml")))

#: What was done about a case. The point of this column is to answer one question at a
#: glance -- **is the config this chain gets still a faithful description of the
#: deposition?** -- so the values say what happened rather than how loudly.
#:
#: The previous vocabulary was ``handled`` / ``reported`` / ``excluded``, and ``reported``
#: could not answer that question: it was used both for a case the pipeline resolved by
#: dropping the unsupported part (a symmetry bond skipped, an unbonded fragment removed)
#: and for one where nothing was done at all. Reading "unfixed cases stayed out of the
#: configs" off that column was impossible; every row had to be checked by hand.
#:
#: The last two are the ones that carry the policy, and
#: ``test_only_resolved_edge_cases_reach_the_configs`` enforces it: a chain carrying
#: either **must not** have a ``build`` block, so no builder writes a config for it.
ACTIONS = (
    "repaired",    # the pipeline corrected it; the config describes the deposition
    "dropped",     # the unsupported part was removed and the removal recorded; what is
                   # left is accurate, and the chain stays
    "noted",       # nothing was done and nothing needed to be; a caveat on a config that
                   # is faithful anyway
    "unresolved",  # the config would misdescribe the deposition -> the chain is excluded
    "excluded",    # the chain left the benchmark
)

#: The two actions that mean "this chain must not reach a builder". Named once, so the
#: policy statement and the test that enforces it cannot drift apart.
ACTIONS_THAT_EXCLUDE = ("unresolved", "excluded")

#: Columns of ``edge_cases.csv``, in order. The three readable ones first, then the
#: machine-readable ones -- this is the table the paper's edge-case section is built from,
#: and the first thing to look at when a count changes between runs.
EDGE_CASE_CSV_COLUMNS = ("pdb_id", "chain", "note", "tier", "kind", "action")


@dataclass(frozen=True)
class CatalogueEntry:
    """One kind of edge case: its tier, what it is, and what is done about it."""

    kind: str
    tier: int
    what: str
    resolution: str
    action: str = "handled"

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"{self.kind}: action {self.action!r} not in {ACTIONS}")
        if self.tier not in (1, 2, 3, 4):
            raise ValueError(f"{self.kind}: tier {self.tier} is not 1-4")


# ======================================================================================
# Tier 1 -- encoding conventions. Common, mechanical, no debate.
# ======================================================================================

_TIER_1 = [
    CatalogueEntry(
        kind="altloc_bond_records",
        tier=1,
        what="one _struct_conn record per alternate conformation of one bond, which is the "
             "correct encoding and not a duplicate: the records differ in "
             "pdbx_ptnr{1,2}_label_alt_id and each carries its own measured length",
        resolution="collapsed to one bond per atom pair, keeping the record for the "
                   "conformer the atom reader kept. One rule in "
                   "modules/mmcif_reading/conformer_choice.py, called by both layers -- they used "
                   "to decide independently and disagreed on 29 of the 52 pairs here",
        action="repaired",
    ),
    CatalogueEntry(
        kind="altloc_bond_record_out_of_order",
        tier=1,
        what="the same thing, in an entry that writes the discarded conformer's record "
             "first, so file order and the conformer rule disagree. 8G2M writes altloc B "
             "first at 37 % occupancy and 2.189 A ahead of altloc A at 63 % and 2.015 A; "
             "9FQB labels its alternates B and D with no A at all",
        resolution="same rule; the later record wins when it is the one describing the "
                   "conformer the molecule was built from. Recorded separately because it "
                   "is the case where 'take the first record' gave the wrong answer",
        action="repaired",
    ),
    CatalogueEntry(
        kind="altloc_atoms",
        tier=1,
        what="atoms modelled in more than one conformation, so one has to be chosen before "
             "the molecule can be built",
        resolution="highest occupancy; on a tie, no altloc first then the earliest altloc "
                   "letter. On an exact tie this is a convention rather than a chemical "
                   "judgement, so the chosen letter is recorded",
        action="repaired",
    ),
    CatalogueEntry(
        kind="microheterogeneity",
        tier=1,
        what="one residue site modelled as two different components, each with its own "
             "label_comp_id and partial occupancy",
        resolution="the component with the greater summed occupancy wins, and the losing "
                   "component's atoms go with it -- a name the winning CCD does not define "
                   "cannot be placed",
        action="repaired",
    ),
    CatalogueEntry(
        kind="alternative_components",
        tier=1,
        what="a fourth way of writing a disordered site, and the one the first three rules "
             "cannot see: the deposition gives each alternative its own component id and "
             "its own label_asym chain, so only the altloc letter and the occupancies say "
             "they are alternatives. 8QOO-B models one ligand site as WH8 in label chain F "
             "at altloc A and occupancy 0.34 and WGN in label chain G at altloc B and 0.67, "
             "with atoms as close as 0.10 A",
        resolution="collapsed by the same conformer rule as everything else, because the "
                   "deposition already said which alternative is the major one. Not "
                   "cosmetic: left alone, the distance-bond detector welds two residues "
                   "0.1 A apart together, which produced 18 impossible bonds and 20 "
                   "over-valent atoms on that one chain -- more than every genuine "
                   "over-valence case in the benchmark combined",
        action="repaired",
    ),
    CatalogueEntry(
        kind="leaving_atoms",
        tier=1,
        what="the CCD's leaving-atom convention: when two components link, atoms at the "
             "junction are displaced rather than kept",
        resolution="the existing _make_room tier order in modules/mmcif_reading/mol_assembly.py, "
                   "which prefers a leaving atom, then a hydrogen, then a hydroxyl",
        action="repaired",
    ),
    CatalogueEntry(
        kind="symmetry_generated_bond",
        tier=1,
        what="a _struct_conn record that crosses a symmetry operation, joining the molecule "
             "to a periodic image of itself rather than to itself",
        resolution="skipped and reported. This benchmark characterises the asymmetric unit, "
                   "so a bond to a lattice neighbour is not part of the molecule",
        action="dropped",
    ),
    CatalogueEntry(
        kind="perceived_connectivity",
        tier=1,
        what="a residue whose CCD entry was unavailable, so its internal bond orders were "
             "perceived from interatomic distances instead of read",
        resolution="built from coordinates and flagged, because a perceived double bond is "
                   "a guess and any stereochemistry derived from it inherits that",
        action="noted",
    ),
    CatalogueEntry(
        kind="ccd_component_missing",
        tier=1,
        what="components.cif defines no entry for a component the deposition uses, usually "
             "because the local copy predates the entry",
        resolution="reported, with the component named, so a stale CCD is distinguishable "
                   "from a genuinely novel monomer",
        action="noted",
    ),
]

# ======================================================================================
# Tier 2 -- the deposition is complete, its label is not.
# ======================================================================================

_TIER_2 = [
    CatalogueEntry(
        kind="amide_conflates_cap_and_closure",
        tier=2,
        what="not a chain but a typing defect in our own reader, and it reached 285 of the "
             "329 chains. The 'amide' bond subtype was given both to a terminal cap "
             "(29QJ-D's ACE@1.C-GLU@2.N acetyl) and to a genuine macrocyclising amide, so "
             "nothing downstream could tell 'cyclised head to tail' from 'acetylated at "
             "the N terminus'",
        resolution="the typing is split. A bond that lies on a ring of the residue graph "
                   "can cyclise; one that does not cannot, whatever its atoms are. So "
                   "'amide' became 'macrocycle amide' (on a ring), 'n-terminal cap' and "
                   "'c-terminal cap' (pendant, dead end, at an end of the sequence) and "
                   "'chain amide' (pendant, continues the chain). Only head-to-tail and "
                   "the disulfides feed the collapsed cyclization class",
        action="repaired",
    ),
    CatalogueEntry(
        kind="label_overstates_chemistry",
        tier=2,
        what="the deposited atom's valence is already full using only the atoms that were "
             "modelled, and the component the config names has further heavy atoms bonded "
             "to that atom. The deposition is right and complete; the label overstates. "
             "7Y99-B's SEQRES alanine at position 1 is modelled as C and O only, at "
             "B ~ 16 A^2 -- an acyl group joining the linker to Pro3's nitrogen, not an "
             "alanine. 7YA5-B's JFF names 32 heavy atoms and 16 are modelled",
        resolution="per-chain, in edge_case_decisions.yaml: express the position as the "
                   "entity it is, or record that the config asks for a bond the complete "
                   "component cannot carry. Detected from the deposition and the CCD "
                   "together, which is the only way to see it",
        action="unresolved",
    ),
    CatalogueEntry(
        kind="detached_fragment",
        tier=2,
        what="a residue filed under the peptide's auth chain with no bond to it, deposited "
             "or inferable. 8WTW-B's C-terminal NH2 cap is modelled 3.26 A from the chain "
             "with no _struct_conn record, so the coordinates are in the file and the "
             "connection is not",
        resolution="the fragment is dropped and recorded. Inventing the missing bond would "
                   "put chemistry in the benchmark the deposition does not support",
        action="dropped",
    ),
    CatalogueEntry(
        kind="smiles_disconnected",
        tier=2,
        what="the assembled molecule is more than one connected fragment, so no single "
             "SMILES describes it -- the downstream consequence of detached_fragment",
        resolution="only the encodings that need one connected molecule are skipped; the "
                   "sequence encodings are unaffected, so the chain stays in the benchmark",
        action="dropped",
    ),
    CatalogueEntry(
        kind="contradictory_bond_records",
        tier=2,
        what="the same atom pair declared twice with different bond orders or connection "
             "types, in the same conformer, so the conformer rule cannot arbitrate",
        resolution="the first record is kept and the contradiction reported. A second "
                   "statement that disagrees is a contradiction in the deposition rather "
                   "than extra information",
        action="dropped",
    ),
    CatalogueEntry(
        kind="crystal_packing",
        tier=2,
        what="the entry is several copies of one simple complex rather than one "
             "complicated oligomer, so a peptide appears to bind several receptor chains "
             "when it is really brushing chains of a neighbouring copy. 9PUZ reads "
             "G->[A,B,C] for what is three copies of a 1:1 complex",
        resolution="the repeating unit is detected, the true partner resolved from "
                   "interface size rather than from the boolean edge list, and "
                   "target_chains overwritten. 24HR, already a clean perfect matching "
                   "across four copies, is left alone",
        action="repaired",
    ),
]

# ======================================================================================
# Tier 3 -- impossible chemistry, and the evidence picks a winner.
# ======================================================================================

_TIER_3 = [
    CatalogueEntry(
        kind="overvalent_atom",
        tier=3,
        what="an atom asked to hold more bonds than its element can, with nothing left to "
             "displace. Always a defect in the inputs: two sources both claiming the same "
             "valence slot. In every case here it is a poorly ordered sulfur -- B-factor "
             "115-155 A^2 -- sitting at bonding distance from more partners than it can "
             "bond to, which is a recurring pattern in stapled peptides rather than a "
             "one-off",
        resolution="valence is checked before a bond is committed, whether the bond was "
                   "declared or inferred, and the rejected bond is recorded in "
                   "build.unresolved_bonds rather than warned about. Which bond survives "
                   "is decided by modules/mmcif_reading/bond_limits.rank_bond_evidence -- see "
                   "Tier 4 for what happens when that cannot decide",
        action="repaired",
    ),
    CatalogueEntry(
        kind="bond_not_applied",
        tier=3,
        what="a declared or inferred bond that could not be added to the molecule, with the "
             "reason recorded. Usually the losing side of an overvalent_atom",
        resolution="recorded per bond, so an audit can tell a bond the deposition never "
                   "declared from one we refused",
        action="dropped",
    ),
]

# ======================================================================================
# Tier 4 -- genuinely unresolvable. Named per-chain decisions, as data.
# ======================================================================================

_TIER_4 = [
    CatalogueEntry(
        kind="unresolvable_bond_choice",
        tier=4,
        what="an over-subscribed atom whose candidate bonds the geometry cannot separate: "
             "every candidate is inside the bond type's band, or none is, and the margin "
             "between the best two is below the threshold in "
             "modules/mmcif_reading/bond_limits.MIN_EVIDENCE_MARGIN_A. Promoted here from Tier 3 "
             "rather than decided by a coin flip",
        resolution="a named decision in edge_case_decisions.yaml -- exclude the chain, or "
                   "keep one candidate with 'arbitrary, margin below threshold' recorded "
                   "against it",
        action="unresolved",
    ),
    CatalogueEntry(
        kind="excluded_by_decision",
        tier=4,
        what="a chain removed from the benchmark by a recorded judgement rather than by a "
             "rule. 9L6B-C is the case: four cysteines in a CxC...CC redox-active motif, "
             "three sulfurs mutually 2.01-2.05 A apart inside a 1.18 A sphere at "
             "B ~ 120 A^2, which is one blob of density modelled three times; all three "
             "pairings sit inside the S-S band within 0.035 A and no paper is available",
        resolution="the chain leaves the benchmark, with the reason and the date in the "
                   "YAML. A changed count shows up here rather than as a mystery",
        action="excluded",
    ),
]

#: Every kind the pipeline can emit, keyed by ``kind``. Built from the four tier lists so
#: that the file's reading order and its data are the same thing.
CATALOGUE: Dict[str, CatalogueEntry] = {
    e.kind: e for e in (*_TIER_1, *_TIER_2, *_TIER_3, *_TIER_4)
}


# ======================================================================================
# One flagged chain
# ======================================================================================


@dataclass
class EdgeCase:
    """One edge case on one chain: what the catalogue says, plus what was seen here."""

    pdb_id: str
    chain: str
    kind: str
    tier: int
    #: the specific sentence for this chain, from the reader's observation
    detail: str
    action: str
    #: set when edge_case_decisions.yaml named this chain
    decision: Optional[str] = None
    data: Dict[str, str] = field(default_factory=dict)

    @property
    def note(self) -> str:
        """One human sentence, for the CSV's readable column."""
        if self.decision:
            return f"{self.detail} [decided: {self.decision}]"
        return self.detail

    def as_manifest_entry(self) -> Dict[str, object]:
        """The per-chain manifest shape: ``{tier, kind, detail, action}``.

        An empty ``edge_cases`` list means an ordinary chain, and that is what keeps the
        regular manifest-to-config path clean: a builder needs no special knowledge,
        because a chain that needs special treatment says so.
        """
        out: Dict[str, object] = {
            "tier": self.tier,
            "kind": self.kind,
            "detail": self.detail,
            "action": self.action,
        }
        if self.decision:
            out["decision"] = self.decision
        if self.data:
            out["data"] = dict(self.data)
        return out

    def as_csv_row(self) -> Dict[str, object]:
        return {
            "pdb_id": self.pdb_id,
            "chain": self.chain,
            "note": self.note,
            "tier": self.tier,
            "kind": self.kind,
            "action": self.action,
        }


# ======================================================================================
# Classifying, and the decisions file
# ======================================================================================


def load_decisions(path: Optional[Path] = None) -> Dict[str, dict]:
    """Read ``edge_case_decisions.yaml``, keyed by ``"{PDB}_{CHAIN}"``.

    An absent file is not an error -- a fresh entry set has no decisions yet -- but an
    unparseable one is, because silently running with no decisions would put an excluded
    chain back in the benchmark.
    """
    path = path or DECISIONS_PATH
    if not path.exists():
        return {}
    loaded = yaml.safe_load(path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected a mapping of chain -> decision")
    for key, body in loaded.items():
        if not isinstance(body, dict) or "decision" not in body:
            raise ValueError(f"{path}: {key} has no 'decision' field")
        if "applied" not in body:
            raise ValueError(
                f"{path}: {key} has no 'applied' field. Every decision has to say whether "
                f"the code performs it. A decision file that reads as though a repair is "
                f"in place when it is not is worse than no decision file.")
    return loaded


def classify(
    pdb_id: str,
    chain: str,
    observations: Iterable,
    decisions: Optional[Dict[str, dict]] = None,
) -> List[EdgeCase]:
    """Turn one chain's reader observations into catalogued edge cases.

    An observation whose ``kind`` the catalogue does not know is **not** dropped and not
    guessed at: it comes back as tier 0 with ``action="reported"``, which is deliberately
    invalid as a tier so it shows up as a number nobody chose. That is the signal to
    characterise the new case and add it to the catalogue -- the alternative, quietly
    filing it under the nearest existing kind, is the failure this whole file exists to
    prevent.
    """
    decisions = decisions if decisions is not None else {}
    named = decisions.get(f"{pdb_id.upper()}_{chain}", {})
    out: List[EdgeCase] = []

    for obs in observations:
        entry = CATALOGUE.get(obs.kind)
        if entry is None:
            out.append(EdgeCase(
                pdb_id=pdb_id, chain=chain, kind=obs.kind, tier=0,
                detail=f"NOT IN THE CATALOGUE: {obs.detail}", action="unresolved",
                data=dict(obs.data)))
            continue

        # Two kinds default to ``unresolved`` in the catalogue -- the conservative reading,
        # because a chain whose config would misdescribe the deposition has to leave the
        # set unless something says otherwise. Two things say otherwise, and both are
        # evidence rather than assertion:
        data = dict(obs.data)
        action = entry.action
        if action == "unresolved":
            if data.get("repair"):
                # the reader recorded that a repair was applied to this very case --
                # 9PMW-C's one-atom bond redeclaration, which reaches the manifest and all
                # four builders
                action = "repaired"
            elif named.get("kind") == obs.kind and named.get("action"):
                # a per-chain decision settles this kind on this chain, and says how. The
                # decision's own row is appended below; this makes the observation it was
                # written for agree with it instead of contradicting it.
                action = str(named["action"])

        out.append(EdgeCase(
            pdb_id=pdb_id, chain=chain, kind=entry.kind, tier=entry.tier,
            detail=obs.detail, action=action, data=data))

    if named:
        kind = named.get("kind", "excluded_by_decision")
        entry = CATALOGUE.get(kind)
        default = entry.action if entry else "unresolved"
        if named.get("decision") == "exclude":
            default = "excluded"
        out.append(EdgeCase(
            pdb_id=pdb_id, chain=chain, kind=kind,
            tier=int(named.get("tier", entry.tier if entry else 4)),
            detail=" ".join(str(named.get("reason", "")).split()),
            action=str(named.get("action", default)),
            decision=str(named["decision"])))
    return out


def apply_bond_redeclaration(pdb_id: str, chain: str, result,
                             decisions: Optional[Dict[str, dict]] = None) -> Optional[str]:
    """Move one bond to a different atom, where a decision says the record names the wrong one.

    Applied to the reader's result **before** the layout and the bond classification, so
    the manifest carries the corrected bond and all four builders get it without knowing
    this function exists. That is the whole reason it is here and not in a builder.

    The only case is 9PMW-C, and it is the one repair in this benchmark that a sibling copy
    settles outright: five other copies of the same acetyl-capped thioether peptide record
    the bond from ``ACE.CH3``, the methyl carbon where a thioether belongs, and 9PMW-C does
    not model that methyl so it recorded the bond from the carbonyl ``ACE.C`` instead. The
    config then names the complete ACE component, whose CCD gives that carbon a methyl as
    well, and the model is asked to build a carbon with five bonds.

    Returns a sentence describing what moved, or ``None`` if no decision applies. Raises if
    a decision names a bond the chain does not have -- a decision that silently matches
    nothing is worse than no decision, because the finding it was written for comes back
    and nobody knows the repair stopped working.
    """
    decisions = decisions if decisions is not None else {}
    named = decisions.get(f"{pdb_id.upper()}_{chain}", {})
    if named.get("decision") != "redeclare_bond":
        return None

    spec = named.get("bond") or {}
    want_from, want_to = str(spec.get("from", "")), str(spec.get("to", ""))
    if not (want_from and want_to):
        raise ValueError(f"{pdb_id}_{chain}: redeclare_bond needs 'from' and 'to'")

    # "ACE@1.C-CYS@18.SG" -> the two (comp@position, atom) ends
    def ends(text: str) -> list:
        out = []
        for half in text.split("-"):
            res, _, atom = half.rpartition(".")
            comp, _, pos = res.partition("@")
            out.append((comp.strip(), pos.strip(), atom.strip()))
        return out

    src, dst = ends(want_from), ends(want_to)
    if len(src) != 2 or len(dst) != 2:
        raise ValueError(f"{pdb_id}_{chain}: cannot read bond spec {want_from!r} -> {want_to!r}")

    by_key = {r.key: r for r in result.residues}

    def matches(bond, spec_ends) -> bool:
        for (b_res, b_atom), (comp, pos, atom) in (
                ((bond.res1, bond.atom1), spec_ends[0]),
                ((bond.res2, bond.atom2), spec_ends[1])):
            r = by_key.get(b_res)
            if r is None or r.comp_id != comp or b_atom != atom:
                return False
            if pos and str(r.label_seq_id) != pos and str(r.auth_seq_id) != pos:
                return False
        return True

    for bond in result.inter_bonds:
        for order in (src, src[::-1]):
            if not matches(bond, order):
                continue
            # only the atom changes; the residues and the connection type stay
            flipped = order is not src
            new1, new2 = (dst[::-1] if flipped else dst)
            before = f"{want_from}"
            bond.atom1, bond.atom2 = new2[2] if flipped else new1[2], \
                                     new1[2] if flipped else new2[2]
            return (f"bond redeclared from {before} to {want_to}: the deposition records it "
                    f"from an atom that is already valence-satisfied, and sibling copies of "
                    f"the same peptide record it from the other one")
    raise ValueError(
        f"{pdb_id}_{chain}: edge_case_decisions.yaml redeclares {want_from!r}, which this "
        f"chain's bonds do not contain. Either the decision is stale or the reader changed; "
        f"it must not silently match nothing.")


def excluded_chains(decisions: Optional[Dict[str, dict]] = None) -> set:
    """``{"9L6B_C", ...}`` -- the chains a recorded decision removes from the benchmark."""
    decisions = decisions if decisions is not None else load_decisions()
    return {k for k, v in decisions.items() if v.get("decision") == "exclude"}


def write_csv(cases: Sequence[EdgeCase], path: Path) -> None:
    """Write ``edge_cases.csv``, sorted so two runs are diffable.

    Sorted by tier first, then by chain: a reader opening this file wants the judgement
    calls at the bottom where they are few, not interleaved with the hundreds of
    mechanical Tier 1 rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted((c.as_csv_row() for c in cases),
                  key=lambda r: (r["tier"], r["kind"], r["pdb_id"], r["chain"]))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EDGE_CASE_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    by_tier: Dict[int, int] = {}
    by_action: Dict[str, int] = {}
    for r in rows:
        by_tier[r["tier"]] = by_tier.get(r["tier"], 0) + 1
        by_action[str(r["action"])] = by_action.get(str(r["action"]), 0) + 1
    spread = ", ".join(f"tier {t}: {n}" for t, n in sorted(by_tier.items()))
    acts = ", ".join(f"{a}: {n}" for a, n in sorted(by_action.items()))
    log(f"[write] {path} ({len(rows)} row(s); {spread})")
    log(f"         {acts}")
    unknown = [r for r in rows if r["tier"] == 0]
    if unknown:
        log(f"[warn] {len(unknown)} edge case(s) are not in the catalogue: "
            f"{', '.join(sorted({str(r['kind']) for r in unknown}))}")
        log("       characterise each before classifying it, then add it to CATALOGUE")


def print_catalogue() -> None:
    """The catalogue as a table, for a reader who wants it without reading the code."""
    for tier in (1, 2, 3, 4):
        entries = [e for e in CATALOGUE.values() if e.tier == tier]
        log(f"\nTier {tier} -- {len(entries)} kind(s)")
        for e in entries:
            log(f"  {e.kind:38} {e.action}")
            log(f"      what:       {' '.join(e.what.split())[:150]}")
            log(f"      resolution: {' '.join(e.resolution.split())[:150]}")


if __name__ == "__main__":
    print_catalogue()
    decided = load_decisions()
    log(f"\n{len(decided)} per-chain decision(s) in {DECISIONS_PATH.name}")
    for key, body in sorted(decided.items()):
        log(f"  {key:12} {body.get('decision'):16} tier {body.get('tier')}")
