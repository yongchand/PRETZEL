#!/usr/bin/env python3
"""
pocketlib.py -- the pocket of a benchmark cyclic peptide, and the structure files the
three similarity methods want to read.

What a "pocket" is here
-----------------------
One definition, taken from PXMeter, because PXMeter's ``lig_rmsd`` is the number this
benchmark is scored on and its "ligand RMSD" is really a *pocket-aligned* ligand RMSD.
Transcribed from ``pxmeter/metrics/rmsd_metrics.py::_find_ligand_and_pocket_by_lig_id``
(ByteDance/PXMeter), which builds it in three steps:

1. every atom within **10 Å** of any atom of the reference ligand;
2. of those, the polymer backbone representatives -- ``CA`` for protein, ``C1'`` for
   nucleic acid, so for this all-protein set a CA;
3. **only the single chain that contributed the most of them** -- PXMeter's "primary
   chain". Ties go to the lowest chain id, which is what its ``> max_atom`` loop over
   ``np.unique`` does.

``plot_ligand_rmsd.py`` already transcribes the same rule for the RMSD tables, and this
module deliberately agrees with it -- including its one departure, that the candidate pool
is the *receptor* (the target chains the config declared) rather than every polymer chain.
PXMeter has no receptor/ligand split to draw on and lets any polymer chain compete,
including a ligand chain that is itself a polymer; every one of a peptide's own CA atoms
sits 0 Å from the peptide, so a peptide longer than the interface it makes would win its
own pocket. PXMeter's small-molecule ligands are never polymers, so the case never arises
there. Ours are always polymers, so it would arise constantly.

The single-chain restriction (step 3) throws away real interface: 333 of the 529 peptide
chains in ``configs_v7`` declare two or more target chains. It is kept because the point is
to characterise *the pocket PXMeter scores against*, not the best pocket one could define.
What it costs is recorded per system -- :attr:`Pocket.n_near` counts the CA atoms inside
the radius before the restriction and :attr:`Pocket.per_chain` says which chains they came
from -- so a reader can see the discarded fraction instead of having to guess it.

The peptide side
----------------
The ligand is the *whole* cyclic peptide, not one label_asym_id: these peptides routinely
carry linkers, staples and caps filed as separate non-polymer entities, and a pocket
measured from the polymer alone would miss the residues those fragments touch.
``mmcif_reading.peptide_chain_smiles.chain_residues`` already walks the covalent component out
from the polymer -- through ``_struct_conn``, through implicit backbone bonds, and through
distance-perceived bonds for caps filed as unlinked fragments -- so this module calls it
rather than re-deriving the peptide's extent.

What gets written out
---------------------
Three structure sets per system, all as PDB with residues renumbered ``1..N`` in file
order so that a foldseek alignment index maps straight back onto a residue:

``receptor/``   the whole primary pocket chain. Method A (Runs N' Poses) aligns *whole
                chains* and only then restricts the count to pocket residues, which is
                what PLINDER's ``pocket_qcov`` does, so the full chain has to be on disk.
``pocket/``     the pocket residues alone, chain ``R``.
``complex/``    pocket residues as chain ``R`` plus the peptide as chain ``L``. Chain names
                follow CPSea's (receptor ``R`` / ligand ``L``) so its scripts would read
                these files unchanged.

Every residue is written as at most ``N, CA, C, O, CB`` and renamed into the standard 20.
That is not cosmetic. foldseek builds its 3Di alphabet from backbone geometry and drops
residues it cannot map, and a dropped residue silently shifts every alignment index after
it -- which would corrupt ``pocket_qcov`` without raising anything. Writing only atoms
foldseek reads, under names it always knows, makes ``qlen`` equal to the number of residues
written, and :func:`check_foldseek_lengths` asserts exactly that. The cost is that
side-chain identity is invisible to foldseek; its structural alphabet does not use it.

deps: gemmi, numpy, rdkit
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gemmi  # noqa: E402

from dataset_curation.pretzel_set import manifest_drop_reason  # noqa: E402
from modules.mmcif_reading.ccd_library import CCDLibrary  # noqa: E402
from modules.mmcif_reading.peptide_chain_smiles import (  # noqa: E402
    ChainAtom,
    ChainResidue,
    ChainSmilesResult,
    chain_residues,
    chain_to_smiles,
    load_chain_residues,
)
from modules.mmcif_reading.cif_polymers import STANDARD_AA3  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

# --------------------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------------------

#: PXMeter's pocket radius, in Angstrom. ``pxmeter`` hardcodes ``r=10.0`` in
#: ``kdtree.query_ball_point``; it is not configurable there and is only a flag here so a
#: sensitivity check is possible, not because another value is equally canonical.
POCKET_RADIUS_A = 10.0

#: PXMeter asserts a pocket has at least this many backbone atoms and crashes otherwise, so
#: a system below it has no PXMeter-scoreable pocket at all.
MIN_POCKET_CA = 3

#: Fewest CA atoms a chain needs before foldseek can say anything about it. foldseek's
#: k-mer prefilter needs a few 3Di letters and TM-align needs three points for a rotation.
MIN_FOLDSEEK_CA = 3

#: The only atoms foldseek reads: CA for the alignment and TM-score, N/C/CB for the 3Di
#: descriptor of a residue's local geometry. O is kept so the files remain valid protein
#: for any other tool pointed at them.
FOLDSEEK_ATOMS = ("N", "CA", "C", "O", "CB")

#: Receptor and ligand chain ids inside the written complexes, following CPSea.
RECEPTOR_CHAIN = "R"
LIGAND_CHAIN = "L"

_HYDROGEN = {"H", "D"}


# --------------------------------------------------------------------------------------
# the benchmark systems
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class System:
    """One benchmark system: a cyclic peptide chain and the chains it was declared to bind.

    ``sid`` is the identifier used for every filename and every row of every output table.
    It joins with a hyphen rather than an underscore because foldseek's multimer modules
    name a chain ``<file>_<chain>`` and warn against underscores in chain names; keeping
    them out of the file name too means nothing downstream has to guess where to split.
    """

    pdb: str
    chain: str
    target_chains: Tuple[str, ...]
    category: str = ""
    cyclization: str = ""
    n_rings: int = 0
    has_ncaa: bool = False
    peptide_length: int = 0
    resolution: Optional[float] = None
    deposit_date: str = ""
    smiles: str = ""

    @property
    def sid(self) -> str:
        return f"{self.pdb}-{self.chain}"


def _label_float(value) -> Optional[float]:
    """A numeric field of the pocket label table, or ``None``.

    Not ``mmcif_reading.cif_values.as_float``, and named apart from it on purpose: the
    input here has already been through a TSV reader, so there are no mmCIF nulls or
    quotes to strip and a non-string is normal. Catching ``TypeError`` is the difference.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _label_int(value, default: int = 0) -> int:
    """An integer field of the pocket label table, falling back to ``default``."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


#: How :func:`load_systems` decides which chains are "the benchmark".
SELECT_MODES = ("representatives", "jobs", "all")


def _load_labels(
    jobs_csv: Optional[Path],
    annotations_csv: Optional[Path],
) -> Tuple[Dict[Tuple[str, str], dict], set]:
    """The figure labels, per ``(pdb, chain)``, and the set of keys ``--jobs`` restricts to.

    Two sources, and they agree: every one of the 295 job systems matches
    ``peptides_list.csv`` exactly on ``cyclization_method``, ``number_of_rings``,
    ``has_ncaa``, ``resolution`` and ``deposit_date`` (verified over all 295, zero
    disagreements), because ``cofold_jobs.csv`` was derived from it. The difference is
    coverage: the jobs file has one row per *chain* but only for chains that got a config
    built, while the annotations file has one row per *entry* and covers every entry.

    So the annotations file is read first as the base layer, keyed out to each of the
    entry's ``peptide_chains``, and the jobs file is layered on top where it exists. A
    chain outside the job list -- 9PMW C/D/E and 9PN0 C/D/E -- then still gets its real
    cyclization label instead of a blank, which is what made ``select="jobs"`` the only
    usable mode before.
    """
    labels: Dict[Tuple[str, str], dict] = {}

    if annotations_csv is not None:
        with open(annotations_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                pdb = (row.get("pdb_id") or "").strip()
                chains = (row.get("peptide_chains") or "").replace(" ", "")
                for ch in filter(None, chains.split(",")):
                    labels[(pdb, ch)] = row

    job_keys: set = set()
    if jobs_csv is not None:
        with open(jobs_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["PDB"], row["peptide_chain_id"])
                job_keys.add(key)
                labels[key] = {**labels.get(key, {}), **row}

    return labels, job_keys


def load_systems(
    manifest_path: Path,
    jobs_csv: Optional[Path] = None,
    annotations_csv: Optional[Path] = None,
    select: str = "representatives",
) -> List[System]:
    """The systems to characterise, from the ``configs_v*`` manifest.

    ``peptide_manifest.json`` is the source of ``target_chains`` -- the contact-derived
    binding partners, one list per peptide chain, which is what decides the pocket's
    candidate pool. It holds 529 chains, but many are redundant copies of the same complex
    inside one entry (24HR files four) and some are marked excluded.

    ``select`` decides the set, and it matters that this agrees with the peptide-side
    figures: ``pretzel_set.py`` exists precisely so that two figures both claiming an *n*
    mean the same chains by it.

    ``"representatives"`` (default)
        Every non-duplicate, non-excluded manifest chain carrying a SMILES, via
        :func:`pretzel_set.manifest_drop_reason` -- the *same* predicate the fingerprint
        build uses. **291** chains, and it is exactly the Pretzel peptide set: since the
        over-valent-bond fix returned 9I95 C and 9I97 C, no benchmark chain fails to parse,
        so the pocket set and the peptide set no longer differ at all.
    ``"jobs"``
        The 295 unique ``(PDB, peptide chain)`` pairs in ``cofold_jobs.csv``. This was the
        old default and it is **not** the benchmark: it misses six chains that are
        perfectly good representatives (9PMW C/D/E, 9PN0 C/D/E) and were absent only
        because the v7 job list predates them, while keeping the two unparseable-SMILES
        chains. Kept so an old run can be reproduced.
    ``"all"``
        Every non-excluded manifest chain including redundant copies, ~523. Four
        overlapping points for 24HR say nothing a reader wants to know, so this is for
        sensitivity checks only.
    """
    if select not in SELECT_MODES:
        raise ValueError(f"select must be one of {SELECT_MODES}, not {select!r}")

    manifest = json.loads(Path(manifest_path).read_text())
    by_key = {(r["pdb"], r["chain"]): r for r in manifest}
    labels, job_keys = _load_labels(jobs_csv, annotations_csv)

    if select == "jobs" and not job_keys:
        raise SystemExit("select='jobs' needs --jobs")

    out: List[System] = []
    dropped: Dict[str, int] = {}
    for key, rec in sorted(by_key.items()):
        if select == "jobs":
            if key not in job_keys:
                continue
            if rec.get("category", "").startswith("excluded"):
                dropped["excluded"] = dropped.get("excluded", 0) + 1
                continue
        elif select == "representatives":
            why = manifest_drop_reason(rec)
            if why is not None:
                dropped[why] = dropped.get(why, 0) + 1
                continue
        else:  # "all"
            if manifest_drop_reason(rec, include_duplicate_chains=True) is not None:
                dropped["excluded"] = dropped.get("excluded", 0) + 1
                continue

        lab = labels.get(key, {})
        out.append(
            System(
                pdb=key[0],
                chain=key[1],
                target_chains=tuple(rec.get("target_chains") or ()),
                category=rec.get("category", ""),
                cyclization=lab.get("cyclization_method", ""),
                n_rings=_label_int(lab.get("number_of_rings")),
                has_ncaa=str(lab.get("has_ncaa", "")).lower() == "true",
                peptide_length=_label_int(lab.get("peptide_length")),
                resolution=_label_float(lab.get("resolution")),
                deposit_date=lab.get("deposit_date", ""),
                smiles=rec.get("smiles", "") or "",
            )
        )

    log(f"  select={select}: {len(out)} systems")
    for why, k in sorted(dropped.items()):
        log(f"    dropped {k} chain(s): {why}")
    unlabelled = [s.sid for s in out if not s.cyclization]
    if unlabelled:
        log(f"    {len(unlabelled)} system(s) have no cyclization label: "
            f"{', '.join(unlabelled[:6])}{' ...' if len(unlabelled) > 6 else ''}")
    return out


# --------------------------------------------------------------------------------------
# the pocket
# --------------------------------------------------------------------------------------

@dataclass
class ChainRes:
    """One residue of a written chain, with the ordinal a foldseek index maps back to."""

    ordinal: int                       # 1-based, in file order
    comp_id: str                       # as deposited
    out_comp_id: str                    # as written: one of the standard 20
    #: the CCD's standard-20 parent of ``comp_id``, or "" when it has none. Recorded
    #: separately from ``out_comp_id`` because the two answer different questions: a
    #: residue with no parent is still *written* as ALA or GLY so foldseek keeps it, but
    #: its chemistry is unknown and any composition descriptor has to say so rather than
    #: silently count it as an alanine.
    parent_comp_id: str = ""
    auth_seq_id: str = ""
    ins_code: str = ""
    label_asym_id: str = ""
    #: only FOLDSEEK_ATOMS, only those observed
    atoms: Dict[str, ChainAtom] = field(default_factory=dict)
    in_pocket: bool = False


@dataclass
class Pocket:
    """The binding site of one system, as PXMeter defines it."""

    system: System
    #: auth chain id of PXMeter's primary chain, or None when no pocket could be built
    primary_chain: Optional[str]
    #: the whole primary chain, in file order, with pocket membership flagged
    receptor: List[ChainRes] = field(default_factory=list)
    #: the peptide, in file order, reduced to residues foldseek can see
    peptide: List[ChainRes] = field(default_factory=list)
    #: CA atoms inside the radius *before* the single-chain restriction
    n_near: int = 0
    #: {auth chain: CA atoms inside the radius}, over all declared target chains
    per_chain: Dict[str, int] = field(default_factory=dict)
    #: residues in the traced peptide, and how many of them foldseek can see
    n_peptide_residues: int = 0
    #: heavy atoms of the traced peptide, i.e. what the 10 A radius was measured from
    n_peptide_atoms: int = 0
    smiles: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def pocket_residues(self) -> List[ChainRes]:
        return [r for r in self.receptor if r.in_pocket]

    @property
    def n_pocket(self) -> int:
        return sum(1 for r in self.receptor if r.in_pocket)

    @property
    def ok(self) -> bool:
        return self.error is None and self.n_pocket >= MIN_POCKET_CA

    @property
    def segments(self) -> List[int]:
        """Lengths of the pocket's contiguous runs along the chain, in file order.

        A PXMeter pocket is not a piece of chain: over the benchmark the median pocket is
        **6** disjoint runs, its longest run is a median 33% of it, and only 2 pockets are
        one unbroken stretch. That is a real property of the binding sites -- a groove
        lined by several loops rather than one helix -- so it belongs in the descriptor
        table rather than only in prose, and it is also the reason the foldseek methods
        that treat the pocket as its own chain misbehave.

        Runs are measured on the ordinals, which are positions in the *written* chain.
        Those skip any residue the parser dropped for having no CA, so two runs separated
        only by such a residue read as contiguous here. That is the right convention for
        this purpose -- what matters is whether foldseek sees a break -- and the count of
        dropped residues is recorded separately.
        """
        ords = sorted(r.ordinal for r in self.receptor if r.in_pocket)
        if not ords:
            return []
        runs, cur = [], 1
        for a, b in zip(ords, ords[1:]):
            if b == a + 1:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs.append(cur)
        return runs

    def detail(self) -> dict:
        """The machine-readable record for ``pockets.json``.

        Carries the pocket residue **ordinals** that :mod:`similarity` needs to turn a
        foldseek alignment back into a coverage, and -- new -- the residues' deposited
        ``comp_id``. That identity previously survived nowhere on disk: the PDB files hold
        ``out_comp_id``, which is the standard-20 name (MSE written MET, PTR written TYR,
        and ALA or GLY where no parent maps), and this file held ordinals only. Anything
        asking what the pocket is *made of* -- hydrophobic fraction, aromatic count, net
        charge -- has to have the deposited code, so it is written here where it is free
        rather than recovered by a second pass over the mmCIF.
        """
        s = self.system
        return {
            "pdb": s.pdb,
            "peptide_chain": s.chain,
            "primary_chain": self.primary_chain,
            "target_chains": list(s.target_chains),
            "n_receptor_residues": len(self.receptor),
            "pocket_ordinals": [r.ordinal for r in self.receptor if r.in_pocket],
            "pocket_residues": [
                {
                    "ordinal": r.ordinal,
                    "comp_id": r.comp_id,
                    "out_comp_id": r.out_comp_id,
                    "parent_comp_id": r.parent_comp_id,
                    "auth_seq_id": r.auth_seq_id,
                    "ins_code": r.ins_code,
                    "has_cb": "CB" in r.atoms,
                }
                for r in self.receptor
                if r.in_pocket
            ],
            "pocket_segments": self.segments,
            "n_peptide_residues_foldseek": len(self.peptide),
            "n_near_ca": self.n_near,
            "per_chain_near": self.per_chain,
            "ok": self.ok,
            "error": self.error,
        }

    def row(self) -> dict:
        """One row of ``pockets.tsv``."""
        s = self.system
        dropped = self.n_near - self.n_pocket
        return {
            "sid": s.sid,
            "pdb": s.pdb,
            "peptide_chain": s.chain,
            "target_chains": ",".join(s.target_chains),
            "primary_chain": self.primary_chain or "",
            "n_pocket_ca": self.n_pocket,
            "n_near_ca": self.n_near,
            "n_near_chains": len(self.per_chain),
            "n_ca_dropped_by_single_chain": dropped,
            "frac_near_kept": (self.n_pocket / self.n_near) if self.n_near else "",
            "per_chain_near": ";".join(f"{c}:{n}" for c, n in sorted(self.per_chain.items())),
            "n_pocket_segments": len(self.segments),
            "longest_segment_frac": (
                max(self.segments) / self.n_pocket if self.segments else ""
            ),
            "n_receptor_residues": len(self.receptor),
            "n_peptide_residues": self.n_peptide_residues,
            "n_peptide_residues_foldseek": len(self.peptide),
            "n_peptide_atoms": self.n_peptide_atoms,
            "category": s.category,
            "cyclization": s.cyclization,
            "n_rings": s.n_rings,
            "has_ncaa": s.has_ncaa,
            "peptide_length": s.peptide_length,
            "resolution": s.resolution if s.resolution is not None else "",
            "deposit_date": s.deposit_date,
            "ok": self.ok,
            "error": self.error or "",
            "warnings": " | ".join(self.warnings),
        }


def _standard_parent(comp_id: str, ccd: Optional[CCDLibrary]) -> str:
    """The CCD's standard-20 parent of ``comp_id``, or "" when there is none.

    ``mon_nstd_parent_comp_id`` can list several codes ("GLU,GLN"); the first standard one
    wins, which is what :func:`_standard_name` has always done. Split out so that the
    renaming and the composition descriptors cannot disagree about what a residue is.
    """
    code = comp_id.upper()
    if code in STANDARD_AA3:
        return code
    if ccd is None:
        return ""
    comp = ccd.component(code)
    parent = (comp.parent or "").upper() if comp is not None else ""
    for cand in parent.replace(" ", "").split(","):
        if cand in STANDARD_AA3:
            return cand
    return ""


def _standard_name(comp_id: str, atoms: Iterable[str], ccd: Optional[CCDLibrary]) -> str:
    """A standard-20 name for ``comp_id``, so foldseek never drops the residue.

    Preference order: the code itself if it is already standard; the CCD's
    ``mon_nstd_parent_comp_id`` if that is standard (MSE -> MET, PTR -> TYR, SEP -> SER);
    otherwise ALA when a CB was observed and GLY when it was not. The last case is where
    side-chain identity is genuinely lost, and it is the honest fallback: foldseek's
    structural alphabet is computed from N/CA/C/CB, so a residue named ALA with no CB would
    be a lie about geometry, while GLY is exactly what "backbone only" means.
    """
    parent = _standard_parent(comp_id, ccd)
    if parent:
        return parent
    return "ALA" if "CB" in set(atoms) else "GLY"


def _to_chain_res(
    residues: Sequence[ChainResidue],
    ccd: Optional[CCDLibrary],
    require_ca: bool = True,
) -> Tuple[List[ChainRes], int]:
    """Reduce parsed residues to what gets written, keeping deposition order.

    Returns the kept residues and how many were dropped for having no CA. A residue
    without a CA is invisible to foldseek whatever we do -- a free linker, a staple, an
    ion -- and leaving it in the file would only shift alignment indices.
    """
    out: List[ChainRes] = []
    dropped = 0
    for r in residues:
        atoms = {
            name: a
            for name, a in r.atoms.items()
            if name in FOLDSEEK_ATOMS and a.element.upper() not in _HYDROGEN
        }
        if require_ca and "CA" not in atoms:
            dropped += 1
            continue
        out.append(
            ChainRes(
                ordinal=len(out) + 1,
                comp_id=r.comp_id,
                out_comp_id=_standard_name(r.comp_id, atoms, ccd),
                parent_comp_id=_standard_parent(r.comp_id, ccd),
                auth_seq_id=r.auth_seq_id,
                ins_code=r.ins_code,
                label_asym_id=r.label_asym_id,
                atoms=atoms,
            )
        )
    return out, dropped


def _sort_key(r: ChainResidue) -> tuple:
    """Deposition order: label_asym_id, then label_seq_id when there is one, then auth."""
    try:
        auth = int(r.auth_seq_id)
    except (TypeError, ValueError):
        auth = 0
    return (r.label_asym_id, r.label_seq_id if r.label_seq_id is not None else auth,
            auth, r.ins_code)


def build_pocket(
    system: System,
    cif_path: Path,
    ccd: Optional[CCDLibrary] = None,
    radius: float = POCKET_RADIUS_A,
    with_smiles: bool = False,
    block: Optional[gemmi.cif.Block] = None,
) -> Pocket:
    """Trace the peptide, then pick its pocket by PXMeter's rule.

    ``ccd`` is only needed for the standard-20 renaming and, when ``with_smiles``, for the
    RDKit assembly. Without it the renaming falls back to ALA/GLY by CB presence, which is
    right for the peptide's exotic residues and wasteful for a receptor's MSE.
    """
    pk = Pocket(system=system, primary_chain=None)

    try:
        if block is None:
            block = gemmi.cif.read(str(cif_path)).sole_block()
    except Exception as exc:  # noqa: BLE001
        pk.error = f"cannot parse mmCIF: {type(exc).__name__}: {exc}"
        return pk

    # ---- the peptide, whole ----------------------------------------------------------
    if with_smiles and ccd is not None:
        traced: ChainSmilesResult = chain_to_smiles(str(cif_path), system.chain, ccd,
                                                    block=block)
        pk.smiles = traced.smiles
    else:
        traced = chain_residues(str(cif_path), system.chain, block=block)
    if traced.error is not None:
        pk.error = f"peptide: {traced.error}"
        return pk
    pk.warnings.extend(traced.warnings[:4])
    pep_residues = sorted(traced.residues, key=_sort_key)
    pk.n_peptide_residues = len(pep_residues)

    pep_xyz = np.array(
        [a.xyz for r in pep_residues for a in r.atoms.values()
         if a.element.upper() not in _HYDROGEN],
        dtype=float,
    )
    pk.n_peptide_atoms = len(pep_xyz)
    if pk.n_peptide_atoms == 0:
        pk.error = "peptide has no heavy atoms"
        return pk

    peptide, pep_dropped = _to_chain_res(pep_residues, ccd)
    pk.peptide = peptide
    if pep_dropped:
        pk.warnings.append(
            f"{pep_dropped}/{len(pep_residues)} peptide residue(s) have no CA and are "
            "invisible to foldseek"
        )

    # ---- the pocket: PXMeter's three steps, over the declared receptor ----------------
    if not system.target_chains:
        pk.error = "no target chains declared"
        return pk

    chain_cache: Dict[str, List[ChainResidue]] = {}
    for tc in system.target_chains:
        if tc == system.chain:
            continue
        try:
            residues = load_chain_residues(block, tc)
        except Exception as exc:  # noqa: BLE001
            pk.warnings.append(f"target {tc}: {type(exc).__name__}: {exc}")
            continue
        ordered = sorted(
            (r for r in residues.values() if "CA" in r.atoms),
            key=_sort_key,
        )
        if not ordered:
            pk.warnings.append(f"target {tc}: no CA atoms")
            continue
        chain_cache[tc] = ordered
        ca = np.array([r.atoms["CA"].xyz for r in ordered], dtype=float)
        # step 1 + 2: CA atoms within the radius of any peptide heavy atom
        d = np.linalg.norm(ca[:, None, :] - pep_xyz[None, :, :], axis=2).min(axis=1)
        near = int((d <= radius).sum())
        if near:
            pk.per_chain[tc] = near
    pk.n_near = sum(pk.per_chain.values())

    if not pk.per_chain:
        pk.error = f"no receptor CA within {radius:g} A of the peptide"
        return pk

    # step 3: the single chain that contributed the most. max() keeps the first maximum it
    # meets, so iterating in id order breaks a tie the way PXMeter's strictly-greater loop
    # over sorted unique ids does.
    best = max(sorted(pk.per_chain), key=pk.per_chain.__getitem__)
    pk.primary_chain = best

    ordered = chain_cache[best]
    receptor, _ = _to_chain_res(ordered, ccd)
    ca = np.array([r.atoms["CA"].xyz for r in receptor], dtype=float)
    d = np.linalg.norm(ca[:, None, :] - pep_xyz[None, :, :], axis=2).min(axis=1)
    for res, close in zip(receptor, d <= radius):
        res.in_pocket = bool(close)
    pk.receptor = receptor

    if pk.n_pocket < MIN_POCKET_CA:
        pk.error = (
            f"pocket has {pk.n_pocket} CA, below PXMeter's minimum of {MIN_POCKET_CA}"
        )
    return pk


# --------------------------------------------------------------------------------------
# writing structures
# --------------------------------------------------------------------------------------

def _atom_line(serial: int, name: str, comp: str, chain: str, resseq: int,
               xyz: Sequence[float], element: str, bfactor: float = 0.0) -> str:
    # PDB fixed columns. Every atom name written here is 1-2 characters with a one-letter
    # element, so the "element right-justified in columns 13-14" rule reduces to one
    # leading space.
    return (
        f"ATOM  {serial:5d} {name:<4s} {comp:>3s} {chain:1s}{resseq:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{bfactor:6.2f}"
        f"          {element:>2s}\n"
    )


def write_pdb(path: Path, chains: Sequence[Tuple[str, Sequence[ChainRes]]]) -> int:
    """Write ``[(chain id, residues), ...]`` as one PDB, renumbered 1..N per chain.

    Renumbering is what makes a foldseek alignment index usable: index *i* of the query is
    residue *i* of the file is ``resSeq == i``, with no gaps and no insertion codes to
    reason about.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = 0
    n_res = 0
    with open(path, "w") as fh:
        for chain_id, residues in chains:
            for i, res in enumerate(residues, start=1):
                for name in FOLDSEEK_ATOMS:
                    atom = res.atoms.get(name)
                    if atom is None:
                        continue
                    serial += 1
                    fh.write(_atom_line(serial, f" {name}", res.out_comp_id, chain_id,
                                        i, atom.xyz, atom.element.upper()[:2]))
                n_res += 1
            if residues:
                fh.write(f"TER   {serial + 1:5d}      "
                         f"{residues[-1].out_comp_id:>3s} {chain_id:1s}{len(residues):4d}\n")
                serial += 1
        fh.write("END\n")
    return n_res


def write_structure_sets(pk: Pocket, out_dir: Path) -> Dict[str, Path]:
    """The three structure sets for one system. Returns ``{set name: path}``."""
    sid = pk.system.sid
    written: Dict[str, Path] = {}

    p = out_dir / "receptor" / f"{sid}.pdb"
    write_pdb(p, [(RECEPTOR_CHAIN, pk.receptor)])
    written["receptor"] = p

    p = out_dir / "pocket" / f"{sid}.pdb"
    write_pdb(p, [(RECEPTOR_CHAIN, pk.pocket_residues)])
    written["pocket"] = p

    if len(pk.peptide) >= MIN_FOLDSEEK_CA:
        p = out_dir / "complex" / f"{sid}.pdb"
        write_pdb(p, [(RECEPTOR_CHAIN, pk.pocket_residues), (LIGAND_CHAIN, pk.peptide)])
        written["complex"] = p
    return written


def peptide_mol_3d(pk: Pocket, cif_path: Path, ccd: CCDLibrary,
                   block: Optional[gemmi.cif.Block] = None):
    """The peptide as an RDKit molecule carrying its crystallographic coordinates.

    Method A's ligand term is SuCOS, which is a shape-and-pharmacophore overlap and so needs
    real 3D. ``mol_assembly.assemble`` is already given the mmCIF coordinates
    (``ResidueSpec.coords``) and the exact set of modelled atoms
    (``only_atoms=r.atom_ids()``), so the molecule it returns arrives with the experimental
    conformer attached -- nothing is embedded and no coordinate is invented. What this
    function adds is the check that the conformer really is the crystal's: every atom is
    matched back to a deposited heavy atom, and the molecule is rejected if any is not.

    ``Assembly.atom_index`` is deliberately not used to build the conformer, for the reason
    ``plot_ligand_rmsd.py`` already records: it indexes the *input* atom list, so on an
    entry deposited with hydrogens (29QJ files 321 atoms for 159 heavy ones) its indices
    outrun the hydrogen-free molecule.
    """
    import numpy as np
    from rdkit import Chem

    traced = chain_to_smiles(str(cif_path), pk.system.chain, ccd, block=block)
    if traced.assembly is None or traced.assembly.mol is None:
        return None, traced.error or "assembly failed"
    mol = Chem.Mol(traced.assembly.mol)
    if mol.GetNumConformers() == 0:
        return None, "assembled molecule has no conformer"

    conf = mol.GetConformer()
    pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    deposited = np.array(
        [a.xyz for r in traced.residues for a in r.atoms.values()
         if a.element.upper() not in _HYDROGEN],
        dtype=float,
    )
    if len(deposited) == 0:
        return None, "no deposited heavy atoms"
    # The invariant is not that the counts match -- ``assemble`` legitimately deletes a
    # leaving atom to make room for a linkage, so a molecule can hold fewer atoms than the
    # mmCIF -- but that no atom was *invented*. An atom the CCD supplied and the experiment
    # did not would carry ideal coordinates from a per-residue frame near the origin, which
    # is exactly the thing that would silently ruin a shape overlap.
    off = np.linalg.norm(pos[:, None, :] - deposited[None, :, :], axis=2).min(axis=1)
    stray = int((off > 1e-3).sum())
    if stray:
        return None, (f"{stray}/{mol.GetNumAtoms()} molecule atom(s) are not deposited "
                      f"atoms (worst {off.max():.2f} A away)")

    mol.SetProp("_Name", pk.system.sid)
    return mol, None


# --------------------------------------------------------------------------------------
# foldseek
# --------------------------------------------------------------------------------------

def foldseek_bin(explicit: Optional[str] = None) -> str:
    """Resolve the foldseek executable: flag, then ``$FOLDSEEK``, then ``$PATH``.

    The interface modules (``easy-interfacesearch`` / ``easy-interfacecluster``) exist only
    on foldseek master -- release 10 (Jan 2025) and bioconda predate them -- so a resolved
    binary is not by itself enough; :func:`foldseek_modules` says what this one can do.
    """
    cand = explicit or os.environ.get("FOLDSEEK") or shutil.which("foldseek")
    if not cand:
        raise SystemExit(
            "foldseek not found. Pass --foldseek, set $FOLDSEEK, or install it:\n"
            "  wget https://mmseqs.com/foldseek/foldseek-osx-universal.tar.gz\n"
            "  tar xzf foldseek-osx-universal.tar.gz\n"
            "The interface modules need a master build; release 10 and bioconda are older."
        )
    if not os.access(cand, os.X_OK) and shutil.which(cand) is None:
        raise SystemExit(f"foldseek at {cand!r} is not executable")
    return cand


def foldseek_modules(binary: str) -> set:
    """Module names this foldseek build advertises."""
    out = subprocess.run([binary], capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        parts = line.strip().split()
        if parts and parts[0].replace("-", "").isalnum():
            names.add(parts[0])
    return names


def require_module(binary: str, module: str) -> None:
    have = foldseek_modules(binary)
    if module not in have:
        raise SystemExit(
            f"this foldseek build has no {module!r} module.\n"
            f"  binary: {binary}\n"
            "The interface modules are master-only. Get a current build with:\n"
            "  wget https://mmseqs.com/foldseek/foldseek-osx-universal.tar.gz"
        )


def run_foldseek(binary: str, args: Sequence[str], log_path: Optional[Path] = None) -> None:
    """Run one foldseek command, sending its (very long) chatter to a log file."""
    cmd = [binary, *[str(a) for a in args]]
    log("  $ " + " ".join(cmd))
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as fh:
            fh.write("$ " + " ".join(cmd) + "\n")
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = ""
        if log_path is not None and log_path.exists():
            tail = "\n".join(log_path.read_text().splitlines()[-25:])
        elif proc.stdout:
            tail = proc.stdout[-2000:]
        raise SystemExit(f"foldseek failed (exit {proc.returncode}):\n{tail}")


def read_tsv(path: Path, columns: Sequence[str]) -> List[dict]:
    """Read a headerless foldseek ``--format-output`` table into dicts."""
    rows: List[dict] = []
    with open(path, newline="") as fh:
        for parts in csv.reader(fh, delimiter="\t"):
            if not parts:
                continue
            rows.append(dict(zip(columns, parts)))
    return rows


def sid_of(name: str) -> str:
    """``10SB-D.pdb_R`` / ``10SB-D.pdb`` / ``10SB-D`` -> ``10SB-D``.

    foldseek names a monomer entry after the file and a multimer chain ``<file>_<chain>``.
    Both forms, gzipped or not, reduce to the system id -- which is why the id carries no
    underscore.
    """
    base = name.split("_")[0]
    for suffix in (".gz", ".pdb", ".cif", ".mmcif", ".ent"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def check_foldseek_lengths(rows: Sequence[dict], expected: Dict[str, int],
                          qlen_key: str = "qlen") -> List[str]:
    """Confirm foldseek kept every residue we wrote.

    ``pocket_qcov`` maps an alignment column back onto a residue by position, so a residue
    foldseek silently declined to read would shift every index after it and quietly
    corrupt the metric. Comparing its ``qlen`` against the number of residues written is
    the cheap check that this did not happen.
    """
    bad: List[str] = []
    seen = set()
    for r in rows:
        sid = sid_of(r["query"])
        if sid in seen or qlen_key not in r:
            continue
        seen.add(sid)
        want = expected.get(sid)
        if want is not None and int(r[qlen_key]) != want:
            bad.append(f"{sid}: foldseek read {r[qlen_key]} residues, {want} written")
    return bad


# --------------------------------------------------------------------------------------
# similarity matrices
# --------------------------------------------------------------------------------------

def matrix_from_pairs(
    sids: Sequence[str],
    pairs: Dict[Tuple[str, str], float],
    symmetrise: str = "max",
) -> np.ndarray:
    """A dense similarity matrix from a sparse, possibly directional, pair dict.

    Both reference metrics are directional -- ``pocket_qcov`` divides by the *query*
    pocket's size, ``complexqtmscore`` normalises by the *query* length -- and t-SNE needs
    one number per pair. ``max`` is the default because both references use the metric to
    answer "is there a similar system out there", and take the best hit; ``mean`` is the
    conservative alternative and ``min`` the strictest.
    """
    idx = {s: i for i, s in enumerate(sids)}
    n = len(sids)
    fwd = np.zeros((n, n), dtype=float)
    for (a, b), v in pairs.items():
        i, j = idx.get(a), idx.get(b)
        if i is None or j is None:
            continue
        fwd[i, j] = max(fwd[i, j], v)
    if symmetrise == "max":
        sim = np.maximum(fwd, fwd.T)
    elif symmetrise == "mean":
        sim = 0.5 * (fwd + fwd.T)
    elif symmetrise == "min":
        sim = np.minimum(fwd, fwd.T)
    else:
        raise ValueError(f"unknown symmetrise mode {symmetrise!r}")
    np.fill_diagonal(sim, 1.0)
    return np.clip(sim, 0.0, 1.0)


def save_matrix(path: Path, sids: Sequence[str], matrices: Dict[str, np.ndarray],
                meta: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"sim__{k}": v for k, v in matrices.items()}
    payload["sids"] = np.array(list(sids), dtype=object)
    payload["meta"] = np.array(json.dumps(meta or {}), dtype=object)
    np.savez_compressed(path, **payload)
    log(f"  wrote {path}  ({len(sids)} systems, {len(matrices)} matrix/matrices)")


def load_matrix(path: Path) -> Tuple[List[str], Dict[str, np.ndarray], dict]:
    z = np.load(path, allow_pickle=True)
    sids = [str(s) for s in z["sids"]]
    mats = {k[len("sim__"):]: z[k] for k in z.files if k.startswith("sim__")}
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return sids, mats, meta


def write_rows(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        log(f"  nothing to write to {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log(f"  wrote {path}  ({len(rows)} rows)")
