#!/usr/bin/env python3
"""
novelty_search.py -- how close is each Pretzel peptide to anything the models trained on?

The figure this produces carries exactly two distributions, both measured with the same
instrument against the same reference set:

1. the Pretzel cyclic peptides, and
2. a size-matched sample of non-cyclic structures deposited after the training cutoff.

For each molecule on either side, the score is the highest MinMax Tanimoto over count-based
ECFP4 against the reference set: 1.0 means the reference set already contains its twin, low
values mean nothing like it had been deposited.

    python3 novelty_search.py \
        --query bench_fp --reference /path/to/pdb_dataset/rcsb_fp \
        --entry-split entry_split.tsv --null-chain-classes null_chain_classes.tsv \
        --null-exclude-cyclic --background 2000 \
        --out novelty_v8 --max-residues 0 100 --topk 5

**The reference set is the PDB before the training cutoff.**  ``--entry-split`` (built by
``mirror_entry_metadata.py``) keeps only molecules deposited in at least one entry released
before the cutoff, so the score answers "how close is this to anything a co-folding model
could have trained on".  That also removes the whole benchmark, since every benchmark entry
is post-cutoff by construction -- including the sibling depositions that an explicit
``--exclude-manifest`` list misses, because a same-paper re-deposition that
``flag_peptides.py`` marked redundant never reached the manifest but is still post-cutoff.

**The null is in the same position as the benchmark.**  ``--background N`` draws N real
molecules -- nothing synthetic -- from the rows the reference set *excludes*: post-cutoff
polypeptide chains, size-matched to the benchmark's heavy-atom distribution, and scored
against the same pre-cutoff reference set.  Two filters keep it meaningful:

* Cyclic molecules are dropped (``--null-exclude-cyclic``), so the null cannot be built out
  of the benchmark's own rejected candidates.
* Re-determinations are dropped -- a chain whose UniProt accession already appears on a
  pre-cutoff entry is a new structure of a protein that was already solved, and those score
  near 1.0 and would make the null trivially high.  That filter is on protein identity, not
  on similarity: filtering on the score itself would mean selecting the null on the very
  quantity the figure measures, and the comparison would prove nothing.

Because every null molecule is post-cutoff, it and everything else from its own entries are
already outside the reference set, exactly as a benchmark peptide's are.  Nothing has to be
hidden per molecule, and the earlier correction that approximated this for nulls drawn from
inside the reference set is gone with the pools that needed it.

Why a null is needed at all: ECFP4 Tanimoto has a high floor between any two peptides,
because generic backbone amide environments dominate the fingerprint.  A raw score of 0.6
means nothing against an absolute scale and everything against what a comparable molecule
of the same size scores.  The statistic is matched too, not just the population -- both
sides are a **maximum** over the same reference set, and a maximum over hundreds of
thousands of draws sits far out in the tail of the single-pair distribution, so scoring a
maximum against a random-pair null would put every query at the 99th percentile whatever
its chemistry.

**It reports the nearest neighbour twice**: once as-is, and once ignoring reference
molecules whose canonical SMILES is character-identical to the query.  An exact match is a
re-deposition of the same molecule in another entry -- a fact about the PDB's redundancy,
not about the peptide's chemical novelty.  Both are in the TSV so the choice of which to
quote stays visible; the hand-off CSV carries the plain one.

Size variants
-------------
``--max-residues`` takes a list; 0 means no limit.  Each value produces its own TSV and CSV,
so "match against anything" and "match only against small chains" can be compared -- but
only the *first* is drawn, because the variants agree almost exactly and a second
near-identical curve on the figure is clutter.  ``summary.json`` reports
``n_changed_vs_all``, which is where that agreement belongs.  MinMax Tanimoto already caps
a size-mismatched pair at ``min(size)/max(size)``, so large proteins were never going to
win.

Outputs, per variant, under ``--out``:

* ``novelty_<variant>.tsv``   one row per Pretzel peptide, with provenance
* ``novelty_<variant>.csv``   pdb, chain, n_heavy_atoms, novelty_score -- the hand-off file
* ``neighbors_<variant>.tsv`` the top-k matches per peptide, for reading what matched
* ``background_<pool>_<variant>.tsv`` the null's scores
* ``null_<pool>_<variant>.csv``  pdb, chain, selection_reason -- why each null chain qualified
* ``novelty_hist.png``       the figure: the two distributions, as fractions
* ``novelty_vs_size.png``    every score against molecule size, with a binned median per
  group -- the panel that shows how much of the score is size
* ``novelty_by_size_bins.png`` benchmark against null per size bin, as paired boxes -- the
  panel that shows the gap holds at fixed size
* ``novelty_by_size.tsv``    the per-bin medians and quartiles behind both
* ``summary.json``           counts, medians, and the variant-to-variant comparison

deps: numpy, matplotlib, and rdkit for ``--null-exclude-cyclic``.  No scipy, no sklearn.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# One worker process per core is already the parallelism; letting each worker's numeric
# libraries spawn a thread per core on top of that multiplies the thread count by the core
# count and starves everything else on a shared box.  Set before numpy loads, which is the
# only point at which it reads these.  ``setdefault`` so an explicit value still wins.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.novelty.fplib import CountFPMatrix, open_maybe_gzip, top_k  # noqa: E402
from modules.pretzel_log import default_procs, log  # noqa: E402

# matplotlib's default property cycle, referred to by cycle name so the figures inherit
# whatever style sheet is active rather than carrying a hand-picked palette of their own
COLOR_INTERNAL = "C0"
COLOR_EXTERNAL = "C1"
COLOR_NULL = "C7"


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------


def read_index(prefix: str) -> Dict[str, List[str]]:
    """The ``.index.tsv.gz`` written next to a fingerprint matrix, as columns."""
    path = f"{prefix}.index.tsv.gz"
    if not os.path.exists(path):
        raise SystemExit(f"missing index: {path}")
    cols: Dict[str, List[str]] = {}
    with open_maybe_gzip(path, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for name in header:
            cols[name] = []
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(header):
                continue
            for name, value in zip(header, parts):
                cols[name].append(value)
    return cols


def manifest_pdb_ids(path: str) -> set:
    """Every PDB id the manifest mentions, representative or not.

    The query set is only the representative chains, but the *exclusion* set has to be
    every entry the benchmark was drawn from: an entry whose only peptide record was a
    duplicate copy, or one the characterization excluded outright, is still one of ours and
    must not come back as somebody else's molecule at similarity 1.0.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = list(data.values())
    out = set()
    for rec in data:
        if isinstance(rec, dict):
            pid = str(rec.get("pdb", rec.get("pdb_id", ""))).strip().upper()
            if pid:
                out.add(pid)
    return out


def read_entry_split(path: str) -> Dict[str, str]:
    """``pdb_id -> 'pre_cutoff' | 'post_cutoff'`` from ``fetch_entry_classes.py``.

    Refuses a file whose header line disagrees with the number of rows it actually carries.
    The PDB grows every week, so a copy of this table taken weeks before a run is missing
    entries -- and a missing post-cutoff entry does not raise anything downstream, it just
    quietly stays in the reference set and lets a benchmark peptide match something the
    model never saw.
    """
    out: Dict[str, str] = {}
    declared: Dict[str, int] = {}
    cols: List[str] = []
    with open_maybe_gzip(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                for field in line[1:].split():
                    key, _, value = field.partition("=")
                    if key in ("n_pre", "n_post") and value.isdigit():
                        declared[key] = int(value)
                continue
            parts = line.rstrip("\n").split("\t")
            if not cols:
                # read the class by column name, not by position: the mirror-derived file
                # carries release_date between the id and the class, the web-service one
                # does not, and taking column 2 on faith reads a date as a class
                if parts and parts[0].strip() == "pdb_id":
                    cols = [p.strip() for p in parts]
                    if "release_class" not in cols:
                        raise SystemExit(
                            f"{path}: header has no 'release_class' column (found {cols})"
                        )
                    continue
                raise SystemExit(f"{path}: expected a header row starting with 'pdb_id'")
            if len(parts) > cols.index("release_class") and parts[0]:
                out[parts[0].strip().upper()] = parts[cols.index("release_class")].strip()
    n_pre = sum(1 for v in out.values() if v == "pre_cutoff")
    n_post = sum(1 for v in out.values() if v == "post_cutoff")
    if declared and (declared.get("n_pre") != n_pre or declared.get("n_post") != n_post):
        raise SystemExit(
            f"{path}: header declares {declared} but the file holds n_pre={n_pre}, "
            f"n_post={n_post}; the file is truncated, re-run fetch_entry_classes.py"
        )
    log(f"[info] entry split: {n_pre} pre-cutoff, {n_post} post-cutoff entries")
    return out


def read_chain_classes(path: str) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """``(pdb_id, auth_chain) -> (class, detail)`` from ``fetch_entry_classes.py``.

    Only post-cutoff short protein chains are listed; anything absent is simply not a null
    candidate under this classification.
    """
    out: Dict[Tuple[str, str], Tuple[str, str]] = {}
    n_rows = 0
    with open_maybe_gzip(path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("pdb_id\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[0]:
                detail = parts[3] if len(parts) > 3 else ""
                # entry id upper-cased, chain id verbatim: auth chain ids are case-sensitive
                # (a big complex runs A-Z then a-z), so folding case merges chain "a" into
                # chain "A" and gives one of them the other's class
                out[(parts[0].strip().upper(), parts[1].strip())] = (parts[2], detail)
                n_rows += 1
    if n_rows != len(out):
        raise SystemExit(
            f"{path}: {n_rows} rows collapse to {len(out)} distinct (entry, chain) keys. "
            f"The file should already carry one row per chain -- regenerate it with the "
            f"current mirror_entry_metadata.py."
        )
    tally: Dict[str, int] = {}
    for klass, _ in out.values():
        tally[klass] = tally.get(klass, 0) + 1
    log(f"[info] chain classes: {len(out)} chains, {tally}")
    return out


_CHEM = None


def _rdkit_chem():
    """RDKit's ``Chem`` module, imported and quietened once rather than per molecule."""
    global _CHEM
    if _CHEM is None:
        try:
            from rdkit import Chem, RDLogger
        except ImportError as exc:  # pragma: no cover - only without rdkit installed
            raise SystemExit(
                "excluding cyclic molecules from the null needs rdkit; install it or drop "
                "--null-exclude-cyclic"
            ) from exc
        RDLogger.DisableLog("rdApp.*")
        _CHEM = Chem
    return _CHEM


def smiles_is_cyclic(smiles: str) -> Optional[bool]:
    """Does this molecule contain a ring big enough to be a peptide macrocycle?

    Read off the SMILES rather than the deposited structure, because a SMILES string is all
    the reference index carries.  A ring of eight or more atoms is the test: the three ways
    the benchmark's peptides are cyclized -- a backbone amide joining the two ends, a
    synthetic staple across two side chains, and a disulfide between two cysteines -- all
    close a loop far larger than that, while the rings a linear peptide always contains
    (proline is five atoms, phenylalanine and tryptophan six) fall below it.

    Returns ``None`` when RDKit cannot read the string, so a parse failure is visible as a
    third state rather than silently counting as "not cyclic".
    """
    Chem = _rdkit_chem()
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol, Chem.SANITIZE_SYMMRINGS | Chem.SANITIZE_SETAROMATICITY)
    except Exception:  # noqa: BLE001 - fall back to ring perception alone
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
        except Exception:  # noqa: BLE001
            return None
    return any(len(ring) >= 8 for ring in mol.GetRingInfo().AtomRings())


def as_int_array(values: Sequence[str], default: int = 0) -> np.ndarray:
    out = np.full(len(values), default, np.int64)
    for i, v in enumerate(values):
        if v:
            try:
                out[i] = int(v)
            except ValueError:
                pass
    return out


# --------------------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------------------

_STATE: Dict[str, object] = {}


def _search_one(args) -> Tuple[int, np.ndarray, np.ndarray, int]:
    """Top-k neighbours of one query row.

    ``drop`` is a per-query set of reference rows to hide for the duration of *this* query
    and put back afterwards -- the null needs it, to keep a sampled molecule from matching
    itself and its own entry-mates.  Everything else in the reference set stays visible, so
    a row hidden for one null molecule is back in play for the next.
    """
    qrow, drop = args
    ref: CountFPMatrix = _STATE["ref"]  # type: ignore[assignment]
    qmat: CountFPMatrix = _STATE["query"]  # type: ignore[assignment]
    allowed: np.ndarray = _STATE["allowed"]  # type: ignore[assignment]
    k: int = _STATE["k"]  # type: ignore[assignment]

    qdense = qmat.dense_row(qrow)
    tq = int(qmat.total[qrow])
    was = [bool(allowed[r]) for r in drop] if drop else []
    for r in drop:
        allowed[r] = False
    try:
        res = top_k(ref, qdense, tq, k=k, allowed=allowed)
    finally:
        for r, state in zip(drop, was):
            allowed[r] = state
    return qrow, res.rows, res.sims, res.scanned


def run_search(
    qmat: CountFPMatrix,
    ref: CountFPMatrix,
    allowed: np.ndarray,
    rows: Sequence[int],
    k: int,
    procs: int,
    drop_rows: Optional[Sequence[Sequence[int]]] = None,
) -> List[Tuple[int, np.ndarray, np.ndarray, int]]:
    _STATE.update(ref=ref, query=qmat, allowed=allowed, k=k)
    jobs = list(zip(rows, drop_rows if drop_rows is not None else [()] * len(rows)))
    if procs > 1 and hasattr(os, "fork"):
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        with ctx.Pool(procs) as pool:
            return list(pool.imap(_search_one, jobs, chunksize=8))
    return [_search_one(j) for j in jobs]


# Polymer classes that are the same *size* as a macrocycle and nothing like it chemically.
# No longer used by any null. Kept because a scatter of the benchmark against the rest of
# RCSB filters its points by the
# same rule, so a t-SNE and a histogram put side by side describe the same population.
POLY_TYPES_EXCLUDED_FROM_DISPLAY = (
    "polyribonucleotide",  # also catches the DNA/RNA hybrid string
    "polydeoxyribonucleotide",
    "peptide nucleic acid",
    "polysaccharide",
)

# name -> (legend label, what the pool means)
#
# One pool.  The figure carries two distributions and no more: the benchmark against the
# pre-cutoff PDB, and this null against the same pre-cutoff PDB.
#
# The pool is *everything* deposited after the cutoff, in the benchmark's size range, with
# no filter on molecule class, cyclicity or novelty of the protein.  That means it contains
# nucleic-acid chains, sugars and free ligands as well as peptides, and it contains the
# benchmark's own peptides too.  Both are deliberate.  Including the benchmark makes the
# comparison harder rather than easier -- a benchmark peptide in the null pulls the null
# toward the benchmark -- so the null cannot be accused of having been carved to flatter it.
# The three filters that used to be built in are now opt-in flags, so their effect can be
# measured rather than assumed: --null-peptides-only, --null-exclude-cyclic and
# --null-exclude-redetermination.
BACKGROUND_POOLS = {
    "post_cutoff_any": (
        "any molecule deposited after the cutoff",
        "every reference molecule released on or after the cutoff, in the queries' "
        "heavy-atom range, whatever its class -- polymer chains of any type, free ligands, "
        "and the benchmark's own peptides -- scored against the same pre-cutoff reference "
        "set as the benchmark, and weighted to the benchmark's size distribution",
    ),
}


def row_classes(
    ridx: Dict[str, List[str]], ref_order: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """``kind`` and lower-cased ``poly_type`` per reference row, in search order."""
    kinds = np.array([ridx["kind"][int(o)] for o in ref_order])
    ptypes = np.array([ridx["poly_type"][int(o)].lower() for o in ref_order])
    return kinds, ptypes


def is_peptide_row(ptypes: np.ndarray) -> np.ndarray:
    """Rows whose polymer type is a polypeptide.

    ``cyclic-pseudo-peptide`` is its own ``_entity_poly.type`` and is exactly the chemistry
    the benchmark is about, so it counts even though the string does not contain
    "polypeptide".  ``peptide nucleic acid`` matches neither pattern and stays out.
    """
    out = np.zeros(ptypes.size, bool)
    for good in ("polypeptide", "cyclic-pseudo-peptide"):
        out |= np.char.find(ptypes, good) >= 0
    return out


def display_class_mask(
    which: str, allowed: np.ndarray, kinds: np.ndarray, ptypes: np.ndarray
) -> np.ndarray:
    """Molecule-class filters for *displaying* a population, not for building a null.

    No caller in this tree -- the t-SNE it served is out of scope. ``loose`` drops
    nucleic-acid and
    polysaccharide chains, ``peptide`` keeps polypeptide chains only.  These were once null
    pools as well; they are not any more, because a null drawn from the reference set is not
    in the same position as a benchmark peptide.  See :data:`BACKGROUND_POOLS`.
    """
    if which == "loose":
        out = allowed.copy()
        for bad in POLY_TYPES_EXCLUDED_FROM_DISPLAY:
            out &= ~((kinds == "polymer") & (np.char.find(ptypes, bad) >= 0))
        return out
    if which == "peptide":
        return allowed & (kinds == "polymer") & is_peptide_row(ptypes)
    raise SystemExit(f"unknown display class filter {which!r}; choose loose or peptide")


def pool_mask(
    which: str,
    kinds: np.ndarray,
    ptypes: np.ndarray,
    membership: np.ndarray,
    not_cyclic: np.ndarray,
    not_redetermination: np.ndarray,
    peptides_only: bool = False,
) -> np.ndarray:
    """Which reference rows the null may be drawn from.

    Note what this does *not* intersect with: ``allowed``, the mask that defines the
    reference set.  The null is drawn from the rows ``allowed`` excludes -- the post-cutoff
    molecules, which are outside the reference set precisely because they were deposited
    after the models were trained.  That is the same position every benchmark peptide is in,
    and it is the whole point of this pool.

    ``membership`` -- which post-cutoff rule is in force -- is the only condition applied
    unconditionally.  ``not_cyclic`` and ``not_redetermination`` arrive as all-true unless
    their flags were passed, so by default every post-cutoff molecule of the right size is
    eligible whatever it is made of.
    """
    if which not in BACKGROUND_POOLS:
        raise SystemExit(
            f"unknown background pool {which!r}; choose from {sorted(BACKGROUND_POOLS)}"
        )
    mask = membership & not_cyclic & not_redetermination
    if peptides_only:
        mask = mask & (kinds == "polymer") & is_peptide_row(ptypes)
    return mask


def stratified_sample(
    eligible: np.ndarray,
    pool_heavy: np.ndarray,
    q_heavy: np.ndarray,
    n_target: int,
    n_bins: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[str]]:
    """Sample the null so its *size distribution* matches the queries', not just its range.

    A range match lets the null spread uniformly over 40-400 heavy atoms while the queries
    cluster at, say, 100-150.  Since how high a molecule can score depends on its own size,
    that residual mismatch leaks straight into the comparison.  Bins are quantiles of the
    query distribution, and each bin is drawn in proportion to the queries in it.

    Any bin where the reference set cannot supply its quota is reported, never quietly
    padded from elsewhere -- a silently reweighted null is worse than a short one.
    """
    edges = np.unique(np.quantile(q_heavy, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([q_heavy.min(), q_heavy.max() + 1], float)
    notes: List[str] = []
    picks: List[np.ndarray] = []

    # largest-remainder apportionment, so the per-bin quotas sum to exactly n_target
    # rather than to n_target +/- a few from rounding each bin independently
    quotas = []
    for b in range(edges.size - 1):
        lo, hi = edges[b], edges[b + 1]
        last = b == edges.size - 2
        in_q = (q_heavy >= lo) & ((q_heavy <= hi) if last else (q_heavy < hi))
        quotas.append(n_target * in_q.sum() / max(1, q_heavy.size))
    quotas = np.asarray(quotas, float)
    wants = np.floor(quotas).astype(int)
    leftover = int(n_target - wants.sum())
    if leftover > 0:
        for b in np.argsort(-(quotas - np.floor(quotas)))[:leftover]:
            wants[b] += 1

    for b in range(edges.size - 1):
        lo, hi = edges[b], edges[b + 1]
        last = b == edges.size - 2
        want = int(wants[b])
        if want == 0:
            continue
        in_p = (pool_heavy >= lo) & ((pool_heavy <= hi) if last else (pool_heavy < hi))
        candidates = eligible[in_p]
        if candidates.size == 0:
            notes.append(f"{int(lo)}-{int(hi)}: wanted {want}, reference has none")
            continue
        take = min(want, candidates.size)
        if take < want:
            notes.append(f"{int(lo)}-{int(hi)}: wanted {want}, reference has {candidates.size}")
        picks.append(rng.choice(candidates, size=take, replace=False))
    if not picks:
        return np.empty(0, np.int64), notes
    return np.sort(np.concatenate(picks)), notes


def size_match_weights(
    pool_heavy: np.ndarray, q_heavy: np.ndarray, n_bins: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Per-molecule weights that make the null's size distribution match the queries'.

    Subsampling to match the distribution can only work when every size bin has enough
    molecules to fill its quota.  When a bin runs short, ``stratified_sample`` takes what is
    there, and the result is *not* matched -- it is under-weighted in exactly the bins that
    were short, which on the real run were the middle ones where the benchmark is densest.

    Weighting fixes that without discarding anything.  Every eligible molecule is scored,
    and a molecule in a bin holding a fraction ``have`` of the null gets weight
    ``want / have``, where ``want`` is that bin's fraction of the *queries*.  The weighted
    distribution then matches the queries' exactly, and every molecule contributes.

    Returns the weights, the bin edges, and a note per bin the null cannot cover at all --
    a bin with no null molecules cannot be reweighted into existence, and its absence has to
    be reported rather than absorbed into its neighbours.
    """
    edges = np.unique(np.quantile(q_heavy, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([q_heavy.min(), q_heavy.max() + 1], float)
    qb = bin_of(q_heavy, edges)
    nb = bin_of(pool_heavy, edges)
    weights = np.zeros(pool_heavy.size, np.float64)
    notes: List[str] = []
    for k in range(edges.size - 1):
        want = float((qb == k).mean())
        have = float((nb == k).mean())
        if want == 0:
            continue
        if have == 0:
            notes.append(
                f"{int(edges[k])}-{int(edges[k + 1])}: {100 * want:.1f}% of the benchmark, "
                f"no null molecule of that size to represent it"
            )
            continue
        weights[nb == k] = want / have
    # molecules outside every query bin keep weight 0: they are outside the matched range
    if weights.sum() > 0:
        weights *= weights.size / weights.sum()  # mean weight 1, so "n" stays readable
    return weights, edges, notes


def effective_n(weights: np.ndarray) -> float:
    """Kish's effective sample size: how many equally-weighted molecules this is worth.

    A weighted sample of 2,000 in which a few molecules carry most of the weight carries
    less information than 2,000 equal ones, and this is the number that says how much less.
    """
    w = weights[weights > 0]
    return float(w.sum() ** 2 / np.square(w).sum()) if w.size else 0.0


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    keep = w > 0
    v, w = v[keep], w[keep]
    if v.size == 0:
        return float("nan")
    cum = np.cumsum(w) / w.sum()
    return float(v[int(np.searchsorted(cum, 0.5))])


def pool_composition(
    rows: np.ndarray, ref_order: np.ndarray, ridx: Dict[str, List[str]], top: int = 4
) -> str:
    """A one-line tally of what a null sample is actually made of."""
    tally: Dict[str, int] = {}
    for r in rows:
        o = int(ref_order[int(r)])
        if ridx["kind"][o] == "polymer":
            key = ridx["poly_type"][o] or "polymer (type unset)"
        else:
            key = "free ligand"
        tally[key] = tally.get(key, 0) + 1
    ranked = sorted(tally.items(), key=lambda kv: -kv[1])
    shown = ", ".join(f"{k} {v}" for k, v in ranked[:top])
    if len(ranked) > top:
        shown += f", +{len(ranked) - top} other classes"
    return shown


def build_row_facts(
    ridx: Dict[str, List[str]],
    ref_order: np.ndarray,
    entry_split: Dict[str, str],
    chain_classes: Dict[Tuple[str, str], Tuple[str, str]],
    kinds: np.ndarray,
    ptypes: np.ndarray,
    ref_heavy: np.ndarray,
    heavy_lo: int,
    heavy_hi: int,
    query_entries: Set[str],
    query_smiles: Set[str],
    null_membership: str = "any_post",
    peptides_only: bool = False,
    exclude_cyclic: bool = False,
    exclude_redetermination: bool = False,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Per reference row, the facts the null selects on, plus a reason string per row.

    ``post_only`` -- was every entry this molecule appears in released after the cutoff --
    is the only one computed unconditionally, because it is the pool's definition.  It comes
    from the entry split rather than from ``base_allowed``, since ``base_allowed`` also
    carries any manifest or query exclusions and those would otherwise change what counts as
    a new deposition.

    The other two are computed only when their flag is set, and default to all-true.  That
    matters for run time as much as for meaning: reading a molecule's SMILES with RDKit to
    look for a macrocycle costs milliseconds and a whole protein chain costs far more, so
    the cheap tests run first and only rows that survive them get parsed.  Testing every
    post-cutoff row instead means ~120k parses on the full PDB, most of them large chains,
    and turns a few seconds into the better part of an hour on one core.
    """
    n = ref_order.size
    post_only = np.zeros(n, bool)
    has_post = np.zeros(n, bool)
    not_cyclic = np.ones(n, bool)
    not_redet = np.ones(n, bool)
    reasons: List[str] = [""] * n

    for i, orig_np in enumerate(ref_order):
        orig = int(orig_np)
        srcs = [p for p in ridx["pdb_ids"][orig].split(",") if p]
        # unknown entries count as pre-cutoff, matching the reference-set rule above
        sides = [entry_split.get(p, "pre_cutoff") for p in srcs]
        # post_only: the molecule exists ONLY after the cutoff -- new chemistry.
        # has_post:  the molecule was deposited after the cutoff, whether or not the same
        #            molecule also existed before -- a new deposition.  The benchmark is
        #            selected the second way (its entry is post-cutoff, regardless of
        #            whether the peptide has a pre-cutoff twin -- 38 of them do), so
        #            has_post is the rule that puts the null in the same position.
        post_only[i] = bool(srcs) and all(x == "post_cutoff" for x in sides)
        has_post[i] = any(x == "post_cutoff" for x in sides)

    in_range = (ref_heavy >= heavy_lo) & (ref_heavy <= heavy_hi)
    membership = post_only if null_membership == "post_only" else has_post
    candidate = membership & in_range
    redeposited = int((has_post & ~post_only & in_range).sum())
    log(f"[info] reference rows in {heavy_lo}-{heavy_hi} heavy atoms deposited after the "
        f"cutoff: {int((has_post & in_range).sum())} -- of which {redeposited} are "
        f"re-depositions of a molecule that already existed before the cutoff, and "
        f"{int((post_only & in_range).sum())} exist only after it")
    log(f"[info] null membership rule '{null_membership}': "
        f"{int(candidate.sum())} rows eligible so far")

    if exclude_redetermination:
        for i in np.nonzero(candidate)[0]:
            orig = int(ref_order[int(i)])
            # entry id upper-cased, chain id verbatim -- see read_chain_classes
            klass, _d = chain_classes.get(
                (ridx["pdb_id"][orig].upper(), ridx["chain"][orig] or ""), ("", "")
            )
            not_redet[i] = klass in ("post_no_uniprot", "post_new_protein")
        candidate = candidate & not_redet
        log(f"[info] after dropping re-determinations of already-solved proteins: "
            f"{int(candidate.sum())}")

    if peptides_only:
        candidate = candidate & (kinds == "polymer") & is_peptide_row(ptypes)
        log(f"[info] after keeping polypeptide chains only: {int(candidate.sum())}")

    if exclude_cyclic:
        rows = np.nonzero(candidate)[0]
        n_cyclic = n_unparseable = 0
        t0 = time.time()
        for done, i in enumerate(rows, 1):
            cyc = smiles_is_cyclic(ridx["smiles"][int(ref_order[int(i)])])
            if cyc is None:
                n_unparseable += 1
                not_cyclic[i] = False  # unreadable, so not provably non-cyclic
            else:
                not_cyclic[i] = not cyc
                n_cyclic += int(cyc)
            if done % 5000 == 0:
                log(f"[info]   cyclicity {done}/{rows.size} ({time.time() - t0:.0f}s)")
        candidate = candidate & not_cyclic
        log(f"[info] cyclicity over {rows.size} candidate rows: {n_cyclic} cyclic, "
            f"{n_unparseable} unreadable SMILES (both kept out of the null), "
            f"{time.time() - t0:.0f}s")

    # How much of the null is the benchmark itself.  With no class filter the benchmark's own
    # peptides are eligible, which is intended -- a benchmark peptide in the null pulls the
    # null toward the benchmark and so makes the comparison harder, not easier -- but the
    # amount has to be visible rather than inferred.
    #
    # Two different counts, because they answer different questions.  "From a benchmark
    # entry" includes anything else that entry deposited and is therefore larger than the
    # benchmark itself; "is a benchmark molecule" matches the canonical SMILES and is the
    # number that says how much of the null literally is Pretzel.
    from_query_entry = np.zeros(n, bool)
    is_query_molecule = np.zeros(n, bool)
    for i in np.nonzero(candidate)[0]:
        orig = int(ref_order[int(i)])
        if any(p in query_entries for p in ridx["pdb_ids"][orig].split(",") if p):
            from_query_entry[i] = True
        if ridx["smiles"][orig] in query_smiles:
            is_query_molecule[i] = True
    log(f"[info] eligible for the null before size matching: {int(candidate.sum())} "
        f"-- {int((candidate & from_query_entry).sum())} come from a benchmark entry, and "
        f"{int((candidate & is_query_molecule).sum())} are a benchmark peptide molecule "
        f"itself (matched on canonical SMILES)")

    tested = []
    if peptides_only:
        tested.append("polypeptide chain")
    tested.append("not cyclic" if exclude_cyclic else "cyclicity not tested")
    if exclude_redetermination:
        tested.append("not a re-determination")
    for i in np.nonzero(candidate)[0]:
        orig = int(ref_order[int(i)])
        _k, detail = chain_classes.get(
            (ridx["pdb_id"][orig].upper(), ridx["chain"][orig] or ""), ("", "")
        )
        reasons[i] = (
            f"released on/after the cutoff; "
            f"{ridx['poly_type'][orig] or ridx['kind'][orig]}, "
            f"{ridx['n_residues'][orig]} residues, {ridx['n_heavy_atoms'][orig]} heavy "
            f"atoms; {'; '.join(tested)}"
            + (f"; {detail}" if exclude_redetermination and detail else "")
        )
    return ({"post_only": post_only, "has_post": has_post, "membership": membership,
             "not_cyclic": not_cyclic,
             "not_redetermination": not_redet,
             "from_query_entry": from_query_entry,
             "is_query_molecule": is_query_molecule}, reasons)


def run_background(
    which: str,
    opts,
    ref: CountFPMatrix,
    allowed: np.ndarray,
    ref_order: np.ndarray,
    ridx: Dict[str, List[str]],
    q_heavy: np.ndarray,
    ref_heavy: np.ndarray,
    kinds: np.ndarray,
    ptypes: np.ndarray,
    variant: str,
    row_facts: Dict[str, np.ndarray],
    row_reason: List[str],
) -> Optional[Dict[str, object]]:
    """Nearest-neighbour scores for a size-matched sample of new depositions -- the null."""
    lo, hi = int(q_heavy.min()), int(q_heavy.max())
    eligible_mask = (
        pool_mask(
            which, kinds, ptypes,
            row_facts["membership"],
            row_facts["not_cyclic"],
            row_facts["not_redetermination"],
            peptides_only=opts.null_peptides_only,
        )
        & (ref_heavy >= lo)
        & (ref_heavy <= hi)
    )
    pool = np.nonzero(eligible_mask)[0]
    if pool.size == 0:
        log(f"[warn] null '{which}': nothing in scope, skipped")
        return None
    rng = np.random.default_rng(opts.background_seed)
    short: List[str] = []
    weights: Optional[np.ndarray] = None
    if opts.background_size_match == "weight":
        # score everything eligible (uniformly thinned only if it exceeds --background,
        # which bounds the run time), then weight it to the query size distribution
        if pool.size > opts.background:
            pick = np.sort(rng.choice(pool, size=opts.background, replace=False))
        else:
            pick = pool
        weights, _edges, short = size_match_weights(
            ref_heavy[pick], q_heavy, opts.background_size_bins
        )
        if weights.sum() <= 0:
            log(f"[warn] null '{which}': no molecule falls in any query size bin, skipped")
            return None
    elif opts.background_size_match == "distribution":
        pick, short = stratified_sample(
            pool, ref_heavy[pool], q_heavy, opts.background, opts.background_size_bins, rng
        )
        if pick.size == 0:
            log(f"[warn] null '{which}': stratified sampling drew nothing, skipped")
            return None
    else:
        pick = np.sort(rng.choice(pool, size=min(opts.background, pool.size), replace=False))
    log(
        f"[info] null '{which}': {pick.size} of {pool.size} eligible molecules "
        f"({lo}-{hi} heavy atoms, size match by {opts.background_size_match}), "
        f"each against the rest of the reference set"
    )
    if weights is not None:
        log(f"[info] null '{which}': size-matched by weighting, effective sample size "
            f"{effective_n(weights):.0f} (weights run "
            f"{weights[weights > 0].min():.2f}-{weights.max():.2f}; "
            f"{int((weights == 0).sum())} molecules fall outside every query size bin and "
            f"contribute nothing)")
    log(f"[info] null '{which}': made of {pool_composition(pick, ref_order, ridx)}")

    # How much of the *drawn* null is the benchmark.  The weighted share is the one that
    # matters: a molecule carrying weight 5 moves the median five times as much as one
    # carrying weight 1, so a count alone would understate or overstate its influence.
    own_mol = row_facts["is_query_molecule"][pick]
    own_ent = row_facts["from_query_entry"][pick]
    if weights is not None and weights.sum() > 0:
        share_mol = 100 * weights[own_mol].sum() / weights.sum()
        share_ent = 100 * weights[own_ent].sum() / weights.sum()
    else:
        share_mol = 100 * own_mol.mean() if own_mol.size else 0.0
        share_ent = 100 * own_ent.mean() if own_ent.size else 0.0
    log(f"[info] null '{which}': of the {pick.size} drawn, {int(own_ent.sum())} come from a "
        f"benchmark entry ({share_ent:.1f}% of the null's weight) and {int(own_mol.sum())} "
        f"are a benchmark peptide molecule itself ({share_mol:.1f}% of the weight)")
    for note in short:
        log(f"[warn] null '{which}': size bin {note}")

    # Nothing is hidden from a null molecule while it is scored, and under ``any_post`` the
    # reason is no longer that the pool is post-cutoff-only -- it is not.  A null molecule
    # that also has a pre-cutoff deposition is in the reference set and will match itself at
    # 1.0, which is correct rather than a leak: a benchmark peptide with a pre-cutoff twin
    # is scored the same way, and 38 of them are.  Hiding those rows would restore exactly
    # the asymmetry that ``post_only`` used to introduce.
    log(f"[info] null '{which}': no rows hidden -- a null molecule with a pre-cutoff "
        f"deposition is meant to match it, on the same terms as a benchmark peptide with a "
        f"pre-cutoff twin")

    t0 = time.time()
    sub = ref.gather([int(r) for r in pick])
    bg = run_search(sub, ref, allowed, range(sub.n), 1, opts.procs)
    sims = np.asarray([float(s[0]) if len(s) else np.nan for _, _, s, _ in bg], np.float64)

    # What the drawn null is actually made of, in the two terms that decide how the figure
    # reads.  Both are properties the benchmark has too, which is the point: under the
    # ``any_post`` membership rule a null molecule may already have existed before the
    # cutoff, in which case it is in the reference set and matches itself at 1.0 -- exactly
    # the position of the benchmark peptides that have a pre-cutoff twin.  A null that
    # reported neither number would look like a sample of new chemistry when it is a sample
    # of new depositions.  Weighted shares, because a molecule carrying five times the
    # weight moves the median five times as far.
    drawn = np.asarray([int(pick[int(row)]) for row, _, _, _ in bg])
    w_drawn = (np.ones(drawn.size) if weights is None
               else np.asarray([float(weights[int(row)]) for row, _, _, _ in bg]))
    w_total = float(w_drawn.sum())

    def _drawn_share(mask: np.ndarray) -> Tuple[int, float]:
        n_m = int(mask.sum())
        pct = 100 * float(w_drawn[mask].sum()) / w_total if w_total > 0 else 0.0
        return n_m, pct

    n_exact_null, pct_exact_null = _drawn_share(np.isfinite(sims) & (sims >= 1.0))
    n_redep_null, pct_redep_null = _drawn_share(
        row_facts["has_post"][drawn] & ~row_facts["post_only"][drawn])
    # Cyclicity is measured here rather than read from ``not_cyclic``: that array is only
    # populated when --null-exclude-cyclic is in force, so reading it would report zero
    # cyclic molecules whenever the filter is off -- precisely the case where the number is
    # worth having.  1,600 SMILES is well under a second.
    cyc_mask = np.zeros(drawn.size, bool)
    n_cyc_unreadable = 0
    for k, r in enumerate(drawn):
        cyc = smiles_is_cyclic(ridx["smiles"][int(ref_order[int(r)])])
        if cyc is None:
            n_cyc_unreadable += 1
        else:
            cyc_mask[k] = bool(cyc)
    n_cyc_null, pct_cyc_null = _drawn_share(cyc_mask)
    log(f"[info] null '{which}': of the {int(drawn.size)} drawn, {n_exact_null} "
        f"({pct_exact_null:.1f}% of weight) match a pre-cutoff molecule exactly, and "
        f"{n_redep_null} ({pct_redep_null:.1f}%) are re-depositions of a molecule that "
        f"already existed before the cutoff")
    log(f"[info] null '{which}': {n_cyc_null} of the drawn ({pct_cyc_null:.1f}% of weight) "
        f"are cyclic"
        + (f", {n_cyc_unreadable} unreadable" if n_cyc_unreadable else "")
        + (" (the filter was on, so these are molecules its SMILES test did not catch)"
           if opts.null_exclude_cyclic else
           " -- not filtered out, so the null samples the period on the same terms as the "
           "benchmark"))

    path = os.path.join(opts.out, f"background_{which}_{variant}.tsv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("ref_row\tpdb_id\tchain\tcomp_id\tkind\tpoly_type\tn_heavy_atoms\t"
                 "size_match_weight\tmax_similarity\tis_cyclic\n")
        for k, ((row, _, _, _), sim) in enumerate(zip(bg, sims)):
            orig = int(ref_order[int(pick[row])])
            w = 1.0 if weights is None else float(weights[int(row)])
            fh.write(
                f"{orig}\t{ridx['pdb_id'][orig]}\t{ridx['chain'][orig]}\t"
                f"{ridx['comp_id'][orig]}\t{ridx['kind'][orig]}\t{ridx['poly_type'][orig]}\t"
                f"{ridx['n_heavy_atoms'][orig]}\t{w:.4f}\t{sim:.4f}\t"
                f"{int(bool(cyc_mask[k]))}\n"
            )

    # The hand-off CSV: which chains are in this null, and why each one qualified.
    csv_path = os.path.join(opts.out, f"null_{which}_{variant}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pdb", "chain", "selection_reason"])
        for (row, _, _, _), sim in zip(bg, sims):
            r = int(pick[row])
            orig = int(ref_order[r])
            w = 1.0 if weights is None else float(weights[int(row)])
            reason = row_reason[r]
            if row_facts["is_query_molecule"][r]:
                reason += "; IS a benchmark peptide"
            elif row_facts["from_query_entry"][r]:
                reason += "; from a benchmark entry"
            if weights is not None:
                reason += (f"; size-match weight {w:.2f}" if w > 0
                           else "; size-match weight 0 (outside every benchmark size bin)")
            writer.writerow([
                ridx["pdb_id"][orig],
                ridx["chain"][orig] or ridx["comp_id"][orig],
                reason,
            ])
    log(f"[info] null '{which}': wrote {csv_path}")
    heavy = np.asarray([ref_heavy[int(pick[row])] for row, _, _, _ in bg], np.float64)
    keep = np.isfinite(sims)
    w_keep = (np.ones(keep.sum()) if weights is None
              else np.asarray([weights[int(row)] for row, _, _, _ in bg])[keep])
    med = (float(np.median(sims[keep])) if weights is None
           else weighted_median(sims[keep], w_keep))
    log(f"[info] null '{which}': median {med:.3f} ({time.time() - t0:.0f}s)")
    return {
        "pool": which,
        "pool_label": BACKGROUND_POOLS[which][0],
        "pool_description": BACKGROUND_POOLS[which][1],
        "n": int(keep.sum()),
        "n_eligible": int(pool.size),
        "heavy_atom_range": [lo, hi],
        "size_match": opts.background_size_match,
        "membership_rule": opts.null_membership,
        "n_exact_match_pre_cutoff": n_exact_null,
        "weight_share_exact_match_pct": round(pct_exact_null, 2),
        "n_redeposited": n_redep_null,
        "weight_share_redeposited_pct": round(pct_redep_null, 2),
        "n_cyclic": n_cyc_null,
        "weight_share_cyclic_pct": round(pct_cyc_null, 2),
        "excluded_cyclic": bool(opts.null_exclude_cyclic),
        "size_bins_short": short,
        "composition": pool_composition(pick, ref_order, ridx, top=99),
        "median": med,
        "median_unweighted": float(np.median(sims[keep])),
        "n_benchmark_molecules_in_null": int(own_mol.sum()),
        "n_from_benchmark_entry_in_null": int(own_ent.sum()),
        "weight_share_benchmark_molecules_pct": round(float(share_mol), 2),
        "weight_share_from_benchmark_entry_pct": round(float(share_ent), 2),
        "effective_n": (None if weights is None else effective_n(w_keep)),
        "tsv": path,
        "csv": csv_path,
        "variant": variant,
        "_sims": sims[keep],
        "_heavy": heavy[keep],
        "_weights": w_keep,
    }


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------


def variant_name(max_residues: int) -> str:
    return "all" if max_residues <= 0 else f"res_le_{max_residues}"


def write_variant(
    out_dir: str,
    name: str,
    results,
    qidx: Dict[str, List[str]],
    ridx: Dict[str, List[str]],
    ref_order: np.ndarray,
    q_total: np.ndarray,
    cyclization: Optional[List[str]] = None,
) -> Dict[str, object]:
    """One TSV of best matches, one of the full top-k, and the numbers for the summary."""
    nov_path = os.path.join(out_dir, f"novelty_{name}.tsv")
    nb_path = os.path.join(out_dir, f"neighbors_{name}.tsv")
    # The CSV is the same content as the TSV, in the column order the downstream join wants:
    # the four identifying/score columns first, then the cyclization label, then the
    # provenance columns.  Same rows, same values -- only the leading order and the two
    # column names (pdb, novelty_score) differ, so nobody has to decide which file is
    # authoritative.
    csv_path = os.path.join(out_dir, f"novelty_{name}.csv")
    csv_rows: List[List[str]] = []
    cyc = cyclization or [""] * len(qidx["pdb_id"])

    best_sims: List[float] = []
    best_sims_ne: List[float] = []
    query_rows: List[int] = []
    ceilings: List[int] = []
    best_res: List[int] = []

    nov_cols = [
        "pdb_id", "chain", "n_heavy_atoms", "max_similarity", "max_similarity_excl_identical",
        "best_pdb_id", "best_chain", "best_comp_id", "best_kind", "best_n_residues",
        "best_n_heavy_atoms", "best_n_source_entries", "size_ceiling_total", "rows_scanned",
        "cyclization_method", "best_smiles",
    ]
    # the CSV's leading four are fixed by what joins onto them downstream; the rest follow
    # the TSV.  best_smiles stays last in both, being the one field that can be kilobytes.
    csv_cols = [
        "pdb", "chain", "n_heavy_atoms", "novelty_score", "cyclization_method",
        "max_similarity_excl_identical", "best_pdb_id", "best_chain", "best_comp_id",
        "best_kind", "best_n_residues", "best_n_heavy_atoms", "best_n_source_entries",
        "size_ceiling_total", "rows_scanned", "best_smiles",
    ]
    nb_cols = [
        "pdb_id", "chain", "rank", "similarity", "identical_smiles",
        "ref_pdb_id", "ref_chain", "ref_comp_id", "ref_kind", "ref_poly_type",
        "ref_n_residues", "ref_n_heavy_atoms", "ref_n_source_entries", "ref_pdb_ids",
        "ref_smiles",
    ]

    with open(nov_path, "w", encoding="utf-8") as nov, open(nb_path, "w", encoding="utf-8") as nb:
        nov.write("\t".join(nov_cols) + "\n")
        nb.write("\t".join(nb_cols) + "\n")
        for qrow, rrows, sims, scanned in results:
            q_pdb = qidx["pdb_id"][qrow]
            q_chain = qidx["chain"][qrow]
            q_smiles = qidx["smiles"][qrow]
            q_heavy = qidx["n_heavy_atoms"][qrow]

            tq = int(q_total[qrow])
            best_ne = 0.0
            for rank, (rr, sim) in enumerate(zip(rrows, sims), 1):
                orig = int(ref_order[rr])
                identical = ridx["smiles"][orig] == q_smiles
                if not identical and sim > best_ne:
                    best_ne = float(sim)
                nb.write(
                    "\t".join(
                        [
                            q_pdb, q_chain, str(rank), f"{float(sim):.4f}",
                            "1" if identical else "0",
                            ridx["pdb_id"][orig], ridx["chain"][orig], ridx["comp_id"][orig],
                            ridx["kind"][orig], ridx["poly_type"][orig],
                            ridx["n_residues"][orig], ridx["n_heavy_atoms"][orig],
                            ridx["n_records"][orig], ridx["pdb_ids"][orig][:400],
                            ridx["smiles"][orig],
                        ]
                    )
                    + "\n"
                )

            if len(rrows) == 0:
                # no reference molecule survived the filters -- record the query anyway so
                # the variants stay row-aligned and the gap is visible rather than silent
                fields = {
                    "pdb_id": q_pdb, "chain": q_chain, "n_heavy_atoms": q_heavy,
                    "max_similarity": "", "max_similarity_excl_identical": "",
                    "best_pdb_id": "", "best_chain": "", "best_comp_id": "",
                    "best_kind": "", "best_n_residues": "", "best_n_heavy_atoms": "",
                    "best_n_source_entries": "", "size_ceiling_total": "",
                    "rows_scanned": str(scanned), "cyclization_method": cyc[qrow],
                    "best_smiles": "",
                }
                nov.write("\t".join(fields[c] for c in nov_cols) + "\n")
                csv_rows.append([fields.get(CSV_TO_TSV.get(c, c), "") for c in csv_cols])
                best_sims.append(float("nan"))
                best_sims_ne.append(float("nan"))
                query_rows.append(qrow)
                continue
            top = int(ref_order[int(rrows[0])])
            # the MinMax bound: nothing whose total count exceeds this could have beaten the
            # answer above, whatever its chemistry.  This is what justifies a size filter --
            # see size_ceiling_evidence in summary.json.
            ceiling = int(tq / float(sims[0])) if float(sims[0]) > 0 else 0
            fields = {
                "pdb_id": q_pdb, "chain": q_chain, "n_heavy_atoms": q_heavy,
                "max_similarity": f"{float(sims[0]):.4f}",
                "max_similarity_excl_identical": f"{best_ne:.4f}",
                "best_pdb_id": ridx["pdb_id"][top], "best_chain": ridx["chain"][top],
                "best_comp_id": ridx["comp_id"][top], "best_kind": ridx["kind"][top],
                "best_n_residues": ridx["n_residues"][top],
                "best_n_heavy_atoms": ridx["n_heavy_atoms"][top],
                "best_n_source_entries": ridx["n_records"][top],
                "size_ceiling_total": str(ceiling), "rows_scanned": str(scanned),
                "cyclization_method": cyc[qrow], "best_smiles": ridx["smiles"][top],
            }
            nov.write("\t".join(fields[c] for c in nov_cols) + "\n")
            csv_rows.append([fields.get(CSV_TO_TSV.get(c, c), "") for c in csv_cols])
            ceilings.append(ceiling)
            best_res.append(int(ridx["n_residues"][top] or 0))
            best_sims.append(float(sims[0]))
            best_sims_ne.append(best_ne)
            query_rows.append(qrow)

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(csv_cols)
        writer.writerows(csv_rows)

    arr = np.asarray(best_sims, np.float64)
    arr_ne = np.asarray(best_sims_ne, np.float64)
    have = np.isfinite(arr)
    stats = {
        "n_queries": int(arr.size),
        "n_without_match": int((~have).sum()),
        "median_max_similarity": float(np.median(arr[have])) if have.any() else None,
        "mean_max_similarity": float(arr[have].mean()) if have.any() else None,
        "n_exact_matches": int((arr[have] >= 0.999).sum()),
        "median_max_similarity_excl_identical": (
            float(np.median(arr_ne[have])) if have.any() else None
        ),
        "novelty_tsv": nov_path,
        "neighbors_tsv": nb_path,
        "novelty_csv": csv_path,
    }
    if ceilings:
        stats["largest_possible_competitor_total"] = int(max(ceilings))
        stats["largest_winning_reference_n_residues"] = int(max(best_res))
    return {
        "stats": stats,
        "sims": arr,
        "sims_ne": arr_ne,
        "query_rows": query_rows,
        "ceilings": ceilings,
    }


def weighted_ecdf(values: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Points of the empirical cumulative distribution: fraction at or below each value.

    No binning, so nothing depends on a bin count, and a spike -- 38 peptides whose exact
    molecule is already deposited, all sitting at 1.0 -- shows as a vertical jump instead of
    being smeared across neighbouring bins.
    """
    order = np.argsort(values)
    v, w = values[order], weights[order]
    keep = w > 0
    v, w = v[keep], w[keep]
    if v.size == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])
    cum = np.cumsum(w) / w.sum()
    return np.concatenate([[0.0], v, [1.0]]), np.concatenate([[0.0], cum, [1.0]])


def reflected_kde(
    values: np.ndarray, weights: np.ndarray, grid: np.ndarray, lo=0.0, hi=1.0
) -> np.ndarray:
    """A Gaussian kernel density estimate on ``[lo, hi]``, written out in numpy.

    Reflected at both ends because similarity is bounded: without that, a distribution
    pressed against 1.0 leaks probability past it and the curve dips exactly where the
    interesting mass is.  Bandwidth is Silverman's rule on the effective sample size.

    Hand-rolled rather than taken from scipy so this script keeps running in the bare
    environment the archive pass uses.
    """
    w = weights / weights.sum()
    n_eff = max(2.0, effective_n(weights))
    mean = float((w * values).sum())
    sd = float(np.sqrt(max(1e-12, (w * (values - mean) ** 2).sum())))
    q1, q3 = np.percentile(values, [25, 75])
    spread = min(sd, (q3 - q1) / 1.349) if q3 > q1 else sd
    bw = max(0.01, 0.9 * spread * n_eff ** -0.2)
    dens = np.zeros_like(grid)
    for centres in (values, 2 * lo - values, 2 * hi - values):
        z = (grid[:, None] - centres[None, :]) / bw
        dens += (np.exp(-0.5 * z * z) * w[None, :]).sum(axis=1)
    return dens / (bw * np.sqrt(2 * np.pi))


def plot_histograms(out_dir: str, per_variant, backgrounds, colors,
                    null_style: str = "step", split_groups=None,
                    suffix: str = "", hist_style: str = "step",
                    n_bins: int = 50) -> str:
    """The figure.  ``hist_style`` picks how the distributions are drawn.

    ``step`` bins them, which is honest but gets hard to read with four series: at 50 bins
    and 77 peptides in the smallest group there are barely one or two peptides per bin, so
    each outline is mostly sampling noise and four of them cross constantly.  ``ecdf`` draws
    cumulative curves instead -- monotone, so they cannot produce that jagged crossing, with
    no bin count to choose and the median readable where each curve crosses 0.5.  ``kde``
    smooths the same data into density curves, which reads well but blurs the spike at 1.0.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bins = np.linspace(0, 1, n_bins + 1)
    grid = np.linspace(0, 1, 512)

    # Only the first size variant is drawn: the extra variants exist to prove the size bound
    # is not doing the work, and that argument lives in summary.json's n_changed_vs_all, not
    # in a second near-identical curve on the figure.
    name = next(iter(per_variant))
    q = per_variant[name]["sims"]
    rows = per_variant[name]["query_rows"]
    finite = np.isfinite(q)

    # (label, values, weights, colour, is_null) -- collected first so every style draws the
    # same series and only the drawing differs
    series: List[Tuple[str, np.ndarray, np.ndarray, object, bool]] = []
    if split_groups:
        for i, (label, mask) in enumerate(
            sorted(split_groups.items(), key=lambda kv: -kv[1].sum())
        ):
            sims = q[finite & mask[rows] if mask.size else finite]
            if sims.size:
                series.append((label, sims, np.ones(sims.size), f"C{i}", False))
    else:
        sims = q[finite]
        series.append(("Pretzel cyclic peptides", sims, np.ones(sims.size),
                       colors["internal"], False))
    for bg in backgrounds or []:
        sims = bg["_sims"]
        if sims.size == 0:
            continue
        w = bg.get("_weights")
        w = np.ones(sims.size) if w is None else np.asarray(w, np.float64)
        n_txt = (f"n={sims.size}" if bg.get("effective_n") is None
                 else f"n={sims.size}, effective {bg['effective_n']:.0f}")
        series.append((f"{bg['pool_label']} ({n_txt})", sims, w, colors["null"], True))

    for label, vals, wts, colour, is_null in series:
        med = weighted_median(vals, wts)
        full = f"{label}, median {med:.2f}" if is_null else \
               f"{label} (n={vals.size}, median {med:.2f})"
        if hist_style == "ecdf":
            x, y = weighted_ecdf(vals, wts)
            if is_null and null_style == "hatch":
                ax.fill_between(x, 0, y, step="post", facecolor="none",
                                edgecolor=colour, hatch="///", linewidth=1.2, label=full)
            else:
                ax.plot(x, y, drawstyle="steps-post", color=colour, label=full,
                        linewidth=2.0, linestyle="--" if is_null else "-")
        elif hist_style == "kde":
            dens = reflected_kde(vals, wts, grid)
            if is_null and null_style == "hatch":
                ax.fill_between(grid, 0, dens, facecolor="none", edgecolor=colour,
                                hatch="///", linewidth=1.2, label=full)
            else:
                ax.plot(grid, dens, color=colour, label=full, linewidth=2.0,
                        linestyle="--" if is_null else "-")
        else:
            # fraction per bin, not counts: a few hundred benchmark peptides against a few
            # thousand null molecules would make the null tower over the benchmark
            style = dict(bins=bins, weights=wts / wts.sum(), label=full)
            if is_null and null_style == "hatch":
                ax.hist(vals, **style, histtype="stepfilled", facecolor="none",
                        edgecolor=colour, hatch="///", linewidth=1.2)
            elif is_null:
                ax.hist(vals, **style, histtype="step", linewidth=1.8, linestyle="--",
                        color=colour)
            elif split_groups:
                ax.hist(vals, **style, histtype="step", linewidth=2.0, color=colour)
            else:
                ax.hist(vals, **style, alpha=0.75, color=colour)

    if hist_style == "ecdf":
        ax.axhline(0.5, color="0.7", linewidth=0.8, zorder=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("fraction of molecules at or below")
    elif hist_style == "kde":
        ax.set_ylim(bottom=0)
        ax.set_ylabel("density")
    else:
        ax.set_ylabel("fraction of molecules")

    ax.set_xlabel("similarity to nearest molecule in the pre-cutoff PDB\n"
                  "(count-ECFP4 MinMax Tanimoto)")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, f"novelty_hist{suffix}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


#: The CSV's two renamed columns, mapped back to the TSV field they carry.  Renamed rather
#: than duplicated so the leading four columns read the way the downstream join expects.
CSV_TO_TSV = {"pdb": "pdb_id", "novelty_score": "max_similarity"}

MIN_BIN_FOR_MEDIAN = 5  # bins thinner than this are left out of the median line, not drawn


def size_bin_edges(q_heavy: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(q_heavy, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([q_heavy.min(), q_heavy.max() + 1], float)
    return edges


def bin_of(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Index of the size bin each value falls in, ``-1`` outside the range."""
    idx = np.digitize(values, edges[1:-1], right=False)
    idx = np.where((values < edges[0]) | (values > edges[-1]), -1, idx)
    return idx


#: A split with more groups than this is almost certainly the wrong column, not a real
#: category set: the figure becomes unreadable and the per-group counts get too small to
#: quote.  Raised only by editing this, because the fix is nearly always a different column.
MAX_SPLIT_GROUPS = 6


def read_annotations(path: str, column: str) -> Dict[Tuple[str, str], str]:
    """``(pdb_id, chain) -> value`` from an annotation CSV.

    Two shapes are accepted.  A CSV with a chain column (``predictions_data_merged.csv``
    has ``pdb`` and ``chain``) is read per chain, which is what the split wants: six of the
    benchmark's entries deposited peptides whose cyclization differs between chains, and
    keying by entry would give all of them one label.  A CSV with only an entry column
    (``peptides_list.csv``) is read per entry and every chain of that entry
    inherits the value; the chain part of the key is left empty and matched as a fallback.

    The column's values are used as the group labels verbatim.  Nothing is collapsed or
    renamed here -- if the categories need changing, they get changed in whatever produces
    the CSV, where the chemistry is decided, not in a rule buried in the plotting code.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if column not in fields:
            raise SystemExit(f"{path}: no column {column!r} (has {fields})")
        id_col = next((c for c in ("pdb", "pdb_id", "entry_id") if c in fields), None)
        if id_col is None:
            raise SystemExit(f"{path}: no pdb / pdb_id / entry_id column (has {fields})")
        chain_col = next((c for c in ("chain", "auth_chain") if c in fields), None)
        out: Dict[Tuple[str, str], str] = {}
        for row in reader:
            pid = (row.get(id_col) or "").strip().upper()
            value = (row.get(column) or "").strip()
            if not pid or not value:
                continue
            chain = (row.get(chain_col) or "").strip() if chain_col else ""
            out[(pid, chain)] = value
    keying = ("(entry, chain)" if chain_col
              else "entry only -- every chain of an entry inherits its value")
    log(f"[info] annotations: {len(out)} rows from {os.path.basename(path)}, "
        f"keyed by {keying}")
    return out


def annotation_values(
    qidx: Dict[str, List[str]], annotations: Dict[Tuple[str, str], str]
) -> List[str]:
    """The annotation value for each query row, or ``""`` where there is none.

    Looked up once and reused by both the output files and the figure split, so the two can
    never disagree about which peptide is in which group.
    """
    out: List[str] = []
    for pid, chain in zip(qidx["pdb_id"], qidx["chain"]):
        pid = pid.strip().upper()
        chain = (chain or "").strip()
        # per-chain first, then the per-entry fallback for a CSV without a chain column
        out.append(annotations.get((pid, chain)) or annotations.get((pid, "")) or "")
    missing = [f"{p}_{c}" for p, c, v in zip(qidx["pdb_id"], qidx["chain"], out) if not v]
    if missing:
        log(f"[warn] {len(missing)} peptides have no annotation; they carry an empty "
            f"cyclization_method in the outputs and are left out of the split figures: "
            f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    return out


def split_masks(values: Sequence[str]) -> Dict[str, np.ndarray]:
    """One boolean mask per distinct annotation value, indexed by query row."""
    n = len(values)
    groups: Dict[str, np.ndarray] = {}
    for i, value in enumerate(values):
        if value:
            groups.setdefault(value, np.zeros(n, bool))[i] = True
    for g, m in sorted(groups.items(), key=lambda kv: -kv[1].sum()):
        log(f"[info] split: {int(m.sum())} peptides are '{g}'")
    if len(groups) > MAX_SPLIT_GROUPS:
        raise SystemExit(
            f"the split column gave {len(groups)} distinct values, more than "
            f"{MAX_SPLIT_GROUPS}: {sorted(groups)[:8]}. That is almost certainly the wrong "
            f"column for a figure split."
        )
    return groups


def split_group_stats(per_variant, label: str, mask: np.ndarray) -> Dict[str, object]:
    """Count and quartiles for one benchmark group, per size variant.

    Quoted alongside the split figures so the numbers behind them do not have to be read
    back off a picture.
    """
    out: Dict[str, object] = {"label": label}
    for name, v in per_variant.items():
        sims = np.asarray(v["sims"], np.float64)
        rows = np.asarray(v["query_rows"], int)
        sel = np.isfinite(sims) & mask[rows]
        vals = sims[sel]
        out[name] = {
            "n": int(vals.size),
            "median": float(np.median(vals)) if vals.size else None,
            "q1": float(np.percentile(vals, 25)) if vals.size else None,
            "q3": float(np.percentile(vals, 75)) if vals.size else None,
        }
    return out


def size_groups(per_variant, backgrounds, q_heavy, colors, split=None):
    """``(label, heavy atoms, similarities, colour, marker)`` for the benchmark and the null.

    With ``split`` -- a mapping of group label to a per-query boolean mask -- the benchmark
    contributes one series per group instead of one overall.
    """
    variant = backgrounds[0]["variant"] if backgrounds else list(per_variant)[0]
    rows = per_variant[variant]["query_rows"]
    sims = np.asarray(per_variant[variant]["sims"], np.float64)
    heavy = np.asarray([q_heavy[r] for r in rows], np.float64)
    keep = np.isfinite(sims) & (heavy > 0)
    groups = []
    if split:
        for i, (label, mask) in enumerate(sorted(split.items(), key=lambda kv: -kv[1].sum())):
            sel = keep & mask[rows]
            groups.append((label, heavy[sel], sims[sel], f"C{i}", "o"))
    else:
        groups.append(
            ("Pretzel cyclic peptides", heavy[keep], sims[keep], colors["internal"], "o")
        )
    for bg in backgrounds or []:
        groups.append((bg["pool_label"], bg["_heavy"], bg["_sims"], colors["null"], "s"))
    return variant, groups


def plot_novelty_vs_size(out_dir, groups, edges, variant, suffix: str = ""):
    """Every score against molecule size, with a binned median per group.

    This is the panel that shows the mechanism rather than the result: how high a molecule
    *can* score under MinMax Tanimoto depends on its own size, so the trend here is what
    tells you whether a benchmark-null gap elsewhere is chemistry or arithmetic.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for label, hx, sy, colour, marker in groups:
        ax.scatter(hx, sy, s=14, alpha=0.4, color=colour, marker=marker, linewidths=0)
        idx = bin_of(hx, edges)
        centres, meds = [], []
        for b in range(edges.size - 1):
            m = idx == b
            if m.sum() >= MIN_BIN_FOR_MEDIAN:  # a median of three points is not a trend
                centres.append(np.sqrt(edges[b] * edges[b + 1]))
                meds.append(np.median(sy[m]))
        if centres:
            ax.plot(centres, meds, color=colour, linewidth=2, marker=marker,
                    markersize=5, label=f"{label} (median)")
    ax.set_xscale("log")
    ax.set_xlabel("heavy atoms")
    ax.set_ylabel("similarity to nearest pre-cutoff PDB molecule")
    ax.set_ylim(0, 1)
    # every size bin can fall below MIN_BIN_FOR_MEDIAN on a small run, leaving nothing
    # labelled; matplotlib warns about an empty legend, so only ask for one when it has
    # something to show
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"novelty against molecule size ({variant})", fontsize=11)
    fig.tight_layout()
    path = os.path.join(out_dir, f"novelty_vs_size{suffix}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_novelty_by_bin(out_dir, groups, edges, variant, suffix: str = ""):
    """Benchmark against each null, per size bin, as paired boxes.

    Reading the gap needs the comparison held at fixed size, which is what this is for.  A
    gap that opens in one band only is a different claim from one that holds across the
    range.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    n_groups = len(groups)
    width = 0.8 / n_groups
    table = []
    for g, (label, hx, sy, colour, _) in enumerate(groups):
        idx = bin_of(hx, edges)
        data, pos = [], []
        for b in range(edges.size - 1):
            m = idx == b
            data.append(sy[m] if m.sum() else np.array([np.nan]))
            pos.append(b + (g - (n_groups - 1) / 2) * width)
            table.append(
                {
                    "size_bin": f"{int(edges[b])}-{int(edges[b + 1])}",
                    "group": label,
                    "n": int(m.sum()),
                    "median": float(np.median(sy[m])) if m.sum() else float("nan"),
                    "q25": float(np.quantile(sy[m], 0.25)) if m.sum() else float("nan"),
                    "q75": float(np.quantile(sy[m], 0.75)) if m.sum() else float("nan"),
                }
            )
        bp = ax.boxplot(data, positions=pos, widths=width * 0.85, showfliers=False,
                        patch_artist=True, medianprops={"color": "black", "linewidth": 1.2})
        for box in bp["boxes"]:
            box.set(facecolor=colour, alpha=0.55, linewidth=0.6)
        bp["boxes"][0].set_label(label)
    ax.set_xticks(range(edges.size - 1))
    ax.set_xticklabels(
        [f"{int(edges[b])}-{int(edges[b + 1])}" for b in range(edges.size - 1)],
        rotation=45, ha="right", fontsize=9,
    )
    ax.set_xlabel("heavy atoms (quantile bins of the benchmark)")
    ax.set_ylabel("similarity to nearest pre-cutoff PDB molecule")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"benchmark vs null, per size bin ({variant})", fontsize=11)
    fig.tight_layout()
    path = os.path.join(out_dir, f"novelty_by_size_bins{suffix}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)

    tsv = os.path.join(out_dir, "novelty_by_size.tsv")
    with open(tsv, "w", encoding="utf-8") as fh:
        fh.write("size_bin\tgroup\tn\tmedian\tq25\tq75\n")
        for row in table:
            fh.write(
                f"{row['size_bin']}\t{row['group']}\t{row['n']}\t{row['median']:.4f}\t"
                f"{row['q25']:.4f}\t{row['q75']:.4f}\n"
            )
    return path, tsv


# --------------------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--query", required=True, help="benchmark fingerprint prefix")
    ap.add_argument("--reference", required=True, help="RCSB fingerprint prefix")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--max-residues", type=int, nargs="+", default=[0, 100],
                    help="one variant per value; 0 means no size limit")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--procs", type=int, default=0,
                    help="worker processes; 0 (the default) uses every available core "
                         "minus --reserve-cores")
    ap.add_argument("--reserve-cores", type=int, default=16,
                    help="cores to leave for whatever else is running on the box "
                         "(default 16); only applies when --procs is 0")
    ap.add_argument("--background", type=int, default=0,
                    help="sample this many reference molecules per null pool")
    ap.add_argument("--background-pools", default="post_cutoff_any",
                    help="comma list from: " + ", ".join(
                        f"{k} ({v[0]})" for k, v in BACKGROUND_POOLS.items()))
    ap.add_argument("--background-size-match",
                    choices=("weight", "distribution", "range"), default="weight",
                    help="'weight' (default) scores every eligible molecule and weights it "
                         "so the null's size distribution matches the benchmark's -- the "
                         "only mode that stays matched when a size bin is short of "
                         "molecules; 'distribution' draws each bin in proportion and takes "
                         "what is there when a bin cannot fill, which silently unmatches "
                         "the null; 'range' samples uniformly across the whole range")
    ap.add_argument("--hist-style", choices=("step", "ecdf", "kde"), default="step",
                    help="how the distributions are drawn: 'step' binned outlines, 'ecdf' "
                         "cumulative curves (no bin count, and four series stay readable "
                         "because monotone curves cannot cross repeatedly), 'kde' smoothed "
                         "density curves")
    ap.add_argument("--hist-bins", type=int, default=50,
                    help="bins for --hist-style step (default 50). At 50 bins the smallest "
                         "cyclization group has one or two peptides per bin, so its outline "
                         "is mostly noise; 20-25 reads far better")
    ap.add_argument("--null-style", choices=("step", "hatch"), default="step",
                    help="how the null is drawn on the histogram: 'step' a dashed outline, "
                         "'hatch' a diagonal-hatched fill the benchmark stays visible "
                         "through")
    ap.add_argument("--annotations", default="",
                    help="a per-chain annotation table such as cyclization_classes.csv; adds a second set of figures with the "
                         "benchmark split by --split-column")
    ap.add_argument("--split-column", default="cyclization_method_collapsed",
                    help="column of --annotations to split the benchmark on "
                         "(default cyclization_method)")
    ap.add_argument("--background-size-bins", type=int, default=10,
                    help="quantile bins of the query size distribution to match on")
    ap.add_argument("--background-seed", type=int, default=0)
    ap.add_argument("--exclude-manifest", default="",
                    help="peptide_manifest.json; excludes every entry it mentions, which is "
                         "wider than the query set and is what you almost always want")
    ap.add_argument("--exclude-pdb", default="",
                    help="extra PDB ids to exclude, comma list or a file of ids")
    ap.add_argument("--entry-split", default="",
                    help="entry_split.tsv from fetch_entry_classes.py. Restricts the "
                         "reference set to molecules deposited in at least one pre-cutoff "
                         "entry, which is the set a co-folding model could have trained on. "
                         "This supersedes --exclude-manifest: every benchmark entry is "
                         "post-cutoff by construction, so all of them are already out.")
    ap.add_argument("--null-chain-classes", default="",
                    help="null_chain_classes.tsv from mirror_entry_metadata.py; needed only "
                         "with --null-exclude-redetermination")
    ap.add_argument("--null-membership", choices=("any_post", "post_only"),
                    default="any_post",
                    help="which molecules count as deposited after the cutoff. 'any_post' "
                         "(default) takes any molecule deposited in a post-cutoff entry, "
                         "even if the same molecule also existed before -- the same rule "
                         "that selected the benchmark, whose peptides were kept regardless "
                         "of having a pre-cutoff twin. 'post_only' takes molecules that "
                         "exist ONLY after the cutoff, which silently drops every "
                         "re-deposition of a known molecule and makes the null more novel "
                         "than a typical new deposition really is")
    ap.add_argument("--null-peptides-only", action="store_true",
                    help="restrict the null to polypeptide chains. Off by default, so the "
                         "null contains nucleic-acid chains, sugars and free ligands too")
    ap.add_argument("--null-exclude-cyclic", action="store_true",
                    help="drop molecules with a ring of 8+ atoms from the null, so it "
                         "cannot contain the chemistry the benchmark is made of. Off by "
                         "default. Needs rdkit.")
    ap.add_argument("--null-exclude-redetermination", action="store_true",
                    help="drop molecules whose UniProt accession already appears on a "
                         "pre-cutoff entry -- a new structure of an already-solved protein. "
                         "Off by default; needs --null-chain-classes.")
    ap.add_argument("--no-exclude-query-entries", dest="exclude_query", action="store_false",
                    help="keep the benchmark's own entries in the reference set")
    ap.add_argument("--color-internal", default=COLOR_INTERNAL)
    ap.add_argument("--color-external", default=COLOR_EXTERNAL)
    opts = ap.parse_args(argv)

    if opts.procs <= 0:
        visible = default_procs()
        opts.procs = max(1, visible - max(0, opts.reserve_cores))
        log(f"[info] {opts.procs} workers ({visible} cores visible, "
            f"{opts.reserve_cores} reserved for other jobs)")
    opts.background_pools = [p.strip() for p in opts.background_pools.split(",") if p.strip()]
    for which in opts.background_pools:
        if which not in BACKGROUND_POOLS:
            raise SystemExit(
                f"unknown --background-pools value {which!r}; "
                f"choose from {sorted(BACKGROUND_POOLS)}"
            )
    os.makedirs(opts.out, exist_ok=True)
    colors = {"internal": opts.color_internal, "external": opts.color_external, "null": COLOR_NULL}

    t0 = time.time()
    qmat = CountFPMatrix.load(f"{opts.query}.npz")
    qidx = read_index(opts.query)
    ref_raw = CountFPMatrix.load(f"{opts.reference}.npz")
    ridx = read_index(opts.reference)
    if qmat.nbits != ref_raw.nbits:
        raise SystemExit(
            f"fingerprint size mismatch: query {qmat.nbits} bits, reference {ref_raw.nbits}"
        )
    log(f"[info] {qmat.n} queries, {ref_raw.n} reference molecules ({time.time() - t0:.0f}s)")

    # read before the search: the outputs carry the annotation as a column, and a bad path
    # or a missing column should fail now rather than after the whole search has run
    cyclization: Optional[List[str]] = None
    if opts.annotations:
        cyclization = annotation_values(
            qidx, read_annotations(opts.annotations, opts.split_column)
        )

    ref, ref_order = ref_raw.sorted_by_total()
    del ref_raw
    ref_res = as_int_array(ridx["n_residues"], default=1)[ref_order]
    ref_heavy_all = as_int_array(ridx["n_heavy_atoms"], default=0)[ref_order]

    # ---- exclusions -----------------------------------------------------------------
    excluded = set()
    if opts.exclude_query:
        excluded |= {p for p in qidx["pdb_id"] if p}
    if opts.exclude_manifest:
        excluded |= manifest_pdb_ids(opts.exclude_manifest)
    if opts.exclude_pdb:
        if os.path.exists(opts.exclude_pdb):
            extra = Path(opts.exclude_pdb).read_text(encoding="utf-8").split()
        else:
            extra = opts.exclude_pdb.split(",")
        excluded |= {p.strip().upper() for p in extra if p.strip()}

    entry_split: Dict[str, str] = {}
    if opts.entry_split:
        entry_split = read_entry_split(opts.entry_split)
        post_ids = {p for p, c in entry_split.items() if c == "post_cutoff"}
        excluded |= post_ids
        # An entry the mirror holds but the current RCSB index does not list -- an obsoleted
        # or replaced deposition -- is treated as pre-cutoff, which keeps its molecules in
        # the reference set.  That is the conservative direction: it can only make the
        # benchmark look less novel, never more.
        unknown = {
            p
            for orig in ref_order
            for p in ridx["pdb_ids"][int(orig)].split(",")
            if p and p not in entry_split
        }
        if unknown:
            log(
                f"[warn] {len(unknown)} source entries are not in the entry split "
                f"(obsoleted, or the split file predates the mirror); treated as pre-cutoff "
                f"and kept in the reference set"
            )

    base_allowed = np.ones(ref.n, bool)
    if excluded:
        for i, orig in enumerate(ref_order):
            sources = [p for p in ridx["pdb_ids"][int(orig)].split(",") if p]
            if sources and all(p in excluded for p in sources):
                base_allowed[i] = False
        log(
            f"[info] excluded {int((~base_allowed).sum())} reference molecules that come "
            f"only from {len(excluded)} excluded entries"
        )

    # ---- variants -------------------------------------------------------------------
    per_variant: Dict[str, Dict[str, object]] = {}
    summary: Dict[str, object] = {
        "query": opts.query,
        "reference": opts.reference,
        "n_queries": qmat.n,
        "n_reference": int(ref.n),
        "n_reference_excluded": int((~base_allowed).sum()),
        "nbits": qmat.nbits,
        "topk": opts.topk,
        "variants": {},
    }
    backgrounds: List[Dict[str, object]] = []
    kinds = ptypes = np.empty(0)
    row_facts: Optional[Dict[str, np.ndarray]] = None
    row_reason: Optional[List[str]] = None

    for max_res in opts.max_residues:
        name = variant_name(max_res)
        allowed = base_allowed.copy()
        if max_res > 0:
            allowed &= ref_res <= max_res
        n_allowed = int(allowed.sum())
        log(f"[info] variant {name}: {n_allowed} reference molecules in scope")

        t1 = time.time()
        results = run_search(qmat, ref, allowed, range(qmat.n), opts.topk, opts.procs)
        log(f"[info] variant {name}: searched {qmat.n} queries in {time.time() - t1:.0f}s")

        v = write_variant(opts.out, name, results, qidx, ridx, ref_order, qmat.total,
                          cyclization=cyclization)
        v["stats"]["n_reference_in_scope"] = n_allowed  # type: ignore[index]
        v["stats"]["max_residues"] = max_res  # type: ignore[index]
        per_variant[name] = v
        summary["variants"][name] = v["stats"]  # type: ignore[index]

        if opts.background and not backgrounds:
            q_heavy = as_int_array(qidx["n_heavy_atoms"], default=0).astype(np.float64)
            ref_heavy = as_int_array(ridx["n_heavy_atoms"], default=0)[ref_order].astype(
                np.float64
            )
            if row_facts is None:
                kinds, ptypes = row_classes(ridx, ref_order)
                if not opts.entry_split:
                    raise SystemExit(
                        "the null needs --entry-split to know which molecules are "
                        "post-cutoff; build it with mirror_entry_metadata.py"
                    )
                if opts.null_exclude_redetermination and not opts.null_chain_classes:
                    raise SystemExit(
                        "--null-exclude-redetermination needs --null-chain-classes"
                    )
                chain_classes = (read_chain_classes(opts.null_chain_classes)
                                 if opts.null_chain_classes else {})
                row_facts, row_reason = build_row_facts(
                    ridx, ref_order, entry_split, chain_classes,
                    kinds, ptypes, ref_heavy,
                    int(q_heavy.min()), int(q_heavy.max()),
                    {p for p in qidx["pdb_id"] if p},
                    {sm for sm in qidx["smiles"] if sm},
                    null_membership=opts.null_membership,
                    peptides_only=opts.null_peptides_only,
                    exclude_cyclic=opts.null_exclude_cyclic,
                    exclude_redetermination=opts.null_exclude_redetermination,
                )
            for which in opts.background_pools:
                got = run_background(
                    which, opts, ref, allowed, ref_order, ridx, q_heavy, ref_heavy,
                    kinds, ptypes, name, row_facts, row_reason or [],
                )
                if got is not None:
                    backgrounds.append(got)
            # keys starting with _ carry the raw arrays the figures need, not JSON
            summary["backgrounds"] = [
                {k: v for k, v in b.items() if not k.startswith("_")} for b in backgrounds
            ]

    # is the size filter defensible?  Two independent answers, both recorded.
    unfiltered = variant_name(0)
    if unfiltered in per_variant and per_variant[unfiltered]["ceilings"]:
        ceiling = int(max(per_variant[unfiltered]["ceilings"]))
        in_scope = base_allowed
        above = in_scope & (ref.total > ceiling)
        below = np.nonzero(in_scope & (ref.total <= ceiling))[0]
        largest_possible = int(ref_res[below].max()) if below.size else 0
        # the max above is one chain; percentiles say whether it is a population.  A long
        # chain with a small fingerprint total is a chain with very few atoms per residue --
        # a C-alpha-only backbone trace -- whose fingerprint is degenerate.  Such a chain
        # inflates the recommended cutoff without ever being anybody's nearest neighbour,
        # so count those separately and report how atom-poor they are.
        res_below = ref_res[below]
        heavy_below = ref_heavy_all[below]
        loop = res_below > 100
        pct = (
            {
                "p50": int(np.percentile(res_below, 50)),
                "p99": int(np.percentile(res_below, 99)),
                "p99.9": int(np.percentile(res_below, 99.9)),
                "max": largest_possible,
            }
            if res_below.size
            else {}
        )
        summary["size_ceiling_evidence"] = {
            "rule": "MinMax Tanimoto is bounded by min(total)/max(total), so a reference "
                    "molecule whose fingerprint total exceeds query_total / best_similarity "
                    "cannot beat that query's answer whatever its chemistry",
            "largest_possible_competitor_total": ceiling,
            "n_reference_in_scope": int(in_scope.sum()),
            "n_reference_provably_irrelevant": int(above.sum()),
            "fraction_provably_irrelevant": (
                float(above.sum() / in_scope.sum()) if in_scope.sum() else None
            ),
            "largest_n_residues_that_could_have_won": largest_possible,
            "n_residues_below_ceiling_percentiles": pct,
            "largest_n_residues_that_did_win": per_variant[unfiltered]["stats"].get(
                "largest_winning_reference_n_residues"
            ),
            "chains_over_100_residues_below_ceiling": {
                "n": int(loop.sum()),
                "fraction_of_in_scope": float(loop.sum() / max(1, int(in_scope.sum()))),
                "median_heavy_atoms_per_residue": (
                    float(np.median(heavy_below[loop] / np.maximum(1, res_below[loop])))
                    if loop.any()
                    else None
                ),
                "note": "~1 heavy atom per residue means a C-alpha-only backbone trace: "
                        "its fingerprint is degenerate, so it raises this ceiling without "
                        "competing for any query.  n_changed_vs_all is the empirical check "
                        "on whether any of them actually won",
            },
        }
        log(
            f"[info] size bound: nothing above {ceiling} fingerprint counts could have "
            f"beaten any query's answer -- that rules out "
            f"{int(above.sum())}/{int(in_scope.sum())} reference molecules "
            f"({100 * above.sum() / max(1, in_scope.sum()):.1f}%)"
        )
        log(
            f"[info] size bound: of what remains, residue counts run to {largest_possible} "
            f"(p99 {pct.get('p99')}, median {pct.get('p50')}); the largest chain that "
            f"actually won is "
            f"{per_variant[unfiltered]['stats'].get('largest_winning_reference_n_residues')}"
        )
        if loop.any():
            log(
                f"[info] size bound: {int(loop.sum())} of those run over 100 residues, at a "
                f"median of "
                f"{np.median(heavy_below[loop] / np.maximum(1, res_below[loop])):.1f} heavy "
                f"atoms per residue -- around 1 means a C-alpha-only trace, whose "
                f"fingerprint is degenerate"
            )

    # did the size filter change any answer?
    names = list(per_variant.keys())
    if len(names) > 1:
        first = names[0]
        base = dict(zip(per_variant[first]["query_rows"], per_variant[first]["sims"]))
        for other in names[1:]:
            pairs = [
                (base[q], sim)
                for q, sim in zip(per_variant[other]["query_rows"], per_variant[other]["sims"])
                if q in base and np.isfinite(base[q]) and np.isfinite(sim)
            ]
            diffs = np.abs(np.array([a - b for a, b in pairs])) if pairs else np.zeros(0)
            summary["variants"][other][f"n_changed_vs_{first}"] = int((diffs > 1e-4).sum())
            summary["variants"][other][f"max_abs_change_vs_{first}"] = (
                float(diffs.max()) if diffs.size else 0.0
            )
            log(
                f"[info] {other} vs {first}: {int((diffs > 1e-4).sum())} of {len(pairs)} "
                f"queries changed their nearest neighbour (largest change "
                f"{float(diffs.max()) if diffs.size else 0.0:.4f})"
            )

    fig_path = plot_histograms(opts.out, per_variant, backgrounds, colors,
                               null_style=opts.null_style,
                               hist_style=opts.hist_style, n_bins=opts.hist_bins)
    summary["histogram"] = fig_path
    q_heavy = as_int_array(qidx["n_heavy_atoms"], default=0).astype(np.float64)
    if opts.background:
        variant, groups = size_groups(per_variant, backgrounds, q_heavy, colors)
        edges = size_bin_edges(q_heavy[q_heavy > 0], opts.background_size_bins)
        trend_png = plot_novelty_vs_size(opts.out, groups, edges, variant)
        bins_png, by_size_tsv = plot_novelty_by_bin(opts.out, groups, edges, variant)
        summary["vs_size_figure"] = trend_png
        summary["by_size_bins_figure"] = bins_png
        summary["by_size_tsv"] = by_size_tsv
        log(f"[done] {trend_png}")
        log(f"[done] {bins_png}")

    # the same figures again with the benchmark split, kept alongside rather than instead:
    # the unsplit pair is the headline and the split pair is the breakdown behind it
    if opts.annotations:
        split = split_masks(cyclization or [])
        if len(split) < 2:
            log(f"[warn] --annotations gave {len(split)} group(s) on {opts.split_column}; "
                f"the split figures need at least two and are skipped")
        else:
            sfx = f"_by_{opts.split_column}"
            split_hist = plot_histograms(opts.out, per_variant, backgrounds, colors,
                                         null_style=opts.null_style, split_groups=split,
                                         suffix=sfx, hist_style=opts.hist_style,
                                         n_bins=opts.hist_bins)
            summary["histogram_split"] = split_hist
            log(f"[done] {split_hist}")
            summary["split_groups"] = {
                label: split_group_stats(per_variant, label, mask)
                for label, mask in sorted(split.items())
            }
            if opts.background:
                _v, sgroups = size_groups(per_variant, backgrounds, q_heavy, colors,
                                          split=split)
                strend = plot_novelty_vs_size(opts.out, sgroups, edges, variant, suffix=sfx)
                sbins, ssize_tsv = plot_novelty_by_bin(opts.out, sgroups, edges, variant,
                                                       suffix=sfx)
                summary["vs_size_figure_split"] = strend
                summary["by_size_bins_figure_split"] = sbins
                summary["by_size_tsv_split"] = ssize_tsv
                log(f"[done] {strend}")
                log(f"[done] {sbins}")

    with open(os.path.join(opts.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    log(f"[done] {fig_path}")
    log(f"[done] summary -> {os.path.join(opts.out, 'summary.json')}")
    for name, v in per_variant.items():
        s = v["stats"]
        log(
            f"[done] {name}: median max-similarity {s['median_max_similarity']:.3f}, "
            f"{s['n_exact_matches']} exact matches, "
            f"{s['n_reference_in_scope']} reference molecules in scope"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
