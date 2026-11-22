"""Walking the benchmark: one deposited chain, one prediction, one bond graph, per case.

Everything the two evaluators share up to the point where they start measuring different
things. Kept in one place because the expensive and error-prone parts -- reading the
deposition, deciding which residues are the peptide, perceiving its chemistry, finding the
prediction, matching atom to atom -- must be identical between them or their reports cannot
be read side by side.

The manifest is read for its ``pdb``/``chain``/``category`` fields only. Its
``declared_bonds`` and ``residues`` annotations are deliberately ignored: they are the
output of the config-building pipeline, and using them would make these evaluators grade
the pipeline's opinion of the deposition instead of the deposition.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .bonds import BondGraph, perceive
from .matching import Match, match
from .models import Adapter, Prediction
from .structure import Structure, read_structure

# The one definition of "the Pretzel peptides", shared with every other analysis. Imported
# rather than reimplemented: two scripts each deciding what the benchmark is is how a paper
# ends up with two values of n and no way to tell which is right.
from dataset_curation.pretzel_set import manifest_drop_reason

__all__ = ["Case", "load_manifest", "iter_cases"]


@dataclass
class Case:
    pdb: str
    chain: str
    category: str
    gt: Structure
    graph: BondGraph
    prediction: Prediction | None = None
    pred: Structure | None = None
    match: Match | None = None
    status: str = "ok"

    @property
    def name(self) -> str:
        return f"{self.pdb}_{self.chain}"

    @property
    def has_prediction(self) -> bool:
        return self.pred is not None and self.match is not None and self.match.ok


def load_manifest(path: Path, *, include_duplicates: bool = False) -> list[dict]:
    """The benchmark's chain list, as JSON or CSV.

    Only ``pdb``, ``chain`` and ``category`` are read off each record, so the two formats
    carry the same information and either is accepted; the manifest moved from JSON to CSV
    and old runs have to stay reproducible against the file they actually used.

    ``include_duplicates`` keeps them, for the question "did the deposition refine its four
    copies of this macrocycle the same way", which is about the depositions rather than
    about any model.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as fh:
            entries = list(csv.DictReader(fh))
    else:
        entries = json.loads(path.read_text())
        if isinstance(entries, dict):                 # {"entries": [...]} is also seen
            entries = entries.get("entries", [])
    # ``category`` records the config pipeline's include/exclude decision for a chain.
    # The CSV manifest carries the excluded chains as rows rather than omitting them, so
    # they have to be dropped here or the benchmark silently grows by the 369 entries the
    # pipeline had already ruled out.
    named = [e for e in entries
             if e.get("pdb") and e.get("chain")
             and not str(e.get("category", "")).startswith("excluded")]
    kept = [e for e in named
            if manifest_drop_reason(e, include_duplicate_chains=include_duplicates) is None]
    # A manifest without a ``smiles`` column fails every record on the no-SMILES clause,
    # which would silently evaluate nothing at all. Louder to say so than to report a
    # flawless run over zero chains.
    if named and not kept:
        raise ValueError(
            f"{path}: the benchmark filter kept none of its {len(named)} chains. A manifest "
            "without a 'smiles' field cannot be filtered by pretzel_set; pass the JSON "
            "manifest, or the set definition has changed.")
    return kept


def iter_cases(entries: list[dict], cifs: Path, adapter: Adapter | None,
               predictions_root: Path | None, encoding: str, *,
               only: set[str] | None = None, all_samples: bool = False,
               skipped: Counter | None = None):
    """Yield one Case per (chain, prediction). Ground-truth-only when no adapter is given.

    A chain whose deposition cannot be read is fatal for that chain and is counted; a chain
    whose *prediction* is missing still yields a Case, with ``pred`` unset. That asymmetry
    is on purpose -- the ground-truth control run must cover every chain in the benchmark,
    including the ones a given model failed to produce, or the control is quietly scored on
    an easier subset than the model.
    """
    skipped = skipped if skipped is not None else Counter()
    for entry in entries:
        pdb, chain = entry["pdb"], entry["chain"]
        if only and not ({pdb.upper(), f"{pdb}_{chain}".upper()} & only):
            continue
        cif = Path(cifs) / f"{pdb}.cif"
        if not cif.exists():
            skipped[f"no deposited structure at {cif.name}"] += 1
            continue
        try:
            gt = read_structure(cif)
        except Exception as exc:                                   # noqa: BLE001
            skipped[f"deposition unreadable: {type(exc).__name__}"] += 1
            continue
        residues = gt.chain_residues(chain)
        if not residues:
            skipped[f"chain {chain} absent from the deposition"] += 1
            continue
        graph = perceive(gt, residues)

        if adapter is None or predictions_root is None:
            yield Case(pdb, chain, entry.get("category", ""), gt, graph)
            continue

        try:
            found = adapter.predictions(Path(predictions_root), pdb, chain, encoding)
        except Exception as exc:                                   # noqa: BLE001
            found = []
            skipped[f"prediction lookup failed: {type(exc).__name__}"] += 1
        if all_samples and len(found) > 1:
            # AF3 and HighFold3 publish their chosen best twice: once as a pre-ranked
            # `*_model.cif` and again inside its own seed-sample directory. Scoring both
            # weights that one sample double, which is exactly backwards -- the point of
            # reading every sample is to stop the ranked one dominating.
            found = [p for p in found if p.label != "ranked_top"] or found

        if not found:
            skipped["no prediction written"] += 1
            yield Case(pdb, chain, entry.get("category", ""), gt, graph,
                       status="no prediction written")
            continue

        for pred_entry in (found if all_samples else found[:1]):
            try:
                pred = read_structure(pred_entry.path)
            except Exception as exc:                               # noqa: BLE001
                skipped[f"prediction unreadable: {type(exc).__name__}"] += 1
                yield Case(pdb, chain, entry.get("category", ""), gt, graph, pred_entry,
                           status=f"prediction unreadable: {type(exc).__name__}")
                continue
            m = match(graph, gt, chain, pred)
            yield Case(pdb, chain, entry.get("category", ""), gt, graph, pred_entry,
                       pred, m, status="ok" if m.ok else f"unmatched: {m.note}")
