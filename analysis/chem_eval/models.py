"""Where each model left its answer, and which of its answers to read.

Five models, five directory conventions, and no two of them agree on whether a prediction
is a file, a file inside a per-sample directory, or a file whose name encodes the seed. The
adapters below exist only to turn ``(pdb, chain, encoding)`` into a list of structure files,
best-ranked first, so nothing downstream has to know that Protenix writes
``sample_3.cif`` where HighFold3 writes ``seed-1_sample-3/model.cif``.

**Which sample.** Every model here emits five. By default the evaluators read the
top-ranked one, because that is the answer the model would actually hand a user, and
``--all-samples`` reads all five. The difference matters more than it looks: a macrocycle
that closes in two samples out of five is a different result from one that closes in the
top-ranked sample, and the second number is the one a single-sample run reports.

**Ranking.** Taken from the model's own confidence files wherever it publishes one -- AF3's
``ranking_scores.csv``, Boltz2's model index, Protenix's per-sample summary. Where a model
publishes a pre-ranked top file (AF3 and HighFold3 both write ``*_model.cif``), that file
is used as-is rather than re-derived, so the evaluator reads exactly what the pipeline
already called best.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Prediction", "Adapter", "ADAPTERS", "adapter_for"]


@dataclass(frozen=True)
class Prediction:
    path: Path
    label: str                     # e.g. "sample_0", "seed-1_sample-2", "ranked_0"
    rank_score: float | None = None


class Adapter:
    name = "?"
    #: The ways this model was asked to represent the peptide. A model with more than one
    #: is evaluated once per encoding, because they are different questions: a ``seq``
    #: config hands the model CCD components and a ``smiles`` config hands it a bare
    #: molecular graph, and only the second requires it to build intra-residue geometry.
    encodings: tuple[str, ...] = ("default",)

    def stem(self, pdb: str, chain: str, encoding: str) -> str:
        return f"{pdb}_{chain}"

    def predictions(self, root: Path, pdb: str, chain: str,
                    encoding: str) -> list[Prediction]:
        raise NotImplementedError


def _ranked(items: list[Prediction]) -> list[Prediction]:
    """Best first; entries without a score keep their natural order behind the scored ones."""
    scored = [p for p in items if p.rank_score is not None]
    plain = [p for p in items if p.rank_score is None]
    return sorted(scored, key=lambda p: -p.rank_score) + plain


class Protenix(Adapter):
    name = "protenix"
    encodings = ("seq", "smiles")

    def stem(self, pdb, chain, encoding):
        return f"{pdb}_{chain}_{encoding}_Protenix"

    def predictions(self, root, pdb, chain, encoding):
        stem = self.stem(pdb, chain, encoding)
        out: list[Prediction] = []
        for seed in sorted((root / stem).glob("seed_*")):
            for cif in sorted((seed / "predictions").glob(f"{stem}_sample_*.cif")):
                n = cif.stem.rsplit("_", 1)[-1]
                conf = cif.parent / f"{stem}_summary_confidence_sample_{n}.json"
                out.append(Prediction(cif, f"{seed.name}_sample_{n}",
                                      _protenix_score(conf)))
        return _ranked(out)


def _protenix_score(path: Path) -> float | None:
    """Protenix publishes the parts of a ranking score but not the score, so recombine them.

    0.8*ipTM + 0.2*pTM is the AlphaFold-Multimer weighting the field settled on, and using
    it keeps Protenix's "best sample" comparable to AF3's published ranking_score rather
    than being whichever sample happens to have the highest pLDDT.
    """
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
    except Exception:                                              # noqa: BLE001
        return None
    if "iptm" in d and "ptm" in d:
        return 0.8 * float(d["iptm"]) + 0.2 * float(d["ptm"])
    return d.get("ptm") or d.get("plddt")


class AF3(Adapter):
    name = "AF3"

    def predictions(self, root, pdb, chain, encoding):
        stem = f"{pdb}_{chain}"
        d = root / stem
        if not d.is_dir():
            # Some chains are written with a run-timestamp suffix on the directory
            # (8GAL_B_20260913_152156) while the files inside keep the plain stem, so
            # only the directory name needs resolving. Newest wins if there are several.
            runs = sorted(q for q in root.glob(f"{stem}_*") if q.is_dir())
            if runs:
                d = runs[-1]
        out: list[Prediction] = []
        top = d / f"{stem}_model.cif"
        if top.exists():
            out.append(Prediction(top, "ranked_top", 1e9))    # already the pipeline's best
        scores = _af3_scores(d / f"{stem}_ranking_scores.csv")
        for sub in sorted(d.glob("seed-*_sample-*")):
            cif = sub / f"{stem}_{sub.name}_model.cif"
            if not cif.exists():
                cif = sub / "model.cif"
            if cif.exists():
                out.append(Prediction(cif, sub.name, scores.get(sub.name)))
        return _ranked(out)


def _af3_scores(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    out = {}
    try:
        with path.open() as fh:
            for row in csv.DictReader(fh):
                out[f"seed-{row['seed']}_sample-{row['sample']}"] = float(
                    row["ranking_score"])
    except Exception:                                              # noqa: BLE001
        return {}
    return out


class HighFold3(Adapter):
    name = "highfold3"

    def predictions(self, root, pdb, chain, encoding):
        outer = root / f"{pdb}_{chain}"
        inner = outer / f"{pdb}_{chain}".lower()
        d = inner if inner.is_dir() else outer
        out: list[Prediction] = []
        top = d / f"{d.name}_model.cif"
        if top.exists():
            out.append(Prediction(top, "ranked_top", 1e9))
        scores = _af3_scores(d / "ranking_scores.csv")
        for sub in sorted(d.glob("seed-*_sample-*")):
            cif = sub / "model.cif"
            if cif.exists():
                out.append(Prediction(cif, sub.name, scores.get(sub.name)))
        return _ranked(out)


class Boltz2(Adapter):
    name = "boltz2"

    def predictions(self, root, pdb, chain, encoding):
        stem = f"{pdb}_{chain}_BOLTZ2"
        d = root / f"boltz_results_{stem}" / "predictions" / stem
        out = []
        for cif in sorted(d.glob(f"{stem}_model_*.cif")):
            n = cif.stem.rsplit("_", 1)[-1]
            # Boltz writes its models already ordered, model_0 best, and publishes no
            # separate ranking table -- so the index is the rank.
            out.append(Prediction(cif, f"model_{n}",
                                  -float(n) if n.isdigit() else None))
        return _ranked(out)


class AF2(Adapter):
    name = "AF2"

    def predictions(self, root, pdb, chain, encoding):
        d = root / f"{pdb}_{chain}"
        out = []
        for pdbf in sorted(d.glob("ranked_*.pdb")):
            n = pdbf.stem.rsplit("_", 1)[-1]
            out.append(Prediction(pdbf, pdbf.stem, -float(n) if n.isdigit() else None))
        return _ranked(out)


ADAPTERS: dict[str, Adapter] = {a.name: a for a in
                                (Protenix(), AF3(), HighFold3(), Boltz2(), AF2())}


def adapter_for(name: str) -> Adapter:
    for key, a in ADAPTERS.items():
        if key.lower() == name.lower():
            return a
    raise KeyError(f"unknown model {name!r}; known: {', '.join(sorted(ADAPTERS))}")
