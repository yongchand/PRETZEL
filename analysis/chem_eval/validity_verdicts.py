#!/usr/bin/env python3
"""Does this structure pass, for each of the four chemical-validity checks?

The two evaluators measure one bond, one angle, one torsion, one ring at a time, and
report pass rates over all of them pooled. That answers "how much of the chemistry is
right" but not "is this molecule right", and the second question is the one a table of
structures has to answer. This script rolls the four per-measurement tables up to one
verdict per structure per check:

=========  ===========================================================================
check      a chain passes when
=========  ===========================================================================
bond       every bond that could be measured in the prediction is valid
angle      every angle that could be measured is valid
dihedral   every torsion that could be measured is ok -- planarity and chirality both
ring       every macrocycle that could be measured is closed
=========  ===========================================================================

``all_four`` is the conjunction, and it is deliberately unforgiving: one broken amide in a
thirty-residue macrocycle fails the whole structure, because a molecule with a broken amide
is the wrong molecule. The per-check columns are what you slice when that is too blunt, and
the ``n_*_bad`` counts say how badly each one failed rather than just that it did.

Validity here is the package's own rule, read straight out of the tables rather than
recomputed: a measurement is valid if it lands inside its reference band **or** reproduces
the deposition (see ``chem_eval/reference.py``). Nothing in this script re-decides what is
valid -- it only decides how measurements combine into a verdict on a structure, which is
the one thing the per-measurement tables leave open.

What "could be measured" means, and why it is a column
------------------------------------------------------
A model that writes no structure at all has no invalid bonds, and a naive ``all()`` over an
empty list is ``True``. Both failure modes -- the model produced nothing, and the model
produced something whose atoms could not be matched to the deposition -- are recorded in
``status`` and leave the four verdicts **empty**, not 0. They are different from a model
that built the molecule wrongly, and pooling them silently flatters or punishes a model
depending on which way the empty list falls. ``--missing-as-fail`` scores them as failures
instead, which is what a "fraction of the benchmark this model got chemically right"
headline number usually wants; the count is printed either way.

Usage
-----
One eval root holding one directory per model, each as the evaluators wrote it::

    <root>/<model>/standard/bond_lengths.tsv
    <root>/<model>/advanced/{angles,torsions,rings}.tsv

    python3 analysis/chem_eval/validity_verdicts.py \\
        --eval-root /mnt/datastore/peptide_db_zenodo/processed_data/chem_eval \\
        --models AF3 highfold3 boltz2 protenix_seq \\
        --csv chem_eval.csv

``--csv`` is engine, pdb, chain and the four verdicts as True/False, and it is all that is
written by default. ``--out per_chain_validity.tsv`` adds the full table: status, sample,
category, ``all_four`` and the ``n_*`` counts behind each verdict.

The control run is the same rollup with ``--side deposited``, over the ``--ground-truth-only``
output directory. Read it as a check on the bands, not as a number comparable to a model's:
on the deposited side the "or reproduces the deposition" clause is vacuous -- a deposition
is its own reference -- so the control necessarily falls back to **band-only**, which is
the stricter of the two rules the model is scored under.

Read it per measurement, too. The depositions put 93.6% of bonds, 97.5% of angles and 99.0%
of torsions inside their bands, which is the control the package documents and it is
healthy. The per-structure column is far lower (66.8% / 57.7% / 80.1%) for one reason that
is arithmetic rather than chemistry: a median chain carries 15 bonds, 46 angles and 40
torsions, and requiring all of them to land in band compounds a 6% per-bond miss into a 33%
per-structure one. The same compounding applies to every model column here, which is why
``n_*_bad`` sits next to each verdict -- a structure that failed on one bond of forty and
one that failed on thirty are both ``bond_pass = 0``, and only the count separates them.

In a notebook, skip the CLI::

    from analysis.chem_eval.validity_verdicts import verdict_table
    df = verdict_table(root, ["AF3", "highfold3", "boltz2", "protenix_seq"])
    df.groupby("model")[["bond_pass", "angle_pass", "dihedral_pass", "ring_pass",
                         "all_four"]].mean()
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# The repo root, so the package-qualified import below resolves when this file is run as a
# script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataset_curation.pretzel_set import manifest_drop_reason        # noqa: E402

__all__ = ["CHECKS", "verdict_table", "compact", "summary", "common_chains",
           "benchmark_chains"]

#: The four checks, in the order the figures draw them.
CHECKS = ("bond", "angle", "dihedral", "ring")

#: Where each check's measurements live under a model's output directory, and which
#: columns carry the prediction's value and its verdict on each side.
_TABLES = {
    "bond":     ("standard/bond_lengths.tsv", "predicted_A",   "predicted_valid",
                                              "deposited_A",   "deposited_in_band"),
    "angle":    ("advanced/angles.tsv",       "predicted_deg", "predicted_valid",
                                              "deposited_deg", "deposited_in_band"),
    "dihedral": ("advanced/torsions.tsv",     "predicted",     "predicted_ok",
                                              "deposited",     "deposited_ok"),
    "ring":     ("advanced/rings.tsv",        "closed",        "closed",
                                              "closed_in_deposition", "closed_in_deposition"),
}

#: A chain with no prediction is written by the evaluators with this sample label.
_NO_SAMPLE = "—"


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the evaluator for this model first")
    return pd.read_csv(path, sep="\t", dtype={"chain": str, "pdb": str, "sample": str})


def _rollup(df: pd.DataFrame, value_col: str, verdict_col: str, check: str,
            ring_rule: str) -> pd.DataFrame:
    """One row per (chain, sample): the verdict, and the counts behind it.

    ``measured`` is the denominator -- the measurements this structure actually offered,
    which is not the same as the measurements the deposition contains. A bond whose
    endpoint the prediction never placed is counted in ``n_total`` and excluded from
    ``n_measured``, so a structure is never failed for a bond nobody could look at.
    """
    measured = df[value_col].notna()
    if check == "ring" and ring_rule == "broken":
        # The older rollup asked only whether a ring had a broken bond, where ``closed``
        # also rejects a collapsed one. Kept so published numbers can be reproduced.
        ok = df["broken_bonds"].fillna(-1).eq(0)
    else:
        ok = df[verdict_col].fillna(0).astype(float).eq(1)

    g = df.assign(_measured=measured, _ok=(measured & ok)).groupby(["chain", "sample"],
                                                                   dropna=False)
    out = g.agg(n_total=("_measured", "size"),
                n_measured=("_measured", "sum"),
                n_ok=("_ok", "sum"))
    passed = ((out.n_ok == out.n_measured) & (out.n_measured > 0)).astype("boolean")
    out[f"{check}_pass"] = passed.where(out.n_measured > 0)
    out[f"n_{check}"] = out.n_measured
    out[f"n_{check}_bad"] = out.n_measured - out.n_ok
    out[f"n_{check}_unmeasured"] = out.n_total - out.n_measured
    return out[[f"{check}_pass", f"n_{check}", f"n_{check}_bad", f"n_{check}_unmeasured"]]


def verdict_table(eval_root: Path, models: list[str] | dict[str, str], *,
                  side: str = "predicted", ring_rule: str = "closed",
                  missing_as_fail: bool = False) -> pd.DataFrame:
    """One row per (model, chain, sample) with the four verdicts and their denominators.

    ``models`` is either a list of directory names, or a {label: directory} mapping when
    the name the figures use is not the name on disk (``AlphaFold3`` for ``AF3``).
    """
    if side not in ("predicted", "deposited"):
        raise ValueError(f"side must be 'predicted' or 'deposited', not {side!r}")
    mapping = models if isinstance(models, dict) else {m: m for m in models}

    frames = []
    for label, directory in mapping.items():
        root = Path(eval_root) / directory
        parts, meta = [], None
        for check, (rel, pv, pver, dv, dver) in _TABLES.items():
            df = _read(root / rel)
            value_col, verdict_col = (pv, pver) if side == "predicted" else (dv, dver)
            parts.append(_rollup(df, value_col, verdict_col, check, ring_rule))
            if check == "bond":
                # The bond table is the only one carrying pdb and category, and it is the
                # one table every chain appears in.
                meta = (df.groupby(["chain", "sample"], dropna=False)
                          .agg(pdb=("pdb", "first"), category=("category", "first")))
        # An outer join: a chain with no macrocycle has no ring rows at all, and must
        # still appear with an empty ring verdict rather than vanish from the table.
        joined = meta.join(parts, how="outer")
        for check in CHECKS:
            joined[f"n_{check}"] = joined[f"n_{check}"].fillna(0).astype(int)
            joined[f"n_{check}_bad"] = joined[f"n_{check}_bad"].fillna(0).astype(int)
            joined[f"n_{check}_unmeasured"] = joined[f"n_{check}_unmeasured"].fillna(0).astype(int)
        joined.insert(0, "model", label)
        frames.append(joined.reset_index())

    out = pd.concat(frames, ignore_index=True)
    out["status"] = _status(out, side)
    for check in CHECKS:
        col = f"{check}_pass"
        out[col] = out[col].astype("boolean")
        if missing_as_fail:
            out[col] = out[col].fillna(False)

    verdicts = out[[f"{c}_pass" for c in CHECKS]]
    # A ring verdict is empty for a chain that has no macrocycle, and that is not a failure
    # to close one. ``all_four`` is the conjunction over the checks that applied.
    out["all_four"] = verdicts.fillna(True).all(axis=1) & verdicts.notna().any(axis=1)
    unusable = ~out.status.isin(("ok", "ground truth"))
    out.loc[unusable, "all_four"] = False if missing_as_fail else pd.NA
    out["all_four"] = out["all_four"].astype("boolean")

    front = ["model", "chain", "pdb", "sample", "category", "status",
             *[f"{c}_pass" for c in CHECKS], "all_four"]
    return out[front + [c for c in out.columns if c not in front]].sort_values(
        ["model", "chain", "sample"], ignore_index=True)


def _status(df: pd.DataFrame, side: str) -> pd.Series:
    """Why a structure has no verdict, when it has none.

    The distinction that matters is between a model that wrote nothing and a model that
    wrote something unusable. The first is a pipeline outcome, the second is a structure
    whose atoms could not be put in correspondence with the deposition -- usually a
    chain the matcher could not seat -- and only the second is evidence about chemistry.
    """
    if side == "deposited":
        return pd.Series("ground truth", index=df.index)
    measured = df[[f"n_{c}" for c in CHECKS]].sum(axis=1)
    return pd.Series(
        ["no prediction written" if s == _NO_SAMPLE
         else ("ok" if n > 0 else "prediction unmatched")
         for s, n in zip(df["sample"], measured)], index=df.index)


def benchmark_chains(manifest: Path, *, include_duplicates: bool = False) -> set[str]:
    """The chains that are the benchmark, as ``pretzel_set`` defines it.

    The evaluators read the manifest for ``pdb``/``chain``/``category`` and nothing else,
    on purpose -- a prediction has to be graded against the deposition rather than against
    the pipeline's opinion of it. But that also means they measure records the benchmark
    excludes, and a manifest carries more than the benchmark: a crystal with four copies of
    one macrocycle files four records, three of them tagged ``duplicate_of_chain``, and only
    the representative was ever given a config. Those copies come back "no prediction
    written", which is true and useless -- nobody asked a model to predict them.

    So the set definition is applied here, one layer above the measuring, and it is
    ``pretzel_set``'s definition rather than a second copy of it. ``analysis/bond_geometry``
    learned this the hard way: deciding the set from "whatever the config tree happens to
    hold" re-admitted three excluded chains and put the notebook's spine at 318 rows
    instead of 315.
    """
    path = Path(manifest)
    records = (json.loads(path.read_text()) if path.suffix.lower() == ".json"
               # As strings, the way driver.load_manifest reads it: pandas' default turns an
               # empty duplicate_of_chain into NaN, which is truthy, and drops every chain.
               else pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"))
    return {f"{r['pdb']}_{r['chain']}" for r in records
            if manifest_drop_reason(r, include_duplicate_chains=include_duplicates) is None}


def common_chains(df: pd.DataFrame) -> set[str]:
    """Chains every model actually predicted.

    Model-to-model comparison has to stand on one chain set or the columns are not
    comparable, and the chain a model skipped is exactly the chain it would otherwise be
    excused from being scored on.
    """
    ok = df[df.status.isin(("ok", "ground truth"))]
    per_model = ok.groupby("model", observed=True).chain.apply(set)
    return set.intersection(*per_model) if len(per_model) else set()


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """The verdict table cut down to what a reader of the headline needs.

    One row per engine, pdb and chain, with the four verdicts as True/False. A verdict is
    left empty where the check could not be run -- no usable prediction, or no macrocycle
    for ``ring`` -- for the reason the module docstring gives. ``sample`` is kept only when
    a chain has more than one, which is the ``--all-samples`` run.
    """
    out = df.rename(columns={"model": "engine", "chain": "stem"})
    out["chain"] = out.stem.str.split("_", n=1).str[1]
    cols = ["engine", "pdb", "chain"]
    if out.groupby(["engine", "stem"]).size().max() > 1:
        cols.append("sample")
    out = out[cols + [f"{c}_pass" for c in CHECKS]]
    return out.rename(columns={f"{c}_pass": c for c in CHECKS})


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per model: how many structures passed each check."""
    rows = []
    for model, d in df.groupby("model", sort=False, observed=True):
        # "ground truth" is a scored status: the control run has no prediction by design,
        # and a control that reported nothing scored would defeat the point of running it.
        scored = d[d.status.isin(("ok", "ground truth"))]
        row = {"model": model, "chains": len(d), "scored": len(scored)}
        for check in CHECKS:
            v = scored[f"{check}_pass"].dropna()
            row[check] = f"{int(v.sum())}/{len(v)} ({100 * v.mean():.1f}%)" if len(v) else "—"
        for status, n in d.status.value_counts().items():
            if status != "ok":
                row[status] = n
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", type=Path, required=True,
                    help="directory holding one subdirectory per model")
    ap.add_argument("--models", nargs="+", required=True,
                    help="model directories, or label=directory pairs")
    ap.add_argument("--csv", type=Path, default=Path("chem_eval.csv"),
                    help="engine, pdb, chain and the four verdicts as True/False")
    ap.add_argument("--out", type=Path, default=None,
                    help="also write the full per-chain table, with statuses and counts, "
                         "as a TSV (e.g. per_chain_validity.tsv)")
    ap.add_argument("--side", choices=("predicted", "deposited"), default="predicted",
                    help="'deposited' runs the same rollup on the control")
    ap.add_argument("--ring-rule", choices=("closed", "broken"), default="broken",
                    help="'broken' ignores collapsed bonds, as the earlier rollup did")
    ap.add_argument("--missing-as-fail", action="store_true",
                    help="score a chain with no usable prediction as a failure")
    ap.add_argument("--common-only", action="store_true",
                    help="restrict to the chains every model predicted")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="restrict to the benchmark set this manifest defines")
    ap.add_argument("--include-duplicates", action="store_true",
                    help="keep chains tagged duplicate_of_chain, which no model was given")
    args = ap.parse_args()

    if not args.eval_root.is_dir():
        sys.exit(f"--eval-root: {args.eval_root} is not a directory")
    mapping = dict(m.split("=", 1) if "=" in m else (m, m) for m in args.models)

    df = verdict_table(args.eval_root, mapping, side=args.side,
                       ring_rule=args.ring_rule, missing_as_fail=args.missing_as_fail)
    if args.manifest:
        keep = benchmark_chains(args.manifest, include_duplicates=args.include_duplicates)
        dropped = sorted(set(df.chain) - keep)
        print(f"{len(dropped)} chain(s) measured but not in the benchmark set"
              f"{': ' + ', '.join(dropped) if dropped else ''}", file=sys.stderr)
        df = df[df.chain.isin(keep)].reset_index(drop=True)
    if args.common_only:
        keep = common_chains(df)
        print(f"{len(keep)} chains predicted by all {len(mapping)} models", file=sys.stderr)
        df = df[df.chain.isin(keep)].reset_index(drop=True)

    print(summary(df).to_string(index=False), file=sys.stderr)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    compact(df).to_csv(args.csv, index=False)
    print(f"\n-> {args.csv}  ({len(df)} rows)", file=sys.stderr)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, sep="\t", index=False)
        print(f"-> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
