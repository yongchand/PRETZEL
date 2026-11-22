#!/usr/bin/env python3
"""
dataset_profile.py -- what the Pretzel set is made of, as standalone descriptive figures.
These are distributions, not embeddings: each figure answers one question about the dataset
directly, without a dimensionality reduction in between.  Six files:

``profile_size.png``
    Residue count, heavy atoms and molecular weight.  All three measure the same thing, so
    they share a figure -- reading them as three independent axes would be a mistake.
``profile_chemistry.png``
    cLogP, topological polar surface area, rotatable bonds, hydrogen-bond donors and
    acceptors, and the fraction of sp3 carbons.  Rule-of-five and Veber thresholds are
    drawn as reference lines because the interesting fact about a macrocyclic peptide set is
    how far past them it sits.
``profile_canonical_vs_noncanonical.png``
    How many peptides are built only from the 20 standard amino acids, and how heavily the
    rest are modified.
``profile_noncanonical_monomers.png``
    Which non-standard monomers actually occur, by count.

Four files, not six: the "how the sample was made" and "where the sequence came from"
figures are not in this paper, and they were the only reason this script opened an mmCIF.
Dropping them makes the whole descriptive stage run from the manifest alone.

deps: numpy, rdkit, matplotlib.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_curation import pretzel_set  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

#: Rule-of-five (Lipinski) and rotatable-bond (Veber) thresholds, for reference lines only.
#: They were derived from orally absorbed small molecules, so a macrocyclic peptide set is
#: expected to sit outside them; the lines are context, not a pass mark.
THRESHOLDS = {
    "mw": (500.0, "Ro5: 500 Da"),
    "logp": (5.0, "Ro5: cLogP 5"),
    "hbd": (5.0, "Ro5: 5 donors"),
    "hba": (10.0, "Ro5: 10 acceptors"),
    "rotatable": (10.0, "Veber: 10 rotatable"),
}


# --------------------------------------------------------------------------------------
# properties
# --------------------------------------------------------------------------------------


def properties(peptides: List[pretzel_set.Peptide]) -> List[Dict]:
    """One dict of raw, un-normalized properties per peptide.

    Un-normalized on purpose: this module reports the distributions as they are,
    which divides everything by heavy-atom count so that size cancels.  Here size is one of
    the things being described, so the properties stay extensive (growing with the
    molecule) and molecular weight, heavy atoms and residue count are all reported.
    """
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    # 72% of the manifest SMILES carry formal charges, because they were written from the
    # deposited model: a lysine is [NH3+], an aspartate is [O-].  cLogP and the hydrogen-bond
    # counts of a charged species are not comparable to the published values for these
    # molecules, and the charged form drags the cLogP median from -3.9 to -5.6.  So the
    # profile is computed on the neutral form, and the as-deposited cLogP is kept alongside
    # it so the correction is auditable rather than silent.  Six peptides keep a charge
    # after uncharging -- permanently charged groups such as a quaternary ammonium -- which
    # is correct, not a failure.
    uncharger = rdMolStandardize.Uncharger()

    out: List[Dict] = []
    for pep in peptides:
        mol = pep.mol
        try:
            neutral = uncharger.uncharge(mol)
        except Exception:
            neutral = mol
        out.append({
            "pdb_id": pep.pdb_id,
            "chain": pep.chain,
            "n_residues": pep.n_residues,
            "n_heavy_atoms": pep.n_heavy_atoms,
            "mw": Descriptors.MolWt(neutral),
            "logp": Descriptors.MolLogP(neutral),
            "logp_as_deposited": Descriptors.MolLogP(mol),
            "net_charge_as_deposited": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
            "tpsa": rdMolDescriptors.CalcTPSA(neutral),
            "rotatable": rdMolDescriptors.CalcNumRotatableBonds(neutral),
            "hbd": rdMolDescriptors.CalcNumHBD(neutral),
            "hba": rdMolDescriptors.CalcNumHBA(neutral),
            "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(neutral),
            "n_noncanonical": pep.n_noncanonical,
            "frac_noncanonical": pep.frac_noncanonical,
            "all_canonical": pep.n_noncanonical == 0,
            "n_nonstandard_fragments": len(pep.nonstandard_fragments),
            "sequence": pep.sequence,
            "smiles": pep.smiles,
        })
    return out


def cross_check_ncaa(rows: List[Dict], notes: Dict[str, Dict[str, str]]) -> Dict:
    """Compare this module's non-standard-residue call against the curated ``has_ncaa``.

    Two independent records of the same fact, so a disagreement is reported rather than
    quietly resolved in favour of one.  Two known sources of mismatch, both expected:

    * The curated column is per PDB **entry** and is inherited by every peptide chain of
      that entry, while this measure is per chain.
    * The curated column counts a bonded non-standard *fragment* -- a linker or a capping
      acid, which is not an amino acid -- as non-canonical content, while
      :attr:`pretzel_set.Peptide.noncanonical_residues` counts only residues.  Counting
      fragments as well raises agreement from 90% to 94%, which is why both readings are
      reported here instead of one being called correct.
    """
    strict_agree = lenient_agree = unannotated = 0
    examples: List[str] = []
    for row in rows:
        flag = str(notes.get(row["pdb_id"], {}).get("has_ncaa", "")).strip().lower()
        if flag not in ("true", "false"):
            unannotated += 1
            continue
        curated = flag == "true"
        strict = not row["all_canonical"]
        lenient = strict or row["n_nonstandard_fragments"] > 0
        strict_agree += (strict == curated)
        lenient_agree += (lenient == curated)
        if lenient != curated and len(examples) < 8:
            examples.append(f"{row['pdb_id']}/{row['chain']}")
    n = len(rows) - unannotated
    return {
        "n_compared": n,
        "residues_only_agree": strict_agree,
        "residues_plus_fragments_agree": lenient_agree,
        "unannotated": unannotated,
        "still_disagreeing_examples": examples,
    }


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------


def _hist(ax, values: Sequence[float], bins, xlabel: str, threshold=None,
          log_x: bool = False) -> None:
    """One histogram, with the median marked and an optional reference threshold."""
    values = np.asarray(values, dtype=np.float64)
    ax.hist(values, bins=bins, color="tab:blue", alpha=0.8, edgecolor="white",
            linewidth=0.4)
    median = float(np.median(values))
    ax.axvline(median, color="black", linewidth=1.2,
               label=f"median {median:.3g}")
    if threshold is not None:
        cut, text = threshold
        share = float((values <= cut).mean())
        ax.axvline(cut, color="tab:red", linestyle="--", linewidth=1.2,
                   label=f"{text} ({100 * share:.0f}% below)")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("peptides")
    ax.legend(fontsize=8, frameon=False)


def draw_size(fig_dir: Path, rows: List[Dict]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    _hist(axes[0], [r["n_residues"] for r in rows],
          bins=np.arange(0, max(r["n_residues"] for r in rows) + 3, 2),
          xlabel="residues")
    _hist(axes[1], [r["n_heavy_atoms"] for r in rows], bins=30,
          xlabel="heavy atoms")
    _hist(axes[2], [r["mw"] for r in rows], bins=30,
          xlabel="molecular weight (Da)", threshold=THRESHOLDS["mw"])
    fig.suptitle(f"Pretzel size distribution (n={len(rows)}) -- three views of one quantity",
                 fontsize=13)
    _save(fig, fig_dir / "profile_size.png")


def draw_chemistry(fig_dir: Path, rows: List[Dict]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    _hist(axes[0, 0], [r["logp"] for r in rows], bins=30, xlabel="cLogP",
          threshold=THRESHOLDS["logp"])
    _hist(axes[0, 1], [r["tpsa"] for r in rows], bins=30,
          xlabel="topological polar surface area (Å$^2$)")
    _hist(axes[0, 2], [r["rotatable"] for r in rows], bins=30,
          xlabel="rotatable bonds", threshold=THRESHOLDS["rotatable"])
    _hist(axes[1, 0], [r["hbd"] for r in rows], bins=25,
          xlabel="hydrogen-bond donors", threshold=THRESHOLDS["hbd"])
    _hist(axes[1, 1], [r["hba"] for r in rows], bins=25,
          xlabel="hydrogen-bond acceptors", threshold=THRESHOLDS["hba"])
    _hist(axes[1, 2], [r["fraction_csp3"] for r in rows], bins=25,
          xlabel="fraction of sp$^3$ carbons")
    fig.suptitle(f"Pretzel physicochemical profile (n={len(rows)}); dashed lines are "
                 f"small-molecule thresholds, shown for context", fontsize=13)
    _save(fig, fig_dir / "profile_chemistry.png")


def draw_canonical(fig_dir: Path, rows: List[Dict]) -> None:
    import matplotlib.pyplot as plt

    canonical = [r for r in rows if r["all_canonical"]]
    modified = [r for r in rows if not r["all_canonical"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    ax = axes[0]
    labels = ["only standard\namino acids", "contains\nnon-standard"]
    counts = [len(canonical), len(modified)]
    bars = ax.bar(labels, counts, color=["tab:green", "tab:orange"], alpha=0.85)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 3,
                f"{count}\n({100 * count / len(rows):.0f}%)",
                ha="center", fontsize=10)
    ax.set_ylabel("peptides")
    ax.set_ylim(0, max(counts) * 1.22)
    ax.set_title("Residue alphabet")

    ax = axes[1]
    fracs = np.array([r["frac_noncanonical"] for r in modified])
    ax.hist(fracs, bins=np.linspace(0, 1, 21), color="tab:orange", alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.axvline(float(np.median(fracs)), color="black", linewidth=1.2,
               label=f"median {np.median(fracs):.2f}")
    ax.set_xlabel("fraction of residues that are non-standard")
    ax.set_ylabel("peptides")
    ax.set_title(f"How modified, among the {len(modified)} that are")
    ax.legend(fontsize=9, frameon=False)

    fig.suptitle(f"Standard versus non-standard residues (n={len(rows)})", fontsize=13)
    _save(fig, fig_dir / "profile_canonical_vs_noncanonical.png")


def draw_monomers(fig_dir: Path, peptides: List[pretzel_set.Peptide], top: int = 25) -> None:
    import matplotlib.pyplot as plt

    counts = collections.Counter(
        comp_id for pep in peptides for comp_id in pep.noncanonical_residues
    )
    common = counts.most_common(top)
    fig, ax = plt.subplots(figsize=(8.4, max(5.0, 0.28 * len(common) + 1.6)))
    names = [name for name, _ in common][::-1]
    values = [value for _, value in common][::-1]
    ax.barh(np.arange(len(names)), values, color="tab:orange", alpha=0.85)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("occurrences across the set")
    ax.set_title(f"Most common non-standard monomers\n"
                 f"({len(counts)} distinct types, "
                 f"{sum(counts.values())} occurrences in total; top {len(common)} shown)")
    _save(fig, fig_dir / "profile_noncanonical_monomers.png")


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    log(f"[write] {path}")


#: Columns of ``dataset_profile.tsv``, in order. Three fewer than before: ``made_how``,
#: ``organism`` and ``designed_sequence`` came from ``entry_source.py``, which was the only
#: reason this script opened an mmCIF and fed two figures that are not in this paper.
TSV_COLUMNS = ["pdb_id", "chain", "n_residues", "n_heavy_atoms", "mw", "logp",
               "logp_as_deposited", "net_charge_as_deposited", "tpsa", "rotatable", "hbd",
               "hba", "fraction_csp3", "n_noncanonical", "frac_noncanonical",
               "all_canonical", "n_nonstandard_fragments", "sequence"]


def write_tsv(path: Path, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(TSV_COLUMNS) + "\n")
        for row in rows:
            fh.write("\t".join(
                f"{row[c]:.6g}" if isinstance(row[c], float) else str(row[c])
                for c in TSV_COLUMNS) + "\n")
    log(f"[write] {path}")


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q = np.quantile(arr, [0, 0.25, 0.5, 0.75, 1.0])
    return {"min": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "max": float(q[4])}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="peptide_manifest.json")
    ap.add_argument("--annotations", default=None,
                    help="the curated entry list (peptides_list.csv), used only to cross-check has_ncaa")
    ap.add_argument("--out", required=True, help="output directory for the TSV and summary")
    ap.add_argument("--fig-dir", default=None,
                    help="where the figures go (default: alongside --out)")
    opts = ap.parse_args(argv)

    out_dir = Path(opts.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(opts.fig_dir) if opts.fig_dir else out_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")

    peptides = pretzel_set.load(opts.manifest)
    rows = properties(peptides)
    canonical = sum(1 for r in rows if r["all_canonical"])

    log(f"[info] residue alphabet: {canonical} peptides use only the 20 standard amino "
        f"acids, {len(rows) - canonical} contain at least one non-standard residue")
    for field in ("n_residues", "n_heavy_atoms", "mw", "logp", "tpsa", "rotatable"):
        q = quantiles([r[field] for r in rows])
        log(f"[info] {field:14} median {q['median']:8.3g}  "
            f"IQR {q['q25']:.3g}-{q['q75']:.3g}  range {q['min']:.3g}-{q['max']:.3g}")

    check = None
    if opts.annotations:
        notes = pretzel_set.load_annotations(opts.annotations)
        check = cross_check_ncaa(rows, notes)
        n = check["n_compared"]
        log(f"[info] cross-check against the curated has_ncaa flag, over {n} peptides: "
            f"counting residues only agrees {check['residues_only_agree']} "
            f"({100 * check['residues_only_agree'] / n:.0f}%); also counting bonded "
            f"non-standard fragments agrees {check['residues_plus_fragments_agree']} "
            f"({100 * check['residues_plus_fragments_agree'] / n:.0f}%)")
        if check["still_disagreeing_examples"]:
            log(f"[info]   still disagreeing (per-entry vs per-chain annotation): "
                f"{', '.join(check['still_disagreeing_examples'])}")

    draw_size(fig_dir, rows)
    draw_chemistry(fig_dir, rows)
    draw_canonical(fig_dir, rows)
    draw_monomers(fig_dir, peptides)

    write_tsv(out_dir / "dataset_profile.tsv", rows)
    monomers = collections.Counter(
        comp_id for pep in peptides for _, comp_id in pep.modifications)
    (out_dir / "summary.json").write_text(json.dumps({
        "n_peptides": len(rows),
        "n_distinct_smiles": pretzel_set.n_distinct(peptides),
        "residue_alphabet": {"only_standard": canonical,
                             "contains_non_standard": len(rows) - canonical},
        "non_standard_monomers": {"n_distinct": len(monomers),
                                  "n_occurrences": sum(monomers.values()),
                                  "most_common": monomers.most_common(30)},
        "distributions": {f: quantiles([r[f] for r in rows]) for f in
                          ("n_residues", "n_heavy_atoms", "mw", "logp", "tpsa",
                           "rotatable", "hbd", "hba", "fraction_csp3")},
        "has_ncaa_cross_check": check,
    }, indent=2) + "\n", encoding="utf-8")
    log(f"[write] {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
