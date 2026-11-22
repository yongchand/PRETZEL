#!/usr/bin/env python3
"""
summarise_checks.py -- one table for all four models, from both checks.

    python3 config_validation/summarise_checks.py \\
        --configs ~/Documents/peptide_benchmark_work/configs_pretzel \\
        --components ~/Documents/peptide_benchmark_work/components_pretzel.cif

Reads the per-model ``config_fidelity_<MODEL>.tsv`` files already written beside the
configs, re-runs ``config_selfcheck`` over the whole tree, and writes two things into the
config directory:

``check_summary.csv``   one row per model, the numbers
``check_summary.md``    the same table with the findings spelled out underneath

Why a separate script rather than another line in ``run_pipeline.sh``: the two checks
answer different questions and are run per model, so the only place their results meet is
in a reader's head. That is exactly where a discrepancy hides -- "Protenix covers 322 and
AF3 covers 329" is invisible until the two are on one line.

**Every number here is read from the check outputs, not recomputed.** If this disagreed
with them it would be a third opinion, and the point of a summary is to have none.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from modules.pretzel_shared.data_dir import data_path, input_path  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

MODELS = ("Protenix", "AF3", "Boltz2", "HighFold3")

#: What each column means, printed under the table so it does not need explaining twice.
GLOSSARY = {
    "configs": "config files written for this model",
    "chains": "peptide chains with at least one config",
    "self_consistent": "configs that, on their own terms, ask for nothing impossible",
    "faithful": "chains whose config describes the deposition it came from",
    "fully_expressed": "chains where every modelled residue reaches an entity",
    "bonds_declared": "inter-residue bonds the config spells out",
    "bonds_implicit": "bonds the model makes itself along a chain",
    "bonds_uncovered": "bonds in the deposition that the config accounts for nowhere "
                       "— the number that must be 0",
    "bonds_invented": "bonds the config creates that the deposition does not have "
                      "— also must be 0",
    "bonds_format_ceiling": "bonds this model's input format cannot express. A property "
                            "of the format, not a defect: counted apart from a gap",
    "bonds_unapplied": "bonds the molecule could not represent, omitted on purpose",
    "bonds_repaired": "bonds where a recorded decision moved the config off the "
                      "deposition's own atom, deliberately",
}


def read_fidelity(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    if not rows:
        return None

    def total(col: str) -> int:
        return sum(int(float(r[col])) for r in rows if r.get(col) not in (None, ""))

    chains = {r["peptide_chain"] for r in rows}
    faithful = {r["peptide_chain"] for r in rows
                if str(r.get("config_faithful", "")).lower() == "true"}
    expressed = {r["peptide_chain"] for r in rows
                 if r.get("n_residues") and r.get("n_residues_expressed")
                 and r["n_residues"] == r["n_residues_expressed"]}
    return {
        "rows": len(rows),
        "chains": len(chains),
        "faithful": len(faithful),
        "fully_expressed": len(expressed),
        "bonds_declared": total("n_bonds_declared"),
        "bonds_implicit": total("n_bonds_implicit"),
        "bonds_uncovered": total("n_bonds_uncovered"),
        "bonds_invented": total("n_bonds_invented"),
        "bonds_format_ceiling": total("n_bonds_format_limit"),
        "bonds_unapplied": total("n_bonds_unapplied"),
        "bonds_repaired": sum(1 for r in rows if r.get("bond_repaired_by_decision")),
        "_unfaithful": sorted(chains - faithful),
        "_short": sorted(chains - expressed),
    }


def run_selfcheck(configs: Path, components: Path) -> Dict[str, Dict[str, object]]:
    """Per model: how many configs it checked and which chains it flagged.

    Run here rather than parsed from the pipeline log, because the summary should be
    reproducible from the config tree alone -- someone handed the directory can run this
    and get the same table without the log that produced it.
    """
    out: Dict[str, Dict[str, object]] = {m: {"checked": 0, "flagged": set()} for m in MODELS}
    for model in MODELS:
        d = configs / model
        if not d.is_dir():
            continue
        proc = subprocess.run(
            [sys.executable, str(REPO / "config_validation" / "config_selfcheck.py"),
             "--configs", str(d), "--recurse", "--components", str(components)],
            capture_output=True, text=True, cwd=str(REPO))
        for line in proc.stdout.splitlines():
            t = line.strip()
            if t.startswith("checked ") and "config(s)" in t:
                out[model]["checked"] = int(t.split()[1])
            elif line.startswith("    ") and t and "_" in t.split(" ")[0]:
                stem = t.split(" ")[0]
                parts = stem.split("_")
                if len(parts) >= 2:
                    out[model]["flagged"].add(f"{parts[0]}_{parts[1]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding cofold_inputs/, processed_data/, "
                        "components.cif, and related outputs")
    ap.add_argument("--configs", type=Path, default=None)
    ap.add_argument("--components", type=Path, default=None)
    ap.add_argument("--fidelity-dir", type=Path, default=None,
                    help="where config_fidelity_<MODEL>.tsv live (default: --configs)")
    opts = ap.parse_args(argv)
    if opts.configs is None:
        if opts.data_dir is None:
            ap.error("--configs is required unless --data-dir or PRETZEL_DATA_DIR is set")
        opts.configs = data_path("cofold_inputs", data_dir=opts.data_dir, legacy=Path("cofold_inputs"))
    if opts.components is None:
        opts.components = input_path("components.cif", data_dir=opts.data_dir,
                                    legacy=Path("components.cif"))

    fid_dir = opts.fidelity_dir or opts.configs
    self_res = run_selfcheck(opts.configs, opts.components)

    rows: List[Dict[str, object]] = []
    for model in MODELS:
        d = opts.configs / model
        n_cfg = len([f for f in d.iterdir()
                     if f.suffix in (".json", ".yaml") and not f.name.startswith("cofold_jobs")]) \
            if d.is_dir() else 0
        fid = read_fidelity(fid_dir / f"config_fidelity_{model}.tsv") or {}
        sc = self_res[model]
        rows.append({
            "model": model,
            "configs": n_cfg,
            "chains": fid.get("chains", ""),
            "self_consistent": f"{sc['checked'] - len(sc['flagged'])}/{sc['checked']}"
                               if sc["checked"] else "",
            "faithful": f"{fid.get('faithful','')}/{fid.get('chains','')}" if fid else "",
            "fully_expressed": f"{fid.get('fully_expressed','')}/{fid.get('chains','')}"
                               if fid else "",
            "bonds_declared": fid.get("bonds_declared", ""),
            "bonds_implicit": fid.get("bonds_implicit", ""),
            "bonds_uncovered": fid.get("bonds_uncovered", ""),
            "bonds_invented": fid.get("bonds_invented", ""),
            "bonds_format_ceiling": fid.get("bonds_format_ceiling", ""),
            "bonds_unapplied": fid.get("bonds_unapplied", ""),
            "bonds_repaired": fid.get("bonds_repaired", ""),
            "selfcheck_flagged": ";".join(sorted(sc["flagged"])),
            "not_faithful": ";".join(fid.get("_unfaithful", [])),
            "not_fully_expressed": ";".join(fid.get("_short", [])),
        })

    csv_path = opts.configs / "check_summary.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"[write] {csv_path}")

    cols = ["model", "configs", "chains", "self_consistent", "faithful", "fully_expressed",
            "bonds_declared", "bonds_implicit", "bonds_uncovered", "bonds_invented",
            "bonds_format_ceiling", "bonds_unapplied", "bonds_repaired"]
    lines = ["# Check summary", "",
             f"Both checks over `{opts.configs}`, CCD `{opts.components.name}`.", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    lines += ["", "## What each column is", ""]
    lines += [f"* **{k}** — {v}" for k, v in GLOSSARY.items()]

    flagged = sorted({c for r in rows for c in str(r["selfcheck_flagged"]).split(";") if c})
    short = sorted({c for r in rows for c in str(r["not_fully_expressed"]).split(";") if c})
    unfaithful = sorted({c for r in rows for c in str(r["not_faithful"]).split(";") if c})
    lines += ["", "## Every chain either check flagged", ""]
    lines.append(f"* `config_selfcheck`: {', '.join(f'`{c}`' for c in flagged) or 'none'}")
    lines.append(f"* not fully expressed: {', '.join(f'`{c}`' for c in short) or 'none'}")
    lines.append(f"* not faithful: {', '.join(f'`{c}`' for c in unfaithful) or 'none'}")
    lines += ["", "Each one should have an entry in `edge_case_decisions.yaml` saying what "
              "was decided and whether the code applies it. A chain flagged here with no "
              "entry there is a new edge case, not a known one.", ""]

    md_path = opts.configs / "check_summary.md"
    md_path.write_text("\n".join(lines) + "\n")
    log(f"[write] {md_path}")

    log("")
    log("  " + "  ".join(f"{c:>14}" if c != "model" else f"{c:<11}" for c in cols[:7]))
    for r in rows:
        log("  " + "  ".join(f"{str(r[c]):>14}" if c != "model" else f"{str(r[c]):<11}"
                             for c in cols[:7]))
    log("")
    for r in rows:
        log(f"  {r['model']:<11} uncovered={r['bonds_uncovered']}  "
            f"invented={r['bonds_invented']}  "
            f"format ceiling={r['bonds_format_ceiling']}  "
            f"repaired={r['bonds_repaired']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
