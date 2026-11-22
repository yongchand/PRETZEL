#!/usr/bin/env python3
"""
compare_config_sets.py -- what changed between two config trees, per peptide chain.

    python3 modules/compare_config_sets.py \\
        --old ~/Documents/peptide_benchmark_work/models_cofold_inputs_v8 \\
        --new ~/Documents/peptide_benchmark_work/configs_pretzel \\
        --out ~/Documents/peptide_benchmark_work/configs_pretzel/config_comparison_v8_vs_pretzel.csv

**TEMPORARY.** Written to answer one question once -- did the refactor change the configs,
and where -- for the v8 tree against the pretzel tree. Delete it when that question is
answered. It lives under ``modules/`` rather than a stage directory for the same reason:
nothing imports it and nothing should.

One row per peptide chain, one column per model, so a chain that changed for one model and
not another is a single line to look at. The comparison is **semantic, not textual**: a
config is parsed into the handful of things that decide what the model is asked to build,
and two configs are "same" when those agree. A reordered key or a different job name is not
a change worth a row.

What is compared, per model
---------------------------
The same five facts for each, however the format spells them:

``n_entities``      how many chains and ligands the model is given
``peptide_seqs``    the peptide's own sequence(s), in order
``target_seqs``     the receptor sequences, as a sorted set -- order is an id-assignment
                    detail, membership is not
``ligands``         the ligand components or SMILES, sorted
``bonds``           the declared covalent bonds, as sorted (atom, atom) pairs with their
                    residue positions. The single most important column: a bond appearing
                    or disappearing is a different question being asked of the model.

Verdicts
--------
``same``            every compared fact agrees
``changed: <what>`` the fields that differ, comma separated
``only in new``     the chain has a config now and did not before -- the set grew
``only in old``     the chain had one and does not now -- worth explaining, always
``absent``          neither tree has it
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from modules.mmcif_reading.exact_paths import exists_exact  # noqa: E402
from modules.pretzel_shared.data_dir import input_path  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

#: model -> (subdirectory in the old tree, subdirectory in the new tree, filename suffix).
#: The two trees use different case for three of the four directories and the same
#: filenames inside them, which is why the suffix is shared and the directory is not.
MODELS = {
    "Protenix":  ("protenix",  "Protenix",  ("_seq_Protenix.json", "_smiles_Protenix.json")),
    "AF3":       ("AF3",       "AF3",       ("_AF3.json",)),
    "Boltz2":    ("boltz2",    "Boltz2",    ("_BOLTZ2.yaml",)),
    "HighFold3": ("highfold3", "HighFold3", ("_HighFold3.json",)),
}

#: The facts compared, in the order the verdict lists them.
#:
#: ``cyclic`` is Boltz2's backbone-closure flag and is its own column rather than a bond,
#: even though it asks for the same chemistry. Folding it into ``bonds`` put a
#: ``("cyclic", "True")`` pair into a list of ``((pos, atom), (pos, atom))`` pairs and the
#: sort raised on the mixed shapes -- which is the right reason not to conflate two things
#: that are spelled differently.
FIELDS = ("n_entities", "peptide_seqs", "target_seqs", "ligands", "bonds", "cyclic")


# --------------------------------------------------------------------------- #
# Reading each format down to the same five facts                             #
# --------------------------------------------------------------------------- #

def _read_af3(path: Path) -> dict:
    """AF3 and HighFold3 share this format."""
    cfg = json.loads(path.read_text())
    seqs = cfg.get("sequences", [])
    prot = [e["protein"] for e in seqs if "protein" in e]
    ligs = [e["ligand"] for e in seqs if "ligand" in e]
    # The peptide is the leading run of protein entities; the builders emit it first and
    # the receptor after. Without the manifest there is nothing better to key on, and the
    # split only matters for telling a peptide change from a receptor change.
    bonds = []
    for pair in cfg.get("bondedAtomPairs", []) or []:
        (c1, r1, a1), (c2, r2, a2) = pair
        bonds.append(tuple(sorted(((str(r1), a1), (str(r2), a2)))))
    return {
        "n_entities": len(seqs),
        "_proteins": [p.get("sequence", "") for p in prot],
        "ligands": sorted(str(l.get("ccdCodes") or l.get("smiles") or "") for l in ligs),
        "bonds": sorted(bonds),
    }


def _read_boltz2(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text()) or {}
    seqs = cfg.get("sequences", [])
    prot = [e["protein"] for e in seqs if "protein" in e]
    ligs = [e["ligand"] for e in seqs if "ligand" in e]
    bonds = []
    for c in cfg.get("constraints", []) or []:
        b = c.get("bond")
        if not b:
            continue
        (c1, r1, a1), (c2, r2, a2) = b["atom1"], b["atom2"]
        bonds.append(tuple(sorted(((str(r1), a1), (str(r2), a2)))))
    return {
        "n_entities": len(seqs),
        "_proteins": [p.get("sequence", "") for p in prot],
        "ligands": sorted(str(l.get("ccd") or l.get("smiles") or "") for l in ligs),
        "bonds": sorted(bonds),
        # Boltz2's cyclic flag is a bond by another name: it asks the model to close the
        # backbone. Folded into `bonds` so a chain that swapped one for the other reads as
        # a bond change rather than as no change at all.
        "_cyclic": [p.get("cyclic", False) for p in prot],
    }


def _read_protenix(path: Path) -> dict:
    cfg = json.loads(path.read_text())[0]
    seqs = cfg.get("sequences", [])
    prot = [e["proteinChain"] for e in seqs if "proteinChain" in e]
    ligs = [e["ligand"] for e in seqs if "ligand" in e]
    bonds = []
    for b in cfg.get("covalent_bonds", []) or []:
        bonds.append(tuple(sorted(((str(b.get("position1")), b.get("atom1")),
                                   (str(b.get("position2")), b.get("atom2"))))))
    return {
        "n_entities": len(seqs),
        "_proteins": [p.get("sequence", "") for p in prot],
        "ligands": sorted(str(l.get("ligand") or "") for l in ligs),
        "bonds": sorted(bonds),
    }


READERS = {"Protenix": _read_protenix, "AF3": _read_af3,
           "HighFold3": _read_af3, "Boltz2": _read_boltz2}


def _split_peptide(facts: dict, n_peptide: int) -> dict:
    """Split the protein entities into the peptide's and the receptor's.

    ``n_peptide`` comes from the new manifest. When a chain is absent from it -- an old
    config for a chain the new set dropped -- everything falls into ``target_seqs`` and the
    verdict says so, which is the honest answer rather than a guess at the split.
    """
    prot = facts.pop("_proteins", [])
    cyclic = facts.pop("_cyclic", None)
    facts["peptide_seqs"] = list(prot[:n_peptide])
    facts["target_seqs"] = sorted(prot[n_peptide:])
    facts["cyclic"] = ([bool(c) for c in cyclic[:n_peptide]] if cyclic else [])
    return facts


def read_config(model: str, path: Path, n_peptide: int) -> Optional[dict]:
    try:
        return _split_peptide(READERS[model](path), n_peptide)
    except Exception as exc:                                        # noqa: BLE001
        return {"_error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# Comparing                                                                   #
# --------------------------------------------------------------------------- #

def verdict(old: Optional[dict], new: Optional[dict]) -> str:
    if old is None and new is None:
        return "absent"
    if old is None:
        return "only in new"
    if new is None:
        return "only in old"
    if "_error" in old or "_error" in new:
        return f"unreadable ({old.get('_error') or new.get('_error')})"
    differ = [f for f in FIELDS if old.get(f) != new.get(f)]
    return "same" if not differ else "changed: " + ", ".join(differ)


def detail(old: Optional[dict], new: Optional[dict]) -> str:
    """One line naming what actually moved, for the columns that changed."""
    if not (old and new) or "_error" in old or "_error" in new:
        return ""
    bits = []
    for f in FIELDS:
        a, b = old.get(f), new.get(f)
        if a == b:
            continue
        if f == "bonds":
            # Multisets, not sets. The most common bond change between these two trees is a
            # bond declared TWICE in the old config and once in the new -- 9GRF-M asked for
            # all four of its glycan links twice -- and a set difference reports that as no
            # change at all, which is the opposite of the truth.
            from collections import Counter
            ca, cb = Counter(tuple(x) for x in a), Counter(tuple(x) for x in b)
            name = lambda p: f"{p[0][1]}-{p[1][1]}"
            gone, added, dedup = [], [], []
            for k in set(ca) | set(cb):
                d = cb[k] - ca[k]
                if d == 0:
                    continue
                if cb[k] == 0:
                    gone.append(name(k))
                elif ca[k] == 0:
                    added.append(name(k))
                elif d < 0:
                    dedup.append(f"{name(k)} x{ca[k]}->x{cb[k]}")
                else:
                    dedup.append(f"{name(k)} x{ca[k]}->x{cb[k]}")
            bits.append("bonds " + (f"-[{';'.join(sorted(gone))}] " if gone else "")
                        + (f"+[{';'.join(sorted(added))}] " if added else "")
                        + (f"dup[{';'.join(sorted(dedup))}]" if dedup else ""))
        elif f == "n_entities":
            bits.append(f"entities {a}->{b}")
        else:
            bits.append(f"{f} {len(a) if isinstance(a, list) else a}"
                        f"->{len(b) if isinstance(b, list) else b}")
    return "; ".join(bits).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptide_manifest.json and runtime outputs")
    ap.add_argument("--old", type=Path, required=True, help="the previous config tree")
    ap.add_argument("--new", type=Path, required=True, help="the new config tree")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args(argv)
    if opts.manifest is None:
        opts.manifest = input_path("peptide_manifest.json", data_dir=opts.data_dir,
                                   legacy=REPO / "modules" / "processed_data"
                                   / "peptide_manifest.json")

    manifest = json.loads(opts.manifest.read_text())
    n_peptide: Dict[str, int] = {}
    category: Dict[str, str] = {}
    for row in manifest:
        stem = f"{row['pdb']}_{row['chain']}"
        category[stem] = row.get("category", "")
        if "build" in row:
            n_peptide[stem] = len(row["build"]["segments"])

    # every chain either tree has a config for, in either naming
    stems = set()
    for model, (old_dir, new_dir, suffixes) in MODELS.items():
        for root, sub in ((opts.old, old_dir), (opts.new, new_dir)):
            d = root / sub
            if not d.is_dir():
                continue
            for f in d.iterdir():
                for suf in suffixes:
                    if f.name.endswith(suf):
                        stems.add(f.name[:-len(suf)])
    log(f"{len(stems)} peptide chain(s) appear in one tree or the other")

    rows = []
    for stem in sorted(stems):
        row = {"peptide_chain": stem, "category": category.get(stem, "")}
        for model, (old_dir, new_dir, suffixes) in MODELS.items():
            verdicts, details = [], []
            for suf in suffixes:
                o = opts.old / old_dir / f"{stem}{suf}"
                n = opts.new / new_dir / f"{stem}{suf}"
                np_ = n_peptide.get(stem, 0)
                # the smiles encoding is one ligand entity and no polymer peptide
                if "_smiles_" in suf:
                    np_ = 0
                fo = read_config(model, o, np_) if exists_exact(o) else None
                fn = read_config(model, n, np_) if exists_exact(n) else None
                v = verdict(fo, fn)
                tag = "smiles" if "_smiles_" in suf else ("seq" if "_seq_" in suf else "")
                verdicts.append(f"{tag}: {v}" if tag else v)
                d = detail(fo, fn)
                if d:
                    details.append(f"{tag}: {d}" if tag else d)
            row[model] = " | ".join(verdicts)
            row[f"{model}_detail"] = " | ".join(details)
        rows.append(row)

    cols = (["peptide_chain", "category"]
            + [c for m in MODELS for c in (m, f"{m}_detail")])
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with opts.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    log(f"[write] {opts.out} ({len(rows)} row(s))")

    log("\nverdict spread per model (one count per config, so Protenix is 2 per chain):")
    for model in MODELS:
        counts: Dict[str, int] = {}
        what: Dict[str, int] = {}
        for r in rows:
            for part in r[model].split(" | "):
                # strip the "seq: " / "smiles: " prefix, keep the verdict
                v = part.split(": ", 1)[1] if part.startswith(("seq: ", "smiles: ")) else part
                head = "changed" if v.startswith("changed") else v
                counts[head] = counts.get(head, 0) + 1
                if head == "changed":
                    for f in v[len("changed: "):].split(", "):
                        what[f] = what.get(f, 0) + 1
        log(f"  {model:11} " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        if what:
            log(f"              of the changed, by field: "
                + "  ".join(f"{k}={v}" for k, v in sorted(what.items(), key=lambda x: -x[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
