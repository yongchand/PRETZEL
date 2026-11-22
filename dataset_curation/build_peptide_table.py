#!/usr/bin/env python3
"""
Flatten a peptide manifest, merge in RMSD and cyclization-method results,
and write a single CSV.

Example:
    python build_peptide_table.py \
        --manifest    <DATA_DIR_PATH>/peptide_manifest.json \
        --rmsd        <DATA_DIR_PATH>/pxm_rmsd_results.csv \
        --novelty     <DATA_DIR_PATH>/novelty_results.csv \
        --output      <DATA_DIR_PATH>/peptide_merged.csv

    OR if using the default data directory layout:
    python3 build_peptide_table.py \
        --data-dir <DATA_DIR_PATH>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_shared.cyclization import (COLLAPSED_COLUMN, load_annotations, load_policy,
                                        report, rows_from_manifest, write_rows)

MERGE_KEYS = ["pdb", "chain"]
MODEL_RENAMES = {"AF3": "AlphaFold3"}


def log(msg: str) -> None:
    print(msg, file=sys.stderr)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def flatten_entry(entry: dict) -> dict:
    """One manifest entry -> one flat row. Nested fields are collapsed to strings."""
    bond_req = entry.get("bond_requirements") or {}
    bond_sub = entry.get("bond_subtypes") or {}
    return {
        "pdb":                      entry.get("pdb"),
        "chain":                    entry.get("chain"),
        "category":                 entry.get("category"),
        "cyclization_methods":       entry.get("cyclization_methods"),
        "duplicate_of_chain":       entry.get("duplicate_of_chain"),
        "foldable_as_single_chain": entry.get("foldable_as_single_chain"),
        "n_segments":               entry.get("n_segments"),
        "n_ligand_entities":        entry.get("n_ligand_entities"),
        "implicit_backbone_bonds":  entry.get("implicit_backbone_bonds"),
        "smiles":                   entry.get("smiles"),
        "target_chains":            ",".join(entry.get("target_chains") or []),
        "non_contacting_chains":    ",".join(entry.get("non_contacting_chains_not_declared") or []),
        "residues":                 "; ".join(
                                        f"{k}: {v}"
                                        for k, v in (entry.get("residues") or {}).items()
                                    ),
        "declared_bonds":           "; ".join(entry.get("declared_bonds") or []),
        "bond_req_protein_ligand":  bond_req.get("protein-ligand", 0),
        "bond_req_ligand_ligand":   bond_req.get("ligand-ligand", 0),
        "bond_sub_side_chain":      bond_sub.get("side-chain", 0),
        "bond_sub_linker":          bond_sub.get("linker", 0),
        "bond_sub_amide":           bond_sub.get("amide", 0),
    }


def load_manifest_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    # tolerate either a bare list or {"entries": [...]}-style wrappers
    if isinstance(data, dict):
        for key in ("entries", "peptides", "manifest", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            raise ValueError(f"{path}: expected a list of entries, got keys {list(data)}")
    return data


def load_manifest(path: Path) -> tuple[list[dict], pd.DataFrame]:
    data = load_manifest_rows(path)
    df = pd.DataFrame([flatten_entry(e) for e in data])
    log(f"manifest:    {len(df)} rows")

    dupes = df.duplicated(subset=MERGE_KEYS).sum()
    if dupes:
        log(f"  WARNING: {dupes} duplicate (pdb, chain) rows -- these will fan out on merge")
    return data, df


def load_table(path: Path) -> pd.DataFrame:
    """Read a CSV, TSV, or JSON side table."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return pd.DataFrame(json.loads(path.read_text()))
    if suffix in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# merging
# --------------------------------------------------------------------------- #

def merge_with_report(
    left: pd.DataFrame,
    right: pd.DataFrame,
    label: str,
    suffix: str,
) -> pd.DataFrame:
    """
    Left-join `right` onto `left` on whatever merge keys both frames share.

    Columns that exist on both sides (other than the keys) get `suffix` appended
    on the right-hand copy, so nothing is silently clobbered or renamed to _x/_y.
    """
    keys = [k for k in MERGE_KEYS if k in left.columns and k in right.columns]
    if not keys:
        raise ValueError(
            f"{label}: no shared merge key. "
            f"Need one of {MERGE_KEYS}; right side has {list(right.columns)}"
        )

    overlap = [c for c in right.columns if c in left.columns and c not in keys]
    if overlap:
        log(f"  overlapping columns renamed with '{suffix}': {', '.join(overlap)}")
        right = right.rename(columns={c: f"{c}{suffix}" for c in overlap})

    before = len(left)
    out = left.merge(right, on=keys, how="left", indicator="_merge_flag")

    unmatched = int((out["_merge_flag"] == "left_only").sum())
    out = out.drop(columns="_merge_flag")

    log(f"  joined {label} on {keys}: {before} -> {len(out)} rows, {unmatched} unmatched")
    return out

def normalize_cyclization_methods(manifest: pd.DataFrame, policy: dict) -> pd.DataFrame:
    """Replace raw method lists with policy-defined classes, preserving raw values."""
    import ast

    from modules.pretzel_shared.cyclization import collapse

    # The policy maps subtype -> method. Invert that mapping so we can
    # classify the method lists already stored in the manifest.
    method_subtypes: dict[str, list[str]] = {}
    for subtype, method in policy["methods"].items():
        if method is not None:
            method_subtypes.setdefault(method, []).append(subtype)

    def parse_methods(value) -> list[str]:
        if isinstance(value, (list, tuple)):
            methods = list(value)
        elif value is None or (not isinstance(value, str) and pd.isna(value)):
            return []
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return []

            if text.startswith("["):
                try:
                    methods = json.loads(text)
                except json.JSONDecodeError:
                    # Support CSV values such as "['stapled']" safely.
                    methods = ast.literal_eval(text)
                if not isinstance(methods, list):
                    raise ValueError(f"Expected a method list, got {value!r}")
            else:
                methods = text.split(";")
        else:
            raise ValueError(f"Unsupported cyclization_methods value: {value!r}")

        if not all(isinstance(method, str) for method in methods):
            raise ValueError(f"Method names must be strings: {value!r}")

        return list(dict.fromkeys(
            method.strip() for method in methods if method.strip()
        ))

    result = manifest.copy()
    raw_values, classes, reasons = [], [], []

    for _, row in result.iterrows():
        methods = parse_methods(row.get("cyclization_methods"))
        unknown = set(methods) - set(method_subtypes)
        if unknown:
            raise ValueError(
                f"{row['pdb']}_{row['chain']}: methods absent from "
                f"cyclization_classes.json: {sorted(unknown)}"
            )

        subtypes = {
            subtype
            for method in methods
            for subtype in method_subtypes[method]
        }
        klass, why = collapse(subtypes, policy)

        raw_values.append(json.dumps(methods, ensure_ascii=False))
        classes.append(klass or "")
        reasons.append(why)

    result["cyclization_methods_raw"] = raw_values
    result["cyclization_methods"] = classes
    result["cyclization_class_reason"] = reasons
    return result

# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    import os

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Central data store using the run_pipeline.sh layout. "
            "Falls back to DATA_DIR, PRETZEL_DATA_DIR, or PRETZEL_EXTERNAL_ROOT."
        ),
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest override (default: <data-dir>/peptide_manifest.json).",
    )
    p.add_argument(
        "--rmsd",
        type=Path,
        default=None,
        help=(
            "RMSD table override (default: <data-dir>/pxm_rmsd_results.csv "
            "if present). Without RMSD, use manifest rows as the starting table."
        ),
    )
    p.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help=(
            "Entry-level annotations for cyclization agreement checks "
            "(default: <data-dir>/peptides_list.csv if present)."
        ),
    )
    p.add_argument(
        "--novelty",
        type=Path,
        default=None,
        help=(
            "Novelty table override "
            "(default: <data-dir>/processed_data/novelty/novelty_all.tsv "
            "if present)."
        ),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Merged CSV (default: <data-dir>/peptide_merged.csv; without a "
            "data directory, beside the RMSD table or in the repository root)."
        ),
    )
    p.add_argument(
        "--manifest-csv",
        type=Path,
        default=None,
        help="Also write the flattened manifest to this path.",
    )
    p.add_argument(
        "--cyclization-out",
        type=Path,
        default=None,
        help="Also write the derived per-chain cyclization table to this path.",
    )
    p.add_argument(
        "--keep-smiles",
        action="store_true",
        help="Keep rows where config_variant == 'smiles' (dropped by default).",
    )

    args = p.parse_args(argv)

    env_root = (
        os.environ.get("DATA_DIR")
        or os.environ.get("PRETZEL_DATA_DIR")
        or os.environ.get("PRETZEL_EXTERNAL_ROOT")
    )
    if args.data_dir is None and env_root:
        args.data_dir = Path(env_root)

    repo_root = Path(__file__).resolve().parents[1]
    if args.data_dir is not None:
        args.data_dir = args.data_dir.expanduser()
        root = args.data_dir
        processed = root / "processed_data"
        default_manifest = root / "peptide_manifest.json"
    else:
        # Legacy run_pipeline.sh layout without a central data store.
        root = repo_root
        processed = repo_root / "modules" / "processed_data"
        default_manifest = processed / "peptide_manifest.json"

    # Explicit CLI paths override inferred defaults. Relative CLI paths are
    # relative to the current working directory, not to --data-dir.
    args.manifest = (
        args.manifest.expanduser()
        if args.manifest is not None
        else default_manifest
    )
    if not args.manifest.is_file():
        p.error(
            f"Manifest not found: {args.manifest}. "
            "Run characterization first, or supply --manifest."
        )

    def optional_input(name: str, default: Path) -> Path | None:
        supplied = getattr(args, name)
        if supplied is not None:
            path = supplied.expanduser()
            if not path.is_file():
                p.error(f"--{name}: file not found: {path}")
            return path

        if default.is_file():
            return default

        log(f"{name}: default input absent; skipping ({default})")
        return None

    args.rmsd = optional_input("rmsd", root / "pxm_rmsd_results.csv")
    args.annotations = optional_input("annotations", root / "peptides_list.csv")
    args.novelty = optional_input(
        "novelty", processed / "novelty" / "novelty_all.tsv"
    )

    if args.output is not None:
        args.output = args.output.expanduser()
    elif args.data_dir is not None:
        args.output = root / "peptide_merged.csv"
    elif args.rmsd is not None:
        args.output = args.rmsd.parent / "peptide_merged.csv"
    else:
        args.output = repo_root / "peptide_merged.csv"

    for name in ("manifest_csv", "cyclization_out"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser())

    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    out_path = args.output

    # Resolve the policy beside this script instead of relying on a
    # potentially incorrect default path in the shared module.
    policy_path = Path(__file__).resolve().with_name("cyclization_classes.json")
    policy = load_policy(policy_path)

    manifest_rows, manifest = load_manifest(args.manifest)
    if manifest.empty:
        log(f"ERROR: no peptide records in {args.manifest}")
        return 1

    # This is the authoritative plotting category from the manifest methods.
    manifest = normalize_cyclization_methods(manifest, policy)

    log("manifest cyclization classes:")
    log(
        manifest["cyclization_methods"]
        .replace("", "(unresolved)")
        .value_counts()
        .to_string()
    )

    if args.manifest_csv:
        args.manifest_csv.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(args.manifest_csv, index=False)
        log(f"wrote flattened manifest -> {args.manifest_csv}")

    if args.rmsd is not None:
        rmsd = load_table(args.rmsd)
        log(f"rmsd:        {len(rmsd)} rows")

        # Require both identifiers for a chain-level classification.
        missing = set(MERGE_KEYS) - set(rmsd.columns)
        if missing:
            raise ValueError(f"RMSD table is missing merge keys: {sorted(missing)}")
        if manifest.duplicated(MERGE_KEYS).any():
            raise ValueError(
                "Manifest has duplicate (pdb, chain) keys; "
                "resolve these before attaching cyclization classes."
            )

        # Preserve any old classification supplied by the RMSD table,
        # but do not let it displace the newly mapped manifest category.
        for column in (
            "cyclization_methods",
            "cyclization_methods_raw",
            "cyclization_class_reason",
        ):
            if column in rmsd.columns:
                destination = f"{column}_rmsd"
                if destination in rmsd.columns:
                    raise ValueError(
                        f"RMSD table contains both {column} and {destination}; "
                        "remove the ambiguous duplicate before merging."
                    )
                rmsd = rmsd.rename(columns={column: destination})

        merged = merge_with_report(rmsd, manifest, "manifest", "_manifest")
    else:
        log("rmsd:        not supplied/found; using manifest rows")
        merged = manifest.copy()

    annotations = (
        load_annotations(args.annotations)
        if args.annotations is not None
        else None
    )
    cyc_rows = rows_from_manifest(
        manifest_rows,
        policy=policy,
        annotations=annotations,
    )

    if annotations is not None:
        report(cyc_rows)

    if args.cyclization_out:
        args.cyclization_out.parent.mkdir(parents=True, exist_ok=True)
        write_rows(cyc_rows, args.cyclization_out)

    cyc = pd.DataFrame(cyc_rows).rename(columns={"pdb_id": "pdb"})
    log(f"cyclization: {len(cyc)} rows")

    if not cyc.empty:
        # Keep the independent bond-derived class separate from the
        # requested classification of the manifest's method list.
        cyc = cyc.rename(
            columns={COLLAPSED_COLUMN: "cyclization_methods_bond_derived"}
        )
        merged = merge_with_report(merged, cyc, "cyclization", "_cyc")

    if args.novelty is not None:
        novelty = load_table(args.novelty)
        log(f"novelty:     {len(novelty)} rows")
        novelty = novelty.rename(columns={"pdb_id": "pdb"})
        merged = merge_with_report(merged, novelty, "novelty", "_novelty")

    if "config_variant" in merged.columns and not args.keep_smiles:
        dropped = int((merged["config_variant"] == "smiles").sum())
        merged = merged[merged["config_variant"] != "smiles"].copy()
        log(f"dropped {dropped} rows with config_variant == 'smiles'")

    if "model" in merged.columns:
        merged["model"] = merged["model"].replace(MODEL_RENAMES)

    merged["cyclization_methods"] = merged["cyclization_methods"].fillna("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    log(f"\nwrote {len(merged)} rows x {len(merged.columns)} cols -> {out_path}")

    log("\ncyclization classes in merged output:")
    log(
        merged["cyclization_methods"]
        .replace("", "(unresolved)")
        .value_counts()
        .to_string()
    )

    if "model" in merged.columns:
        log("\nrows per model:")
        log(merged["model"].value_counts().to_string())

    return 0

if __name__ == "__main__":
    sys.exit(main())