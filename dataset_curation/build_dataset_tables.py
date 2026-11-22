#!/usr/bin/env python3
"""
Generate intermediate data for notebooks/pretzel_ground_truth.ipynb.

Examples:
    python3 build_dataset_tables.py --data-dir <DATA_DIR_PATH>

    # Before predictions are available:
    python3 build_dataset_tables.py --data-dir <DATA_DIR_PATH> \
        --skip-bond-geometry

    # Preview without running anything or creating files:
    python3 build_dataset_tables.py --data-dir <DATA_DIR_PATH> \
        --dry-run

All generated files are staged under <DATA_DIR_PATH>/processed_data/.runs/.
After every requested stage succeeds, the output directories are published
under <DATA_DIR_PATH>/processed_data/. Previous versions are preserved in the
run directory rather than mixed with the new results.

This script does not execute the notebook or generate its final merged SSoT
tables. It does not run RCSB benchmark curation or co-folding predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


REPO = Path(__file__).resolve().parent
MODELS = ("AF3", "Boltz2", "HighFold3", "Protenix")


def absolute(value) -> Path:
    return Path(value).expanduser().resolve()


def fingerprint_files(prefix: Path) -> list[Path]:
    return [
        Path(f"{prefix}.npz"),
        Path(f"{prefix}.index.tsv.gz"),
    ]


def model_paths(specs, base: Path, selected, parser) -> dict[str, Path]:
    paths = {model: base / model for model in selected}
    aliases = {model.lower(): model for model in MODELS}
    aliases.update(hf3="HighFold3", boltz="Boltz2")

    supplied = set()
    for spec in specs or []:
        raw, separator, value = spec.partition("=")
        model = aliases.get(raw.strip().lower())

        if not separator or not value.strip() or model is None:
            parser.error(f"Expected MODEL=PATH, got {spec!r}")
        if model not in selected:
            parser.error(f"{model} is not selected in --models")
        if model in supplied:
            parser.error(f"Duplicate path override for {model}")

        supplied.add(model)
        paths[model] = absolute(value)

    return paths


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--cif-dir", type=Path)
    parser.add_argument(
        "--components",
        type=Path,
        help="CCD used for this dataset; default: COMPONENTS or repo/components.cif.",
    )
    parser.add_argument(
        "--reference-fp",
        type=Path,
        help=(
            "Existing RCSB fingerprint prefix, without .npz; default: "
            "<data-dir>/processed_data/fingerprints/rcsb_fp."
        ),
    )
    parser.add_argument(
        "--reference-smiles",
        type=Path,
        help=(
            "Instead of existing reference fingerprints, build them from "
            "rcsb_extract_smiles.py output (TSV or directory)."
        ),
    )
    parser.add_argument(
        "--entry-split",
        type=Path,
        help=(
            "Pre/post-cutoff entry metadata; default: "
            "<data-dir>/processed_data/fingerprints/entry_split.tsv."
        ),
    )
    parser.add_argument("--foldseek", default="foldseek")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--background", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--config-dirs", nargs="+", metavar="MODEL=PATH")
    parser.add_argument("--prediction-dirs", nargs="+", metavar="MODEL=PATH")
    parser.add_argument("--skip-bond-geometry", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    root = (
        args.data_dir
        or os.environ.get("DATA_DIR")
        or os.environ.get("PRETZEL_DATA_DIR")
        or os.environ.get("PRETZEL_EXTERNAL_ROOT")
    )
    if not root:
        parser.error("Supply --data-dir or export DATA_DIR.")

    if args.workers < 1 or args.background < 1:
        parser.error("--workers and --background must be positive.")

    if args.reference_fp and args.reference_smiles:
        parser.error("Choose --reference-fp or --reference-smiles, not both.")

    args.data_dir = absolute(root)
    processed = args.data_dir / "processed_data"
    args.manifest = absolute(args.manifest or args.data_dir / "peptide_manifest.json")
    args.annotations = absolute(args.annotations or args.data_dir / "peptides_list.csv")
    args.cif_dir = absolute(args.cif_dir or args.data_dir / "cifs")
    args.components = absolute(
        args.components
        or os.environ.get("COMPONENTS")
        or REPO / "components.cif"
    )
    args.reference_fp = absolute(
        args.reference_fp or processed / "fingerprints" / "rcsb_fp"
    )
    args.entry_split = absolute(
        args.entry_split or processed / "fingerprints" / "entry_split.tsv"
    )
    if args.reference_smiles:
        args.reference_smiles = absolute(args.reference_smiles)

    args.models = list(dict.fromkeys(args.models))
    args.configs = model_paths(
        args.config_dirs, args.data_dir / "cofold_inputs", args.models, parser
    )
    args.predictions = model_paths(
        args.prediction_dirs, args.data_dir / "cofold_outputs", args.models, parser
    )

    # Resolve an executable path before subprocesses change working directory.
    binary = shutil.which(os.path.expanduser(args.foldseek))
    if binary:
        args.foldseek = str(absolute(binary))
    elif not args.dry_run:
        parser.error(f"Foldseek executable not found: {args.foldseek}")

    return args


def require_file(path: Path):
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Required input missing or empty: {path}")


def require_dir(path: Path):
    if not path.is_dir():
        raise RuntimeError(f"Required directory missing: {path}")


def main() -> int:
    args = parse_args()
    processed = args.data_dir / "processed_data"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    work = processed / ".runs" / run_id
    staging = work / "generated"
    logs = work / "logs"

    fp = staging / "fingerprints"
    pocket = staging / "pocket"
    profile = staging / "peptide_profile"
    novelty = staging / "novelty"
    cyclization = staging / "cyclization_classes.csv"
    reference = fp / "rcsb_fp" if args.reference_smiles else args.reference_fp

    env = os.environ.copy()
    env.update(
        DATA_DIR=str(args.data_dir),
        PRETZEL_DATA_DIR=str(args.data_dir),
        PRETZEL_EXTERNAL_ROOT=str(args.data_dir),
        PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(work / "matplotlib"),
        TMPDIR=str(work / "tmp"),
    )
    env.setdefault(
        "PRETZEL_DECISIONS",
        str(args.data_dir / "cofold_inputs" / "edge_case_decisions.yaml"),
    )

    completed = []

    def command(script, *arguments):
        return [sys.executable, str(REPO / script), *map(str, arguments)]

    def stage(name, cmd, outputs):
        print(f"\n[{name}]\n  {shlex.join(cmd)}", flush=True)
        for output in outputs:
            print(f"  -> {output}")

        if args.dry_run:
            return

        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)

        log_path = logs / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write(shlex.join(cmd) + "\n\n")
            handle.flush()
            subprocess.run(
                cmd,
                cwd=REPO,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )

        for output in outputs:
            require_file(output)

        completed.append({
            "stage": name,
            "command": cmd,
            "outputs": [str(p) for p in outputs],
            "log": str(log_path),
        })
        (work / "completed.json").write_text(json.dumps(completed, indent=2))
        print(f"  complete; log: {log_path}", flush=True)

    if not args.dry_run:
        for path in (
            args.manifest, args.annotations, args.components, args.entry_split
        ):
            require_file(path)
        require_dir(args.cif_dir)

        if args.reference_smiles:
            if not args.reference_smiles.exists():
                raise RuntimeError(f"Missing SMILES source: {args.reference_smiles}")
        else:
            for path in fingerprint_files(reference):
                require_file(path)

        if not args.skip_bond_geometry:
            for model in args.models:
                require_dir(args.configs[model])
                require_dir(args.predictions[model])

        for directory in (logs, fp, pocket, profile, novelty, work / "tmp"):
            directory.mkdir(parents=True, exist_ok=True)

    # Use the existing cyclization implementation directly, in an isolated process.
    # No RMSD table is needed for this stage.
    cyclization_code = """
import json
import sys
from pathlib import Path
from modules.pretzel_shared.cyclization import (
    load_annotations, load_policy, rows_from_manifest, write_rows,
)
manifest, annotations, output = map(Path, sys.argv[1:])
entries = json.loads(manifest.read_text())
if not isinstance(entries, list) or not entries:
    raise SystemExit("Expected a nonempty manifest list")
rows = rows_from_manifest(
    entries,
    policy=load_policy(),
    annotations=load_annotations(annotations),
)
if not rows:
    raise SystemExit("No cyclization rows generated")
output.parent.mkdir(parents=True, exist_ok=True)
write_rows(rows, output)
"""
    stage(
        "cyclization",
        [sys.executable, "-c", cyclization_code,
         str(args.manifest), str(args.annotations), str(cyclization)],
        [cyclization],
    )

    stage(
        "peptide_profile",
        command(
            "analysis/dataset_profile.py",
            "--manifest", args.manifest,
            "--annotations", args.annotations,
            "--out", profile,
            "--fig-dir", profile / "figures",
        ),
        [profile / "dataset_profile.tsv", profile / "summary.json"],
    )

    if args.reference_smiles:
        stage(
            "reference_fingerprints",
            command(
                "analysis/novelty/build_fingerprints.py",
                "--smiles-tsv", args.reference_smiles,
                "--out", reference,
                "--procs", args.workers,
            ),
            fingerprint_files(reference),
        )

    stage(
        "benchmark_fingerprints",
        command(
            "analysis/novelty/build_fingerprints.py",
            "--manifest", args.manifest,
            "--out", fp / "bench_fp",
            "--procs", args.workers,
        ),
        fingerprint_files(fp / "bench_fp"),
    )

    # One invocation produces both benchmark novelty and the null distribution.
    # Match the notebook's executable settings, not older explanatory comments.
    stage(
        "novelty",
        command(
            "analysis/novelty/novelty_search.py",
            "--query", fp / "bench_fp",
            "--reference", reference,
            "--entry-split", args.entry_split,
            "--annotations", cyclization,
            "--split-column", "cyclization_method_collapsed",
            "--background", args.background,
            "--background-pools", "post_cutoff_any",
            "--null-membership", "any_post",
            "--background-size-match", "distribution",
            "--background-seed", args.seed,
            "--hist-style", "ecdf",
            "--max-residues", 0, 100,
            "--topk", 5,
            "--procs", args.workers,
            "--out", novelty,
        ),
        [
            novelty / "novelty_all.tsv",
            novelty / "background_post_cutoff_any_all.tsv",
            novelty / "summary.json",
        ],
    )

    stage(
        "extract_pockets",
        command(
            "analysis/pockets/extract_pockets.py",
            "--manifest", args.manifest,
            "--annotations", args.annotations,
            "--select", "representatives",
            "--cif-dir", args.cif_dir,
            "--ccd", args.components,
            "--no-sdf",
            "--out", pocket,
        ),
        [pocket / "pockets.tsv", pocket / "pockets.json"],
    )

    # Fresh staging means no old receptor files or API cache can contaminate
    # a dataset updated by refetching. This stage requires network access.
    stage(
        "pocket_classes",
        command(
            "analysis/pockets/fetch_pocket_classes.py",
            "--pockets", pocket,
            "--out", pocket,
        ),
        [pocket / "pocket_classes.tsv", pocket / "pocket_classes_raw.json"],
    )

    stage(
        "pocket_chemistry",
        command(
            "analysis/pockets/pocket_chemistry.py",
            "--pockets", pocket,
            "--cif-dir", args.cif_dir,
            "--out", pocket,
        ),
        [pocket / "pocket_chemistry.tsv"],
    )

    # Only the pocket_qcov matrix is needed for this notebook.
    # No peptide SDF / SuCOS or multimer/interface Foldseek methods are required.
    stage(
        "pocket_similarity",
        command(
            "analysis/pockets/similarity.py",
            "--pockets", pocket,
            "--out", pocket,
            "--method", "runsnposes",
            "--foldseek", args.foldseek,
            "--threads", args.workers,
            "--search-preset", "recall",
            "--symmetrise", "max",
        ),
        [pocket / "sim_runsnposes.npz"],
    )

    stage(
        "pocket_embedding",
        command(
            "modules/figures/plot_pocket_tsne.py",
            "--pockets", pocket,
            "--out", pocket,
            "--seed", args.seed,
        ),
        [pocket / "fig1_pocket_residue_coverage_embedding.tsv"],
    )

    if not args.skip_bond_geometry:
        for model in args.models:
            output = staging / "bond_geometry" / model
            stage(
                f"bond_geometry_{model}",
                command(
                    "analysis/bond_geometry.py",
                    "--model", model,
                    "--manifest", args.manifest,
                    "--cifs", args.cif_dir,
                    "--components", args.components,
                    "--configs", args.configs[model],
                    "--predictions", args.predictions[model],
                    "--outdir", output,
                ),
                [output / "bond_geometry.tsv"],
            )

    if args.dry_run:
        print("\nDry run only: nothing executed or written.")
        return 0

    # Publish fresh directories, retaining previous versions as backups.
    # This is not a single atomic transaction across all directories.
    backups = work / "previous"
    backups.mkdir()

    def publish(source: Path, destination: Path):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            backup = backups / destination.relative_to(processed)
            backup.parent.mkdir(parents=True, exist_ok=True)
            destination.rename(backup)
        source.rename(destination)

    for name in ("peptide_profile", "novelty", "pocket"):
        publish(staging / name, processed / name)
    publish(cyclization, processed / "cyclization_classes.csv")

    # Publish only generated fingerprint files, preserving external reference
    # fingerprints and entry_split.tsv already present in this directory.
    for source in sorted(fp.iterdir()):
        publish(source, processed / "fingerprints" / source.name)

    if not args.skip_bond_geometry:
        # Replace the complete model-output tree so unselected models from an
        # older run are not silently picked up by notebook model discovery.
        publish(staging / "bond_geometry", processed / "bond_geometry")

    summary = {
        "data_dir": str(args.data_dir),
        "manifest": str(args.manifest),
        "annotations": str(args.annotations),
        "models_generated": [] if args.skip_bond_geometry else args.models,
        "bond_geometry_skipped": args.skip_bond_geometry,
        "run_directory": str(work),
        "completed_stages": [item["stage"] for item in completed],
    }
    (processed / "ground_truth_generation.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print(f"\nGenerated data: {processed}")
    print(f"Logs and previous outputs: {work}")
    if args.skip_bond_geometry:
        print(
            "PARTIAL: bond geometry was not regenerated. Existing bond tables "
            "were left untouched and may be stale. The full notebook still "
            "requires compatible bond-geometry tables."
        )
    else:
        print(
            "Requested tables generated. Review stage logs for per-entry "
            "warnings and missing predictions before using the results."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(
            f"\nERROR: analysis stage exited with status {exc.returncode}. "
            "See processed_data/.runs/<run>/logs/. "
            "Staged outputs were retained; publication did not begin.",
            file=sys.stderr,
        )
        raise SystemExit(exc.returncode or 1)
    except (OSError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)