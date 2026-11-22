#!/usr/bin/env python3
"""
build_chain_map.py
==================

Generates a lookup table CSV that maps every (pdb, chain, model) to its
reference/model peptide chains, receptor chains, and ligand chains.

This CSV is the source of truth for downstream validation. It is explicitly
two-sided so we do not have to guess how chains were authored in the reference
versus the model output.

Reference chains are emitted as label_asym_id, not author strand. One author
chain can hold several entity instances -- in 10SB author chain D is the
9-residue peptide polymer plus the A1C8P and GOA cross-linkers, each with its
own label chain -- and parsers expose the author mapping only for polymers, so
selecting the author chain downstream silently drops the attached components.
One label chain is always one entity instance.

Reference ligands are found by walking _struct_conn from the peptide polymer:
anything covalently bonded to it, directly or through another ligand, is part
of the peptide entity. Receptor chains and solvent stop the walk. This is what
picks up cross-linkers and caps that no polymer table mentions.

Keyed on:
  (pdb, chain, model, config_variant)

Output columns:
  pdb
  chain
  model
  config_variant
  config_file

  ref_peptide_chains
  model_peptide_chains

  ref_receptor_chains
  model_receptor_chains

  ref_ligand_chains
  model_ligand_chains

  ref_all_chains
  model_all_chains

The script supports AF2, AF3, Boltz2, HighFold3, and Protenix config formats.

Usage:
  python3 validation/build_chain_map.py \
      --manifest peptide_manifest.json \
      --gt-cif-dir cifs_used \
      --config-dirs af3=<DATA_DIR_PATH>/cofold_inputs/AF3/configs \
                    boltz2=<DATA_DIR_PATH>/cofold_inputs/Boltz2/configs \
                    protenix=<DATA_DIR_PATH>/cofold_inputs/Protenix/configs \
                    highfold3=<DATA_DIR_PATH>/cofold_inputs/HighFold3/configs \
      -o validation/chain_map.csv

  OR if using the default data directory layout:
  python3 validation/build_chain_map.py \
      --data-dir <DATA_DIR_PATH> \
      -o validation/chain_map.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.mmcif_reading.cif_polymers import STANDARD_AA3
from modules.pretzel_log import log


SOLVENT = {"HOH", "DOD", "WAT"}


# --------------------------------------------------------------------------- #
# Reference chains, from the deposition
# --------------------------------------------------------------------------- #


def _read_block(gt_cif_dir: Path, pdb: str):
    import gemmi

    cif = gt_cif_dir / f"{pdb.upper()}.cif"
    if not cif.exists():
        return None
    try:
        return gemmi.cif.read(str(cif)).sole_block()
    except Exception:
        return None


def _ref_chains(entry: dict, gt_cif_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """
    (peptide, receptor, ligand) label_asym_ids for this entry's reference.

    Peptide and receptor come from the scheme tables by author strand; ligands
    come from covalent connectivity to the peptide.
    """
    from modules.mmcif_reading.cif_values import read_category

    block = _read_block(gt_cif_dir, entry["pdb"])
    if block is None:
        return [], [], []

    poly = read_category(block, "_pdbx_poly_seq_scheme.")
    nonpoly = read_category(block, "_pdbx_nonpoly_scheme.")
    conn = read_category(block, "_struct_conn.")

    polymer_labels: dict[str, str] = {}
    for r in poly:
        asym, strand = r.get("asym_id"), r.get("pdb_strand_id")
        if asym and strand:
            polymer_labels[asym] = strand

    nonpolymer_comp: dict[str, str] = {}
    for r in nonpoly:
        asym, mon = r.get("asym_id"), r.get("mon_id")
        if asym:
            nonpolymer_comp[asym] = mon or ""

    peptide_strand = entry["chain"]
    target_strands = set(entry.get("target_chains", []))

    peptide = sorted(a for a, s in polymer_labels.items() if s == peptide_strand)
    receptor = sorted(a for a, s in polymer_labels.items() if s in target_strands)

    if not peptide:
        log(f"  WARNING: {entry['pdb']} {peptide_strand}: no polymer chain for the peptide")
        return peptide, receptor, []

    edges: dict[str, set[str]] = defaultdict(set)
    for r in conn:
        if (r.get("conn_type_id") or "").lower() != "covale":
            continue
        a, b = r.get("ptnr1_label_asym_id"), r.get("ptnr2_label_asym_id")
        if a and b and a != b:
            edges[a].add(b)
            edges[b].add(a)

    blocked = set(receptor) | {
        a for a, mon in nonpolymer_comp.items() if mon in SOLVENT
    }

    seen = set(peptide)
    stack = list(peptide)
    ligands: set[str] = set()
    while stack:
        cur = stack.pop()
        for nxt in edges.get(cur, ()):
            if nxt in seen or nxt in blocked:
                continue
            seen.add(nxt)
            if nxt in nonpolymer_comp:
                ligands.add(nxt)
                stack.append(nxt)
            elif nxt in polymer_labels:
                # A second polymer segment of the same peptide.
                peptide.append(nxt)
                stack.append(nxt)

    return sorted(set(peptide)), receptor, sorted(ligands)


def _manifest_peptide_seqs(entry: dict, gt_cif_dir: Path) -> set[str]:
    """Peptide chain sequences from the GT CIF, for classifying config entries."""
    from modules.mmcif_reading.cif_values import comma_list as parse_list, read_category

    block = _read_block(gt_cif_dir, entry["pdb"])
    if block is None:
        return set()

    seqs: set[str] = set()
    for r in read_category(block, "_entity_poly."):
        seq = (r.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").replace(" ", "")
        for ch in parse_list(r.get("pdbx_strand_id")):
            if ch == entry["chain"] and seq:
                seqs.add(seq)
    return seqs


def _manifest_receptor_seqs(entry: dict, gt_cif_dir: Path) -> set[str]:
    """Receptor sequences from the GT CIF, for classifying config entries."""
    from modules.mmcif_reading.cif_values import comma_list as parse_list, read_category

    block = _read_block(gt_cif_dir, entry["pdb"])
    chains = set(entry.get("target_chains", []))
    if block is None or not chains:
        return set()

    seqs: set[str] = set()
    for r in read_category(block, "_entity_poly."):
        seq = (r.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").replace(" ", "")
        for ch in parse_list(r.get("pdbx_strand_id")):
            if ch in chains and seq:
                seqs.add(seq)
    return seqs


def _manifest_peptide_ccds(entry: dict) -> set[str]:
    """Non-standard CCD names that only appear in the peptide."""
    ccds: set[str] = set()
    for key in entry.get("residues", {}):
        ccd = key.split("@")[0].strip()
        if ccd and ccd not in STANDARD_AA3:
            ccds.add(ccd)
    return ccds


# --------------------------------------------------------------------------- #
# Model chains, from the config
# --------------------------------------------------------------------------- #


def _extract_ids(inner: dict) -> list[str]:
    raw = inner.get("id", [])
    if isinstance(raw, list):
        return [str(i) for i in raw]
    if isinstance(raw, str):
        return [raw]
    return []


def _entities(sequences: list[dict]) -> list[tuple[str, list[str], str, str]]:
    """``(kind, ids, sequence, ligand value)`` per config entity, in written order.

    One shape for all formats: AF3 says ``protein``, Protenix says
    ``proteinChain``, and a ligand is ``ligand``/``smallMolecule``/``ion``
    depending on who is asking.
    """
    out: list[tuple[str, list[str], str, str]] = []
    for entry in sequences:
        for key, kind in (("protein", "protein"), ("proteinChain", "protein"),
                          ("ligand", "ligand"), ("smallMolecule", "ligand"),
                          ("ion", "ligand"), ("dna", "nucleic"), ("rna", "nucleic")):
            if key not in entry:
                continue
            inner = entry[key]
            if not isinstance(inner, dict):
                break
            ids = _extract_ids(inner)
            if ids:
                out.append((kind, ids, inner.get("sequence", "") or "",
                            str(inner.get("ligand") or inner.get("ccd") or
                                (inner.get("ccdCodes") or [""])[0])))
            break
    return out


def _classify_from_build(sequences: list[dict], build: dict):
    """Exact classification from the manifest's ``build`` block, or ``None``.

    Every builder writes a peptide's entities in one order -- its polymer
    segments, then the receptors it contacts, then one entity per residue that
    cannot be chained inline -- so the counts in ``build`` say which entity is
    which without inspecting a single sequence.

    Returns ``None`` when the config does not have the shape ``build``
    describes, and the caller falls back to the heuristics.
    """
    n_seg = len(build.get("segments", []))
    n_tgt = len(build.get("targets", []))
    n_lig = len(build.get("ligands", []))
    listed = _entities(sequences)
    proteins = [ids for kind, ids, _s, _v in listed if kind == "protein"]
    ligands = [(ids, value) for kind, ids, _s, value in listed if kind == "ligand"]

    # Protenix's `smiles` encoding: the whole peptide is one inline SMILES
    # ligand and there is no peptide polymer entity at all.
    inline = [ids for ids, value in ligands if value and not value.startswith("CCD_")]
    if inline and len(proteins) == n_tgt:
        return ([c for ids in inline for c in ids],
                [c for ids in proteins for c in ids], [])

    if len(proteins) != n_seg + n_tgt or len(ligands) != n_lig:
        return None
    return ([c for ids in proteins[:n_seg] for c in ids],
            [c for ids in proteins[n_seg:] for c in ids],
            [c for ids, _v in ligands for c in ids])


def _classify_seq_entries(
    sequences: list[dict],
    receptor_seqs: set[str],
    peptide_seqs: set[str],
    peptide_ccds: set[str],
) -> tuple[list[str], list[str], list[str]]:
    peptide: list[str] = []
    receptor: list[str] = []
    ligand: list[str] = []

    for kind, ids, seq_str, lig_value in _entities(sequences):
        if kind == "nucleic":
            continue

        if kind == "ligand":
            is_smiles = (
                len(lig_value) > 20
                and any(c in lig_value for c in ("=", "@", "(", ")"))
                and not lig_value.startswith("CCD_")
            )
            (peptide if is_smiles else ligand).extend(ids)
            continue

        if seq_str in receptor_seqs:
            receptor.extend(ids)
        elif seq_str in peptide_seqs:
            peptide.extend(ids)
        elif len(seq_str) <= 50:
            peptide.extend(ids)
        else:
            receptor.extend(ids)

    return peptide, receptor, ligand


def _model_chains(sequences: list[dict], entry: dict, gt_cif_dir: Path):
    exact = _classify_from_build(sequences, entry.get("build") or {})
    if exact is not None:
        return exact
    return _classify_seq_entries(
        sequences,
        _manifest_receptor_seqs(entry, gt_cif_dir),
        _manifest_peptide_seqs(entry, gt_cif_dir),
        _manifest_peptide_ccds(entry),
    )


# --------------------------------------------------------------------------- #
# Per-format parsers
# --------------------------------------------------------------------------- #


def _parse_af2(config_path: Path, entry: dict, gt_cif_dir: Path) -> dict:
    text = config_path.read_text()

    m = re.search(r"--fasta_paths=(\S+)", text)
    if not m:
        return {}
    fasta_path = Path(m.group(1))
    if not fasta_path.exists():
        fasta_path = config_path.parent / fasta_path.name
    if not fasta_path.exists():
        log(f"  AF2: fasta not found: {fasta_path}")
        return {}

    # AF2 writes chains in FASTA order, so the model chain IDs are A, B, ...
    peptide: list[str] = []
    receptor: list[str] = []
    for i, line in enumerate(h for h in fasta_path.read_text().splitlines() if h.startswith(">")):
        cid = chr(ord("A") + i)
        if "_peptide_" in line:
            peptide.append(cid)
        elif "_receptor_" in line:
            receptor.append(cid)

    ref_pep, ref_rec, ref_lig = _ref_chains(entry, gt_cif_dir)
    return {
        "ref_peptide_chains": ref_pep,
        "model_peptide_chains": peptide,
        "ref_receptor_chains": ref_rec,
        "model_receptor_chains": receptor,
        "ref_ligand_chains": ref_lig,
        "model_ligand_chains": [],
        "config_variant": "",
    }


def _parse_json_config(config_path: Path, entry: dict, gt_cif_dir: Path) -> dict:
    with open(config_path) as fh:
        cfg = json.load(fh)
    if isinstance(cfg, list):
        cfg = cfg[0]

    peptide, receptor, ligand = _model_chains(cfg.get("sequences", []), entry, gt_cif_dir)
    ref_pep, ref_rec, ref_lig = _ref_chains(entry, gt_cif_dir)
    return {
        "ref_peptide_chains": ref_pep,
        "model_peptide_chains": peptide,
        "ref_receptor_chains": ref_rec,
        "model_receptor_chains": receptor,
        "ref_ligand_chains": ref_lig,
        "model_ligand_chains": ligand,
        "config_variant": "",
    }


def _parse_boltz2(config_path: Path, entry: dict, gt_cif_dir: Path) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    normalised: list[dict] = []
    for seq_entry in cfg.get("sequences", []):
        for kind in ("protein", "ligand", "dna", "rna"):
            if kind in seq_entry:
                normalised.append({kind: seq_entry[kind]})
                break

    peptide, receptor, ligand = _model_chains(normalised, entry, gt_cif_dir)
    ref_pep, ref_rec, ref_lig = _ref_chains(entry, gt_cif_dir)
    return {
        "ref_peptide_chains": ref_pep,
        "model_peptide_chains": peptide,
        "ref_receptor_chains": ref_rec,
        "model_receptor_chains": receptor,
        "ref_ligand_chains": ref_lig,
        "model_ligand_chains": ligand,
        "config_variant": "",
    }


def _parse_protenix(config_path: Path, entry: dict, gt_cif_dir: Path) -> dict:
    parsed = _parse_json_config(config_path, entry, gt_cif_dir)
    name = config_path.stem.lower()
    if "smiles" in name:
        parsed["config_variant"] = "smiles"
    elif "seq" in name:
        parsed["config_variant"] = "seq"
    return parsed


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def _find_configs(job_name: str, config_dir: Path, model: str) -> list[Path]:
    if model == "AF2":
        patterns = [f"{job_name}.sh", f"{job_name}_AF2.sh"]
    elif model == "AF3":
        patterns = [f"{job_name}_AF3.json", f"{job_name}.json"]
    elif model == "Boltz2":
        patterns = [f"{job_name}.yaml", f"{job_name}_boltz2.yaml",
                    f"{job_name}_Boltz2.yaml", f"{job_name}_BOLTZ2.yaml"]
    elif model == "Protenix":
        patterns = [f"{job_name}_*Protenix*.json", f"{job_name}_Protenix*.json"]
    elif model == "HighFold3":
        patterns = [f"{job_name}_HighFold3.json"]
    else:
        patterns = [f"{job_name}*"]

    dirs = [config_dir]
    if config_dir.exists():
        dirs += [d for d in config_dir.iterdir() if d.is_dir()]

    result: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        for pattern in patterns:
            for h in sorted(d.glob(pattern)):
                if h not in seen:
                    seen.add(h)
                    result.append(h)
    return result


PARSERS = {
    "AF2": _parse_af2,
    "AF3": _parse_json_config,
    "HighFold3": _parse_json_config,
    "Boltz2": _parse_boltz2,
    "Protenix": _parse_protenix,
}


def build_rows_for_entry(entry: dict, config_dirs: dict[str, Path], gt_cif_dir: Path) -> list[dict]:
    pdb = entry["pdb"].upper()
    chain = entry["chain"]
    job_name = f"{pdb}_{chain}"
    rows: list[dict] = []

    for model, config_dir in config_dirs.items():
        parser = PARSERS.get(model)
        if parser is None:
            continue

        for config_path in _find_configs(job_name, config_dir, model):
            try:
                parsed = parser(config_path, entry, gt_cif_dir)
            except Exception as e:
                log(f"  ERROR parsing {config_path}: {e}")
                continue
            if not parsed:
                continue

            ref_all = (parsed["ref_peptide_chains"] + parsed["ref_receptor_chains"]
                       + parsed["ref_ligand_chains"])
            model_all = (parsed["model_peptide_chains"] + parsed["model_receptor_chains"]
                         + parsed["model_ligand_chains"])

            rows.append({
                "pdb": pdb,
                "chain": chain,
                "model": model,
                "config_variant": parsed.get("config_variant", ""),
                "config_file": str(config_path),
                "ref_peptide_chains": ",".join(parsed["ref_peptide_chains"]),
                "model_peptide_chains": ",".join(parsed["model_peptide_chains"]),
                "ref_receptor_chains": ",".join(parsed["ref_receptor_chains"]),
                "model_receptor_chains": ",".join(parsed["model_receptor_chains"]),
                "ref_ligand_chains": ",".join(parsed["ref_ligand_chains"]),
                "model_ligand_chains": ",".join(parsed["model_ligand_chains"]),
                "ref_all_chains": ",".join(ref_all),
                "model_all_chains": ",".join(model_all),
            })

    return rows


def run(manifest_path: Path, config_dirs: dict[str, Path], gt_cif_dir: Path,
        output_path: Path, only: list[str] | None = None) -> None:
    entries: list[dict] = json.loads(manifest_path.read_text())
    log(f"Loaded {len(entries)} manifest entries")

    if only:
        only_set = {p.upper() for p in only}
        entries = [e for e in entries if e.get("pdb", "").upper() in only_set]
        log(f"Restricted to {len(entries)} entries via --only")

    all_rows: list[dict] = []
    for entry in entries:
        job = f"{entry['pdb'].upper()}_{entry['chain']}"
        rows = build_rows_for_entry(entry, config_dirs, gt_cif_dir)
        if rows:
            for r in rows:
                log(
                    f"  [{job}] {r['model']} {r['config_variant']:6s} "
                    f"ref_peptide={r['ref_peptide_chains']} "
                    f"ref_ligand={r['ref_ligand_chains']} "
                    f"model_peptide={r['model_peptide_chains']} "
                    f"model_ligand={r['model_ligand_chains']}"
                )
        else:
            log(f"  [{job}] no configs found")
        all_rows.extend(rows)

    if not all_rows:
        log("No rows generated -- check --config-dirs paths")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    log(f"\nWrote {len(all_rows)} rows -> {output_path}")


def main(argv=None):
    import os

    ap = argparse.ArgumentParser(
        description="Build a two-sided chain role lookup table from model config files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Central data store using the run_pipeline.sh layout. "
            "Falls back to DATA_DIR, PRETZEL_DATA_DIR, or PRETZEL_EXTERNAL_ROOT."
        ),
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest override (default: <data-dir>/peptide_manifest.json).",
    )
    ap.add_argument(
        "--gt-cif-dir",
        type=Path,
        default=None,
        help="Reference CIF directory override (default: <data-dir>/cifs).",
    )
    ap.add_argument(
        "--config-dirs",
        nargs="+",
        default=None,
        metavar="MODEL=PATH",
        help=(
            "Explicit model config directories. When supplied, only these "
            "models are processed. Otherwise use existing AF3, Boltz2, "
            "HighFold3, and Protenix directories under <data-dir>/cofold_inputs."
        ),
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output CSV (default: <data-dir>/chain_map.csv; without a data "
            "directory, <repo>/validation/chain_map.csv)."
        ),
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        metavar="PDB",
        help="Restrict processing to these PDB IDs.",
    )

    args = ap.parse_args(argv)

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
        default_manifest = root / "peptide_manifest.json"
        default_cifs = root / "cifs"
        default_configs = root / "cofold_inputs"
        default_output = root / "chain_map.csv"
    else:
        # Legacy run_pipeline.sh layout without a central data store.
        processed = repo_root / "modules" / "processed_data"
        default_manifest = processed / "peptide_manifest.json"
        default_cifs = processed / "cifs"
        default_configs = processed / "configs"
        default_output = repo_root / "validation" / "chain_map.csv"

    # Explicit paths are relative to the current working directory.
    # They are not appended to --data-dir.
    args.manifest = (
        args.manifest.expanduser()
        if args.manifest is not None
        else default_manifest
    )
    args.gt_cif_dir = (
        args.gt_cif_dir.expanduser()
        if args.gt_cif_dir is not None
        else default_cifs
    )
    args.output = (
        args.output.expanduser()
        if args.output is not None
        else default_output
    )

    if not args.manifest.is_file():
        ap.error(
            f"Manifest not found: {args.manifest}. "
            "Run characterization first, or supply --manifest."
        )

    if not args.gt_cif_dir.is_dir():
        ap.error(
            f"Reference CIF directory not found: {args.gt_cif_dir}. "
            "Supply --gt-cif-dir or check --data-dir."
        )

    model_aliases = {
        "AF2": "AF2",
        "af2": "AF2",
        "af3": "AF3",
        "AF3": "AF3",
        "AlphaFold3": "AF3",
        "Alphafold3": "AF3",
        "HighFold3": "HighFold3",
        "highfold3": "HighFold3",
        "hf3": "HighFold3",
        "boltz2": "Boltz2",
        "Boltz2": "Boltz2",
        "boltz": "Boltz2",
        "Protenix": "Protenix",
        "protenix": "Protenix",
    }
    config_dirs: dict[str, Path] = {}

    if args.config_dirs is not None:
        for spec in args.config_dirs:
            if "=" not in spec:
                ap.error(
                    f"--config-dirs entries must be MODEL=PATH, got: {spec!r}"
                )

            model_raw, path_str = spec.split("=", 1)
            model = model_aliases.get(model_raw.strip().lower())

            if model is None:
                ap.error(
                    f"Unknown model {model_raw!r}. "
                    "Choose AF2, AF3, Boltz2, HighFold3, or Protenix."
                )
            if not path_str.strip():
                ap.error(f"Empty config directory for {model}.")
            if model in config_dirs:
                ap.error(f"Config directory supplied more than once for {model}.")

            path = Path(path_str).expanduser()
            if not path.is_dir():
                ap.error(f"Config directory for {model} not found: {path}")

            config_dirs[model] = path
    else:
        for model in model_aliases.keys():
            path = default_configs / model
            if path.is_dir():
                config_dirs[model_aliases[model]] = path
            else:
                log(f"{model}: default config directory absent; skipping ({path})")

        if not config_dirs:
            ap.error(
                f"No model config directories found under {default_configs}. "
                "Run config generation first, or supply --config-dirs MODEL=PATH."
            )

    log(f"manifest: {args.manifest}")
    log(f"reference CIFs: {args.gt_cif_dir}")
    for model, path in config_dirs.items():
        log(f"configs [{model}]: {path}")
    log(f"output: {args.output}")

    run(
        args.manifest,
        config_dirs,
        args.gt_cif_dir,
        args.output,
        only=args.only,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())