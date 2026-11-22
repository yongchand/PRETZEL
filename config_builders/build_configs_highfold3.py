#!/usr/bin/env python3
"""
build_configs_highfold3.py
==========================

HighFold3 JSON configs + run scripts, from the ``peptide_manifest.json`` that
``characterize_peptides.py`` produces.

Mirrors build_configs_af3.py exactly in layout/bond logic. HF3-specific differences:

  1. ALL non-nucleic entries pass (including protein-protein bonds).
  2. ``userCCD`` is an embedded string (required CCD blocks extracted from the
     CCD mmCIF) rather than a path.
  3. Peptide segments get an explicit empty MSA (unpairedMsa="", pairedMsa="",
     templates=[]) so HF3 runs no search for them.
  4. Receptor chains are written bare (no MSA fields) so add_af3_msa_templates.py
     can fill them from the store in a second pass -- identical to how AF3 configs
     are built and then filled.
  5. A ``.sh`` run script is written per job with --flash_attention_implementation
     and --head_to_tail derived from the manifest.
  6. **No --disulfide_chain_res, deliberately.** HighFold3 accepted intra-chain
     disulfides through that flag and mis-indexes it when a non-canonical amino acid
     sits between the two cysteines: the token index and the atom index stop agreeing.
     Decision of 2026-09-08 is to stop declaring disulfides to HighFold3 entirely, so it
     receives none of them in either the JSON or the command line, and the audit's
     existing assumption -- that HighFold3 cannot express these bonds -- becomes correct
     rather than accidentally correct. See modules/docs/edge_cases.md section 5.
     Head-to-tail closure is unaffected and still passed, because that flag indexes
     termini rather than interior positions.

Usage
-----
    # Step 1: build configs
    python3 config_builders/build_configs_highfold3.py peptide_manifest.json \\
        --configs-dir hf3_configs \\
        --results-dir hf3_results \\
        --db-dir /path/to/af3_public_databases \\
        --model-dir /path/to/af3_parameters \\
        --user-ccd common/components_af3.cif \\
        --highfold3-dir /path/to/HighFold3

    # Step 2: fill MSA/templates (same store as AF3)
    python3 modules/msa_templates/add_af3_msa_templates.py \\
        --configs  hf3_configs \\
        --msa      /mnt/datastore/peptide_db/af3_msa \\
        --manifest peptide_manifest.json \\
        --out      hf3_configs_with_msa

    # Debug
    python3 config_builders/build_configs_highfold3.py peptide_manifest.json \\
        --configs-dir hf3_configs --results-dir hf3_results --only 8EHZ 10SB
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_shared.manifest_layout import (
    bonds_to_declare,
    buildable_chains,
    cyclisation_switch_bond,
    seat_entities,
)
from modules.msa_templates.add_af3_msa_templates import attach as attach_af3_msa, scan_store
from modules.pretzel_shared.build_utils import BuildTally, each_buildable_chain, write_config
from modules.pretzel_shared.data_dir import data_path
from modules.pretzel_log import log

# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

MODEL_HF3 = "HighFold3"

_NUCLEIC_REQUIREMENTS: frozenset[str] = frozenset({
    "protein-nucleic",
    "nucleic-nucleic",
    "nucleic-ligand",
})

_DISULFIDE_SUBTYPES: frozenset[str] = frozenset({
    "disulfide",
    "head-to-tail disulfide",
})

_CHAIN_POOL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --------------------------------------------------------------------------- #
# Filter                                                                      #
# --------------------------------------------------------------------------- #

def _hf3_eligible(entry: dict) -> tuple[bool, str]:
    """All non-nucleic entries pass; protein-protein bonds are routed to CLI flags."""
    requirements = set(entry.get("bond_requirements", {}).keys())
    bad_nucleic = requirements & _NUCLEIC_REQUIREMENTS
    if bad_nucleic:
        return False, f"nucleic bond requirement(s) unsupported: {', '.join(sorted(bad_nucleic))}"
    return True, ""


# --------------------------------------------------------------------------- #
# userCCD string extraction                                                   #
# --------------------------------------------------------------------------- #

def _extract_ccd_string(ccd_path: Path, needed: set[str]) -> str:
    """Extract required data_ blocks from the CIF as an embedded string."""
    if not needed:
        return ""
    blocks: list[str] = []
    current_lines: list[str] = []
    in_wanted = False
    with open(ccd_path) as fh:
        for line in fh:
            if line.startswith("data_"):
                if in_wanted and current_lines:
                    blocks.append("".join(current_lines))
                block_name = line.strip()[5:]
                in_wanted = block_name in needed
                current_lines = [line] if in_wanted else []
            elif in_wanted:
                current_lines.append(line)
    if in_wanted and current_lines:
        blocks.append("".join(current_lines))
    return "\n".join(blocks)


# --------------------------------------------------------------------------- #
# HF3 CLI flag derivation                                                     #
# --------------------------------------------------------------------------- #

def _derive_hf3_flags(entry: dict, result, layout, where: dict,
                      seg_ids: list[str]) -> bool:
    """Derive ``--head_to_tail`` from the manifest build block.

    Was ``(head_to_tail, disulfide_chain_res)``. The second half is gone: HighFold3
    mis-indexes ``--disulfide_chain_res`` when a non-canonical amino acid sits between the
    two cysteines, and the decision of 2026-09-08 is to stop declaring intra-chain
    disulfides to it at all. This set has 107 of them across 65 peptide chains, so the flag
    was doing real work and doing it wrongly.

    Head-to-tail stays, because that flag indexes the chain's termini rather than two
    interior positions and the mis-indexing does not reach it.

    It is derived from the layout rather than read off ``entry["head_to_tail"]``, and the
    difference is not cosmetic. ``--head_to_tail=1`` closes **one declared polymer chain**
    from its own first residue to its own last, so it is the right way to express a closure
    only when the bond has that shape. A macrocycle whose terminal residue is CCD-typed
    ``non-polymer`` gets its own ligand entity; the closure is then a ligand-ligand bond,
    which this builder correctly writes into ``bondedAtomPairs`` -- and the flag on top of
    it would ask HighFold3 for a *second*, invented bond between the segment's own ends.
    9EMZ-E, 9QBS-C, 9QBT-B and 9QDU-B are that shape. Boltz-2's ``cyclic: true`` is the same
    switch and uses the same predicate, so the two models cannot drift apart on it.
    """
    return cyclisation_switch_bond(result, layout, where, seg_ids) is not None


# --------------------------------------------------------------------------- #
# Config builder                                                              #
# --------------------------------------------------------------------------- #

def build_hf3_config(
    chain,
    entry: dict,
    user_ccd_path: Path | None,
    model_seed: int = 1,
) -> tuple[dict, dict, bool, list[list[int]]]:
    """One HF3 config from the characterization's own layout.

    Returns (config, stats, head_to_tail).

    Peptide segments get an explicit empty MSA so HF3 skips the search for them.
    Receptor chains are left bare (no MSA fields) so add_af3_msa_templates.py
    can fill them in a second pass -- identical to how build_configs_af3.py works.
    """
    layout, result = chain.layout, chain.result
    pool = list(_CHAIN_POOL)
    need = len(layout.segments) + len(chain.targets.chains) + len(layout.ligands)
    if need > len(pool):
        raise ValueError(f"{chain.name}: {need} entities exceed the {len(pool)}-id pool")

    seg_ids = [pool.pop(0) for _ in layout.segments]
    target_ids = [pool.pop(0) for _ in chain.targets.chains]
    lig_ids = [pool.pop(0) for _ in layout.ligands]
    where = seat_entities(result, layout, seg_ids, lig_ids)

    sequences: list[dict] = []

    # Peptide segments — explicit empty MSA; HF3 runs no search
    for seg, cid in zip(layout.segments, seg_ids):
        entity: dict = {
            "id": cid,
            "sequence": seg.sequence,
            "unpairedMsa": "",
            "pairedMsa": "",
            "templates": [],
        }
        if seg.modifications:
            entity["modifications"] = [{"ptmType": ccd, "ptmPosition": pos}
                                        for pos, ccd in seg.modifications]
        sequences.append({"protein": entity})

    # Receptor chains — bare, no MSA fields; add_af3_msa_templates.py fills these
    for cid, seq in zip(target_ids, chain.targets.seqs):
        sequences.append({"protein": {"id": cid, "sequence": seq}})

    # Ligand entities
    for lig, cid in zip(layout.ligands, lig_ids):
        sequences.append({"ligand": {"id": cid, "ccdCodes": [lig.comp_id]}})

    # bondedAtomPairs — skip polymer-polymer (routed to CLI flags)
    polymer = set(seg_ids)
    pairs, n_pp_skipped = [], 0
    for b in bonds_to_declare(result, layout, where):
        c1, p1 = where[b.res1]
        c2, p2 = where[b.res2]
        if c1 in polymer and c2 in polymer:
            n_pp_skipped += 1
            continue
        pairs.append([[c1, p1, b.atom1], [c2, p2, b.atom2]])

    config: dict = {
        "name": chain.name,
        "dialect": "alphafold3",
        "version": 1,
        "modelSeeds": [model_seed],
        "sequences": sequences,
    }

    # Embed userCCD string
    if user_ccd_path is not None:
        needed: set[str] = set()
        for seg in layout.segments:
            for _pos, ccd in seg.modifications:
                needed.add(ccd)
        for lig in layout.ligands:
            needed.add(lig.comp_id)
        ccd_str = _extract_ccd_string(user_ccd_path, needed)
        if ccd_str:
            config["userCCD"] = ccd_str

    if pairs:
        config["bondedAtomPairs"] = pairs

    head_to_tail = _derive_hf3_flags(entry, result, layout, where, seg_ids)

    stats = {
        "n_segments": len(layout.segments),
        "n_ligand_entities": len(layout.ligands),
        "bonded_atom_pairs": len(pairs),
        "polymer_polymer_bonds_undeclared": n_pp_skipped,
        "peptide_entity_ids": ",".join(seg_ids),
        "ligand_entity_ids": ",".join(lig_ids),
    }
    return config, stats, head_to_tail


# --------------------------------------------------------------------------- #
# Shell script writer                                                         #
# --------------------------------------------------------------------------- #

def _write_run_script(
    script_path: Path,
    json_path: Path,
    output_dir: Path,
    highfold3_dir: str,
    head_to_tail: bool,
    db_dir: str = "${DB_DIR}",
    model_dir: str = "${MODEL_DIR}",
) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated by build_configs_highfold3.py",
        "set -euo pipefail",
        "",
        f"python3 {highfold3_dir}/run_alphafold.py \\",
        f"    --json_path={json_path} \\",
        f"    --output_dir={output_dir} \\",
        f"    --model_dir={model_dir} \\",
        f"    --db_dir={db_dir} \\",
        f"    --head_to_tail={1 if head_to_tail else 0} \\",
    ]
    lines[-1] = lines[-1].rstrip(" \\")
    lines.append("")

    script_path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #

def build_all(
    manifest_path: Path,
    configs_dir: Path,
    results_dir: Path,
    highfold3_dir: str,
    *,
    user_ccd: Path | None = None,
    model_seed: int = 1,
    only: list[str] | None = None,
    db_dir: str = "${DB_DIR}",
    model_dir: str = "${MODEL_DIR}",
    msa: Path | None = None,
) -> int:
    """Write one HF3 config + shell script per buildable peptide chain.

    ``msa`` is optional and off by default. A bare config is a complete, checkable input --
    HighFold3 inherits AF3's genetic search and both config checks answer in full without
    an alignment -- so filling one stays a modelling choice. HighFold3 takes AF3's input
    format, so the filling is literally AF3's: the same function
    ``modules/msa_templates/add_af3_msa_templates.py`` runs, which is what keeps the two models'
    alignments identical for a receptor they share.
    """
    configs_dir.mkdir(parents=True, exist_ok=True)
    # `results_dir` is deliberately NOT created. It is a path on whatever machine runs
    # HighFold3, written into each job's `--output_dir=`, and the usual value is a server
    # mount this machine does not have -- creating it raised
    # `OSError: Read-only file system: '/mnt'` and took the whole build with it. A builder
    # owns the directory it writes files into and nothing else.

    elsewhere = scan_store(msa) if msa is not None else {}
    msa_written_as = str(msa).rstrip("/") if msa is not None else ""
    msa_filled = msa_gaps = 0

    records: list[dict] = []
    written, skipped, lost_bonds = 0, 0, 0

    for entry, chain in buildable_chains(manifest_path, only=only):
        name = chain.name
        ok, reason = _hf3_eligible(entry)
        if not ok:
            log(f"[{name}] skipped ({reason})")
            skipped += 1
            continue

        try:
            config, stats, head_to_tail = build_hf3_config(
                chain, entry, user_ccd, model_seed
            )
        except Exception as exc:  # noqa: BLE001
            log(f"[{name}] ERROR: config build failed: {exc}; skipping.")
            continue

        if msa is not None:
            missing = attach_af3_msa(config, entry["pdb"].upper(), msa, msa_written_as,
                                     elsewhere, len(chain.layout.segments))
            if missing:
                msa_gaps += 1
                log(f"[{name}] no saved MSA for {', '.join(missing)}; HighFold3 will search")
            else:
                msa_filled += 1

        config_path = configs_dir / f"{name}_{MODEL_HF3}.json"
        write_config(config, config_path)

        script_path = configs_dir / f"{name}_{MODEL_HF3}.sh"
        job_output_dir = results_dir / name
        _write_run_script(
            script_path,
            config_path.resolve(),
            job_output_dir.resolve(),
            highfold3_dir,
            head_to_tail,
            db_dir=db_dir,
            model_dir=model_dir,
        )

        lost = stats["polymer_polymer_bonds_undeclared"]
        lost_bonds += lost
        ht_note = ", head_to_tail=True" if head_to_tail else ""
        ss_note = ""
        log(f"[{name}] -> {config_path.name}  "
            f"(category={entry.get('category', '?')}, "
            f"segments={stats['n_segments']}, "
            f"ligands={stats['n_ligand_entities']}, "
            f"bonds={stats['bonded_atom_pairs']}"
            + (f", {lost} pp-bond(s) via CLI" if lost else "")
            + ht_note + ss_note + ")")
        written += 1

        records.append({
            "model":                           MODEL_HF3,
            "PDB":                             entry["pdb"],
            "peptide_chain_id":                entry["chain"],
            "peptide_length":                  sum(len(sg.sequence) for sg in chain.layout.segments),
            "category":                        entry.get("category", ""),
            "target_chains":                   ", ".join(chain.targets.chains),
            "n_segments":                      stats["n_segments"],
            "n_ligand_entities":               stats["n_ligand_entities"],
            "bonded_atom_pairs":               stats["bonded_atom_pairs"],
            "polymer_polymer_bonds_undeclared": lost,
            "head_to_tail":                    head_to_tail,
            # Always empty. Kept as a column so a joined table across models has the
            # same shape, and so that "HighFold3 was given no disulfide" is visible in the
            # job record rather than inferred from the column's absence.
            "disulfide_chain_res":             "",
            "config":                          str(config_path),
            "script":                          str(script_path),
        })

    log(f"{skipped} manifest row(s) skipped")
    if msa is not None:
        log(f"MSAs from {msa}: {msa_filled} config(s) have every receptor filled and "
            f"HighFold3 will search for nothing; {msa_gaps} still have a chain the store "
            f"does not cover")
    if lost_bonds:
        log(f"!! {lost_bonds} polymer-polymer bond(s) routed to CLI flags across {written} config(s)")
    if records:
        out_csv = configs_dir / "cofold_jobs_highfold3.csv"
        with open(out_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        log(f"Wrote {len(records)} job record(s) -> {out_csv}")

    return written


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Build HighFold3 JSON configs and run scripts for cyclic peptides. "
            "Reads layout, bonds and sequences from the manifest's build block. "
            "Head-to-tail closure is passed via --head_to_tail; intra-chain disulfides "
            "are not declared at all (see the module docstring). "
            "Peptide chains get an explicit empty MSA; receptor chains are left bare "
            "for add_af3_msa_templates.py to fill in a second pass."
        )
    )
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptide_manifest.json, "
                         "cofold_inputs/, cofold_outputs/, processed_data/, etc")
    ap.add_argument("--manifest", type=Path,
                    help="peptide_manifest.json produced by characterize_peptides.py")
    ap.add_argument("--cif-dir", type=Path, default=None,
                    help="(unused; kept for backward compatibility)")
    ap.add_argument("--configs-dir", type=Path, default=None,
                    help="Output directory for .json configs and .sh scripts "
                         "(default: data_dir/cofold_inputs/HighFold3)")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="Directory where HF3 inference output will be written "
                         "(default: data_dir/cofold_outputs/HighFold3)")
    ap.add_argument("--user-ccd", type=Path, default=None,
                    help="CCD mmCIF; required blocks are extracted and embedded as userCCD string")
    ap.add_argument("--highfold3-dir", default="${HIGHFOLD3_DIR}",
                    help="HighFold3 repo root. Left as the shell variable "
                         "${HIGHFOLD3_DIR} by default rather than resolved to a local "
                         "path: these scripts are written on one machine and run on "
                         "another, and a baked-in path from the machine that generated "
                         "them fails on the machine that runs them. --model_dir and "
                         "--db_dir already work this way. Pass an absolute path to "
                         "hard-code it instead.")
    ap.add_argument("--model-seed", type=int, default=1,
                    help="Random seed (default: 1)")
    ap.add_argument("--db-dir", type=str, default="${DB_DIR}",
                    help="Database directory for shell scripts (default: ${DB_DIR})")
    ap.add_argument("--model-dir", type=str, default="${MODEL_DIR}",
                    help="Model weights directory for shell scripts (default: ${MODEL_DIR})")
    ap.add_argument("--msa", type=Path, default=None,
                    help="OPTIONAL. The af3_msa store from "
                         "modules/msa_templates/extract_A3M_from_json.py -- HighFold3 takes AF3's "
                         "input format, so it is the same store. Without it the configs "
                         "name no alignment and HighFold3 runs its own search, which is a "
                         "valid input and what both config checks are run against. The "
                         "path is written into the configs verbatim")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB",
                    help="Process only these PDB IDs (useful for debugging)")

    args = ap.parse_args(argv)
    if args.configs_dir is None:
        args.configs_dir = data_path("cofold_inputs/HighFold3", data_dir=args.data_dir,
                                     legacy=Path("./hf3_configs"))
    if args.results_dir is None:
        args.results_dir = data_path("cofold_outputs/HighFold3", data_dir=args.data_dir,
                                     legacy=Path("./hf3_results"))
    if args.manifest is None:
        args.manifest = data_path("peptide_manifest.json", data_dir=args.data_dir,
                                  legacy=Path("./peptide_manifest.json"))

    if not args.manifest.exists():
        ap.error(f"manifest not found: {args.manifest}")

    total = build_all(
        args.manifest,
        args.configs_dir,
        args.results_dir,
        args.highfold3_dir,
        user_ccd=args.user_ccd,
        model_seed=args.model_seed,
        only=args.only,
        db_dir=args.db_dir,
        model_dir=args.model_dir,
        msa=args.msa,
    )
    log("-" * 60)
    log(f"Done. Wrote {total} job(s).")
    log(f"  Configs + scripts : {args.configs_dir.resolve()}")
    log(f"  Results (runtime) : {args.results_dir.resolve()}")
    if args.msa is None:
        log(f"  Configs are bare. To fill alignments afterwards instead of with --msa: "
            f"modules/msa_templates/add_af3_msa_templates.py --configs "
            f"{args.configs_dir.resolve()} --msa <store> --manifest {args.manifest} "
            f"--out <filled_dir>")


if __name__ == "__main__":
    sys.exit(main())