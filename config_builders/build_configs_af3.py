#!/usr/bin/env python3
"""
build_configs_af3.py
====================

AlphaFold3 JSON configs, from the ``peptide_manifest.json`` that
``characterize_peptides.py`` produces.

Division of labour
------------------
All peptide characterization -- bond inventory, category, receptor chains --
is already serialised in ``peptide_manifest.json``.  This script reads that
file directly, applies the AF3-specific filter, then for each passing entry
opens the corresponding mmCIF (from ``--cif-dir``) to pull the one-letter
sequences for the peptide and receptor chains.  It then writes:

  * One ``.json`` config per job under ``<output-dir>/configs/``, in the
    AlphaFold3 input format.
  * A summary CSV under ``<output-dir>/cofold_jobs_af3.csv``.

What AF3 can and cannot express
--------------------------------
From the official docs (https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md):

  SUPPORTED
  * Protein chains with standard one-letter sequences.
  * Non-canonical / modified residues via the ``modifications`` list on a protein
    entity -- each modification is a CCD code + 1-based position.  The residue
    stays inline in the polymer chain; no split or ligand entity is needed.
  * Ligand entities specified by CCD code (``ccdCodes``), covering any residue
    that cannot be declared inline (non-polymer, peptide-like, etc.).
  * Covalent bonds between a polymer residue and a ligand, or between two
    ligand residues, via ``bondedAtomPairs``.  This covers: caps bonded to
    the chain termini, scaffold fragments, staple linkers, multi-CCD ligands.

  NOT SUPPORTED (via bondedAtomPairs)
  * Covalent bonds between two polymer residues via ``bondedAtomPairs``
    (quoting the docs: "Defining covalent bonds between or within polymer
    entities is not currently supported").  This includes:
      - head-to-tail amide or disulfide (protein-protein, same chain)
      - intra-chain disulfide between interior cysteines
      - inter-chain or inter-segment side-chain staples (protein-protein)
    These bonds are silently omitted from ``bondedAtomPairs`` -- AF3 still
    runs but without the geometric constraint.  We include these entries
    anyway and track them via the ``pp_bonds_undeclared`` CSV column so
    ligand RMSD can be evaluated separately for this subset.

Filtering rules
---------------
Normal mode (default):
  PASSES:  entries whose bond_requirements contain NO protein-protein or
           nucleic keys, and that are not excluded at characterization.
  REJECTS: excluded_because set, nucleic bonds, duplicate_of_chain.

  Note: protein-protein entries are REJECTED in normal mode because those
  configs were already generated and are currently running. Use
  --protein-protein-only to generate only the previously-skipped subset.

--protein-protein-only mode:
  PASSES:  ONLY entries that have at least one protein-protein bond requirement
           (and are not excluded/nucleic).
  REJECTS: everything else (already generated / running).

Sequence handling
-----------------
``pdbx_seq_one_letter_code`` (non-canonical) uses ``(CCD)`` bracket notation
for residues with no single-letter code.  AF3 only accepts single characters
in the ``sequence`` field.  This script:

  1. Reads the non-canonical sequence from ``_entity_poly`` directly.
  2. Substitutes bracket-notation residues with their one-letter code from a
     user-supplied CCD mmCIF (e.g. ``components_af3.cif``) where available,
     falling back to ``X`` otherwise.

This ensures that e.g. ``FTR`` (``one_letter_code W``) becomes ``W`` in the
sequence, allowing the AF3 ``modifications`` mechanism to apply the full CCD
atom set including ``NE1``.

Usage
-----
    # Normal: generate configs for all supported entries
    python3 config_builders/build_configs_af3.py peptide_manifest.json \\
        --cif-dir cifs_used -o af3_runs \\
        --user-ccd common/components_af3.cif

    # Only the previously-skipped protein-protein entries
    python3 config_builders/build_configs_af3.py peptide_manifest.json \\
        --cif-dir cifs_used -o af3_runs \\
        --user-ccd common/components_af3.cif \\
        --protein-protein-only

    # Debug a specific PDB
    python3 config_builders/build_configs_af3.py peptide_manifest.json \\
        --cif-dir cifs_used -o af3_runs --only 8EHZ 10SB

deps: gemmi (via pretzel_shared.build_utils)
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
    chain_from_manifest,
    seat_entities,
)
from modules.msa_templates.add_af3_msa_templates import attach as attach_af3_msa, scan_store
from modules.pretzel_shared.build_utils import (
    BuildTally,
    each_buildable_chain,
    write_config,
)
from modules.pretzel_shared.data_dir import data_path
from modules.pretzel_log import log

# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

MODEL_AF3 = "AF3"

# Bond requirements that are hard-rejected regardless of mode
_NUCLEIC_REQUIREMENTS: frozenset[str] = frozenset({
    "protein-nucleic",
    "nucleic-nucleic",
    "nucleic-ligand",
})

# Bond requirements that are skipped in normal mode but included in
# --protein-protein-only mode (bonds omitted from config, tracked in CSV)
_PROTEIN_PROTEIN_REQUIREMENTS: frozenset[str] = frozenset({
    "protein-protein, same chain",
    "protein-protein, different chain",
})

# Parses: "COMP@pos.ATOM-COMP@pos.ATOM [subtype; requirement; source]"
# @pos is absent for non-polymer ligand fragments.
_CHAIN_POOL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Matches bracket-notation residues in pdbx_seq_one_letter_code, e.g. (FTR)

def _af3_eligible(entry: dict) -> tuple[bool, str]:
    """Return ``(eligible, reason_if_not)`` for one manifest row.

    One pass now, and one rule. The builder used to run twice -- once over the peptides with
    no protein-protein bond and once over the rest -- because it could only decide
    *per peptide* whether AF3 could express its chemistry. It decides per *bond* now, so a
    peptide with a disulfide is built like any other and simply comes out without that bond.

    That also retires a bug the two-pass split carried: the protein-protein pass returned
    early on ``has_pp`` and never reached the ``duplicate_of_chain`` check its sibling
    applied, so it emitted 126 configs for peptide chains the other builders had dropped.
    Buildability is settled by the presence of a ``build`` block, once, for both.
    """
    requirements = set(entry.get("bond_requirements", {}).keys())
    bad_nucleic = requirements & _NUCLEIC_REQUIREMENTS
    if bad_nucleic:
        return False, f"nucleic bond requirement(s) unsupported: {', '.join(sorted(bad_nucleic))}"
    return True, ""


# --------------------------------------------------------------------------- #
# Bond-string parser                                                          #
# --------------------------------------------------------------------------- #

def build_af3_config(chain, entry: dict, user_ccd_path: Path | None,
                     model_seed: int = 1) -> tuple[dict, dict]:
    """One AF3 config, laid out straight from the characterization's own layout.

    Peptide segments take the first chain ids, the receptors follow, and each residue that
    cannot be chained inline becomes a ``ligand`` entity at the end. A modification's
    ``ptmPosition`` is its index inside its own segment's sequence, which is what
    ``seg.modifications`` already holds -- so the offset the earlier version computed from
    the lowest declared bond position, and got wrong whenever a peptide's first bond was
    not at position 1, is gone rather than corrected.

    AF3 genuinely cannot carry a bond within or between polymer entities -- its input
    documentation says so outright -- so those are counted and left out. Every other bond
    is declared, including the ones a previous pass never reached.
    """
    layout, result = chain.layout, chain.result
    pool = list(_CHAIN_POOL)
    need = len(layout.segments) + len(chain.targets.chains) + len(layout.ligands)
    if need > len(pool):
        raise ValueError(f"{chain.name}: {need} entities exceed AF3's {len(pool)}-id pool")

    seg_ids = [pool.pop(0) for _ in layout.segments]
    target_ids = [pool.pop(0) for _ in chain.targets.chains]
    lig_ids = [pool.pop(0) for _ in layout.ligands]
    where = seat_entities(result, layout, seg_ids, lig_ids)

    sequences: list[dict] = []
    for seg, cid in zip(layout.segments, seg_ids):
        entity: dict = {"id": cid, "sequence": seg.sequence}
        if seg.modifications:
            entity["modifications"] = [{"ptmType": ccd, "ptmPosition": pos}
                                       for pos, ccd in seg.modifications]
        sequences.append({"protein": entity})
    for cid, seq in zip(target_ids, chain.targets.seqs):
        sequences.append({"protein": {"id": cid, "sequence": seq}})
    for lig, cid in zip(layout.ligands, lig_ids):
        sequences.append({"ligand": {"id": cid, "ccdCodes": [lig.comp_id]}})

    polymer = set(seg_ids)
    pairs, n_pp_skipped = [], 0
    for b in bonds_to_declare(result, layout, where):
        c1, p1 = where[b.res1]
        c2, p2 = where[b.res2]
        if c1 in polymer and c2 in polymer:
            n_pp_skipped += 1               # a real AF3 limit, not a choice
            continue
        pairs.append([[c1, p1, b.atom1], [c2, p2, b.atom2]])

    config: dict = {
        "name": chain.name,
        "dialect": "alphafold3",
        "version": 1,
        "modelSeeds": [model_seed],
        "sequences": sequences,
    }
    if user_ccd_path is not None:
        config["userCCDPath"] = str(user_ccd_path)
    if pairs:
        config["bondedAtomPairs"] = pairs

    stats = {
        "n_segments": len(layout.segments),
        "n_ligand_entities": len(layout.ligands),
        "bonded_atom_pairs": len(pairs),
        "polymer_polymer_bonds_unsupported": n_pp_skipped,
        "peptide_entity_ids": ",".join(seg_ids),
        "ligand_entity_ids": ",".join(lig_ids),
    }
    return config, stats


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #

def build_all(
    manifest_path: Path,
    output_dir: Path,
    *,
    user_ccd: Path | None = None,
    model_seed: int = 1,
    only: list[str] | None = None,
    msa: Path | None = None,
) -> int:
    """Write one AF3 config per buildable peptide chain the manifest carries.

    The manifest is the whole input: no mmCIF, no sequence cleaning, no position arithmetic.

    ``msa`` is optional and off by default, which is the point: a bare config is a complete,
    checkable input -- AF3 runs its own search and both config checks answer in full without
    it -- so filling alignments stays a modelling choice rather than a precondition for
    building or validating anything. Given a store, each receptor chain is pointed at its
    saved alignment and the peptide's own chains are given an explicit empty one. It is the
    same function ``modules/msa_templates/add_af3_msa_templates.py`` runs over an already-written
    config set, so building with ``--msa`` and filling afterwards cannot drift apart.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Scanned once, not per config: the store is keyed by sequence hash and a receptor that
    # appears in one entry under a different chain letter finds the same alignment.
    elsewhere = scan_store(msa) if msa is not None else {}
    msa_written_as = str(msa).rstrip("/") if msa is not None else ""
    msa_filled = msa_gaps = 0
    records: list[dict] = []
    lost_bonds = 0
    tally = None
    # The manifest walk, the --only filter and the skip-with-a-reason reporting are shared
    # with the other two builders -- see peptide_inputs.each_buildable_chain. What stays
    # here is the part that is actually AF3's: its schema, its eligibility rule, and the
    # statistics worth printing per chain.
    for name, entry, tally in each_buildable_chain(manifest_path, only, _af3_eligible):
        chain = chain_from_manifest(entry)
        try:
            config, stats = build_af3_config(chain, entry, user_ccd, model_seed)
        except Exception as exc:                                    # noqa: BLE001
            log(f"[{name}] ERROR: config build failed: {exc}; skipping.")
            tally.failed += 1
            continue

        if msa is not None:
            missing = attach_af3_msa(config, entry["pdb"].upper(), msa, msa_written_as,
                                     elsewhere, len(chain.layout.segments))
            if missing:
                msa_gaps += 1
                log(f"[{name}] no saved MSA for {', '.join(missing)}; AF3 will search")
            else:
                msa_filled += 1

        path = output_dir / f"{name}_{MODEL_AF3}.json"
        write_config(config, path)
        lost = stats["polymer_polymer_bonds_unsupported"]
        lost_bonds += lost
        log(f"[{name}] -> {path.name}  (segments={stats['n_segments']}, "
            f"ligands={stats['n_ligand_entities']}, bonds={stats['bonded_atom_pairs']}"
            + (f", {lost} polymer-polymer bond(s) AF3 cannot express" if lost else "") + ")")
        tally.written += 1
        records.append({
            "model": MODEL_AF3,
            "PDB": entry["pdb"],
            "peptide_chain_id": entry["chain"],
            "peptide_length": sum(len(sg.sequence) for sg in chain.layout.segments),
            "category": entry.get("category", ""),
            "target_chains": ", ".join(chain.targets.chains),
            "peptide_entity_ids": stats["peptide_entity_ids"],
            "ligand_entity_ids": stats["ligand_entity_ids"],
            "n_segments": stats["n_segments"],
            "n_ligand_entities": stats["n_ligand_entities"],
            "bonded_atom_pairs": stats["bonded_atom_pairs"],
            "polymer_polymer_bonds_unsupported": lost,
            "config": str(path),
        })

    tally = tally or BuildTally()
    log(tally.summary(MODEL_AF3, output_dir))
    if msa is not None:
        log(f"MSAs from {msa}: {msa_filled} config(s) have every receptor filled and AF3 "
            f"will search for nothing; {msa_gaps} still have a chain the store does not "
            f"cover")
    if lost_bonds:
        log(f"!! {lost_bonds} bond(s) left undeclared across {tally.written} config(s): "
            f"AF3 does not support a covalent bond within or between polymer entities")
    if records:
        out_csv = output_dir / "cofold_jobs_af3.csv"
        with open(out_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        log(f"Wrote {len(records)} job record(s) -> {out_csv}")
    return tally.written


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Build AlphaFold3 JSON configs for cyclic peptides from peptide_manifest.json. "
            "The manifest is the whole input. One pass over every buildable peptide chain; "
            "a bond within or between polymer entities is left undeclared because AF3 "
            "cannot express one, and counted in the polymer_polymer_bonds_unsupported "
            "column of the job CSV."
        )
    )
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptide_manifest.json, "
                         "cofold_inputs/, cofold_outputs/, processed_data/, etc")
    ap.add_argument("manifest", type=Path,
                    help="peptide_manifest.json produced by characterize_peptides.py")
    ap.add_argument("-o", "--output-dir", type=Path, default=None,
                    help="Output directory (default: data_dir/cofold_inputs/AF3)")
    ap.add_argument("--user-ccd", type=Path, default=None,
                    help="CCD mmCIF passed as userCCDPath in every generated config")
    ap.add_argument("--model-seed", type=int, default=1,
                    help="Random seed written into each config (default: 1)")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB",
                    help="Process only these PDB IDs (useful for debugging)")
    ap.add_argument("--msa", type=Path, default=None,
                    help="OPTIONAL. The af3_msa store from "
                         "modules/msa_templates/extract_A3M_from_json.py. Without it the configs "
                         "name no alignment and AF3 runs its own search, which is a valid "
                         "input and what both config checks are run against. The path is "
                         "written into the configs verbatim, so pass it as AF3 will see it")

    args = ap.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = data_path("cofold_inputs/AF3", data_dir=args.data_dir,
                                    legacy=Path("./af3_runs"))

    if not args.manifest.exists():
        ap.error(f"manifest not found: {args.manifest}")
    if args.msa is not None and not args.msa.is_dir():
        ap.error(f"--msa {args.msa} is not a directory")

    total = build_all(
        args.manifest,
        args.output_dir,
        user_ccd=args.user_ccd,
        model_seed=args.model_seed,
        only=args.only,
        msa=args.msa,
    )
    log("-" * 60)
    log(f"Done. Wrote {total} job(s) under {args.output_dir.resolve()}")


if __name__ == "__main__":
    sys.exit(main())
