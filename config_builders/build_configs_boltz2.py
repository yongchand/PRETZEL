#!/usr/bin/env python3
"""
build_configs_boltz2.py
=======================

Build Boltz2 YAML configs from ``peptide_manifest.json`` (produced by
``characterize_peptides.py``), following the same overall structure/pipeline as
``build_configs_af3.py`` and ``build_configs_protenix.py``.

Design choices (as requested)
-----------------------------
- Keep ORIGINAL chain IDs for peptide and target (receptor) chains.
- Include only peptide chain + interacting target chains (manifest `target_chains`).
- Use CCD file path in config.
- Emit all declared bond constraints EXCEPT polymer-polymer bonds
  (these are skipped to avoid parser/runtime failures like intra-chain disulfides).
- Enable MSA/templates for target chains, but force peptide single-sequence mode via:
    msa: empty
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_shared.manifest_layout import (  # noqa: E402
    bonds_to_declare,
    chain_from_manifest,
    cyclisation_switch_bond,
    seat_entities,
)
from modules.msa_templates.add_boltz2_templates import attach as attach_boltz2_templates
from modules.pretzel_shared.build_utils import (  # noqa: E402
    BuildTally,
    each_buildable_chain,
)
from modules.pretzel_shared.data_dir import data_path
from modules.pretzel_log import log  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

MODEL_BOLTZ2 = "BOLTZ2"


# --------------------------------------------------------------------------- #
# Config builder                                                              #
# --------------------------------------------------------------------------- #

def build_boltz2_config(chain, entry: dict, *, ccd_path: Path | None,
                        model_seed: int = 1) -> tuple[dict, dict]:
    """One Boltz2 config, laid out straight from the characterization's own layout.

    Every peptide is the same three kinds of entity: one ``protein`` per segment of
    consecutive residues that can be chained inline, the receptor chains it contacts, and
    one ``ligand`` per residue that cannot be chained. Positions inside a segment are its
    own 1..n, which is what a bond constraint and a modification both index -- so there is
    no offset between the deposition's numbering and the config's to work out, and the
    earlier version's ``seq_offset`` guess has nothing left to guess.

    Two things this deliberately no longer does:

    * It does not emit a residue both as an ``UNK`` placeholder in the peptide chain *and*
      as a ligand entity. A residue is one or the other, whichever the layout says.
    * It does not drop polymer-polymer bonds. Boltz's schema parser reads ``atom1``/``atom2``
      through its atom index and tags every constraint ``COVALENT`` with no check on entity
      type, and its documentation restricts bond constraints only to "CCD ligands and
      canonical residues" -- a canonical protein residue is a legal endpoint. Dropping them
      cost 175 of the 301 peptides of the set at the time their disulfides and
      head-to-tail closures.

      An earlier version skipped them as a "common crash source". No crash of that kind is
      supported by the parser: the one reported ``KeyError`` (jwohlwend/boltz#92) is a
      *protein-ligand* bond whose ``(chain, residue, atom)`` triple did not resolve, which
      is a bad reference rather than a polymer-polymer one. What is reported, and is a real
      caveat, is that such a constraint can be accepted and then not enforced -- #114 has an
      intra-chain bond ignored, #148 has two of three disulfides appear. So declaring them
      is safe and may not be sufficient; whether the bond actually forms is what part 2 of
      ``check_config_fidelity.py`` measures once a run comes back.
    """
    layout, result = chain.layout, chain.result
    job_name = chain.name

    # Peptide entities are numbered, not named after the deposition's chain, so the peptide
    # sits in the same place whether it is one segment or four. Receptors keep their own ids
    # so a prediction still lines up with the structure it came from.
    seg_ids = [f"P{i}" for i in range(1, len(layout.segments) + 1)]
    lig_ids = [f"L{i}" for i in range(1, len(layout.ligands) + 1)]
    clash = set(seg_ids + lig_ids) & set(chain.targets.chains)
    if clash:
        raise ValueError(f"{job_name}: receptor chain id(s) {sorted(clash)} collide with "
                         f"the peptide's entity ids")
    where = seat_entities(result, layout, seg_ids, lig_ids)

    # `cyclic: true` builds the backbone closure itself, so the bond must not also be
    # declared. It only describes a single chain closing N-to-C: a head-to-tail *disulfide*
    # is a different bond and stays a constraint, and a peptide in pieces has no single
    # chain to close.
    #
    # Testing entry["head_to_tail"] is not enough, and `len(segments) == 1` does not save
    # it: a macrocycle whose terminal residue is typed non-polymer gets its own ligand
    # entity, so the closure joins two entities and the switch would close the segment onto
    # itself instead -- a bond the structure does not have, with the real one dropped.
    # cyclisation_switch_bond returns the bond only when it has the shape the switch builds.
    switch_bond = cyclisation_switch_bond(result, layout, where, seg_ids)
    cyclic = switch_bond is not None
    switch_ends = (frozenset(((switch_bond.res1, switch_bond.atom1),
                              (switch_bond.res2, switch_bond.atom2)))
                   if switch_bond is not None else None)

    sequences: list[dict] = []
    for seg, cid in zip(layout.segments, seg_ids):
        ent: dict[str, Any] = {"id": cid, "sequence": seg.sequence, "msa": "empty"}
        if cyclic:
            ent["cyclic"] = True
        if seg.modifications:
            # `position` indexes this segment's own sequence, which is exactly what
            # `seg.modifications` already carries.
            ent["modifications"] = [{"position": pos, "ccd": ccd}
                                    for pos, ccd in seg.modifications]
        sequences.append({"protein": ent})
    for cid, seq in zip(chain.targets.chains, chain.targets.seqs):
        sequences.append({"protein": {"id": cid, "sequence": seq}})
    for lig, cid in zip(layout.ligands, lig_ids):
        sequences.append({"ligand": {"id": cid, "ccd": lig.comp_id}})

    constraints: list[dict] = []
    skipped_cyclic = 0
    for b in bonds_to_declare(result, layout, where):
        # skip exactly the bond the switch builds, not every bond typed head-to-tail
        if switch_ends is not None and frozenset(
                ((b.res1, b.atom1), (b.res2, b.atom2))) == switch_ends:
            skipped_cyclic += 1
            continue
        c1, p1 = where[b.res1]
        c2, p2 = where[b.res2]
        constraints.append({"bond": {"atom1": [c1, p1, b.atom1],
                                     "atom2": [c2, p2, b.atom2]}})

    cfg: dict[str, Any] = {
        "name": job_name,
        "model": "boltz2",
        "model_seed": model_seed,
        "sequences": sequences,
    }
    if ccd_path is not None:
        cfg["user_ccd"] = str(ccd_path)
    if constraints:
        cfg["constraints"] = constraints

    stats = {
        "n_segments": len(layout.segments),
        "n_ligand_entities": len(layout.ligands),
        "bond_constraints_count": len(constraints),
        "bonds_left_to_cyclic_flag": skipped_cyclic,
        "cyclic": cyclic,
        "peptide_entity_ids": ",".join(seg_ids),
        "ligand_entity_ids": ",".join(lig_ids),
    }
    return cfg, stats


# --------------------------------------------------------------------------- #
# Driver utilities                                                            #
# --------------------------------------------------------------------------- #

def _write_yaml_config(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(config, fh, sort_keys=False, default_flow_style=False)


def build_all(
    manifest_path: Path,
    output_dir: Path,
    ccd_path: Path | None,
    *,
    model_seed: int = 1,
    only: list[str] | None = None,
    templates: Path | None = None,
    template_force: bool = False,
    template_threshold: float | None = None,
) -> int:
    """Write one Boltz2 config per buildable peptide chain in the manifest.

    ``templates`` is optional and off by default. A bare config is a complete, checkable
    input -- Boltz2 folds the receptor from its own sequence and MSA, and both config checks
    answer in full without a template -- so steering stays a modelling choice. Given a
    directory of deposited mmCIFs, each config gets a top-level ``templates`` block naming
    its **receptor** chains only: the deposited file holds the answer, so templating the
    peptide with it would leak the peptide's own conformation into its prediction. It is the
    same function ``modules/msa_templates/add_boltz2_templates.py`` runs over an already-written
    config set.

    The manifest is the whole input: no mmCIF is opened, no sequence is re-read and no
    position is recomputed. A row without a ``build`` block is a peptide chain the
    characterization already ruled out, and is reported rather than silently dropped.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    tally = None
    # Written into the configs verbatim rather than resolved, so a relative path stays
    # relative and points where Boltz2 will actually read from.
    template_dir_text = str(templates).rstrip("/") if templates is not None else ""
    template_status: Counter = Counter()
    # Shared with the other two builders -- see peptide_inputs.each_buildable_chain.
    # Boltz2 has no eligibility rule of its own: its format expresses every bond in this
    # benchmark, which is the fact worth noticing about it.
    for name, entry, tally in each_buildable_chain(manifest_path, only):
        chain = chain_from_manifest(entry)
        try:
            config, stats = build_boltz2_config(chain, entry, ccd_path=ccd_path,
                                                model_seed=model_seed)
        except Exception as exc:                                    # noqa: BLE001
            log(f"[{name}] ERROR: config build failed: {exc}; skipping.")
            tally.failed += 1
            continue

        if templates is not None:
            status = attach_boltz2_templates(
                config, entry["pdb"].upper(), template_dir_text,
                len(chain.layout.segments), force=template_force,
                threshold=template_threshold,
                cif_exists=(templates / f"{entry['pdb'].upper()}.cif").exists())
            template_status[status] += 1
            if status != "templated":
                log(f"[{name}] no template: {status}")

        path = output_dir / f"{name}_{MODEL_BOLTZ2}.yaml"
        _write_yaml_config(config, path)
        log(f"[{name}] -> {path.name}  (segments={stats['n_segments']}, "
            f"ligands={stats['n_ligand_entities']}, "
            f"constraints={stats['bond_constraints_count']}"
            + (", cyclic" if stats["cyclic"] else "") + ")")
        tally.written += 1
        records.append({
            "model": MODEL_BOLTZ2,
            "PDB": entry["pdb"],
            "peptide_chain_id": entry["chain"],
            "peptide_length": sum(len(sg.sequence) for sg in chain.layout.segments),
            "category": entry.get("category", ""),
            "target_chains": ", ".join(chain.targets.chains),
            "peptide_entity_ids": stats["peptide_entity_ids"],
            "ligand_entity_ids": stats["ligand_entity_ids"],
            "n_segments": stats["n_segments"],
            "n_ligand_entities": stats["n_ligand_entities"],
            "cyclic": stats["cyclic"],
            "bond_constraints_count": stats["bond_constraints_count"],
            "bonds_left_to_cyclic_flag": stats["bonds_left_to_cyclic_flag"],
            "config": str(path),
        })

    tally = tally or BuildTally()
    log(tally.summary(MODEL_BOLTZ2, output_dir))
    if templates is not None:
        log(f"templates from {templates}: "
            + ", ".join(f"{n} {why}" for why, n in sorted(template_status.items()))
            + (f"; steered with force at {template_threshold} A" if template_force else ""))
    if records:
        out_csv = output_dir / "cofold_jobs_boltz2.csv"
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
            "Build Boltz2 YAML configs from peptide_manifest.json. The manifest is the "
            "whole input. Peptide segments become P1..Pn, its ligand entities L1..Ln, and "
            "receptors keep their deposited chain ids; every non-backbone bond is declared."
        )
    )
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptide_manifest.json, "
                         "cofold_inputs/, cofold_outputs/, processed_data/, etc")
    ap.add_argument("manifest", type=Path,
                    help="peptide_manifest.json produced by characterize_peptides.py")
    ap.add_argument("-o", "--output-dir", type=Path, default=None,
                    help="Output directory (default: data_dir/cofold_inputs/Boltz2)")
    ap.add_argument("--ccd", type=Path, default=None,
                    help="CCD mmCIF emitted as the config's user_ccd path")
    ap.add_argument("--model-seed", type=int, default=1,
                    help="Seed written into each config (default: 1)")
    ap.add_argument("--templates", type=Path, default=None,
                    help="OPTIONAL. Directory of deposited mmCIFs named <PDB>.cif. Without "
                         "it the configs carry no template and Boltz2 folds the receptor "
                         "itself, which is a valid input and what both config checks are "
                         "run against. With it, each config's RECEPTOR chains are templated "
                         "on the deposited structure -- never the peptide. The path is "
                         "written into the configs verbatim")
    ap.add_argument("--template-force", action="store_true",
                    help="steer with a potential rather than only as a soft template; "
                         "needs --template-threshold")
    ap.add_argument("--template-threshold", type=float, default=None,
                    help="maximum deviation in Angstroms, which Boltz2 requires with force")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB",
                    help="Process only these PDB IDs (for debugging)")

    args = ap.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = data_path("cofold_inputs/Boltz2", data_dir=args.data_dir,
                                    legacy=Path("./boltz2_runs"))

    if not args.manifest.exists():
        ap.error(f"manifest not found: {args.manifest}")
    if args.templates is not None and not args.templates.is_dir():
        ap.error(f"--templates {args.templates} is not a directory")
    if args.template_force and args.template_threshold is None:
        ap.error("--template-force needs --template-threshold (Boltz2 requires it)")
    if args.templates is None and (args.template_force or args.template_threshold):
        ap.error("--template-force / --template-threshold need --templates")

    total = build_all(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        ccd_path=args.ccd,
        model_seed=args.model_seed,
        only=args.only,
        templates=args.templates,
        template_force=args.template_force,
        template_threshold=args.template_threshold,
    )
    log("-" * 60)
    log(f"Done. Wrote {total} job(s) under {args.output_dir.resolve()}")


if __name__ == "__main__":
    sys.exit(main())