#!/usr/bin/env python3
"""Add template steering to Boltz2 configs, from the deposited structures.

``build_configs_boltz2.py`` writes no templates, so Boltz2 folds every receptor from its
sequence and its own MSA. The deposited mmCIF already holds that receptor in the
conformation it adopts when the peptide is bound, and Boltz2 will use it as a template if
told to -- which is what this adds.

**``templates`` is a top-level key**, beside ``sequences`` and ``constraints``, not a field
on a protein entity. The previous builder set it inside the entity, which is silently
ignored: that is why no run so far has had template steering on despite the code appearing
to enable it.

**The peptide is never templated.** The deposited file contains the answer, so handing all
of it to Boltz2 and letting it match chains itself would leak the peptide's own
conformation into its prediction. Each entry names ``chain_id`` explicitly -- receptors
only -- so the peptide is out of scope no matter how the matcher behaves. The receptors are
still the deposited holo structure, which is a deliberate choice for this benchmark and not
a neutral one: it is the same assumption the Protenix runs make with ``gt_templates``.

Chain mapping is explicit. ``chain_id`` names the chain as the *config* calls it, which is
the deposited ``auth_asym_id`` because the builder keeps original chain ids; ``template_id``
names it as the mmCIF does, which is the ``label_asym_id``. The two are often different and
writing the auth id into both fails the run::

    Template chain R assigned for template8F0J is not one of the protein chains!

8F0J is why: its receptor is ``auth R``, and there is a ``label R`` in the file, but that is
one of the receptor's glycans -- the receptor polymer is ``label B``.

``--cifs`` goes into the written configs exactly as you type it, so run this where Boltz2
will actually read the structures and the paths are right by construction. The mmCIFs are
now also read at attach time, to resolve the chain ids.

    python3 modules/msa_templates/add_boltz2_templates.py \\
        --configs   /mnt/datastore/peptide_db/configs_v8/boltz2 \\
        --cifs      /mnt/datastore/peptide_db/cifs_used \\
        --manifest  /mnt/datastore/peptide_db/configs_v8/peptide_manifest.json \\
        --out       /mnt/datastore/peptide_db/configs_v8/boltz2_with_templates \\
        --force --threshold 5.0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gemmi
import yaml


class Unresolved(Exception):
    """No ``label_asym_id`` for a receptor chain named in the config."""


def template_ids(cif: Path, receptors: list) -> dict:
    """``auth_asym_id -> label_asym_id`` for each receptor's polymer.

    gemmi names chains by ``auth_asym_id`` and carries ``label_asym_id`` on each residue as
    ``subchain``, so the receptor's polymer knows its own label id. Its attached glycans and
    ligands have their own label ids under the same auth id and are left out by
    ``get_polymer``.
    """
    structure = gemmi.read_structure(str(cif))
    structure.setup_entities()
    model = structure[0]
    names = {chain.name for chain in model}

    mapping = {}
    for auth in receptors:
        if auth not in names:
            raise Unresolved(f"no chain {auth} in {cif.name} (has {sorted(names)})")
        polymer = model[auth].get_polymer()
        if not len(polymer):
            raise Unresolved(f"chain {auth} in {cif.name} has no polymer")
        labels = {residue.subchain for residue in polymer if residue.subchain}
        if len(labels) != 1:
            raise Unresolved(f"chain {auth} in {cif.name} spans label chains "
                             f"{sorted(labels)}")
        mapping[auth] = labels.pop()
    return mapping


def peptide_entity_ids(manifest: Path | None) -> dict:
    """``PDB_chainID -> how many leading protein entities are the peptide``.

    Only used as a cross-check. The peptide's entities are named ``P1..Pn`` by the builder,
    which is what actually identifies them here; the manifest confirms the count so a config
    written by some other convention is reported rather than mistaken for a receptor.
    """
    if manifest is None:
        return {}
    return {f"{row['pdb']}_{row['chain']}": len(row["build"]["segments"])
            for row in json.loads(manifest.read_text()) if "build" in row}


def receptor_ids(config: dict, n_peptide: int | None) -> tuple[list, list]:
    """``(receptor chain ids, peptide chain ids)`` as this config names them."""
    proteins = [e["protein"] for e in config.get("sequences", []) if "protein" in e]
    peptide = [p["id"] for p in proteins if str(p.get("id", "")).startswith("P")
               and str(p["id"])[1:].isdigit()]
    if n_peptide is not None and len(peptide) != n_peptide:
        # Fall back to position: the builder always writes the peptide's segments first.
        peptide = [p["id"] for p in proteins[:n_peptide]]
    return [p["id"] for p in proteins if p["id"] not in set(peptide)], peptide


def attach(config: dict, pdb: str, cif_dir: str, n_peptide: int | None = None,
           force: bool = False, threshold: float | None = None,
           cif_exists: bool = True) -> str:
    """Add the template block to one Boltz2 config in place. Returns what happened.

    One of ``"templated"``, ``"no receptor"`` (a peptide-only job has nothing to template:
    the only structure in the file would be the answer itself), ``"no mmCIF"`` or
    ``"unresolved: ..."``; anything but ``"templated"`` drops an existing ``templates`` key
    rather than leave a block that aborts the run. Shared so the builder can do this at
    build time with ``--templates`` and this file can still do it afterwards to a written
    config set.

    ``templates`` is a **top-level** key, beside ``sequences`` and ``constraints``, not a
    field on a protein entity -- a builder that set it inside the entity had it silently
    ignored, which is why runs that looked template-steered were not.
    """
    receptors, _peptide = receptor_ids(config, n_peptide)
    if not receptors:
        config.pop("templates", None)
        return "no receptor"
    cif_path = Path(cif_dir) / f"{pdb}.cif"
    if not cif_exists or not cif_path.exists():
        config.pop("templates", None)
        return "no mmCIF"
    try:
        mapping = template_ids(cif_path, receptors)
    except Unresolved as exc:
        config.pop("templates", None)
        return f"unresolved: {exc}"

    entry: dict = {"cif": f"{cif_dir}/{pdb}.cif",
                   "chain_id": list(receptors),
                   "template_id": [mapping[c] for c in receptors]}
    if force:
        entry["force"] = True
        entry["threshold"] = threshold
    config["templates"] = [entry]
    return "templated"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, required=True,
                    help="directory of Boltz2 configs from build_configs_boltz2.py")
    ap.add_argument("--cifs", type=Path, required=True,
                    help="directory of deposited mmCIFs named <PDB>.cif; written into the "
                         "configs verbatim, so run this where Boltz2 will read them")
    ap.add_argument("--out", type=Path, required=True,
                    help="where to write the configs with templates")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="peptide_manifest.json, to cross-check which entities are the "
                         "peptide")
    ap.add_argument("--force", action="store_true",
                    help="steer with a potential rather than only as a soft template; "
                         "requires --threshold")
    ap.add_argument("--threshold", type=float, default=None,
                    help="maximum deviation in Angstroms, required by Boltz2 when --force")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any config could not be templated")
    args = ap.parse_args(argv)

    for label, path in (("--configs", args.configs), ("--cifs", args.cifs)):
        if not path.is_dir():
            return ap.error(f"{label} {path} is not a directory")
    if args.force and args.threshold is None:
        return ap.error("--force needs --threshold (Boltz2 requires it)")
    # Used verbatim rather than resolved, so a relative path stays relative.
    cif_dir = str(args.cifs).rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)

    n_peptide = peptide_entity_ids(args.manifest)
    written = templated = 0
    remapped: list[str] = []
    changed: list[str] = []
    no_receptor: list[str] = []
    no_cif: list[str] = []
    unresolved: list[str] = []

    for path in sorted(args.configs.glob("*_BOLTZ2.yaml")):
        stem = path.name[:-len("_BOLTZ2.yaml")]
        pdb = stem.split("_")[0].upper()
        if args.only and pdb not in {o.upper() for o in args.only}:
            continue
        config = yaml.safe_load(path.read_text()) or {}
        before = config.get("templates")

        status = attach(config, pdb, cif_dir, n_peptide.get(stem),
                        force=args.force, threshold=args.threshold)
        if status == "no receptor":
            no_receptor.append(stem)
        elif status == "no mmCIF":
            no_cif.append(stem)
        elif status.startswith("unresolved"):
            unresolved.append(f"{stem} ({status.split(': ', 1)[1]})")
        else:
            templated += 1
            entry = config["templates"][0]
            if entry["chain_id"] != entry["template_id"]:
                remapped.append(f"{stem} ({','.join(entry['chain_id'])} -> "
                                f"{','.join(entry['template_id'])})")
        if config.get("templates") != before:
            changed.append(stem)

        with open(args.out / path.name, "w") as fh:
            yaml.safe_dump(config, fh, sort_keys=False, default_flow_style=False)
        written += 1

    def listing(items: list[str], limit: int = 8) -> str:
        return ", ".join(items[:limit]) + (" ..." if len(items) > limit else "")

    print(f"wrote {written} config(s) -> {args.out}")
    print(f"  {templated} carry a template over their receptor chain(s)"
          + (f", steered with force at {args.threshold} A" if args.force else ""))
    print(f"  {len(changed)} changed, {written - len(changed)} identical to the input")
    if remapped:
        print(f"  {len(remapped)} needed template_id resolved away from the config's id: "
              + listing(remapped))
    if no_receptor:
        print(f"  {len(no_receptor)} have no receptor to template (peptide only): "
              + listing(no_receptor))
    if no_cif:
        print(f"  {len(no_cif)} found no mmCIF under {args.cifs}: " + listing(no_cif))
    if unresolved:
        print(f"  {len(unresolved)} left untemplated, chain unresolved:")
        for item in unresolved[:20]:
            print(f"      {item}")
        if len(unresolved) > 20:
            print(f"      ... and {len(unresolved) - 20} more")
    return 1 if (args.strict and (unresolved or no_cif)) else 0


if __name__ == "__main__":
    sys.exit(main())