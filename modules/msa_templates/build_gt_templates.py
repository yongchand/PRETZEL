#!/usr/bin/env python3
"""Ground-truth receptor templates for the Protenix peptide configs.

Extracts each entry's target chains from its deposited mmCIF, writes them as Protenix
JSON templates, and emits a config set that points at those templates. The peptide is
untouched -- only the receptor is handed over.

    python3 modules/msa_templates/build_gt_templates.py \\
        --configs       <root>/processed_data/configs/Protenix \\
        --cifs          <root>/processed_data/cifs \\
        --manifest      <root>/processed_data/peptide_manifest.json \\
        --templates-dir gt_templates \\
        --out-configs   <root>/processed_data/configs/Protenix_gt_templates \\
        --remote-dir    /mnt/datastore/peptide_db/gt_templates

Why this is worth doing
-----------------------
The MSA baseline fixed the receptor fold -- single-chain receptors now superpose at 1.2 A
-- but left the *arrangement* of multi-chain receptors wrong by ~19 A, and that error is
inherited by the peptide: seq gets 17.9% of single-chain cases under 2 A and only 4.6% of
multi-chain ones. Handing Protenix the receptor it is supposed to reproduce takes that term
out and asks the question the benchmark is actually about: given the right receptor, can
the model place the peptide?

**This is a positive control, not a blind prediction.** ``parse_json_templates`` skips the
prefilter entirely -- no ``max_template_date`` cutoff, no ``DuplicateError`` on a hit that
is 95%+ of the query -- and stamps ``template_release_date`` as ``9999-12-31``. That is
exactly what makes it usable here and exactly why the numbers it produces are an upper
bound. Do not report them next to blind ones.

How the format works
--------------------
``protenix/data/template/template_featurizer.py`` routes a ``templatesPath`` ending in
``.json`` to ``TemplateHitFeaturizer.parse_json_templates``, which expects a list of

    {"mmcif": "<mmCIF text>", "queryIndices": [...], "templateIndices": [...]}

Three details decide whether the file works, all of them read out of
``template_parser.py::parse_simple_cif`` rather than guessed:

* It parses with Biopython and takes ``chains[0]`` of the first model, so a template file
  describes exactly **one** chain. A receptor with four chains needs four files, one per
  config chain id.
* ``templateIndices`` index ``enumerate(chain.get_residues())`` -- the residue's ordinal
  **as written in that file**, not its ``label_seq_id``. Only modelled residues are
  written, so the two differ wherever the deposition has a gap.
* ``queryIndices`` index the config's ``sequence``, which is the chain's ``_entity_poly``
  canonical sequence, so a residue at ``label_seq_id`` L maps to query index ``L - 1``.

Every file written here is read back with the same Biopython parser Protenix uses and
checked residue for residue against the index mapping, because a silently wrong mapping
would produce a plausible run with the receptor subtly misthreaded.

Chain identity
--------------
Which chains are targets, and in what order, comes from the manifest's ``target_chains``
-- the resolved form of this peptide chain's own ``peptide_binding_partners`` entry in
``peptides_list.csv``, and the same list ``config_builders/build_configs_protenix.py``
zipped against the config's chain ids. The manifest row is keyed by ``(pdb, chain)``, so two
peptide chains of one entry can and do carry different target lists. Pairing
is by position and then *verified* by sequence: the config's declared sequence for that
chain must equal ``_entity_poly`` for the auth chain it is being matched to. The extracted
chain is renamed to the config's id so the file is self-describing.

``parse_simple_cif`` takes the first chain whatever it is called, so the rename is for
legibility, not correctness -- but it means a template file can be checked by eye against
the config that uses it.

Paths
-----
The configs run on a GPU server, so ``templatesPath`` has to be the path there, not here.
The remote directory defaults to a sibling of the one the MSAs already live in, read out of
the configs' own ``pairedMsaPath``; override with ``--remote-dir``. Upload the local
templates directory to that path before running inference, and pass ``--use_template true``.
This route needs neither kalign nor PDBe access: ``parse_json_templates`` never calls the
aligner or ``_fetch_or_read_cif``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import gemmi

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.mmcif_reading.cif_polymers import CifPolymers  # noqa: E402
from modules.pretzel_log import log  # noqa: E402

#: Altlocs kept when a residue was modelled in more than one conformation. Protenix's
#: parser has no altloc concept, so exactly one has to be chosen here. gemmi spells "no
#: altloc" as a NUL character rather than an empty string.
KEEP_ALTLOC = ("\0", "", "A")

#: Templates are per receptor chain, and the seq and smiles configs of an entry assign
#: their targets the same ids (checked: identical across all 274 pairs), so one file
#: serves both encodings.
TEMPLATE_NAME = "{pdb}_{auth}_as_{cid}.json"


# --------------------------------------------------------------------------- #
# Pulling one receptor chain out of its deposition                            #
# --------------------------------------------------------------------------- #

@dataclass
class Template:
    """One receptor chain, ready to be written as a Protenix JSON template."""

    pdb: str
    auth_chain: str
    config_id: str
    mmcif: str
    query_indices: list[int] = field(default_factory=list)
    template_indices: list[int] = field(default_factory=list)
    #: label_seq_id of each residue written, in file order -- kept for the round-trip check
    label_seqs: list[int] = field(default_factory=list)
    comp_ids: list[str] = field(default_factory=list)

    def as_json(self) -> list[dict]:
        return [{
            "mmcif": self.mmcif,
            "queryIndices": self.query_indices,
            "templateIndices": self.template_indices,
        }]


def extract_chain(cif: Path, auth_chain: str, config_id: str,
                  n_query: int) -> Template:
    """The modelled polymer residues of ``auth_chain``, as a one-chain mmCIF.

    Only polymer residues are kept -- a residue with no ``label_seq_id`` is a ligand, ion
    or water that happens to share the auth chain id, and it has no place in the query's
    index space. Hydrogens go too: the featurizer reads an atom37 representation that has
    no slot for them, and they would double the file for nothing.
    """
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    if not len(st):
        raise ValueError("no models")
    model = st[0]

    try:
        source = model[auth_chain]
    except Exception as exc:                                        # noqa: BLE001
        raise ValueError(f"no chain {auth_chain!r} in {cif.name}: {exc}") from exc

    kept = []
    for res in source:
        if res.label_seq is None:
            continue                        # not part of the polymer
        if res.het_flag == "W" or res.name == "HOH":
            continue
        kept.append(res)
    if not kept:
        raise ValueError(f"chain {auth_chain} has no modelled polymer residues")
    kept.sort(key=lambda r: r.label_seq)

    out = gemmi.Structure()
    out.name = f"{cif.stem.upper()}_{auth_chain}"
    out_model = gemmi.Model("1")
    chain = gemmi.Chain(config_id)
    query, template, label_seqs, comps = [], [], [], []
    for res in kept:
        pos = res.label_seq - 1             # _entity_poly is 1-based
        if not 0 <= pos < n_query:
            raise ValueError(f"label_seq_id {res.label_seq} is outside the config's "
                             f"{n_query}-residue sequence")
        copy = gemmi.Residue()
        copy.name = res.name
        copy.seqid = res.seqid
        copy.subchain = ""
        copy.het_flag = "A"                 # everything written here is polymer
        for atom in res:
            if atom.element == gemmi.Element("H"):
                continue
            if atom.altloc not in KEEP_ALTLOC:
                continue
            a = gemmi.Atom()
            a.name, a.element, a.pos = atom.name, atom.element, atom.pos
            a.occ, a.b_iso = 1.0, atom.b_iso
            a.charge = atom.charge
            copy.add_atom(a)
        if not len(copy):
            continue                        # residue modelled with hydrogens only
        template.append(len(template))      # this residue's ordinal in the written file
        query.append(pos)
        label_seqs.append(res.label_seq)
        comps.append(res.name)
        chain.add_residue(copy)

    if not len(chain):
        raise ValueError(f"chain {auth_chain} produced no writable residues")
    out_model.add_chain(chain)
    out.add_model(out_model)
    out.setup_entities()
    doc = out.make_mmcif_document()
    return Template(pdb=cif.stem.upper(), auth_chain=auth_chain, config_id=config_id,
                    mmcif=doc.as_string(), query_indices=query,
                    template_indices=template, label_seqs=label_seqs, comp_ids=comps)


def verify(tpl: Template) -> None:
    """Read the file back the way Protenix will and check the mapping residue by residue.

    ``parse_simple_cif`` uses ``Bio.PDB.MMCIFParser`` and enumerates
    ``chains[0].get_residues()``, so the check has to go through the same parser: a file
    gemmi is happy with but Biopython reorders or splits would produce a template threaded
    onto the wrong residues, and nothing downstream would notice.
    """
    import io
    from Bio import PDB

    parser = PDB.MMCIFParser(QUIET=True)
    structure = parser.get_structure(tpl.config_id, io.StringIO(tpl.mmcif))
    models = list(structure)
    if not models:
        raise ValueError("Biopython read no models back")
    chains = list(models[0].get_chains())
    if not chains:
        raise ValueError("Biopython read no chains back")
    if chains[0].id != tpl.config_id:
        raise ValueError(f"first chain came back as {chains[0].id!r}, "
                         f"expected {tpl.config_id!r}")
    residues = list(chains[0].get_residues())
    if len(residues) != len(tpl.template_indices):
        raise ValueError(f"Biopython sees {len(residues)} residues, the mapping has "
                         f"{len(tpl.template_indices)}")
    for i, res in enumerate(residues):
        if tpl.template_indices[i] != i:
            raise ValueError(f"template index {tpl.template_indices[i]} at position {i}")
        if res.get_resname().strip() != tpl.comp_ids[i]:
            raise ValueError(f"residue {i} is {res.get_resname()}, expected "
                             f"{tpl.comp_ids[i]}")


def check_against_query(tpl: Template, sequence: str) -> list[str]:
    """Warn where the template residue disagrees with the config sequence it maps onto.

    A mismatch is not automatically wrong -- ``_entity_poly``'s canonical sequence spells a
    modified residue as its parent, so MSE against M is expected -- but a run of them means
    the chain pairing is wrong and the template would misthread the receptor.
    """
    from gemmi import find_tabulated_residue

    bad = []
    for q, comp in zip(tpl.query_indices, tpl.comp_ids):
        want = sequence[q]
        info = find_tabulated_residue(comp)
        got = (info.one_letter_code if info else "").strip().upper()
        # a blank code means gemmi does not consider it a standard residue -- a cap like
        # ACE, or a modified residue the canonical sequence spells as its parent
        if got in ("", "X"):
            continue
        if got != want:
            bad.append(f"query {q}: config says {want}, template has {comp} ({got})")
    return bad


# --------------------------------------------------------------------------- #
# Which chains in a config are targets                                        #
# --------------------------------------------------------------------------- #

def config_targets(path: Path, n_peptide: int | None = None) -> list[tuple[str, str]]:
    """``(chain id, sequence)`` for the receptor chains of a Protenix config, in order.

    ``n_peptide`` is how many leading protein chains are the peptide's own segments, from
    the manifest's ``build.segments``. The builder writes the peptide first, then the
    receptors, so the count is all it takes -- and it works on a **bare** config, which the
    earlier version did not: that one identified a receptor by its carrying a real
    ``pairedMsaPath``, so it could only ever run on a config set that already had MSAs.

    With no count, it falls back to the MSA rule so an old with-MSA config set still works.
    Splitting on the chain id is wrong either way: segments take H, I, J... and the targets
    take the letters those did not claim, which for an entry with enough receptor chains
    runs back into that same range.
    """
    cfg = json.loads(path.read_text())[0]
    proteins = [item["proteinChain"] for item in cfg["sequences"]
                if item.get("proteinChain")]
    if n_peptide is None:
        return [(c["id"][0], c["sequence"]) for c in proteins if c.get("pairedMsaPath")]
    return [(c["id"][0], c["sequence"]) for c in proteins[n_peptide:]]


def remote_base(configs: Path) -> str | None:
    """Where the MSAs live on the GPU server, read out of the configs themselves."""
    for path in sorted(configs.glob("*.json")):
        cfg = json.loads(path.read_text())[0]
        for item in cfg["sequences"]:
            chain = item.get("proteinChain")
            msa = chain.get("pairedMsaPath") if chain else None
            if not msa:
                continue
            parts = Path(msa).parts
            if "msas" in parts:
                return str(Path(*parts[: parts.index("msas")]))
        break
    return None


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, required=True,
                    help="Protenix config set to start from, bare or already carrying MSAs")
    ap.add_argument("--cifs", type=Path, required=True,
                    help="directory of deposited mmCIFs named <PDB>.cif")
    ap.add_argument("--manifest", type=Path, required=True,
                    help="peptide_manifest.json the configs were built from")
    ap.add_argument("--templates-dir", type=Path, required=True,
                    help="where to write the template JSONs")
    ap.add_argument("--out-configs", type=Path, required=True,
                    help="where to write the config set pointing at them")
    ap.add_argument("--remote-dir", default=None,
                    help="directory the templates will sit in on the GPU server. With no "
                         "value, it is read out of the configs' own pairedMsaPath as a "
                         "sibling of the MSA directory -- which only works on a config set "
                         "that has MSAs, so a bare one needs this passed")
    ap.add_argument("--only", nargs="+", default=None,
                    help="limit to these PDB ids or PDB_chain stems")
    args = ap.parse_args()

    # No default paths. The pretzel layout keeps a run's data out of the repo, so every
    # location is stated by the caller -- a wrong default here writes a template set that
    # looks right and points at a tree nobody has.
    configs = args.configs
    cifs = args.cifs
    manifest_path = args.manifest
    templates_dir = args.templates_dir
    out_configs = args.out_configs
    if not configs.is_dir():
        sys.exit(f"no config set at {configs}")

    remote = args.remote_dir
    if remote is None:
        base = remote_base(configs)
        if base is None:
            sys.exit("could not work out the server path from the configs' pairedMsaPath; "
                     "pass --remote-dir")
        remote = f"{base}/{templates_dir.name}"
    log(f"templates      -> {templates_dir}")
    log(f"configs        -> {out_configs}")
    log(f"server path    -> {remote}")

    manifest = json.loads(manifest_path.read_text())
    targets_by_chain = {(e["pdb"], e["chain"]): (e.get("target_chains") or [])
                        for e in manifest}
    # how many leading protein chains of a config are the peptide's own segments, so a
    # receptor can be identified on a bare config as well as on a with-MSA one
    n_peptide = {f'{e["pdb"]}_{e["chain"]}': len(e["build"]["segments"])
                 for e in manifest if e.get("build")}
    templates_dir.mkdir(parents=True, exist_ok=True)
    out_configs.mkdir(parents=True, exist_ok=True)

    cache: dict[tuple[str, str, str], str] = {}      # (pdb, auth, cid) -> file name
    polymers: dict[str, CifPolymers] = {}
    written, skipped, problems = 0, Counter(), []
    total_bytes = 0

    for path in sorted(configs.glob("*.json")):
        name = path.stem
        pdb, chain = name.split("_")[0], name.split("_")[1]
        if args.only and not any(o.upper() in (pdb.upper(), f"{pdb}_{chain}".upper())
                                 for o in args.only):
            continue
        auth_chains = targets_by_chain.get((pdb, chain))
        if not auth_chains:
            skipped["no target chains in the manifest"] += 1
            continue
        # Protenix writes two encodings per chain. In `seq` the peptide is one or more
        # protein entities and the receptors follow them; in `smiles` the whole peptide is
        # a single SMILES ligand, so it owns no protein entity at all and every protein
        # chain in the file is a receptor. Passing the segment count for a smiles config
        # skipped its receptors and reported "config has 0 target chains".
        encoding = path.stem.split("_")[2] if len(path.stem.split("_")) > 2 else "seq"
        offset = 0 if encoding == "smiles" else n_peptide.get(f"{pdb}_{chain}")
        declared = config_targets(path, offset)
        if len(declared) != len(auth_chains):
            skipped["config/manifest target count disagree"] += 1
            problems.append(f"{name}: config has {len(declared)} target chains, "
                            f"manifest names {len(auth_chains)}")
            continue

        if pdb not in polymers:
            polymers[pdb] = CifPolymers(cifs / f"{pdb}.cif")
        pol = polymers[pdb]

        paths_for_chain: dict[str, str] = {}
        failed = False
        for (cid, seq), auth in zip(declared, auth_chains):
            # position pairs them; sequence identity is what proves the pairing
            if pol.sequence(auth) != seq:
                problems.append(f"{name}: config chain {cid} does not match "
                                f"_entity_poly for auth chain {auth}")
                skipped["chain pairing failed"] += 1
                failed = True
                break
            key = (pdb, auth, cid)
            if key not in cache:
                try:
                    tpl = extract_chain(cifs / f"{pdb}.cif", auth, cid, len(seq))
                    verify(tpl)
                    for line in check_against_query(tpl, seq)[:3]:
                        problems.append(f"{pdb} {auth}->{cid}: {line}")
                except Exception as exc:                            # noqa: BLE001
                    problems.append(f"{pdb} {auth}->{cid}: {exc}")
                    skipped["extraction failed"] += 1
                    failed = True
                    break
                out_name = TEMPLATE_NAME.format(pdb=pdb, auth=auth, cid=cid)
                blob = json.dumps(tpl.as_json())
                (templates_dir / out_name).write_text(blob)
                total_bytes += len(blob)
                cache[key] = out_name
            paths_for_chain[cid] = f"{remote}/{cache[key]}"
        if failed:
            continue

        cfg = json.loads(path.read_text())
        for item in cfg[0]["sequences"]:
            chain_cfg = item.get("proteinChain")
            if chain_cfg and chain_cfg["id"][0] in paths_for_chain:
                chain_cfg["templatesPath"] = paths_for_chain[chain_cfg["id"][0]]
        (out_configs / path.name).write_text(json.dumps(cfg, indent=4) + "\n")
        written += 1

    log(f"\n{written} config(s) written, {len(cache)} distinct template file(s), "
        f"{total_bytes / 1024 ** 2:.0f} MiB of templates")
    for why, n in skipped.most_common():
        log(f"  skipped {n:4d}  {why}")
    for line in problems[:15]:
        log(f"    . {line}")
    if len(problems) > 15:
        log(f"    . ... and {len(problems) - 15} more")
    log(f"\nUpload {templates_dir} to {remote} on the GPU server, then run with "
        f"--use_template true (this route needs neither kalign nor PDBe access).")


if __name__ == "__main__":
    main()
