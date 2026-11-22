#!/usr/bin/env python3
"""
build_configs_protenix.py
=========================

Protenix input configs, from the characterization that ``characterize_peptides.py`` produces.

Division of labour
------------------
Everything about *the peptide* -- which residues can sit inline, where the chain has to be
split, what each bond is, which receptor chains it contacts, which copy of a duplicated
peptide to keep -- is decided in ``characterize_peptides.py`` and shared with the builders
for the other models. This module adds only what Protenix specifically imposes:

  * **Chain ids.** The peptide keeps ``H`` and its extra segments continue from there, so it
    stays recognisable at a glance; everything else takes the letters those did not claim.
  * **Both encodings.** ``*_seq_*`` declares the peptide as one or more ``proteinChain``
    entities plus explicit ``covalent_bonds``; ``*_smiles_*`` declares it as a single
    ligand SMILES. Comparing the two is the point of the benchmark, so they must describe
    the same system.
  * **The token budget.** ``runner/inference.py`` raises on an input over 2560 tokens rather
    than truncating it, so a peptide whose configs would exceed the cap gets no config at
    all -- see :func:`build_configs`.

Bonds Protenix cannot express well
----------------------------------
Protenix's documented position is that polymer-polymer bonds are unsupported, with two
exceptions in the cyclic-peptide context: a head-to-tail amide, and a cysteine disulfide.
A declared bond outside those is *kept and fed to the model* but not reliably formed -- the
residues end up close together and usually not bonded, so the output looks like a near-miss
rather than a category error.

This builder does **not** work around that. The characterization reports every such bond
(``BondSpec.requirement`` names the table row, and ``bond_requirements()`` counts them), and
the ledger carries the counts so a run can be filtered afterwards, but the config declares
the bond as it stands. Changing that -- splitting the linking chemistry into its own ligand
entity so the bond becomes two polymer<->ligand bonds, which all three models support -- is
a deliberate future step.

Usage
-----
    python3 build_configs_protenix.py peptides_list.csv -o configs_v5 \
        --cif-dir cifs_used --components components.cif
    python3 build_configs_protenix.py --inspect 9GLX:K,Q --components components.cif \
        --cif-dir cifs_used

deps: pandas, rdkit (via characterize_peptides and protenix_tokens)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.mmcif_reading.ccd_library import CCDLibrary
from dataset_curation import edge_cases
from dataset_curation.characterize_peptides import (
    ChainCharacterization,
    TargetSet,
    characterize_peptides,
    manifest_rows,
)
from modules.pretzel_shared.manifest_layout import chain_from_manifest, unbuildable_bond_keys
from modules.msa_templates.add_protenix_msa_templates import (
    attach as attach_protenix,
    scan_store as scan_protenix_store,
)
from modules.pretzel_shared.data_dir import data_path, input_path
from modules.pretzel_shared.build_utils import write_config
from modules.pretzel_log import log
from config_builders.protenix_tokens import TOKEN_CAP_V2, count_config_tokens

DEBUG = False

#: Names this model's outputs by, and the subdirectory they are written to.
MODEL_PROTENIX = "Protenix"


#: The peptide is always relabelled to this chain, whichever chain it was in the mmCIF.
PEPTIDE_CHAIN_ID = "H"

#: The peptide keeps H, and its extra segments continue from there.
PEPTIDE_SEGMENT_IDS = "HIJKLMNOPQRSTUVWXYZ"
#: Chain-id pool for targets and ligands, upper case first then lower. 26 was not enough:
#: 9IFM's peptide contacts 22 chains and the entry then needs ids for those plus its
#: ligands. Lower case is not an invention here -- these depositions already label auth
#: chains `a`, `b`, `c` themselves.
ALL_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def dbg(msg: str) -> None:
    if DEBUG:
        print(f"    . {msg}", flush=True)


# --------------------------------------------------------------------------- #
# One peptide chain, ready to emit                                            #
# --------------------------------------------------------------------------- #

@dataclass
class Job:
    """A characterized peptide chain plus the receptor chains it contacts.

    Thin on purpose: the characterization already answers everything about the peptide, so
    this only pairs it with its targets and carries the chain-id assignments Protenix needs.

    The targets are this chain's own, read straight off ``peptide_binding_partners`` -- not
    the entry's union -- so the config describes the complex this peptide is actually in.
    """

    chain: ChainCharacterization
    targets: TargetSet = field(default_factory=TargetSet)
    source: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.chain.name

    @property
    def layout(self):
        return self.chain.layout

    @property
    def result(self):
        return self.chain.result

    @property
    def smiles(self) -> str | None:
        return self.chain.smiles

    @property
    def peptide_seq(self) -> str:
        return self.chain.peptide_seq

    @property
    def target_chains(self) -> list[str]:
        return self.targets.chains

    @property
    def target_seqs(self) -> list[str]:
        return self.targets.seqs



# --------------------------------------------------------------------------- #
# Reading a job back out of peptide_manifest.json                             #
# --------------------------------------------------------------------------- #

def job_from_manifest(entry: dict) -> Job:
    """Rebuild a :class:`Job` from one manifest row's ``build`` block.

    The block is the serialised layout, not a paraphrase of it, so this is a load and not a
    re-derivation. Running the builder from here has to produce byte-identical configs to
    running it from the mmCIF; that equality is the test that the manifest carries enough.
    """
    chain = chain_from_manifest(entry)
    return Job(chain=chain, targets=chain.targets,
               source=dict(entry.get("source", {})))


# --------------------------------------------------------------------------- #
# Turning a layout into config entities                                     #
# --------------------------------------------------------------------------- #

def _assign_entities(job: Job) -> tuple[list[dict], dict]:
    """Lay out the `sequences` list and map each residue to (entity, position)."""
    sequences: list[dict] = []
    where: dict = {}

    # The peptide keeps chain H. When it has to be declared in pieces the pieces stay
    # contiguous from there -- H, I, J, K -- so the peptide is still recognisable as one
    # molecule at a glance. Everything else takes the letters those did not claim.
    n_seg = len(job.layout.segments)
    seg_ids = PEPTIDE_SEGMENT_IDS[:n_seg]
    if len(seg_ids) < n_seg:
        raise ValueError(f"{job.name}: {n_seg} peptide segments exceeds the id pool")
    needed = len(job.target_chains) + len(job.layout.ligands)
    rest = iter([c for c in ALL_CHAIN_IDS if c not in seg_ids])
    if needed > len(ALL_CHAIN_IDS) - n_seg:
        raise ValueError(f"{job.name}: {needed} target/ligand entities exceeds the "
                         f"{len(ALL_CHAIN_IDS) - n_seg}-id pool")

    for seg, cid in zip(job.layout.segments, seg_ids):
        seg.chain_id = cid
        chain = {
            "sequence": seg.sequence,
            "count": 1,
            "id": [seg.chain_id],
        }
        if seg.modifications:
            chain["modifications"] = [
                {"ptmType": f"CCD_{ccd}", "ptmPosition": pos}
                for pos, ccd in seg.modifications
            ]
        sequences.append({"proteinChain": chain})
        seg.entity = len(sequences)

    for cid, seq in zip(job.target_chains, job.target_seqs):
        sequences.append({"proteinChain": {"sequence": seq, "count": 1,
                                           "id": [next(rest)]}})

    for lig in job.layout.ligands:
        lig.chain_id = next(rest)
        sequences.append({"ligand": {"ligand": f"CCD_{lig.comp_id}",
                                     "count": 1, "id": [lig.chain_id]}})
        lig.entity = len(sequences)

    # residue -> (entity, position within that entity)
    by_pos = {r.label_seq_id: r for r in job.result.residues
              if r.is_polymer and r.label_seq_id is not None}
    for seg in job.layout.segments:
        for i, p in enumerate(seg.positions, 1):
            where[by_pos[p].key] = (seg.entity, i)
    for lig in job.layout.ligands:
        where[lig.key] = (lig.entity, 1)
    return sequences, where


def build_protenix_sequence(job: Job) -> list:
    """Peptide as one or more proteinChains plus explicit bonds."""
    sequences, where = _assign_entities(job)
    config = {"name": f"{job.name}_seq_{MODEL_PROTENIX}", "sequences": sequences}

    # positions Protenix bonds by itself, which must not also be declared
    implicit: set[frozenset] = set()
    by_pos = {r.label_seq_id: r for r in job.result.residues
              if r.is_polymer and r.label_seq_id is not None}
    for seg in job.layout.segments:
        for a, b in zip(seg.positions, seg.positions[1:]):
            implicit.add(frozenset((by_pos[a].key, by_pos[b].key)))

    # bonds mol_assembly refused to build: the deposition declares them, the molecule
    # cannot hold them, so Protenix must not be asked for them either
    unbuildable = unbuildable_bond_keys(job.result)

    bonds = []
    for b in job.result.inter_bonds:
        if frozenset((b.res1, b.res2)) in implicit:
            continue
        if frozenset(((b.res1, b.atom1), (b.res2, b.atom2))) in unbuildable:
            dbg(f"bond {b.atom1}-{b.atom2} cannot be built; not declared")
            continue
        e1, e2 = where.get(b.res1), where.get(b.res2)
        if e1 is None or e2 is None:
            dbg(f"bond {b.atom1}-{b.atom2} touches a residue with no entity; skipped")
            continue
        bonds.append({
            "entity1": e1[0], "position1": e1[1], "atom1": b.atom1,
            "entity2": e2[0], "position2": e2[1], "atom2": b.atom2,
        })
    if bonds:
        config["covalent_bonds"] = bonds
    return [config]


def smiles_usable(smiles: str | None) -> str | None:
    """Why Protenix could not use this SMILES as a ligand, or ``None`` if it can.

    ``protenix/data/inference/json_parser.py::smiles_to_atom_info`` starts with
    ``Chem.MolFromSmiles`` and then embeds a conformer, so a string RDKit refuses to
    sanitize never gets as far as the model. The mmCIF side can produce one: it assembles
    under relaxed sanitization on purpose (some deposited chemistry does not survive the
    strict path), and a peptide whose bonds over-subscribe an atom then serialises to a
    SMILES that cannot be read back. 9I95 and 9I97 do exactly that -- a cysteine SG picks
    up distance-perceived bonds to two adjacent scaffold carbons, leaving one of them
    pentavalent.

    Checking here rather than trusting the string keeps an unusable config out of the set
    instead of letting it fail at inference time.
    """
    if not smiles:
        return "no SMILES"
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if Chem.MolFromSmiles(smiles) is not None:
        return None
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return "RDKit cannot parse the SMILES"
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001
        return f"RDKit cannot sanitize the SMILES: {exc}"
    return "RDKit rejects the SMILES"


def build_protenix_smiles(job: Job) -> list | None:
    """Peptide as a single ligand SMILES entity."""
    if not job.smiles:
        return None
    sequences = [{"ligand": {"ligand": job.smiles, "count": 1, "id": [PEPTIDE_CHAIN_ID]}}]
    pool = iter([c for c in ALL_CHAIN_IDS if c != PEPTIDE_CHAIN_ID])
    if len(job.target_seqs) > len(ALL_CHAIN_IDS) - 1:
        raise ValueError(f"{job.name}: {len(job.target_seqs)} target chains exceeds the id pool")
    for seq in job.target_seqs:
        sequences.append({"proteinChain": {"sequence": seq, "count": 1,
                                           "id": [next(pool)]}})
    return [{"name": f"{job.name}_smiles_{MODEL_PROTENIX}", "sequences": sequences}]

# --------------------------------------------------------------------------- #
# Driver: price the configs, write the ones that can run                    #
# --------------------------------------------------------------------------- #

def build_configs(job: Job,
                  ccd: CCDLibrary) -> tuple[list[tuple[str, list]], dict, str, str]:
    """Build a job's configs and price them.

    Returns ``(configs, tokens, skip_reason, smiles_note)``, the last two empty when the
    job is fully buildable.

    Both encodings are built and both are counted, but the *entry* passes or fails as a
    whole: a peptide is only useful as a benchmark case if the two encodings can be
    compared, so if either one exceeds ``TOKEN_CAP_V2`` neither is written. Protenix
    refuses an over-cap input outright (``runner/inference.py`` raises rather than
    truncating), so writing one would only produce a config that cannot run.
    """
    smiles_frags = job.result.num_fragments()
    # The peptide's SMILES is exact, so it also reports the deposition's own defects: a
    # ligand entity that is several molecules, or one RDKit will not read back, is not a
    # usable peptide input whatever it says about the structure. That costs the smiles
    # encoding only -- the sequence encoding is unaffected -- so it is not a skip.
    unusable = (f"SMILES is {smiles_frags} disconnected fragments" if smiles_frags > 1
                else smiles_usable(job.smiles))
    if unusable:
        log(f"[{job.name}] {unusable}; skipping the smiles encoding.")

    configs = [("seq", build_protenix_sequence(job))]
    if not unusable:
        configs.append(("smiles", build_protenix_smiles(job)))
    configs = [(tag, cfg) for tag, cfg in configs if cfg is not None]
    tokens = {tag: count_config_tokens(cfg[0], ccd) for tag, cfg in configs}

    worst = max(((c.total, tag) for tag, c in tokens.items()), default=(0, ""))
    skip = ""
    if worst[0] > TOKEN_CAP_V2:
        skip = (f"{worst[1]} encoding needs {worst[0]} tokens, over Protenix's "
                f"{TOKEN_CAP_V2}-token limit")
    return configs, tokens, skip, unusable or ""


def build_all(input_csv: Path, cif_dir: Path, output_path: Path, components: Path,
              overwrite: bool = False, only: list[str] | None = None,
              msa: Path | None = None, templates: Path | None = None,
              manifest_out: Path | None = None) -> int:
    """Characterize every entry, then write the configs Protenix can actually run."""
    output_path.mkdir(parents=True, exist_ok=True)
    log(f"Indexing CCD from {components} ...")
    ccd = CCDLibrary(str(components))

    # The same per-chain decisions the manifest path applies. Without this the two paths
    # disagree about which chains exist: an excluded chain has no build block in the
    # manifest, so the manifest path writes nothing for it, while this path would
    # re-characterize it from the mmCIF and write a config the policy forbids. The
    # round-trip test is what caught that.
    entries = characterize_peptides(input_csv, cif_dir, ccd, overwrite=overwrite,
                                    only=only, decisions=edge_cases.load_decisions())
    jobs = [Job(chain=c, targets=c.targets, source=c.source_row)
            for e in entries for c in e.buildable]
    log("-" * 60)
    log(f"{len(jobs)} peptide chain(s) eligible for config building")

    # The manifest is the characterization's own output; this driver appends what it decided
    # on top of each row, so one file answers both "what is this peptide" and "did Protenix
    # get a config for it".
    rows, _ = manifest_rows(entries)
    by_chain = {(r["pdb"], r["chain"]): r for r in rows}
    fill = _protenix_fill(msa, templates)
    filled_chains = 0

    out_dir = output_path / MODEL_PROTENIX
    records, written, over_cap = [], 0, []
    for job in jobs:
        rec = by_chain.get((job.chain.pdb, job.chain.chain))
        configs, token_by_tag, skip, smiles_note = build_configs(job, ccd)
        if rec is not None:
            for tag, tokens in token_by_tag.items():
                rec.setdefault("protenix_tokens", {})[tag] = tokens.as_dict()
            if smiles_note:
                rec["smiles_encoding_skipped"] = smiles_note

        if skip:
            # Reported, not written: an over-cap config cannot run, so having it on disk
            # only invites someone to queue it.
            log(f"[{job.name}] !! {skip}; no config written.")
            over_cap.append(f"{job.name} ({max(t.total for t in token_by_tag.values())})")
            if rec is not None:
                rec["config_not_written"] = skip
            continue

        for tag, cfg in configs:
            if fill is not None:
                n_pep = 0 if tag == "smiles" else len(job.layout.segments)
                got, _missing = attach_protenix(
                    cfg, job.name.split("_")[0], n_pep, msa=fill["msa"],
                    index=fill["index"], templates=fill["templates"],
                    target_chains=list(job.targets.chains))
                filled_chains += got
            path = out_dir / f"{job.name}_{tag}_{MODEL_PROTENIX}.json"
            write_config(cfg, path)
            written += 1
            tokens = token_by_tag[tag]
            records.append({
                "protenix_tokens": tokens.total,
                **job.source,
                "model": MODEL_PROTENIX,
                "peptide_encoding": tag,
                "PDB": job.chain.pdb,
                "peptide_chain_id": job.chain.chain,
                "peptide_sequence": job.peptide_seq,
                "peptide_length": len(job.peptide_seq),
                "num_segments": len(job.layout.segments),
                "ligand_entities": ",".join(l.comp_id for l in job.layout.ligands),
                "split_junctions": ";".join(job.layout.split_junctions),
                "trimmed_positions": ",".join(map(str, sorted(job.layout.dropped_terminal))),
                "declared_bonds": ";".join(b.describe() for b in job.chain.declared_bonds),
                "smiles": job.smiles or "",
                "ccd_missing": ",".join(job.result.ccd_missing()),
                "bond_orders_authoritative": job.result.bond_orders_authoritative,
                "cif": str(job.chain.cif),
                "config": str(path),
            })

    manifest = manifest_out or (output_path / "peptide_manifest.json")
    manifest.write_text(json.dumps(rows, indent=2) + "\n")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    log(f"peptide categories: {counts} -> {manifest}")

    if over_cap:
        log(f"!! {len(over_cap)} peptide chain(s) exceed Protenix's {TOKEN_CAP_V2}-token "
            f"limit and got no config; reported in peptide_manifest.json only: "
            f"{', '.join(over_cap)}")
    if fill is not None:
        log(f"{filled_chains} receptor chain(s) pointed at an MSA or a template")

    if records:
        out_csv = output_path / "cofold_jobs.csv"
        pd.DataFrame(records).to_csv(out_csv, index=False)
        log(f"Wrote {len(records)} job record(s) -> {out_csv}")
    return written


def _protenix_fill(msa: Path | None, templates: Path | None):
    """Everything the MSA/template fill needs, resolved once per run, or ``None``.

    Protenix is the one model of the four whose alignments and templates come from **two
    separate directories**, so it takes two paths where AF3 takes one. The store is scanned
    by sequence rather than by directory name: its directories are named after whichever
    entry first produced them, and a receptor shared between entries resolves to one of
    them, so the name is not a key. See ``modules/msa_templates/add_protenix_msa_templates.py``.
    """
    if msa is None and templates is None:
        return None
    index = scan_protenix_store(msa) if msa is not None else {}
    if msa is not None:
        log(f"MSA store {msa}: {len(index)} distinct query sequence(s)")
    return {
        # verbatim, not resolved, so a relative path stays relative and points where
        # Protenix will actually read from
        "msa": str(msa).rstrip("/") if msa is not None else "",
        "templates": str(templates).rstrip("/") if templates is not None else "",
        "index": index,
    }


def build_from_manifest(manifest: Path, output_path: Path, components: Path,
                        only: list[str] | None = None,
                        msa: Path | None = None,
                        templates: Path | None = None) -> int:
    """Write configs from a manifest alone -- no mmCIF, no re-characterization.

    The same ``build_configs`` the mmCIF path uses, fed from ``job_from_manifest`` instead
    of a live characterization. Nothing about the peptide is recomputed here, so a config
    written this way and one written from the structure are the same file; if they ever
    differ, the manifest is missing something and that is the bug to fix.

    This is the path a reader of the public repo takes: run ``characterize_peptides.py``
    once, keep the manifest, and build for any model from it.
    """
    log(f"Indexing CCD from {components} ...")
    ccd = CCDLibrary(str(components))
    rows = json.loads(manifest.read_text())

    fill = _protenix_fill(msa, templates)
    out_dir = output_path / MODEL_PROTENIX
    written, over_cap, skipped, filled_chains = 0, [], 0, 0
    records: list[dict] = []
    for entry in rows:
        name = f"{entry['pdb']}_{entry['chain']}"
        if only and not any(o.upper() in (entry["pdb"].upper(), name.upper())
                            for o in only):
            continue
        if "build" not in entry:
            skipped += 1                 # excluded, or a duplicate copy of another chain
            continue
        job = job_from_manifest(entry)
        configs, token_by_tag, skip, _note = build_configs(job, ccd)
        if skip:
            log(f"[{name}] !! {skip}; no config written.")
            over_cap.append(name)
            continue
        for tag, cfg in configs:
            if fill is not None:
                # the smiles encoding carries the whole peptide as one ligand, so it owns
                # no protein chain and every protein chain in the file is a receptor
                n_pep = 0 if tag == "smiles" else len(job.layout.segments)
                got, _missing = attach_protenix(
                    cfg, entry["pdb"], n_pep, msa=fill["msa"], index=fill["index"],
                    templates=fill["templates"],
                    target_chains=entry.get("target_chains"))
                filled_chains += got
            path = out_dir / f"{name}_{tag}_{MODEL_PROTENIX}.json"
            write_config(cfg, path)
            written += 1
            records.append({
                "model": MODEL_PROTENIX,
                "PDB": entry["pdb"],
                "peptide_chain_id": entry["chain"],
                "encoding": tag,
                "category": entry.get("category", ""),
                "n_segments": len(job.layout.segments),
                "n_ligand_entities": len(job.layout.ligands),
                "target_chains": ", ".join(job.targets.chains),
                "tokens": token_by_tag[tag].total if tag in token_by_tag else "",
                "config": str(path),
            })

    log(f"{skipped} manifest row(s) carry no build block and were skipped")
    if over_cap:
        log(f"!! {len(over_cap)} peptide chain(s) over Protenix's {TOKEN_CAP_V2}-token "
            f"limit got no config: {', '.join(over_cap)}")
    if fill is not None:
        log(f"{filled_chains} receptor chain(s) pointed at an MSA or a template")

    # The job record, which the other three builders write from this same path and this one
    # did not. It is what someone launching a run enumerates, so its absence for one model
    # of four is the kind of gap that is noticed at 2 a.m. on a GPU server.
    if records:
        out_csv = out_dir / "cofold_jobs_protenix.csv"
        pd.DataFrame(records).to_csv(out_csv, index=False)
        log(f"Wrote {len(records)} job record(s) -> {out_csv}")
    return written


def inspect(cif_dir: Path, spec: str, components: Path) -> None:
    """Print one entry's characterization plus what this builder would do with it."""
    from dataset_curation.characterize_peptides import characterize_entry

    pdb, _, chains = spec.partition(":")
    wanted = {c.strip() for c in chains.split(",") if c.strip()}
    log(f"Indexing CCD from {components} ...")
    ccd = CCDLibrary(str(components))
    row = {"pdb_id": pdb.strip().upper(), "peptide_chains": ",".join(sorted(wanted)) or "",
           "all_chain_ids": "", "peptide_binding_partners": ""}
    entry = characterize_entry(row, cif_dir, ccd, require_targets=False)
    if entry.excluded_because:
        log(f"[{entry.pdb}] {entry.excluded_because}")
    for c in entry.chains:
        if wanted and c.chain not in wanted:
            continue
        log(f"[{c.name}] entity seq={c.entity_seq}")
        log(f"  category      : {c.category}")
        log(f"  single chain  : {c.foldable_as_single_chain}")
        if c.excluded_because:
            log(f"  excluded      : {c.excluded_because}")
        if c.duplicate_of:
            log(f"  duplicate of  : chain {c.duplicate_of}")
        if c.layout is None:
            continue
        for s in c.layout.segments:
            log(f"  segment       : {s.sequence}  positions={s.positions}")
            log(f"    mods        : {s.modifications or 'none'}")
        log(f"  ligands       : {[f'{l.comp_id}@{l.position}' for l in c.layout.ligands] or 'none'}")
        log(f"  split at      : {c.layout.split_junctions or 'none'}")
        log(f"  trimmed       : {sorted(c.layout.dropped_terminal) or 'none'}")
        log(f"  interior gap  : {sorted(c.layout.interior_gap) or 'none'}")
        log(f"  unattached    : {c.layout.unattached or 'none'}")
        log(f"  incomplete    : {c.incomplete_residues or 'none'}")
        log(f"  smiles frags  : {c.mmcif_fragments}")
        log(f"  requirements  : {c.bond_requirements() or 'none declared'}")
        for b in c.bonds:
            log(f"    {b.describe()}")


def main(argv=None):
    global DEBUG
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[3])
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding peptides_list.csv, "
                         "peptide_manifest.json, cofold_inputs/, cofold_outputs/, etc")
    ap.add_argument("input_csv", type=Path, nargs="?",
                    help="the curated entry list (default: data_dir/peptides_list.csv)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="build from a peptide_manifest.json instead of from mmCIFs; "
                         "the manifest is the whole input, no --cif-dir needed")
    ap.add_argument("-o", "--output_path", type=Path, default=None)
    ap.add_argument("--cif-dir", type=Path, default=None)
    ap.add_argument("--components", type=Path, default=Path("components.cif"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--msa", type=Path, default=None,
                    help="OPTIONAL. Protenix MSA store: one directory per alignment, each "
                         "holding pairing.a3m and non_pairing.a3m. Matched to a receptor "
                         "by the a3m's query sequence, not by the directory name. Without "
                         "it the configs name no alignment, which is a valid input -- "
                         "Protenix runs its own MSA server -- and is what both config "
                         "checks are run against. Written into the configs verbatim")
    ap.add_argument("--templates", type=Path, default=None,
                    help="OPTIONAL, and a SEPARATE directory from --msa, which is how "
                         "Protenix takes them. Holds the JSON templates "
                         "modules/msa_templates/build_gt_templates.py writes, one per receptor "
                         "chain. Written into the configs verbatim")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--inspect", metavar="PDB:CHAINS", default=None)
    args = ap.parse_args(argv)
    DEBUG = args.debug or bool(args.inspect)
    if args.input_csv is None:
        args.input_csv = input_path("peptides_list.csv", data_dir=args.data_dir,
                                    legacy=Path("peptides_list.csv"))
    if args.output_path is None:
        args.output_path = data_path("cofold_inputs", data_dir=args.data_dir,
                                     legacy=Path("./cofold_inputs"))
    manifest_out = data_path("peptide_manifest.json", data_dir=args.data_dir,
                             legacy=args.output_path / "peptide_manifest.json")
    if DEBUG:
        from dataset_curation import characterize_peptides as characterize_peptides
        characterize_peptides.DEBUG = True

    for label, path in (("--msa", args.msa), ("--templates", args.templates)):
        if path is not None and not path.is_dir():
            ap.error(f"{label} {path} is not a directory")

    if args.inspect:
        inspect(args.cif_dir or Path("."), args.inspect, args.components)
        return
    if not args.components.exists():
        ap.error(f"--components {args.components} not found")

    if args.manifest:
        if not args.manifest.exists():
            ap.error(f"--manifest {args.manifest} not found")
        total = build_from_manifest(args.manifest, args.output_path, args.components,
                                    args.only, msa=args.msa,
                                    templates=args.templates)
    else:
        if not args.input_csv or not args.input_csv.exists():
            ap.error("input_csv required (or use --manifest or --inspect PDB:CHAINS)")
        total = build_all(args.input_csv, args.cif_dir or args.input_csv.parent,
                          args.output_path, args.components, args.overwrite,
                          args.only, msa=args.msa, templates=args.templates,
                          manifest_out=manifest_out)
    log("-" * 60)
    log(f"Done. Wrote {total} config file(s) under {args.output_path.resolve()}")


if __name__ == "__main__":
    sys.exit(main())
