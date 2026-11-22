#!/usr/bin/env python3
"""Point Protenix configs at precomputed MSAs and ground-truth templates.

Protenix is the one model of the four that takes its alignments and its templates from
**two separate directories**, so this takes two paths where the AF3 filler takes one:

    python3 modules/msa_templates/add_protenix_msa_templates.py \\
        --configs   <root>/processed_data/configs/Protenix \\
        --msa       /mnt/datastore/peptide_db/cofold_inputs/msas/mmcif_msa \\
        --templates /mnt/datastore/peptide_db/cofold_inputs/gt_templates \\
        --manifest  <root>/processed_data/peptide_manifest.json \\
        --out       <root>/processed_data/configs/Protenix_filled

Three keys per protein chain, and all three are paths rather than inline data:

===================  ==========================================================
``pairedMsaPath``    ``<msa>/<dir>/pairing.a3m``
``unpairedMsaPath``  ``<msa>/<dir>/non_pairing.a3m``
``templatesPath``    ``<templates>/<PDB>_<auth chain>_as_<config chain>.json``
===================  ==========================================================

The peptide's own chains keep all three as the **empty string**, which is Protenix's
de-novo marker: the peptide is what the benchmark is asking the model to fold, so giving it
an alignment would be handing over part of the answer. An empty string and an absent key
are not the same thing here -- `runner/msa_search.py::need_msa_search` treats a missing
path as "go and search", so the key has to be present and empty.

**The MSA store is keyed by sequence, not by entry.** Its directories are named
``<PDB>_<n>`` after whichever entry first produced them, and a receptor that appears in
several entries resolves to one directory: in the v8 tree, 24HS chains A, B and C all point
at ``24HR_1``. Reading the name would therefore be wrong for most chains. What is read
instead is the **query sequence**, which is the first record of the ``.a3m`` file, so a
lookup needs only the sequence the config asks for. That is the same rule
``add_af3_msa_templates.py`` uses for AF3's store, for the same reason.

Templates are keyed the other way, by ``(PDB, auth chain)``, because a template *is* one
particular deposited chain rather than a property of a sequence. The auth chain comes from
the manifest's ``target_chains``, paired against the config's receptor chain ids in order
-- which is the order the builder wrote them in, so the pairing is by construction rather
than by a guess. ``build_gt_templates.py`` writes the files this reads and verifies that
pairing against ``_entity_poly`` while it does.

Paths are written into the configs **verbatim**, so pass them as the machine that runs
Protenix will see them, not as they look here.

deps: none
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: The three keys that carry alignment and template information on a Protenix
#: ``proteinChain``. Named once: a chain is "filled" when all three are set, and the
#: peptide's de-novo marker is all three present and empty.
MSA_KEYS = ("pairedMsaPath", "unpairedMsaPath", "templatesPath")

#: What Protenix's MSA store calls the two files inside each directory.
PAIRED_NAME = "pairing.a3m"
UNPAIRED_NAME = "non_pairing.a3m"

#: How ``build_gt_templates.py`` names what it writes. Kept in step with it by hand; a
#: mismatch shows up as "no template" on every chain rather than as a wrong template.
TEMPLATE_NAME = "{pdb}_{auth}_as_{cid}.json"


def query_sequence(a3m: Path) -> str:
    """The query sequence of an ``.a3m``: the first record, minus its insertions.

    An a3m writes insertions relative to the query in lower case and deletions as ``-``, so
    the query line itself is the upper-case letters. Stripping both is what makes a
    comparison against the config's plain sequence meaningful.

    Returns ``""`` for a file that is empty or has no record, which the caller treats as
    "this directory tells me nothing" rather than as an error -- a store assembled by hand
    or copied in pieces should degrade to a miss, not to a crash.
    """
    try:
        with a3m.open() as fh:
            first = False
            out: list[str] = []
            for line in fh:
                if line.startswith(">"):
                    if first:
                        break
                    first = True
                    continue
                if first:
                    out.append(line.strip())
    except OSError:
        return ""
    return "".join(c for c in "".join(out) if c.isupper())


def scan_store(store: Path) -> dict:
    """``{query sequence: directory name}`` for a Protenix MSA store.

    Built by reading each directory's own ``.a3m`` rather than from an index file, so a
    store assembled by hand still resolves. A sequence appearing under two directory names
    keeps the first in sorted order and is reported by the caller, because two alignments
    for one sequence is a fact about the store worth knowing.
    """
    found: dict = {}
    clashes: dict = {}
    for folder in sorted(p for p in store.iterdir() if p.is_dir()):
        seq = query_sequence(folder / PAIRED_NAME) or query_sequence(folder / UNPAIRED_NAME)
        if not seq:
            continue
        if seq in found and found[seq] != folder.name:
            clashes.setdefault(seq, [found[seq]]).append(folder.name)
            continue
        found[seq] = folder.name
    if clashes:
        print(f"  [warn] {len(clashes)} sequence(s) appear under more than one directory; "
              f"keeping the first: "
              + ", ".join(f"{v[0]} (also {', '.join(v[1:])})" for v in list(clashes.values())[:3]),
              file=sys.stderr)
    return found


def attach(config: list, pdb: str, n_peptide: int, *,
           msa: str = "", index: dict | None = None,
           templates: str = "", target_chains: list | None = None) -> tuple:
    """Fill one Protenix config in place. Returns ``(filled, missing, kept)``.

    ``config`` is the parsed file, which Protenix writes as a **list** of one job.
    ``n_peptide`` is how many leading ``proteinChain`` entries belong to the peptide; the
    builder writes them first, so the count names them. For the ``smiles`` encoding the
    whole peptide is a ligand and ``n_peptide`` is 0, which makes every protein chain a
    receptor -- which is correct for that encoding and is why the caller passes it rather
    than this function guessing.

    ``filled`` counts receptor chains this run pointed at something; ``kept`` names the
    ones it could not match but which already carried a path, left exactly as they were;
    ``missing`` names the ones with nothing either way. Only ``missing`` is a gap. The three
    are separate because collapsing the middle into ``missing`` reads as damage: run against
    a partial store, this reported 549 "missing" configs it had not altered at all.

    **Nothing here overwrites a path with an empty one** -- the no-match branches use
    ``setdefault``, so a store that does not hold a sequence leaves that chain alone.
    """
    index = index or {}
    targets = list(target_chains or [])
    proteins = [item["proteinChain"] for entry in config
                for item in entry.get("sequences", []) if item.get("proteinChain")]

    # the peptide's own chains: present and empty, which is the de-novo marker
    for chain in proteins[:n_peptide]:
        for key in MSA_KEYS:
            chain[key] = ""

    filled, missing, kept = 0, [], []
    receptors = proteins[n_peptide:]
    for i, chain in enumerate(receptors):
        cid = (chain.get("id") or [""])[0]
        # What this chain already points at, before anything is written. The three states
        # below are different and used to be reported as one: a chain this run filled, a
        # chain it could not match but that already had a perfectly good path, and a chain
        # with nothing either way. Only the third is a gap. Collapsing the middle one into
        # "missing" is what made a run over a partial store look like it had damaged 549
        # configs when it had changed none of them -- `setdefault` below never overwrites.
        had_before = any(chain.get(k) for k in MSA_KEYS)
        got = False
        if msa:
            folder = index.get(chain.get("sequence", ""))
            if folder:
                chain["pairedMsaPath"] = f"{msa}/{folder}/{PAIRED_NAME}"
                chain["unpairedMsaPath"] = f"{msa}/{folder}/{UNPAIRED_NAME}"
                got = True
            else:
                chain.setdefault("pairedMsaPath", "")
                chain.setdefault("unpairedMsaPath", "")
        if templates and i < len(targets):
            chain["templatesPath"] = f"{templates}/" + TEMPLATE_NAME.format(
                pdb=pdb.upper(), auth=targets[i], cid=cid)
            got = True
        elif templates:
            chain.setdefault("templatesPath", "")
        if got:
            filled += 1
        elif had_before:
            kept.append(str(cid))
        else:
            missing.append(str(cid))
    return filled, missing, kept


def peptide_entity_counts(manifest: Path) -> dict:
    """``{"PDB_CHAIN": number of leading protein chains that are the peptide}``."""
    return {f'{r["pdb"]}_{r["chain"]}': len(r["build"]["segments"])
            for r in json.loads(manifest.read_text()) if r.get("build")}


def target_chains(manifest: Path) -> dict:
    """``{"PDB_CHAIN": [auth chain, ...]}``, in the order the builder declared them."""
    return {f'{r["pdb"]}_{r["chain"]}': list(r.get("target_chains") or [])
            for r in json.loads(manifest.read_text())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, required=True,
                    help="directory of Protenix configs from build_configs_protenix.py")
    ap.add_argument("--msa", type=Path, default=None,
                    help="Protenix MSA store: one directory per alignment, each holding "
                         f"{PAIRED_NAME} and {UNPAIRED_NAME}")
    ap.add_argument("--templates", type=Path, default=None,
                    help="directory of Protenix JSON templates from build_gt_templates.py")
    ap.add_argument("--manifest", type=Path, required=True,
                    help="peptide_manifest.json the configs were built from")
    ap.add_argument("--out", type=Path, required=True, help="where to write the filled configs")
    ap.add_argument("--remote-msa-dir", default=None,
                    help="the path the MSA store will have on the machine that RUNS the "
                         "model, written into the configs instead of --msa. The store has "
                         "to be readable here to match a receptor to its alignment by "
                         "query sequence, and is almost never at the same path there: "
                         "without this the configs come out pointing at your laptop. "
                         "build_gt_templates.py's --remote-dir is the same idea")
    ap.add_argument("--remote-templates-dir", default=None,
                    help="likewise for --templates")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB")
    args = ap.parse_args(argv)

    if args.msa is None and args.templates is None:
        return ap.error("nothing to add: pass --msa, --templates, or both")
    for label, path in (("--configs", args.configs), ("--msa", args.msa),
                        ("--templates", args.templates)):
        if path is not None and not path.is_dir():
            return ap.error(f"{label} {path} is not a directory")

    # verbatim, not resolved: what you type is what Protenix gets, which is the only
    # behaviour that lets a relative path stay relative. --remote-*-dir overrides it for
    # the common case where the store is read here and read again somewhere else at a
    # different path; the store still has to be readable HERE, because matching a receptor
    # to its alignment means reading the query sequence out of each .a3m.
    msa_text = (args.remote_msa_dir or str(args.msa)).rstrip("/") if args.msa else ""
    tpl_text = (args.remote_templates_dir
                or str(args.templates)).rstrip("/") if args.templates else ""
    index = scan_store(args.msa) if args.msa else {}
    if args.msa:
        print(f"MSA store {args.msa}: {len(index)} distinct query sequence(s)")

    n_peptide = peptide_entity_counts(args.manifest)
    targets = target_chains(args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)

    written = complete = 0
    gaps: list[str] = []
    untouched = 0
    for path in sorted(args.configs.glob("*_Protenix.json")):
        parts = path.stem.split("_")
        pdb, chain = parts[0], parts[1]
        encoding = parts[2] if len(parts) > 2 else "seq"
        if args.only and pdb.upper() not in {o.upper() for o in args.only}:
            continue
        config = json.loads(path.read_text())
        # the smiles encoding carries the whole peptide as a ligand, so it owns no protein
        # chain and every protein chain in the file is a receptor
        n = 0 if encoding == "smiles" else n_peptide.get(f"{pdb}_{chain}", 0)
        filled, missing, kept = attach(config, pdb, n, msa=msa_text, index=index,
                                       templates=tpl_text,
                                       target_chains=targets.get(f"{pdb}_{chain}"))
        (args.out / path.name).write_text(json.dumps(config, indent=4) + "\n")
        written += 1
        if kept:
            untouched += len(kept)
        if missing:
            gaps.append(f"{path.stem}: {', '.join(missing)}")
        else:
            complete += 1

    print(f"wrote {written} config(s) -> {args.out}")
    print(f"  {complete} have every receptor chain pointed at something")
    if untouched:
        print(f"  {untouched} receptor chain(s) were already pointed at something this "
              f"store does not hold, and were left exactly as they were -- not a gap")
    if gaps:
        print(f"  {len(gaps)} have a receptor chain with NO path at all, before or after:")
        for line in gaps[:20]:
            print(f"    {line}")
        if len(gaps) > 20:
            print(f"    ... and {len(gaps) - 20} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
