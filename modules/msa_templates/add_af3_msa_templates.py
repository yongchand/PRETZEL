#!/usr/bin/env python3
"""Fill AlphaFold3 configs with MSAs and templates saved from an earlier run.

Takes the plain configs ``build_configs_af3.py`` writes -- which name no MSA, so AF3 runs a
genetic search for every chain of every job -- and points each protein chain at the
alignment and templates ``extract_A3M_from_json.py`` lifted out of a finished run. The
search is the slow part of an AF3 job and it depends only on the sequence, so replaying it
is free and exact.

The lookup is by sequence, never by chain id: the store is keyed on the SHA-256 of the
sequence, so a receptor that appears as chain B in one entry and chain C in another finds
the same alignment either way.

**AF3 only skips the search when a chain has both MSAs set.** ``unpairedMsa`` and
``pairedMsa`` have to be given together, so a chain missing either one in the store is left
untouched and reported -- half-filling it would leave AF3 searching anyway while making the
config look complete.

``--msa`` goes into the written configs exactly as you type it, so run this where the store
will actually be read and the paths are right by construction. AF3 accepts an absolute path
or one relative to the config, and either works here.

    python3 modules/msa_templates/add_af3_msa_templates.py \\
        --configs  /mnt/datastore/peptide_db/configs_v8/AF3 \\
        --msa      /mnt/datastore/peptide_db/af3_msa \\
        --manifest /mnt/datastore/peptide_db/configs_v8/peptide_manifest.json \\
        --out      /mnt/datastore/peptide_db/configs_v8/AF3_with_msa
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HASH_CHARS = 16


def sequence_id(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()[:HASH_CHARS]


def scan_store(store: Path) -> dict:
    """``sequence hash -> the PDB folder holding it``, for sequences shared between entries.

    The store is laid out per entry so a directory can be uploaded on its own, but an
    alignment depends on nothing except the sequence. The same receptor turns up in several
    entries, and only one of them may have finished, so a hash missing from its own folder
    is still worth looking for elsewhere -- 26 receptor chains in the current benchmark are
    exactly that case. Built by scanning rather than from ``index.json`` so a store assembled
    by hand, or copied in pieces, still resolves.
    """
    found: dict = {}
    for folder in sorted(store.iterdir()):
        if not folder.is_dir():
            continue
        for path in folder.glob("*.unpaired.a3m.gz"):
            found.setdefault(path.name.split(".")[0], folder.name)
    return found


def fill_chain(chain: dict, pdb: str, store: Path, written_as: str,
               elsewhere: dict) -> tuple[bool, str]:
    """Point one protein chain at its saved MSA and templates.

    Returns ``(filled, note)``. ``filled`` is False when the store has nothing usable for
    this sequence, in which case the chain is left exactly as it was.
    """
    sequence = chain.get("sequence")
    if not sequence:
        return False, "no sequence"
    sid = sequence_id(sequence)
    folder = store / pdb
    if not (folder / f"{sid}.unpaired.a3m.gz").exists():
        borrowed = elsewhere.get(sid)
        if borrowed is None:
            return False, f"no saved MSA for {sid}"
        pdb, folder = borrowed, store / borrowed
    unpaired = folder / f"{sid}.unpaired.a3m.gz"
    paired = folder / f"{sid}.paired.a3m.gz"
    if not unpaired.exists() or not paired.exists():
        return False, f"no saved MSA for {sid}"

    chain["unpairedMsaPath"] = f"{written_as}/{pdb}/{unpaired.name}"
    chain["pairedMsaPath"] = f"{written_as}/{pdb}/{paired.name}"
    # Mutually exclusive with the *Path forms, so any inline copy has to go.
    chain.pop("unpairedMsa", None)
    chain.pop("pairedMsa", None)

    spec = folder / f"{sid}.templates.json"
    if spec.exists():
        hits = json.loads(spec.read_text())
        chain["templates"] = [
            {"mmcifPath": f"{written_as}/{pdb}/{h['mmcifName']}",
             "queryIndices": h["queryIndices"],
             "templateIndices": h["templateIndices"]}
            for h in hits
        ]
    return True, ""


def attach(payload: dict, pdb: str, store: Path, written_as: str,
           elsewhere: dict, n_peptide: int = 0) -> list:
    """Fill one AF3-format config in place. Returns the receptor chains left unfilled.

    The whole per-config transform, so the builders can do this at build time with
    ``--msa`` and this file can still do it afterwards to a written config set. One
    function either way, because two copies of it would eventually disagree about which
    chains are the peptide's.

    The peptide is the point of the benchmark and is meant to be folded de novo, so its
    chains get no alignment by design -- the v7 runs confirm AF3 finds nothing for them
    anyway. Saying so *explicitly* is what stops AF3 searching: an absent MSA means "go
    look", and only an empty one means "there is nothing to find". The builder writes a
    peptide's segments first, so ``n_peptide`` -- the manifest's segment count -- names them.
    """
    proteins = [e["protein"] for e in payload.get("sequences", []) if "protein" in e]
    for chain in proteins[:n_peptide]:
        chain["unpairedMsa"] = ""
        chain["pairedMsa"] = ""
        chain["templates"] = []
        chain.pop("unpairedMsaPath", None)
        chain.pop("pairedMsaPath", None)

    missing = []
    for chain in proteins[n_peptide:]:
        ok, note = fill_chain(chain, pdb, store, written_as, elsewhere)
        if not ok:
            missing.append(f"{chain.get('id')} ({note})")
    return missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, required=True,
                    help="directory of AF3 configs from build_configs_af3.py")
    ap.add_argument("--msa", type=Path, required=True,
                    help="the af3_msa store; written into the configs verbatim, so run "
                         "this where AF3 will read it")
    ap.add_argument("--out", type=Path, required=True,
                    help="where to write the filled configs")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="peptide_manifest.json the configs were built from. With it, the "
                         "peptide's own chains get an explicit empty MSA and no templates "
                         "instead of a lookup, so AF3 searches for nothing at all")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB")
    args = ap.parse_args(argv)

    for label, path in (("--configs", args.configs), ("--msa", args.msa)):
        if not path.is_dir():
            return ap.error(f"{label} {path} is not a directory")
    # Used verbatim rather than resolved: what you typed is what AF3 gets, which is the
    # only behaviour that lets a relative path stay relative.
    store = str(args.msa).rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)

    elsewhere = scan_store(args.msa)
    n_peptide: dict = {}
    if args.manifest:
        for row in json.loads(args.manifest.read_text()):
            if "build" in row:
                n_peptide[f"{row['pdb']}_{row['chain']}"] = len(row["build"]["segments"])

    written = complete = 0
    gaps: list[str] = []
    # Both models take AF3's input format, so both are filled by the same pass. The
    # suffix is stripped by name rather than by a character count: the HighFold3 patch on
    # the branch this builder came from used `config.name[:-len("_*3.json")]`, an
    # 8-character slice, where "_AF3.json" is 9 and "_HighFold3.json" is 15. `stem` is the
    # key into n_peptide, so the lookup missed, every peptide chain fell into the receptor
    # fill loop below, and 86 of 338 peptide segment sequences that ARE in the alignment
    # store would have had their deliberate empty MSA overwritten.
    SUFFIXES = ("_AF3.json", "_HighFold3.json")
    configs = sorted(c for suffix in SUFFIXES for c in args.configs.glob(f"*{suffix}"))
    for config in configs:
        suffix = next(x for x in SUFFIXES if config.name.endswith(x))
        stem = config.name[:-len(suffix)]
        pdb = stem.split("_")[0].upper()
        if args.only and pdb not in {o.upper() for o in args.only}:
            continue
        payload = json.loads(config.read_text())
        missing = attach(payload, pdb, args.msa, store, elsewhere,
                         n_peptide.get(stem, 0))
        (args.out / config.name).write_text(json.dumps(payload, indent=2) + "\n")
        written += 1
        if missing:
            gaps.append(f"{stem}: {', '.join(missing)}")
        else:
            complete += 1

    print(f"wrote {written} config(s) -> {args.out}")
    if args.manifest:
        print(f"  peptide chains set to an empty MSA in {len(n_peptide)} row(s) of the "
              f"manifest")
    print(f"  {complete} have every receptor filled; AF3 will run no search for those")
    if gaps:
        print(f"  {len(gaps)} still have a chain with no saved MSA, and AF3 will search for "
              f"it:")
        for line in gaps[:20]:
            print(f"    {line}")
        if len(gaps) > 20:
            print(f"    ... and {len(gaps) - 20} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
