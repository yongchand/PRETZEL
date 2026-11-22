#!/usr/bin/env python3
"""Pull the MSAs and structural templates out of finished AlphaFold3 runs, to reuse.

Originally from https://github.com/google-deepmind/alphafold3/issues/318, rewritten to walk
a whole output tree and to store what it finds by *sequence* rather than by chain id.

AF3 writes its fully-resolved input back out as ``<job>/<job>_data.json``: the same config
it was given, with ``unpairedMsa``/``pairedMsa`` filled in and ``templates`` expanded to
inline mmCIF. That is the expensive part of a run -- the genetic search -- and it is a pure
function of the sequence, so it can be lifted out and handed to the next run.

**Keyed by sequence, not by chain.** The same receptor turns up under a different chain
letter in a different entry, and a chain letter means nothing outside the entry it came
from. Every file here is named for the SHA-256 of the sequence it belongs to, so a lookup
needs only the sequence a config asks for. Filenames use the first 16 hex characters; the
sequences themselves run to ~2000 residues, well past the 255-byte limit a filename has, so
the hash is the identifier and ``index.json`` records what each one stands for.

Layout, one directory per PDB entry as requested::

    af3_msa/
      index.json                       every sequence seen, its hash, and where
      10SB/
        <hash>.unpaired.a3m.gz
        <hash>.paired.a3m.gz
        <hash>.templates.json          the query/template index pairs
        <hash>.template0.cif.gz        one file per template hit

A sequence used by two different entries is written under both, which costs a little disk
and keeps each entry's directory self-contained -- upload the ones you need and nothing
dangles.

Everything is gzipped: AF3 reads ``.gz`` for both MSA and template paths, and these files
are large (a single receptor's paired MSA can be 20 MB uncompressed).

    python3 modules/msa_templates/extract_A3M_from_json.py \\
        --runs /data/peptide_benchmark_work/models_cofold_outputs_v7/AF3 \\
        --out  /data/peptide_benchmark_work/af3_msa

Then upload ``af3_msa/`` to the machine that will run AF3 and point
``modules/msa_templates/add_af3_msa_templates.py`` at it.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

#: how much of the sequence digest goes in a filename. 16 hex characters is 64 bits; the
#: benchmark has a few thousand distinct sequences, so a collision is not a real risk, and
#: `index.json` would show one as two different sequences under one hash.
HASH_CHARS = 16


def sequence_id(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()[:HASH_CHARS]


def write_gz(path: Path, text: str, overwrite: bool) -> bool:
    """Write ``text`` gzipped. Returns False when the file was already there."""
    if path.exists() and not overwrite:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write(text)
    return True


def extract_job(data_json: Path, out_root: Path, pdb: str,
                overwrite: bool, index: dict) -> tuple[int, int]:
    """Lift every protein chain's MSA and templates out of one ``*_data.json``."""
    payload = json.loads(data_json.read_text())
    msas = templates = 0

    for entity in payload.get("sequences", []):
        chain = entity.get("protein") or entity.get("rna")
        if chain is None:
            continue
        sequence = chain.get("sequence")
        if not sequence:
            continue
        sid = sequence_id(sequence)
        folder = out_root / pdb

        # An MSA of "" is AF3's way of saying "do not build one for this chain", which is a
        # real answer and worth keeping: replaying it is what stops the next run searching.
        for field, suffix in (("unpairedMsa", "unpaired"), ("pairedMsa", "paired")):
            text = chain.get(field)
            if text is None:
                continue
            if write_gz(folder / f"{sid}.{suffix}.a3m.gz", text, overwrite):
                msas += 1

        hits = chain.get("templates")
        if hits is not None:
            entries = []
            for i, hit in enumerate(hits):
                mmcif = hit.get("mmcif")
                if mmcif is None:
                    continue                       # already a path; nothing inline to save
                name = f"{sid}.template{i}.cif.gz"
                if write_gz(folder / name, mmcif, overwrite):
                    templates += 1
                entries.append({"mmcifName": name,
                                "queryIndices": hit.get("queryIndices"),
                                "templateIndices": hit.get("templateIndices")})
            # Written even when empty: "this chain was searched and had no template hit" is
            # different from "nobody looked", and only the first lets the next run skip it.
            path = folder / f"{sid}.templates.json"
            if not path.exists() or overwrite:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(entries, indent=2) + "\n")

        record = index.setdefault(sid, {"sequence": sequence, "length": len(sequence),
                                        "seen_in": []})
        where = f"{pdb}:{chain.get('id')}"
        if where not in record["seen_in"]:
            record["seen_in"].append(where)
    return msas, templates


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True,
                    help="AF3 output root: one directory per job, each with a *_data.json")
    ap.add_argument("--out", type=Path, required=True,
                    help="where to build the af3_msa store")
    ap.add_argument("--overwrite", action="store_true",
                    help="rewrite files that are already there (default: keep them, so a "
                         "second run over a bigger output tree is cheap)")
    ap.add_argument("--only", nargs="*", default=None, metavar="PDB",
                    help="limit to these PDB ids")
    args = ap.parse_args(argv)

    if not args.runs.is_dir():
        return ap.error(f"--runs {args.runs} is not a directory")

    found = sorted(args.runs.glob("*/*_data.json"))
    if not found:
        found = sorted(args.runs.glob("*_data.json"))
    if not found:
        print(f"no *_data.json under {args.runs}", file=sys.stderr)
        return 1

    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    msas = templates = 0
    for i, data_json in enumerate(found, 1):
        # <PDB>_<chain>_data.json, or the job directory's name when the file is bare
        stem = data_json.name[:-len("_data.json")]
        pdb = stem.split("_")[0].upper()
        if args.only and pdb not in {o.upper() for o in args.only}:
            continue
        try:
            m, t = extract_job(data_json, args.out, pdb, args.overwrite, index)
        except Exception as exc:                                    # noqa: BLE001
            print(f"  [{stem}] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        msas += m
        templates += t
        if i % 20 == 0 or i == len(found):
            print(f"  {i}/{len(found)} runs read, {msas} MSA file(s), "
                  f"{templates} template(s)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"\n{len(index)} distinct sequence(s) -> {args.out}  ({size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
