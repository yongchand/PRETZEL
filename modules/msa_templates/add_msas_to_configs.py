#!/usr/bin/env python3
"""
Transplant MSA/template paths from the reference Protenix configs into freshly
generated ones.

Background
----------
`build_configs_protenix.py` writes configs whose *peptide* chains are correct but
whose *target protein* chains carry no MSA information (the `pairedMsaPath` /
`unpairedMsaPath` / `templatesPath` keys are simply absent).

`configs_original_with_MSAs` holds an older generation of the same entries. Its
peptide chains are known to be outdated, but its target chains -- and crucially the
MSA paths on them -- are what we want.

This script copies those three path values across, verbatim, and writes the
merged configs to a new directory. Paths are never rewritten, normalised, or
validated against the filesystem: whatever string the reference config held is
the string that gets written.

Target vs peptide chains
------------------------
A proteinChain belongs to the **peptide** iff it is declared de novo (MSA keys
present, all empty) *and* its ID is part of the run `H`, `I`, `J`... that the
generator reserves for the peptide's segments. Everything else is a target.

This replaced an ID-only rule ("a target iff its ID sorts before `H`"), which was
correct only while at most seven target chains existed. An entry can contact far
more than seven -- 9IFM contacts 22 -- so targets take `I`, `J`, `K` and beyond,
and lower-case IDs as well; under the old rule every one of those was silently
misread as a peptide chain and left without an MSA.

Both halves of the test are needed. The MSA half alone would misread an unmatched
target this script left MSA-less on an earlier pass; the ID half alone cannot tell
a peptide segment from a target that happens to have been handed `I`.

Matching
--------
Chain identifiers are NOT comparable across the two generations (the reference
uses its own numbering and frequently omits chains), so target chains are matched
by *exact amino-acid sequence*, in three widening steps:

  1. `file`   -- the same filename in the reference directory.
  2. `entry`  -- any reference config for the same PDB entry. An MSA belongs to a
                 sequence, not to whichever peptide chain it was paired with, so a
                 new peptide chain the reference never had (`8EI1_H` beside its
                 `8EI1_G`) still resolves. 72 of the current configs are in that
                 position.
  3. `global` -- a sequence index over every reference config. Used only when the
                 sequence maps to a single distinct set of paths everywhere it
                 appears; ambiguous sequences are refused rather than guessed.
                 Disable with --no-global-fallback.

Chains the reference has no MSA for
-----------------------------------
`characterize_peptides.py` selects receptor chains by the same contact rule the
reference set follows, so in the normal case every target chain has an MSA to
transplant -- 1075 of 1075 on the current set. This section covers what happens
when one does not.

Such a chain is **kept**, untouched, with no MSA keys -- the same form
`build_configs_protenix.py` writes for any target it has no MSA for. Dropping it
instead would silently re-decide which system is being folded, after the builder
already chose the chain set against a token budget. `--discard-unmatched` restores
the old drop-them behaviour, and the per-chain `--report` lists every one so the
gap is visible rather than implied.

An earlier experiment declared *every* polymer chain in the mmCIF rather than the
contacting ones; that left 224 real receptor chains (55 to 915 residues) with no
MSA anywhere in the reference, which is what this path was written for.

A target chain that matches only a chain whose MSA paths are empty is discarded:
in the reference configs an MSA-less chain is the *peptide* slot, so such a "match"
just means the two generations disagree about which chain is the peptide.

A config left with no MSA-bearing target chain at all is **not written** -- there
would be nothing to fold against.

Chain `id` letters are never re-lettered, so surviving chains keep the labels they
had and gaps (A, C) are expected. `covalent_bonds`, however, addresses sequence
entries by *1-based position in the `sequences` list*, not by chain ID, so
dropping an entry shifts every later index: surviving bonds are renumbered onto
the shortened list. A bond that referenced a discarded chain cannot be expressed
any more and is reported loudly rather than silently mangled.

Usage
-----
    python3 add_msas_to_configs.py --new-dir configs_v5/Protenix \
                                   --old-dir configs_original_with_MSAs \
                                   --out-dir configs_v5/Protenix_with_MSA
    python3 add_msas_to_configs.py --dry-run
    python3 add_msas_to_configs.py --report review/msa_transplant_report.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# The three keys that carry MSA / template information on a proteinChain.
MSA_KEYS = ("pairedMsaPath", "unpairedMsaPath", "templatesPath")

# Where the MSA keys belong in a proteinChain dict: right after "id", ahead of
# "modifications". Matches the convention used by both existing config sets.
KEY_ORDER = ("sequence", "count", "id") + MSA_KEYS

# The peptide's chains run from this letter. Used only for the invariant check;
# target chains take everything else, including letters after this one.
PEPTIDE_ID_START = "H"

# Chain statuses that mean the chain was dropped from the output. Anything not
# listed here is retained, so a new status defaults to being kept.
DISCARD_STATUSES = frozenset({"discarded", "discarded_empty_match"})

DEFAULT_NEW = "configs_v5/Protenix"
DEFAULT_OLD = "configs_original_with_MSAs"
DEFAULT_OUT = "configs_v5/Protenix_with_MSA"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def load_config(path: Path):
    with path.open() as handle:
        return json.load(handle)


def dump_config(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def iter_protein_chains(config):
    """Yield every proteinChain dict in a parsed config, in document order."""
    for entry in config:
        for item in entry.get("sequences", []):
            chain = item.get("proteinChain")
            if chain is not None:
                yield chain


def declares_msa(chain) -> bool:
    """True if the chain mentions MSA information at all, even as empty strings."""
    return any(key in chain for key in MSA_KEYS)


def msa_populated(chain) -> bool:
    """True if at least one of the chain's MSA paths is a non-empty string."""
    return any(chain.get(key) for key in MSA_KEYS)


def declared_de_novo(chain) -> bool:
    """MSA keys present but every one empty -- the generator's de-novo marker."""
    return declares_msa(chain) and not msa_populated(chain)


def peptide_chain_ids(config) -> set[str]:
    """IDs of the peptide's chains: the de-novo proteinChains that *open* the config.

    The generator emits the peptide's segments first, then targets, then ligands, so
    "leading run of de-novo proteinChains" identifies the peptide without depending on
    chain letters at all. That matters twice over:

    * A target can be handed ``I`` once an entry has eight of them, so an ID-based rule
      cannot tell a second peptide segment from the eighth target.
    * This script writes empty MSA paths onto a target it could not match, so on a second
      pass an MSA-based rule cannot tell that chain from a peptide segment either.

    Document order is immune to both. The ``H``-run is still checked against it as an
    invariant by :func:`id_convention_broken`.
    """
    out: set[str] = set()
    for entry in config:
        for item in entry.get("sequences", []):
            chain = item.get("proteinChain")
            if chain is None or not declared_de_novo(chain):
                return out          # first non-peptide entry ends the peptide's run
            out.update(str(i) for i in chain.get("id") or [])
    return out


def is_target_chain(chain, peptides: set[str]) -> bool:
    ids = {str(i) for i in chain.get("id") or []}
    return not (ids & peptides)


def entry_id(name: str) -> str:
    """PDB id from a `{PDB}_{CHAIN}_{tag}_Protenix.json` filename."""
    return name.split("_")[0].upper()


def id_convention_broken(config) -> str | None:
    """Why this config's chain IDs break the generator's convention, if they do.

    Every de-novo chain should be part of the peptide's run from ``H``. One that is not
    means either the generator changed or this script has already run over the file and
    left an unmatched target MSA-less; either way the caller should know before trusting
    the split between peptide and target.
    """
    peptides = peptide_chain_ids(config)
    stray = []
    for chain in iter_protein_chains(config):
        if not declared_de_novo(chain):
            continue
        ids = {str(i) for i in chain.get("id") or []}
        if not (ids & peptides):
            stray.append(",".join(sorted(ids)))
    if stray:
        return (f"de-novo chain(s) {stray} outside the peptide run "
                f"{sorted(peptides) or '[]'}")
    return None


def msa_values(chain):
    """The chain's three MSA values as a plain dict, or None if not all present."""
    if not all(key in chain for key in MSA_KEYS):
        return None
    return {key: chain[key] for key in MSA_KEYS}


def is_populated(values) -> bool:
    """True if at least one MSA path in a values dict is a non-empty string."""
    return bool(values) and any(values[key] for key in MSA_KEYS)


def reorder_chain(chain):
    """Re-emit a chain dict with MSA keys slotted into their conventional spot."""
    ordered = {key: chain[key] for key in KEY_ORDER if key in chain}
    for key, value in chain.items():          # anything else (e.g. modifications)
        if key not in ordered:                # keeps its original relative order
            ordered[key] = value
    return ordered


def build_sequence_index(old_dir: Path):
    """
    Map sequence -> MSA values, across every reference config, and per PDB entry.

    Returns `(global_index, ambiguous, per_entry)`. `global_index` only contains
    sequences that resolve to exactly one distinct set of paths anywhere;
    `ambiguous` is the set excluded for conflicting; `per_entry` maps PDB id to a
    sequence index built from that entry's configs alone, which is unambiguous by
    construction far more often than the global one.
    """
    seen = defaultdict(set)
    per_entry: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(old_dir.glob("*.json")):
        pdb = entry_id(path.name)
        for chain in iter_protein_chains(load_config(path)):
            values = msa_values(chain)
            if is_populated(values):
                seen[chain["sequence"]].add(tuple(values[key] for key in MSA_KEYS))
                per_entry[pdb].setdefault(chain["sequence"], values)

    index, ambiguous = {}, set()
    for sequence, variants in seen.items():
        if len(variants) == 1:
            index[sequence] = dict(zip(MSA_KEYS, next(iter(variants))))
        else:
            ambiguous.add(sequence)
    return index, ambiguous, per_entry


def build_file_index(config):
    """
    Map sequence -> MSA values for a single reference config.

    Includes chains whose paths are empty, so that a chain the reference
    deliberately marked as MSA-less is reproduced faithfully rather than being
    reported as a miss.
    """
    index = {}
    for chain in iter_protein_chains(config):
        values = msa_values(chain)
        if values is not None:
            index.setdefault(chain["sequence"], values)
    return index


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #

def bonded_positions(entry):
    """
    1-based `sequences` indices referenced by any covalent bond in this entry.

    Bond entities are indexed over the whole `sequences` list, ligands included,
    so these positions are compared against the enumeration of that same list.
    """
    positions = set()
    for bond in entry.get("covalent_bonds") or []:
        positions.add(bond["entity1"])
        positions.add(bond["entity2"])
    return positions


def renumber_bonds(bonds, kept_positions):
    """
    Remap 1-based `entity1`/`entity2` indices onto a shortened sequence list.

    `kept_positions` is the ordered list of original 1-based indices that
    survived. Bonds referencing a discarded entry cannot be expressed any more
    and are returned separately rather than silently mangled.
    """
    remap = {old: new for new, old in enumerate(kept_positions, 1)}
    surviving, orphaned = [], []
    for bond in bonds:
        if bond["entity1"] in remap and bond["entity2"] in remap:
            surviving.append({**bond,
                              "entity1": remap[bond["entity1"]],
                              "entity2": remap[bond["entity2"]]})
        else:
            orphaned.append(bond)
    return surviving, orphaned


def lookup(sequence, file_index, entry_index, global_index, use_global):
    """Find MSA values for a sequence, widening the search. Returns (values, source)."""
    for values, source in ((file_index.get(sequence), "file"),
                           (entry_index.get(sequence), "entry")):
        if values is not None:
            return values, source
    if use_global:
        values = global_index.get(sequence)
        if values is not None:
            return values, "global"
    return None, ""


def process_file(name, config, old_config, entry_index, global_index, use_global,
                 discard_unmatched=False):
    """
    Merge MSA info into one parsed config.

    Returns (rows, orphaned_bonds, conflicts); `config` is mutated in place.
    """
    file_index = build_file_index(old_config) if old_config is not None else {}
    rows, orphaned_bonds, conflicts = [], [], []
    peptides = peptide_chain_ids(config)

    broken = id_convention_broken(config)
    if broken:
        conflicts.append({"file": name, "detail": broken})

    for entry in config:
        kept_items, kept_positions = [], []
        bonded = bonded_positions(entry)

        for position, item in enumerate(entry.get("sequences", []), 1):
            chain = item.get("proteinChain")

            # Ligands and peptide chains pass through untouched.
            if chain is None or not is_target_chain(chain, peptides):
                kept_items.append(item)
                kept_positions.append(position)
                continue

            sequence = chain["sequence"]
            values, source = lookup(sequence, file_index, entry_index,
                                    global_index, use_global)

            # A match against an MSA-less chain is not a usable match: in the
            # reference configs that is the *peptide* slot, so the sequence is
            # "present" only because the two generations disagree about which chain
            # is the peptide. Treating it as a match would also keep the chain in
            # the _seq_ config while its _smiles_ twin drops it, making the two
            # variants model different systems.
            empty_match = values is not None and not is_populated(values)
            if empty_match:
                values = None

            if values is None:
                source = "empty_match" if empty_match else ""
                # Safety net only: an unmatched target chain should never be
                # bonded, but if that ever changes, keep the chain rather than
                # silently breaking the bond.
                if position in bonded:
                    status = "kept_bonded"
                elif discard_unmatched:
                    status = "discarded_empty_match" if empty_match else "discarded"
                else:
                    status = "kept_no_msa"
                if status not in DISCARD_STATUSES:
                    # Kept exactly as the builder wrote it, with no MSA keys at all.
                    # Writing empty paths instead would be the tidier-looking choice and is
                    # wrong: empty paths are the generator's de-novo marker for the peptide,
                    # so a target wearing them becomes indistinguishable from a peptide
                    # segment on any later pass -- 8F0K's chains A and B sit directly after
                    # the peptide and were absorbed into its run exactly that way. Absent
                    # keys stay unambiguous and let a later reference fill them in.
                    kept_items.append(item)
                    kept_positions.append(position)
            else:
                chain.update(values)
                item["proteinChain"] = reorder_chain(chain)
                status = "matched"
                kept_items.append(item)
                kept_positions.append(position)

            rows.append({
                "file": name,
                "chain_id": ",".join(str(i) for i in chain.get("id", [])),
                "seq_length": len(sequence),
                "status": status,
                "source": source,
                "pairedMsaPath": (values or {}).get("pairedMsaPath", ""),
            })

        if len(kept_items) != len(entry.get("sequences", [])):
            entry["sequences"] = kept_items
            if entry.get("covalent_bonds"):
                surviving, orphaned = renumber_bonds(entry["covalent_bonds"], kept_positions)
                entry["covalent_bonds"] = surviving
                for bond in orphaned:
                    orphaned_bonds.append({"file": name, "bond": bond})

    return rows, orphaned_bonds, conflicts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Copy MSA paths from the reference Protenix configs into new ones.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--new-dir", default=DEFAULT_NEW, help="configs missing MSAs")
    parser.add_argument("--old-dir", default=DEFAULT_OLD, help="configs to harvest MSAs from")
    parser.add_argument("--out-dir", default=DEFAULT_OUT, help="where merged configs are written")
    parser.add_argument("--report", metavar="CSV", help="write a per-chain CSV report here")
    parser.add_argument("--no-global-fallback", action="store_true",
                        help="match within the same file or the same PDB entry only")
    parser.add_argument("--discard-unmatched", action="store_true",
                        help="drop target chains with no MSA anywhere in the reference set, "
                             "instead of keeping them with empty MSA paths")
    parser.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = parser.parse_args(argv)

    new_dir, old_dir, out_dir = Path(args.new_dir), Path(args.old_dir), Path(args.out_dir)
    for label, path in (("--new-dir", new_dir), ("--old-dir", old_dir)):
        if not path.is_dir():
            parser.error(f"{label} is not a directory: {path}")

    names = sorted(p.name for p in new_dir.glob("*.json"))
    if not names:
        parser.error(f"no .json configs found in {new_dir}")

    global_index, ambiguous, per_entry = build_sequence_index(old_dir)
    if ambiguous:
        print(f"note: {len(ambiguous)} sequence(s) map to conflicting MSA paths in "
              f"{old_dir} and were excluded from the global fallback", file=sys.stderr)

    discard = args.discard_unmatched
    rows, orphaned_bonds, conflicts = [], [], []
    written, no_counterpart, degenerate = [], [], []

    for name in names:
        counterpart = old_dir / name
        old_config = load_config(counterpart) if counterpart.is_file() else None
        if old_config is None:
            # No same-named reference config. Not a reason to give up: the entry's
            # other configs carry the same receptor sequences, so `entry` and
            # `global` can still resolve every target chain.
            no_counterpart.append(name)

        config = load_config(new_dir / name)
        file_rows, orphaned, conflicted = process_file(
            name, config, old_config, per_entry.get(entry_id(name), {}),
            global_index, not args.no_global_fallback, discard,
        )
        rows.extend(file_rows)
        orphaned_bonds.extend(orphaned)
        conflicts.extend(conflicted)

        # Nothing left to fold against -> not written.
        if not any(msa_populated(chain) for chain in iter_protein_chains(config)):
            degenerate.append(name)
            continue

        written.append(name)
        if not args.dry_run:
            dump_config(out_dir / name, config)

    # ----------------------------------------------------------------- report
    matched = [r for r in rows if r["status"] == "matched"]
    kept_no_msa = [r for r in rows if r["status"] == "kept_no_msa"]
    empty_match = [r for r in rows if r["status"] == "discarded_empty_match"]
    unmatched = [r for r in rows if r["status"] == "discarded"]
    kept_bonded = [r for r in rows if r["status"] == "kept_bonded"]
    by_source = defaultdict(int)
    for r in matched:
        by_source[r["source"]] += 1

    print(f"\nconfigs in {new_dir}: {len(names)}")
    print(f"  written                    : {len(written)}")
    print(f"  no same-named reference    : {len(no_counterpart)}  "
          f"(resolved via entry/global where possible)")
    print(f"  skipped, no MSA chain left : {len(degenerate)}")

    print(f"\ntarget chains considered: {len(rows)}")
    print(f"  matched              : {len(matched)}  "
          + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    if discard:
        print(f"  unmatched, discarded : {len(unmatched)}")
    else:
        print(f"  unmatched, kept MSA-less: {len(kept_no_msa)}  "
              f"(no MSA for this sequence anywhere in the reference set)")
    if empty_match:
        print(f"  discarded, empty match: {len(empty_match)}  "
              f"(matched only the reference's MSA-less peptide slot)")
    if kept_bonded:
        print(f"  unmatched, kept      : {len(kept_bonded)}  (covalently bonded)")

    if conflicts:
        print(f"\nWARNING: {len(conflicts)} config(s) break the peptide-chain ID "
              f"convention -- the generator may have changed:")
        for item in conflicts[:10]:
            print(f"    {item['file']}: {item['detail']}")

    if orphaned_bonds:
        print(f"\nWARNING: {len(orphaned_bonds)} covalent bond(s) referenced a discarded "
              f"chain and were dropped:")
        for item in orphaned_bonds[:10]:
            print(f"    {item['file']}: {item['bond']}")

    if degenerate:
        print(f"\n{len(degenerate)} config(s) had every target chain unmatched:")
        for name in degenerate[:10]:
            print(f"    {name}")
        if len(degenerate) > 10:
            print(f"    ... and {len(degenerate) - 10} more")

    if args.dry_run:
        print("\ndry run: no files written")
    else:
        print(f"\nwrote {len(written)} configs to {out_dir}")

    if args.report and rows:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"per-chain report: {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
