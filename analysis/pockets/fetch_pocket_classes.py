#!/usr/bin/env python3
"""
fetch_pocket_classes.py -- what protein each benchmark pocket belongs to.

    python3 fetch_pocket_classes.py \
        --pockets /path/peptide_benchmark_work/pocket_characterization

Run this on a machine with internet access. It writes ``pocket_classes.tsv`` (one row per
system) and caches the raw API response in ``pocket_classes_raw.json`` so a re-run, or a
run of the plotting script on a machine with no network, needs no second fetch.

Why the pocket chain and not the entry
--------------------------------------
The obvious thing is to annotate the PDB *entry*, and it is wrong here. A pocket in this
analysis is **one chain** -- PXMeter's primary chain, the single chain that contributed the
most CA atoms inside 10 A -- and 95 of the systems have receptor CA that close on more than
one declared target chain. An entry-level label would attribute the pocket to whichever
protein the depositor described first, which for a complex is frequently not the chain the
peptide actually sits on. So every lookup here is keyed on ``primary_chain`` from
``pockets.tsv``, resolved through the polymer entity that lists that ``auth_asym_id``.

Two labels, because they answer different questions
---------------------------------------------------
**Pfam family** is the label for the figure. RCSB returns a single Pfam accession for most
polymer entities, it is defined structurally, and it reads as a name a protein scientist
recognises ("Trypsin", "Subtilase family"). One label per chain is what a legend needs.

**A coarse functional class** is the secondary grouping, derived from GO. It is *not* the
raw GO terms, and it cannot be: RCSB returns a median of tens of GO terms per entity -- 51
for 10SB's PCSK9 chain -- and they mix all three GO aspects, so "molecular function",
"biological process" and "cellular component" arrive in one undifferentiated list. Colouring
by that directly would produce a legend with hundreds of entries, most of them locations
rather than functions.

So the reduction is explicit and stated rather than automatic:

1. Keep only GO terms in the **molecular function** aspect, decided by whether
   ``molecular_function`` appears in the term's own ``annotation_lineage``. This is what
   removes "lysosomal membrane" and "kidney development" from a list meant to say what a
   protein *does*.
2. Match the union of each chain's molecular-function terms and their ancestors against
   :data:`FUNCTION_CLASSES`, a small closed vocabulary of high-level GO molecular-function
   accessions, and take the **first match in that list's order** -- so the specific classes
   are tested before the general ones and "peptidase" wins over "hydrolase" for a protease.
3. A chain matching nothing is labelled ``other``, and one with no GO at all
   ``unannotated``. Neither is folded into a neighbouring class: a legend that shows how
   much is unclassified is honest, and one that hides it is not.

The vocabulary is a judgement call and the point of writing it out as data is that it can be
argued with and changed in one place. ``pocket_classes.tsv`` also carries the raw
``go_mf_ids`` per chain, so a different reduction can be built from the same fetch without
touching the network.

deps: requests
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import requests

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.pretzel_log import log  # noqa: E402

DATA_URL = "https://data.rcsb.org/graphql"

#: One request per this many entries. RCSB's GraphQL endpoint handles a few hundred entry
#: ids per call, but each entry drags its whole annotation list along -- tens of GO terms
#: per chain, each with a lineage -- so the response, not the request, is what limits this.
CHUNK = 40

#: The GO accession for the molecular-function root. A term is in that aspect when this
#: appears in its lineage.
GO_MOLECULAR_FUNCTION = "GO:0003674"

#: High-level GO molecular-function classes, **in priority order**: the first one whose
#: accession appears in a chain's molecular-function term set (or in those terms' lineages)
#: is the class assigned. Order is the whole content of the reduction -- a serine protease
#: carries "peptidase activity", "hydrolase activity" and "catalytic activity" all at once,
#: and only the order says which of those is the useful label.
#:
#: Specific enzyme families first, then receptors and transporters, then binding
#: activities, then the catch-all catalytic terms. A chain matching none is ``other``.
FUNCTION_CLASSES: Tuple[Tuple[str, str], ...] = (
    ("GO:0008233", "peptidase"),
    ("GO:0016301", "kinase"),
    ("GO:0016791", "phosphatase"),
    ("GO:0004518", "nuclease"),
    ("GO:0003924", "GTPase"),
    ("GO:0016853", "isomerase"),
    ("GO:0016874", "ligase"),
    ("GO:0004857", "enzyme inhibitor"),
    ("GO:0005125", "cytokine"),
    ("GO:0038023", "signaling receptor"),
    ("GO:0005216", "ion channel"),
    ("GO:0022857", "transporter"),
    ("GO:0003700", "transcription factor"),
    ("GO:0003677", "DNA binding"),
    ("GO:0003723", "RNA binding"),
    ("GO:0003823", "antigen binding"),
    ("GO:0005102", "receptor binding"),
    ("GO:0016491", "oxidoreductase"),
    ("GO:0016740", "transferase"),
    ("GO:0016787", "hydrolase (other)"),
    ("GO:0140096", "catalytic (other)"),
    ("GO:0005515", "protein binding"),
)

ENTRY_QUERY = """query($ids:[String!]!){entries(entry_ids:$ids){
  rcsb_id
  polymer_entities{
    rcsb_id
    rcsb_polymer_entity_container_identifiers{
      auth_asym_ids
      reference_sequence_identifiers{database_name database_accession}}
    rcsb_polymer_entity{pdbx_description}
    rcsb_polymer_entity_annotation{
      type annotation_id name
      annotation_lineage{id name}}}}}"""


def _post(payload: dict, tries: int = 5, timeout: int = 300) -> dict:
    """POST to the RCSB GraphQL endpoint and return the parsed body.

    Retries on transport errors with a widening pause. A GraphQL ``errors`` block is fatal
    rather than retried: it means the query is wrong, and four more identical attempts will
    be wrong in the same way.
    """
    last = None
    for attempt in range(tries):
        try:
            resp = requests.post(DATA_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            if body.get("errors"):
                raise RuntimeError("GraphQL error: " + str(body["errors"])[:300])
            return body
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001 - retried below, re-raised at the end
            last = exc
            if attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{DATA_URL} failed after {tries} attempts: {last}")


def fetch_entries(pdb_ids: Sequence[str]) -> Dict[str, dict]:
    """The polymer entities, with annotations, of every entry named."""
    out: Dict[str, dict] = {}
    ids = sorted({p.upper() for p in pdb_ids})
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i: i + CHUNK]
        body = _post({"query": ENTRY_QUERY, "variables": {"ids": chunk}})
        for entry in (body.get("data") or {}).get("entries") or []:
            out[entry["rcsb_id"].upper()] = entry
        log(f"  fetched {min(i + CHUNK, len(ids))}/{len(ids)} entries")
    missing = [p for p in ids if p not in out]
    if missing:
        log(f"  {len(missing)} entry(ies) returned nothing: {', '.join(missing[:8])}")
    return out


def entity_for_chain(entry: dict, auth_chain: str) -> Optional[dict]:
    """The polymer entity whose ``auth_asym_ids`` contains ``auth_chain``.

    Chain ids are compared case-sensitively. They have to be: an entry can carry both ``a``
    and ``A`` as distinct chains -- 8Q1N and 9BT3 in this set have a lowercase peptide chain
    -- and upper-casing to be safe would silently pick the wrong entity for those.
    """
    for pe in entry.get("polymer_entities") or []:
        ident = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        if auth_chain in (ident.get("auth_asym_ids") or []):
            return pe
    return None


def annotations_by_type(entity: dict) -> Dict[str, List[dict]]:
    """The entity's annotations, grouped by ``type`` (``Pfam``, ``InterPro``, ``GO``, ...)."""
    grouped: Dict[str, List[dict]] = {}
    for ann in entity.get("rcsb_polymer_entity_annotation") or []:
        grouped.setdefault(ann.get("type") or "", []).append(ann)
    return grouped


def molecular_function_terms(go_annotations: Sequence[dict]) -> Tuple[List[dict], Set[str]]:
    """The molecular-function GO terms, and the closure of their accessions and ancestors.

    A term is molecular-function when :data:`GO_MOLECULAR_FUNCTION` is in its lineage. The
    returned set holds each such term's own accession *and* every ancestor accession, which
    is what lets :func:`function_class` match a high-level class that the chain never
    carries directly -- a chain annotated only "serine-type endopeptidase activity" still
    matches "peptidase activity" through its lineage.
    """
    terms: List[dict] = []
    closure: Set[str] = set()
    for ann in go_annotations:
        lineage = ann.get("annotation_lineage") or []
        ids = {l.get("id") for l in lineage if l.get("id")}
        if GO_MOLECULAR_FUNCTION not in ids:
            continue
        terms.append(ann)
        acc = ann.get("annotation_id")
        if acc:
            closure.add(acc)
        closure |= {i for i in ids if i}
    return terms, closure


def function_class(closure: Set[str], had_go: bool) -> str:
    """The coarse functional class, first match in :data:`FUNCTION_CLASSES` order."""
    for acc, name in FUNCTION_CLASSES:
        if acc in closure:
            return name
    return "other" if had_go else "unannotated"


def build_rows(
    systems: Sequence[dict],
    entries: Dict[str, dict],
) -> Tuple[List[dict], Counter]:
    """One output row per system, plus a tally of why any of them came out unlabelled."""
    rows: List[dict] = []
    problems: Counter = Counter()

    for s in systems:
        sid, pdb, chain = s["sid"], s["pdb"].upper(), s["primary_chain"]
        row: dict = {"sid": sid, "pdb": pdb, "primary_chain": chain}

        entry = entries.get(pdb)
        if entry is None:
            problems["entry not returned by the API"] += 1
            row["function_class"] = "unannotated"
            rows.append(row)
            continue
        if not chain:
            problems["no primary chain (system has no pocket)"] += 1
            row["function_class"] = "unannotated"
            rows.append(row)
            continue

        entity = entity_for_chain(entry, chain)
        if entity is None:
            problems[f"chain not found in any polymer entity"] += 1
            row["function_class"] = "unannotated"
            rows.append(row)
            continue

        ident = entity.get("rcsb_polymer_entity_container_identifiers") or {}
        refs = ident.get("reference_sequence_identifiers") or []
        grouped = annotations_by_type(entity)
        pfam = grouped.get("Pfam") or []
        interpro = grouped.get("InterPro") or []
        go = grouped.get("GO") or []
        mf_terms, closure = molecular_function_terms(go)

        row.update({
            "entity_id": entity.get("rcsb_id", ""),
            "description": (entity.get("rcsb_polymer_entity") or {}).get(
                "pdbx_description", "") or "",
            "uniprot": ";".join(sorted({
                r["database_accession"] for r in refs
                if r.get("database_name") == "UniProt" and r.get("database_accession")
            })),
            "n_pfam": len(pfam),
            "pfam_id": ";".join(a["annotation_id"] for a in pfam),
            "pfam_name": ";".join((a.get("name") or "") for a in pfam),
            "n_interpro": len(interpro),
            "interpro_ids": ";".join(a["annotation_id"] for a in interpro),
            "n_go": len(go),
            "n_go_mf": len(mf_terms),
            "go_mf_ids": ";".join(a["annotation_id"] for a in mf_terms),
            "function_class": function_class(closure, had_go=bool(go)),
        })
        if not pfam:
            problems["no Pfam annotation"] += 1
        rows.append(row)
    return rows, problems


def read_systems(pockets_dir: Path) -> List[dict]:
    """``sid``, ``pdb`` and ``primary_chain`` for every system in ``pockets.tsv``."""
    path = pockets_dir / "pockets.tsv"
    with open(path, newline="") as fh:
        return [
            {"sid": r["sid"], "pdb": r["pdb"], "primary_chain": r["primary_chain"]}
            for r in csv.DictReader(fh, delimiter="\t")
        ]


COLUMNS = (
    "sid", "pdb", "primary_chain", "entity_id", "description", "uniprot",
    "function_class", "pfam_id", "pfam_name", "n_pfam",
    "n_interpro", "interpro_ids", "n_go", "n_go_mf", "go_mf_ids",
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pockets", required=True, type=Path,
                    help="the extract_pockets.py output directory, holding pockets.tsv")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: --pockets)")
    ap.add_argument("--cache", type=Path, default=None,
                    help="read the raw API response from here instead of fetching "
                         "(default: pocket_classes_raw.json beside the output, when it "
                         "exists and --refresh is not given)")
    ap.add_argument("--refresh", action="store_true",
                    help="fetch even when a cache is present. The PDB grows every week, so "
                         "a cached annotation can be stale")
    args = ap.parse_args(argv)
    out_dir = args.out or args.pockets

    systems = read_systems(args.pockets)
    log(f"{len(systems)} systems from {args.pockets / 'pockets.tsv'}")
    pdb_ids = sorted({s["pdb"].upper() for s in systems})
    log(f"  {len(pdb_ids)} distinct entries")

    cache_path = args.cache or (out_dir / "pocket_classes_raw.json")
    if cache_path.exists() and not args.refresh:
        log(f"reading cached API response from {cache_path}")
        cached = json.loads(cache_path.read_text())
        entries = cached["entries"]
        log(f"  cached {cached.get('fetched', '?')}, {len(entries)} entries")
        stale = [p for p in pdb_ids if p not in entries]
        if stale:
            raise SystemExit(
                f"the cache is missing {len(stale)} entry(ies) this run needs "
                f"({', '.join(stale[:6])}); re-run with --refresh"
            )
    else:
        log(f"fetching annotations from {DATA_URL}")
        entries = fetch_entries(pdb_ids)
        cache_path.write_text(json.dumps(
            {"fetched": date.today().isoformat(), "entries": entries}, indent=1))
        log(f"  cached raw response to {cache_path}")

    rows, problems = build_rows(systems, entries)

    path = out_dir / "pocket_classes.tsv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    log(f"wrote {path}  ({len(rows)} rows)")

    # ---- what the reader needs before colouring a figure by any of this ---------------
    log("")
    fam = Counter(r.get("pfam_name") or "(none)" for r in rows)
    log(f"Pfam families: {len([k for k in fam if k != '(none)'])} distinct over "
        f"{len(rows)} systems")
    multi = sum(1 for r in rows if (r.get("n_pfam") or 0) > 1)
    log(f"  {multi} system(s) carry more than one Pfam accession; the label joins them "
        f"with ';' rather than picking one")
    for name, k in fam.most_common(12):
        log(f"    {k:4d}  {name[:64]}")

    log("")
    cls = Counter(r.get("function_class", "") for r in rows)
    log(f"functional classes: {len(cls)} distinct")
    for name, k in cls.most_common():
        log(f"    {k:4d}  {name}")

    go = [r["n_go"] for r in rows if isinstance(r.get("n_go"), int)]
    mf = [r["n_go_mf"] for r in rows if isinstance(r.get("n_go_mf"), int)]
    if go:
        import statistics
        log("")
        log(f"GO terms per pocket chain: median {statistics.median(go):.0f} raw, "
            f"{statistics.median(mf):.0f} once restricted to molecular function")
        log("  which is why the raw terms are not the figure's legend")

    if problems:
        log("")
        log("systems that could not be fully labelled:")
        for why, k in problems.most_common():
            log(f"    {k:4d}  {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
