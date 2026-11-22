#!/usr/bin/env python3
"""Fetch the RCSB metadata that the temporal reference set and the null pool need.

Run this on a machine with internet access; ``novelty_search.py`` then reads the two files
it writes and needs no network of its own.

It writes two tables.

``entry_split.tsv`` -- one row per PDB entry: the entry id and whether it was released
before or on/after the training cutoff.  ``novelty_search.py`` uses this to build the
reference set: a reference molecule stays only if at least one of the entries it was
deposited in is pre-cutoff, which is the same "was this visible when the model trained"
question the benchmark is built around.

``null_chain_classes.tsv`` -- one row per short protein chain in a post-cutoff entry, with
a class saying whether that chain is a re-determination of a protein that had already been
solved.  A re-determination is defined by identity, not by similarity: the chain's polymer
entity maps to a UniProt accession (the UniProt database's id for a protein sequence) that
already appears on at least one pre-cutoff entry.  Defining it that way matters, because
defining it by fingerprint similarity would mean selecting null members on the very
quantity the figure measures, and the comparison would be circular.

The cutoff, the date field and the comparison direction are all taken from
``find_peptides.py`` so the two halves of the pipeline cannot drift apart: an entry is
post-cutoff exactly when ``rcsb_accession_info.initial_release_date >= CUTOFF_DATE``, which
is the filter that selected the benchmark in the first place.

Usage::

    python3 dataset_curation/fetch_entry_classes.py --out-dir ~/peptide_benchmark_work

Both files carry a ``#`` header line recording the cutoff, the fetch date and the row
counts the API reported, because the PDB grows every week and a stale copy of either file
silently changes what the reference set contains.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import requests

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import log

# The benchmark's own cutoff, imported rather than restated so the two cannot disagree.
try:
    from dataset_curation.find_peptides import CUTOFF_DATE
except Exception:  # pragma: no cover - the repo root is not importable
    CUTOFF_DATE = "2023-06-01"

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_URL = "https://data.rcsb.org/graphql"

#: Sequence length bound for chains the null may draw from.  The benchmark spans 40-405
#: heavy atoms, which is roughly 5-55 residues; 80 leaves margin for chains whose assembled
#: molecule carries a covalently attached cap or linker on top of the polymer itself.
NULL_MAX_RESIDUES = 80

ACCESSION_ATTR = (
    "rcsb_polymer_entity_container_identifiers."
    "reference_sequence_identifiers.database_accession"
)




def _post(url: str, payload: dict, tries: int = 5, timeout: int = 300) -> dict:
    """POST and return the parsed body.

    A search that matches nothing comes back as HTTP 204 with an empty body rather than as
    JSON saying zero, so an empty body is translated into an empty result rather than
    retried -- retrying it would burn four more attempts and then abort a run over a batch
    that simply had no hits.
    """
    last = None
    for attempt in range(tries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            if resp.status_code == 204 or not resp.content.strip():
                return {"total_count": 0, "result_set": [], "facets": []}
            body = resp.json()
            if body.get("errors"):
                raise RuntimeError(str(body["errors"])[:300])
            return body
        except Exception as exc:  # noqa: BLE001 - retried below, re-raised at the end
            last = exc
            if attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{url} failed after {tries} attempts: {last}")


def _date_terminal(operator: str) -> dict:
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {
            "attribute": "rcsb_accession_info.initial_release_date",
            "operator": operator,
            "value": CUTOFF_DATE,
        },
    }


def _search_all(query: dict, return_type: str, rows: int = 10000) -> Tuple[List[str], int]:
    """Every identifier a search returns, plus the count the API reported.

    Paging is followed to the end and the two numbers are returned separately so the caller
    can refuse to write a short list.  A truncated list is the dangerous failure here: an
    entry missing from the post-cutoff side stays in the reference set without complaint.
    """

    def page(start: int) -> dict:
        return _post(
            SEARCH_URL,
            {
                "query": query,
                "return_type": return_type,
                "request_options": {
                    "paginate": {"start": start, "rows": rows},
                    "results_content_type": ["experimental"],
                    "sort": [
                        {
                            "sort_by": "rcsb_entry_info.deposited_atom_count",
                            "direction": "asc",
                        }
                    ],
                },
            },
        )

    first = page(0)
    total = int(first["total_count"])
    seen: Set[str] = set()
    start = 0
    while start < total:
        body = first if start == 0 else page(start)
        got = [hit["identifier"].upper() for hit in body.get("result_set") or []]
        if not got:
            break
        seen.update(got)
        start += len(got)
    return sorted(seen), total


def fetch_entry_split() -> Tuple[List[str], List[str]]:
    """Every PDB entry id, split at the cutoff.  Aborts unless the split is complete."""
    out: Dict[str, List[str]] = {}
    for name, operator in (("pre", "less"), ("post", "greater_or_equal")):
        ids, total = _search_all(_date_terminal(operator), "entry")
        log(f"[info] {name}-cutoff entries: collected {len(ids)}, API reported {total}")
        if len(ids) != total:
            raise SystemExit(
                f"[abort] {name}-cutoff: collected {len(ids)} ids but the API reported "
                f"{total}. Paging is incomplete and a short list would silently leave "
                f"entries in the reference set. Re-run."
            )
        out[name] = ids

    overlap = set(out["pre"]) & set(out["post"])
    if overlap:
        raise SystemExit(f"[abort] {len(overlap)} entries are on both sides of the cutoff")

    dated = _post(
        SEARCH_URL,
        {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_accession_info.initial_release_date",
                    "operator": "exists",
                },
            },
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": 0, "rows": 0},
                "results_content_type": ["experimental"],
            },
        },
    )["total_count"]
    if len(out["pre"]) + len(out["post"]) != int(dated):
        raise SystemExit(
            f"[abort] pre ({len(out['pre'])}) + post ({len(out['post'])}) does not equal "
            f"the {dated} entries that carry a release date"
        )
    log(f"[info] split verified: {len(out['pre'])} + {len(out['post'])} = {dated}")
    return out["pre"], out["post"]


def fetch_post_cutoff_short_chains() -> Dict[str, dict]:
    """Post-cutoff protein entities short enough to be a null candidate.

    Returned per entity id: its auth chain ids, its sequence length and its UniProt
    accessions.  Chains are the unit because the reference index keys molecules by
    ``(pdb_id, auth_chain)``, and because a peptide-receptor complex has a pre-cutoff
    UniProt on the receptor entity whatever the peptide is -- classifying whole entries
    would mark almost every complex a re-determination.
    """
    query = {
        "type": "group",
        "logical_operator": "and",
        "nodes": [
            _date_terminal("greater_or_equal"),
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_entity_polymer_type",
                    "operator": "exact_match",
                    "value": "Protein",
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_sample_sequence_length",
                    "operator": "less_or_equal",
                    "value": NULL_MAX_RESIDUES,
                },
            },
        ],
    }
    ids, total = _search_all(query, "polymer_entity")
    log(
        f"[info] post-cutoff protein entities <= {NULL_MAX_RESIDUES} residues: "
        f"collected {len(ids)}, API reported {total}"
    )
    if len(ids) != total:
        raise SystemExit(f"[abort] entity paging incomplete: {len(ids)} of {total}")

    gql = """query($ids:[String!]!){polymer_entities(entity_ids:$ids){
      rcsb_id
      entity_poly{rcsb_sample_sequence_length}
      rcsb_polymer_entity_container_identifiers{
        auth_asym_ids
        reference_sequence_identifiers{database_name database_accession}}}}"""

    entities: Dict[str, dict] = {}
    for i in range(0, len(ids), 150):
        chunk = ids[i : i + 150]
        body = _post(DATA_URL, {"query": gql, "variables": {"ids": chunk}})
        for ent in body["data"]["polymer_entities"] or []:
            ident = ent.get("rcsb_polymer_entity_container_identifiers") or {}
            refs = ident.get("reference_sequence_identifiers") or []
            poly = ent.get("entity_poly") or {}
            entities[ent["rcsb_id"]] = {
                "chains": [c.upper() for c in (ident.get("auth_asym_ids") or [])],
                "length": poly.get("rcsb_sample_sequence_length"),
                "uniprot": sorted(
                    {
                        r["database_accession"]
                        for r in refs
                        if r.get("database_name") == "UniProt" and r.get("database_accession")
                    }
                ),
            }
        log(f"[info]   entity metadata {min(i + 150, len(ids))}/{len(ids)}")
    return entities


def accessions_seen_pre_cutoff(accessions: Sequence[str]) -> Set[str]:
    """Which of these UniProt accessions already appear on a pre-cutoff entry.

    Asked with one faceted search per 100 accessions rather than one search each: the facet
    returns a per-accession count, so a single query settles a whole batch.
    """
    seen: Set[str] = set()
    accessions = sorted(set(accessions))
    for i in range(0, len(accessions), 100):
        batch = accessions[i : i + 100]
        body = _post(
            SEARCH_URL,
            {
                "query": {
                    "type": "group",
                    "logical_operator": "and",
                    "nodes": [
                        _date_terminal("less"),
                        {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": ACCESSION_ATTR,
                                "operator": "in",
                                "value": batch,
                            },
                        },
                    ],
                },
                "return_type": "polymer_entity",
                "request_options": {
                    "paginate": {"start": 0, "rows": 0},
                    "results_content_type": ["experimental"],
                    "facets": [
                        {
                            "name": "acc",
                            "aggregation_type": "terms",
                            "attribute": ACCESSION_ATTR,
                            "max_num_intervals": 1000,
                        }
                    ],
                },
            },
        )
        wanted = set(batch)
        for facet in body.get("facets") or []:
            for bucket in facet.get("buckets") or []:
                label = bucket.get("label")
                if label in wanted and int(bucket.get("population", 0)) > 0:
                    seen.add(label)
        log(f"[info]   uniprot lookback {min(i + 100, len(accessions))}/{len(accessions)}")
    return seen


def classify(entities: Dict[str, dict], seen_pre: Set[str]) -> List[Tuple[str, str, str, str]]:
    """``(pdb_id, auth_chain, class, detail)`` for every post-cutoff short protein chain."""
    rows: List[Tuple[str, str, str, str]] = []
    for entity_id, info in entities.items():
        pdb_id = entity_id.split("_")[0].upper()
        accs = info["uniprot"]
        if not accs:
            klass, detail = "post_no_uniprot", "no UniProt reference (synthetic or designed)"
        elif any(a in seen_pre for a in accs):
            hit = [a for a in accs if a in seen_pre]
            klass = "post_redetermination"
            detail = f"UniProt {','.join(hit[:3])} already on a pre-cutoff entry"
        else:
            klass = "post_new_protein"
            detail = f"UniProt {','.join(accs[:3])} first appears post-cutoff"
        for chain in info["chains"]:
            rows.append((pdb_id, chain, klass, detail))
    return rows


def write_entry_split(path: str, pre: Iterable[str], post: Iterable[str], stamp: str) -> None:
    pre, post = list(pre), list(post)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            f"# cutoff={CUTOFF_DATE} source=rcsb_web_service "
            f"field=rcsb_accession_info.initial_release_date "
            f"post_is='>= cutoff' fetched={stamp} n_pre={len(pre)} n_post={len(post)}\n"
        )
        fh.write("pdb_id\trelease_class\n")
        for pid in pre:
            fh.write(f"{pid}\tpre_cutoff\n")
        for pid in post:
            fh.write(f"{pid}\tpost_cutoff\n")


def write_chain_classes(path: str, rows: Sequence[Tuple[str, str, str, str]], stamp: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            f"# cutoff={CUTOFF_DATE} source=rcsb_web_service "
            f"max_residues={NULL_MAX_RESIDUES} fetched={stamp} "
            f"n_chains={len(rows)}\n"
        )
        fh.write("pdb_id\tauth_chain\tchain_class\tdetail\n")
        for pdb_id, chain, klass, detail in sorted(rows):
            fh.write(f"{pdb_id}\t{chain}\t{klass}\t{detail}\n")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="where the two TSVs are written")
    ap.add_argument("--skip-null-classes", action="store_true",
                    help="write only entry_split.tsv; skip the UniProt work the null needs")
    opts = ap.parse_args(argv)

    os.makedirs(opts.out_dir, exist_ok=True)
    stamp = date.today().isoformat()
    log(f"[info] cutoff {CUTOFF_DATE} (from find_peptides.CUTOFF_DATE)")

    pre, post = fetch_entry_split()
    split_path = os.path.join(opts.out_dir, "entry_split.tsv")
    write_entry_split(split_path, pre, post, stamp)
    log(f"[info] wrote {split_path}")

    if opts.skip_null_classes:
        return 0

    entities = fetch_post_cutoff_short_chains()
    all_acc = sorted({a for info in entities.values() for a in info["uniprot"]})
    log(f"[info] {len(all_acc)} distinct UniProt accessions to look back on")
    seen_pre = accessions_seen_pre_cutoff(all_acc)
    log(f"[info] {len(seen_pre)} of them already appear on a pre-cutoff entry")

    rows = classify(entities, seen_pre)
    tally: Dict[str, int] = {}
    for _, _, klass, _ in rows:
        tally[klass] = tally.get(klass, 0) + 1
    for klass, n in sorted(tally.items(), key=lambda kv: -kv[1]):
        log(f"[info]   {klass}: {n} chains ({100 * n / max(1, len(rows)):.1f}%)")

    chain_path = os.path.join(opts.out_dir, "null_chain_classes.tsv")
    write_chain_classes(chain_path, rows, stamp)
    log(f"[info] wrote {chain_path} ({len(rows)} chains)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
