"""Shared cyclization helpers for manifest- and table-building code.

The single source of truth stays the manifest's own bond typing. This module reads that
bond data back out, counts only ring-closing bonds, collapses them to the three-category
``cyclization_method_collapsed`` label, and can optionally compare the result with an
entry-level annotation table.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from modules.pretzel_log import log

__all__ = [
    "POLICY_PATH",
    "COLLAPSED_COLUMN",
    "collapse",
    "cyclising_subtypes",
    "cyclization_methods",
    "load_policy",
    "load_annotations",
    "compare_with_annotation",
    "rows_from_manifest",
    "report",
    "write_rows",
]

POLICY_PATH = Path(__file__).resolve().parents[2] / "dataset_curation" / "cyclization_classes.json"
COLLAPSED_COLUMN = "cyclization_methods"


def load_policy(path: Optional[Path] = None) -> dict:
    """Read ``cyclization_classes.json``, checking it is internally consistent."""
    policy = json.loads((path or POLICY_PATH).read_text())
    classes = set(policy["classes"])
    named = {v for v in policy["buckets"].values() if v is not None}
    unknown = named - classes
    if unknown:
        raise ValueError(f"buckets name classes that do not exist: {sorted(unknown)}")
    if set(policy["precedence"]) != classes:
        raise ValueError("precedence must list every class exactly once")

    methods = policy["methods"]
    extra = set(methods) - set(policy["buckets"])
    if extra:
        raise ValueError(f"methods name subtypes buckets does not: {sorted(extra)}")
    missing = set(policy["buckets"]) - set(methods)
    if missing:
        raise ValueError(f"buckets name subtypes methods does not: {sorted(missing)}")
    for subtype, method in methods.items():
        bucket = policy["buckets"][subtype]
        if method is None:
            if bucket is not None:
                raise ValueError(f"{subtype!r} has no method but votes for {bucket!r}")
            continue
        if method not in ANNOTATION_TOKENS:
            raise ValueError(f"{subtype!r} maps to method {method!r}, which is not one of "
                             f"the entry list's tokens: {sorted(ANNOTATION_TOKENS)}")
        if ANNOTATION_TOKENS[method] != bucket:
            raise ValueError(
                f"{subtype!r} maps to method {method!r}, which belongs to class "
                f"{ANNOTATION_TOKENS[method]!r}, but buckets puts the subtype in "
                f"{bucket!r}")
    return policy


def ring_edges(edges: Iterable[frozenset]) -> set:
    """Which of ``edges`` lie on a ring of the graph they form."""
    adj: Dict[tuple, set] = defaultdict(set)
    for e in edges:
        pair = tuple(e)
        if len(pair) != 2:
            continue
        u, v = pair
        adj[u].add(v)
        adj[v].add(u)

    out = set()
    for e in edges:
        pair = tuple(e)
        if len(pair) != 2:
            continue
        u, v = pair
        seen, stack, found = {u}, [u], False
        while stack and not found:
            cur = stack.pop()
            for n in adj[cur]:
                if {cur, n} == {u, v}:
                    continue
                if n == v:
                    found = True
                    break
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        if found:
            out.add(e)
    return out


def _ring_bonds(bonds: Sequence[dict]) -> List[bool]:
    pairs = [frozenset((tuple(b["res1"]), tuple(b["res2"]))) for b in bonds]
    on_ring = ring_edges(set(pairs))
    return [p in on_ring for p in pairs]


def cyclising_subtypes(row: dict) -> Counter:
    """The bond subtypes of one manifest row that actually close a ring."""
    bonds = (row.get("build") or {}).get("inter_bonds") or []
    if not bonds:
        return Counter()
    on_ring = _ring_bonds(bonds)
    return Counter(b.get("subtype") for b, ring in zip(bonds, on_ring)
                   if ring and not b.get("implicit"))


def cyclization_methods(subtypes: Iterable[str], policy: dict) -> List[str]:
    """Every cyclization **method** one chain's ring-closing bond subtypes amount to."""
    present = {s for s in subtypes if s}
    ordered = [m for subtype, m in policy["methods"].items()
               if m is not None and subtype in present]
    out: List[str] = []
    for m in ordered:
        if m not in out:
            out.append(m)
    return out


def collapse(subtypes: Iterable[str], policy: dict,
             cross_chain_disulfide: bool = False) -> Tuple[Optional[str], str]:
    """``(class, why)`` for one chain's ring-closing bond subtypes."""
    present = {s for s in subtypes if s}
    voted = {policy["buckets"].get(s) for s in present}
    voted.discard(None)

    if not voted:
        if cross_chain_disulfide:
            return None, ("no intra-chain ring-closing bond; tethered by a cross-chain "
                          "disulfide, which the characterization does not traverse")
        if present:
            return None, (f"no ring-closing bond votes for a class; subtypes present: "
                          f"{', '.join(sorted(present))}")
        return None, policy["unresolved"]["no_cyclising_bond"]

    if "stapled" in voted:
        return "stapled", "a side-chain or linker bridge closes a ring"

    if voted == {"head-to-tail (backbone amide)", "purely disulfide"}:
        return None, policy["unresolved"]["disulfide_and_head_to_tail"]

    for klass in policy["precedence"]:
        if klass in voted:
            return klass, f"the only class any ring-closing bond votes for is {klass}"
    return None, "unreachable"


ANNOTATION_TOKENS = {
    "stapled": "stapled",
    "inner disulfide": "purely disulfide",
    "head to tail (disulfide)": "purely disulfide",
    "head to tail (backbone amide)": "head-to-tail (backbone amide)",
}


def _annotation_classes(cell: str) -> set:
    out = set()
    for token in str(cell or "").split(";"):
        t = " ".join(token.strip().lower().split())
        if not t:
            continue
        out.add(ANNOTATION_TOKENS.get(t, f"UNRECOGNISED:{t}"))
    return out


def compare_with_annotation(rows: Sequence[dict], annotations: Dict[str, str],
                            policy: dict) -> List[dict]:
    """One row per chain, with the manifest's answer beside the CSV's claim."""
    out: List[dict] = []
    for row in rows:
        if "build" not in row:
            continue
        subtypes = cyclising_subtypes(row)
        klass, why = collapse(subtypes, policy)
        claimed = _annotation_classes(annotations.get(row["pdb"].upper(), ""))
        if klass is None:
            agrees = "n/a: no class"
        elif klass in claimed:
            agrees = "yes"
        else:
            agrees = "no"
        out.append({
            "pdb_id": row["pdb"],
            "chain": row["chain"],
            "cyclization_methods": annotations.get(row["pdb"].upper(), ""),
            COLLAPSED_COLUMN: klass or "",
            "agrees": agrees,
            "ring_closing_subtypes": ";".join(f"{k}:{v}" for k, v in sorted(subtypes.items())),
            "why": why,
        })
    return out


def load_annotations(path: Path) -> Dict[str, str]:
    """Entry-level ``pdb_id -> cyclization_method`` map from a CSV."""
    annotations: Dict[str, str] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            annotations[str(row["pdb_id"]).upper()] = row.get("cyclization_methods", "")
    return annotations


def rows_from_manifest(rows: Sequence[dict], policy: Optional[dict] = None,
                       annotations: Optional[Dict[str, str]] = None) -> List[dict]:
    """Per-chain cyclization rows from the manifest, with optional annotation comparison."""
    policy = policy or load_policy()
    if annotations is not None:
        return compare_with_annotation(rows, annotations, policy)

    out: List[dict] = []
    for row in rows:
        if "build" not in row:
            continue
        subtypes = cyclising_subtypes(row)
        klass, why = collapse(subtypes, policy)
        out.append({
            "pdb_id": row["pdb"],
            "chain": row["chain"],
            "cyclization_methods": row.get("cyclization_methods", ""),
            COLLAPSED_COLUMN: klass or "",
            "agrees": "",
            "ring_closing_subtypes": ";".join(f"{k}:{v}" for k, v in sorted(subtypes.items())),
            "why": why,
        })
    return out


def over_claimed(rows: Sequence[dict]) -> List[dict]:
    by_entry: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_entry[r["pdb_id"].upper()].append(r)
    out: List[dict] = []
    for pdb, group in sorted(by_entry.items()):
        claimed = _annotation_classes(group[0]["cyclization_methods"])
        got = {r[COLLAPSED_COLUMN] for r in group if r[COLLAPSED_COLUMN]}
        spare = {c for c in claimed if not c.startswith("UNRECOGNISED:")} - got
        if spare and got:
            out.append({"pdb_id": pdb,
                        "cyclization_methods": group[0]["cyclization_methods"],
                        "claimed_but_absent": ";".join(sorted(spare)),
                        "chains_say": ";".join(sorted(got)),
                        "chains": ",".join(r["chain"] for r in group)})
    return out


def report(rows: Sequence[dict]) -> None:
    """Print the collapse's spread and every disagreement with the annotation table."""
    spread = Counter(r[COLLAPSED_COLUMN] or "(flagged, no class)" for r in rows)
    log(f"\ncollapsed class over {len(rows)} chain(s):")
    for k, n in spread.most_common():
        log(f"   {k:32} {n}")

    flagged = [r for r in rows if not r[COLLAPSED_COLUMN]]
    if flagged:
        log(f"\n{len(flagged)} chain(s) have no collapsed class -- flagged, not guessed:")
        for why, group in sorted(_group(flagged, "why").items()):
            log(f"   {len(group):4}  {why}")
            for r in group[:6]:
                log(f"          {r['pdb_id']}-{r['chain']}  "
                    f"ring-closing: {r['ring_closing_subtypes'] or 'none'}")
            if len(group) > 6:
                log(f"          ... and {len(group) - 6} more")

    disagree = [r for r in rows if r["agrees"] == "no"]
    log(f"\n{len(disagree)} chain(s) where the CSV's cyclization_method and the manifest's "
        f"bonds disagree:")
    pairs = Counter((r["cyclization_methods"], r[COLLAPSED_COLUMN]) for r in disagree)
    for (claimed, got), n in pairs.most_common():
        log(f"   {n:4}  CSV says {claimed!r:38} bonds say {got!r}")
    if disagree:
        log("\n   every one, for the coworker who owns find_peptides.py / flag_peptides.py:")
        for r in disagree:
            log(f"      {r['pdb_id']}-{r['chain']:4} CSV {r['cyclization_methods']!r:32} "
                f"bonds {r['ring_closing_subtypes']}")

    spare = over_claimed(rows)
    log(f"\n{len(spare)} entry(ies) claim a class that none of their chains has:")
    pairs = Counter(r["claimed_but_absent"] for r in spare)
    for what, n in pairs.most_common():
        log(f"   {n:4}  claims {what!r} with no chain showing it")
    for r in spare[:14]:
        log(f"      {r['pdb_id']} chains {r['chains']:8} CSV "
            f"{r['cyclization_methods']!r:42} absent: {r['claimed_but_absent']}")
    if len(spare) > 14:
        log(f"      ... and {len(spare) - 14} more, all in the output CSV")


def _group(rows: Iterable[dict], key: str) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def write_rows(rows: Sequence[dict], out: Path) -> None:
    """Write a cyclization table."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else
                                ["pdb_id", "chain", "cyclization_methods",
                                 COLLAPSED_COLUMN, "agrees",
                                 "ring_closing_subtypes", "why"])
        writer.writeheader()
        writer.writerows(rows)
    log(f"wrote cyclization table -> {out} ({len(rows)} row(s))")
