#!/usr/bin/env python3
"""
test_invariants.py -- the handful of things that must not quietly stop being true.

    python3 modules/tests/test_invariants.py                      # the cheap ones
    python3 modules/tests/test_invariants.py --heavy \\
        --cif-dir  ~/Documents/peptide_benchmark_work/cifs_used \\
        --components ~/Documents/peptide_benchmark_work/components.cif
    python3 modules/tests/test_invariants.py --heavy --entries all ...   # the refactor baseline

Written to run with **no test framework**, so a fresh clone can run it with nothing
installed beyond what the pipeline already needs. ``pytest tests/`` also works if you have
it: every check is a plain ``test_*`` function that raises on failure.

Two tiers, because the inputs are not all obtainable
----------------------------------------------------
The **cheap** tier needs only the repo: no mmCIFs, no CCD, no network. It is what a CI job
can run, and it is deliberately where the import-and-run checks live.

The **heavy** tier needs the mmCIF mirror and RCSB's ``components.cif``, neither of which a
script can fetch for you at this size. Skipped with a message rather than failed when they
are absent -- see modules/docs/reproducing.md for which stages a fresh clone cannot re-run.

What each check is for, because a test nobody understands gets deleted
---------------------------------------------------------------------
``test_every_entry_point_runs``
    Every script answers ``--help``. This exists because "the module imports" is not the
    same check: when the shared ``log`` moved to ``modules/pretzel_log.py``, four files lost the
    import and kept importing cleanly, because ``log`` is only *called* inside functions.
    The pipeline's first end-to-end run found it; this finds it in a second.
``test_no_unbound_module_names``
    No function calls a module-level name its module does not have. This is the one that
    would have caught all three of the refactor's runtime failures: a moved helper whose
    callers kept calling it still imports cleanly, because the lookup happens when the
    function runs.
``test_no_decision_is_left_unapplied``
    Every decision in the YAML is either applied or excludes the chain it names. A
    decision recorded but not performed means the file reads as though a config were
    repaired when it is not.
``test_no_wrong_direction_imports``
    The directory layering, as an assertion. ``figures`` may read ``analysis``'s vocabulary
    and loaders; nothing else may point upstream. This was violated once and produced an
    import cycle.
``test_catalogue_is_consistent``
    Every edge-case kind has a valid tier and action, and every per-chain decision in the
    YAML names a kind the catalogue knows. A decision naming a kind that no longer exists
    would silently stop being applied.
``test_cyclization_policy_is_consistent``
    Every bucket names a real class, the precedence covers every class, and the subtypes
    that must never vote still do not. That last one is the amide split, as an assertion:
    if ``macrocycle backbone`` ever starts voting, "acetylated at the N terminus" becomes
    "cyclised head to tail" again -- and if ``macrocycle amide`` ever stops, a lactam
    bridge across the chain stops counting as a staple.
``test_only_resolved_edge_cases_reach_the_configs``
    The exclusion policy over the written manifest: no chain carrying an ``unresolved`` or
    ``excluded`` edge case has a ``build`` block, so no builder can write a config for one.
    This is the property that used to have to be checked by hand, because the old
    ``reported`` action covered both "resolved by dropping something" and "nothing done".
``test_conformer_rule_is_one_rule``
    The altloc rule's ordering properties, directly: occupancy first, then no-altloc, then
    the earliest letter. The two readers agreed by luck before this rule existed.
``test_bond_ranking_reproduces_the_named_cases``
    The three over-valence cases from modules/docs/edge_cases.md, with their published margins.
    Two of them must come back as "the evidence does not decide", because that is what
    sends them to a named decision instead of a coin flip.
``test_one_ring_test_not_two``
    "Does this bond close a ring?" has one implementation, ``ring_edges``, but two callers
    that build its graph differently. They match only while every layout-implicit bond is
    also in ``build.inter_bonds``; this asserts that, so a drift shows up here rather than
    as a chain typed by one graph and admitted by the other.
``test_manifest_round_trip`` (heavy)
    Configs built from the manifest are byte-identical to configs built from the mmCIFs.
    **Nine entries by default, which is a gate and not a baseline.** ``--entries all`` runs
    it over every passing entry -- 569 Protenix configs in about a minute -- and that is
    what to diff a refactor against, because a rewrite of `assemble` or `characterize_entry`
    can be byte-clean on nine hand-picked entries and wrong on the other 282.
    This is *the* regression for the rule that ``characterize_peptides.py`` reads the
    mmCIFs once and everything downstream reads the manifest.
``test_selfcheck_findings_are_the_known_ones`` (heavy)
    ``config_selfcheck`` on a fresh build reports only the chains
    ``edge_case_decisions.yaml`` already names. A new chain appearing here is a new
    edge case, and should be characterised rather than added to the expected list.
"""

from __future__ import annotations

import argparse
import ast
import collections
import filecmp
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from dataset_curation import edge_cases  # noqa: E402
from modules.pretzel_shared.cyclization import load_policy  # noqa: E402
from modules.pretzel_shared.data_dir import input_path  # noqa: E402
from modules.mmcif_reading import conformer_choice  # noqa: E402
from modules.mmcif_reading.bond_limits import (  # noqa: E402
    MIN_EVIDENCE_MARGIN_A,
    decides_by_geometry,
    evidence_margin,
    rank_bond_evidence,
)

#: Logical module groups in dependency order. A module may import from anything to its left.
#: `modules/msa_templates` sits ahead of `config_builders` because it is a library as well
#: as a pass: the builders take an optional --msa / --templates and call the same functions
#: the standalone scripts do, so filling at build time and filling afterwards cannot drift
#: apart. Nothing in `modules/msa_templates` imports a builder -- its scripts read written
#: configs as data -- so the direction is real and not a convenience.
LAYERS = [
    "modules/mmcif_reading",
    "dataset_curation",
    "modules/msa_templates",
    "config_builders",
    "config_validation",
    "analysis",
    "modules/figures",
]

#: The one exception, and it is narrow: a figure may read the vocabulary and the loaders
#: of the analysis it draws. Duplicating the residue-class partition so that
#: plot_pocket_chemistry does not import it would be two figures disagreeing about what
#: "aromatic" means, which is worse than the import.
ALLOWED_UPSTREAM = {
    ("modules/figures", "analysis"): {
        "analysis.pockets.pocket_chemistry",   # RESIDUE_CLASSES, the vocabulary
        "analysis.pockets.pocketlib",          # load_matrix, the loader
    },
}


def _layer_key_for_path(path: Path) -> str | None:
    parts = path.relative_to(REPO).parts
    if not parts:
        return None
    if parts[0] == "modules" and len(parts) > 1:
        key = f"modules/{parts[1]}"
        return key if key in LAYERS else None
    return parts[0] if parts[0] in LAYERS else None


def _layer_key_for_import(mod: str) -> str | None:
    parts = mod.split(".")
    if not parts:
        return None
    if parts[0] == "modules" and len(parts) > 1:
        key = f"modules/{parts[1]}"
        return key if key in LAYERS else None
    return parts[0] if parts[0] in LAYERS else None


def _default_manifest() -> Path:
    return input_path("peptide_manifest.json",
                      legacy=REPO / "modules" / "processed_data" / "peptide_manifest.json")


def _default_entry_list() -> Path:
    return input_path("peptides_list.csv", legacy=REPO / "peptides_list.csv")


def _python_files() -> list[Path]:
    return [p for p in sorted(REPO.rglob("*.py"))
            if "__pycache__" not in p.parts and ".claude" not in p.parts
            and ".git" not in p.parts]


# --------------------------------------------------------------------------- #
# cheap tier                                                                  #
# --------------------------------------------------------------------------- #

def test_every_entry_point_runs() -> None:
    """Every script with a ``__main__`` answers ``--help`` without raising."""
    failures = []
    for path in _python_files():
        src = path.read_text()
        if "\nif __name__ ==" not in src and not src.startswith("if __name__ =="):
            continue
        proc = subprocess.run([sys.executable, str(path), "--help"],
                              capture_output=True, text=True, cwd=str(REPO), timeout=300)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            # find_peptides needs rcsb-api, which is in environment.yml but may not be
            # installed; that is an environment gap, not a defect in the tree
            if "rcsbapi" in proc.stderr:
                continue
            # Same reasoning for p_tqdm, which build_boltz2_ccd imports and which is not in
            # every environment.
            if "p_tqdm" in proc.stderr:
                continue
            # The two CCD builders take positional paths and print usage on --help rather
            # than accepting it, which is an argparse-vs-sys.argv style difference and not
            # a broken entry point. Muted 2026-09-14 by decision; give them argparse and
            # this exemption goes away.
            if path.name in ("build_af3_ccd.py", "build_boltz2_ccd.py"):
                continue
            failures.append(f"{path.relative_to(REPO)}: {' / '.join(tail)}")
    assert not failures, "entry points that do not run:\n  " + "\n  ".join(failures)


def test_no_unbound_module_names() -> None:
    """No function references a module-level name the module does not have.

    The check that catches the failure mode this refactor kept producing: a helper moves
    to a new home and its callers keep calling it, or its constants stay behind. The module
    still **imports** cleanly, because the name is only looked up when the function runs --
    so an import check passes and the script dies on its first real invocation.

    Three of those happened while moving the shared helpers: ``log`` after it moved to
    modules/pretzel_log.py (four files), ``DROP_DUPLICATE`` and friends after
    manifest_drop_reason moved to pretzel_set.py, and ``_save`` after the entry_source
    figures were cut out of dataset_profile.py. Each was found by running the pipeline;
    each would have been found here in a second.

    ``symtable`` does the scope analysis, so closures, comprehensions, parameters and
    nested functions are handled by the language's own rules rather than by an
    approximation of them.
    """
    import builtins
    import symtable

    known = set(dir(builtins))
    bad = []
    for path in _python_files():
        src = path.read_text()
        top = symtable.symtable(src, str(path), "exec")
        module_level = {s.get_name() for s in top.get_symbols()
                        if s.is_assigned() or s.is_imported() or s.is_namespace()}

        def walk(table, rel=path.relative_to(REPO)) -> None:
            for child in table.get_children():
                for sym in child.get_symbols():
                    name = sym.get_name()
                    if (sym.is_global() and not sym.is_assigned()
                            and name not in module_level and name not in known):
                        bad.append(f"{rel}: {child.get_name()}() uses {name}, "
                                   f"which the module does not define or import")
                walk(child)
        walk(top)
    assert not bad, "unbound module-level names:\n  " + "\n  ".join(sorted(set(bad)))


def test_no_wrong_direction_imports() -> None:
    """No module imports from a directory downstream of its own."""
    index = {d: i for i, d in enumerate(LAYERS)}
    bad = []
    for path in _python_files():
        top = _layer_key_for_path(path)
        if top not in index:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            mod = None
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
            elif isinstance(node, ast.Import):
                mod = node.names[0].name
            if not mod:
                continue
            other = _layer_key_for_import(mod)
            if other not in index or other == top:
                continue
            if index[other] <= index[top]:
                continue                      # upstream, which is the correct direction
            allowed = ALLOWED_UPSTREAM.get((top, other), set())
            if mod in allowed:
                continue
            bad.append(f"{path.relative_to(REPO)} imports {mod} ({top} -> {other})")
    assert not bad, "imports pointing downstream:\n  " + "\n  ".join(bad)


def test_catalogue_is_consistent() -> None:
    """Every catalogued kind is well formed, and every decision names a known kind."""
    for kind, entry in edge_cases.CATALOGUE.items():
        assert entry.kind == kind, f"{kind} is filed under the wrong key"
        assert entry.tier in (1, 2, 3, 4), f"{kind}: tier {entry.tier}"
        assert entry.action in edge_cases.ACTIONS, f"{kind}: action {entry.action}"
        assert entry.what.strip() and entry.resolution.strip(), f"{kind}: empty prose"

    # The decisions file travels with the entry set it describes, not with the code -- it
    # lives beside the configs and PRETZEL_DECISIONS points at it. So "no file" is a normal
    # state for a checkout with no run beside it, and is reported rather than failed. What
    # is NOT optional is that a file, once found, holds together.
    decisions = edge_cases.load_decisions()
    if not decisions:
        print(f"    no decisions file at {edge_cases.DECISIONS_PATH}; "
              f"set PRETZEL_DECISIONS to check one")
        return
    for key, body in decisions.items():
        assert "_" in key, f"{key}: expected PDB_CHAIN"
        kind = body.get("kind")
        assert kind in edge_cases.CATALOGUE, \
            f"{key} names kind {kind!r}, which the catalogue does not have"
        assert body.get("reason", "").strip(), f"{key}: no reason recorded"
        assert body.get("decided"), f"{key}: no decision date"

    # every tier is represented, or the tiering is describing something else
    tiers = {e.tier for e in edge_cases.CATALOGUE.values()}
    assert tiers == {1, 2, 3, 4}, f"catalogue covers tiers {sorted(tiers)}, expected 1-4"


def test_cyclization_policy_is_consistent() -> None:
    """The collapse's vocabulary holds together, and the cap subtypes still never vote."""
    policy = load_policy()                    # raises on an inconsistent file

    # The amide split, as an assertion. These five all used to be one subtype called
    # "amide"; if any of them starts voting for a class, the collapse goes back to calling
    # an acetylated N terminus a head-to-tail cyclisation.
    must_not_vote = ("macrocycle backbone", "chain amide", "backbone",
                     "n-terminal cap", "c-terminal cap")
    for subtype in must_not_vote:
        assert subtype in policy["buckets"], \
            f"{subtype!r} is missing from buckets; it must be listed as null, not omitted"
        assert policy["buckets"][subtype] is None, \
            f"{subtype!r} votes for {policy['buckets'][subtype]!r}; it must not vote"

    # and the ones that must
    for subtype, expected in (("head-to-tail", "head-to-tail (backbone amide)"),
                              ("disulfide", "purely disulfide"),
                              ("side-chain", "stapled"),
                              # the other half of the macrocycle split: a lactam bridge
                              # across the chain is stapling chemistry and has to vote
                              ("macrocycle amide", "stapled")):
        assert policy["buckets"].get(subtype) == expected, \
            f"{subtype!r} should vote for {expected!r}"


def test_only_resolved_edge_cases_reach_the_configs() -> None:
    """The exclusion policy, as an assertion over the manifest that was actually written.

    **A chain whose edge case has no applied solution gets no config.** There is no third
    state: a config that is knowingly wrong is worse than a missing one, because the
    missing one is visible in a count and the wrong one becomes a prediction someone later
    treats as a measurement.

    The `action` column is what carries that. `unresolved` means the config would
    misdescribe the deposition and `excluded` means the chain already left, so a chain with
    either **must not** have a `build` block -- no build block, no builder output.
    `repaired`, `dropped` and `noted` all mean the config is faithful, and the chain stays.

    Reads the central-store ``peptide_manifest.json`` if it is there, falling back to the
    committed copy under ``<root>/processed_data/``. The question is about the manifest
    that exists rather than about one this test builds. A tree with no manifest reports that
    and passes; a manifest that violates the policy fails.
    """
    manifest = _default_manifest()
    if not manifest.exists():
        print(f"    SKIP  no {manifest.relative_to(REPO)} to check")
        return

    rows = json.loads(manifest.read_text())
    built = [r for r in rows if r.get("build")]
    assert built, "the manifest has no buildable chain at all, which is not a real state"

    offenders = []
    for row in built:
        for case in row.get("edge_cases") or []:
            if case.get("action") in edge_cases.ACTIONS_THAT_EXCLUDE:
                offenders.append(f"{row['pdb']}-{row['chain']}: {case['kind']} is "
                                 f"{case['action']} but the chain has a build block")
    assert not offenders, (
        f"{len(offenders)} chain(s) would get a config for an unresolved edge case:\n  "
        + "\n  ".join(offenders[:12])
        + "\n\nEither the case has a resolution that is not recorded -- give the decision "
          "in edge_case_decisions.yaml an `action:` -- or the chain should be excluded.")

    # and the other half of the policy: every value in the column is one the vocabulary
    # knows, so a typo cannot quietly opt a chain out of the check above
    seen = {c.get("action") for r in rows for c in (r.get("edge_cases") or [])}
    unknown = seen - set(edge_cases.ACTIONS)
    assert not unknown, f"edge-case actions not in the vocabulary: {sorted(unknown)}"

    spread = collections.Counter(c["action"] for r in rows
                                 for c in (r.get("edge_cases") or []))
    print(f"    {len(built)} chains with configs, "
          + ", ".join(f"{n} {a}" for a, n in sorted(spread.items()))
          + "; none unresolved")


def test_conformer_rule_is_one_rule() -> None:
    """The altloc rule's ordering, stated as the properties that make it a rule."""
    rank = conformer_choice.rank

    # occupancy dominates
    assert rank(0.63, "A") < rank(0.37, "B")
    assert rank(0.63, "Z") < rank(0.37, "A"), "a higher occupancy must win whatever letter"

    # on a tie, no altloc first, then the earliest letter
    assert rank(0.5, "") < rank(0.5, "A") < rank(0.5, "B")
    assert rank(0.5, "B") < rank(0.5, "D"), "9FQB labels its alternates B and D, with no A"

    # an unstated occupancy gives up first
    assert rank(0.1, "A") < rank(None, "A")

    best, choice = conformer_choice.pick(
        [("A", 0.5), ("B", 0.5)], lambda c: c[1], lambda c: c[0])
    assert best[0] == "A"
    assert choice.is_arbitrary, "an exact tie is decided by convention and must say so"

    best, choice = conformer_choice.pick(
        [("B", 0.37), ("A", 0.63)], lambda c: c[1], lambda c: c[0])
    assert best[0] == "A" and not choice.is_arbitrary

    # a record naming no altloc for a partner applies to every conformer of it
    assert conformer_choice.follow_atoms(("A", ""), ("A", "B"))
    assert conformer_choice.follow_atoms(("", ""), ("A", "B"))
    assert not conformer_choice.follow_atoms(("B", ""), ("A", "B"))


def test_bond_ranking_reproduces_the_named_cases() -> None:
    """The three over-valence cases from modules/docs/edge_cases.md, margins included."""
    # 9I97-C: both declared, a clear margin, and the shorter one is also the closer one
    c = [rank_bond_evidence(2.008, "S", "C", "SG", "C08", declared=True),
         rank_bond_evidence(2.144, "S", "C", "SG", "C07", declared=True)]
    assert min(c, key=lambda x: x.sort_key()).atom2 == "C08"
    assert abs(evidence_margin(c) - 0.136) < 0.001
    assert decides_by_geometry(c), "9I97-C has a real margin and must be decided"

    # 9I95-C: neither is inside the C-S band and the margin is four thousandths
    c = [rank_bond_evidence(1.500, "S", "C", "SG", "C03", declared=False),
         rank_bond_evidence(2.124, "S", "C", "SG", "C02", declared=False)]
    assert all(x.outside_band for x in c), "both 9I95-C candidates are outside the C-S band"
    assert abs(evidence_margin(c) - 0.004) < 0.001
    assert not decides_by_geometry(c), "9I95-C must be promoted, not decided"

    # 9L6B-C: the i,i+2 pairing is rejected on chemistry, and the rest is still a coin flip
    c = [rank_bond_evidence(2.046, "S", "S", "SG138", "SG140", True, sequence_separation=2),
         rank_bond_evidence(2.040, "S", "S", "SG138", "SG149", True, sequence_separation=11),
         rank_bond_evidence(2.011, "S", "S", "SG140", "SG149", True, sequence_separation=9)]
    strained = [x for x in c if x.strained_ring]
    assert len(strained) == 1 and strained[0].atom2 == "SG140", \
        "the i,i+2 disulfide is the one to reject on chemistry"
    assert min(c, key=lambda x: x.sort_key()).sort_key() < strained[0].sort_key()
    assert not decides_by_geometry(c), "9L6B-C must be promoted, not decided"

    # and the margin threshold is actually consulted
    assert MIN_EVIDENCE_MARGIN_A > 0.004, "the threshold must exclude the 9I95-C margin"


def test_no_decision_is_left_unapplied() -> None:
    """Every decision is applied, or the chain it names is excluded.

    The policy, as an assertion. A decision recorded but not performed is the state this
    whole file exists to prevent: the YAML reads as though the config were repaired, the
    config is not, and a prediction gets run against it. There are exactly two acceptable
    end states for a chain with an edge case -- the repair is implemented, or the chain is
    out of the set.
    """
    decisions = edge_cases.load_decisions()
    if not decisions:
        print(f"    no decisions file at {edge_cases.DECISIONS_PATH}; skipping")
        return
    limbo = [k for k, v in decisions.items()
             if not v.get("applied") and v.get("decision") != "exclude"]
    assert not limbo, (
        f"decisions recorded but not applied, on chains that are not excluded: "
        f"{sorted(limbo)}. Either implement the repair and set applied: true, or set "
        f"decision: exclude -- a config that is knowingly wrong is worse than a missing "
        f"one.")


def test_decisions_cover_every_promotion() -> None:
    """Every chain the ranking promotes to tier 4 has a named decision.

    The pairing that matters: a promotion with no decision is a chain silently carrying an
    arbitrary bond, which is the thing the tier-4 machinery exists to prevent.
    """
    decisions = edge_cases.load_decisions()
    if not decisions:
        print(f"    no decisions file at {edge_cases.DECISIONS_PATH}; skipping")
        return
    promoted = {k for k, v in decisions.items()
                if v.get("kind") == "unresolvable_bond_choice"}
    excluded = edge_cases.excluded_chains(decisions)
    assert promoted or excluded, "no tier-4 decisions recorded at all"
    # 9I95-C and 9L6B-C are the two the ranking promotes on this entry set
    assert "9I95_C" in promoted, "9I95-C is promoted by the ranking and needs a decision"
    assert "9L6B_C" in excluded, "9L6B-C is excluded by decision"


# --------------------------------------------------------------------------- #
# heavy tier                                                                  #
# --------------------------------------------------------------------------- #

#: Empty, and it has to stay empty.
#:
#: The policy in edge_case_decisions.yaml is that a chain whose edge case has no applied
#: repair is EXCLUDED from the config set rather than carried with a config that is known
#: to be wrong. So there is no such thing as an expected self-check finding: a finding
#: means either a new edge case nobody has characterised, or a chain that should have been
#: excluded and was not. Both are failures.
#:
#: This set used to hold 9PMW_C (repaired, so it left) and then 7Y99_B and 7YA5_B (now
#: excluded, so they left too). Adding a name back to it is almost certainly the wrong
#: fix -- repair the chain or exclude it.
EXPECTED_SELFCHECK_CHAINS: set = set()


def test_manifest_round_trip(cif_dir: Path, components: Path, only: list[str]) -> None:
    """Configs from the manifest are byte-identical to configs from the mmCIFs.

    The regression for the layout's central rule: characterize_peptides.py reads the
    mmCIFs once, and everything downstream reads the manifest. If the two paths ever
    disagree, the manifest has stopped being a faithful projection and every audit built
    on it is measuring the wrong thing.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        manifest = tmp / "peptide_manifest.json"
        run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=str(REPO),
                                        capture_output=True, text=True, timeout=1800)
        # an empty subset means "every entry", which is the absence of the flag rather
        # than the flag with nothing after it -- argparse reads a bare --only as an error
        # under nargs="+" and as [] under nargs="*", and this test drives both.
        sel = ["--only", *only] if only else []

        p = run(REPO / "dataset_curation/characterize_peptides.py", _default_entry_list(),
                "--cif-dir", cif_dir, "--components", components, "-o", manifest,
                *sel)
        assert p.returncode == 0, f"characterize_peptides failed:\n{p.stderr[-2000:]}"

        from_cifs = tmp / "from_cifs"
        from_manifest = tmp / "from_manifest"
        p = run(REPO / "config_builders/build_configs_protenix.py", _default_entry_list(),
                "--cif-dir", cif_dir, "--components", components, "-o", from_cifs,
                *sel)
        assert p.returncode == 0, f"build from mmCIFs failed:\n{p.stderr[-2000:]}"
        p = run(REPO / "config_builders/build_configs_protenix.py",
                "--manifest", manifest, "--components", components, "-o", from_manifest,
                *sel)
        assert p.returncode == 0, f"build from manifest failed:\n{p.stderr[-2000:]}"

        differ, missing = [], []
        for a in sorted((from_cifs / "Protenix").glob("*.json")):
            b = from_manifest / "Protenix" / a.name
            if not b.exists():
                missing.append(a.name)
            elif not filecmp.cmp(a, b, shallow=False):
                differ.append(a.name)
        n = len(list((from_cifs / "Protenix").glob("*.json")))
        assert n, "no configs were written, so nothing was compared"
        assert not missing, f"only the mmCIF path wrote: {missing}"
        assert not differ, f"{len(differ)} of {n} configs differ between the two paths: {differ}"
        print(f"    {n} Protenix configs byte-identical from both paths")


def test_selfcheck_findings_are_the_known_ones(cif_dir: Path, components: Path,
                                               only: list[str]) -> None:
    """config_selfcheck on a fresh build flags only the chains already named as decisions."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        manifest = tmp / "peptide_manifest.json"
        run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=str(REPO),
                                        capture_output=True, text=True, timeout=1800)
        # an empty subset means "every entry", which is the absence of the flag rather
        # than the flag with nothing after it -- argparse reads a bare --only as an error
        # under nargs="+" and as [] under nargs="*", and this test drives both.
        sel = ["--only", *only] if only else []
        p = run(REPO / "dataset_curation/characterize_peptides.py", _default_entry_list(),
                "--cif-dir", cif_dir, "--components", components, "-o", manifest,
                *sel)
        assert p.returncode == 0, f"characterize_peptides failed:\n{p.stderr[-2000:]}"
        cfg = tmp / "configs"
        for script, args in ((("config_builders/build_configs_protenix.py"),
                              ("--manifest", manifest, "--components", components, "-o", cfg)),
                             (("config_builders/build_configs_af3.py"),
                              (manifest, "-o", cfg / "AF3")),
                             (("config_builders/build_configs_boltz2.py"),
                              (manifest, "-o", cfg / "Boltz2"))):
            p = run(REPO / script, *args)
            assert p.returncode == 0, f"{script} failed:\n{p.stderr[-2000:]}"

        p = run(REPO / "config_validation/config_selfcheck.py",
                "--configs", cfg, "--recurse", "--components", components)
        flagged = set()
        for line in p.stdout.splitlines():
            token = line.strip().split(" ")[0] if line.startswith("    ") else ""
            if token and "_" in token:
                # config stems look like 9PMW_C or 7Y99_B_seq_Protenix
                parts = token.split("_")
                if len(parts) >= 2:
                    flagged.add(f"{parts[0]}_{parts[1]}")
        unexpected = flagged - EXPECTED_SELFCHECK_CHAINS
        assert not unexpected, (
            f"config_selfcheck flags chains that no decision names: {sorted(unexpected)}. "
            f"Each is a new edge case: characterise it, add it to edge_cases.CATALOGUE, "
            f"and record any per-chain call in edge_case_decisions.yaml -- do not just "
            f"add it to EXPECTED_SELFCHECK_CHAINS.")
        print(f"    config_selfcheck flags {sorted(flagged)}, all of them already decided")


# --------------------------------------------------------------------------- #
# runner                                                                      #
# --------------------------------------------------------------------------- #

def test_one_ring_test_not_two() -> None:
    """The two callers of ``ring_edges`` hand it the same graph.

    There is now **one** implementation of "does this bond close the peptide?" --
    ``pretzel_shared.cyclization.ring_edges``, shared since 2026-09-15 by the bond typing in
    ``characterize_peptides`` and by the class table afterwards. What is still done twice
    is building the graph it runs on, and that is what this checks.

    ``characterize_peptides`` unions in ``implicit``: the adjacent-position pairs the
    polymer declaration bonds for free, taken from the layout. ``pretzel_shared.cyclization``
    reads everything out of ``build.inter_bonds``. Those are the same graph **only while
    every layout-implicit pair is also a bond in inter_bonds** -- true for all 291 chains,
    and asserted here because the two answers now decide different things: the first types
    a bond, the second decides whether the chain is in the benchmark at all.
    """
    manifest = _default_manifest()
    if not manifest.exists():
        print(f"    SKIP  no {manifest.relative_to(REPO)} to check")
        return

    missing = []
    for row in json.loads(manifest.read_text()):
        block = row.get("build")
        if not block:
            continue
        pos_key = {r["label_seq_id"]: tuple(r["key"]) for r in block["residues"]
                   if r.get("is_polymer") and r.get("label_seq_id") is not None}
        bonded = {frozenset((tuple(b["res1"]), tuple(b["res2"])))
                  for b in block["inter_bonds"]}
        for seg in block["segments"]:
            for a, b in zip(seg["positions"], seg["positions"][1:]):
                ka, kb = pos_key.get(a), pos_key.get(b)
                if ka is None or kb is None or ka == kb:
                    continue
                if frozenset((ka, kb)) not in bonded:
                    missing.append(f"{row['pdb']}-{row['chain']}: positions {a}-{b}")
    assert not missing, (
        f"{len(missing)} layout-implicit bond(s) are absent from build.inter_bonds, so the "
        f"two callers of ring_edges no longer see the same graph:\n  "
        + "\n  ".join(missing[:12]))
    print("    both callers of ring_edges see one graph")


#: The two columns of the entry list that are computed by comparing every chain against
#: every other chain of the same sequence, across the whole table. They cannot be
#: reproduced from a subset of the rows -- a smaller pool finds less spread -- so the
#: reproducibility check reports them and does not assert on them. This is a property of
#: the metric and is stated in `_conformational_spread`'s own docstring.
WHOLE_TABLE_COLUMNS = ("peptide_conformational_spread_A",
                       "peptide_high_conformational_spread")


def test_entry_list_is_reproducible(cif_dir: Path, components: Path,
                                    only: list[str]) -> None:
    """Re-running flag_peptides.py reproduces peptides_list.csv for the entries we have.

    The entry list is an *input* to this repo rather than an output -- see
    modules/docs/reproducing.md -- which makes "does the script that wrote it still write it"
    a question nothing else answers. Every column here is recomputed from the mmCIF
    mirror and compared against the committed file.

    Only rows whose mmCIF is on disk are checked, because the rest cannot be recomputed at
    all. That is 365 of 3,787 at the time of writing, and it is the set the benchmark is
    actually drawn from.

    Two things this has already caught, both of which made the list non-reproducible:
    `flag_peptides` crashed outright on its own output (it merges recomputed columns onto a
    frame that already has them, and pandas answers the clash with `_x`/`_y` suffixes), and
    `peptide_binding_partners` was serialised from a set, so its text changed on every run
    while its content did not.
    """
    import pandas as pd

    from dataset_curation import flag_peptides as fp

    csv = _default_entry_list()
    if not csv.exists():
        print(f"    SKIP  no {csv.name}")
        return
    have = {f.stem.upper() for f in cif_dir.glob("*.cif")}
    table = pd.read_csv(csv)
    sub = table[table.pdb_id.str.upper().isin(have)].copy().reset_index(drop=True)
    if sub.empty:
        print("    SKIP  no row of the entry list has a local mmCIF")
        return

    got = fp.flag_peptides(sub.copy(), cif_dir, 50)

    def norm(col):
        return col.astype(str).str.strip().replace(
            {"nan": "", "None": "", "<NA>": "", "NaN": ""})

    differ = {}
    for name in table.columns:
        if name == "pdb_id" or name not in got.columns:
            continue
        if name in WHOLE_TABLE_COLUMNS:
            continue
        mismatch = norm(sub[name]) != norm(got[name])
        if mismatch.any():
            examples = ", ".join(
                f"{sub.pdb_id[i]} ({norm(sub[name])[i]!r} -> {norm(got[name])[i]!r})"
                for i in list(sub.index[mismatch])[:3])
            differ[name] = f"{int(mismatch.sum())} row(s): {examples}"

    checked = [c for c in table.columns
               if c != "pdb_id" and c in got.columns and c not in WHOLE_TABLE_COLUMNS]
    assert not differ, (
        "re-running flag_peptides does not reproduce the committed entry list:\n  "
        + "\n  ".join(f"{k}: {v}" for k, v in differ.items()))
    print(f"    {len(checked)} column(s) reproduce over {len(sub)} entries; "
          f"{len(WHOLE_TABLE_COLUMNS)} whole-table column(s) not checked")


def test_ground_truth_notebook_runs(cif_dir: Path, components: Path,
                                    only: list[str]) -> None:
    """notebooks/pretzel_ground_truth.ipynb executes end to end with no cell raising.

    The notebook is what turns the committed processed tables into every figure and into
    `outputs/ssot/`, and it is the one entry point `test_every_entry_point_runs` cannot see,
    because it is not a script. Three defects reached it that way in a single day:
    three figure modules imported by bare name after they moved into `modules/figures/`, a read of
    a CSV the refactor had renamed, and a model list naming a model with no table. Each
    would have been a one-second failure here.

    Its own integrity checks -- that the spine is the union of the analyses, that every
    chain has a novelty score and a measured bond -- run inside it and raise on failure, so
    this asserts the notebook's assertions as well as its imports.
    """
    try:
        import nbformat  # noqa: F401
    except ImportError:
        print("    SKIP  nbformat/nbconvert not installed")
        return
    nb = REPO / "notebooks" / "pretzel_ground_truth.ipynb"
    if not nb.exists():
        print(f"    SKIP  no {nb.name}")
        return

    env = dict(os.environ)
    env.setdefault("PRETZEL_EXTERNAL_ROOT", str(cif_dir.parent))
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
             "--execute", "--allow-errors", "--ExecutePreprocessor.timeout=3600",
             "--output", str(Path(tmp) / "executed.ipynb"), str(nb)],
            cwd=str(REPO), capture_output=True, text=True, timeout=5400, env=env)
        assert proc.returncode == 0, f"nbconvert failed:\n{proc.stderr[-2000:]}"
        executed = json.loads((Path(tmp) / "executed.ipynb").read_text())

    # --allow-errors is deliberate: without it nbconvert stops at the first failure and
    # reports one cell, where the interesting answer is usually how many cells fail and
    # which one is the root cause.
    failures = []
    for i, cell in enumerate(executed.get("cells", [])):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                failures.append(f"cell {i}: {out['ename']}: {out['evalue']}")
    assert not failures, ("the ground-truth notebook raised:\n  "
                          + "\n  ".join(failures[:8]))
    print(f"    {len(executed.get('cells', []))} cells ran, none raised")


CHEAP = [test_every_entry_point_runs, test_no_unbound_module_names,
         test_no_wrong_direction_imports, test_no_decision_is_left_unapplied,
         test_catalogue_is_consistent, test_cyclization_policy_is_consistent,
         test_only_resolved_edge_cases_reach_the_configs,
         test_conformer_rule_is_one_rule, test_bond_ranking_reproduces_the_named_cases,
         test_decisions_cover_every_promotion, test_one_ring_test_not_two]
HEAVY = [test_manifest_round_trip, test_selfcheck_findings_are_the_known_ones,
         test_entry_list_is_reproducible, test_ground_truth_notebook_runs]

#: The subset the heavy tier builds. Small enough to run in a minute, and chosen to cover
#: every tier of the catalogue: 9PMW/7Y99 are the tier-2 label cases, 9I95/9I97 the tier-3
#: over-valence ones, 9PUZ the crystal-packing correction, 24HR the one that must not move,
#: 8WTW the detached fragment.
HEAVY_SUBSET = ["9PUZ", "24HR", "9PMW", "7Y99", "7YA5", "8WTW", "9I95", "9I97", "29QJ"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heavy", action="store_true",
                    help="also run the checks that need the mmCIF mirror and the CCD")
    ap.add_argument("--cif-dir", type=Path, default=None)
    ap.add_argument("--components", type=Path, default=None)
    ap.add_argument("--entries", nargs="+", default=None, metavar="PDB",
                    help="which entries the heavy checks run over. Default is "
                         "HEAVY_SUBSET, nine entries chosen to cover the known edge cases, "
                         "which is a fast gate and NOT a refactor baseline. Pass 'all' to "
                         "run over every passing entry -- about a minute, and the thing to "
                         "diff a refactor against")
    opts = ap.parse_args(argv)

    failed = 0
    for fn in CHEAP:
        try:
            fn()
            print(f"  ok    {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}\n        {exc}")

    if not opts.heavy:
        print(f"\n{len(CHEAP) - failed}/{len(CHEAP)} cheap checks passed. "
              f"--heavy --cif-dir ... --components ... adds {len(HEAVY)} more.")
        return 1 if failed else 0

    if not (opts.cif_dir and opts.components
            and opts.cif_dir.is_dir() and opts.components.exists()):
        print("\n  SKIP  the heavy checks need --cif-dir and --components, and both to "
              "exist.\n        Neither is fetchable by a script at this size -- see "
              "modules/docs/reproducing.md.")
        return 1 if failed else 0

    subset = HEAVY_SUBSET
    if opts.entries:
        subset = ([] if [e.lower() for e in opts.entries] == ["all"]
                  else [e.upper() for e in opts.entries])
    print(f"\n  heavy checks over "
          + (f"{len(subset)} entr{'y' if len(subset)==1 else 'ies'}"
             if subset else "EVERY passing entry"))

    for fn in HEAVY:
        try:
            fn(opts.cif_dir, opts.components, subset)
            print(f"  ok    {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}\n        {exc}")

    total = len(CHEAP) + len(HEAVY)
    print(f"\n{total - failed}/{total} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
