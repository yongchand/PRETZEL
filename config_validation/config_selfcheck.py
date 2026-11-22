#!/usr/bin/env python3
"""Is a co-folding config internally consistent, judged from the config alone?

Every other audit in this repo compares a config against the deposition it came from. This
one does not look at the deposition at all. It asks a narrower question with a much cheaper
answer: **taken on its own terms, does this config ask for something that cannot exist?**

    python3 config_validation/config_selfcheck.py --configs ~/.../models_cofold_inputs_v8/protenix
    python3 config_validation/config_selfcheck.py --configs ~/.../models_cofold_inputs_v8 --recurse \\
        --components ~/.../components.cif --out selfcheck.tsv

Why this is worth having separately
-----------------------------------
Both defects that cost this project a re-run were visible here and nowhere near a structure:

* ``9L6B_C`` declared three disulfides between three cysteine sulfurs. A cysteine sulfur
  makes one. You do not need to know what 9L6B is, or to open its mmCIF, or to have a
  prediction — the config contradicts the periodic table.
* ``8PKU_P`` and five others declared the same bond twice. That is a property of a list.

Both were found the long way round: by assembling the molecule from the deposition, watching
RDKit refuse it, and tracing back. A config-only check is a **pre-flight gate** — run it
before submitting, on a machine with no data on it, and neither defect reaches the GPU.

Deliberately an independent implementation
------------------------------------------
``check_config_fidelity``'s adapters already parse these files, and this module does not use
them. That is the point rather than an oversight: the value of a second opinion is that it
can disagree. A shared parser means a parsing bug is invisible to both. The duplication is
small and bounded — where each format keeps its entity list and its bond list — and the two
readers are checked against each other by both being run over the same tree.

What it can and cannot see
--------------------------
It needs the **CCD** (``components.cif``), which is a static chemical dictionary and not
structure-specific, to know how many bonds an atom already has inside its own residue. It
needs no mmCIF, no manifest and no prediction. So it cannot tell you whether a config
describes the *right* molecule — only whether it describes a *possible* one. Question 1 of
``check_config_fidelity`` is still the one that answers "is this the deposited peptide".

The valence rule is not a second opinion
----------------------------------------
Over-subscription is decided by calling :func:`mol_assembly._make_room` on the component's
own CCD molecule — the same function ``assemble`` uses when it builds a peptide from the
deposition. So the config-side check and the molecule builder cannot disagree about what a
carbon can hold: there is one rule, in one place, and this module borrows it. What differs is
only *where the bond count comes from* — the config's declarations here, the mmCIF's
connectivity there.

Worked example, all from the CCD:

* ``A1I1E.C02`` asked for one more bond: over-subscribed, nothing left to displace.
* ``A1I1E.C03`` asked for one more bond: fine, it gives up its leaving chlorine ``CL2``.

That is why the correct repair for ``9I95-C`` keeps ``SG-C03`` and drops ``SG-C02``, and this
module reaches that conclusion without opening a structure file.

The class of defect only this check can see
-------------------------------------------
An over-subscription has two causes, and the second was invisible to every other audit here
until this module found it.

**The declarations alone are impossible** — ``9L6B-C`` asks one cysteine sulfur for two
disulfides. Part 1 catches this too, the long way round, because the molecule it builds from
the deposition is also impossible.

**The deposition models a partial residue and the config names the complete one.** Part 1
cannot catch this: it compares the config against the deposition and *both* have the bond,
so both agree. But a config names a component by its CCD code, and the model builds the
whole component. A bond that fits the fragment does not fit the whole:

============ ================================================== ==========================
 chain        what the deposition models                         what the config then asks
============ ================================================== ==========================
 ``7Y99-B``   ``ALA2`` as ``C`` and ``O`` only — no N, CA or CB   a complete alanine's
                                                                 carbonyl carbon bonded to
                                                                 both the next residue and
                                                                 a ligand carbon: 5 bonds
 ``7YA5-B``   ``JFF`` as 16 of its 32 heavy atoms; ``C1``'s CCD   a complete ``JFF``'s
              neighbours ``S1`` and ``C2`` (double) are absent    ``C1`` bonded to a
                                                                 cysteine's N *and* its SG
 ``9PMW-C``   ``ACE`` without its ``CH3``                         ``ACE.C`` bonded to the
                                                                 peptide N-terminus and to
                                                                 a cysteine SG
============ ================================================== ==========================

``9PMW`` is the clean example, because the same entry contains its own control. Six copies of
that acetyl-capped thioether peptide were deposited across ``9PMW`` and ``9PN0``. Five model
a complete ``ACE`` and record the thioether from ``CH3``, which is where a thioether belongs.
The sixth is missing ``CH3``, so the deposition records the bond from ``C`` instead — and
that is the one copy this check flags, out of six otherwise identical chains.

The prediction side agrees that these are real: Protenix left ``7Y99-B``'s bond at 3.30 Å
against a deposited 1.64 Å, and ``7YA5-B``'s two at 3.40 and 2.20 Å against 1.39 and 1.61 Å.
It could not build what it was asked for. ``9PMW-C`` is the counter-example worth keeping in
mind — AF3 formed that bond anyway, at 1.656 Å — so **an over-subscribed declaration is a
defect in the input whether or not the model visibly chokes on it**, and this check reports
the input, not the outcome.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_shared.data_dir import input_path

#: one-letter code -> CCD code, for reading a polymer entity's sequence back into residues.
#: ``X`` is deliberately absent: an unknown residue has no component to check, and guessing
#: one would invent chemistry. Positions naming ``X`` are reported as unresolved instead.
ONE_LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
    "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
    "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}

#: What each finding means, in one line, for the report and the TSV.
FINDINGS = {
    "duplicate_declaration": "the same bond is declared more than once",
    "self_bond": "a bond whose two ends are the same atom",
    "overvalent_atom": "an atom is asked to hold more bonds than it can",
    "unknown_atom": "a declared bond names an atom its component does not have",
    "unknown_component": "a residue names a CCD component that could not be resolved",
    "unknown_entity": "a declared bond names an entity the config does not define",
    "position_out_of_range": "a declared bond names a position outside its entity",
    "redundant_backbone": "a declared bond repeats one the model makes implicitly",
}


# --------------------------------------------------------------------------------------
# what a config says, in one shape for all four formats
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class End:
    """One end of a declared bond, in the config's own coordinates."""

    entity: str
    position: int
    atom: str

    def __str__(self) -> str:
        return f"{self.entity}/{self.position}.{self.atom}"


@dataclass
class Entity:
    """One entity of a config: a polymer chain, or a single-residue ligand."""

    entity_id: str
    kind: str                                    # "polymer" | "ligand"
    length: int
    #: position -> CCD code. Empty for a position whose component cannot be named.
    components: Dict[int, str] = field(default_factory=dict)
    #: Boltz2's ``cyclic: true``, which closes the backbone without a constraint entry
    cyclic: bool = False


@dataclass
class Declarations:
    """A config reduced to entities and declared bonds, with no reference involved."""

    model: str
    name: str
    path: Path
    entities: Dict[str, Entity] = field(default_factory=dict)
    bonds: List[Tuple[End, End]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# per-format readers
# --------------------------------------------------------------------------------------

def _polymer_components(sequence: str, mods: Dict[int, str]) -> Dict[int, str]:
    """position -> CCD code for a polymer entity, modifications overlaid on the sequence."""
    out: Dict[int, str] = {}
    for i, letter in enumerate(sequence or "", start=1):
        code = ONE_LETTER.get(letter.upper())
        if code:
            out[i] = code
    out.update(mods)
    return out


def _strip_ccd(code: Optional[str]) -> str:
    """``CCD_2RA`` -> ``2RA``. Protenix prefixes a CCD code; the others do not."""
    code = (code or "").strip()
    return code[4:] if code.upper().startswith("CCD_") else code


def read_protenix(path: Path) -> Declarations:
    """Protenix: entities are 1-indexed by their place in ``sequences``.

    That positional numbering is the whole reason a Protenix bond list is hard to read by
    eye, and it is why this reader exists: ``entity1: 4`` means the fourth entry, so
    inserting a receptor chain silently renumbers every bond after it.
    """
    doc = json.loads(path.read_text())
    rec = doc[0] if isinstance(doc, list) else doc
    out = Declarations("Protenix", rec.get("name") or path.stem, path)
    for n, item in enumerate(rec.get("sequences") or [], start=1):
        (kind, body), = item.items()
        eid = str(n)
        if kind == "proteinChain":
            mods = {int(m["ptmPosition"]): _strip_ccd(m.get("ptmType"))
                    for m in (body.get("modifications") or []) if m.get("ptmPosition")}
            seq = body.get("sequence") or ""
            out.entities[eid] = Entity(eid, "polymer", len(seq),
                                       _polymer_components(seq, mods))
        elif kind == "ligand":
            code = _strip_ccd(body.get("ligand"))
            # a SMILES ligand is the whole peptide as one string; it declares no per-residue
            # atoms, so there is nothing here to check and nothing to guess at
            comps = {1: code} if code and not _looks_like_smiles(code) else {}
            out.entities[eid] = Entity(eid, "ligand", 1, comps)
        else:
            out.entities[eid] = Entity(eid, "ligand", 1, {})
    for b in rec.get("covalent_bonds") or []:
        try:
            out.bonds.append((End(str(int(b["entity1"])), int(b["position1"]), b["atom1"]),
                              End(str(int(b["entity2"])), int(b["position2"]), b["atom2"])))
        except (KeyError, TypeError, ValueError):
            out.notes.append(f"unreadable covalent_bonds entry: {b!r}")
    return out


def _looks_like_smiles(code: str) -> bool:
    """A CCD code is at most five characters and has no SMILES punctuation."""
    return len(code) > 5 or any(c in code for c in "()[]=#@/\\+")


def read_af3(path: Path, model: str = "AF3") -> Declarations:
    """AlphaFold3 and HighFold3: entities carry their own ``id``, bonds are triples."""
    doc = json.loads(path.read_text())
    rec = doc[0] if isinstance(doc, list) else doc
    out = Declarations(model, rec.get("name") or path.stem, path)
    for item in rec.get("sequences") or []:
        (kind, body), = item.items()
        for eid in _ids(body.get("id")):
            if kind == "protein":
                mods = {int(m["ptmPosition"]): _strip_ccd(m.get("ptmType"))
                        for m in (body.get("modifications") or []) if m.get("ptmPosition")}
                seq = body.get("sequence") or ""
                out.entities[eid] = Entity(eid, "polymer", len(seq),
                                           _polymer_components(seq, mods))
            elif kind == "ligand":
                codes = [_strip_ccd(c) for c in (body.get("ccdCodes") or [])]
                out.entities[eid] = Entity(
                    eid, "ligand", max(len(codes), 1),
                    {i: c for i, c in enumerate(codes, start=1) if c})
            else:
                out.entities[eid] = Entity(eid, "ligand", 1, {})
    for pair in rec.get("bondedAtomPairs") or []:
        ends = _triples(pair)
        if ends:
            out.bonds.append(ends)
        else:
            out.notes.append(f"unreadable bondedAtomPairs entry: {pair!r}")
    return out


def read_boltz2(path: Path) -> Declarations:
    """Boltz2 YAML. ``cyclic: true`` closes a backbone without a ``constraints`` entry."""
    import yaml

    rec = yaml.safe_load(path.read_text()) or {}
    out = Declarations("Boltz2", rec.get("name") or path.stem, path)
    for item in rec.get("sequences") or []:
        (kind, body), = item.items()
        for eid in _ids(body.get("id")):
            if kind == "protein":
                mods = {int(m["position"]): _strip_ccd(m.get("ccd"))
                        for m in (body.get("modifications") or []) if m.get("position")}
                seq = body.get("sequence") or ""
                out.entities[eid] = Entity(eid, "polymer", len(seq),
                                           _polymer_components(seq, mods),
                                           cyclic=bool(body.get("cyclic")))
            elif kind == "ligand":
                code = _strip_ccd(body.get("ccd"))
                out.entities[eid] = Entity(eid, "ligand", 1, {1: code} if code else {})
            else:
                out.entities[eid] = Entity(eid, "ligand", 1, {})
    for item in rec.get("constraints") or []:
        bond = (item or {}).get("bond") or {}
        ends = _triples([bond.get("atom1"), bond.get("atom2")])
        if ends:
            out.bonds.append(ends)
        else:
            out.notes.append(f"unreadable bond constraint: {item!r}")
    return out


def _ids(value) -> List[str]:
    """An entity id, whether the format wrote one or a list of them."""
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]


def _triples(pair) -> Optional[Tuple[End, End]]:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    ends = []
    for item in pair:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return None
        try:
            ends.append(End(str(item[0]), int(item[1]), str(item[2])))
        except (TypeError, ValueError):
            return None
    return (ends[0], ends[1])


#: config filename suffix -> reader. AF2 is absent: a FASTA declares no bonds and no
#: components, so there is nothing here it could contradict.
READERS = (
    ("_seq_Protenix.json", read_protenix),
    ("_smiles_Protenix.json", read_protenix),
    ("_HighFold3.json", lambda p: read_af3(p, "HighFold3")),
    ("_AF3.json", read_af3),
    ("_BOLTZ2.yaml", read_boltz2),
    ("_BOLTZ2.yml", read_boltz2),
)


def read_config(path: Path) -> Optional[Declarations]:
    """Whichever reader matches this filename, or ``None`` if none does."""
    for suffix, reader in READERS:
        if path.name.endswith(suffix):
            return reader(path)
    return None


# --------------------------------------------------------------------------------------
# the chemistry: how many more bonds can this atom take?
# --------------------------------------------------------------------------------------

class Chemistry:
    """CCD lookups, cached, plus the one over-valence question this module asks.

    The cache matters: a benchmark of 291 chains names a few hundred distinct components and
    would otherwise rebuild ``ALA`` a thousand times.
    """

    def __init__(self, components, extra: Sequence[Path] = ()):
        """``components`` is a path to a CCD mmCIF, or an already-built ``CCDLibrary``.

        Accepting a live library matters: indexing ``components.cif`` costs real time, and
        ``check_config_fidelity`` has one open already. A second one would double that for
        no benefit — the CCD is read-only.
        """
        from modules.mmcif_reading.ccd_library import CCDLibrary

        self._libs = [components if isinstance(components, CCDLibrary)
                      else CCDLibrary(components)]
        for path in extra:
            self._libs.append(CCDLibrary(path))
        self._comp: Dict[str, object] = {}
        self._mol: Dict[str, object] = {}
        self._names: Dict[str, Dict[str, int]] = {}

    def component(self, code: str):
        """The CCD component, from the first library that has it."""
        code = (code or "").upper()
        if code in self._comp:
            return self._comp[code]
        found = None
        for lib in self._libs:
            if code and code in lib:
                found = lib.component(code)
                if found is not None:
                    break
        self._comp[code] = found
        return found

    def _molecule(self, code: str):
        """The component as an RDKit mol with hydrogens, which the valence rule needs.

        ``explicit_h=True`` is not optional. ``_make_room`` frees a slot by giving up a
        hydrogen — a cysteine sulfur bonded to a linker gives up ``HG`` — so a molecule
        built without hydrogens has no slots to free and every link looks impossible.
        """
        code = (code or "").upper()
        if code in self._mol:
            return self._mol[code]
        comp = self.component(code)
        mol = None
        if comp is not None:
            try:
                mol = comp.mol(explicit_h=True, assign_stereo=False, sanitize=False)
            except Exception:                                   # noqa: BLE001
                mol = None
        self._mol[code] = mol
        if mol is not None:
            self._names[code] = {a.GetProp("ccd_atom_id"): a.GetIdx()
                                 for a in mol.GetAtoms() if a.HasProp("ccd_atom_id")}
        return mol

    def has_atom(self, code: str, atom: str) -> Optional[bool]:
        """``None`` when the component could not be resolved, so "unknown" is not "absent"."""
        if self._molecule(code) is None:
            return None
        return atom in self._names.get((code or "").upper(), {})

    def overvalence(self, code: str, atom: str, n_new: int) -> Optional[str]:
        """Why ``atom`` cannot take ``n_new`` more bonds, or ``None`` if it can.

        Delegates to :func:`mol_assembly._make_room`, the same function ``assemble`` uses on
        the mmCIF side, so the two cannot disagree about what an atom can hold.
        """
        from rdkit import Chem

        from modules.mmcif_reading import mol_assembly as MA

        mol = self._molecule(code)
        if mol is None or n_new <= 0:
            return None
        idx = self._names.get((code or "").upper(), {}).get(atom)
        if idx is None:
            return None
        overvalent: List[str] = []
        MA._make_room(Chem.RWMol(mol), idx, n_new, f"{code}.{atom}", set(), [], None,
                      overvalent)
        return overvalent[0] if overvalent else None


# --------------------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------------------

@dataclass
class Finding:
    config: str
    model: str
    kind: str
    detail: str

    def as_row(self) -> dict:
        return {"config": self.config, "model": self.model, "finding": self.kind,
                "means": FINDINGS.get(self.kind, ""), "detail": self.detail}


def _implicit_counts(decl: Declarations, chem: Chemistry) -> Dict[Tuple[str, int, str], int]:
    """How many bonds the model will make at each atom without being asked.

    Only the backbone links along a polymer entity: every model in this comparison chains
    consecutive residues of one entity by their backbone. They have to be counted, or a
    mid-chain residue looks as though its backbone nitrogen were free when it is not.

    The two link atom names come from each component rather than being assumed to be ``N``
    and ``C`` — which they are for the standard residues, and are not for every modified one.
    """
    out: Counter = Counter()
    for ent in decl.entities.values():
        if ent.kind != "polymer" or ent.length < 2:
            continue
        for pos, code in ent.components.items():
            comp = chem.component(code)
            if comp is None:
                continue
            n_atom, c_atom = comp.n_terminal_link_atom, comp.c_terminal_link_atom
            if n_atom and (pos > 1 or ent.cyclic):
                out[(ent.entity_id, pos, n_atom)] += 1
            if c_atom and (pos < ent.length or ent.cyclic):
                out[(ent.entity_id, pos, c_atom)] += 1
    return dict(out)


def check(decl: Declarations, chem: Chemistry) -> List[Finding]:
    """Every internal contradiction in one config."""
    out: List[Finding] = []

    def add(kind: str, detail: str) -> None:
        out.append(Finding(decl.name, decl.model, kind, detail))

    for note in decl.notes:
        add("unknown_entity", note)

    # -- the bond list, as a list ------------------------------------------------------
    seen: Counter = Counter()
    for a, b in decl.bonds:
        if a == b:
            add("self_bond", f"{a} bonded to itself")
            continue
        seen[frozenset((a, b))] += 1
    for pair, n in seen.items():
        if n > 1:
            a, b = sorted(pair, key=str)
            add("duplicate_declaration", f"{a} - {b} declared {n} times")

    # -- each end, against the entity it names ----------------------------------------
    #: (entity, position, atom) -> how many distinct declared bonds land on it. Counted on
    #: the de-duplicated set: a bond declared twice is one bond asked for twice, and
    #: reporting it as an over-subscription as well would name one defect twice.
    load: Counter = Counter()
    for pair in seen:
        for end in pair:
            ent = decl.entities.get(end.entity)
            if ent is None:
                add("unknown_entity",
                    f"{end} names entity {end.entity!r}, which this config does not define")
                continue
            if end.position < 1 or end.position > max(ent.length, 1):
                add("position_out_of_range",
                    f"{end} is outside {ent.kind} entity {ent.entity_id} "
                    f"(1-{max(ent.length, 1)})")
                continue
            code = ent.components.get(end.position)
            if not code:
                add("unknown_component",
                    f"{end} sits at a position whose component the config does not name")
                continue
            present = chem.has_atom(code, end.atom)
            if present is None:
                add("unknown_component",
                    f"{end} is component {code}, which is not in the CCD given")
                continue
            if not present:
                add("unknown_atom", f"{end} names atom {end.atom!r}, which {code} "
                                    f"does not have")
                continue
            load[(end.entity, end.position, end.atom)] += 1

    # -- a declaration the model was going to make anyway ------------------------------
    implicit = _implicit_counts(decl, chem)
    for pair in seen:
        a, b = tuple(pair)
        if a.entity != b.entity or abs(a.position - b.position) != 1:
            continue
        ent = decl.entities.get(a.entity)
        if ent is None or ent.kind != "polymer":
            continue
        lo, hi = (a, b) if a.position < b.position else (b, a)
        if (implicit.get((lo.entity, lo.position, lo.atom))
                and implicit.get((hi.entity, hi.position, hi.atom))):
            add("redundant_backbone",
                f"{lo} - {hi} joins consecutive residues of one polymer entity, which "
                f"the model bonds itself")

    # -- the periodic table ------------------------------------------------------------
    for (entity, position, atom), n_declared in sorted(load.items()):
        ent = decl.entities[entity]
        code = ent.components[position]
        n_new = n_declared + implicit.get((entity, position, atom), 0)
        why = chem.overvalence(code, atom, n_new)
        if why:
            asked = f"{n_declared} declared"
            n_imp = implicit.get((entity, position, atom), 0)
            if n_imp:
                asked += f" + {n_imp} the model makes itself"
            add("overvalent_atom",
                f"{entity}/{position}.{atom} ({code}): {asked} -> {why}")
    return out


# --------------------------------------------------------------------------------------

def configs_under(root: Path, recurse: bool) -> List[Path]:
    """Every config a reader recognises, from the directory's own listing.

    Never ``glob`` on a constructed name: this Mac folds filename case and 9IFM has chain
    ids differing only in case, so a name built from a chain id can resolve to its
    lower-case twin. Listing and filtering cannot make that mistake.
    """
    paths: List[Path] = []
    walk: Iterable[Path] = root.rglob("*") if recurse else root.iterdir()
    for path in sorted(walk):
        if path.is_file() and any(path.name.endswith(s) for s, _ in READERS):
            paths.append(path)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, required=True,
                    help="a config directory, e.g. models_cofold_inputs_v8/protenix")
    ap.add_argument("--recurse", action="store_true",
                    help="descend into per-model subdirectories")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="central data store root holding components.cif and runtime outputs")
    ap.add_argument("--components", type=Path,
                    default=None,
                    help="the CCD mmCIF; the only external input this check needs")
    ap.add_argument("--extra-ccd", type=Path, nargs="*", default=[],
                    help="further CCD files, for components defined only in a user CCD")
    ap.add_argument("--out", type=Path, default=None, help="write findings to this TSV")
    ap.add_argument("--quiet", action="store_true", help="counts only, no per-finding lines")
    args = ap.parse_args(argv)
    if args.components is None:
        args.components = input_path("components.cif", data_dir=args.data_dir,
                                     legacy=Path("components.cif"))

    components = args.components.expanduser()
    if not components.is_file():
        ap.error(f"--components {components} is not a file")
    chem = Chemistry(components, [p.expanduser() for p in args.extra_ccd])

    paths = configs_under(args.configs, args.recurse)
    if not paths:
        print(f"no recognised config under {args.configs}"
              + ("" if args.recurse else "  (try --recurse)"))
        return 1

    findings: List[Finding] = []
    per_model: Counter = Counter()
    clean = 0
    for path in paths:
        decl = read_config(path)
        if decl is None:
            continue
        per_model[decl.model] += 1
        got = check(decl, chem)
        findings.extend(got)
        clean += not got

    print(f"checked {len(paths)} config(s): "
          + ", ".join(f"{m} {n}" for m, n in sorted(per_model.items())))
    print(f"  {clean} internally consistent, {len(paths) - clean} with at least one finding")

    by_kind: Dict[str, List[Finding]] = defaultdict(list)
    for f in findings:
        by_kind[f.kind].append(f)
    if not findings:
        print("\nno config contradicts itself.")
    for kind in FINDINGS:
        got = by_kind.get(kind)
        if not got:
            continue
        chains = sorted({f.config for f in got})
        print(f"\n{kind}  ({len(got)} in {len(chains)} config(s)) — {FINDINGS[kind]}")
        if not args.quiet:
            for f in got[:40]:
                print(f"    {f.config:24s} {f.detail}")
            if len(got) > 40:
                print(f"    ... and {len(got) - 40} more")

    unexpected = set(by_kind) - set(FINDINGS)
    for kind in sorted(unexpected):
        print(f"\n{kind}  ({len(by_kind[kind])}) — no description registered")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, delimiter="\t",
                               fieldnames=["config", "model", "finding", "means", "detail"])
            w.writeheader()
            w.writerows(f.as_row() for f in findings)
        print(f"\nwrote {args.out}  ({len(findings)} finding(s))")

    # A contradiction in an input is worth a non-zero exit: this is meant to gate a
    # submission, and a gate that always passes is not a gate.
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
