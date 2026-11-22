import argparse
import re
import sys
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
import gemmi
import networkx as nx
import logging
from collections import Counter, defaultdict

# The repo root, so the package-qualified imports below resolve when this file is run
# as a script. Every internal import in this repo names its directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pretzel_log import log
from modules.mmcif_reading.cif_values import read_category


LENGTH_UPPER_BOUND = 50

BFACTOR_RATIO_FLAG_THRESHOLD = 1.5     # peptide mean B / protein mean B
RMSD_SPREAD_FLAG_THRESHOLD = 3.0       # angstrom, CA-only, same-sequence chains
HIS_TAG_REGEX = re.compile(r"H{5,}")   # 5+ consecutive His = likely purification tag

STANDARD_AA_1LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
STANDARD_RESIDUES = set(STANDARD_AA_1LETTER.keys())
NUCLEIC_ACID_POLYMER_TYPES = {
    gemmi.PolymerType.Dna,
    gemmi.PolymerType.Rna,
    gemmi.PolymerType.DnaRnaHybrid,
}

# backbone atom names used to distinguish a true N'->C' amide macrocycle
# from a side-chain crosslink that merely sits on the terminal residues
BACKBONE_ATOMS = {"N", "C", "O", "CA", "OXT"}

# every column this stage adds; used to detect already-flagged rows and to
# drop/recompute cleanly on rerun
FLAG_COLUMNS = [
    "is_cyclic", "ssbond_chains", "headtotail_chains", "cyclization_method",
    "number_of_rings", "has_ncaa", "peptide_binding_partners",
    "peptide_incomplete_any", "peptide_residues_missing_atoms",
    "peptide_partial_occupancy_any", "peptide_bfactor_ratio_max",
    "peptide_bfactor_high", "peptide_conformational_spread_A",
    "peptide_high_conformational_spread", "peptide_sequences_derived",
    "data_collection_temp_K", "has_nucleic_acid", "is_his_tag",
    "multi_peptide_entry", "is_best_in_group", "passing", "failure_reason",
]

# columns that flagging/characterization READS from the input CSV, with the
# fallback value to synthesize if the column is missing. pdb_id and
# peptide_chains are the only truly required inputs. 
# this is so it works on other datasets as well.
OPTIONAL_INPUT_COLUMNS = {
    "peptide_sequences": "",      # HIS-tag fallback only
    "publication_title": None,    # grouping key in _pick_best_in_group
    "resolution": np.nan,         # tie-break score in _pick_best_in_group
    "r_free": np.nan,             # tie-break score in _pick_best_in_group
}


def _validate_and_normalize_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the dataframe has the columns flagging depends on.

    Only `pdb_id` and `peptide_chains` are truly required. Any other column
    that downstream code reads is synthesized with a safe default if missing,
    so a minimal input CSV (just pdb_id + peptide_chains) won't raise.
    """
    df = df.copy()

    required = ["pdb_id", "peptide_chains"]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise ValueError(
            f"input CSV is missing required column(s): {missing_required}. "
            f"At minimum it must contain: {required}"
        )

    # peptide_chains may be NaN for some rows; normalize to '' so the
    # `row["peptide_chains"].split(",")` calls in the checkers don't break
    df["peptide_chains"] = df["peptide_chains"].where(df["peptide_chains"].notna(), "")
    df["peptide_chains"] = df["peptide_chains"].astype(str).replace("nan", "")

    # synthesize any optional-but-read columns that are absent
    for col, default in OPTIONAL_INPUT_COLUMNS.items():
        if col not in df.columns:
            print(f"  [warn] input CSV missing '{col}'; filling with default "
                  f"({default!r})", file=sys.stderr)
            df[col] = default

    return df



def _parse_chain_list(val):
    """Mirrors the existing pipeline's parsing: row["peptide_chains"].split(",")."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if not isinstance(val, str) or not val.strip():
        return []
    return [c.strip() for c in val.split(",") if c.strip()]


def _load_structure(pdb_id, output_dir):
    cif_path = os.path.join(output_dir, f"{pdb_id}.cif")
    if not os.path.exists(cif_path):
        return None
    try:
        structure = gemmi.make_structure_from_block(gemmi.cif.read(cif_path).sole_block())
        structure.setup_entities()
        return structure
    except Exception as e:
        print(f"  [warn] failed to parse {pdb_id}.cif: {e}", file=sys.stderr)
        return None


### CHARACTERIZATION: CYCLIZATION ------------------

#: mmCIF's two spellings of "the identity operation". A `_struct_conn` record whose two
#: ends do not both sit in the same image joins the molecule to a periodic copy of itself
#: rather than to itself, and is not part of the asymmetric unit's chemistry.
IDENTITY_SYMMETRY = (None, "", ".", "?", "1_555")


#: mmCIF's spellings of "the identity operation". A `_struct_conn` record whose two ends
#: do not both sit in the same image joins the molecule to a periodic copy of itself
#: rather than to itself, and is not part of the asymmetric unit's chemistry.
IDENTITY_SYMMETRY = (None, "", ".", "?", "1_555")

#: The two atoms an ordinary peptide bond is made of.
AMIDE_ATOMS = {"N", "C"}


def _res_key(seq_id, ins_code):
    """One residue's key: its number and its insertion code together.

    Never the number alone. 9GXG chain D numbers residues 0, 0A, 6, 6A, 9, 9A: keyed on
    the number, 0A overwrites 0 and three residues disappear -- and with them the three
    side-chain bonds that make that peptide cyclic, so the chain reads as acyclic. Same
    trap in 9GH7-P and 9H8R-B.
    """
    code = (ins_code or "").strip()
    return f"{seq_id}{code}" if code not in ("", ".", "?") else str(seq_id)


def _read_struct_conn(block):
    cols = [
        "conn_type_id",
        "ptnr1_auth_asym_id", "ptnr1_auth_seq_id", "ptnr1_label_atom_id",
        "ptnr2_auth_asym_id", "ptnr2_auth_seq_id", "ptnr2_label_atom_id",
        # insertion codes, so a bond to residue 0A is not read as a bond to residue 0
        "pdbx_ptnr1_PDB_ins_code", "pdbx_ptnr2_PDB_ins_code",
        # symmetry, so a record crossing an operation can be skipped. 9OSC-C's only
        # "closure" is a covale from 1_555 to 5_554 -- a bond to the neighbouring cell's
        # copy of the peptide, which counted as intra-molecular made an open 7-mer look
        # cyclised head to tail.
        "ptnr1_symmetry", "ptnr2_symmetry",
    ]
    rows = []
    for row in block.find("_struct_conn.", cols):
        rows.append({col: (row.str(i) if row.has(i) else None) for i, col in enumerate(cols)})
    return rows


def _polymer_positions(block):
    """``{auth_chain: {residue key: label_seq_id}}`` from ``_pdbx_poly_seq_scheme``.

    The polymer's own numbering, which is what the backbone runs along. Two reasons not to
    use ``auth_seq_id`` adjacency for that, both measured on this entry set:

    * **auth numbering has gaps the polymer does not.** 9PMW chain E numbers its residues
      1, 2, 4, 5 ... while label_seq runs 1..17 unbroken -- the deposition simply skips 3
      as a number. Reading "b - a == 1" as "these two are bonded" broke the backbone at
      that gap, so the macrocycle was not a cycle and the chain was reported not cyclic at
      all. 251 of the 363 passing entries have at least one such gap.
    * **anything numbered near the peptide gets joined to it.** Ligands, glycans and ions
      filed under the same auth chain are numbered 101, 102, 103 ..., and consecutive
      numbering made a backbone out of four unrelated A2G sugars. That invented the only
      rings 8PN3-D, 8S6K-M, 8S73-M, 9GRF-M and 9GRJ-M ever had.

    A residue absent from this table is not part of the polymer. It is still a node in the
    graph -- a linker really can bridge two positions -- but it is never joined to another
    residue by numbering alone.
    """
    out = {}
    for r in read_category(block, "_pdbx_poly_seq_scheme."):
        chain = r.get("pdb_strand_id") or r.get("asym_id")
        auth = r.get("pdb_seq_num") or r.get("auth_seq_num")
        label = r.get("seq_id")
        if not (chain and auth and label):
            continue
        try:
            out.setdefault(chain, {})[_res_key(auth, r.get("pdb_ins_code"))] = int(label)
        except ValueError:
            continue
    return out


def _atom_elements(structure, chain_id):
    """``{(residue key, atom name): element}`` for one auth chain, from the coordinates.

    The element comes from ``_atom_site.type_symbol``, which the deposition states, so a
    bond can be typed by chemistry instead of by the name someone gave the atom or by the
    label the depositor chose. Two things that fixes, both real here:

    * ``SG`` is what a *standard* cysteine calls its sulfur. 8FVM-C's YC3 calls its ``S2``
      and bonds it to A1BC0's ``SG``; that is a disulfide and a name test cannot see it.
    * ``conn_type_id`` is what was typed, not what the atoms are. 9UWI-C records a genuine
      ``SG``-``SG`` bond as ``covale``, and trusting the label called it a staple.
    """
    out = {}
    for chain in structure[0]:
        if chain.name != chain_id:
            continue
        for res in chain:
            key = _res_key(res.seqid.num, res.seqid.icode)
            for atom in res:
                out[(key, atom.name.upper())] = atom.element.name.upper()
    return out


#: Longest N-to-C distance still read as the peptide bond closing a chain head to tail.
#: An amide is 1.32-1.35 A; 1.50 A leaves room for a low-resolution model without coming
#: near a non-bonded contact, which starts around 2.8 A. Nothing else in a peptide puts a
#: terminal backbone N and a terminal backbone C this close, so the test does not need a
#: second criterion.
HEAD_TO_TAIL_MAX_A = 1.50


def _atom_positions(structure, chain_id):
    """``{(residue key, atom name): position}`` for one auth chain, from the coordinates."""
    out = {}
    for chain in structure[0]:
        if chain.name != chain_id:
            continue
        for res in chain:
            key = _res_key(res.seqid.num, res.seqid.icode)
            for atom in res:
                out[(key, atom.name.upper())] = atom.pos
    return out


def _classify_chain(chain_id, seq_ids, conn_rows, label_seq=None, elements=None,
                    positions=None):
    """
    Build the residue graph for one peptide chain and classify how it is
    cyclized. Returns (is_cyclic, n_rings, methods_set, is_headtotail,
    is_ssbond_headtotail).

    Classification uses TWO axes:
      - topology: does the bond join the chain's free N terminus to its free C terminus?
      - chemistry/atoms: is it a disulfide, a true backbone (N-C) amide, or a side-chain
        crosslink? The ATOMS decide, not the conn_type_id the depositor wrote.

    ``seq_ids`` are residue keys from :func:`_res_key` (number plus insertion code).
    ``label_seq`` maps those keys to the polymer's own seq_id (:func:`_polymer_positions`)
    and ``elements`` maps (residue key, atom name) to an element (:func:`_atom_elements`).
    Both default to empty so an older caller still runs, but every rule below is more
    accurate with them and their docstrings name the entries that were wrong without.

    Six rules, each replacing one that was measurably wrong on this entry set:

    1. **The backbone follows the polymer, not the numbering** -- see
       :func:`_polymer_positions`.
    2. **A declared junction that is not C-N replaces the implicit peptide bond.** 9PUL-E
       declares 10.CD-11.N between two adjacent positions, so residue 10's carbonyl is
       free and the chain's C terminus is residue 10, not 11.
    3. **A bond is cyclising only if it is itself on a ring** -- its two ends still
       connected once it is removed. The old test asked whether both ends appeared in
       *some* cycle, which every residue of a macrocycle does.
    4. **Head to tail means both ends are free**: the amide reaches an N no other peptide
       bond reaches and a C no other peptide bond leaves. Testing "joins the smallest and
       largest auth number" instead made a glycerol at 101 the C terminus of 9GVU-D and
       lost its genuine closure.
    5. **A head-to-tail closure is found even when nobody declared it.** Only that one
       shape, and only by distance between the two backbone termini -- see RULE 6 below for
       why this is not general bond perception.
    6. **An ordinary peptide bond is not a staple.** A deposition writes a ``covale``
       record for every link involving a non-standard residue, and a cyclic peptide is
       mostly non-standard residues -- 2,277 such records over 482 chains here. Scored as
       crosslinks they made "stapled" the most common annotation in the file.
    """
    if len(seq_ids) < 3:
        return False, 0, set(), False, False

    label_seq = label_seq or {}
    elements = elements or {}
    positions = positions or {}

    def element(key, atom):
        """The atom's element, falling back to its name when the coordinates are silent."""
        el = elements.get((key, atom.upper()))
        if el:
            return el
        name = atom.upper()
        return "S" if name.startswith("S") and name != "SE" else ""

    # --- the declared bonds, once symmetry images and cross-chain records are out -----
    declared = []            # (key1, key2, conn_type, atom1, atom2)
    seen_bonds = set()       # atom-level ends already taken, so altloc records count once
    for conn in conn_rows:
        conn_type = (conn.get("conn_type_id") or "").lower()
        if conn_type not in ("covale", "disulf"):
            continue
        if (conn.get("ptnr1_auth_asym_id") != chain_id
                or conn.get("ptnr2_auth_asym_id") != chain_id):
            continue
        if (conn.get("ptnr1_symmetry") not in IDENTITY_SYMMETRY
                or conn.get("ptnr2_symmetry") not in IDENTITY_SYMMETRY):
            continue
        n1, n2 = conn.get("ptnr1_auth_seq_id"), conn.get("ptnr2_auth_seq_id")
        if not n1 or not n2:
            continue
        k1 = _res_key(n1, conn.get("pdbx_ptnr1_PDB_ins_code"))
        k2 = _res_key(n2, conn.get("pdbx_ptnr2_PDB_ins_code"))
        if k1 == k2 or k1 not in seq_ids or k2 not in seq_ids:
            continue
        a1 = (conn.get("ptnr1_label_atom_id") or "").upper()
        a2 = (conn.get("ptnr2_label_atom_id") or "").upper()
        # One bond can have several records -- one per alternate conformation, which is the
        # correct encoding and not a duplicate. They are the same bond, so they are counted
        # once: 9HGD chain D writes its head-to-tail closure twice, and counting both made
        # the closure look like a second peptide bond reaching that nitrogen, which turned
        # a head-to-tail macrocycle into a staple. Chain B of the same entry, with one
        # record, was right -- so the two identical peptides disagreed.
        ends = frozenset(((k1, a1), (k2, a2)))
        if ends in seen_bonds:
            continue
        seen_bonds.add(ends)
        declared.append((k1, k2, conn_type, a1, a2))

    # --- the polymer backbone --------------------------------------------------------
    polymer = {k: label_seq[k] for k in seq_ids if k in label_seq}
    by_label = {}
    for k, pos in polymer.items():
        by_label.setdefault(pos, k)
    # RULE 2: a declared junction between two adjacent positions that is not C-N says the
    # peptide bond is not there. Keyed on the residue pair, so it is found either way round.
    overridden = {frozenset((k1, k2)) for k1, k2, _, a1, a2 in declared
                  if {a1, a2} != AMIDE_ATOMS
                  and k1 in polymer and k2 in polymer
                  and abs(polymer[k1] - polymer[k2]) == 1}

    graph = nx.Graph()
    graph.add_nodes_from(seq_ids)
    backbone_pairs = set()
    if polymer:
        for pos, k in sorted(by_label.items()):
            nxt = by_label.get(pos + 1)
            if nxt is None or frozenset((k, nxt)) in overridden:
                continue
            graph.add_edge(k, nxt)
            backbone_pairs.add(frozenset((k, nxt)))
    else:
        # no polymer table for this chain: fall back to the old numbering adjacency rather
        # than silently reporting every such chain acyclic
        def _num(k):
            digits = "".join(ch for ch in k if ch.isdigit() or ch == "-")
            return int(digits) if digits.lstrip("-") else 0
        ordered = sorted(seq_ids, key=_num)
        for a, b in zip(ordered, ordered[1:]):
            if _num(b) - _num(a) == 1:
                graph.add_edge(a, b)
                backbone_pairs.add(frozenset((a, b)))

    # RULE 6: a head-to-tail closure the deposition never declares.
    #
    # Everything above reads _struct_conn, so a bond nobody wrote down is invisible -- and
    # a deposition is not obliged to declare one. 9DYZ is the case: an eight-residue cyclic
    # peptide whose real closure, VAL@1.N-GLY@8.C at 1.323 A, appears nowhere in the table,
    # while the record it DOES carry crosses a symmetry operation and is correctly skipped.
    # Read from declared bonds alone that peptide is a linear octamer, which it is not.
    #
    # Deliberately narrow. Perceiving bonds from distance in general would trade this one
    # false negative for several false positives: over the 365 structures on hand, a general
    # scan turns up contacts like GLN.NE2-GLN.OE1 at 0.93 A that are modelling artefacts
    # rather than bonds, and each would become a spurious "stapled". Two backbone termini
    # within 1.5 A of each other have only one chemical explanation, so this looks for that
    # and nothing else. General bond perception is characterize_peptides' job, and it has
    # the CCD and the valence checks to do it safely.
    inferred_head_to_tail = None
    if positions and len(by_label) >= 3:
        first, last = by_label[min(by_label)], by_label[max(by_label)]
        n_end, c_end = positions.get((first, "N")), positions.get((last, "C"))
        already = any({k1, k2} == {first, last} for k1, k2, _, _, _ in declared)
        if (n_end is not None and c_end is not None and not already
                and n_end.dist(c_end) <= HEAD_TO_TAIL_MAX_A):
            inferred_head_to_tail = (last, first, "inferred", "C", "N")
            declared.append(inferred_head_to_tail)

    for k1, k2, _, _, _ in declared:
        graph.add_edge(k1, k2)

    cycles = nx.cycle_basis(graph)
    if not cycles:
        return False, 0, set(), False, False

    # --- which backbone N and C are already spoken for -------------------------------
    # An implicit peptide bond consumes the earlier residue's C and the later one's N; so
    # does a declared C-N amide. Counted rather than collected as a set, because the test
    # below has to ask "is anything OTHER than this bond using that atom?".
    n_uses, c_uses = Counter(), Counter()
    for pair in backbone_pairs:
        earlier, later = sorted(pair, key=lambda k: polymer.get(k, 0))
        c_uses[earlier] += 1
        n_uses[later] += 1
    for k1, k2, _, a1, a2 in declared:
        if {a1, a2} != AMIDE_ATOMS or frozenset((k1, k2)) in backbone_pairs:
            continue                      # not an amide, or already counted as the polymer's
        c_end, n_end = (k1, k2) if a1 == "C" else (k2, k1)
        c_uses[c_end] += 1
        n_uses[n_end] += 1
    #: the residues whose backbone N / C a peptide bond reaches at all, for the disulfide
    #: terminal test, which is about the residues rather than about the bonded atoms
    n_taken = {k for k, n in n_uses.items() if n}
    c_taken = {k for k, n in c_uses.items() if n}

    def on_ring(k1, k2):
        """RULE 3: are the two ends still connected without this bond?"""
        trimmed = graph.copy()
        trimmed.remove_edge(k1, k2)
        return nx.has_path(trimmed, k1, k2)

    methods = set()
    is_headtotail = False
    is_ssbond_headtotail = False

    for k1, k2, conn_type, a1, a2 in declared:
        if not graph.has_edge(k1, k2) or not on_ring(k1, k2):
            continue

        both_sulfur = element(k1, a1) == "S" and element(k2, a2) == "S"
        is_amide = {a1, a2} == AMIDE_ATOMS
        adjacent = frozenset((k1, k2)) in backbone_pairs
        # RULE 4: free at both ends -- no OTHER peptide bond reaches that N, and none
        # leaves that C, so the two residues are the chain's actual termini. Adjacent
        # positions are excluded first: an ordinary peptide bond between neighbours passes
        # the free-ends test trivially at the end of a chain, and 9PMW-C's acetyl would
        # otherwise read as a head-to-tail closure.
        joins_free_ends = False
        if is_amide and not adjacent:
            c_end, n_end = (k1, k2) if a1 == "C" else (k2, k1)
            joins_free_ends = n_uses[n_end] <= 1 and c_uses[c_end] <= 1

        if both_sulfur:
            # a disulfide joining the two termini closes the ring the backbone leaves open,
            # so the test is on the residues' free ends rather than on the bonded atoms
            if _terminal_pair(k1, k2, polymer, n_taken, c_taken):
                methods.add("head to tail (disulfide)")
                is_headtotail = True
                is_ssbond_headtotail = True
            else:
                methods.add("inner disulfide")
        elif is_amide and joins_free_ends:
            methods.add("head to tail (backbone amide)")
            is_headtotail = True
        elif is_amide and adjacent:
            # the polymer's own peptide bond, written out because a non-standard residue
            # is involved. It lies on the macrocycle but it is not what closes it.
            continue
        else:
            # a genuine crosslink: side chain to side chain, or through a linker
            methods.add("stapled")

    return True, len(cycles), methods, is_headtotail, is_ssbond_headtotail


def _terminal_pair(k1, k2, polymer, n_taken, c_taken):
    """Do these two residues sit at the two ends of the polymer?

    Used for a head-to-tail disulfide, where the ring is closed by two terminal cysteine
    side chains rather than by the backbone: the backbone stays open, so the test is on the
    residues rather than on the bonded atoms. A residue is at an end when its own backbone
    N (for the first) or C (for the last) is not consumed by a peptide bond.
    """
    if k1 not in polymer or k2 not in polymer:
        return False
    first = k1 if polymer[k1] < polymer[k2] else k2
    last = k2 if first is k1 else k1
    return first not in n_taken and last not in c_taken



def cyclic_checker(df, file_path):
    is_cyclic_col = []
    ssbond_chains_col = []
    headtotail_chains_col = []
    cyclization_method_col = []
    number_of_rings_col = []

    for _, row in df.iterrows():
        pdb_id = row["pdb_id"]
        peptide_chains = set(_parse_chain_list(row.get("peptide_chains")))
        is_cyclic = False
        ssbond_chains = []
        headtotail_chains = []
        methods = set()
        # ring count is taken from ONE representative peptide chain, not summed
        # across identical repeated copies. keyed by the chain's residue-id
        # signature so genuinely distinct peptides still count separately.
        rings_by_signature = {}

        try:
            block = gemmi.cif.read(os.path.join(file_path, f"{pdb_id}.cif")).sole_block()
            conn_rows = _read_struct_conn(block)
            polymer_positions = _polymer_positions(block)
            structure = _load_structure(pdb_id, file_path)
            if structure is None:
                raise ValueError("structure failed to load")
            model = structure[0]

            for chain_id in peptide_chains:
                matching_chains = [c for c in model if c.name == chain_id]
                if not matching_chains:
                    continue

                # keyed on number AND insertion code -- 9GXG-D has 0 and 0A, and the
                # number alone collapses them into one node, taking three side-chain
                # bonds with it
                seq_ids = set()
                for chain in matching_chains:
                    for r in chain:
                        if r.name != "HOH":
                            seq_ids.add(_res_key(r.seqid.num, r.seqid.icode))

                is_cyc, n_rings, chain_methods, ht, ss_ht = _classify_chain(
                    chain_id, seq_ids, conn_rows,
                    label_seq=polymer_positions.get(chain_id),
                    elements=_atom_elements(structure, chain_id),
                    positions=_atom_positions(structure, chain_id),
                )
                if not is_cyc:
                    continue

                is_cyclic = True
                methods |= chain_methods
                if ht:
                    headtotail_chains.append(chain_id)
                if ss_ht:
                    ssbond_chains.append(chain_id)

                # dedupe repeated peptide copies: same residue signature +
                # same ring count contributes only once
                # keys now carry an insertion code, so they no longer parse as ints
                signature = (tuple(sorted(seq_ids)), n_rings)
                rings_by_signature[signature] = n_rings

        except Exception as e:
            print(f"{pdb_id} failed: {e}")
            is_cyclic = None
            ssbond_chains = []
            headtotail_chains = []
            methods = set()
            rings_by_signature = {}

        is_cyclic_col.append(is_cyclic)
        ssbond_chains_col.append(",".join(sorted(set(ssbond_chains))))
        headtotail_chains_col.append(",".join(sorted(set(headtotail_chains))))
        cyclization_method_col.append(";".join(sorted(methods)))

        if is_cyclic is None:
            number_of_rings_col.append(None)
        elif not is_cyclic:
            number_of_rings_col.append(0)
        else:
            # number of rings for a single (representative) peptide:
            # take the max ring count among distinct peptide signatures
            number_of_rings_col.append(max(rings_by_signature.values(), default=0))

    # index=df.index, because a Series assigned into a DataFrame aligns on the index and a
    # bare one carries a fresh 0..n-1. On a frame read straight from the CSV those agree
    # and nothing shows; on a filtered frame they do not, and every value silently becomes
    # NA -- which reads downstream as "cyclicity unknown" and drops the row from `passing`.
    df["is_cyclic"] = pd.Series(is_cyclic_col, index=df.index, dtype="boolean")
    df["ssbond_chains"] = ssbond_chains_col
    df["headtotail_chains"] = headtotail_chains_col
    df["cyclization_method"] = cyclization_method_col
    df["number_of_rings"] = pd.Series(number_of_rings_col, index=df.index, dtype="Int64")
    return df


### CHARACTERIZATION: NONCANONICAL RESIDUES ------------------

def noncanonical_checker(df, file_path):
    results = []
    for _, row in df.iterrows():
        pdb_id = row["pdb_id"]
        peptide_chains = set(row["peptide_chains"].split(",")) if row["peptide_chains"] else set()
        has_ncaa = False
        try:
            structure = _load_structure(pdb_id, file_path)
            if structure is None:
                raise ValueError("structure failed to load")
            model = structure[0]
            for chain in model:
                if chain.name not in peptide_chains:
                    continue
                for residue in chain:
                    if residue.name not in STANDARD_RESIDUES and residue.name != "HOH":
                        has_ncaa = True
                        break
                if has_ncaa:
                    break
        except Exception as e:  # noqa: BLE001 - gemmi raises several unrelated types
            # None here is NOT "no non-standard residues"; it is "we could not look".
            # Reported because the two are indistinguishable in the column, and
            # characterize_peptides cross-checks this flag against the CCD downstream.
            log(f"  [warn] {pdb_id}: could not read residues for has_ncaa: {e}")
            has_ncaa = None
        results.append(has_ncaa)
    df["has_ncaa"] = results
    return df


### CHARACTERIZATION: PROTEIN-PEPTIDE INTERACTIONS ------------------

def PPI_checker(df, file_path, cutoff=4.5):
    results = []
    for _, row in df.iterrows():
        pdb_id = row["pdb_id"]
        peptide_chains = set(row["peptide_chains"].split(",")) if row["peptide_chains"] else set()
        partners_str = ""
        try:
            structure = _load_structure(pdb_id, file_path)
            if structure is None:
                raise ValueError("structure failed to load")
            model = structure[0]
            ns = gemmi.NeighborSearch(model, structure.cell, 5.0).populate()
            partners = {ch: set() for ch in peptide_chains}
            for chain in model:
                if chain.name not in peptide_chains:
                    continue
                for residue in chain:
                    for atom in residue:
                        marks = ns.find_atoms(atom.pos, "\0", radius=cutoff)
                        for mark in marks:
                            if mark.image_idx != 0:   # skip symmetry copies
                                continue
                            cra = mark.to_cra(model)
                            if cra.chain.name != chain.name:
                                partners[chain.name].add(cra.chain.name)
            # sorted on the chain id as well as on each partner list: `partners` is keyed
            # from a set, so its iteration order follows Python's per-process string
            # hashing and the same structure serialised to a different order on every run.
            # The content was always right; the text was not reproducible, which made this
            # column undiffable and put ~120 spurious rows in any comparison of a
            # regenerated list against the committed one.
            partners_str = "; ".join(f"{ch}->[{','.join(sorted(v))}]"
                                     for ch, v in sorted(partners.items()))
        except Exception as e:  # noqa: BLE001 - gemmi raises several unrelated types
            # This column is what characterize_peptides reads to decide which receptor
            # chains a peptide binds. A silent None reads downstream as "this peptide
            # contacts nothing", which excludes the entry for having no receptor -- a
            # curation outcome that should never come from an unreported exception.
            log(f"  [warn] {pdb_id}: could not compute binding partners: {e}")
            partners_str = None
        results.append(partners_str)
    df["peptide_binding_partners"] = results
    return df

### FLAGGING HELPERS ------------------

def _get_chain_sequence(st, chain_name):
    model = st[0]
    chain = model.find_chain(chain_name)
    if chain is None:
        return None
    entity = st.get_entity_of(chain.get_polymer())
    if entity is None or not entity.full_sequence:
        return None
    try:
        tokens = []
        for mon in entity.full_sequence:
            code = str(mon).split(",")[0].strip().upper()  # first alt if microheterogeneous
            one_letter = STANDARD_AA_1LETTER.get(code)
            tokens.append(one_letter if one_letter else f"({code})")
        return "".join(tokens)
    except Exception as e:  # noqa: BLE001 - gemmi raises several unrelated types
        log(f"  [warn] could not derive a sequence for entity {entity}: {e}")
        return None


def _chain_completeness(st, chain_name):
    model = st[0]
    chain = model.find_chain(chain_name)
    if chain is None:
        return None, None, None
    residues = [r for r in chain if r.het_flag != "W"]
    n_modeled = len(residues)

    missing_atoms = []
    for res in residues:
        n_heavy = sum(1 for a in res if not a.is_hydrogen())
        if n_heavy < 4:
            missing_atoms.append(res.seqid.num)

    entity = st.get_entity_of(chain.get_polymer())
    seq_len = len(entity.full_sequence) if entity and entity.full_sequence else None
    incomplete = (n_modeled < seq_len) if seq_len else None

    return n_modeled, incomplete, (missing_atoms or None)


def _chain_occupancy_bfactor(st, chain_name, all_peptide_chains):
    """all_peptide_chains: every peptide chain ID in this entry, so the
    'protein' baseline excludes ALL peptide copies, not just this one."""
    model = st[0]
    chain = model.find_chain(chain_name)
    if chain is None:
        return None, None

    pep_b = []
    low_occ = []
    for res in chain:
        if res.het_flag == "W":
            continue
        for atom in res:
            pep_b.append(atom.b_iso)
            if atom.occ < 1.0:
                low_occ.append(f"{res.name}{res.seqid.num}:{atom.name}={atom.occ:.2f}")

    protein_b = []
    for c in model:
        if c.name in all_peptide_chains:
            continue
        entity = st.get_entity_of(c.get_polymer())
        if entity is None or entity.polymer_type != gemmi.PolymerType.PeptideL:
            continue
        for res in c:
            if res.het_flag == "W":
                continue
            for atom in res:
                protein_b.append(atom.b_iso)

    ratio = None
    if pep_b and protein_b:
        mean_pep = sum(pep_b) / len(pep_b)
        mean_prot = sum(protein_b) / len(protein_b)
        if mean_prot:
            ratio = round(mean_pep / mean_prot, 2)

    occ_str = ", ".join(low_occ) if low_occ else None
    return occ_str, ratio


def _entry_temperature(pdb_id, output_dir):
    cif_path = os.path.join(output_dir, f"{pdb_id}.cif")
    if not os.path.exists(cif_path):
        return None
    try:
        block = gemmi.cif.read(cif_path).sole_block()
        temp = block.find_value("_diffrn.ambient_temp")
        if temp:
            return float(temp)
    except (ValueError, TypeError):
        # The only failure worth absorbing: the entry states a temperature that is not a
        # number. An unreadable file is a different problem and should raise -- it was
        # already read once, by the caller, to get here.
        pass
    return None


def _is_his_tag(sequences):
    for seq in sequences:
        if isinstance(seq, str) and HIS_TAG_REGEX.fullmatch(seq.upper()):
            return True
    return False


def _get_ca_coords(st, chain_name):
    model = st[0]
    chain = model.find_chain(chain_name)
    if chain is None:
        return None
    coords = {}
    for res in chain:
        if res.het_flag == "W":
            continue
        ca = res.find_atom("CA", "\0")
        if ca:
            coords[res.seqid.num] = np.array([ca.pos.x, ca.pos.y, ca.pos.z])
    return coords


def _kabsch_rmsd(coords_a, coords_b):
    common = sorted(set(coords_a) & set(coords_b))
    if len(common) < 3:
        return None
    A = np.array([coords_a[i] for i in common])
    B = np.array([coords_b[i] for i in common])

    A_c = A - A.mean(axis=0)
    B_c = B - B.mean(axis=0)
    H = A_c.T @ B_c
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    A_rot = (R @ A_c.T).T
    rmsd = np.sqrt(np.mean(np.sum((A_rot - B_c) ** 2, axis=1)))
    return rmsd


def _build_chain_table(df, output_dir):
    """
    Long/exploded table: one row per (pdb_id, chain_id), with sequence
    derived from the CIF and per-chain structural flags
    """
    rows = []
    structures = {}

    for _, row in df.iterrows():
        pdb_id = row["pdb_id"]
        chain_ids = _parse_chain_list(row.get("peptide_chains"))

        if pdb_id not in structures:
            structures[pdb_id] = _load_structure(pdb_id, output_dir)
        st = structures[pdb_id]

        if not chain_ids:
            continue

        for chain_name in chain_ids:
            if st is None:
                rows.append({
                    "pdb_id": pdb_id, "chain_id": chain_name, "sequence": None,
                    "n_modeled_residues": None, "incomplete": None,
                    "residues_missing_atoms": None, "partial_occupancy": None,
                    "bfactor_ratio": None,
                })
                continue

            seq = _get_chain_sequence(st, chain_name)
            n_modeled, incomplete, missing_atoms = _chain_completeness(st, chain_name)
            occ_str, ratio = _chain_occupancy_bfactor(st, chain_name, set(chain_ids))
            rows.append({
                "pdb_id": pdb_id, "chain_id": chain_name, "sequence": seq,
                "n_modeled_residues": n_modeled, "incomplete": incomplete,
                "residues_missing_atoms": missing_atoms, "partial_occupancy": occ_str,
                "bfactor_ratio": ratio,
            })

    return pd.DataFrame(rows), structures


def _conformational_spread(chain_df, structures):
    """group chain-level rows by CIF-derived sequence (across ALL entries
    and chains) and compute max pairwise CA RMSD per chain's group."""
    chain_df = chain_df.copy()
    chain_df["conformational_spread_A"] = None
    chain_df["high_conformational_spread"] = False

    if chain_df.empty:
        return chain_df

    for seq, group in chain_df.groupby("sequence"):
        if len(group) < 2 or not isinstance(seq, str) or not seq:
            continue

        coords_by_key = {}
        for idx, r in group.iterrows():
            st = structures.get(r["pdb_id"])
            if st is None:
                continue
            coords = _get_ca_coords(st, r["chain_id"])
            if coords:
                coords_by_key[idx] = coords

        keys = list(coords_by_key.keys())
        max_rmsd = {k: 0.0 for k in keys}
        for a, b in itertools.combinations(keys, 2):
            r = _kabsch_rmsd(coords_by_key[a], coords_by_key[b])
            if r is not None:
                max_rmsd[a] = max(max_rmsd[a], r)
                max_rmsd[b] = max(max_rmsd[b], r)

        for idx, val in max_rmsd.items():
            chain_df.at[idx, "conformational_spread_A"] = round(val, 2)
            chain_df.at[idx, "high_conformational_spread"] = val > RMSD_SPREAD_FLAG_THRESHOLD

    return chain_df


def _rollup_chain_flags(chain_df, all_pdb_ids):

    if chain_df.empty:
        empty = pd.DataFrame({"pdb_id": all_pdb_ids})
        for col in ["peptide_incomplete_any", "peptide_residues_missing_atoms",
                    "peptide_partial_occupancy_any", "peptide_bfactor_ratio_max",
                    "peptide_bfactor_high", "peptide_conformational_spread_A",
                    "peptide_high_conformational_spread", "peptide_sequences_derived"]:
            empty[col] = None
        return empty

    def agg(group):
        return pd.Series({
            "peptide_incomplete_any": bool(group["incomplete"].fillna(False).any()),
            "peptide_residues_missing_atoms": {
                cid: atoms for cid, atoms in zip(group["chain_id"], group["residues_missing_atoms"])
                if atoms
            } or None,
            "peptide_partial_occupancy_any": bool(group["partial_occupancy"].notna().any()),
            "peptide_bfactor_ratio_max": group["bfactor_ratio"].max(),
            "peptide_bfactor_high": bool((group["bfactor_ratio"].fillna(0) > BFACTOR_RATIO_FLAG_THRESHOLD).any()),
            "peptide_conformational_spread_A": group["conformational_spread_A"].max(),
            "peptide_high_conformational_spread": bool(group["high_conformational_spread"].fillna(False).any()),
            "peptide_sequences_derived": sorted(set(s for s in group["sequence"] if s)),
        })

    rolled = chain_df.groupby("pdb_id").apply(agg).reset_index()

    # ensure every pdb_id gets a row, even ones with no peptide chains parsed
    missing_ids = set(all_pdb_ids) - set(rolled["pdb_id"])
    if missing_ids:
        filler = pd.DataFrame({"pdb_id": list(missing_ids)})
        rolled = pd.concat([rolled, filler], ignore_index=True)

    return rolled


def _has_nucleic_acid(st) -> bool:
    """
    True if the structure contains a DNA, RNA, or DNA/RNA hybrid polymer
    entity anywhere in the entry (not just among the peptide chains).
    """
    if st is None:
        return False
    for entity in st.entities:
        if entity.entity_type == gemmi.EntityType.Polymer and entity.polymer_type in NUCLEIC_ACID_POLYMER_TYPES:
            return True
    return False


def _pick_best_in_group(df):
    """
    For entries with exactly one distinct (CIF-derived) peptide sequence,
    group by (sequence, normalized publication_title) and mark the best
    candidate. Entries with multiple distinct peptide sequences are
    flagged 'multi_peptide_entry' and left for manual review
    (is_best_in_group=None) since scoring heterogeneous peptides against
    one another doesn't collapse into a single number sensibly.
    """
    df = df.copy()

    def unique_seqs(val):
        if isinstance(val, list):
            return tuple(sorted(set(v for v in val if v)))
        return tuple()

    df["_unique_peptide_seqs"] = df["peptide_sequences_derived"].apply(unique_seqs)
    df["multi_peptide_entry"] = df["_unique_peptide_seqs"].apply(lambda s: len(s) > 1)
    df["is_best_in_group"] = None

    single_mask = df["_unique_peptide_seqs"].apply(len) == 1
    single_df = df[single_mask].copy()
    single_df["_seq_key"] = single_df["_unique_peptide_seqs"].apply(lambda s: s[0])

    if "publication_title" in df.columns:
        single_df["_pub_key"] = single_df["publication_title"].astype(str).str.strip().str.lower()
        group_cols = ["_seq_key", "_pub_key"]
    else:
        print(f"  [warn] 'publication_title' column not found; grouping by sequence only",
              file=sys.stderr)
        group_cols = ["_seq_key"]

    def _score(row):
        penalty = 0.0
        if row.get("is_cyclic") is not True:
            penalty += 1000
        if row.get("has_nucleic_acid") is True:
            penalty += 1000
        if row.get("peptide_incomplete_any"):
            penalty += 10
        if row.get("peptide_partial_occupancy_any"):
            penalty += 5
        if row.get("peptide_bfactor_high"):
            penalty += 5
        if row.get("is_his_tag"):
            penalty += 2
        res = row.get("resolution")
        rfree = row.get("r_free")
        res = float(res) if pd.notna(res) else 99.0
        rfree = float(rfree) if pd.notna(rfree) else 1.0
        return penalty + res + rfree

    df.loc[single_mask, "is_best_in_group"] = True  # default; groups >1 overwritten below
    for _, group in single_df.groupby(group_cols):
        if len(group) < 2:
            continue
        scores = group.apply(_score, axis=1)
        best_idx = scores.idxmin()
        df.loc[group.index, "is_best_in_group"] = False
        df.loc[best_idx, "is_best_in_group"] = True

    df = df.drop(columns=["_unique_peptide_seqs"])
    return df


### CHARACTERIZATION + FLAGGING ------------------

def characterize_peptides(df, output_dir):
    """Run all per-entry structural characterization checks
    (cyclization, noncanonical residues, protein-peptide interactions)."""
    print("  Checking cyclization...", file=sys.stderr)
    df = cyclic_checker(df, output_dir)
    print("  Checking for noncanonical residues...", file=sys.stderr)
    df = noncanonical_checker(df, output_dir)
    print("  Checking protein-peptide interactions...", file=sys.stderr)
    df = PPI_checker(df, output_dir)
    return df


#: Columns this stage computes from the mmCIFs. Dropped from the input before anything is
#: recomputed, so a run on an already-enriched list recomputes rather than collides with
#: itself: `_rollup_chain_flags` is merged in on `pdb_id`, and pandas answers a name clash
#: with `_x`/`_y` suffixes, after which `_pick_best_in_group` cannot find
#: `peptide_sequences_derived` and the whole stage raises KeyError. That made the script
#: unable to run on its own output, which is the one input a reproducibility check has.
RECOMPUTED_COLUMNS = (
    "is_cyclic", "ssbond_chains", "headtotail_chains", "cyclization_method",
    "number_of_rings", "has_ncaa", "peptide_binding_partners",
    "peptide_incomplete_any", "peptide_residues_missing_atoms",
    "peptide_partial_occupancy_any", "peptide_bfactor_ratio_max", "peptide_bfactor_high",
    "peptide_conformational_spread_A", "peptide_high_conformational_spread",
    "peptide_sequences_derived", "data_collection_temp_K", "has_nucleic_acid",
    "is_his_tag", "multi_peptide_entry", "is_best_in_group", "passing", "failure_reason",
)


def flag_peptides(df: pd.DataFrame, output_dir, length_upper_bound: int) -> pd.DataFrame:

    stale = [c for c in RECOMPUTED_COLUMNS if c in df.columns]
    if stale:
        print(f"  Dropping {len(stale)} column(s) this stage recomputes, so the run does "
              f"not merge against its own previous answer", file=sys.stderr)
        df = df.drop(columns=stale)

    df = _validate_and_normalize_input(df)
    all_pdb_ids = df["pdb_id"].tolist()

    # run characterization checks first so their columns are available for flagging
    df = characterize_peptides(df, output_dir)

    print("  Building per-chain structural QC table...", file=sys.stderr)
    chain_df, structures = _build_chain_table(df, output_dir)

    print("  Checking conformational spread across same-sequence chains...", file=sys.stderr)
    chain_df = _conformational_spread(chain_df, structures)

    print("  Rolling up chain-level flags to entry level...", file=sys.stderr)
    entry_flags = _rollup_chain_flags(chain_df, all_pdb_ids)
    df = df.merge(entry_flags, on="pdb_id", how="left")

    # temperature (entry-level, from CIF header)
    df["data_collection_temp_K"] = df["pdb_id"].apply(lambda pid: _entry_temperature(pid, output_dir))

    print("  Checking for DNA/RNA entities...", file=sys.stderr)
    df["has_nucleic_acid"] = df["pdb_id"].apply(lambda pid: _has_nucleic_acid(structures.get(pid)))

    # HIS-tag check: prefer CIF-derived sequences, fall back to the
    # peptide_sequences column (semicolon-separated) if a CIF failed to load
    def _his_tag_for_row(row):
        seqs = row.get("peptide_sequences_derived") or []
        if not seqs and isinstance(row.get("peptide_sequences"), str):
            seqs = row["peptide_sequences"].split(";")
        return _is_his_tag(seqs)

    df["is_his_tag"] = df.apply(_his_tag_for_row, axis=1)

    print("  Picking best entry within redundant sequence/publication groups...", file=sys.stderr)
    df = _pick_best_in_group(df)

    print("  Compiling passing designs:", file=sys.stderr)
    n_total = len(df)
    reasons: dict[str, int] = {}
    df["passing"] = True
    df["failure_reason"] = None

    def _apply_flag(mask, label):
        nonlocal df
        df.loc[mask, "passing"] = False
        df.loc[mask, "failure_reason"] = label
        reasons[label] = int(mask.sum())

    _apply_flag(df["is_cyclic"] != True, "not_cyclic_or_unknown")  # noqa: E712
    _apply_flag(df["has_nucleic_acid"] == True, "has_nucleic_acid_entities")  # noqa: E712
    _apply_flag(df["is_best_in_group"] == False, "redundant_not_best_in_group")  # noqa: E712
    _apply_flag(df["is_his_tag"] == True, "his_tag")  # noqa: E712

    # Handle the special case for high conformational spread
    if "peptide_high_conformational_spread" in df.columns:
        spread_flagged = df[df["peptide_high_conformational_spread"] == True]  # noqa: E712
        if len(spread_flagged):
            log(f"  [note] {len(spread_flagged)} entries have high conformational "
                f"spread but are NOT marked as failing -- review manually: "
                f"{spread_flagged['pdb_id'].tolist()}")

    log(f"Selected {df['passing'].sum()}/{n_total} entries for cofold config generation:")
    for label, n in reasons.items():
        log(f"  - flagged {n} for: {label}")
    log("-" * 60)

    return df


### CLI: STAGE 2 -- ENRICH peptides_list.csv IN PLACE ------------------

def main():
    """
    Read the entry-list CSV, compute flags for unflagged rows,
    and write the enriched CSV back to the same path.

    CIF files are read separately from --cif-dir.
    """
    data_root = (
        os.environ.get("DATA_DIR")
        or os.environ.get("PRETZEL_DATA_DIR")
        or os.environ.get("PRETZEL_EXTERNAL_ROOT")
    )
    root = Path(data_root) if data_root else Path(__file__).resolve().parents[1]
    default_csv = Path(
        os.environ.get("CSV") or str(root / "peptides_list.csv")
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=default_csv,
        help=(
            "CSV to enrich in place. Defaults to CSV, otherwise "
            "peptides_list.csv in the configured data root or repository root."
        ),
    )
    parser.add_argument(
        "--cif-dir",
        "--output-dir",
        dest="cif_dir",
        required=True,
        type=Path,
        help=(
            "Directory containing input CIF files. "
            "--output-dir is retained as a compatibility alias."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-flag every row, even ones already flagged.",
    )
    args = parser.parse_args()

    csv_path = args.input_csv
    cif_dir = args.cif_dir

    if not csv_path.exists():
        sys.exit(f"[error] {csv_path} not found.")

    df = pd.read_csv(csv_path)
    log(f"Loaded {len(df)} entries from {csv_path}")

    if "passing" in df.columns and not args.force:
        already = df["passing"].notna()
    else:
        already = pd.Series(False, index=df.index)

    to_flag = df[~already].copy()
    keep = df[already].copy()

    if to_flag.empty:
        log("All rows already flagged; nothing to do. Use --force to recompute.")
        return

    log(
        f"Flagging {len(to_flag)} new/unflagged entries "
        f"({len(keep)} already flagged, left untouched)..."
    )

    to_flag = to_flag.drop(
        columns=[column for column in FLAG_COLUMNS if column in to_flag.columns],
        errors="ignore",
    )

    flagged = flag_peptides(to_flag, cif_dir, LENGTH_UPPER_BOUND)

    result = (
        pd.concat([keep, flagged], ignore_index=True)
        if not keep.empty
        else flagged
    )
    result.to_csv(csv_path, index=False)
    log(f"Enriched CSV written to {csv_path} ({len(result)} entries total).")

if __name__ == "__main__":
    main()