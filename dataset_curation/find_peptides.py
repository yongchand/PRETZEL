import argparse
import sys
from pathlib import Path
import os
import pandas as pd

import requests
from rcsbapi.search import search_attributes as attrs
from rcsbapi.data import DataQuery
from rcsbapi.search import AttributeQuery


CIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"
FASTA_URL = "https://www.rcsb.org/fasta/entry/{pdb_id}"

### QUERY GLOBALS
EXPERIMENT_TYPES = ["ELECTRON CRYSTALLOGRAPHY", "ELECTRON MICROSCOPY", "EPR", "NEUTRON DIFFRACTION", "POWDER DIFFRACTION", "SOLUTION SCATTERING", "X-RAY DIFFRACTION"]
RESOLUTION = 3 # TODO (maybe): add specific resolution for each experiment type (i.e. 2.75 for xray, 3 for EM)
R_FREE = 0.5
LENGTH_UPPER_BOUND = 50
CUTOFF_DATE = "2023-06-01"

### HELPERS FOR GETTING DATA FROM RCSB ------------------

def find_peptides(resolution, r_free, length_upper):

    experiment_query = AttributeQuery(
        attribute="exptl.method",
        operator="in",
        value=EXPERIMENT_TYPES
    )

    query = (
        experiment_query
        & (attrs.entity_poly.rcsb_entity_polymer_type == "Protein")
        & (attrs.entity_poly.rcsb_sample_sequence_length <= length_upper)
        & (attrs.rcsb_accession_info.initial_release_date >= CUTOFF_DATE)
        & (attrs.rcsb_entry_info.resolution_combined <= resolution)
        & (
            (attrs.refine.ls_R_factor_R_free <= r_free)
            | ~attrs.refine.ls_R_factor_R_free.exists()
        )
    )

    entity_ids = list(query(return_type="polymer_entity"))
    entry_ids = sorted(set(eid.split("_")[0] for eid in entity_ids))

    return entry_ids

def fetch_data(ids):

    query = DataQuery(
        input_type="entries",
        input_ids=ids,
        return_data_list=[
            "rcsb_accession_info.deposit_date",
            "rcsb_entry_info.resolution_combined",
            "exptl.method",
            "refine.ls_R_factor_R_free",
            "rcsb_primary_citation.title",
            "polymer_entities.entity_poly.pdbx_seq_one_letter_code_can",
            "polymer_entities.entity_poly.rcsb_sample_sequence_length",
            "polymer_entities.entity_poly.rcsb_entity_polymer_type",
            "polymer_entities.polymer_entity_instances.rcsb_polymer_entity_instance_container_identifiers.auth_asym_id",
        ],
    )
    result = query.exec()
    return result.get("data", {}).get("entries", []) or []

def fetch_files(pdb_id, output_dir):
    # fetches cif and fasta files for a given PDB ID

    os.makedirs(output_dir, exist_ok=True)
    pdb_id = pdb_id.upper()
    saved = {"cif": None, "fasta": None}

    cif_path = os.path.join(output_dir, f"{pdb_id}.cif")
    try:
        resp = requests.get(CIF_URL.format(pdb_id=pdb_id), timeout=30)
        resp.raise_for_status()
        with open(cif_path, "w") as f:
            f.write(resp.text)
        saved["cif"] = cif_path
    except requests.RequestException as exc:
        print(f"  [{pdb_id}] failed to fetch CIF: {exc}")

    fasta_path = os.path.join(output_dir, f"{pdb_id}.fasta")
    try:
        resp = requests.get(FASTA_URL.format(pdb_id=pdb_id), timeout=30)
        resp.raise_for_status()
        with open(fasta_path, "w") as f:
            f.write(resp.text)
        saved["fasta"] = fasta_path
    except requests.RequestException as exc:
        print(f"  [{pdb_id}] failed to fetch FASTA: {exc}")

    return saved

### HELPERS FOR FORMATTING ------------------

def entries_to_dataframe(entries, max_length):
    df = pd.json_normalize(entries, sep=".")

    # explode polymer_entities into separate rows
    df = df.explode("polymer_entities").reset_index(drop=True)
    entity_fields = pd.json_normalize(df["polymer_entities"])
    df = pd.concat([df.drop(columns=["polymer_entities"]), entity_fields], axis=1)

    # same with polymer_entity_instances
    df = df.explode("polymer_entity_instances").reset_index(drop=True)
    df["auth_asym_id"] = df["polymer_entity_instances"].apply(
        lambda d: d["rcsb_polymer_entity_instance_container_identifiers"]["auth_asym_id"]
    )

    # clean up
    df["method"] = df["exptl"].apply(lambda e: e[0]["method"] if e else None)
    df["deposit_date"] = df["rcsb_accession_info.deposit_date"].str[:10]
    df["resolution"] = df["rcsb_entry_info.resolution_combined"].apply(min)
    df["r_free"] = df["refine"].apply(lambda r: r[0]["ls_R_factor_R_free"] if r else None)
    df["publication_title"] = df["rcsb_primary_citation.title"]
    df["is_peptide"] = (df["entity_poly.rcsb_entity_polymer_type"] == "Protein") & \
                        (df["entity_poly.rcsb_sample_sequence_length"] <= max_length)

    def summarize(g):
        peptide_rows = g[g["is_peptide"]]
        return pd.Series({
            "all_chain_ids": ",".join(sorted(g["auth_asym_id"])),
            "peptide_chains": ",".join(sorted(peptide_rows["auth_asym_id"])),
            "peptide_sequences": ";".join(peptide_rows["entity_poly.pdbx_seq_one_letter_code_can"].unique()),
            "deposit_date": g["deposit_date"].iloc[0],
            "resolution": g["resolution"].iloc[0],
            "r_free": g["r_free"].iloc[0],
            "publication_title": g["publication_title"].iloc[0],
            "method": g["method"].iloc[0],
        })

    return df.groupby("rcsb_id").apply(summarize).reset_index().rename(columns={"rcsb_id": "pdb_id"})

#  ------------------

def main():
    """
    Query RCSB, download CIF/FASTA files, and update the entry-list CSV.

    CIF/FASTA files go into --output-dir.
    The CSV goes to --output-csv, defaulting to the configured data root
    or the repository root.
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
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for downloaded CIF/FASTA files, not the CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=default_csv,
        help=(
            "Entry-list CSV to read/update. Defaults to CSV, otherwise "
            "peptides_list.csv in the configured data root or repository root."
        ),
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    csv_path = args.output_csv

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Searching RCSB for entries released since {CUTOFF_DATE}...",
        file=sys.stderr,
    )
    ids = find_peptides(RESOLUTION, R_FREE, LENGTH_UPPER_BOUND)

    db = None
    ids_to_drop = []
    if csv_path.exists():
        db = pd.read_csv(csv_path)
        existing_ids = set(db["pdb_id"].tolist())
        ids_to_drop = list(existing_ids - set(ids))
        ids = sorted(set(ids) - existing_ids)

    if len(ids) > 0:
        print(
            f"Found {len(ids)} new candidate entries. "
            "Fetching details to build dataframe...",
            file=sys.stderr,
        )
        entries = fetch_data(ids)
        result_df = entries_to_dataframe(entries, LENGTH_UPPER_BOUND)

        print(
            f"Fetching CIF and FASTA files for {len(ids)} entries...",
            file=sys.stderr,
        )
        for pdb_id in ids:
            if (
                (output_dir / f"{pdb_id}.cif").exists()
                and (output_dir / f"{pdb_id}.fasta").exists()
            ):
                continue
            fetch_files(pdb_id, output_dir)

        if db is not None:
            db = db[~db["pdb_id"].isin(ids_to_drop)]
            result_df = pd.concat([db, result_df], ignore_index=True)

        print(
            f"Total entries in database: {len(result_df)}",
            file=sys.stderr,
        )
        result_df.to_csv(csv_path, index=False)
        print(
            f"Raw RCSB data saved to {csv_path}. "
            "Run flag_peptides.py to add characterization/flag columns.",
            file=sys.stderr,
        )
    else:
        print(
            f"No new entries found. {len(ids_to_drop)} rows need to be dropped.",
            file=sys.stderr,
        )
        if db is not None:
            db = db[~db["pdb_id"].isin(ids_to_drop)]
            db.to_csv(csv_path, index=False)
            print(
                f"Total entries in database: {len(db)}",
                file=sys.stderr,
            )

if __name__ == "__main__":
    main()