<div align="center">
  <h1>
    <img src="assets/pretzel.png" width="350" style="margin-left: 15px; vertical-align: middle;" alt="pretzel">
  </h1>
</div>


A benchmark of **cyclic peptides from the RCSB PDB** and the co-folding model inputs built
from them, for four models: AlphaFold3, Boltz-2, HighFold3 and Protenix.

This repository does two things and stops:

1. **Curation.** From a list of PDB entries, read each peptide chain out of its mmCIF and
   write one description of it — what the molecule is, which bonds it has, which receptor
   chains it binds, and anything about it that needed special handling.
2. **Config building.** Turn that description into the input each of the four models
   expects, then check the configs against the depositions they came from.

It does not run predictions and does not draw figures. Those are two notebooks you run by
hand, and the predictions are your own GPU time.

All data can be found at [https://huggingface.co/datasets/yongchand/PRETZEL](https://huggingface.co/datasets/yongchand/PRETZEL). After downloading and unzipping the tar file, the `pretzel_db` directory can be placed under `/mnt/datastore` to automatically run with the provided notebooks. Otherwise, please update `DATA_DIR` to the relevant path in `notebooks/pretzel_ground_truth.ipynb` and `notebooks/pretzel_predictions_analysis.ipynb`.

---
## Quick start

### 1. Install dependencies and obtain the CCD

```bash
conda env create -f environment.yml
conda activate pretzel_env

# Skip this download if you already have components.cif.
curl -O https://files.wwpdb.org/pub/pdb/data/monomers/components.cif
```

The pipeline requires RCSB's Chemical Component Dictionary, `components.cif`.
It defaults to the copy in the repository root. To use another copy, set
`COMPONENTS=/absolute/path/to/components.cif` before the script command. As of September 23, 2026, this download does not have the most updated version of the RCSB CCD library. Therefore, please use Protenix's [gen_ccd_cache.py](https://github.com/bytedance/Protenix/blob/main/scripts/gen_ccd_cache.py) to generate the most up-to-date file. Additionally, we provide a `components_pretzel.cif` file used in our prediction runs in the Zenodo datastore.

### 2. Choose how to obtain the entry list

The curated entry list, `peptides_list.csv`, is not tracked in this repository.
Obtain it one of two ways:

**Query RCSB and save runtime data to an external store:**

```bash
FETCH=1 \
DATA_DIR=<DATA_DIR_PATH> \
./run_pipeline.sh
```

**Reuse an entry list already in the external store:**

```bash
DATA_DIR=<DATA_DIR_PATH> \
./run_pipeline.sh
```

This expects `<DATA_DIR_PATH>/peptides_list.csv` to exist. Populate it either
from the Zenodo archive (the `peptides_list.csv` included in `pretzel_db`,
placed under your `DATA_DIR`) or by running `FETCH=1` above to generate one
from RCSB.

## Important: variables go BEFORE the script name

`run_pipeline.sh` accepts configuration through **environment variables**.
It does not parse positional arguments or command-line options.

```bash
FETCH=1 DATA_DIR=<DATA_DIR_PATH> ./run_pipeline.sh
```


Alternatively, export variables before running the script:

```bash
export DATA_DIR=<DATA_DIR_PATH>
export COMPONENTS=<PATH_TO_COMPONENTS_CIF>

FETCH=1 ./run_pipeline.sh
```

Exports remain active in the current shell until changed or unset. A variable
assignment directly before the command applies only to that invocation.

Quote values containing spaces, for example `ONLY="9PUZ 24HR"`.

## Environment variable reference

All variables are optional. Unset **or empty** values use their defaults.

### Data-store selection

In the table below, `<root>` means the selected root, including either fallback.

### Input and output paths

Explicit nonempty path overrides take precedence over defaults derived from
the root. For example, an exported `CIF_DIR` continues to override the default
even when you supply a new `DATA_DIR`.

| Variable | Purpose | Default with a root | Default without a root |
|---|---|---|---|
| `CSV` | Entry-list input when `FETCH` is not `1`. FETCH replaces this selection; see below. | `<root>/peptides_list.csv` | `./peptides_list.csv` |
| `OUTPUT_DIR` | Processed-output directory; fidelity TSVs are written here. | `<root>/processed_data` | `./modules/processed_data` |
| `CONFIG_DIR` | Root for the four model config sets. | `<root>/cofold_inputs` | `<OUTPUT_DIR>/configs` |
| `CIF_DIR` | mmCIF cache/mirror. FETCH also writes FASTA files and its working CSV here. | `<root>/cifs` | `./modules/cifs` |
| `MANIFEST` | Output manifest file. `edge_cases.csv` is written beside it. | `<root>/peptide_manifest.json` | `<OUTPUT_DIR>/peptide_manifest.json` |
| `HF3_RESULTS` | Destination recorded in generated HighFold3 run scripts for future predictions. This pipeline does not run predictions. | `<root>/cofold_outputs/HighFold3` | `<OUTPUT_DIR>/highfold3_results` |
| `COMPONENTS` | Input Chemical Component Dictionary file. Not relocated by `DATA_DIR`. | `./components.cif` | `./components.cif` |
| `PRETZEL_DECISIONS` | Per-chain decision YAML path, exported to the pipeline stages. | `<CONFIG_DIR>/edge_case_decisions.yaml` | `<CONFIG_DIR>/edge_case_decisions.yaml` |

Important path details:

- The script changes its working directory to the directory containing
  `run_pipeline.sh`. Relative paths are therefore resolved from the repository
  root, not necessarily from the shell directory where you launched it.
  Absolute paths are recommended for external storage.
- With a central root, changing `OUTPUT_DIR` alone does **not** relocate
  `CONFIG_DIR`, `CIF_DIR`, `MANIFEST`, or `HF3_RESULTS`; their defaults remain
  rooted at `<root>`.
- Without a central root, those four defaults are derived from `OUTPUT_DIR`.
- `edge_cases.csv` has no separate environment override. Its location follows
  the parent directory of `MANIFEST`.
- Fidelity reports are written to
  `<OUTPUT_DIR>/config_fidelity_<model>.tsv`.
- Setting `DATA_DIR` does not move existing files, copy the curated input CSV,
  download `components.cif`, or configure separately run notebooks.

### Run controls

| Variable | Default | Behavior |
|---|---|---|
| `FETCH` | `0` | Only the exact value `1` runs `find_peptides.py` followed by `flag_peptides.py`. Any other value uses the selected CSV as-is. |
| `ONLY` | Empty | Space-separated PDB IDs for characterization and config building, e.g. `ONLY="9PUZ 24HR"`. It does not restrict the RCSB fetch or directly filter the validation commands. |
| `PYTHON` | `python3` | Python executable used for every stage. Set an executable name or path, not a command with extra arguments. |


## More examples

### Process a subset using an existing entry list

```bash
DATA_DIR=<DATA_DIR_PATH> \
ONLY="9PUZ 24HR" \
./run_pipeline.sh
```

Use a separate config directory if you need validation to consider only the new
subset: validation traverses the selected config directories, which may contain
configs from previous runs.

### Reuse a shared mmCIF mirror and CCD

```bash
DATA_DIR=<DATA_DIR_PATH> \
CIF_DIR=<CIF_DIR_PATH> \
COMPONENTS=<PATH_TO_COMPONENTS_CIF> \
./run_pipeline.sh
```

With `FETCH=1`, the working CSV and downloaded CIF/FASTA files would also be
written into that shared `CIF_DIR`.

### Choose a Python executable explicitly

```bash
DATA_DIR=<DATA_DIR_PATH> \
PYTHON=/opt/conda/envs/pretzel_env/bin/python \
./run_pipeline.sh
```

---

## What the pipeline does, in order

```
run_pipeline.sh
  │
  ├─ 0  [optional] fetch from RCSB     dataset_curation/find_peptides.py
  │                                      dataset_curation/flag_peptides.py
  │         or consume peptides_list.csv as an input (the default)
  │
  ├─ 1  parse the mmCIFs                 dataset_curation/characterize_peptides.py
  │         → peptide_manifest.json, edge_cases.csv
  │
  ├─ 2  build configs                    config_builders/build_configs_{protenix,af3,boltz2,highfold3}.py
  │         → one config set per model, with no MSA or template paths
  │
  ├─ 3  self-check                       config_validation/config_selfcheck.py
  │         → does any config, on its own terms, ask for something impossible?
  │
  ├─ 4  fidelity check                   config_validation/check_config_fidelity.py
  │         → does each config describe the deposition it came from?
  │
  └─ ══ full stop ══
```

**Three things it deliberately does not do.**

*MSA and template paths* are a separate pass. The builders emit bare configs; the scripts
in `modules/msa_templates/` fill alignment and template paths into already-written configs when you
have alignments to supply. Keeping them apart is what lets a config be rebuilt from the
manifest and compared byte-for-byte against the original.

*Predictions* are yours to run, with the config sets from stage 3.

*Figures* come from `notebooks/pretzel_ground_truth.ipynb`, which needs only
`processed_data/`, and a prediction notebook, which needs prediction outputs you supply.

---

## The layout

Directories are named for what they hold.

| directory | what is in it |
|---|---|
| `modules/mmcif_reading/` | everything that opens a deposited mmCIF: the atom and bond readers, the CCD, the bond reference table, the one altloc rule |
| `dataset_curation/` | the entry list, the manifest, the edge-case catalogue, and post-hoc merged-table builders |
| `modules/pretzel_shared/` | shared cyclization, manifest-layout, and config-writing helpers reused across the pipeline |
| `config_builders/` | manifest in, bare configs out. One builder per model |
| `modules/msa_templates/` | the separate pass that fills MSA and template paths into written configs |
| `config_validation/` | the two checks: config-alone, and config against the deposition |
| `analysis/` | measurements on the depositions — bond geometry, descriptors, `novelty/`, `pockets/` |
| `analysis/chem_eval/` | chemical validity of a prediction against its deposition — bonds, angles, torsions, ring closure, and the per-structure verdicts |
| `modules/figures/` | the drawing code and the shared style |
| `notebooks/` | the two notebooks that produce the figures |
| `assets/` | the logo the README shows |
| `modules/tests/` | the invariants that must not quietly stop being true |

**Three structural rules, asserted by `modules/tests/test_invariants.py`.**

`characterize_peptides.py` reads the mmCIFs once; everything downstream reads the manifest.
The regression for that is byte-identical configs built from the manifest and built from
the mmCIFs, which is a test.

`config_builders/` never writes an MSA or template path.

Imports point upstream only, in the order of the table above. The one exception is narrow
and deliberate: **`modules/figures/` may import an analysis module's vocabulary and its loaders,
never its computation.** `plot_pocket_chemistry` reads `pocket_chemistry.RESIDUE_CLASSES`
and `plot_pocket_tsne` reads `pocketlib.load_matrix`. Duplicating the residue-class
partition so the figure need not import it would leave two places able to disagree about
what "aromatic" means, which is worse than the import. The allowed pairs are listed in
`modules/tests/test_invariants.py`, in `ALLOWED_UPSTREAM`; anything else fails the test.

---

## The two inputs you have to supply

**`peptides_list.csv`** — the entry list. It is produced by `find_peptides.py` and
`flag_peptides.py`, and copy provided in the datastore was generated separately from the rest of this
tree. So it is **consumed as an input and checked**, not treated as ground truth:
`build_peptide_table.py --annotations ... --cyclization-out ...` compares its
`cyclization_method` column against what the mmCIFs actually say and reports the
disagreements.

**`components.cif`** — RCSB's Chemical Component Dictionary, about 500 MB. Every stage needs
it, because a cyclic peptide is mostly non-standard residues and the CCD is what says which
atoms and bonds each one has.

We provide scripts in `modules/mmcif_reading` that can be used to convert a Protenix-compatible `components.cif` file into versions that are compatible with Alphafold3 and Boltz2's infrastructure. Alphafold3 (and
Highfold3) will both throw errors for CCD blocks with missing `_chem_comp_bond.atom_id` loops. Boltz2 requires
the components to be converted into `.pkl` files to process using RDKit. Scripts `build_af3_ccd.py` and `build_boltz2_ccd.py` will take a Protenix-compatible `components.cif` and create updated CCD components files for the respective models.

---

## Reading the output

| file | what it is |
|---|---|
| `peptide_manifest.json` | one record per peptide chain: molecule, bonds, receptor chains, `cyclization_methods` (every method that closes the chain, declared bonds and distance-perceived ones alike), and an `edge_cases` list that is empty for an ordinary chain |
| `edge_cases.csv` | every chain that needed special treatment, one row per case, with a tier and what was done. **The first thing to look at when a count changes between runs** |
| `cyclization_classes.csv` | an optional per-chain cyclization table written by `build_peptide_table.py --cyclization-out`; it adds the collapsed class and, when `--annotations` is passed, the annotation agreement check |
| `config_fidelity_<model>.tsv` | one row per peptide chain per encoding: what the config asked for against what the deposition has |

`n` is nowhere a constant. It is **291 peptide chains** at the time of writing and changes
with the entry list; the notebook prints it and asserts only that the spine and the analyses
describe the same chains.

The figures are drawn on **285** of those 291. The six left out — chains C, D and E of
`9PMW` and of `9PN0` — have receptors of about 3,200 residues, over Protenix's hard
2,560-token input cap, so Protenix can be given no config for them and the other three
models are not given them either. That keeps one `n` across all four models instead of one
per model. They stay in the manifest and in both single-source-of-truth tables, flagged by
an `in_figure_set` column; `FIGURE_EXCLUDED` at the top of
`notebooks/pretzel_ground_truth.ipynb` is the one place the list lives.

---
## Important post-processing scripts

After generating configs and running co-folding predictions, use the scripts
below to prepare chain selections, merge prediction metrics, and generate
analysis tables.

### `dataset_curation/build_chain_map.py` — chain roles for RMSD calculation

Creates a two-sided chain-role lookup table for the reference ground-truth
structure and each model's corresponding complex.

This is needed by our PXMeter RMSD workflow because one biological peptide can
be represented as several polymer segments plus separate ligand entities.
Different models/config variants assign different chains to those pieces.
Selecting only one “peptide chain” can therefore omit part of the molecule.

The lookup identifies:

- The peptide's polymer segments.
- Attached ligand components belonging to the peptide, such as caps and
  cross-linkers.
- The receptor/target chains.

These roles are recorded separately for the reference and model sides so that
the RMSD implementation can select the complete peptide and intended targets.

Model-side chain roles are derived from the configs and manifest, not by
inspecting prediction files. Use the configs that actually generated the
predictions and confirm the outputs preserve the expected chain IDs.

**Arguments and defaults**

All path arguments are optional on the command line, but the resolved manifest,
reference CIF directory, and at least one model config directory must exist.

| Argument | Default with `--data-dir <root>` |
|---|---|
| `--manifest` | `<root>/peptide_manifest.json` |
| `--gt-cif-dir` | `<root>/cifs` |
| `--config-dirs` | Existing `AF3`, `Boltz2`, `HighFold3`, and `Protenix` directories under `<root>/cofold_inputs/` |
| `--output` / `-o` | `<root>/chain_map.csv` |
| `--only` | All PDB entries in the manifest |

Without a data root:

- Reference CIFs default to `modules/processed_data/cifs/`.
- Model directories default to `modules/processed_data/configs/<MODEL>/`.
- Output defaults to `validation/chain_map.csv` in the repository.

Missing automatically selected model directories are logged and skipped.
An explicitly supplied missing directory is an error.

Supplying `--config-dirs` replaces automatic model discovery: this example
processes only AF3 and Protenix.

```bash
python3 dataset_curation/build_chain_map.py \
    --data-dir <DATA_DIR_PATH> \
    --config-dirs \
        AF3=<CUSTOM_AF3_CONFIGS_DIR> \
        Protenix=<CUSTOM_PROTENIX_CONFIGS_DIR>
```

**Output**

A CSV with one row per discovered config, identified by
`pdb`, `chain`, `model`, and `config_variant`, with `config_file` provenance.

| Columns | Meaning |
|---|---|
| `ref_peptide_chains`, `model_peptide_chains` | Peptide chain selections on each side |
| `ref_ligand_chains`, `model_ligand_chains` | Separate ligand components belonging to the peptide |
| `ref_receptor_chains`, `model_receptor_chains` | Receptor/target chain selections |
| `ref_all_chains`, `model_all_chains` | Combined complex selections |

Chain lists are comma-separated. Reference selections use **`label_asym_id`**,
not author chain IDs: one author chain can contain multiple separately labelled
polymer and nonpolymer entities.

This is a chain-role lookup, not an atom correspondence or an RMSD calculation.
The reference and model chain lists need not have the same length and must not
be assumed to form one-to-one pairs by position.

Supply the chain map to the PXMeter RMSD workflow alongside the reference and
predicted structures. 

### `dataset_curation/build_peptide_table.py` — merged prediction-analysis table

Builds `peptide_merged.csv`, combining peptide chemistry, structural annotations,
cyclization classes, and any available RMSD and novelty results.

It merges existing tables; it does not run predictions, calculate RMSD, or
perform novelty searches.

**Arguments and defaults**

All input path arguments are optional on the command line. The resolved manifest
must exist. Automatically selected side tables are used when present and skipped
when absent. Explicitly supplied missing input files produce an error.

| Argument | Default with `--data-dir <root>` | Behavior |
|---|---|---|
| `--manifest` | `<root>/peptide_manifest.json` | Required file |
| `--rmsd` | `<root>/peptide_rmsd_results.csv` | Optional; used as the starting table when present |
| `--annotations` | `<root>/peptides_list.csv` | Optional cyclization agreement checks |
| `--novelty` | `<root>/processed_data/novelty/novelty_all.tsv` | Optional novelty/similarity results |
| `--output` | `<root>/peptide_merged.csv` | Merged output |
| `--manifest-csv` | Not written unless requested | Additional flattened-manifest output |
| `--cyclization-out` | Not written unless requested | Additional per-chain cyclization output |

`pxm_rmsd_results.csv` is a naming convention for externally generated RMSD
results, not an output of `run_pipeline.sh`.

Without a data root, the script looks for the RMSD and annotation CSVs in the
repository root and novelty results under `modules/processed_data/novelty/`.
The merged output defaults to the RMSD table's directory when RMSD is available,
otherwise the repository root.

Side tables can be CSV, TSV, or JSON.

**Override an input and request additional tables**

```bash
python3 dataset_curation/build_peptide_table.py \
    --data-dir <DATA_DIR_PATH> \
    --rmsd <CUSTOM_RMSD_CSV> \
    --manifest-csv <DATA_DIR_PATH>/processed_data/manifest_flat.csv \
    --cyclization-out <DATA_DIR_PATH>/processed_data/cyclization_classes.csv
```

**What the merged DataFrame holds**

- **Prediction results, when available:** all columns supplied by the RMSD table,
  including model, config variant, RMSD values, and other supplied metrics.
- **Peptide identity and representation:** PDB ID, reference peptide chain,
  category, duplicate-chain information, polymer segment and ligand entity
  counts, and whether the peptide can be represented as one chain.
- **Chemistry:** SMILES, residue-handling notes, declared bonds, implicit
  backbone bond counts, and selected bond-type/compatibility counts.
- **Targets:** receptor chain selections and noncontacting chains omitted from
  the config.
- **Cyclization:** manifest-derived per-chain classifications, including the
  collapsed category and optional annotation-agreement fields.
- **Novelty, when available:** columns supplied by the novelty table.

**Row structure and joins**

With RMSD results, the RMSD table is the starting table: typically one row per
peptide chain and model/config variant. Manifest-only peptides without an RMSD
row are not added.

Without RMSD results, the flattened manifest is the starting table. This allows
preparing peptide, cyclization, and novelty annotations before predictions are
available. All manifest rows are retained initially, including excluded and
duplicate-chain records; this is not automatically a buildable-only benchmark.

The joins use the available shared keys from `pdb` and `chain`. Supply both for
chain-level data: joining on `pdb` alone can mix peptides from the same entry.
Duplicate keys can multiply rows, so inspect the logged row counts and unmatched
counts.

By default, the script:

- Drops rows with `config_variant == "smiles"`; use `--keep-smiles` to retain them.
- Renames model `AF3` to `AlphaFold3`.
- Preserves overlapping columns with suffixes such as `_manifest`, `_cyc`,
  and `_novelty`.

Rerunning after RMSD results become available changes the output from a
manifest-based table to an RMSD-based table and overwrites the selected output.
Use different `--output` paths if both versions should be retained.

### Shared data-directory option

Both `dataset_curation/build_chain_map.py` and
`dataset_curation/build_peptide_table.py` support the `run_pipeline.sh` data-store
layout.

For example:

```bash
python3 dataset_curation/build_chain_map.py \
    --data-dir <DATA_DIR_PATH>

python3 dataset_curation/build_peptide_table.py \
    --data-dir <DATA_DIR_PATH>
```

Or export the root once:

```bash
export DATA_DIR=<DATA_DIR_PATH>

python3 dataset_curation/build_chain_map.py
python3 dataset_curation/build_peptide_table.py
```

Individual CLI path arguments override inferred defaults. Relative paths are
resolved from the current working directory, not from `--data-dir`.

These scripts infer the pipeline's standard layout; they do not automatically
inherit its individual `MANIFEST`, `CIF_DIR`, `CONFIG_DIR`, `OUTPUT_DIR`, or `CSV`
overrides. If the pipeline used custom locations, pass the corresponding script
arguments explicitly.

Without a data root, the manifest defaults to
`modules/processed_data/peptide_manifest.json` inside the repository.

### `analysis/chem_eval/run_chem_eval.sh` — chemical validity per structure

Checks each prediction's bonds, angles, dihedrals and ring closure against its
deposition, and writes one pass/fail row per engine and chain:

```bash
DATA_DIR=/mnt/datastore/peptide_db analysis/chem_eval/run_chem_eval.sh
```

Output is `$DATA_DIR/processed_data/chem_eval/chem_eval.csv`:

```
engine,pdb,chain,bond,angle,dihedral,ring
AF3,11MG,C,False,False,False,True
```

A cell is empty when the check could not run (no usable prediction, or no
macrocycle for `ring`). Useful overrides, placed before the script name:

| Variable | Effect |
| --- | --- |
| `DENSE=1` | also keep the ground-truth control, per-measurement tables, figures, reports and `per_chain_validity.tsv` |
| `MODELS="AF3 protenix:seq"` | engines to score (default `AF3 highfold3 boltz2 protenix:seq`) |
| `ONLY="11MG 8EI0"` | a subset of PDB ids, for a quick test |
| `ALL_SAMPLES=1` | score every sample, not only the top-ranked one; adds a `sample` column |
| `CIF_DIR`, `MANIFEST`, `PRED_ROOT`, `OUT_DIR` | override the paths derived from `DATA_DIR` |

The header of the script lists the rest.

## `build_dataset_tables.py` — generate dataset-analysis inputs

Runs the analysis scripts needed to prepare data for
`notebooks/pretzel_ground_truth.ipynb` in one command. This script produces **several intermediate tables**, not one
merged DataFrame. The ground-truth notebook combines these tables into its final
plotting datasets.

It consumes the outputs of `run_pipeline.sh`, runs the analysis stages in
dependency order, and publishes results under `<DATA_DIR_PATH>/processed_data/`.

### Prerequisites

Before running, prepare:

- `peptide_manifest.json` and `peptides_list.csv` from the curation pipeline.
- Reference structures under `cifs/`.
- The CCD used for this dataset, supplied through `--components`.
- A Foldseek executable.
- RCSB reference fingerprints and their index, plus `entry_split.tsv`.
- Model configs and predictions, unless `--skip-bond-geometry` is supplied.

Pocket-class annotation retrieval requires internet access. The driver uses a
fresh staging directory, so its pocket-class stage fetches a fresh API response.

### Usage

Generate all supported analysis tables, including model bond geometry:

```bash
python3 build_dataset_tables.py \
    --data-dir <DATA_DIR_PATH> \
    --components <PATH_TO_COMPONENTS_CIF> \
    --workers 8
```

Generate the structure-side tables before predictions are available:

```bash
python3 build_dataset_tables.py \
    --data-dir <DATA_DIR_PATH> \
    --components <PATH_TO_COMPONENTS_CIF> \
    --skip-bond-geometry
```

Preview the commands and output paths without running analyses or creating files:

```bash
python3 build_dataset_tables.py \
    --data-dir <DATA_DIR_PATH> \
    --dry-run
```

A data root is required. Individual CLI path arguments override the defaults.

### Input paths and controls

| Argument | Default / purpose |
|---|---|
| `--manifest` | `<DATA_DIR_PATH>/peptide_manifest.json` |
| `--annotations` | `<DATA_DIR_PATH>/peptides_list.csv` |
| `--cif-dir` | `<DATA_DIR_PATH>/cifs` |
| `--components` | `COMPONENTS` environment variable, otherwise `components.cif` in the repository root |
| `--reference-fp` | `<DATA_DIR_PATH>/processed_data/fingerprints/rcsb_fp`, without the `.npz` suffix |
| `--reference-smiles` | Optional RCSB SMILES TSV or directory; builds reference fingerprints instead of using `--reference-fp` |
| `--entry-split` | `<DATA_DIR_PATH>/processed_data/fingerprints/entry_split.tsv` |
| `--foldseek` | `foldseek` on `PATH`, or an explicit executable path |
| `--workers` | Worker/thread count for fingerprinting, novelty, and Foldseek; default `8` |
| `--background` | Requested novelty-background sample size; default `1600` |
| `--seed` | Background-sampling and pocket-embedding seed; default `0` |
| `--models` | Models for bond geometry; default `AF3 Boltz2 HighFold3 Protenix` |
| `--config-dirs` | `MODEL=PATH` overrides; defaults to `<DATA_DIR_PATH>/cofold_inputs/<MODEL>` |
| `--prediction-dirs` | `MODEL=PATH` overrides; defaults to `<DATA_DIR_PATH>/cofold_outputs/<MODEL>` |
| `--skip-bond-geometry` | Generate structure-side data without processing predictions |
| `--dry-run` | Print the execution plan without writes or execution |

Both files belonging to an existing reference fingerprint prefix must exist:

- `<prefix>.npz`
- `<prefix>.index.tsv.gz`

`entry_split.tsv` identifies pre- and post-cutoff PDB entries. The driver consumes
this metadata; it does not generate it or download the complete PDB.

Example using shared reference data and a nonstandard prediction directory:

```bash
python3 build_dataset_tables.py \
    --data-dir <DATA_DIR_PATH> \
    --components <DATA_DIR_PATH>/components.cif \
    --reference-fp /mnt/datastore/rcsb/rcsb_fp \
    --entry-split /mnt/datastore/rcsb/entry_split.tsv \
    --models AF3 \
    --prediction-dirs AF3=/mnt/datastore/predictions/AF3
```

### Stages and outputs

Paths below are relative to `<DATA_DIR_PATH>/processed_data/`.

| Stage | Main outputs |
|---|---|
| Cyclization classification | `cyclization_classes.csv` |
| Peptide physicochemical profiling | `peptide_profile/dataset_profile.tsv`, `peptide_profile/summary.json` |
| Benchmark fingerprint generation | `fingerprints/bench_fp.npz`, `fingerprints/bench_fp.index.tsv.gz` |
| Reference fingerprint generation, when requested | `fingerprints/rcsb_fp.npz`, `fingerprints/rcsb_fp.index.tsv.gz` |
| Novelty search and background comparison | `novelty/novelty_all.tsv`, `novelty/background_post_cutoff_any_all.tsv`, `novelty/summary.json` |
| Pocket extraction | `pocket/pockets.tsv`, `pocket/pockets.json`, extracted structure directories |
| Pocket protein annotations | `pocket/pocket_classes.tsv`, `pocket/pocket_classes_raw.json` |
| Pocket chemistry and buried surface area | `pocket/pocket_chemistry.tsv`, `pocket/pocket_chemistry_summary.tsv` |
| Foldseek pocket similarity | `pocket/sim_runsnposes.npz`, pairwise results and Foldseek working files |
| Pocket embedding | `pocket/fig1_pocket_residue_coverage_embedding.tsv` |
| Per-model bond geometry | `bond_geometry/<MODEL>/bond_geometry.tsv` |

Some modules also produce diagnostic figures alongside their tables.

**Novelty and the background distribution come from the same search invocation.**
The driver uses the `post_cutoff_any` background pool with `any_post` membership
and size-stratified sampling. It does not restrict the background to peptides or
exclude cyclic molecules. The requested sample size may not be reached if some
size bins lack enough eligible molecules; inspect the novelty summary and logs.

The pocket map uses `pocket_qcov`, derived from Foldseek alignments of whole
receptor chains. It does not require peptide SDF generation or the SuCOS
peptide-shape term.

### Reruns, logs, and publication

Each invocation generates fresh results under:

```text
<DATA_DIR_PATH>/processed_data/.runs/<run-id>/
    generated/
    logs/
    completed.json
```

Outputs are published to their standard locations only after all requested
stages finish successfully and their expected output files exist.

Previous output directories are retained under the run's `previous/` directory.
Publication happens directory by directory; it is not one atomic transaction
covering every output.

The driver does not skip analysis tables merely because older versions exist.
This avoids silently combining a newly curated dataset with stale analyses.

Important details:

- A failed analysis stops the driver and preserves staged results and logs.
- Successful file generation does not guarantee complete per-entry coverage.
  Inspect module warnings, missing predictions, and annotation coverage.
- A full bond-geometry run replaces the published `bond_geometry/` directory
  with the selected models, backing up its previous contents.
- `--skip-bond-geometry` leaves existing bond tables untouched. Those tables may
  belong to an older dataset; this mode does not establish that the complete
  notebook is ready.
- `ground_truth_generation.json` records the input paths, selected models,
  completed stages, and run directory.


# Figure visualization notebooks

The notebooks separate two different questions:

| Notebook | Main question |
|---|---|
| `notebooks/pretzel_ground_truth.ipynb` | What is the benchmark made of, and how well are inter-residue bonds reproduced? |
| `notebooks/pretzel_predictions_analysis.ipynb` | How accurately do the models predict the peptide–target complexes? |

Generate the analysis inputs first, then run the notebook cells from top to
bottom. Use inputs from the same curated dataset and prediction run.

### `notebooks/pretzel_ground_truth.ipynb`

Produces figures describing the deposited peptides, their binding pockets, and
the geometry of their bonds in model predictions.

**Figures and analyses**

- Peptide novelty against pre-cutoff PDB molecules, compared with a post-cutoff
  background distribution.
- Physicochemical properties such as molecular weight, cLogP, and polar surface
  area.
- Binding-pocket similarity, size, composition, and buried surface area.
- Reference versus predicted inter-residue bond distances, including the
  cross-model bond-geometry forest plot.

Although named “ground truth,” the notebook includes a prediction-dependent
bond-geometry section. Running its complete analysis therefore requires
compatible per-model bond-geometry tables.

**Inputs**

Use the tables generated by `build_dataset_tables.py` under
`<DATA_DIR_PATH>/processed_data/`, together with:

- `<DATA_DIR_PATH>/peptides_list.csv`
- `<DATA_DIR_PATH>/peptide_manifest.json` where the notebook accesses the manifest

This notebook does not require `chain_map.csv`, a PXMeter RMSD CSV, or
`peptide_merged.csv`. It assembles its own plotting tables from the
ground-truth-analysis inputs.

**Notebook configuration**

Before running all cells:

1. Keep `REPO` pointing to the source-code repository.
2. Set `PROCESSED` to `<DATA_DIR_PATH>/processed_data`.
3. Point entry-list and manifest reads to the files in the data root.
4. Set `REGENERATE = set()` to consume the driver-generated tables instead of
   rerunning selected analyses inside the notebook.
5. Check the output root, model selection, and `FIGURE_EXCLUDED` against the
   dataset being plotted.

Setting `DATA_DIR` for a command-line script does not automatically update
hardcoded notebook paths.

**Outputs**

The notebook writes separate tables because they have different row units:

| Output | Row unit / contents |
|---|---|
| `<DATA_DIR_PATH>/tables/ground_truth_data_merged.csv` | Peptide chain; entry metadata, novelty, physicochemical descriptors, pocket annotations, and bond summaries |
| `<DATA_DIR_PATH>/tables/bond_geometry_merged.csv` | Bond × model; reference and predicted geometry |
| `<DATA_DIR_PATH>/tables/novelty_null_reference.csv` | Molecule in the novelty background distribution |

Figures are written under `<DATA_DIR_PATH>/figures/`.


### `notebooks/pretzel_predictions_analysis.ipynb`

Visualizes prediction accuracy, including ligand/peptide RMSD, pocket RMSD, and
model-confidence metrics such as ipTM where available.

This is the prediction-side analysis workflow:

```text
Model configs + reference CIFs
    → build_chain_map.py
    → PXMeter RMSD calculation using reference and predicted structures
    → RMSD results
    → build_peptide_table.py
    → prediction-analysis notebook
```

**Why the chain map matters**

A peptide can be split across several polymer and ligand chains differently for
each model. The RMSD workflow must select the complete peptide entity and the
correct receptor chains on both sides. `build_chain_map.py` supplies these
chain-role selections; it does not calculate RMSD itself.

**Preparing the plotting table**

Run `build_peptide_table.py` after the prediction metrics are available:

```bash
python3 dataset_curation/build_peptide_table.py \
    --data-dir <DATA_DIR_PATH> \
    --rmsd <DATA_DIR_PATH>/peptide_rmsd_results.csv
```

With the data-directory implementation, this combines RMSD rows with manifest
annotations, derived cyclization classes, and available novelty results into
`<DATA_DIR_PATH>/peptide_merged.csv`.

Without RMSD results, the script can produce a manifest-based table, but that
table does not contain the accuracy measurements needed for prediction plots.

**Notebook configuration and interpretation**

- Point the notebook's input-loading cells to the merged prediction table and
  any additional metrics files they expect.
- Check the actual input paths in the notebook; automatic `DATA_DIR` discovery
  is not assumed.
- Confirm model names and config variants match across the metrics and merged
  tables. `build_peptide_table.py` normalizes `AF3` to `AlphaFold3`.
- Confirm RMSD units and metric definitions before comparing runs.
- Treat absent metrics as missing results, not as zero error.
- Check peptide/model coverage and duplicate join keys before plotting.
- Use matching dataset exclusions when comparing prediction figures with the
  ground-truth figures.

The prediction-side notebook is described as producing
`predictions_data_merged.csv`; its configured paths and plotting cells determine
the final output locations and figures.

### Keeping both notebooks consistent

Use one manifest and entry-list version for a reported comparison. Novelty,
pocket tables, chain maps, RMSD results, and bond geometry should correspond to
that same dataset and the appropriate model configs.

Do not interpret a successful merge as proof that all inputs match: left joins
can preserve rows with missing annotations, and duplicate keys can multiply
rows. Review coverage, row counts, model counts, and exclusion flags before
using the figures.

## Citing Pretzel
If you use Pretzel in your research, please cite the following:
```bibtex
 placeholder until citations confirmed
```