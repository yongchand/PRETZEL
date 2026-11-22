#!/usr/bin/env bash
#
# run_pipeline.sh -- curation and config building, from an entry list to four config sets.
#
# One script, two decisions, then a hard stop:
#
#   [optional] fetch from RCSB      find_peptides.py + flag_peptides.py
#              or use the curated CSV directly       (the default)
#         |
#         +-- parse the mmCIFs        characterize_peptides.py
#         |       -> peptide_manifest.json + edge_cases.csv
#         +-- build configs           config_builders/build_configs_*.py   (bare configs)
#         +-- self-check              config_validation/config_selfcheck.py
#         +-- fidelity check          config_validation/check_config_fidelity.py
#                                     ===== FULL STOP =====
#
# It stops there on purpose. No predictions and no figures:
#
#   * MSA and template paths are off. Each builder now takes an optional argument for them
#     (af3/highfold3 --msa; boltz2 --templates; protenix --msa AND --templates, which it
#     takes from two separate directories), and the scripts in modules/msa_templates/ still fill them
#     into already-written configs -- both routes call the same function. This script
#     passes none of them, on purpose: a bare config is a complete, checkable input, and
#     both checks below answer in full on one. Whether to fill is a modelling choice.
#   * The figures come from two notebooks, run by hand. notebooks/pretzel_ground_truth.ipynb
#     needs only <root>/processed_data/; the prediction notebook needs prediction outputs you
#     supply. See modules/docs/reproducing.md for which stages a fresh clone cannot re-run.
#
# Usage:
#   ./run_pipeline.sh                       # curated CSV -> manifest -> configs -> checks
#   FETCH=1 ./run_pipeline.sh             # query RCSB first, writing a new CSV
#
# Env overrides, all optional:
#   DATA_DIR      central data store root. Holds peptides_list.csv, processed_data/,
#                 peptide_manifest.json, cofold_inputs/, cofold_outputs/, cifs/
#                 (default: PRETZEL_DATA_DIR or PRETZEL_EXTERNAL_ROOT, else legacy in-repo paths)
#   CSV           the curated entry list                  (default: DATA_DIR/peptides_list.csv)
#   OUTPUT_DIR    processed tables and check TSVs         (default: DATA_DIR/processed_data)
#   CONFIG_DIR    where the four config sets are written  (default: DATA_DIR/cofold_inputs)
#   CIF_DIR       the mmCIF mirror; missing files are fetched from RCSB
#                                                         (default: DATA_DIR/cifs)
#   COMPONENTS    RCSB components.cif, for the CCD        (default: ./components.cif)
#   FETCH       1 to run find_peptides.py + flag_peptides.py first    (default: 0)
#   ONLY          space-separated PDB ids, to run a subset (default: everything passing)
#   MANIFEST      characterization output                 (default: DATA_DIR/peptide_manifest.json)
#   HF3_RESULTS   where HighFold3's run scripts will write  (default: DATA_DIR/cofold_outputs/HighFold3)
#   PRETZEL_DECISIONS  edge_case_decisions.yaml    (default: CONFIG_DIR/edge_case_decisions.yaml)
#   PYTHON        interpreter                             (default: python3)

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

DATA_DIR="${DATA_DIR:-${PRETZEL_DATA_DIR:-${PRETZEL_EXTERNAL_ROOT:-}}}"
if [[ -n "${DATA_DIR}" ]]; then
    CSV="${CSV:-${DATA_DIR}/peptides_list.csv}"
    OUTPUT_DIR="${OUTPUT_DIR:-${DATA_DIR}/processed_data}"
    CONFIG_DIR="${CONFIG_DIR:-${DATA_DIR}/cofold_inputs}"
    CIF_DIR="${CIF_DIR:-${DATA_DIR}/cifs}"
    MANIFEST="${MANIFEST:-${DATA_DIR}/peptide_manifest.json}"
    HF3_RESULTS="${HF3_RESULTS:-${DATA_DIR}/cofold_outputs/HighFold3}"
else
    CSV="${CSV:-./peptides_list.csv}"
    OUTPUT_DIR="${OUTPUT_DIR:-./<root>/processed_data}"
    CONFIG_DIR="${CONFIG_DIR:-${OUTPUT_DIR}/configs}"
    CIF_DIR="${CIF_DIR:-${OUTPUT_DIR}/cifs}"
    MANIFEST="${MANIFEST:-${OUTPUT_DIR}/peptide_manifest.json}"
    HF3_RESULTS="${HF3_RESULTS:-${OUTPUT_DIR}/highfold3_results}"
fi
COMPONENTS="${COMPONENTS:-./components.cif}"
FETCH="${FETCH:-0}"
ONLY="${ONLY:-}"
PY="${PYTHON:-python3}"

# The per-chain judgements live beside the configs, not in the repo: they are data about
# one entry set, and they should travel with the run that used them. Exported so every
# stage below reads the same file -- characterize_peptides applies them and
# check_config_fidelity has to apply the same ones or the two disagree about what the
# deposition says for a repaired chain.
export PRETZEL_DECISIONS="${PRETZEL_DECISIONS:-${CONFIG_DIR}/edge_case_decisions.yaml}"
EDGE_CASES_CSV="$(dirname "${MANIFEST}")/edge_cases.csv"

# An empty array expanded under `set -u` is an unbound variable in bash 3.2, which is what
# macOS ships, so every use below is written ${ONLY_ARGS[@]+...}. Tested with ONLY unset:
# that is the common case and it is the one that breaks.
ONLY_ARGS=()
if [[ -n "${ONLY}" ]]; then
    # shellcheck disable=SC2206  # deliberate word splitting: ONLY is a list of ids
    ONLY_ARGS=(--only ${ONLY})
fi

mkdir -p "${OUTPUT_DIR}" "${CIF_DIR}" "${CONFIG_DIR}" "$(dirname "${MANIFEST}")"

banner() {
    echo ""
    echo "=============================================================="
    echo " $*"
    echo "=============================================================="
}

banner "pretzel pipeline"
echo "  entry list   ${CSV}"
echo "  mmCIFs       ${CIF_DIR}"
echo "  components   ${COMPONENTS}"
[[ -n "${DATA_DIR}" ]] && echo "  data dir     ${DATA_DIR}"
echo "  manifest     ${MANIFEST}"
echo "  outputs      ${OUTPUT_DIR}"
echo "  configs      ${CONFIG_DIR}"
[[ -n "${ONLY}" ]] && echo "  only         ${ONLY}"

# --- 0. initialize or incrementally update the entry list ---------------------
# FETCH=1 permits creating a missing CSV.
# Existing CSVs are always updated incrementally; nothing is deleted to force
# a fresh download.

if [[ ! -f "${CSV}" && "${FETCH}" != "1" ]]; then
    echo "!! Entry list not found: ${CSV}" >&2
    echo "   Run again with FETCH=1 before ./run_pipeline.sh to initialize it." >&2
    exit 1
fi

if [[ -f "${CSV}" ]]; then
    banner "0/5  incrementally update entry list from RCSB"
else
    banner "0/5  initialize entry list from RCSB"
fi

mkdir -p "$(dirname "${CSV}")" "${CIF_DIR}"

# Reads the existing CSV when present and fetches details for new entries.
# CIF/FASTA files remain separate from the CSV.
"${PY}" dataset_curation/find_peptides.py \
    --output-dir "${CIF_DIR}" \
    --output-csv "${CSV}"

if [[ ! -f "${CSV}" ]]; then
    echo "!! RCSB fetch completed without producing an entry list: ${CSV}" >&2
    echo "   Check the fetch output above before continuing." >&2
    exit 1
fi

# Always invoke flagging. By default it processes new/unflagged rows and
# preserves rows that already have a passing value.
"${PY}" dataset_curation/flag_peptides.py \
    --input-csv "${CSV}" \
    --cif-dir "${CIF_DIR}"

echo ">>> updated and flagged entry list: ${CSV}"

# Finding and flagging do not require the CCD.
if [[ ! -f "${COMPONENTS}" ]]; then
    banner "Entry-list update complete — stopping before characterization"
    echo ">>> Enriched entry list: ${CSV}"
    echo ""
    echo "CCD file not found: ${COMPONENTS}"
    echo "Skipped characterization, config generation, and validation."
    echo ""
    echo "Download the CCD from:"
    echo "  https://files.wwpdb.org/pub/pdb/data/monomers/components.cif"
    echo ""
    echo "Then rerun with COMPONENTS=/absolute/path/to/components.cif"
    echo "and the same DATA_DIR, CSV, and CIF_DIR settings."
    exit 0
fi

# --- 1. parse ---------------------------------------------------------------------------
# The only stage that opens an mmCIF. Everything downstream reads the manifest, which is
# what makes "the configs are the same built from the manifest or from the mmCIFs" a
# regression worth testing.
banner "1/5  characterize_peptides.py -> manifest + edge cases"
"${PY}" dataset_curation/characterize_peptides.py "${CSV}" \
        --cif-dir "${CIF_DIR}" --components "${COMPONENTS}" \
        -o "${MANIFEST}" ${ONLY_ARGS[@]+"${ONLY_ARGS[@]}"}

# --- 2. configs -------------------------------------------------------------------------
# Bare configs: no MSA path, no template path. The manifest is the whole input.
banner "2/5  config_builders -> four config sets"
"${PY}" config_builders/build_configs_protenix.py --manifest "${MANIFEST}" \
        --components "${COMPONENTS}" -o "${CONFIG_DIR}" ${ONLY_ARGS[@]+"${ONLY_ARGS[@]}"}
"${PY}" config_builders/build_configs_af3.py "${MANIFEST}" \
        -o "${CONFIG_DIR}/AF3" ${ONLY_ARGS[@]+"${ONLY_ARGS[@]}"}
"${PY}" config_builders/build_configs_boltz2.py "${MANIFEST}" \
        -o "${CONFIG_DIR}/Boltz2" ${ONLY_ARGS[@]+"${ONLY_ARGS[@]}"}

# HighFold3 takes AF3's input format plus a per-job run script. It is given NO intra-chain
# disulfide, in either the JSON or the command line: it mis-indexes --disulfide_chain_res
# when a non-canonical residue sits between the two cysteines. See modules/docs/edge_cases.md #5.
"${PY}" config_builders/build_configs_highfold3.py "${MANIFEST}" \
        --configs-dir "${CONFIG_DIR}/HighFold3" \
        --results-dir "${HF3_RESULTS}" \
        --user-ccd "${COMPONENTS}" ${ONLY_ARGS[@]+"${ONLY_ARGS[@]}"}

# --- 3. self-check ----------------------------------------------------------------------
# Config plus CCD, no mmCIF and no manifest: does this config, on its own terms, ask for
# something that cannot exist? A deliberately independent implementation, so it can
# disagree. Exits non-zero on any finding, which is why it is allowed to fail the run.
banner "3/5  config_selfcheck.py -> does any config ask for the impossible?"
"${PY}" config_validation/config_selfcheck.py \
        --configs "${CONFIG_DIR}" --recurse --components "${COMPONENTS}" \
    || echo ">>> config_selfcheck reported findings (exit non-zero); see the lines above"

# --- 4. fidelity ------------------------------------------------------------------------
# Part 0 (self-consistency) and Part 1 (config against the deposition) answer fully here.
# Parts 1.5 and 2 need predictions and report "no prediction" rather than failing, which
# is the right behaviour at this stop and should stay that way.
# One run per model, because each reads its own config format and output tree. No
# --predictions: without it the prediction-side parts report "no prediction" per chain and
# the config-side parts answer in full, which is exactly what this stop is for.
banner "4/5  check_config_fidelity.py -> configs against the depositions"
for model in Protenix AF3 Boltz2 HighFold3; do
    case "${model}" in
        Protenix) model_dir="${CONFIG_DIR}/Protenix" ;;
        *)        model_dir="${CONFIG_DIR}/${model}" ;;
    esac
    [[ -d "${model_dir}" ]] || { echo ">>> ${model}: no configs at ${model_dir}, skipping"; continue; }
    echo ""
    echo ">>> ${model}"
    "${PY}" config_validation/check_config_fidelity.py --model "${model}" \
            --configs "${model_dir}" --cifs "${CIF_DIR}" \
            --components "${COMPONENTS}" --manifest "${MANIFEST}" \
            -o "${OUTPUT_DIR}/config_fidelity_${model}.tsv" \
        || echo ">>> ${model}: check_config_fidelity reported findings; see above"
done

# --- 5. stop ----------------------------------------------------------------------------
banner "5/5  done -- full stop"
cat <<EOF
Written:
  ${MANIFEST}
  ${EDGE_CASES_CSV}              every chain needing special treatment
  ${CONFIG_DIR}/                            all four config sets
  ${OUTPUT_DIR}/config_fidelity_*.tsv       one per model, config side answered in full

Not done here, on purpose:
  cyclization table          build later with dataset_curation/build_peptide_table.py
                            (--annotations/--cyclization-out if you want the check CSV)
  MSA and template paths    off -- pass --msa / --templates to a builder, or run
                            modules/msa_templates/ over these configs, when you have alignments
  predictions               your own GPU time, with the config sets above
  figures                   notebooks/pretzel_ground_truth.ipynb (needs <root>/processed_data/
                            only) and the prediction notebook (needs your predictions)
EOF
