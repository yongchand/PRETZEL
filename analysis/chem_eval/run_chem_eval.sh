#!/usr/bin/env bash
#
# run_chem_eval.sh -- chemical validity, from depositions and predictions to one verdict
# per structure.
#
# Two modes:
#
#   short (default)  steps 2 and 3 only, quietly, and nothing kept but
#                    OUT_DIR/chem_eval.csv -- engine, pdb, chain, and True/False for each
#                    of bond, angle, dihedral, ring. Empty where the check could not run:
#                    no usable prediction, or no macrocycle for ring.
#   DENSE=1          all three steps below, with every report, table and figure kept,
#                    and chem_eval.csv written beside them.
#
#   1. control         standard_bond_lengths.py + advanced_geometry.py --ground-truth-only
#                      -> OUT_DIR/_gt/{standard,advanced}
#   2. per model       standard_bond_lengths.py + advanced_geometry.py
#                      -> OUT_DIR/<model>/{standard,advanced}
#   3. verdicts        validity_verdicts.py over every model in step 2
#                      -> OUT_DIR/chem_eval.csv (both modes)
#                         OUT_DIR/per_chain_validity.tsv (dense: statuses and counts)
#                      validity_verdicts.py --side deposited over the control (dense)
#                      -> OUT_DIR/{chem_eval,per_chain_validity}_deposited.*
#
# Run the control first and read its banner: if the depositions do not pass their own
# bands, the bands are wrong and the model columns mean nothing.
#
# Usage:
#   DATA_DIR=/mnt/datastore/peptide_db analysis/chem_eval/run_chem_eval.sh
#   DENSE=1 DATA_DIR=/mnt/datastore/peptide_db analysis/chem_eval/run_chem_eval.sh
#   CIF_DIR=... MANIFEST=... PRED_ROOT=... OUT_DIR=... analysis/chem_eval/run_chem_eval.sh
#   STEPS="3" OUT_DIR=~/chem_eval/out analysis/chem_eval/run_chem_eval.sh   # from a DENSE run's tables
#
# Env overrides, all optional once DATA_DIR is set:
#   DATA_DIR      central data store root       (default: PRETZEL_DATA_DIR or PRETZEL_EXTERNAL_ROOT)
#   MANIFEST      benchmark chain list. JSON: a CSV reads its booleans as strings and the
#                 benchmark filter keeps a different set   (default: DATA_DIR/processed_data/peptide_manifest.json)
#   PRED_ROOT     one directory per model        (default: DATA_DIR/cofold_outputs)
#   OUT_DIR       where every table is written   (default: DATA_DIR/processed_data/chem_eval)
#   MODELS        space-separated; model:encoding picks an encoding and names the output
#                 directory model_encoding       (default: "AF3 highfold3 boltz2 protenix:seq")
#   DENSE         1 for the full output          (default: 0, the CSV alone)
#   STEPS         which of 1 2 3 to run          (default: "1 2 3" dense, "2 3" short)
#   ONLY          space-separated PDB ids or PDB_chain stems, to run a subset
#   ALL_SAMPLES   1 to score all five samples instead of the top-ranked one  (default: 0)
#   MISSING_AS_FAIL  1 to score a chain with no usable prediction as a failure (default: 0)
#   COMMON_ONLY   1 to keep only the chains every model predicted            (default: 0)
#   RING_RULE     broken: a ring fails only on a broken bond, as the notebook scores it.
#                 closed: a collapsed bond (under 1.25 A) fails it too, although the ring
#                 is still shut and the bond check already counts that bond  (default: broken)
#   PYTHON        interpreter                    (default: python3)

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO}"

DATA_DIR="${DATA_DIR:-${PRETZEL_DATA_DIR:-${PRETZEL_EXTERNAL_ROOT:-}}}"
if [[ -n "${DATA_DIR}" ]]; then
    CIF_DIR="${CIF_DIR:-${DATA_DIR}/cifs}"
    MANIFEST="${MANIFEST:-${DATA_DIR}/processed_data/peptide_manifest.json}"
    PRED_ROOT="${PRED_ROOT:-${DATA_DIR}/cofold_outputs}"
    OUT_DIR="${OUT_DIR:-${DATA_DIR}/processed_data/chem_eval}"
fi
MODELS="${MODELS:-AF3 highfold3 boltz2 protenix:seq}"
DENSE="${DENSE:-0}"
if [[ "${DENSE}" == 1 ]]; then
    STEPS="${STEPS:-1 2 3}"
else
    STEPS="${STEPS:-2 3}"
fi
ONLY="${ONLY:-}"
ALL_SAMPLES="${ALL_SAMPLES:-0}"
MISSING_AS_FAIL="${MISSING_AS_FAIL:-0}"
COMMON_ONLY="${COMMON_ONLY:-0}"
RING_RULE="${RING_RULE:-broken}"
PY="${PYTHON:-python3}"

runs() { [[ " ${STEPS} " == *" $1 "* ]]; }

die() { echo "run_chem_eval.sh: $*" >&2; exit 1; }

# Steps 1 and 2 read the depositions; step 3 reads only OUT_DIR (and MANIFEST, if given).
[[ -n "${OUT_DIR:-}" ]] || die "set OUT_DIR, or DATA_DIR to derive it"
if runs 1 || runs 2; then
    [[ -d "${CIF_DIR:-}" ]]  || die "CIF_DIR '${CIF_DIR:-}' is not a directory (set CIF_DIR or DATA_DIR)"
    [[ -f "${MANIFEST:-}" ]] || die "MANIFEST '${MANIFEST:-}' does not exist (set MANIFEST or DATA_DIR)"
fi
if runs 2; then
    [[ -d "${PRED_ROOT:-}" ]] || die "PRED_ROOT '${PRED_ROOT:-}' is not a directory (set PRED_ROOT or DATA_DIR)"
fi

# Empty arrays are written ${X[@]+...} so `set -u` holds under bash 3.2 as well.
COMMON_ARGS=()
if [[ -n "${ONLY}" ]]; then
    # shellcheck disable=SC2206  # deliberate word splitting: ONLY is a list of ids
    COMMON_ARGS+=(--only ${ONLY})
fi

mkdir -p "${OUT_DIR}"
CSV="${OUT_DIR}/chem_eval.csv"

# Where the evaluators write their tables. Dense keeps them in OUT_DIR; short writes them
# to a scratch directory that is removed on exit. A short run that skips step 2 reads the
# tables a dense run left in OUT_DIR.
if [[ "${DENSE}" == 1 ]] || ! runs 2; then
    WORK="${OUT_DIR}"
else
    WORK="$(mktemp -d "${OUT_DIR}/.work.XXXXXX")"
    trap 'rm -rf "${WORK}"' EXIT
fi

banner() {
    echo ""
    echo "=============================================================="
    echo " $*"
    echo "=============================================================="
}

# Both evaluators on one target. Dense: the report goes to the terminal and to <out>.log
# beside the tables, which is where the earlier runs kept theirs. Short: the report goes to
# the log alone, and is printed only if the evaluator fails.
evaluate() {
    local out="$1"; shift
    for script in standard_bond_lengths advanced_geometry; do
        local sub=standard
        [[ "${script}" == advanced_geometry ]] && sub=advanced
        local cmd=("${PY}" "analysis/chem_eval/${script}.py"
                   --cifs "${CIF_DIR}" --manifest "${MANIFEST}" --outdir "${out}/${sub}"
                   ${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"} "$@")
        if [[ "${DENSE}" == 1 ]]; then
            "${cmd[@]}" 2>&1 | tee "${out}/${sub}.log"
        elif ! "${cmd[@]}" > "${out}/${sub}.log" 2>&1; then
            tail -n 20 "${out}/${sub}.log" >&2
            die "${script}.py failed; the lines above are the end of its report"
        fi
    done
}

step() { if [[ "${DENSE}" == 1 ]]; then banner "$@"; else echo "  $*"; fi; }

banner "chem eval ($( [[ "${DENSE}" == 1 ]] && echo dense || echo short ))"
echo "  mmCIFs       ${CIF_DIR:-—}"
echo "  manifest     ${MANIFEST:-—}"
echo "  predictions  ${PRED_ROOT:-—}"
echo "  outputs      ${OUT_DIR}"
echo "  models       ${MODELS}"
echo "  steps        ${STEPS}"
[[ -n "${ONLY}" ]] && echo "  only         ${ONLY}"

if runs 1; then
    step "1. control: the depositions against their own bands"
    mkdir -p "${WORK}/_gt"
    evaluate "${WORK}/_gt" --ground-truth-only
fi

MODEL_DIRS=()
for spec in ${MODELS}; do
    model="${spec%%:*}"
    encoding=""
    [[ "${spec}" == *:* ]] && encoding="${spec#*:}"
    dir="${model}${encoding:+_${encoding}}"
    MODEL_DIRS+=("${dir}")

    if runs 2; then
        step "2. ${model}${encoding:+ / ${encoding}}"
        pred="${PRED_ROOT}/${model}"
        if [[ ! -d "${pred}" ]]; then
            echo "  skipped: ${pred} does not exist"
            continue
        fi
        args=(--model "${model}" --predictions "${pred}")
        [[ -n "${encoding}" ]] && args+=(--encoding "${encoding}")
        [[ "${ALL_SAMPLES}" == 1 ]] && args+=(--all-samples)
        mkdir -p "${WORK}/${dir}"
        evaluate "${WORK}/${dir}" "${args[@]}"
    fi
done

if runs 3; then
    step "3. per-structure verdicts"
    args=(--eval-root "${WORK}" --ring-rule "${RING_RULE}")
    [[ -f "${MANIFEST:-}" ]] && args+=(--manifest "${MANIFEST}")
    [[ "${MISSING_AS_FAIL}" == 1 ]] && args+=(--missing-as-fail)
    [[ "${COMMON_ONLY}" == 1 ]] && args+=(--common-only)

    present=()
    for dir in "${MODEL_DIRS[@]}"; do
        if [[ -f "${WORK}/${dir}/standard/bond_lengths.tsv" ]]; then
            present+=("${dir}")
        else
            echo "  no tables for ${dir}; left out of the verdicts"
        fi
    done
    if [[ ${#present[@]} -gt 0 ]]; then
        full=()
        [[ "${DENSE}" == 1 ]] && full=(--out "${WORK}/per_chain_validity.tsv")
        "${PY}" analysis/chem_eval/validity_verdicts.py "${args[@]}" \
            --models "${present[@]}" --csv "${CSV}" ${full[@]+"${full[@]}"}
    fi

    # The control rollup is band-only by construction; read it as a check on the bands.
    if [[ "${DENSE}" == 1 && -f "${WORK}/_gt/standard/bond_lengths.tsv" ]]; then
        echo ""
        echo "  control (deposited side, band-only):"
        "${PY}" analysis/chem_eval/validity_verdicts.py "${args[@]}" --side deposited \
            --models "deposited=_gt" --csv "${WORK}/chem_eval_deposited.csv" \
            --out "${WORK}/per_chain_validity_deposited.tsv"
    fi
fi

banner "done"
if [[ "${DENSE}" == 1 ]]; then echo "  ${OUT_DIR}"; else echo "  ${CSV}"; fi
