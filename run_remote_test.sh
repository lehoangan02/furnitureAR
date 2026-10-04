#!/usr/bin/env bash
set -euo pipefail

REMOTE_USER="lehoangan"
REMOTE_HOST="49.213.89.251"
REMOTE_PORT="234"
REMOTE_DIR="/home/lehoangan/LHAN/furnitureAR"
CONDA_ENV="echoscene"
MIN_FREE_VRAM_MB="${MIN_FREE_VRAM_MB:-25000}"

INPUT_FILE="${1:-bedroom_4098_reference.json}"
OUTPUT_NAME="${2:-bedroom_4098_reference.json}"
LOCAL_OUTPUT_DIR="${3:-output}"

if [[ "${OUTPUT_NAME}" != *.json ]]; then
    echo "Output name must end with .json: ${OUTPUT_NAME}" >&2
    exit 1
fi

mkdir -p "${LOCAL_OUTPUT_DIR}"

echo "Updating the remote checkout..."
ssh -p "${REMOTE_PORT}" "${REMOTE_USER}@${REMOTE_HOST}" \
    "cd '${REMOTE_DIR}' && git pull --ff-only"

echo "Waiting for at least ${MIN_FREE_VRAM_MB} MiB of free GPU memory..."
ssh -p "${REMOTE_PORT}" "${REMOTE_USER}@${REMOTE_HOST}" \
    "bash -s -- '${REMOTE_DIR}' '${CONDA_ENV}' '${INPUT_FILE}' '${OUTPUT_NAME}' '${MIN_FREE_VRAM_MB}'" <<'REMOTE_SCRIPT'
set -euo pipefail

REMOTE_DIR="$1"
CONDA_ENV="$2"
INPUT_FILE="$3"
OUTPUT_NAME="$4"
MIN_FREE_VRAM_MB="$5"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${REMOTE_DIR}"

if [[ ! -f "${INPUT_FILE}" ]]; then
    echo "Remote input file not found: ${REMOTE_DIR}/${INPUT_FILE}" >&2
    exit 1
fi

while true; do
    FREE_VRAM_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    if [[ "${FREE_VRAM_MB}" -ge "${MIN_FREE_VRAM_MB}" ]]; then
        break
    fi
    echo "GPU has ${FREE_VRAM_MB} MiB free; need ${MIN_FREE_VRAM_MB} MiB. Retrying in 30 seconds..."
    sleep 30
done

mkdir -p output
rm -f "output/${OUTPUT_NAME}" "output/${OUTPUT_NAME%.json}.glb"
rm -rf "output/${OUTPUT_NAME%.json}_meshes"

echo "Running ${INPUT_FILE}..."
python scenegraph_model.py \
    "${INPUT_FILE}" \
    "output/${OUTPUT_NAME}" \
    --device cuda
REMOTE_SCRIPT

OUTPUT_STEM="${OUTPUT_NAME%.json}"

echo "Downloading generated results to ${LOCAL_OUTPUT_DIR}/..."
scp -P "${REMOTE_PORT}" -r \
    "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/output/${OUTPUT_STEM}.json" \
    "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/output/${OUTPUT_STEM}.glb" \
    "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/output/${OUTPUT_STEM}_meshes" \
    "${LOCAL_OUTPUT_DIR}/"

echo "Done: ${LOCAL_OUTPUT_DIR}/${OUTPUT_STEM}.json"
