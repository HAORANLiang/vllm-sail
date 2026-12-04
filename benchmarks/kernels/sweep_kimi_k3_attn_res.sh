#!/usr/bin/env bash
# Sweep the Kimi-K3 AttnRes Triton kernel on PPU and record the environment next
# to the results, so a launch table can be derived from measured data (the way
# vllm_sail/patch/performance/qsa_select_config.py documents its numbers).
#
# Default sweep: num_blocks {1,4,8} x tokens {8k..128k}
#                x BLOCK_L {1,4} x num_warps {4,8,16} x num_stages {1,2,3,4},
#                for both the upstream and the cb96715 kernel bodies.
#
# Every knob below is an environment variable, e.g.::
#
#   CUDA_VISIBLE_DEVICES=3 ./sweep_kimi_k3_attn_res.sh
#   KERNELS=patched NUM_BLOCKS=4 NUM_TOKENS=32768 ./sweep_kimi_k3_attn_res.sh
#   PYTHON=/path/to/venv/bin/python OUTPUT_DIR=/tmp/attn_res ./sweep_kimi_k3_attn_res.sh
#
# Results land in $OUTPUT_DIR: env.txt, sweep.log, results.json, summary.md.
# Keep them outside version control; only reviewed launch tables go into the package.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAIL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VLLM_ROOT="$(cd "${SAIL_ROOT}/../vllm" 2>/dev/null && pwd || true)"
BENCHMARK="${BENCHMARK:-${SCRIPT_DIR}/benchmark_kimi_k3_attn_res.py}"

# Interpreter that has vllm + vllm_sail installed (the one `vllm serve` runs with).
PYTHON="${PYTHON:-python3}"
# One device is enough: this is a single-stream kernel benchmark, no TP.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"

# Sweep knobs.
KERNELS="${KERNELS:-both}"                       # both | upstream | patched
NUM_BLOCKS="${NUM_BLOCKS:-1 4 8}"
NUM_TOKENS="${NUM_TOKENS:-8192 16384 32768 65536 131072}"
BLOCK_L="${BLOCK_L:-1 4}"
NUM_WARPS="${NUM_WARPS:-4 8 16}"
NUM_STAGES="${NUM_STAGES:-1 2 3 4}"
WARMUP_MS="${WARMUP_MS:-50}"
REPEAT_MS="${REPEAT_MS:-200}"
EXTRA_ARGS="${EXTRA_ARGS:-}"                     # e.g. "--write-block" or "--no-delta"
BLOCKS_LAYOUT="${BLOCKS_LAYOUT:-token_major}"     # token_major (model.py) | block_major
D_SPLITS="${D_SPLITS:-1 2 4}"                     # dspl variant only; ignored otherwise

OUTPUT_DIR="${OUTPUT_DIR:-${SAIL_ROOT}/benchmarks/kernels/attn_res_sweep_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUTPUT_DIR}"

echo "output dir: ${OUTPUT_DIR}"
echo "benchmark:  ${BENCHMARK}"
echo "python:     ${PYTHON} ($(command -v "${PYTHON}" || echo 'NOT FOUND'))"
[ -f "${BENCHMARK}" ] || { echo "benchmark not found: ${BENCHMARK}" >&2; exit 1; }
command -v "${PYTHON}" >/dev/null 2>&1 || { echo "python not found: ${PYTHON}" >&2; exit 1; }

# --- 1. environment record ---------------------------------------------------
{
    echo "host:      $(hostname)"
    echo "date:      $(date)"
    echo "devices:   CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -L 2>/dev/null || true
    fi
    echo "--- python packages ---"
    "${PYTHON}" -m pip list 2>/dev/null | grep -i -E '^(vllm|vllm_sail|vllm-sail|triton|torch|sail)' || true
    echo "--- device ---"
    "${PYTHON}" - <<'PY'
import torch, triton
p = torch.cuda.get_device_properties(0)
print("torch", torch.__version__, "| triton", triton.__version__, "| cuda", torch.version.cuda)
print("device", torch.cuda.get_device_name(), "| capability", torch.cuda.get_device_capability(),
      "| SMs", getattr(p, "multi_processor_count", "?"), "| mem GiB", round(p.total_memory / 2**30, 1))
PY
    echo "--- source revisions ---"
    echo "vllm-sail: $(git -C "${SAIL_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "${SAIL_ROOT}" status --porcelain 2>/dev/null | grep -q . && echo ' (dirty)' || true)"
    if [ -n "${VLLM_ROOT}" ]; then
        echo "vllm:      $(git -C "${VLLM_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    fi
    echo "--- sweep ---"
    echo "KERNELS=${KERNELS} NUM_BLOCKS=${NUM_BLOCKS} NUM_TOKENS=${NUM_TOKENS}"
    echo "BLOCK_L=${BLOCK_L} NUM_WARPS=${NUM_WARPS} NUM_STAGES=${NUM_STAGES}"
    echo "WARMUP_MS=${WARMUP_MS} REPEAT_MS=${REPEAT_MS} BLOCKS_LAYOUT=${BLOCKS_LAYOUT} D_SPLITS=${D_SPLITS} EXTRA_ARGS=${EXTRA_ARGS}"
} 2>&1 | tee "${OUTPUT_DIR}/env.txt"

# --- 2. sweep ----------------------------------------------------------------
# shellcheck disable=SC2086  # the knob lists are meant to word-split
"${PYTHON}" "${BENCHMARK}" \
    --kernel "${KERNELS}" \
    --num-blocks ${NUM_BLOCKS} \
    --num-tokens ${NUM_TOKENS} \
    --block-l ${BLOCK_L} \
    --num-warps ${NUM_WARPS} \
    --num-stages ${NUM_STAGES} \
    --warmup-ms "${WARMUP_MS}" \
    --repeat-ms "${REPEAT_MS}" \
    --blocks-layout "${BLOCKS_LAYOUT}" \
    --d-splits ${D_SPLITS} \
    --output "${OUTPUT_DIR}/results.json" \
    --markdown "${OUTPUT_DIR}/summary.md" \
    ${EXTRA_ARGS} 2>&1 | tee "${OUTPUT_DIR}/sweep.log"

echo
echo "done: ${OUTPUT_DIR}/summary.md"
echo "next: turn 'best (BLOCK_L, num_warps, num_stages) per shape' into attn_res_triton_config()"
echo "      thresholds and document them like qsa_select_config.py (card, SDK, versions, shapes)."
