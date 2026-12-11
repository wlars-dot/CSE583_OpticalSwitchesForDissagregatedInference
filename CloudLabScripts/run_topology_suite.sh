#!/usr/bin/env bash
# ==============================================================================
# Multi-Topology Disaggregated Inference Sweep Runner (4P+4D, 2P+4D, 4P+2D, 2P+2D)
#
# Convenience wrapper around `run_disagg_benchmark.sh` so you can run a full
# suite of symmetric and asymmetric P:D topologies back-to-back on a single
# 8-worker (9-node) CloudLab reservation without re-instantiating or reloading
# unchanged workers.
#
# Compatibility: Bash 3.2+ (macOS default bash & Linux).
#
# Example (run from repository root):
#   bash CloudLabScripts/run_topology_suite.sh \
#     --env CloudLabScripts/cluster_hosts.env \
#     --topologies 4x4,2x4,4x2 \
#     --model Qwen/Qwen2.5-3B-Instruct \
#     --num-requests 300 --min-new-tokens 4 --max-new-tokens 8 \
#     --reconfig-ms-list 1,5,10,20,50,100
# ==============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "CloudLabScripts/run_disagg_benchmark.sh" ]; then
    RUNNER="CloudLabScripts/run_disagg_benchmark.sh"
else
    RUNNER="${SCRIPT_DIR}/run_disagg_benchmark.sh"
fi

TOPOLOGIES="4x4,2x4,4x2"
FORWARD_ARGS=()
ENV_ARGS=()

print_usage() {
    cat <<'EOF'
Usage (run from the repository root):
  bash CloudLabScripts/run_topology_suite.sh [suite-options] [run_disagg_benchmark options]

Suite Options:
  --topologies <csv>   Comma-separated topologies to run in order (default: 4x4,2x4,4x2)
                       Examples: 4x4,2x4,4x2  or  2x2,4x4,2x4,4x2

All other options (--env, --model, --num-requests, --min-new-tokens, --max-new-tokens,
--reconfig-ms-list, --modes, --load-tolerance, etc.) are forwarded directly to
`run_disagg_benchmark.sh`.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --topologies)
            if [ $# -lt 2 ]; then
                echo "ERROR: --topologies requires a comma-separated list (e.g., 4x4,2x4,4x2)." >&2
                exit 1
            fi
            TOPOLOGIES="$2"
            shift 2
            ;;
        --env)
            ENV_ARGS=(--env "$2")
            FORWARD_ARGS+=("--env" "$2")
            shift 2
            ;;
        --keep-workers|--stop-workers|--topology|--num-prefill|--num-decode)
            echo "ERROR: Do not pass $1 to run_topology_suite.sh; use --topologies <csv> instead." >&2
            exit 1
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

OLD_IFS="$IFS"
IFS=','
TOPO_LIST=($TOPOLOGIES)
IFS="$OLD_IFS"

TOTAL_TOPOS="${#TOPO_LIST[@]}"
if [ "$TOTAL_TOPOS" -eq 0 ]; then
    echo "ERROR: Empty --topologies list." >&2
    exit 1
fi

echo "=============================================================================="
echo " Starting Multi-Topology Benchmark Suite (${TOTAL_TOPOS} topologies: ${TOPOLOGIES})"
echo "=============================================================================="

SUITE_FAILED=0
idx=0
while [ "$idx" -lt "$TOTAL_TOPOS" ]; do
    topo="${TOPO_LIST[$idx]}"
    step_num=$((idx + 1))
    echo ""
    echo "##############################################################################"
    echo " [Suite ${step_num}/${TOTAL_TOPOS}] Running topology: ${topo}"
    echo "##############################################################################"

    if ! bash "$RUNNER" --topology "$topo" --keep-workers "${FORWARD_ARGS[@]}"; then
        echo "ERROR: Benchmark failed on topology '${topo}'." >&2
        SUITE_FAILED=1
        break
    fi
    idx=$((idx + 1))
done

if [ "${#ENV_ARGS[@]}" -gt 0 ]; then
    echo ""
    echo "[Suite Cleanup] Stopping remote worker daemons..."
    bash "$RUNNER" "${ENV_ARGS[@]}" --stop-workers || true
fi

if [ "$SUITE_FAILED" -ne 0 ]; then
    exit 1
fi

echo ""
echo "=============================================================================="
echo " Multi-Topology Suite Complete! (${TOPOLOGIES})"
echo "=============================================================================="
