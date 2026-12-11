#!/usr/bin/env bash
# ==============================================================================
# CloudLab P+D Disaggregated LLM Inference Benchmark Runner
#
# Supports both the classic 2P+2D (5-node) cluster and arbitrary P+D topologies
# on larger clusters (e.g., 4P+4D, 2P+4D, 4P+2D, and 2P+2D on an 8-worker cluster).
#
# Compatibility: Bash 3.2+ (macOS default bash & Linux).
# Run from the repository root (`CSE583_OpticalSwitchesForDissagregatedInference/`).
#
# Examples:
#   # 4P+4D (default when 8 workers are in cluster_hosts.env; 2P+2D when 4 workers):
#   bash CloudLabScripts/run_disagg_benchmark.sh --env CloudLabScripts/cluster_hosts.env \
#     --num-prefill 4 --num-decode 4 --num-requests 300 --min-new-tokens 4 --max-new-tokens 8 \
#     --reconfig-ms-list 1,5,10,20,50,100
#
#   # Asymmetric 2P+4D or 4P+2D on the exact same 8-worker cluster:
#   bash CloudLabScripts/run_disagg_benchmark.sh --env CloudLabScripts/cluster_hosts.env \
#     --topology 2x4 --num-requests 300 --min-new-tokens 16 --max-new-tokens 48 \
#     --reconfig-ms-list 10,20,50,100
#
#   bash CloudLabScripts/run_disagg_benchmark.sh --env CloudLabScripts/cluster_hosts.env \
#     --topology 4x2 --num-requests 300 --min-new-tokens 4 --max-new-tokens 8 \
#     --reconfig-ms-list 10,20,50,100
# ==============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -d "CloudLabScripts/disagg_inference" ]; then
    ASSETS_DIR="CloudLabScripts"
else
    ASSETS_DIR="$SCRIPT_DIR"
fi

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15)

MODEL="Qwen/Qwen2.5-3B-Instruct"
MODES="ocs_naive,ocs_smart,eps"
RECONFIG_MS="50.0"
RECONFIG_MS_LIST=""
NUM_REQUESTS="20"
MIN_PROMPT_TOKENS="512"
MAX_PROMPT_TOKENS="1024"
MIN_NEW_TOKENS="16"
MAX_NEW_TOKENS="48"
LOAD_TOLERANCE="2"
PREFILL_CONCURRENCY="2"
NUM_PREFILL=""
NUM_DECODE=""
TOPOLOGY_SPEC=""
RESULTS_DIR="results_cloudlab"
KEEP_WORKERS=0
STOP_WORKERS=0
ENV_FILE=""
POSITIONAL=()

SWITCH_HOST="${SWITCH_HOST:-}"
STARTED_WORKERS=0

print_usage() {
    cat <<'EOF'
Usage (run from the repository root):
  bash CloudLabScripts/run_disagg_benchmark.sh [options] --env CloudLabScripts/cluster_hosts.env
  bash CloudLabScripts/run_disagg_benchmark.sh [options] \
    <switch_user@host> <node0_user@host> ... <node{N-1}_user@host>

Topology Options (defaults to 2P+2D on 4-worker clusters, 4P+4D on 8-worker clusters):
  --num-prefill <P>           Number of Prefill GPU workers (e.g., 2 or 4)
  --num-decode <D>            Number of Decode GPU workers  (e.g., 2 or 4)
  --topology <PxD>            Shorthand for P and D, e.g., 2x2, 4x4, 2x4, 4x2 (or 4P+2D)

Workload & Fabric Options:
  --env <file>                Source SWITCH_HOST and NODE0_HOST..NODE{N-1}_HOST from <file>
  --model <hf_model_id>       Hugging Face model ID (default: Qwen/Qwen2.5-3B-Instruct)
  --modes <csv>               Comma-separated modes (default: ocs_naive,ocs_smart,eps)
  --reconfig-ms <float>       OCS mirror delay in ms (default: 50.0)
  --reconfig-ms-list <csv>    Optional CSV sweep list, e.g., 1,5,10,20,50,100
  --num-requests <int>        Requests per mode run (default: 20)
  --min-prompt-tokens <int>   Min prompt length in tokens (default: 512)
  --max-prompt-tokens <int>   Max prompt length in tokens (default: 1024)
  --min-new-tokens <int>      Min output tokens per request (default: 16)
  --max-new-tokens <int>      Max output tokens per request (default: 48)
  --load-tolerance <int>      Load tolerance for ocs_smart (default: 2)
  --prefill-concurrency <int> Concurrent feeders per Prefill GPU (default: 2)
  --results-dir <dir>         Local output directory (default: results_cloudlab)
  --keep-workers              Keep Prefill/Decode servers running after benchmark
  --stop-workers              Stop running Prefill/Decode servers on all workers and exit
  -h, --help                  Show this help message
EOF
}

validate_target() {
    local label="$1"
    local val="$2"
    if [ -z "$val" ]; then
        echo "ERROR: Missing SSH target for ${label}. Expected <username>@<hostname>." >&2
        return 1
    fi
    if ! printf '%s\n' "$val" | grep -Eq '^[^@[:space:]]+@[^@[:space:]]+$'; then
        echo "ERROR: Invalid SSH target for ${label}: '${val}'. Must be in <username>@<hostname> format." >&2
        return 1
    fi
    return 0
}

parse_topology_spec() {
    local spec="$1"
    # Accept formats like 4x4, 2x4, 4x2, 2P+4D, 4p2d, 2:4
    local cleaned
    cleaned=$(printf '%s' "$spec" | sed -E 's/[PpDd]//g; s/[+:xX]/ /g')
    local p d extra
    read -r p d extra <<EOF
$cleaned
EOF
    if [ -z "${p:-}" ] || [ -z "${d:-}" ] || [ -n "${extra:-}" ]; then
        echo "ERROR: Invalid --topology '${spec}'. Use formats like 4x4, 2x4, 4x2, or 2P+2D." >&2
        return 1
    fi
    if ! printf '%s\n' "$p" | grep -Eq '^[0-9]+$' || ! printf '%s\n' "$d" | grep -Eq '^[0-9]+$'; then
        echo "ERROR: Invalid --topology '${spec}': P and D must be positive integers." >&2
        return 1
    fi
    NUM_PREFILL="$p"
    NUM_DECODE="$d"
    return 0
}

stop_all_workers() {
    local n="${#WORKER_HOSTS[@]}"
    if [ "$n" -eq 0 ]; then
        return 0
    fi
    echo "Stopping Prefill/Decode worker daemons on node0..node$((n - 1))..."
    local pids=()
    local i=0
    while [ "$i" -lt "$n" ]; do
        ssh "${SSH_OPTS[@]}" "${WORKER_HOSTS[$i]}" \
            "pkill -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null >/dev/null 2>&1 &
        pids[$i]=$!
        i=$((i + 1))
    done
    i=0
    while [ "$i" -lt "$n" ]; do
        wait "${pids[$i]}" || true
        i=$((i + 1))
    done
}

cleanup_on_exit() {
    if [ "$KEEP_WORKERS" -eq 0 ] && [ "$STARTED_WORKERS" -eq 1 ]; then
        stop_all_workers
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --env) ENV_FILE="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --modes) MODES="$2"; shift 2 ;;
        --reconfig-ms) RECONFIG_MS="$2"; shift 2 ;;
        --reconfig-ms-list) RECONFIG_MS_LIST="$2"; shift 2 ;;
        --num-requests) NUM_REQUESTS="$2"; shift 2 ;;
        --min-prompt-tokens) MIN_PROMPT_TOKENS="$2"; shift 2 ;;
        --max-prompt-tokens) MAX_PROMPT_TOKENS="$2"; shift 2 ;;
        --min-new-tokens) MIN_NEW_TOKENS="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --load-tolerance) LOAD_TOLERANCE="$2"; shift 2 ;;
        --prefill-concurrency) PREFILL_CONCURRENCY="$2"; shift 2 ;;
        --num-prefill) NUM_PREFILL="$2"; shift 2 ;;
        --num-decode) NUM_DECODE="$2"; shift 2 ;;
        --topology) TOPOLOGY_SPEC="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        --keep-workers) KEEP_WORKERS=1; shift ;;
        --stop-workers) STOP_WORKERS=1; shift ;;
        -h|--help) print_usage; exit 0 ;;
        -*)
            echo "ERROR: Unknown option: $1" >&2
            print_usage >&2
            exit 1
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [ -n "$TOPOLOGY_SPEC" ]; then
    parse_topology_spec "$TOPOLOGY_SPEC" || exit 1
fi

WORKER_HOSTS=()
if [ -n "$ENV_FILE" ]; then
    if [ ! -f "$ENV_FILE" ]; then
        echo "ERROR: Env file not found: $ENV_FILE" >&2
        exit 1
    fi
    if [ "${#POSITIONAL[@]}" -gt 0 ]; then
        echo "ERROR: Do not pass positional hosts together with --env." >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    . "$ENV_FILE"

    idx=0
    while [ "$idx" -lt 32 ]; do
        eval "nh=\${NODE${idx}_HOST:-}"
        if [ -z "$nh" ]; then
            break
        fi
        WORKER_HOSTS[$idx]="$nh"
        idx=$((idx + 1))
    done
else
    if [ "${#POSITIONAL[@]}" -lt 3 ]; then
        echo "ERROR: Expected <switch> plus at least 2 worker <username>@<hostname> arguments (got ${#POSITIONAL[@]})." >&2
        echo "" >&2
        print_usage >&2
        exit 1
    fi
    SWITCH_HOST="${POSITIONAL[0]}"
    idx=1
    while [ "$idx" -lt "${#POSITIONAL[@]}" ]; do
        WORKER_HOSTS[$((idx - 1))]="${POSITIONAL[$idx]}"
        idx=$((idx + 1))
    done
fi

TOTAL_WORKERS="${#WORKER_HOSTS[@]}"
if [ "$TOTAL_WORKERS" -lt 2 ]; then
    echo "ERROR: Need at least 2 worker hosts defined; found ${TOTAL_WORKERS}." >&2
    exit 1
fi

VALIDATION_FAILED=0
validate_target "optical-switch" "$SWITCH_HOST" || VALIDATION_FAILED=1
i=0
while [ "$i" -lt "$TOTAL_WORKERS" ]; do
    validate_target "node${i}" "${WORKER_HOSTS[$i]}" || VALIDATION_FAILED=1
    i=$((i + 1))
done
if [ "$VALIDATION_FAILED" -ne 0 ]; then
    echo "" >&2
    print_usage >&2
    exit 1
fi

if [ "$STOP_WORKERS" -eq 1 ]; then
    stop_all_workers
    echo "Workers stopped."
    exit 0
fi

# Default P and D to half of TOTAL_WORKERS when unspecified (4 -> 2P+2D, 8 -> 4P+4D)
if [ -z "$NUM_PREFILL" ] && [ -z "$NUM_DECODE" ]; then
    NUM_PREFILL=$((TOTAL_WORKERS / 2))
    NUM_DECODE=$((TOTAL_WORKERS - NUM_PREFILL))
elif [ -z "$NUM_PREFILL" ] || [ -z "$NUM_DECODE" ]; then
    echo "ERROR: Please specify both --num-prefill and --num-decode (or use --topology PxD)." >&2
    exit 1
fi

if [ "$NUM_PREFILL" -lt 1 ] || [ "$NUM_DECODE" -lt 1 ]; then
    echo "ERROR: --num-prefill (${NUM_PREFILL}) and --num-decode (${NUM_DECODE}) must both be >= 1." >&2
    exit 1
fi

ACTIVE_WORKERS=$((NUM_PREFILL + NUM_DECODE))
if [ "$ACTIVE_WORKERS" -gt "$TOTAL_WORKERS" ]; then
    echo "ERROR: Requested ${NUM_PREFILL}P+${NUM_DECODE}D (${ACTIVE_WORKERS} GPU workers), but only ${TOTAL_WORKERS} workers are configured." >&2
    exit 1
fi

TOPO_TAG="${NUM_PREFILL}P${NUM_DECODE}D"
echo "=============================================================================="
echo " Topology: ${NUM_PREFILL}P+${NUM_DECODE}D (using node0..node$((ACTIVE_WORKERS - 1)) out of ${TOTAL_WORKERS} configured workers)"
echo "   Prefill : node0..node$((NUM_PREFILL - 1))"
echo "   Decode  : node${NUM_PREFILL}..node$((ACTIVE_WORKERS - 1))"
echo "=============================================================================="

for req_file in \
    "${ASSETS_DIR}/optical_controller.py" \
    "${ASSETS_DIR}/disagg_inference/common.py" \
    "${ASSETS_DIR}/disagg_inference/prefill_worker.py" \
    "${ASSETS_DIR}/disagg_inference/decode_worker.py" \
    "${ASSETS_DIR}/disagg_inference/coordinator.py"; do
    if [ ! -f "$req_file" ]; then
        echo "ERROR: Required file missing: ${req_file}" >&2
        exit 1
    fi
done

trap cleanup_on_exit EXIT

# Build list of hosts needed for this run: switch + active workers (node0..node{ACTIVE_WORKERS-1})
ALL_HOSTS=("$SWITCH_HOST")
i=0
while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
    ALL_HOSTS[$((i + 1))]="${WORKER_HOSTS[$i]}"
    i=$((i + 1))
done
TOTAL_ACTIVE_HOSTS="${#ALL_HOSTS[@]}"

ALL_IPS=()
echo ""
echo "=============================================================================="
echo " 1. DISCOVERING MANAGEMENT CONTROL IPs (eno1)"
echo "=============================================================================="
idx=0
while [ "$idx" -lt "$TOTAL_ACTIVE_HOSTS" ]; do
    host="${ALL_HOSTS[$idx]}"
    ctrl_ip=$(ssh "${SSH_OPTS[@]}" "$host" \
        "ip -4 route get 8.8.8.8 | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\") {print \$(i+1); exit}}'" </dev/null 2>/dev/null | tr -d '[:space:]')
    if [ -z "$ctrl_ip" ]; then
        echo "ERROR: Could not discover control-plane IP on ${host}" >&2
        exit 1
    fi
    ALL_IPS[$idx]="$ctrl_ip"
    echo "  -> Host[${idx}] ${host} : control_ip=${ctrl_ip}"
    idx=$((idx + 1))
done

SWITCH_CTRL_IP="${ALL_IPS[0]}"

echo ""
echo "=============================================================================="
echo " 2. PREPARING STORAGE (/mydata) & OPTICAL IPs ON ACTIVE WORKERS"
echo "=============================================================================="
PIDS=()
i=0
while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
    host="${WORKER_HOSTS[$i]}"
    (
        ssh "${SSH_OPTS[@]}" "$host" "bash -s" <<'REMOTE_EOF'
set -u
ROOT_FREE_KB=$(df -Pk "$HOME" | awk 'NR==2 {print $4}')
if [ -n "$ROOT_FREE_KB" ] && [ "$ROOT_FREE_KB" -lt 20971520 ]; then
    sudo mkdir -p /mydata
    if ! mountpoint -q /mydata 2>/dev/null; then
        if [ -x /usr/local/etc/emulab/mkextrafs.pl ]; then
            sudo /usr/local/etc/emulab/mkextrafs.pl /mydata || true
        fi
    fi
    sudo chmod 777 /mydata
fi

IFACE=$(ip -o -4 addr show | awk '/192\.168\./ {print $2; exit}')
IDX=$(ip -o -4 addr show | awk '/192\.168\./ {split($4, a, "."); print a[3]; exit}')
if [ -n "$IFACE" ] && [ -n "$IDX" ]; then
    if ! ip -o -4 addr show dev "$IFACE" | grep -q "10\.10\.1\.${IDX}/"; then
        sudo ip addr add "10.10.1.${IDX}/24" dev "$IFACE" || true
    fi
fi

if ! python3 -c "import torch, transformers; from transformers import AutoModelForCausalLM; assert torch.cuda.is_available() and transformers.is_torch_available(); _ = AutoModelForCausalLM" >/dev/null 2>&1; then
    python3 -m pip install "transformers==4.48.3" "accelerate==1.3.0" "safetensors>=0.4.3,<0.6" "numpy<2" requests || exit 1
fi
REMOTE_EOF
    ) >/tmp/disagg_prep_${i}.log 2>&1 &
    PIDS[$i]=$!
    i=$((i + 1))
done

i=0
while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
    if ! wait "${PIDS[$i]}"; then
        echo "ERROR: Storage/IP preparation failed on node${i}. Log:" >&2
        cat "/tmp/disagg_prep_${i}.log" >&2
        exit 1
    fi
    echo "  [OK] node${i} storage & optical IP ready"
    i=$((i + 1))
done

# Stop any leftover daemons on spare workers (node{ACTIVE_WORKERS}..node{TOTAL_WORKERS-1})
if [ "$ACTIVE_WORKERS" -lt "$TOTAL_WORKERS" ]; then
    spare_idx="$ACTIVE_WORKERS"
    while [ "$spare_idx" -lt "$TOTAL_WORKERS" ]; do
        ssh "${SSH_OPTS[@]}" "${WORKER_HOSTS[$spare_idx]}" \
            "pkill -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null >/dev/null 2>&1 || true
        spare_idx=$((spare_idx + 1))
    done
fi

echo ""
echo "=============================================================================="
echo " 3. SYNCING BENCHMARK CODE TO ${TOTAL_ACTIVE_HOSTS} NODES"
echo "=============================================================================="
PIDS=()
idx=0
while [ "$idx" -lt "$TOTAL_ACTIVE_HOSTS" ]; do
    host="${ALL_HOSTS[$idx]}"
    (
        ssh "${SSH_OPTS[@]}" "$host" "mkdir -p ~/disagg_bench/disagg_inference" </dev/null
        scp "${SSH_OPTS[@]}" \
            "${ASSETS_DIR}/optical_controller.py" \
            "${host}:~/disagg_bench/" >/dev/null
        scp "${SSH_OPTS[@]}" \
            "${ASSETS_DIR}/disagg_inference/"*.py \
            "${host}:~/disagg_bench/disagg_inference/" >/dev/null
    ) >/tmp/disagg_sync_${idx}.log 2>&1 &
    PIDS[$idx]=$!
    idx=$((idx + 1))
done

idx=0
while [ "$idx" -lt "$TOTAL_ACTIVE_HOSTS" ]; do
    if ! wait "${PIDS[$idx]}"; then
        echo "ERROR: Code sync failed for ${ALL_HOSTS[$idx]}:" >&2
        cat "/tmp/disagg_sync_${idx}.log" >&2
        exit 1
    fi
    echo "  [OK] Synced code to ${ALL_HOSTS[$idx]}"
    idx=$((idx + 1))
done

# Ensure br-ocs exists on optical-switch with all TOTAL_WORKERS ports attached
CUR_PORTS=$(ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" \
    "if sudo ovs-vsctl br-exists br-ocs 2>/dev/null; then sudo ovs-vsctl list-ports br-ocs | wc -l; else echo 0; fi" </dev/null 2>/dev/null | tr -d '[:space:]')
if [ "${CUR_PORTS:-0}" -lt "$TOTAL_WORKERS" ]; then
    echo "[switch] Initializing br-ocs (${TOTAL_WORKERS} ports) via optical_controller.py --init ..."
    ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" \
        "python3 ~/disagg_bench/optical_controller.py --init --num-ports ${TOTAL_WORKERS}" </dev/null
fi

echo ""
echo "=============================================================================="
echo " 4. STARTING WORKER SERVERS (${NUM_PREFILL}P+${NUM_DECODE}D, model=${MODEL})"
echo "=============================================================================="
STARTED_WORKERS=1

PREFILL_URLS_CSV=""
DECODE_URLS_CSV=""
DECODE_OPT_IPS_CSV=""
PREFILL_PORTS_CSV=""
DECODE_PORTS_CSV=""

i=0
while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
    host="${WORKER_HOSTS[$i]}"
    ctrl_ip="${ALL_IPS[$((i + 1))]}"
    opt_ip="10.10.1.$((i + 1))"

    if [ "$i" -lt "$NUM_PREFILL" ]; then
        role="prefill"
        wid="$i"
        script="prefill_worker.py"
        extra_flags=""
        if [ -z "$PREFILL_URLS_CSV" ]; then
            PREFILL_URLS_CSV="http://${ctrl_ip}:8100"
            PREFILL_PORTS_CSV="${i}"
        else
            PREFILL_URLS_CSV="${PREFILL_URLS_CSV},http://${ctrl_ip}:8100"
            PREFILL_PORTS_CSV="${PREFILL_PORTS_CSV},${i}"
        fi
    else
        role="decode"
        wid="$((i - NUM_PREFILL))"
        script="decode_worker.py"
        extra_flags="--optical-port 5000"
        if [ -z "$DECODE_URLS_CSV" ]; then
            DECODE_URLS_CSV="http://${ctrl_ip}:8100"
            DECODE_OPT_IPS_CSV="${opt_ip}"
            DECODE_PORTS_CSV="${i}"
        else
            DECODE_URLS_CSV="${DECODE_URLS_CSV},http://${ctrl_ip}:8100"
            DECODE_OPT_IPS_CSV="${DECODE_OPT_IPS_CSV},${opt_ip}"
            DECODE_PORTS_CSV="${DECODE_PORTS_CSV},${i}"
        fi
    fi

    # Reuse ONLY if status=ready, model matches, role matches, AND worker_id matches
    HEALTH_JSON=$(ssh "${SSH_OPTS[@]}" "$host" "curl -fsS http://127.0.0.1:8100/health" </dev/null 2>/dev/null || true)
    if [ -n "$HEALTH_JSON" ] \
        && printf '%s\n' "$HEALTH_JSON" | grep -Eq '"status":[[:space:]]*"ready"' \
        && printf '%s\n' "$HEALTH_JSON" | grep -Eq "\"model\":[[:space:]]*\"${MODEL}\"" \
        && printf '%s\n' "$HEALTH_JSON" | grep -Eq "\"role\":[[:space:]]*\"${role}\"" \
        && printf '%s\n' "$HEALTH_JSON" | grep -Eq "\"worker_id\":[[:space:]]*${wid}([,}[:space:]]|$)"; then
        echo "  [REUSE] node${i} (${role}-${wid}, ${opt_ip}) already healthy with ${MODEL}"
        i=$((i + 1))
        continue
    fi

    echo "  [START] node${i} (${role}-${wid}, ${opt_ip}) loading ${MODEL} ..."
    ssh "${SSH_OPTS[@]}" "$host" \
        "pkill -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null >/dev/null 2>&1 || true
    ssh "${SSH_OPTS[@]}" "$host" \
        "nohup python3 ~/disagg_bench/disagg_inference/${script} --worker-id ${wid} --model '${MODEL}' --control-port 8100 --optical-ip ${opt_ip} ${extra_flags} > ~/disagg_bench/worker.log 2>&1 < /dev/null & echo \$! > ~/disagg_bench/worker.pid" </dev/null
    i=$((i + 1))
done

echo ""
echo "Polling ${ACTIVE_WORKERS} workers until model download + FP16 load + P100 warmup complete (up to 600s)..."
DEADLINE=$(( $(date +%s) + 600 ))
READY_FLAGS=()
i=0
while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
    READY_FLAGS[$i]=0
    i=$((i + 1))
done

while true; do
    ALL_READY=1
    i=0
    while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
        if [ "${READY_FLAGS[$i]}" -eq 1 ]; then
            i=$((i + 1))
            continue
        fi
        host="${WORKER_HOSTS[$i]}"
        HEALTH_JSON=$(ssh "${SSH_OPTS[@]}" "$host" "curl -fsS http://127.0.0.1:8100/health" </dev/null 2>/dev/null || true)
        if [ -n "$HEALTH_JSON" ] && printf '%s\n' "$HEALTH_JSON" | grep -Eq '"status":[[:space:]]*"ready"'; then
            READY_FLAGS[$i]=1
            echo "  [READY] node${i} (${host}) is ready!"
        else
            ALIVE=$(ssh "${SSH_OPTS[@]}" "$host" "pgrep -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null 2>/dev/null)
            if [ -z "$ALIVE" ]; then
                echo "ERROR: Worker on node${i} (${host}) exited prematurely! Last 40 log lines:" >&2
                ssh "${SSH_OPTS[@]}" "$host" "tail -n 40 ~/disagg_bench/worker.log" </dev/null >&2 || true
                exit 1
            fi
            ALL_READY=0
        fi
        i=$((i + 1))
    done

    if [ "$ALL_READY" -eq 1 ]; then
        break
    fi

    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        echo "ERROR: Timed out waiting 600s for workers to become ready." >&2
        i=0
        while [ "$i" -lt "$ACTIVE_WORKERS" ]; do
            if [ "${READY_FLAGS[$i]}" -eq 0 ]; then
                echo "--- node${i} (${WORKER_HOSTS[$i]}) worker.log tail ---" >&2
                ssh "${SSH_OPTS[@]}" "${WORKER_HOSTS[$i]}" "tail -n 30 ~/disagg_bench/worker.log" </dev/null >&2 || true
            fi
            i=$((i + 1))
        done
        exit 1
    fi
    echo "  ... waiting for model load/warmup (next check in 10s)..."
    sleep 10
done

echo ""
echo "=============================================================================="
echo " 5. RUNNING COORDINATOR BENCHMARK (${NUM_PREFILL}P+${NUM_DECODE}D) ON optical-switch"
echo "=============================================================================="
RUN_TS="$(date +%Y%m%d_%H%M%S)_${TOPO_TAG}"
REMOTE_OUT_DIR="~/disagg_results/${RUN_TS}"
LOCAL_OUT_DIR="${RESULTS_DIR}/${RUN_TS}"
mkdir -p "$LOCAL_OUT_DIR"

RECONF_ARG="--reconfig-ms ${RECONFIG_MS}"
if [ -n "$RECONFIG_MS_LIST" ]; then
    RECONF_ARG="--reconfig-ms-list ${RECONFIG_MS_LIST}"
fi

ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" \
    "python3 ~/disagg_bench/disagg_inference/coordinator.py \
        --coord-control-ip '${SWITCH_CTRL_IP}' \
        --coord-port 8200 \
        --prefill-urls '${PREFILL_URLS_CSV}' \
        --decode-urls '${DECODE_URLS_CSV}' \
        --decode-optical-ips '${DECODE_OPT_IPS_CSV}' \
        --prefill-ports '${PREFILL_PORTS_CSV}' \
        --decode-ports '${DECODE_PORTS_CSV}' \
        --decode-optical-port 5000 \
        --modes '${MODES}' \
        ${RECONF_ARG} \
        --num-requests '${NUM_REQUESTS}' \
        --min-prompt-tokens '${MIN_PROMPT_TOKENS}' \
        --max-prompt-tokens '${MAX_PROMPT_TOKENS}' \
        --min-new-tokens '${MIN_NEW_TOKENS}' \
        --max-new-tokens '${MAX_NEW_TOKENS}' \
        --load-tolerance '${LOAD_TOLERANCE}' \
        --prefill-concurrency '${PREFILL_CONCURRENCY}' \
        --output-dir ${REMOTE_OUT_DIR}" </dev/null

echo ""
echo "=============================================================================="
echo " 6. DOWNLOADING RESULTS TO ${LOCAL_OUT_DIR}"
echo "=============================================================================="
scp "${SSH_OPTS[@]}" "${SWITCH_HOST}:${REMOTE_OUT_DIR}/*" "${LOCAL_OUT_DIR}/"
echo "Saved CSV and Markdown results to: ${LOCAL_OUT_DIR}"
ls -lh "$LOCAL_OUT_DIR"
