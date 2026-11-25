#!/usr/bin/env bash
# ==============================================================================
# CloudLab 2P+2D Disaggregated LLM Inference Benchmark Runner
#
# Compatibility: Bash 3.2+ (macOS default bash & Linux).
# Run from the repository root (`CSE583_OpticalSwitchesForDissagregatedInference/`).
#
# Architecture:
#   - optical-switch : Coordinator + OVS optical switch emulator (br-ocs)
#   - node0, node1   : Prefill GPU workers (10.10.1.1, 10.10.1.2)
#   - node2, node3   : Decode GPU workers  (10.10.1.3, 10.10.1.4)
#
# Usage:
#   bash CloudLabScripts/run_disagg_benchmark.sh --env CloudLabScripts/cluster_hosts.env
#   bash CloudLabScripts/run_disagg_benchmark.sh [options] \
#     <switch_user@host> <node0_user@host> <node1_user@host> <node2_user@host> <node3_user@host>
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
RESULTS_DIR="results_cloudlab"
KEEP_WORKERS=0
STOP_WORKERS=0
ENV_FILE=""
POSITIONAL=()

SWITCH_HOST="${SWITCH_HOST:-}"
NODE0_HOST="${NODE0_HOST:-}"
NODE1_HOST="${NODE1_HOST:-}"
NODE2_HOST="${NODE2_HOST:-}"
NODE3_HOST="${NODE3_HOST:-}"

STARTED_WORKERS=0

print_usage() {
    cat <<'EOF'
Usage (run from the repository root):
  bash CloudLabScripts/run_disagg_benchmark.sh [options] \
    <switch_user@host> <node0_user@host> <node1_user@host> <node2_user@host> <node3_user@host>
  bash CloudLabScripts/run_disagg_benchmark.sh [options] --env CloudLabScripts/cluster_hosts.env

Required SSH target format:
  Every host must be provided as <username>@<hostname>, found in the
  "SSH command" column of your CloudLab experiment's "List View" tab.

Options:
  --env <file>                Source SWITCH_HOST and NODE0_HOST..NODE3_HOST from <file>
  --model <hf_model_id>       Hugging Face model ID (default: Qwen/Qwen2.5-3B-Instruct)
  --modes <csv>               Comma-separated modes (default: ocs_naive,ocs_smart,eps)
  --reconfig-ms <float>       OCS mirror delay in ms (default: 50.0)
  --reconfig-ms-list <csv>    Optional CSV sweep list, e.g., 10,20,50,100
  --num-requests <int>        Requests per mode run (default: 20)
  --min-prompt-tokens <int>   Min prompt length in tokens (default: 512)
  --max-prompt-tokens <int>   Max prompt length in tokens (default: 1024)
  --min-new-tokens <int>      Min output tokens per request (default: 16)
  --max-new-tokens <int>      Max output tokens per request (default: 48)
  --load-tolerance <int>      Load tolerance for ocs_smart (default: 2)
  --results-dir <dir>         Local output directory (default: results_cloudlab)
  --keep-workers              Keep Prefill/Decode servers running after benchmark
  --stop-workers              Stop running Prefill/Decode servers on node0..node3 and exit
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

stop_all_workers() {
    local hosts=("$NODE0_HOST" "$NODE1_HOST" "$NODE2_HOST" "$NODE3_HOST")
    echo "Stopping Prefill/Decode worker daemons on node0..node3..."
    local pids=()
    local i
    for i in 0 1 2 3; do
        ssh "${SSH_OPTS[@]}" "${hosts[$i]}" \
            "pkill -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null >/dev/null 2>&1 &
        pids[$i]=$!
    done
    for i in 0 1 2 3; do
        wait "${pids[$i]}" || true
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
else
    if [ "${#POSITIONAL[@]}" -ne 5 ]; then
        echo "ERROR: Expected 5 positional <username>@<hostname> arguments (got ${#POSITIONAL[@]})." >&2
        echo "" >&2
        print_usage >&2
        exit 1
    fi
    SWITCH_HOST="${POSITIONAL[0]}"
    NODE0_HOST="${POSITIONAL[1]}"
    NODE1_HOST="${POSITIONAL[2]}"
    NODE2_HOST="${POSITIONAL[3]}"
    NODE3_HOST="${POSITIONAL[4]}"
fi

VALIDATION_FAILED=0
validate_target "optical-switch" "$SWITCH_HOST" || VALIDATION_FAILED=1
validate_target "node0" "$NODE0_HOST" || VALIDATION_FAILED=1
validate_target "node1" "$NODE1_HOST" || VALIDATION_FAILED=1
validate_target "node2" "$NODE2_HOST" || VALIDATION_FAILED=1
validate_target "node3" "$NODE3_HOST" || VALIDATION_FAILED=1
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

WORKER_HOSTS=("$NODE0_HOST" "$NODE1_HOST" "$NODE2_HOST" "$NODE3_HOST")
ALL_HOSTS=("$SWITCH_HOST" "$NODE0_HOST" "$NODE1_HOST" "$NODE2_HOST" "$NODE3_HOST")
ALL_IPS=()

echo "=============================================================================="
echo " 1. DISCOVERING MANAGEMENT CONTROL IPs (eno1)"
echo "=============================================================================="
for idx in 0 1 2 3 4; do
    host="${ALL_HOSTS[$idx]}"
    ctrl_ip=$(ssh "${SSH_OPTS[@]}" "$host" \
        "ip -4 route get 8.8.8.8 | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\") {print \$(i+1); exit}}'" </dev/null 2>/dev/null | tr -d '[:space:]')
    if [ -z "$ctrl_ip" ]; then
        echo "ERROR: Could not discover control-plane IP on ${host}" >&2
        exit 1
    fi
    ALL_IPS[$idx]="$ctrl_ip"
    echo "  -> Host[${idx}] ${host} : control_ip=${ctrl_ip}"
done

SWITCH_CTRL_IP="${ALL_IPS[0]}"
NODE0_CTRL_IP="${ALL_IPS[1]}"
NODE1_CTRL_IP="${ALL_IPS[2]}"
NODE2_CTRL_IP="${ALL_IPS[3]}"
NODE3_CTRL_IP="${ALL_IPS[4]}"

echo ""
echo "=============================================================================="
echo " 2. PREPARING STORAGE (/mydata) & OPTICAL IPs ON WORKERS"
echo "=============================================================================="
PIDS=()
for i in 0 1 2 3; do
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
done

for i in 0 1 2 3; do
    if ! wait "${PIDS[$i]}"; then
        echo "ERROR: Storage/IP preparation failed on node${i}. Log:" >&2
        cat "/tmp/disagg_prep_${i}.log" >&2
        exit 1
    fi
    echo "  [OK] node${i} storage & optical IP ready"
done

echo ""
echo "=============================================================================="
echo " 3. SYNCING BENCHMARK CODE TO ALL 5 NODES"
echo "=============================================================================="
PIDS=()
for idx in 0 1 2 3 4; do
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
done

for idx in 0 1 2 3 4; do
    if ! wait "${PIDS[$idx]}"; then
        echo "ERROR: Code sync failed for ${ALL_HOSTS[$idx]}:" >&2
        cat "/tmp/disagg_sync_${idx}.log" >&2
        exit 1
    fi
    echo "  [OK] Synced code to ${ALL_HOSTS[$idx]}"
done

# Ensure br-ocs exists on optical-switch
if ! ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "sudo ovs-vsctl br-exists br-ocs" </dev/null 2>/dev/null; then
    echo "[switch] Initializing br-ocs via optical_controller.py --init ..."
    ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "python3 ~/disagg_bench/optical_controller.py --init" </dev/null
fi

echo ""
echo "=============================================================================="
echo " 4. STARTING WORKER SERVERS (model=${MODEL})"
echo "=============================================================================="
STARTED_WORKERS=1

for i in 0 1 2 3; do
    host="${WORKER_HOSTS[$i]}"
    opt_ip="10.10.1.$((i + 1))"
    if [ "$i" -lt 2 ]; then
        role="prefill"
        wid="$i"
        script="prefill_worker.py"
        extra_flags=""
    else
        role="decode"
        wid="$((i - 2))"
        script="decode_worker.py"
        extra_flags="--optical-port 5000"
    fi

    # Check if already running with the exact requested model
    HEALTH_JSON=$(ssh "${SSH_OPTS[@]}" "$host" "curl -fsS http://127.0.0.1:8100/health" </dev/null 2>/dev/null || true)
    if [ -n "$HEALTH_JSON" ] && printf '%s\n' "$HEALTH_JSON" | grep -Eq '"status":[[:space:]]*"ready"' && printf '%s\n' "$HEALTH_JSON" | grep -Eq "\"model\":[[:space:]]*\"${MODEL}\""; then
        echo "  [REUSE] node${i} (${role}-${wid}) already healthy with ${MODEL}"
        continue
    fi

    echo "  [START] node${i} (${role}-${wid}) loading ${MODEL} ..."
    ssh "${SSH_OPTS[@]}" "$host" \
        "pkill -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null >/dev/null 2>&1 || true
    ssh "${SSH_OPTS[@]}" "$host" \
        "nohup python3 ~/disagg_bench/disagg_inference/${script} --worker-id ${wid} --model '${MODEL}' --control-port 8100 --optical-ip ${opt_ip} ${extra_flags} > ~/disagg_bench/worker.log 2>&1 < /dev/null & echo \$! > ~/disagg_bench/worker.pid" </dev/null
done

echo ""
echo "Polling workers until model download + FP16 load + P100 warmup complete (up to 600s)..."
DEADLINE=$(( $(date +%s) + 600 ))
READY_FLAGS=(0 0 0 0)

while true; do
    ALL_READY=1
    for i in 0 1 2 3; do
        if [ "${READY_FLAGS[$i]}" -eq 1 ]; then
            continue
        fi
        host="${WORKER_HOSTS[$i]}"
        HEALTH_JSON=$(ssh "${SSH_OPTS[@]}" "$host" "curl -fsS http://127.0.0.1:8100/health" </dev/null 2>/dev/null || true)
        if [ -n "$HEALTH_JSON" ] && printf '%s\n' "$HEALTH_JSON" | grep -Eq '"status":[[:space:]]*"ready"'; then
            READY_FLAGS[$i]=1
            echo "  [READY] node${i} (${host}) is ready!"
        else
            # Fail fast if worker process exited
            ALIVE=$(ssh "${SSH_OPTS[@]}" "$host" "pgrep -f '[d]isagg_inference/(prefill|decode)_worker\.py' || true" </dev/null 2>/dev/null)
            if [ -z "$ALIVE" ]; then
                echo "ERROR: Worker on node${i} (${host}) exited prematurely! Last 40 log lines:" >&2
                ssh "${SSH_OPTS[@]}" "$host" "tail -n 40 ~/disagg_bench/worker.log" </dev/null >&2 || true
                exit 1
            fi
            ALL_READY=0
        fi
    done

    if [ "$ALL_READY" -eq 1 ]; then
        break
    fi

    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        echo "ERROR: Timed out waiting 600s for workers to become ready." >&2
        for i in 0 1 2 3; do
            if [ "${READY_FLAGS[$i]}" -eq 0 ]; then
                echo "--- node${i} (${WORKER_HOSTS[$i]}) worker.log tail ---" >&2
                ssh "${SSH_OPTS[@]}" "${WORKER_HOSTS[$i]}" "tail -n 30 ~/disagg_bench/worker.log" </dev/null >&2 || true
            fi
        done
        exit 1
    fi
    echo "  ... waiting for model load/warmup (next check in 10s)..."
    sleep 10
done

echo ""
echo "=============================================================================="
echo " 5. RUNNING COORDINATOR BENCHMARK ON optical-switch"
echo "=============================================================================="
RUN_TS="$(date +%Y%m%d_%H%M%S)"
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
        --prefill-urls 'http://${NODE0_CTRL_IP}:8100,http://${NODE1_CTRL_IP}:8100' \
        --decode-urls 'http://${NODE2_CTRL_IP}:8100,http://${NODE3_CTRL_IP}:8100' \
        --decode-optical-ips '10.10.1.3,10.10.1.4' \
        --decode-optical-port 5000 \
        --modes '${MODES}' \
        ${RECONF_ARG} \
        --num-requests '${NUM_REQUESTS}' \
        --min-prompt-tokens '${MIN_PROMPT_TOKENS}' \
        --max-prompt-tokens '${MAX_PROMPT_TOKENS}' \
        --min-new-tokens '${MIN_NEW_TOKENS}' \
        --max-new-tokens '${MAX_NEW_TOKENS}' \
        --load-tolerance '${LOAD_TOLERANCE}' \
        --output-dir ${REMOTE_OUT_DIR}" </dev/null

echo ""
echo "=============================================================================="
echo " 6. DOWNLOADING RESULTS TO ${LOCAL_OUT_DIR}"
echo "=============================================================================="
scp "${SSH_OPTS[@]}" "${SWITCH_HOST}:${REMOTE_OUT_DIR}/*" "${LOCAL_OUT_DIR}/"
echo "Saved CSV and Markdown results to: ${LOCAL_OUT_DIR}"
ls -lh "$LOCAL_OUT_DIR"
