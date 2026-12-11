#!/usr/bin/env bash
# ==============================================================================
# CloudLab N-Node GPU + Optical Circuit Switch (OCS) Automated Setup Script
#
# Supports 4 workers (5-node 2P+2D), 8 workers (9-node 4P+4D / 2P+4D / 4P+2D),
# or any N-worker star topology (`NODE0_HOST..NODE{N-1}_HOST`).
#
# Compatibility: Bash 3.2+ (macOS default bash & Linux).
#
# Usage (run from the repository root on your local laptop):
#   Option A — Load hosts from an env file (see CloudLabScripts/cluster_hosts.env.example):
#     bash CloudLabScripts/setup_cluster.sh --env CloudLabScripts/cluster_hosts.env
#
#   Option B — Positional SSH targets in exact <username>@<hostname> format:
#     bash CloudLabScripts/setup_cluster.sh \
#       <switch_user@host> <node0_user@host> ... <node{N-1}_user@host>
# ==============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15)

SKIP_SWITCH=0
SKIP_WORKERS=0
FORCE_PIP=0
ENV_FILE=""
POSITIONAL=()

SWITCH_HOST="${SWITCH_HOST:-}"

print_usage() {
    cat <<'EOF'
Usage (run from the repository root):
  bash CloudLabScripts/setup_cluster.sh [options] --env CloudLabScripts/cluster_hosts.env
  bash CloudLabScripts/setup_cluster.sh [options] <switch_user@host> <node0_user@host> ... <node{N-1}_user@host>

Required SSH target format:
  Every host must be provided as <username>@<hostname>, found in the
  "SSH command" column of your CloudLab experiment's "List View" tab.

Options:
  --env <file>     Source SWITCH_HOST and NODE0_HOST..NODE{N-1}_HOST from <file>
  --skip-switch    Skip optical-switch setup
  --skip-workers   Skip worker node driver/IP/PyTorch setup
  --force-pip      Reinstall PyTorch 2.5.1+cu121 & transformers even if present
  -h, --help       Show this help message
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

while [ $# -gt 0 ]; do
    case "$1" in
        --env)
            if [ $# -lt 2 ]; then
                echo "ERROR: --env requires a file path." >&2
                exit 1
            fi
            ENV_FILE="$2"
            shift 2
            ;;
        --skip-switch)
            SKIP_SWITCH=1
            shift
            ;;
        --skip-workers)
            SKIP_WORKERS=1
            shift
            ;;
        --force-pip)
            FORCE_PIP=1
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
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

    # Check for accidentally gapped NODE<k>_HOST definitions
    check_idx=$((idx + 1))
    while [ "$check_idx" -lt 32 ]; do
        eval "later_nh=\${NODE${check_idx}_HOST:-}"
        if [ -n "$later_nh" ]; then
            echo "ERROR: Found NODE${check_idx}_HOST set, but NODE${idx}_HOST is missing/empty." >&2
            exit 1
        fi
        check_idx=$((check_idx + 1))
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

NUM_WORKERS="${#WORKER_HOSTS[@]}"
if [ "$NUM_WORKERS" -lt 2 ]; then
    echo "ERROR: Need at least 2 worker hosts defined (NODE0_HOST, NODE1_HOST, ...); found ${NUM_WORKERS}." >&2
    exit 1
fi

VALIDATION_FAILED=0
if [ "$SKIP_SWITCH" -eq 0 ] || [ -n "$SWITCH_HOST" ]; then
    validate_target "optical-switch" "$SWITCH_HOST" || VALIDATION_FAILED=1
fi
if [ "$SKIP_WORKERS" -eq 0 ]; then
    i=0
    while [ "$i" -lt "$NUM_WORKERS" ]; do
        validate_target "node${i}" "${WORKER_HOSTS[$i]}" || VALIDATION_FAILED=1
        i=$((i + 1))
    done
fi
if [ "$VALIDATION_FAILED" -ne 0 ]; then
    echo "" >&2
    print_usage >&2
    exit 1
fi

TOTAL_NODES=$((NUM_WORKERS + 1))
LAST_WORKER=$((NUM_WORKERS - 1))
LOG_DIR="$(mktemp -d /tmp/cloudlab_setup.XXXXXX)"
echo "Detected ${TOTAL_NODES}-node cluster: optical-switch + ${NUM_WORKERS} GPU workers (node0..node${LAST_WORKER})"
echo "Logs will be saved under: ${LOG_DIR}"
echo ""

# ==============================================================================
# PHASE 1: optical-switch setup
# ==============================================================================
if [ "$SKIP_SWITCH" -eq 0 ]; then
    if [ -f "CloudLabScripts/optical_controller.py" ]; then
        CONTROLLER_PATH="CloudLabScripts/optical_controller.py"
    else
        CONTROLLER_PATH="${SCRIPT_DIR}/optical_controller.py"
    fi
    if [ ! -f "$CONTROLLER_PATH" ]; then
        echo "ERROR: Could not find ${CONTROLLER_PATH}" >&2
        exit 1
    fi

    echo "=============================================================================="
    echo " PHASE 1: Configuring optical-switch (${SWITCH_HOST}) with ${NUM_WORKERS} ports"
    echo "=============================================================================="
    echo "[switch] Copying optical_controller.py via scp..."
    if ! scp "${SSH_OPTS[@]}" "$CONTROLLER_PATH" "${SWITCH_HOST}:~/"; then
        echo "ERROR: scp to ${SWITCH_HOST}:~/ failed." >&2
        exit 1
    fi

    REMOTE_LINES=$(ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "wc -l < ~/optical_controller.py" </dev/null 2>/dev/null | tr -d '[:space:]')
    if [ -z "$REMOTE_LINES" ] || [ "$REMOTE_LINES" -lt 200 ]; then
        echo "ERROR: Remote ~/optical_controller.py looks truncated (${REMOTE_LINES:-0} lines)." >&2
        exit 1
    fi
    echo "[switch] Verified remote optical_controller.py (${REMOTE_LINES} lines)."

    echo "[switch] Running python3 ~/optical_controller.py --init --num-ports ${NUM_WORKERS} ..."
    if ! ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "python3 ~/optical_controller.py --init --num-ports ${NUM_WORKERS}" </dev/null; then
        echo "ERROR: Failed to initialize optical_controller.py on ${SWITCH_HOST}." >&2
        exit 1
    fi
    echo ""
fi

if [ "$SKIP_WORKERS" -eq 1 ]; then
    echo "Skipping worker setup (--skip-workers). Done."
    exit 0
fi

# ==============================================================================
# PHASE 2: Install NVIDIA Driver (535-server) + pip/venv & Reboot in Parallel
# ==============================================================================
echo "=============================================================================="
echo " PHASE 2: Installing NVIDIA drivers (535-server) on node0..node${LAST_WORKER} in parallel"
echo "=============================================================================="

PIDS=()
i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    host="${WORKER_HOSTS[$i]}"
    (
        echo "[node${i}] Target: ${host}"
        if ssh "${SSH_OPTS[@]}" "$host" "nvidia-smi >/dev/null 2>&1" </dev/null; then
            echo "[node${i}] nvidia-smi is already active. Skipping driver install & reboot."
            ssh "${SSH_OPTS[@]}" "$host" \
                "if ! python3 -m pip --version >/dev/null 2>&1 || ! python3 -m venv --help >/dev/null 2>&1; then sudo DEBIAN_FRONTEND=noninteractive apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip python3-venv; fi" </dev/null
            exit $?
        fi

        echo "[node${i}] Installing nvidia-driver-535-server, nvidia-utils-535-server, python3-pip, python3-venv..."
        ssh "${SSH_OPTS[@]}" "$host" \
            "sudo DEBIAN_FRONTEND=noninteractive apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-driver-535-server nvidia-utils-535-server python3-pip python3-venv" </dev/null
        apt_rc=$?
        if [ "$apt_rc" -ne 0 ]; then
            echo "[node${i}] ERROR: apt-get install failed with exit code ${apt_rc}"
            exit "$apt_rc"
        fi

        touch "${LOG_DIR}/node${i}.rebooted"
        echo "[node${i}] Driver installed. Triggering reboot..."
        ssh "${SSH_OPTS[@]}" "$host" "sudo reboot" </dev/null
        reboot_rc=$?
        if [ "$reboot_rc" -ne 0 ] && [ "$reboot_rc" -ne 255 ]; then
            echo "[node${i}] ERROR: Unexpected reboot SSH exit code ${reboot_rc}"
            exit "$reboot_rc"
        fi
        exit 0
    ) >"${LOG_DIR}/node${i}_driver.log" 2>&1 &
    PIDS[$i]=$!
    echo "  -> Started driver check/install for node${i} (PID ${PIDS[$i]}, log: ${LOG_DIR}/node${i}_driver.log)"
    i=$((i + 1))
done

DRIVER_FAILED=0
i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    if wait "${PIDS[$i]}"; then
        echo "  [OK]   node${i} Phase 2 finished."
    else
        echo "  [FAIL] node${i} Phase 2 failed. See ${LOG_DIR}/node${i}_driver.log" >&2
        DRIVER_FAILED=1
    fi
    i=$((i + 1))
done
if [ "$DRIVER_FAILED" -ne 0 ]; then
    exit 1
fi

# Poll rebooted nodes until SSH + nvidia-smi come back up
ANY_REBOOTED=0
i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    if [ -f "${LOG_DIR}/node${i}.rebooted" ]; then
        ANY_REBOOTED=1
        break
    fi
    i=$((i + 1))
done

if [ "$ANY_REBOOTED" -eq 1 ]; then
    echo ""
    echo "Waiting 25s for rebooted worker nodes to begin booting back up..."
    sleep 25

    DEADLINE=$(( $(date +%s) + 420 ))
    while true; do
        PENDING=0
        i=0
        while [ "$i" -lt "$NUM_WORKERS" ]; do
            if [ -f "${LOG_DIR}/node${i}.rebooted" ] && [ ! -f "${LOG_DIR}/node${i}.up" ]; then
                host="${WORKER_HOSTS[$i]}"
                if ssh "${SSH_OPTS[@]}" -o BatchMode=yes "$host" "nvidia-smi >/dev/null 2>&1" </dev/null; then
                    touch "${LOG_DIR}/node${i}.up"
                    echo "  [UP]   node${i} (${host}) is back with nvidia-smi active."
                else
                    PENDING=1
                fi
            fi
            i=$((i + 1))
        done

        if [ "$PENDING" -eq 0 ]; then
            break
        fi

        NOW=$(date +%s)
        if [ "$NOW" -ge "$DEADLINE" ]; then
            echo "ERROR: Timed out waiting 420s for rebooted worker nodes to come back with nvidia-smi." >&2
            i=0
            while [ "$i" -lt "$NUM_WORKERS" ]; do
                if [ -f "${LOG_DIR}/node${i}.rebooted" ] && [ ! -f "${LOG_DIR}/node${i}.up" ]; then
                    echo "  -> node${i} (${WORKER_HOSTS[$i]}) is still unreachable or nvidia-smi failed." >&2
                fi
                i=$((i + 1))
            done
            exit 1
        fi
        echo "  ... still waiting for rebooted nodes (retrying in 10s)..."
        sleep 10
    done
fi
echo ""

# ==============================================================================
# PHASE 3: Optical IPs, /etc/hosts, and P100-Compatible PyTorch Stack
# ==============================================================================
echo "=============================================================================="
echo " PHASE 3: Configuring optical IPs + PyTorch 2.5.1 (cu121) on node0..node${LAST_WORKER}"
echo "=============================================================================="

PIDS=()
i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    host="${WORKER_HOSTS[$i]}"
    (
        echo "[node${i}] Configuring ${host}..."
        ssh "${SSH_OPTS[@]}" "$host" "FORCE_PIP=${FORCE_PIP} NUM_WORKERS=${NUM_WORKERS} bash -s" <<'REMOTE_EOF'
set -u

IFACE=$(ip -o -4 addr show | awk '/192\.168\./ {print $2; exit}')
IDX=$(ip -o -4 addr show | awk '/192\.168\./ {split($4, a, "."); print a[3]; exit}')
if [ -z "$IFACE" ] || [ -z "$IDX" ]; then
    echo "ERROR: Could not find 192.168.<idx>.2 experiment interface."
    exit 1
fi

if ! ip -o -4 addr show dev "$IFACE" | grep -q "10\.10\.1\.${IDX}/"; then
    sudo ip addr add "10.10.1.${IDX}/24" dev "$IFACE" || exit 1
    echo "Added 10.10.1.${IDX}/24 to ${IFACE}."
else
    echo "10.10.1.${IDX}/24 already configured on ${IFACE}."
fi

k=0
while [ "$k" -lt "${NUM_WORKERS:-4}" ]; do
    hip="10.10.1.$((k + 1))"
    hname="ocs-node${k}"
    if ! grep -q "[[:space:]]${hname}\$" /etc/hosts; then
        echo "${hip} ${hname}" | sudo tee -a /etc/hosts >/dev/null
    fi
    k=$((k + 1))
done
if ! grep -q "optical-switch-ocs" /etc/hosts; then
    echo "10.10.1.254 optical-switch-ocs" | sudo tee -a /etc/hosts >/dev/null
fi

NEED_PIP=0
if [ "${FORCE_PIP:-0}" -eq 1 ]; then
    NEED_PIP=1
elif ! python3 -c "import torch, transformers, accelerate, safetensors, requests; from transformers import AutoModelForCausalLM; assert torch.cuda.is_available() and transformers.is_torch_available(); _ = AutoModelForCausalLM" >/dev/null 2>&1; then
    NEED_PIP=1
fi

if [ "$NEED_PIP" -eq 1 ]; then
    echo "Installing PyTorch 2.5.1 (cu121 for Pascal sm_60) and inference libraries..."
    python3 -m pip install --upgrade pip || exit 1
    python3 -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu121 || exit 1
    python3 -m pip install "transformers==4.48.3" "accelerate==1.3.0" "safetensors>=0.4.3,<0.6" "numpy<2" requests || exit 1
else
    echo "PyTorch + inference libraries already installed and CUDA is available."
fi

python3 -c "import torch, transformers; from transformers import AutoModelForCausalLM; assert torch.cuda.is_available() and transformers.is_torch_available(); _ = AutoModelForCausalLM; x = torch.randn(1024, 1024, device='cuda'); val = (x @ x).mean().item(); print('CUDA OK:', torch.cuda.get_device_name(0), '| Cap:', torch.cuda.get_device_capability(0), '| torch:', torch.__version__, '| transformers:', transformers.__version__, '| matmul:', round(val, 4))" || exit 1
REMOTE_EOF
    ) >"${LOG_DIR}/node${i}_python.log" 2>&1 &
    PIDS[$i]=$!
    echo "  -> Started Python/IP setup for node${i} (PID ${PIDS[$i]}, log: ${LOG_DIR}/node${i}_python.log)"
    i=$((i + 1))
done

PYTHON_FAILED=0
i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    if wait "${PIDS[$i]}"; then
        CUDA_LINE=$(grep "CUDA OK:" "${LOG_DIR}/node${i}_python.log" | tail -n 1)
        echo "  [OK]   node${i}: ${CUDA_LINE}"
    else
        echo "  [FAIL] node${i} Phase 3 failed. See ${LOG_DIR}/node${i}_python.log" >&2
        PYTHON_FAILED=1
    fi
    i=$((i + 1))
done

if [ "$PYTHON_FAILED" -ne 0 ]; then
    exit 1
fi

echo ""
echo "=============================================================================="
echo " Setup Complete! All ${TOTAL_NODES} nodes (optical-switch + node0..node${LAST_WORKER}) are ready."
echo " Next step: run verify_cluster.sh to verify optical circuit switching & GPUs."
echo "=============================================================================="
