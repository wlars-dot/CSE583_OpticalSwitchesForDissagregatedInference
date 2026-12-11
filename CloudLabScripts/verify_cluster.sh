#!/usr/bin/env bash
# ==============================================================================
# CloudLab N-Node GPU + Optical Circuit Switch (OCS) Verification Script
#
# Supports 4 workers (5-node 2P+2D), 8 workers (9-node 4P+4D / 2P+4D / 4P+2D),
# or any even N-worker star topology (`NODE0_HOST..NODE{N-1}_HOST`).
#
# Compatibility: Bash 3.2+ (macOS default bash & Linux).
#
# Usage (run from the repository root on your local laptop):
#   bash CloudLabScripts/verify_cluster.sh --env CloudLabScripts/cluster_hosts.env
#   bash CloudLabScripts/verify_cluster.sh <switch_user@host> <node0_user@host> ... <node{N-1}_user@host>
# ==============================================================================

set -u

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15)

RECONFIG_MS="20.0"
FINAL_STATE="B"
ENV_FILE=""
POSITIONAL=()

SWITCH_HOST="${SWITCH_HOST:-}"

PASS_COUNT=0
FAIL_COUNT=0

print_usage() {
    cat <<'EOF'
Usage (run from the repository root):
  bash CloudLabScripts/verify_cluster.sh [options] --env CloudLabScripts/cluster_hosts.env
  bash CloudLabScripts/verify_cluster.sh [options] <switch_user@host> <node0_user@host> ... <node{N-1}_user@host>

Options:
  --env <file>            Source SWITCH_HOST and NODE0_HOST..NODE{N-1}_HOST from <file>
  --reconfig-ms <float>   Reconfiguration delay in ms for State A/B/C tests (default: 20.0)
  --final-state <A|B|C>   Optical state left active after verification (default: B)
  -h, --help              Show this help message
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

record_pass() {
    echo "[PASS] $1"
    PASS_COUNT=$((PASS_COUNT + 1))
}

record_fail() {
    echo "[FAIL] $1"
    FAIL_COUNT=$((FAIL_COUNT + 1))
}

set_switch_state() {
    local state="$1"
    local nports="$2"
    if ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" \
        "python3 ~/optical_controller.py --state ${state} --num-ports ${nports} --reconfig-ms ${RECONFIG_MS}" </dev/null >/dev/null 2>&1; then
        record_pass "optical-switch switched to State ${state} (${nports} ports, reconfig=${RECONFIG_MS}ms)"
        return 0
    else
        record_fail "optical-switch failed switching to State ${state}"
        return 1
    fi
}

assert_ping_pass() {
    local src_ssh="$1"
    local src_label="$2"
    local dst_ip="$3"
    local dst_label="$4"
    if ssh "${SSH_OPTS[@]}" "$src_ssh" "ping -c 2 -W 1 ${dst_ip} >/dev/null 2>&1" </dev/null; then
        record_pass "${src_label} -> ${dst_label} (${dst_ip}) reachable"
    else
        record_fail "${src_label} -> ${dst_label} (${dst_ip}) expected reachable, but ping failed"
    fi
}

assert_ping_blocked() {
    local src_ssh="$1"
    local src_label="$2"
    local dst_ip="$3"
    local dst_label="$4"
    if ssh "${SSH_OPTS[@]}" "$src_ssh" "ping -c 2 -W 1 ${dst_ip} >/dev/null 2>&1" </dev/null; then
        record_fail "${src_label} -> ${dst_label} (${dst_ip}) expected BLOCKED, but ping succeeded"
    else
        record_pass "${src_label} -> ${dst_label} (${dst_ip}) isolated/blocked as expected"
    fi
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
        --reconfig-ms)
            if [ $# -lt 2 ]; then
                echo "ERROR: --reconfig-ms requires a value." >&2
                exit 1
            fi
            RECONFIG_MS="$2"
            shift 2
            ;;
        --final-state)
            if [ $# -lt 2 ]; then
                echo "ERROR: --final-state requires A, B, or C." >&2
                exit 1
            fi
            FINAL_STATE="$2"
            shift 2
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

if ! printf '%s\n' "$RECONFIG_MS" | grep -Eq '^[0-9]+(\.[0-9]+)?$'; then
    echo "ERROR: --reconfig-ms must be a non-negative number (got '${RECONFIG_MS}')." >&2
    exit 1
fi

case "$FINAL_STATE" in
    A|B|C) ;;
    *)
        echo "ERROR: --final-state must be A, B, or C (got '${FINAL_STATE}')." >&2
        exit 1
        ;;
esac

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
    if [ "${#POSITIONAL[@]}" -lt 5 ]; then
        echo "ERROR: Expected <switch> plus at least 4 worker <username>@<hostname> arguments (got ${#POSITIONAL[@]})." >&2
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
if [ "$NUM_WORKERS" -lt 4 ]; then
    echo "ERROR: verify_cluster.sh requires at least 4 worker hosts (got ${NUM_WORKERS})." >&2
    exit 1
fi

VALIDATION_FAILED=0
validate_target "optical-switch" "$SWITCH_HOST" || VALIDATION_FAILED=1
i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    validate_target "node${i}" "${WORKER_HOSTS[$i]}" || VALIDATION_FAILED=1
    i=$((i + 1))
done
if [ "$VALIDATION_FAILED" -ne 0 ]; then
    echo "" >&2
    print_usage >&2
    exit 1
fi

LAST_WORKER=$((NUM_WORKERS - 1))
HALF=$((NUM_WORKERS / 2))

# ==============================================================================
# SECTION 1: optical-switch Health
# ==============================================================================
echo "=============================================================================="
echo " SECTION 1: optical-switch Health (${SWITCH_HOST}, expecting ${NUM_WORKERS} ports)"
echo "=============================================================================="

if ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "true" </dev/null 2>/dev/null; then
    record_pass "optical-switch SSH reachable"

    SWITCH_LINES=$(ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" \
        "if [ -f ~/optical_controller.py ]; then wc -l < ~/optical_controller.py; else echo 0; fi" </dev/null 2>/dev/null | tr -d '[:space:]')
    if [ -n "$SWITCH_LINES" ] && [ "$SWITCH_LINES" -ge 200 ]; then
        record_pass "optical_controller.py present (${SWITCH_LINES} lines)"
    else
        record_fail "optical_controller.py missing or truncated (${SWITCH_LINES:-0} lines)"
    fi

    if ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "sudo ovs-vsctl br-exists br-ocs" </dev/null 2>/dev/null; then
        PORT_COUNT=$(ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "sudo ovs-vsctl list-ports br-ocs | wc -l" </dev/null 2>/dev/null | tr -d '[:space:]')
        if [ "$PORT_COUNT" = "${NUM_WORKERS}" ]; then
            record_pass "OVS bridge br-ocs exists with ${NUM_WORKERS} optical ports"
        else
            record_fail "OVS bridge br-ocs has ${PORT_COUNT:-0} ports (expected ${NUM_WORKERS})"
        fi
    else
        record_fail "OVS bridge br-ocs does not exist"
    fi

    if ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" "ip -o -4 addr show dev br-ocs | grep -q '10\.10\.1\.254/24'" </dev/null 2>/dev/null; then
        record_pass "optical-switch bridge br-ocs has IP 10.10.1.254/24"
    else
        record_fail "optical-switch bridge br-ocs missing 10.10.1.254/24"
    fi
else
    record_fail "optical-switch (${SWITCH_HOST}) unreachable over SSH"
fi
echo ""

# ==============================================================================
# SECTION 2: Worker Nodes (node0..node{N-1}) Network, GPU & PyTorch
# ==============================================================================
echo "=============================================================================="
echo " SECTION 2: Worker Nodes (node0..node${LAST_WORKER}) Network, GPU & PyTorch"
echo "=============================================================================="

i=0
while [ "$i" -lt "$NUM_WORKERS" ]; do
    host="${WORKER_HOSTS[$i]}"
    expected_ip="10.10.1.$((i + 1))"

    if ! ssh "${SSH_OPTS[@]}" "$host" "true" </dev/null 2>/dev/null; then
        record_fail "node${i} (${host}) unreachable over SSH"
        i=$((i + 1))
        continue
    fi

    VLAN_LINE=$(ssh "${SSH_OPTS[@]}" "$host" \
        "ip -4 -br addr show | grep '${expected_ip}/24'" </dev/null 2>/dev/null || true)
    if [ -n "$VLAN_LINE" ] && printf '%s\n' "$VLAN_LINE" | grep -q "UP"; then
        record_pass "node${i} optical IP ${expected_ip}/24 UP (${VLAN_LINE})"
    else
        record_fail "node${i} missing UP interface with ${expected_ip}/24"
    fi

    SMI_OUT=$(ssh "${SSH_OPTS[@]}" "$host" \
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" </dev/null 2>/dev/null || true)
    if [ -n "$SMI_OUT" ]; then
        record_pass "node${i} nvidia-smi: ${SMI_OUT}"
    else
        record_fail "node${i} nvidia-smi failed"
    fi

    TORCH_OUT=$(ssh "${SSH_OPTS[@]}" "$host" \
        "python3 -c 'import torch, transformers; from transformers import AutoModelForCausalLM; assert torch.cuda.is_available() and transformers.is_torch_available(); _ = AutoModelForCausalLM; x = torch.randn(512, 512, device=\"cuda\"); _ = (x @ x).mean().item(); print(torch.cuda.get_device_name(0), \"Cap:\", torch.cuda.get_device_capability(0), \"torch:\", torch.__version__, \"transformers:\", transformers.__version__)'" </dev/null 2>/dev/null || true)
    if [ -n "$TORCH_OUT" ]; then
        record_pass "node${i} PyTorch CUDA + matmul + transformers: ${TORCH_OUT}"
    else
        record_fail "node${i} PyTorch CUDA matmul or transformers import failed"
    fi
    i=$((i + 1))
done
echo ""

# ==============================================================================
# SECTION 3: Live Optical Circuit Switching (State A, State B, State C)
# ==============================================================================
echo "=============================================================================="
echo " SECTION 3: Live Optical Circuit Switching Tests (reconfig=${RECONFIG_MS}ms)"
echo "=============================================================================="

echo "--- Testing State A (adjacent pairs: node0<->node1, node2<->node3, ...) ---"
if set_switch_state "A" "$NUM_WORKERS"; then
    assert_ping_pass "${WORKER_HOSTS[0]}" "node0" "10.10.1.2" "node1"
    assert_ping_blocked "${WORKER_HOSTS[0]}" "node0" "10.10.1.3" "node2"
    assert_ping_pass "${WORKER_HOSTS[2]}" "node2" "10.10.1.4" "node3"
    if [ "$NUM_WORKERS" -ge 8 ]; then
        assert_ping_pass "${WORKER_HOSTS[4]}" "node4" "10.10.1.6" "node5"
        assert_ping_pass "${WORKER_HOSTS[6]}" "node6" "10.10.1.8" "node7"
    fi
fi

B_PEER0="$HALF"
B_PEER0_IP="10.10.1.$((B_PEER0 + 1))"
B_PEER1="$((HALF + 1))"
B_PEER1_IP="10.10.1.$((B_PEER1 + 1))"
echo "--- Testing State B (parallel P<->D: node0<->node${B_PEER0}, node1<->node${B_PEER1}, ...) ---"
if set_switch_state "B" "$NUM_WORKERS"; then
    assert_ping_pass "${WORKER_HOSTS[0]}" "node0" "$B_PEER0_IP" "node${B_PEER0}"
    assert_ping_blocked "${WORKER_HOSTS[0]}" "node0" "10.10.1.2" "node1"
    assert_ping_pass "${WORKER_HOSTS[1]}" "node1" "$B_PEER1_IP" "node${B_PEER1}"
    if [ "$NUM_WORKERS" -ge 8 ]; then
        assert_ping_pass "${WORKER_HOSTS[2]}" "node2" "10.10.1.7" "node6"
        assert_ping_pass "${WORKER_HOSTS[3]}" "node3" "10.10.1.8" "node7"
        assert_ping_blocked "${WORKER_HOSTS[2]}" "node2" "10.10.1.8" "node7"
    fi
fi

C_PEER0="$((HALF + 1))"
C_PEER0_IP="10.10.1.$((C_PEER0 + 1))"
C_PEER_LAST="$HALF"
C_PEER_LAST_IP="10.10.1.$((C_PEER_LAST + 1))"
LAST_PREFILL="$((HALF - 1))"
echo "--- Testing State C (shifted P<->D: node0<->node${C_PEER0}, ..., node${LAST_PREFILL}<->node${C_PEER_LAST}) ---"
if set_switch_state "C" "$NUM_WORKERS"; then
    assert_ping_pass "${WORKER_HOSTS[0]}" "node0" "$C_PEER0_IP" "node${C_PEER0}"
    assert_ping_blocked "${WORKER_HOSTS[0]}" "node0" "$B_PEER0_IP" "node${B_PEER0}"
    assert_ping_pass "${WORKER_HOSTS[$LAST_PREFILL]}" "node${LAST_PREFILL}" "$C_PEER_LAST_IP" "node${C_PEER_LAST}"
fi

if [ "$FINAL_STATE" != "C" ]; then
    echo "--- Setting final switch state to ${FINAL_STATE} ---"
    set_switch_state "$FINAL_STATE" "$NUM_WORKERS"
fi

echo ""
echo "=============================================================================="
echo " VERIFICATION SUMMARY: ${PASS_COUNT} passed, ${FAIL_COUNT} failed"
echo "=============================================================================="

if [ "$FAIL_COUNT" -ne 0 ]; then
    exit 1
fi
exit 0
