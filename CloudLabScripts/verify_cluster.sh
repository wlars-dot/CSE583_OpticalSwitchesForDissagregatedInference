#!/usr/bin/env bash
# ==============================================================================
# CloudLab 5-Node GPU + Optical Circuit Switch (OCS) Verification Script
#
# Compatibility: Bash 3.2+ (macOS default bash & Linux).
#
# Usage (run from the repository root on your local laptop):
#   Option A — Positional SSH targets in exact <username>@<hostname> format:
#     bash CloudLabScripts/verify_cluster.sh \
#       <switch_user@host> <node0_user@host> <node1_user@host> <node2_user@host> <node3_user@host>
#
#   Option B — Load hosts from an env file (see CloudLabScripts/cluster_hosts.env.example):
#     bash CloudLabScripts/verify_cluster.sh --env CloudLabScripts/cluster_hosts.env
#
# Optional flags:
#   --reconfig-ms <float>   Mirror switching delay in ms during circuit test (default: 20.0)
#   --final-state <A|B|C>   Optical state left active when script exits (default: B)
#   -h, --help              Show this help message
# ==============================================================================

set -u

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15)

RECONFIG_MS="20.0"
FINAL_STATE="B"
ENV_FILE=""
POSITIONAL=()

SWITCH_HOST="${SWITCH_HOST:-}"
NODE0_HOST="${NODE0_HOST:-}"
NODE1_HOST="${NODE1_HOST:-}"
NODE2_HOST="${NODE2_HOST:-}"
NODE3_HOST="${NODE3_HOST:-}"

PASS_COUNT=0
FAIL_COUNT=0

print_usage() {
    cat <<'EOF'
Usage (run from the repository root):
  bash CloudLabScripts/verify_cluster.sh [options] <switch_user@host> <node0_user@host> <node1_user@host> <node2_user@host> <node3_user@host>
  bash CloudLabScripts/verify_cluster.sh [options] --env CloudLabScripts/cluster_hosts.env

Required SSH target format:
  Every host must be provided as <username>@<hostname>, found in the
  "SSH command" column of your CloudLab experiment's "List View" tab.

Options:
  --env <file>            Source SWITCH_HOST and NODE0_HOST..NODE3_HOST from <file>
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
    if ssh "${SSH_OPTS[@]}" "$SWITCH_HOST" \
        "python3 ~/optical_controller.py --state ${state} --reconfig-ms ${RECONFIG_MS}" </dev/null >/dev/null 2>&1; then
        record_pass "optical-switch switched to State ${state} (reconfig=${RECONFIG_MS}ms)"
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

WORKER_HOSTS=("$NODE0_HOST" "$NODE1_HOST" "$NODE2_HOST" "$NODE3_HOST")

# ==============================================================================
# SECTION 1: optical-switch Health
# ==============================================================================
echo "=============================================================================="
echo " SECTION 1: optical-switch Health (${SWITCH_HOST})"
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
        if [ "$PORT_COUNT" = "4" ]; then
            record_pass "OVS bridge br-ocs exists with 4 optical ports"
        else
            record_fail "OVS bridge br-ocs has ${PORT_COUNT:-0} ports (expected 4)"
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
# SECTION 2: Worker Nodes (node0..node3) Network, GPU & PyTorch
# ==============================================================================
echo "=============================================================================="
echo " SECTION 2: Worker Nodes (node0..node3) Network, GPU & PyTorch"
echo "=============================================================================="

for i in 0 1 2 3; do
    host="${WORKER_HOSTS[$i]}"
    expected_ip="10.10.1.$((i + 1))"

    if ! ssh "${SSH_OPTS[@]}" "$host" "true" </dev/null 2>/dev/null; then
        record_fail "node${i} (${host}) unreachable over SSH"
        continue
    fi

    VLAN_LINE=$(ssh "${SSH_OPTS[@]}" "$host" \
        "ip -4 -br addr show | grep '${expected_ip}/24'" </dev/null 2>/dev/null || true)
    if [ -n "$VLAN_LINE" ] && printf '%s\n' "$VLAN_LINE" | grep -q "UP" && printf '%s\n' "$VLAN_LINE" | grep -q "vlan"; then
        record_pass "node${i} optical IP ${expected_ip}/24 UP (${VLAN_LINE})"
    else
        record_fail "node${i} missing UP VLAN interface with ${expected_ip}/24"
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
done
echo ""

# ==============================================================================
# SECTION 3: Live Optical Circuit Switching (State A, State B, State C)
# ==============================================================================
echo "=============================================================================="
echo " SECTION 3: Live Optical Circuit Switching Tests (reconfig=${RECONFIG_MS}ms)"
echo "=============================================================================="

echo "--- Testing State A (node0<->node1, node2<->node3) ---"
if set_switch_state "A"; then
    assert_ping_pass "$NODE0_HOST" "node0" "10.10.1.2" "node1"
    assert_ping_blocked "$NODE0_HOST" "node0" "10.10.1.3" "node2"
    assert_ping_pass "$NODE2_HOST" "node2" "10.10.1.4" "node3"
fi

echo "--- Testing State B (node0<->node2, node1<->node3) ---"
if set_switch_state "B"; then
    assert_ping_pass "$NODE0_HOST" "node0" "10.10.1.3" "node2"
    assert_ping_blocked "$NODE0_HOST" "node0" "10.10.1.2" "node1"
    assert_ping_pass "$NODE1_HOST" "node1" "10.10.1.4" "node3"
fi

echo "--- Testing State C (node0<->node3, node1<->node2) ---"
if set_switch_state "C"; then
    assert_ping_pass "$NODE0_HOST" "node0" "10.10.1.4" "node3"
    assert_ping_blocked "$NODE0_HOST" "node0" "10.10.1.3" "node2"
    assert_ping_pass "$NODE1_HOST" "node1" "10.10.1.3" "node2"
fi

if [ "$FINAL_STATE" != "C" ]; then
    echo "--- Setting final switch state to ${FINAL_STATE} ---"
    set_switch_state "$FINAL_STATE"
fi

echo ""
echo "=============================================================================="
echo " VERIFICATION SUMMARY: ${PASS_COUNT} passed, ${FAIL_COUNT} failed"
echo "=============================================================================="

if [ "$FAIL_COUNT" -ne 0 ]; then
    exit 1
fi
exit 0
