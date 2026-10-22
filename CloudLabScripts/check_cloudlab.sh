#!/usr/bin/env bash
# ==============================================================================
# CloudLab 4-Node Switch & IP Discovery Test Script
#
# Usage:
#   Option A (Run from your local laptop):
#     bash check_cloudlab.sh <username>@<node0-hostname>
#     Example: bash check_cloudlab.sh jdoe@ms1035.utah.cloudlab.us
#
#   Option B (Run directly inside node0 on CloudLab):
#     bash check_cloudlab.sh
# ==============================================================================

set -u

# If an SSH target (e.g., user@host) is passed as the first argument,
# execute this script remotely on node0 via SSH and save the report locally.
if [[ $# -ge 1 ]]; then
    SSH_TARGET="$1"
    REPORT_FILE="cloudlab_ip_report.txt"
    echo "Connecting to CloudLab ($SSH_TARGET) and running cluster checks..."
    echo ""
    ssh -o StrictHostKeyChecking=accept-new "$SSH_TARGET" "bash -s" < "$0" | tee "$REPORT_FILE"
    echo ""
    echo "Report saved locally to: $(pwd)/$REPORT_FILE"
    exit 0
fi

echo "=============================================================================="
echo " 1. DISCOVERING NODES & SWITCH LAN IPs (from /etc/hosts)"
echo "=============================================================================="

# Match private experiment LAN entries (10.x.x.x or 192.168.x.x) in /etc/hosts
LAN_ENTRIES=$(grep -E '^(10\.|192\.168\.)' /etc/hosts | sort -V || true)

if [[ -z "$LAN_ENTRIES" ]]; then
    echo "No private LAN entries found in /etc/hosts. Checking local interfaces..."
    ip -4 addr show
    exit 1
fi

echo "$LAN_ENTRIES"
echo ""

# Extract unique LAN IP addresses and primary node names
mapfile -t NODE_IPS < <(echo "$LAN_ENTRIES" | awk '{print $1}')
mapfile -t NODE_NAMES < <(echo "$LAN_ENTRIES" | awk '{print $2}')

echo "=============================================================================="
echo " 2. NODE-TO-NODE SWITCH CONNECTIVITY TEST (ICMP PING OVER LAN)"
echo "=============================================================================="
LOCAL_HOST=$(hostname -s)

for i in "${!NODE_IPS[@]}"; do
    ip="${NODE_IPS[$i]}"
    name="${NODE_NAMES[$i]}"
    PING_OUT=$(ping -c 3 -W 2 "$ip" 2>&1 || true)
    if echo "$PING_OUT" | grep -q " 0% packet loss"; then
        AVG_RTT=$(echo "$PING_OUT" | awk -F'/' 'END {print $5}')
        echo "[PASS] $LOCAL_HOST -> $name ($ip) reachable via switch (avg RTT: ${AVG_RTT} ms)"
    else
        echo "[FAIL] $LOCAL_HOST -> $name ($ip) unreachable!"
    fi
done
echo ""

echo "=============================================================================="
echo " 3. LAYER-2 SWITCH FORWARDING TABLE (ARP / MAC NEIGHBORS ON LAN)"
echo "=============================================================================="
echo "Switch Port Neighbor IP   Interface   MAC Address (Hardware)   State"
echo "------------------------------------------------------------------------------"
ip -4 neigh show | grep -E '^(10\.|192\.168\.)' | awk '{printf "%-25s %-11s %-24s %s\n", $1, $3, $5, $6}'
echo ""

echo "=============================================================================="
echo " 4. DETAILED NODE INVENTORY (PUBLIC IP, SWITCH IP, CPU / GPU)"
echo "=============================================================================="
printf "%-12s %-16s %-18s %s\n" "Node" "Switch LAN IP" "Public Control IP" "GPU / CPU Hardware"
echo "------------------------------------------------------------------------------"

for i in "${!NODE_IPS[@]}"; do
    lan_ip="${NODE_IPS[$i]}"
    name="${NODE_NAMES[$i]}"

    # Query each node over SSH (or locally if it's the current node)
    NODE_INFO=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=5 "$lan_ip" '
        PUB_IP=$(ip -4 route get 8.8.8.8 2>/dev/null | awk "{for(i=1;i<=NF;i++) if(\$i==\"src\") print \$(i+1)}")
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
            HW=$(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd "," -)
        else
            HW="CPU-only ($(lscpu | awk -F: "/Model name/ {gsub(/^[ \t]+/, \"\", \$2); print \$2; exit}"))"
        fi
        echo "${PUB_IP:-N/A}|${HW}"
    ' 2>/dev/null || echo "SSH-Not-Ready|Check node manually")

    PUB_IP="${NODE_INFO%%|*}"
    HW_DESC="${NODE_INFO#*|}"
    printf "%-12s %-16s %-18s %s\n" "$name" "$lan_ip" "$PUB_IP" "$HW_DESC"
done
echo "=============================================================================="
