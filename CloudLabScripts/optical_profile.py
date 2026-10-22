"""
CloudLab Profile: 4-Node GPU/CPU Cluster + Emulated Layer-1 Optical Circuit Switch (OCS)

Topology:
  4 Worker Nodes (node0, node1, node2, node3) connected via 4 dedicated
  point-to-point links to a central 5th node (optical-switch).

How to use in CloudLab:
  1. Go to Experiments -> Create Experiment Profile
  2. Click "Edit Source" (or upload this file) and paste the contents.
  3. Save and click "Instantiate".
"""

import geni.portal as portal
import geni.rspec.pg as rspec

request = portal.context.makeRequestRSpec()

# Profile Parameters
portal.context.defineParameter(
    "worker_hw_type",
    "Worker / GPU Node Hardware Type (e.g., m510, xl170, c240g5, r7525)",
    portal.ParameterType.STRING,
    "m510"
)
portal.context.defineParameter(
    "switch_hw_type",
    "Optical Switch Emulator Node Hardware Type",
    portal.ParameterType.STRING,
    "m510"
)
portal.context.defineParameter(
    "os_image",
    "OS Disk Image URN",
    portal.ParameterType.STRING,
    "urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD"
)

params = portal.context.bindParameters()

# 1. Create the Central Optical Switch Emulator Node (5th Node)
ocs_node = request.RawPC("optical-switch")
if params.switch_hw_type:
    ocs_node.hardware_type = params.switch_hw_type
ocs_node.disk_image = params.os_image

# 2. Create 4 Worker / GPU Nodes (node0 .. node3), each with a dedicated
#    point-to-point physical link to its own port on optical-switch.
NUM_NODES = 4

for i in range(NUM_NODES):
    worker = request.RawPC(f"node{i}")
    if params.worker_hw_type:
        worker.hardware_type = params.worker_hw_type
    worker.disk_image = params.os_image

    # Worker interface (assigned 10.10.1.{i+1}/24 via startup script so all
    # workers share a flat optical circuit subnet without RSpec subnet warnings)
    w_iface = worker.addInterface(f"node{i}-if0")
    w_iface.addAddress(rspec.IPv4Address(f"192.168.{i+1}.2", "255.255.255.0"))

    # Corresponding port on the optical-switch node
    sw_iface = ocs_node.addInterface(f"sw-port{i}")
    sw_iface.addAddress(rspec.IPv4Address(f"192.168.{i+1}.1", "255.255.255.0"))

    # Point-to-point fiber link between worker i and switch port i
    link = request.Link(f"fiber{i}")
    link.addInterface(w_iface)
    link.addInterface(sw_iface)

    # Startup command on worker to add flat optical subnet IP (10.10.1.{i+1}/24)
    worker_setup_cmd = (
        f"sudo bash -c '"
        f"IFACE=$(ip -o -4 addr show | awk \"/192\\.168\\.{i+1}\\.2/ {{print \\$2}}\"); "
        f"if [ -n \"$IFACE\" ]; then "
        f"  ip addr add 10.10.1.{i+1}/24 dev $IFACE || true; "
        f"fi; "
        f"grep -q \"10.10.1.1\" /etc/hosts || cat <<EOF >> /etc/hosts\n"
        f"10.10.1.1 ocs-node0\n"
        f"10.10.1.2 ocs-node1\n"
        f"10.10.1.3 ocs-node2\n"
        f"10.10.1.4 ocs-node3\n"
        f"10.10.1.254 optical-switch\n"
        f"EOF'"
    )
    worker.addService(rspec.Execute(shell="sh", command=worker_setup_cmd))

portal.context.printRequestRSpec()
