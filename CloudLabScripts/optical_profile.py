"""
CloudLab Profile: 4-Node GPU/CPU Cluster + Emulated Layer-1 Optical Circuit Switch (OCS)

Topology:
  4 Worker Nodes (node0, node1, node2, node3) connected via 4 dedicated
  point-to-point links to a central 5th node (optical-switch).

How to use in CloudLab:
  1. Go to Experiments -> Create Experiment Profile
  2. Click "Edit Source" (or upload this file) and paste the contents.
  3. Save and click "Instantiate".

NOTE: CloudLab's geni-lib sandbox runs an older Python interpreter, so this
file intentionally avoids f-strings and other Python 3.6+ only syntax.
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

# /etc/hosts entries added on every worker
HOSTS_LINES = (
    "10.10.1.1 ocs-node0\\n"
    "10.10.1.2 ocs-node1\\n"
    "10.10.1.3 ocs-node2\\n"
    "10.10.1.4 ocs-node3\\n"
    "10.10.1.254 optical-switch-ocs\\n"
)

# 2. Create 4 Worker / GPU Nodes (node0 .. node3), each with a dedicated
#    point-to-point physical link to its own port on optical-switch.
NUM_NODES = 4

for i in range(NUM_NODES):
    subnet = i + 1
    worker = request.RawPC("node%d" % i)
    if params.worker_hw_type:
        worker.hardware_type = params.worker_hw_type
    worker.disk_image = params.os_image

    # Worker side of the "fiber": 192.168.<i+1>.2/24
    w_iface = worker.addInterface("node%d-if0" % i)
    w_iface.addAddress(rspec.IPv4Address("192.168.%d.2" % subnet, "255.255.255.0"))

    # Switch side of the "fiber": 192.168.<i+1>.1/24
    sw_iface = ocs_node.addInterface("sw-port%d" % i)
    sw_iface.addAddress(rspec.IPv4Address("192.168.%d.1" % subnet, "255.255.255.0"))

    # Point-to-point link between worker i and switch port i
    # Enable VLAN tagging & link multiplexing so all 4 links can share a single
    # physical experiment NIC port (e.g., on m510 nodes which only have 1 port).
    link = request.Link("fiber%d" % i)
    link.link_multiplexing = True
    link.vlan_tagging = True
    link.best_effort = True
    link.addInterface(w_iface)
    link.addInterface(sw_iface)

    # Startup command: add a flat optical-circuit IP 10.10.1.<i+1>/24 on the
    # same interface, so all workers share one subnet through the OCS emulator.
    worker_setup_cmd = (
        "sudo bash -c '"
        "IFACE=$(ip -o -4 addr show | grep \"192.168.%d.2/\" | awk \"{print \\$2}\"); "
        "if [ -n \"$IFACE\" ]; then ip addr add 10.10.1.%d/24 dev $IFACE || true; fi; "
        "grep -q ocs-node0 /etc/hosts || printf \"%s\" >> /etc/hosts'"
    ) % (subnet, subnet, HOSTS_LINES)
    worker.addService(rspec.Execute(shell="sh", command=worker_setup_cmd))

portal.context.printRequestRSpec()
