"""
CloudLab Profile: N-Node GPU/CPU Cluster + Emulated Layer-1 Optical Circuit Switch (OCS)

Topology:
  N Worker Nodes (node0 .. node{N-1}, default 4 for 2P+2D, or 8 for 4P+4D / 2P+4D / 4P+2D)
  connected via N dedicated point-to-point links to a central node (optical-switch).

How to use in CloudLab:
  1. Go to Experiments -> Create Experiment Profile (or Edit Source on existing profile)
  2. Paste the contents of this file.
  3. Save and click "Instantiate", then choose `num_workers` (e.g., 4 or 8),
     `worker_hw_type` (e.g., c240g5), and `switch_hw_type` (e.g., c220g5).

NOTE: CloudLab's geni-lib sandbox runs an older Python interpreter, so this
file intentionally avoids f-strings and other Python 3.6+ only syntax.
"""

import geni.portal as portal
import geni.rspec.pg as rspec

request = portal.context.makeRequestRSpec()

# Profile Parameters
portal.context.defineParameter(
    "num_workers",
    "Number of Worker / GPU Nodes (4 for 2P+2D, 6 for 2P+4D/4P+2D, 8 for 4P+4D)",
    portal.ParameterType.INTEGER,
    4
)
portal.context.defineParameter(
    "worker_hw_type",
    "Worker / GPU Node Hardware Type (e.g., c240g5, m510, xl170, d7525)",
    portal.ParameterType.STRING,
    "c240g5"
)
portal.context.defineParameter(
    "switch_hw_type",
    "Optical Switch Emulator Node Hardware Type (e.g., c220g5, m510)",
    portal.ParameterType.STRING,
    "c220g5"
)
portal.context.defineParameter(
    "os_image",
    "OS Disk Image URN",
    portal.ParameterType.STRING,
    "urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD"
)

params = portal.context.bindParameters()

if params.num_workers < 2 or params.num_workers > 32:
    portal.context.reportError(
        portal.ParameterError("num_workers must be between 2 and 32", ["num_workers"])
    )

# 1. Create the Central Optical Switch Emulator Node
ocs_node = request.RawPC("optical-switch")
if params.switch_hw_type:
    ocs_node.hardware_type = params.switch_hw_type
ocs_node.disk_image = params.os_image

NUM_NODES = int(params.num_workers)

# 2. Create NUM_NODES Worker / GPU Nodes (node0 .. node{NUM_NODES-1}), each with
#    a dedicated point-to-point link to its own port on optical-switch.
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

    # Point-to-point link between worker i and switch port i.
    # Enable VLAN tagging & link multiplexing so all N links can share a single
    # physical experiment NIC port on optical-switch.
    link = request.Link("fiber%d" % i)
    link.link_multiplexing = True
    link.vlan_tagging = True
    link.best_effort = True
    link.addInterface(w_iface)
    link.addInterface(sw_iface)

    # Startup command: add a flat optical-circuit IP 10.10.1.<i+1>/24 on the
    # same interface, so all workers share one subnet through the OCS emulator.
    worker_setup_cmd = (
        "sudo ip addr add 10.10.1.%d/24 dev "
        "$(ip -o -4 addr show | awk '/192\\.168\\.%d\\.2/ {print $2}') || true"
    ) % (subnet, subnet)
    worker.addService(rspec.Execute(shell="sh", command=worker_setup_cmd))

portal.context.printRequestRSpec()
