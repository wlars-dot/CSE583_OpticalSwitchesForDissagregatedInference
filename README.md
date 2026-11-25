# CSE583_OpticalSwitchesForDissagregatedInference

## Simulator

The modified LLMServingSim used for the prefill/decode disaggregation
experiments lives in [mhtang613/OCSDisaggregatedPD](https://github.com/mhtang613/OCSDisaggregatedPD)
and is included here as the `LLMServingSim/` submodule. Clone with
`git clone --recursive` to fetch it (it in turn carries ASTRA-Sim as a submodule).

## CloudLab Hardware Testbed & 2P+2D Disaggregated Inference

The real-hardware CloudLab profile, emulated Layer-1 Optical Circuit Switch
(`optical_controller.py`), cluster setup/verification scripts, and the
2-Prefill + 2-Decode (`node0, node1` prefill; `node2, node3` decode) LLM
inference benchmark (`ocs_naive` vs. `ocs_smart` vs. `eps`) live under
[CloudLabScripts/](./CloudLabScripts/README.md).
