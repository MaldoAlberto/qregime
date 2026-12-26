# External validation comparisons

The two scripts in this folder are NOT part of the core of the project and are
NOT dependencies of `qasm_tool.py` (checked through the actual imports, see the
"Dependencies and vendor independence" section of the paper and of the main
README). They exist only to answer one question with executed code: **does our
own vendor-independent pipeline agree with what external vendor tools report?**

| Script | Vendor compared | Question it answers | Result |
|---|---|---|---|
| `pipeline_v2_azure_qre_comparative.py` | Microsoft (Azure Quantum Resource Estimator, `qdk.estimator`) | Does our own FTQC estimator (`open_resource_estimator.py`) agree in order of magnitude with Azure's? | Yes, cross-checked in `cross_validate_three_way.py`; it was also found that Azure's model breaks (gives inverted results) when one tries to model qubit reuse -- which is why our own estimator exists alongside it |
| `cudaq_reuse_comparative.py` | NVIDIA (CUDA-Q Logical) | Does CUDA-Q automatically reuse logical qubits in time? | No, checked directly: `logical_qubits_peak` reports 6 instead of 3 on a two-phase circuit without overlap, with and without explicit measurement |

**They require the corresponding vendor's package to be installed** (`qdk` /
Azure Quantum Development Kit, or NVIDIA's `cudaq`) in order to run -- that is
exactly what makes them validation comparisons and not part of the core: the
core (`qasm_tool.py` and the modules it orchestrates) keeps working identically
if these two packages are not installed at all.
