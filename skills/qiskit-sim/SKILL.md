---
name: qiskit-sim
description: Quantum circuit simulator w/ VQE for drug discovery. Use for circuits, viz, molecular energies.
allowed-tools: code_execution, read_file
---

## When to Use
- Building/running Qiskit circuits (Grover/VQE)
- Drug sims: H2 energy minimization
- Fallback: NumPy if Qiskit unavailable

## Instructions
1. Import: from qiskit import QuantumCircuit, Aer
2. Build: qc = create_vqe_ansatz(molecule="H2")
3. Run: backend = Aer.get_backend('qasm_simulator'); result = backend.run(qc).result()
4. Viz: plot_histogram(result.get_counts())

## Examples
- "Simulate Grover 3 qubits"
- "VQE H2, depth=4"

See reference.md for APIs.
