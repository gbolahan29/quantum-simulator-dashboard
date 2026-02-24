# Quantum Simulator API

## create_circuit(algo: str, n_qubits: int) → QuantumCircuit
Builds Grover/VQE circuit.
- Examples: create_circuit("grover", 3) → 3-qubit search
- Returns: Qiskit circuit ready for sim [web:36]

## run_vqe(molecule: str, depth: int=3, shots: int=1024) → dict
Variational sim for molecular energy.
- molecule: "H2", "caffeine_proxy"
- Returns: {"energy": -1.13, "convergence": [...], "probs": array}
- Validates: |energy +1.13| <0.1 Ha [web:37]

## plot_dashboard(circuit, results) → None
Interactive Plotly + Bloch.
- Widgets: qubit_slider, noise_level
