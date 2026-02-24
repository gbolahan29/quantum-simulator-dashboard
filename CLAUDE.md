# CLAUDE.md: Quantum Simulator Dashboard Config

## Tech Stack
- Python 3.12+ in code interpreter
- Primary: Qiskit (via skill: qiskit-quantum-framework) for circuits/VQE [web:34]
- Fallback: NumPy/SciPy for custom qubit sim; Matplotlib/Plotly for viz
- Widgets: ipywidgets for interactivity
- Drug sim: Mock OpenFermion Hamiltonians (H2, caffeine proxy)
- No external pip; use pre-installed or NumPy equiv

## Project Structure
quantum-sim-dashboard/
├── src/
│ ├── circuits.py # Core quantum ops (Grover, VQE)
│ ├── molecules.py # Drug Hamiltonians, VQE ansatz
│ └── dashboard.py # Widgets, plots, exports
├── data/ # Sample molecules (JSON Hamiltonians)
├── tests/ # Unit tests for sim accuracy
└── outputs/ # PNG/CSV exports

## Key Commands
- Run dashboard: `python src/dashboard.py`
- Test circuit: `pytest tests/`
- Benchmark VQE: `python src/molecules.py --molecule H2`
- Export: Generates PNG histograms, CSV energies in /outputs
- Init sim: `/init` then "Build interactive Bloch sphere"

## Coding Standards
- Qubits: Limit <8 for speed; comment complexity O(2^n)
- Viz: Always plot_histogram + circuit.draw(); Bloch for states
- Drug focus: Energies in Hartree; validate vs lit (H2: -1.13 Ha) [web:37]
- Errors: Handle no Qiskit → NumPy pivot
- Style: PEP8; docstrings w/ qubit count, gates list

## Domain Knowledge
- **Quantum Basics**: Simulate gates (H, CX, RZ); noise (depolarizing 0.01)
- **Drug Discovery**: VQE minimizes <psi|H|psi> for molecular ground state → binding affinity proxy [web:42]
- **Examples**: Grover for candidate search; QAOA for optimization
- Warnings: No real hardware; classical sim only (up to 20 qubits feasible)

## MCP/Skills
- Enable: qiskit skill for transpilation [web:35]
- Prompt: "Use Qiskit skill; fallback NumPy if unavailable"

## Workflows
- New circuit: "Extend dashboard with [algo] slider"
- Optimize: "Run VQE sweep; plot convergence"
- Debug: Check amplitudes unitary (norm=1)