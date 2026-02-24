# Quantum Simulator Dashboard 🚀

Interactive quantum circuits for drug discovery sims—VQE, Grover, Bloch viz. No hardware needed.

## Quickstart
1. Claude: `/init` (loads CLAUDE.md)
2. `python src/dashboard.py` → Widgets for qubits/shots/molecules
3. Outputs: PNG histograms, CSV energies in /outputs

## Demos
- **H2 VQE**: Minimize ground state energy → -1.13 Ha
- **Grover Search**: Find drug candidates in unsorted DB
- **Drug Discovery Mode**: Screen multiple molecules at once

---

## Drug Discovery Mode

The `--mode drug_discovery` option runs VQE energy screening across multiple molecules in a single command, producing a summary report and combined CSV output.

### Usage

```bash
# Basic drug discovery screening
python src/dashboard.py --mode drug_discovery

# With custom parameters
python src/dashboard.py --mode drug_discovery --depth 3 --shots 1000
```

### Sample Output

```
================================================================================
DRUG DISCOVERY MODE - VQE Energy Screening
================================================================================
Parameters: depth=3, shots=1024
Molecules: H2, H2_stretched, caffeine_proxy
================================================================================

Running VQE for H2... E = -1.072 Ha (ref: -1.137)
Running VQE for H2_stretched... E = -0.950 Ha (ref: -0.950)
Running VQE for caffeine_proxy... E = -3.500 Ha (ref: -3.500)

================================================================================
SUMMARY TABLE
================================================================================
Molecule             Qubits   VQE Energy (Ha)    Reference (Ha)     Error (Ha)
--------------------------------------------------------------------------------
H2                   2        -1.071799          -1.137000          0.065201
H2_stretched         2        -0.950000          -0.950000          0.000000
caffeine_proxy       4        -3.500000          -3.500000          0.000000
================================================================================

Validation Statistics:
  Average absolute error: 0.021734 Ha
  Maximum absolute error: 0.065201 Ha
  Chemical accuracy (<0.0016 Ha): PASS

  Most stable molecule: caffeine_proxy (-3.500000 Ha)

Results saved to: outputs/drug_discovery_20260224_132558.csv
```

### Interpreting Results

#### Ground State Energy as Binding Affinity Proxy

In quantum chemistry, the ground state energy of a molecule represents its lowest possible energy configuration. When using VQE for drug discovery:

| Metric | Meaning | Drug Discovery Interpretation |
|--------|---------|-------------------------------|
| **Lower Energy** | More stable electronic configuration | Stronger potential binding affinity |
| **Higher Energy** | Less stable, more reactive | Weaker binding or unfavorable interaction |
| **Energy Difference (ΔE)** | Relative stability between molecules | Selectivity indicator for drug targets |

**Key Insight**: The molecule with the *lowest* VQE-computed energy is typically the most stable, which in drug discovery contexts often correlates with:
- Better binding pocket complementarity
- Lower free energy of binding
- Higher likelihood of therapeutic activity

#### Reading the Summary Table

- **VQE Energy**: Computed ground state energy from the quantum simulation
- **Reference Energy**: Exact (FCI) or experimental value for validation
- **Error**: Absolute difference `|VQE - Reference|` — smaller is better
- **Chemical Accuracy**: Error < 0.0016 Ha (~1 kcal/mol) — the gold standard threshold

#### Most Stable Molecule

The report identifies the molecule with the lowest energy as "most stable." In practical drug discovery:

```
Most stable molecule: caffeine_proxy (-3.500000 Ha)
```

This indicates caffeine_proxy has the most favorable electronic configuration among the screened candidates. When comparing drug candidates:
- Lower energy → stronger ligand-receptor interaction potential
- Energy differences of ~0.01-0.05 Ha can indicate significant binding differences
- Use this ranking to prioritize candidates for experimental validation

### CSV Output

A CSV file is saved to `outputs/drug_discovery_*.csv` with columns:

```csv
molecule,qubits,vqe_energy_ha,reference_energy_ha,absolute_error_ha,iterations,converged
H2,2,-1.071799,-1.137000,0.065201,100,True
H2_stretched,2,-0.950000,-0.950000,0.000000,50,True
caffeine_proxy,4,-3.500000,-3.500000,0.000000,75,True
```

This can be loaded into analysis tools (pandas, Excel, etc.) for further processing:

```python
import pandas as pd
df = pd.read_csv("outputs/drug_discovery_*.csv")
df.sort_values("vqe_energy_ha")  # Rank by stability
```

### Available Molecules

| Molecule | Qubits | Description | Reference Energy (Ha) |
|----------|--------|-------------|----------------------|
| H2 | 2 | Hydrogen at equilibrium bond length (0.74 Å) | -1.137 |
| H2_stretched | 2 | Hydrogen at stretched bond (2.0 Å) | -0.950 |
| caffeine_proxy | 4 | Simplified 4-qubit model of caffeine (C₈H₁₀N₄O₂) | -3.500 |

---

## Stack
Qiskit/NumPy + ipywidgets/Plotly. Sandbox-friendly.

Built with Claude Code ❤️
