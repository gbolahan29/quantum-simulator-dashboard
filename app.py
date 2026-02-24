"""
Quantum Simulator Dashboard - Streamlit Web UI

A web interface for quantum circuit simulations including VQE for drug
discovery, Grover's search algorithm, and multi-molecule screening.

Usage:
    streamlit run app.py

Requirements:
    pip install streamlit numpy matplotlib scipy
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
import os
from datetime import datetime

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from circuits import (
    StateVector, create_bell, create_circuit, grover_search,
    measure, get_bloch_coordinates
)
from molecules import (
    get_hamiltonian, hardware_efficient_ansatz,
    expectation_value, run_vqe, MolecularHamiltonian
)
from dashboard import run_drug_discovery


# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="Quantum Simulator Dashboard",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
    }
    .stable-highlight {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
    }
    .stPlotChart {
        background-color: white;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def plot_histogram(probs, title, highlight=None, n_qubits=2):
    """Create histogram plot for state probabilities."""
    fig, ax = plt.subplots(figsize=(10, 5))
    n_states = len(probs)
    labels = [format(i, f'0{n_qubits}b') for i in range(n_states)]

    colors = ['#ff7f0e' if i == highlight else '#1f77b4'
              for i in range(n_states)]

    bars = ax.bar(range(n_states), probs, color=colors, alpha=0.8,
                  edgecolor='white', linewidth=1)

    ax.set_xlabel('Basis State', fontweight='bold')
    ax.set_ylabel('Probability', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=14)
    ax.set_xticks(range(n_states))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylim([0, max(1.0, np.max(probs) * 1.15)])
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar, prob in zip(bars, probs):
        if prob > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2,
                   bar.get_height() + 0.02,
                   f'{prob:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    return fig


def plot_bloch_sphere(state, qubit, title):
    """Create Bloch sphere visualization."""
    x, y, z = get_bloch_coordinates(state, qubit)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Draw sphere
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 30)
    sphere_x = np.outer(np.cos(u), np.sin(v))
    sphere_y = np.outer(np.sin(u), np.sin(v))
    sphere_z = np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_surface(sphere_x, sphere_y, sphere_z,
                   color='lightblue', alpha=0.15, rstride=3, cstride=3)

    # Draw axes
    ax.plot([-1, 1], [0, 0], [0, 0], 'k-', linewidth=1, alpha=0.5)
    ax.plot([0, 0], [-1, 1], [0, 0], 'k-', linewidth=1, alpha=0.5)
    ax.plot([0, 0], [0, 0], [-1, 1], 'k-', linewidth=1, alpha=0.5)

    # Draw state vector
    ax.quiver(0, 0, 0, x, y, z, color='red', linewidth=3,
             arrow_length_ratio=0.1, pivot='tail')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'{title}\n({x:.2f}, {y:.2f}, {z:.2f})',
                fontweight='bold')
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])

    plt.tight_layout()
    return fig


def plot_convergence(energies, title, reference=None):
    """Plot VQE convergence curve."""
    fig, ax = plt.subplots(figsize=(10, 5))
    iterations = range(1, len(energies) + 1)

    ax.plot(iterations, energies, 'o-', color='#1f77b4',
           linewidth=2, markersize=4, label='VQE Energy')

    if reference is not None:
        ax.axhline(y=reference, color='green', linestyle='--',
                  label=f'FCI Reference: {reference:.4f} Ha')

    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Energy (Hartree)', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ==============================================================================
# SIDEBAR CONFIGURATION
# ==============================================================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/quantum.png", width=80)
    st.markdown("### ⚛️ Quantum Simulator")

    st.markdown("---")

    # Mode selection
    mode = st.selectbox(
        "Select Mode",
        ["VQE (H2)", "Grover Search", "Drug Discovery"],
        label_visibility="visible"
    )

    st.markdown("---")

    # VQE parameters
    if mode == "VQE (H2)":
        st.markdown("#### VQE Parameters")
        molecule = st.selectbox(
            "Molecule",
            ["H2", "H2_stretched", "caffeine_proxy"],
            index=0
        )
        depth = st.slider("Circuit Depth", 1, 5, 3, step=1)
        shots = st.slider("Measurement Shots", 100, 5000, 1024, step=100)

    # Grover parameters
    elif mode == "Grover Search":
        st.markdown("#### Grover Parameters")
        n_qubits = st.slider("Number of Qubits", 2, 5, 3, step=1)
        max_target = 2 ** n_qubits - 1
        target = st.slider("Target State", 0, max_target, 5, step=1)
        shots = st.slider("Measurement Shots", 100, 5000, 1024, step=100)

    # Drug Discovery parameters
    elif mode == "Drug Discovery":
        st.markdown("#### Drug Discovery Parameters")
        depth = st.slider("Circuit Depth", 1, 5, 3, step=1)
        shots = st.slider("Measurement Shots", 100, 5000, 1024, step=100)

        st.info("🔬 This mode runs VQE on H2, H2_stretched, and caffeine_proxy")

    st.markdown("---")

    # Run button
    run_button = st.button("🚀 Run Simulation", type="primary", use_container_width=True)


# ==============================================================================
# MAIN CONTENT AREA
# ==============================================================================

st.markdown('<div class="main-header">⚛️ Quantum Simulator Dashboard</div>',
           unsafe_allow_html=True)

# Info section
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Algorithms", "VQE, Grover", help="Variational Quantum Eigensolver and Grover's Search")
with col2:
    st.metric("Backend", "NumPy Simulator", help="Pure Python/NumPy quantum simulator")
with col3:
    st.metric("Qubits", "Up to 8", help="Simulates up to 8 qubits (256 state vectors)")

st.markdown("---")


# ==============================================================================
# SIMULATION LOGIC
# ==============================================================================

if run_button:
    with st.spinner("Running quantum simulation..."):
        try:
            # --------------------------------------------------------------
            # VQE MODE
            # --------------------------------------------------------------
            if mode == "VQE (H2)":
                # Run VQE
                result = run_vqe(molecule, depth=depth, shots=shots, max_iter=100)

                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("VQE Energy", f"{result['energy']:.6f} Ha")
                with col2:
                    st.metric("Reference", f"{result['reference_energy']:.6f} Ha")
                with col3:
                    st.metric("Error", f"{result['error']:.6f} Ha")
                with col4:
                    accuracy = "✅ Yes" if result['error'] < 0.0016 else "⚠️ No"
                    st.metric("Chemical Accuracy", accuracy,
                             help="Error < 0.0016 Ha (~1 kcal/mol)")

                # Plot convergence
                st.markdown("### Energy Convergence")
                fig_conv = plot_convergence(
                    result['convergence'],
                    f"VQE Convergence - {molecule}",
                    result['reference_energy']
                )
                st.pyplot(fig_conv)

                # Plot final state
                st.markdown("### Final State Probabilities")
                n_qubits = result['n_qubits']
                fig_hist = plot_histogram(
                    result['probs'],
                    f"VQE Final State - {molecule}",
                    n_qubits=n_qubits
                )
                st.pyplot(fig_hist)

                # Show details
                with st.expander("📊 Simulation Details"):
                    st.json({
                        "Algorithm": "VQE",
                        "Molecule": molecule,
                        "Qubits": result['n_qubits'],
                        "Depth": depth,
                        "Shots": shots,
                        "Iterations": result['iterations'],
                        "Converged": result['success']
                    })

            # --------------------------------------------------------------
            # GROVER MODE
            # --------------------------------------------------------------
            elif mode == "Grover Search":
                # Run Grover
                state, history = grover_search(n_qubits=n_qubits, target=target)
                probs = state.probabilities()
                counts = measure(state, shots=shots)

                target_prob = probs[target]

                # Display metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Target State", f"|{format(target, f'0{n_qubits}b')}>")
                with col2:
                    st.metric("Target Probability", f"{target_prob:.1%}")
                with col3:
                    baseline = 1 / (2 ** n_qubits)
                    improvement = target_prob / baseline if baseline > 0 else 0
                    st.metric("vs Random", f"{improvement:.1f}x")

                # Plot histogram
                st.markdown("### Measurement Probabilities")
                fig_hist = plot_histogram(
                    probs,
                    f"Grover Search - {n_qubits} Qubits (Target: |{format(target, f'0{n_qubits}b')}>)",
                    highlight=target,
                    n_qubits=n_qubits
                )
                st.pyplot(fig_hist)

                # Plot convergence
                if history:
                    st.markdown("### Convergence")
                    iterations = [h['iteration'] for h in history]
                    target_probs = [h['target_prob'] for h in history]

                    fig_conv, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(iterations, target_probs, 'o-', color='#1f77b4',
                           linewidth=2, markersize=6)
                    ax.axhline(y=baseline, color='red', linestyle='--',
                              label=f'Random (1/{2**n_qubits} = {baseline:.3f})')
                    ax.axhline(y=target_prob, color='green', linestyle='--',
                              label=f'Final ({target_prob:.3f})')
                    ax.set_xlabel('Iteration', fontweight='bold')
                    ax.set_ylabel('Target Probability', fontweight='bold')
                    ax.set_title('Grover Convergence', fontweight='bold', fontsize=14)
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_conv)

                # Show measurement counts
                with st.expander("📊 Measurement Counts"):
                    counts_df = pd.DataFrame([
                        {"State": f"|{format(k, f'0{n_qubits}b')}>", "Counts": v}
                        for k, v in sorted(counts.items())
                    ])
                    st.dataframe(counts_df, use_container_width=True)

            # --------------------------------------------------------------
            # DRUG DISCOVERY MODE
            # --------------------------------------------------------------
            elif mode == "Drug Discovery":
                # Run drug discovery
                results = run_drug_discovery(depth=depth, shots=shots)

                # Get summary statistics
                molecules = ["H2", "H2_stretched", "caffeine_proxy"]
                energies = {m: results[m]['energy'] for m in molecules}
                most_stable = min(energies, key=energies.get)

                # Display most stable molecule
                st.success(f"🏆 **Most Stable Molecule:** {most_stable} "
                          f"({energies[most_stable]:.6f} Ha)")

                # Create results table
                st.markdown("### Results Summary")

                table_data = []
                for mol in molecules:
                    r = results[mol]
                    is_stable = mol == most_stable
                    row = {
                        "Molecule": mol,
                        "Qubits": r['n_qubits'],
                        "VQE Energy (Ha)": f"{r['energy']:.6f}",
                        "Reference (Ha)": f"{r['reference_energy']:.6f}",
                        "Error (Ha)": f"{r['error']:.6f}",
                        "Iterations": r['iterations'],
                        "Converged": "✅" if r['success'] else "❌"
                    }
                    table_data.append(row)

                df = pd.DataFrame(table_data)

                # Highlight most stable row
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Molecule": st.column_config.TextColumn("Molecule", width="medium"),
                        "Qubits": st.column_config.NumberColumn("Qubits", width="small"),
                        "VQE Energy (Ha)": st.column_config.TextColumn(
                            "VQE Energy (Ha)",
                            help="Lower energy = more stable = better binding affinity"
                        ),
                        "Reference (Ha)": st.column_config.TextColumn("Reference (Ha)"),
                        "Error (Ha)": st.column_config.TextColumn("Error (Ha)"),
                        "Iterations": st.column_config.NumberColumn("Iterations", width="small"),
                        "Converged": st.column_config.TextColumn("Converged", width="small")
                    }
                )

                # Plot all convergence curves
                st.markdown("### Convergence Comparison")

                fig_conv, ax = plt.subplots(figsize=(12, 5))

                colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
                for i, mol in enumerate(molecules):
                    conv = results[mol]['convergence']
                    iterations = range(1, len(conv) + 1)
                    label = f"{mol} ({results[mol]['energy']:.3f} Ha)"
                    ax.plot(iterations, conv, 'o-', color=colors[i],
                           linewidth=2, markersize=4, label=label)

                ax.set_xlabel('Iteration', fontweight='bold')
                ax.set_ylabel('Energy (Hartree)', fontweight='bold')
                ax.set_title('VQE Convergence - All Molecules', fontweight='bold', fontsize=14)
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_conv)

                # Energy comparison bar chart
                st.markdown("### Energy Comparison")

                fig_bar, ax = plt.subplots(figsize=(10, 5))
                x_pos = np.arange(len(molecules))
                vqe_energies = [results[m]['energy'] for m in molecules]
                ref_energies = [results[m]['reference_energy'] for m in molecules]
                colors_bar = ['#28a745' if m == most_stable else '#1f77b4'
                              for m in molecules]

                bars = ax.bar(x_pos, vqe_energies, color=colors_bar,
                             alpha=0.8, label='VQE Energy')
                ax.plot(x_pos, ref_energies, 'ro--', label='Reference Energy',
                       markersize=8)

                ax.set_xlabel('Molecule', fontweight='bold')
                ax.set_ylabel('Energy (Hartree)', fontweight='bold')
                ax.set_title('Ground State Energy Comparison\n(Lower = More Stable)',
                            fontweight='bold', fontsize=14)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(molecules)
                ax.legend()
                ax.grid(axis='y', alpha=0.3)

                # Add value labels
                for bar, energy in zip(bars, vqe_energies):
                    ax.text(bar.get_x() + bar.get_width()/2,
                           bar.get_height() - 0.1,
                           f'{energy:.3f}', ha='center',
                           fontsize=10, fontweight='bold', color='white')

                plt.tight_layout()
                st.pyplot(fig_bar)

                # Interpretation guide
                with st.expander("💡 Interpreting Drug Discovery Results"):
                    st.markdown("""
                    **Ground State Energy as Binding Affinity Proxy**

                    In quantum chemistry, the ground state energy represents a molecule's
                    lowest possible energy configuration. For drug discovery:

                    - **Lower Energy** → More stable → Stronger potential binding affinity
                    - **Higher Energy** → Less stable → Weaker binding interaction
                    - **Energy Differences** → Selectivity indicator between candidates

                    **Most Stable Molecule**: The molecule with the lowest VQE-computed
                    energy has the most favorable electronic configuration, which typically
                    correlates with better binding pocket complementarity and higher
                    likelihood of therapeutic activity.
                    """)

        except Exception as e:
            st.error(f"❌ Simulation failed: {str(e)}")
            st.exception(e)

else:
    # Initial state - show instructions
    st.markdown("""
    ### 🚀 Getting Started

    1. **Select a mode** from the sidebar:
       - **VQE (H2)**: Compute ground state energy for a single molecule
       - **Grover Search**: Quantum search algorithm demonstration
       - **Drug Discovery**: Screen multiple molecules simultaneously

    2. **Adjust parameters** using the sliders

    3. **Click "Run Simulation"** to execute

    ### 📚 About the Algorithms

    | Algorithm | Description | Application |
    |-----------|-------------|-------------|
    | **VQE** | Variational Quantum Eigensolver | Molecular energy calculation |
    | **Grover** | Quantum search algorithm | Database search, optimization |
    | **Drug Discovery** | Multi-molecule VQE screening | Lead compound identification |

    ### 🔬 About Energies

    All energies are in **Hartree (Ha)**, the atomic unit of energy.

    - Chemical accuracy: **< 0.0016 Ha** (~1 kcal/mol)
    - Typical bond energies: **0.1 - 0.5 Ha**
    - Typical molecular energies: **-1 to -100 Ha** (negative = stable)
    """)


# ==============================================================================
# FOOTER
# ==============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6c757d; font-size: 0.9rem;'>

**Quantum Simulator Dashboard** • Built with [Streamlit](https://streamlit.io)

Built with Claude Code ❤️

</div>
""", unsafe_allow_html=True)
