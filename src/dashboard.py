"""
Quantum Simulator Dashboard

CLI interface for running quantum simulations (Grover, VQE) and
generating visualizations.

Usage:
    python src/dashboard.py --algo grover --qubits 3 --target 5
    python src/dashboard.py --algo vqe --molecule H2 --depth 3
    python src/dashboard.py --demo               # Run H2 VQE demo
"""

import argparse
import sys
import os
import json
from datetime import datetime

# Add src to path for imports
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # For Bloch sphere

from circuits import (
    StateVector, create_bell, create_circuit, grover_search,
    measure, noise_model, get_bloch_coordinates
)
from molecules import (
    get_hamiltonian, hardware_efficient_ansatz,
    expectation_value, run_vqe, save_hamiltonian_to_json
)


# ==============================================================================
# DASHBOARD ORCHESTRATION
# ==============================================================================

def run_simulation(algo: str, n_qubits: int, molecule: str,
                   target: int, depth: int, shots: int,
                   noise: float, output_dir: str) -> dict:
    """
    Run quantum simulation based on parameters.

    Returns:
        Dictionary with results including energy, probabilities, plots
    """
    result = {
        "algorithm": algo,
        "timestamp": datetime.now().isoformat(),
        "parameters": {
            "n_qubits": n_qubits,
            "molecule": molecule,
            "target": target,
            "depth": depth,
            "shots": shots,
            "noise": noise
        }
    }

    if algo == "grover":
        state, history = grover_search(
            n_qubits=n_qubits,
            target=target,
            noise_level=noise
        )
        probs = state.probabilities()
        counts = measure(state, shots=shots)

        result["final_state"] = {
            "probabilities": probs.tolist(),
            "measurement_counts": counts
        }
        result["target_probability"] = float(probs[target])
        result["convergence"] = history

        print(f"\n{'='*60}")
        print(f"Grover's Search - {n_qubits} Qubits")
        print(f"{'='*60}")
        print(f"Target state: |{format(target, f'0{n_qubits}b')}> (index {target})")
        print(f"Target probability: {probs[target]:.4f}")
        print(f"\nMeasurement counts ({shots} shots):")
        for outcome, count in sorted(counts.items()):
            print(f"  |{format(outcome, f'0{n_qubits}b')}>: {count}")

    elif algo == "vqe":
        vqe_result = run_vqe(
            molecule=molecule,
            depth=depth,
            shots=shots,
            max_iter=100
        )

        result.update(vqe_result)
        result["noise_level"] = noise

        print(f"\n{'='*60}")
        print(f"VQE Simulation - {molecule.upper()}")
        print(f"{'='*60}")
        print(f"Circuit depth: {depth}")
        print(f"Qubits: {vqe_result['n_qubits']}")
        print(f"VQE Energy: {vqe_result['energy']:.6f} Ha")
        print(f"Reference Energy: {vqe_result['reference_energy']:.6f} Ha")
        print(f"Error: {vqe_result['error']:.6f} Ha")
        print(f"Iterations: {vqe_result['iterations']}")
        print(f"Converged: {vqe_result['success']}")

    elif algo == "bell":
        state_amps = create_bell()
        state = StateVector(2, state_amps)
        probs = state.probabilities()
        counts = measure(state, shots=shots)

        result["final_state"] = {
            "probabilities": probs.tolist(),
            "measurement_counts": counts
        }

        print(f"\n{'='*60}")
        print(f"Bell State (|00> + |11>)/sqrt(2)")
        print(f"{'='*60}")
        print(f"Probabilities: |00>={probs[0]:.2f}, |11>={probs[3]:.2f}")
        print(f"\nMeasurement counts ({shots} shots):")
        print(f"  |00>: {counts.get(0, 0)}")
        print(f"  |11>: {counts.get(3, 0)}")

    elif algo == "ghz":
        circuit = create_circuit("ghz", n_qubits=n_qubits)
        state = circuit["state"]
        probs = state.probabilities()
        counts = measure(state, shots=shots)

        result["final_state"] = {
            "probabilities": probs.tolist(),
            "measurement_counts": counts
        }

        print(f"\n{'='*60}")
        print(f"GHZ State - {n_qubits} Qubits")
        print(f"{'='*60}")
        print(f"Equal superposition of |0...0> and |1...1>")
        print(f"Probability of |0...0>: {probs[0]:.4f}")
        print(f"Probability of |1...1>: {probs[-1]:.4f}")

    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    return result


# ==============================================================================
# VISUALIZATION
# ==============================================================================

def plot_histogram(probs: np.ndarray, title: str,
                   save_path: str = None) -> str:
    """Create measurement probability histogram."""
    n_states = len(probs)
    n_qubits = int(np.log2(n_states))
    labels = [format(i, f'0{n_qubits}b') for i in range(n_states)]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(n_states), probs, color='steelblue', alpha=0.7)

    ax.set_xlabel('Computational Basis State')
    ax.set_ylabel('Probability')
    ax.set_title(title)
    ax.set_xticks(range(n_states))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylim([0, max(1.0, np.max(probs) * 1.1)])
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar, prob in zip(bars, probs):
        if prob > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{prob:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        plt.show()
        plt.close()
        return None


def plot_convergence(energies: list, title: str,
                     save_path: str = None) -> str:
    """Plot VQE energy convergence."""
    fig, ax = plt.subplots(figsize=(10, 5))

    iterations = range(1, len(energies) + 1)
    ax.plot(iterations, energies, 'o-', color='crimson', linewidth=2,
            markersize=4, label='VQE Energy')

    # Add reference line if available
    final_energy = energies[-1]
    ax.axhline(y=final_energy, color='green', linestyle='--',
              label=f'Final: {final_energy:.4f} Ha')

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Energy (Hartree)')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        plt.show()
        plt.close()
        return None


def plot_bloch_sphere(state: StateVector, qubit: int,
                      save_path: str = None) -> str:
    """Plot Bloch sphere representation for single qubit."""
    x, y, z = get_bloch_coordinates(state, qubit)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Draw sphere
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    sphere_x = np.outer(np.cos(u), np.sin(v))
    sphere_y = np.outer(np.sin(u), np.sin(v))
    sphere_z = np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_surface(sphere_x, sphere_y, sphere_z, color='lightblue',
                   alpha=0.15, rstride=5, cstride=5)

    # Draw axes
    ax.plot([-1, 1], [0, 0], [0, 0], 'k-', linewidth=1, alpha=0.5)
    ax.plot([0, 0], [-1, 1], [0, 0], 'k-', linewidth=1, alpha=0.5)
    ax.plot([0, 0], [0, 0], [-1, 1], 'k-', linewidth=1, alpha=0.5)

    # Draw state vector
    ax.quiver(0, 0, 0, x, y, z, color='red', linewidth=3,
             arrow_length_ratio=0.1, label=f'|ψ⟩')

    # Label axes
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Bloch Sphere - Qubit {qubit}\nState: ({x:.3f}, {y:.3f}, {z:.3f})')

    # Set equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])

    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        plt.show()
        plt.close()
        return None


def plot_dashboard(result: dict, output_dir: str) -> dict:
    """
    Generate all plots for a simulation result.

    Returns:
        Dictionary with file paths of generated plots
    """
    plots = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    algo = result["algorithm"]

    os.makedirs(output_dir, exist_ok=True)

    if algo in ["grover", "bell", "ghz"]:
        probs = np.array(result["final_state"]["probabilities"])
        title = f"{algo.upper()} State Probabilities"
        if algo == "grover":
            n_qubits = result["parameters"]["n_qubits"]
            target = result["parameters"]["target"]
            title = f"Grover Search ({n_qubits} qubits, target={target})"

        path = os.path.join(output_dir, f"{algo}_histogram_{timestamp}.png")
        plot_histogram(probs, title, save_path=path)
        plots["histogram"] = path

        # Bloch sphere for first qubit
        if probs is not None:
            state = StateVector(result["parameters"]["n_qubits"], probs)
            bloch_path = os.path.join(output_dir, f"{algo}_bloch_{timestamp}.png")
            plot_bloch_sphere(state, 0, save_path=bloch_path)
            plots["bloch"] = bloch_path

    elif algo == "vqe":
        convergence = result["convergence"]
        molecule = result["molecule"].upper()
        title = f"VQE Convergence - {molecule}"
        path = os.path.join(output_dir, f"vqe_convergence_{molecule}_{timestamp}.png")
        plot_convergence(convergence, title, save_path=path)
        plots["convergence"] = path

        # State probabilities
        probs = result["probs"]
        title = f"VQE Final State - {molecule}"
        path = os.path.join(output_dir, f"vqe_state_{molecule}_{timestamp}.png")
        n_qubits = result["n_qubits"]
        plot_histogram(probs, title, save_path=path)
        plots["histogram"] = path

    return plots


# ==============================================================================
# EXPORT FUNCTIONS
# ==============================================================================

def _convert_numpy_types(obj):
    """
    Convert numpy types to Python native types for JSON serialization.
    Recursively handles dicts, lists, and numpy scalars/arrays.
    """
    if isinstance(obj, dict):
        # Convert dict keys and values
        return {
            str(k) if isinstance(k, (np.integer, np.int32, np.int64)) else k: _convert_numpy_types(v)
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [_convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.complex64, np.complex128)):
        return complex(obj)
    else:
        return obj


def export_results(result: dict, plots: dict, output_dir: str) -> str:
    """
    Export results to JSON and CSV files.

    Returns:
        Path to JSON summary file
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    algo = result["algorithm"]

    # Convert numpy types to Python native types for JSON serialization
    json_safe_result = _convert_numpy_types(result)

    # Save full results as JSON
    json_path = os.path.join(output_dir, f"{algo}_results_{timestamp}.json")
    with open(json_path, 'w') as f:
        json.dump(json_safe_result, f, indent=2)

    # Save energy convergence as CSV (for VQE)
    if algo == "vqe" and "convergence" in result:
        csv_path = os.path.join(output_dir, f"{algo}_convergence_{timestamp}.csv")
        with open(csv_path, 'w') as f:
            f.write("iteration,energy\n")
            for i, e in enumerate(result["convergence"]):
                f.write(f"{i+1},{e:.8f}\n")
        plots["csv"] = csv_path

    # Save measurement counts as CSV (for Grover/Bell)
    if "final_state" in result and "measurement_counts" in result["final_state"]:
        csv_path = os.path.join(output_dir, f"{algo}_counts_{timestamp}.csv")
        counts = result["final_state"]["measurement_counts"]
        n_qubits = result["parameters"]["n_qubits"]
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("outcome,counts,probability\n")
            total_shots = sum(counts.values())
            for outcome in sorted(counts.keys()):
                count = counts[outcome]
                prob = count / total_shots
                binary = format(outcome, f'0{n_qubits}b')
                f.write(f"|{binary}>,{count},{prob:.6f}\n")
        plots["counts_csv"] = csv_path

    return json_path


# ==============================================================================
# DRUG DISCOVERY MODE
# ==============================================================================

def run_drug_discovery(depth: int = 3, shots: int = 1024, output_dir: str = "outputs") -> dict:
    """
    Run VQE on multiple molecules for drug discovery screening.

    Computes ground state energies for H2, H2_stretched, and caffeine_proxy,
    comparing against reference energies and producing a summary report.

    Args:
        depth: Circuit depth for VQE ansatz
        shots: Number of measurement shots
        output_dir: Directory for output files

    Returns:
        Dictionary with results for all molecules
    """
    molecules = ["H2", "H2_stretched", "caffeine_proxy"]
    results = {}

    print(f"\n{'='*80}")
    print(f"DRUG DISCOVERY MODE - VQE Energy Screening")
    print(f"{'='*80}")
    print(f"Parameters: depth={depth}, shots={shots}")
    print(f"Molecules: {', '.join(molecules)}")
    print(f"{'='*80}\n")

    # Run VQE for each molecule
    for molecule in molecules:
        print(f"Running VQE for {molecule}...", end=" ", flush=True)
        result = run_vqe(molecule, depth=depth, shots=shots, max_iter=100)
        results[molecule] = result
        print(f"E = {result['energy']:.6f} Ha (ref: {result['reference_energy']:.6f})")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Molecule':<20} {'Qubits':<8} {'VQE Energy (Ha)':<18} {'Reference (Ha)':<18} {'Error (Ha)':<12}")
    print(f"{'-'*80}")

    for molecule in molecules:
        r = results[molecule]
        error = r['error']
        print(f"{molecule:<20} {r['n_qubits']:<8} {r['energy']:<18.6f} {r['reference_energy']:<18.6f} {error:<12.6f}")

    print(f"{'='*80}")

    # Calculate statistics
    errors = [results[m]['error'] for m in molecules]
    avg_error = np.mean(errors)
    max_error = np.max(errors)

    print(f"\nValidation Statistics:")
    print(f"  Average absolute error: {avg_error:.6f} Ha")
    print(f"  Maximum absolute error: {max_error:.6f} Ha")
    print(f"  Chemical accuracy (<0.0016 Ha): {'PASS' if avg_error < 0.0016 else 'Needs Improvement'}")

    # Find lowest energy (most stable)
    energies = {m: results[m]['energy'] for m in molecules}
    most_stable = min(energies, key=energies.get)
    print(f"\n  Most stable molecule: {most_stable} ({energies[most_stable]:.6f} Ha)")

    # Write combined CSV
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"drug_discovery_{timestamp}.csv")

    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("molecule,qubits,vqe_energy_ha,reference_energy_ha,absolute_error_ha,iterations,converged\n")
        for molecule in molecules:
            r = results[molecule]
            f.write(f"{molecule},{r['n_qubits']},{r['energy']:.8f},{r['reference_energy']:.8f},")
            f.write(f"{r['error']:.8f},{r['iterations']},{r['success']}\n")

    print(f"\n{'='*80}")
    print(f"Results saved to: {csv_path}")
    print(f"{'='*80}\n")

    return results


# ==============================================================================
# CLI INTERFACE
# ==============================================================================

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Quantum Simulator Dashboard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Grover's search for |101> (target index 5)
  python dashboard.py --algo grover --qubits 3 --target 5

  # VQE for H2 molecule
  python dashboard.py --algo vqe --molecule H2 --depth 3

  # Bell state demo
  python dashboard.py --algo bell --shots 1000

  # Drug discovery mode: VQE screening on multiple molecules
  python dashboard.py --mode drug_discovery

  # H2 VQE demo
  python dashboard.py --demo
        """
    )

    parser.add_argument("--mode", choices=["drug_discovery"],
                       help="Special mode (e.g., drug_discovery for multi-molecule screening)")
    parser.add_argument("--algo", choices=["grover", "vqe", "bell", "ghz"],
                       help="Algorithm to run")
    parser.add_argument("--qubits", type=int, default=2,
                       help="Number of qubits (default: 2)")
    parser.add_argument("--target", type=int, default=0,
                       help="Target state for Grover (default: 0)")
    parser.add_argument("--molecule", choices=["H2", "H2_stretched", "caffeine_proxy"],
                       default="H2", help="Molecule for VQE (default: H2)")
    parser.add_argument("--depth", type=int, default=3,
                       help="Circuit depth for VQE (default: 3)")
    parser.add_argument("--shots", type=int, default=1024,
                       help="Measurement shots (default: 1024)")
    parser.add_argument("--noise", type=float, default=0.0,
                       help="Noise level 0-1 (default: 0)")
    parser.add_argument("--output", type=str, default="outputs",
                       help="Output directory (default: outputs)")
    parser.add_argument("--demo", action="store_true",
                       help="Run H2 VQE demo")

    args = parser.parse_args()

    # Drug discovery mode
    if args.mode == "drug_discovery":
        run_drug_discovery(depth=args.depth, shots=args.shots, output_dir=args.output)
        return 0

    # Demo mode
    if args.demo:
        args.algo = "vqe"
        args.molecule = "H2"
        args.depth = 3

    # Validate arguments
    if not args.algo:
        parser.print_help()
        return 1

    if args.algo == "grover":
        max_target = 2 ** args.qubits - 1
        if not 0 <= args.target <= max_target:
            print(f"Error: target must be 0 to {max_target} for {args.qubits} qubits")
            return 1

    if args.algo == "bell" and args.qubits != 2:
        print("Warning: Bell state requires 2 qubits, setting qubits=2")
        args.qubits = 2

    # Run simulation
    try:
        result = run_simulation(
            algo=args.algo,
            n_qubits=args.qubits,
            molecule=args.molecule,
            target=args.target,
            depth=args.depth,
            shots=args.shots,
            noise=args.noise,
            output_dir=args.output
        )

        # Generate plots
        plots = plot_dashboard(result, args.output)

        # Export results
        json_path = export_results(result, plots, args.output)

        print(f"\n{'='*60}")
        print(f"Results saved to: {args.output}/")
        print(f"  JSON: {json_path}")
        for plot_type, plot_path in plots.items():
            print(f"  {plot_type}: {plot_path}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
