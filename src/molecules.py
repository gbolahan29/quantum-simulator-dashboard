"""
Molecular Hamiltonians and VQE Simulation

Variational Quantum Eigensolver (VQE) for quantum chemistry applications.
Computes ground state energies of molecular systems.

Target energies:
- H2: -1.13 Hartree (bond length ~0.74 Å)
- caffeine_proxy: Approximation for larger organic molecule
"""

import numpy as np
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
import json
import os

# Import circuits module
import sys
sys.path.insert(0, os.path.dirname(__file__))
from circuits import (
    StateVector, apply_hadamard, apply_rotation_y, apply_rotation_z,
    apply_cnot, apply_pauli_z, measure
)


# ==============================================================================
# MOLECULAR HAMILTONIANS
# ==============================================================================

@dataclass
class PauliTerm:
    """
    A single Pauli operator term in a Hamiltonian.

    Attributes:
        paulis: List of Pauli operators ('I', 'X', 'Y', 'Z') for each qubit
        coefficient: Complex coefficient for this term
    """
    paulis: List[str]
    coefficient: float

    def __repr__(self) -> str:
        return f"{self.coefficient:+.4f} * {''.join(self.paulis)}"


@dataclass
class MolecularHamiltonian:
    """
    Molecular Hamiltonian in Pauli basis.

    H = Σ c_i * P_i where P_i are Pauli strings (I, X, Y, Z)

    Attributes:
        name: Molecule identifier
        n_qubits: Number of qubits required
        terms: List of Pauli terms
        reference_energy: Exact (FCI) energy for validation
    """
    name: str
    n_qubits: int
    terms: List[PauliTerm]
    reference_energy: float
    description: str = ""

    def __repr__(self) -> str:
        return f"MolecularHamiltonian({self.name}, {self.n_qubits} qubits, {len(self.terms)} terms)"


# H2 molecule Hamiltonian (STO-3G basis, Bravyi-Kitaev transformed)
# Simplified 2-qubit representation at bond length 0.74 Å
# Coefficients from OpenFermion/physical literature
_H2_HAMILTONIAN = MolecularHamiltonian(
    name="H2",
    n_qubits=2,
    reference_energy=-1.137,  # FCI energy in Hartree
    description="Hydrogen molecule at equilibrium bond length",
    terms=[
        # Nuclear repulsion + one- and two-electron integrals
        PauliTerm(paulis=['I', 'I'], coefficient=-0.8126),
        PauliTerm(paulis=['Z', 'I'], coefficient=0.1712),
        PauliTerm(paulis=['I', 'Z'], coefficient=0.1712),
        PauliTerm(paulis=['Z', 'Z'], coefficient=0.1686),
        # Additional terms for more accurate simulation
        PauliTerm(paulis=['X', 'X'], coefficient=0.0453),
        PauliTerm(paulis=['Y', 'Y'], coefficient=0.0453),
    ]
)

# Caffeine proxy Hamiltonian
# Simplified 4-qubit approximation for a larger organic molecule
# Uses parameterized Hamiltonian structure
_CAFFEINE_PROXY_HAMILTONIAN = MolecularHamiltonian(
    name="caffeine_proxy",
    n_qubits=4,
    reference_energy=-3.5,  # Approximate value for demo
    description="Simplified proxy for caffeine (C8H10N4O2) using 4-qubit model",
    terms=[
        # Identity term (baseline energy)
        PauliTerm(paulis=['I', 'I', 'I', 'I'], coefficient=-1.8),
        # Single-body terms (orbital energies)
        PauliTerm(paulis=['Z', 'I', 'I', 'I'], coefficient=0.25),
        PauliTerm(paulis=['I', 'Z', 'I', 'I'], coefficient=0.30),
        PauliTerm(paulis=['I', 'I', 'Z', 'I'], coefficient=0.20),
        PauliTerm(paulis=['I', 'I', 'I', 'Z'], coefficient=0.35),
        # Two-body interactions (electron correlation)
        PauliTerm(paulis=['Z', 'Z', 'I', 'I'], coefficient=0.15),
        PauliTerm(paulis=['I', 'I', 'Z', 'Z'], coefficient=0.12),
        PauliTerm(paulis=['Z', 'I', 'Z', 'I'], coefficient=0.08),
        PauliTerm(paulis=['I', 'Z', 'I', 'Z'], coefficient=0.10),
        # Exchange terms
        PauliTerm(paulis=['X', 'X', 'I', 'I'], coefficient=0.05),
        PauliTerm(paulis=['Y', 'Y', 'I', 'I'], coefficient=0.05),
        PauliTerm(paulis=['I', 'I', 'X', 'X'], coefficient=0.04),
        PauliTerm(paulis=['I', 'I', 'Y', 'Y'], coefficient=0.04),
    ]
)

# H2 at stretched bond length (2.0 Å) - for comparison
_H2_STRETCHED_HAMILTONIAN = MolecularHamiltonian(
    name="H2_stretched",
    n_qubits=2,
    reference_energy=-0.95,
    description="Hydrogen molecule at stretched bond length (2.0 Å)",
    terms=[
        PauliTerm(paulis=['I', 'I'], coefficient=-0.75),
        PauliTerm(paulis=['Z', 'I'], coefficient=0.45),
        PauliTerm(paulis=['I', 'Z'], coefficient=0.45),
        PauliTerm(paulis=['Z', 'Z'], coefficient=0.35),
    ]
)


def get_hamiltonian(molecule: str) -> MolecularHamiltonian:
    """
    Retrieve molecular Hamiltonian by name.

    Args:
        molecule: Molecule identifier - "H2", "H2_stretched", or "caffeine_proxy"

    Returns:
        MolecularHamiltonian with Pauli terms and reference energy

    Raises:
        ValueError: If molecule not found

    Examples:
        >>> h2 = get_hamiltonian("H2")
        >>> print(h2.terms[0])
        +0.1686 * ZZ
        >>> print(f"Reference: {h2.reference_energy} Ha")
    """
    hamiltonians = {
        "H2": _H2_HAMILTONIAN,
        "H2_stretched": _H2_STRETCHED_HAMILTONIAN,
        "caffeine_proxy": _CAFFEINE_PROXY_HAMILTONIAN,
    }

    # Strip whitespace and handle case-insensitive lookup
    normalized = molecule.strip().lower().replace(" ", "_")

    # Build a lowercase lookup dict
    hamiltonians_lower = {
        k.lower().replace(" ", "_"): v for k, v in hamiltonians.items()
    }

    if normalized not in hamiltonians_lower:
        available = list(hamiltonians.keys())
        raise ValueError(f"Unknown molecule: {molecule}. Available: {available}")

    return hamiltonians_lower[normalized]


# ==============================================================================
# PARAMETERIZED QUANTUM CIRCUITS (ANZATZE)
# ==============================================================================

def hardware_efficient_ansatz(params: np.ndarray, n_qubits: int,
                               depth: int = 1) -> StateVector:
    """
    Hardware-efficient variational ansatz using RY and RZ rotations.

    Circuit structure per layer:
    1. RY(θ_i) on each qubit i
    2. RZ(φ_i) on each qubit i
    3. CNOT entanglement (linear chain: 0-1-2-...-n-1)

    Args:
        params: Variational parameters (n_qubits * depth * 2 values)
        n_qubits: Number of qubits
        depth: Circuit depth (number of layers)

    Returns:
        StateVector after applying ansatz

    Raises:
        ValueError: If parameter count mismatch

    Examples:
        >>> params = np.random.random(6)  # 2 qubits, depth=1, 2 params per qubit
        >>> state = hardware_efficient_ansatz(params, n_qubits=2, depth=1)
    """
    expected_params = n_qubits * depth * 2
    if len(params) != expected_params:
        raise ValueError(
            f"Expected {expected_params} parameters for {n_qubits} qubits, "
            f"depth={depth}, got {len(params)}"
        )

    # Initialize to |0...0⟩
    state = StateVector(n_qubits)

    # Apply Hadamard to create superposition (better starting point)
    for q in range(n_qubits):
        state = apply_hadamard(state, q)

    param_idx = 0

    for layer in range(depth):
        # Rotation layer: RY and RZ on each qubit
        for q in range(n_qubits):
            theta_y = params[param_idx]
            theta_z = params[param_idx + 1]
            param_idx += 2

            state = apply_rotation_y(state, q, theta_y)
            state = apply_rotation_z(state, q, theta_z)

        # Entanglement layer: CNOTs in linear chain
        for q in range(n_qubits - 1):
            state = apply_cnot(state, control=q, target=q + 1)

    return state


def uccsd_ansatz(params: np.ndarray, n_qubits: int,
                 depth: int = 1) -> StateVector:
    """
    Unitary Coupled Cluster Singles and Doubles (UCCSD) ansatz.

    Simplified implementation with exponential of excitation operators.

    Args:
        params: Variational parameters
        n_qubits: Number of qubits (orbitals)
        depth: Circuit depth

    Returns:
        StateVector after UCCSD ansatz
    """
    # Initialize to Hartree-Fock state (|01⟩ for H2)
    state = StateVector(n_qubits)

    # For H2, start with |01⟩ (one electron in each orbital)
    # |01⟩ means index 1 in binary
    if n_qubits == 2:
        state.amplitudes = np.zeros(4, dtype=complex)
        state.amplitudes[1] = 1.0  # |01⟩

    # Apply UCCSD excitation: exp(θ(X0Y1 - Y0X1))
    # This creates superposition with |10⟩
    theta = params[0] if len(params) > 0 else 0.0

    # Approximate the UCCSD operation with simple gates
    state = apply_hadamard(state, 0)
    state = apply_rotation_y(state, 0, theta)
    state = apply_cnot(state, 0, 1)

    return state


# ==============================================================================
# EXPECTATION VALUE CALCULATION
# ==============================================================================

def _pauli_matrix(pauli: str) -> np.ndarray:
    """Get 2x2 matrix for Pauli operator."""
    if pauli == 'I':
        return np.eye(2, dtype=complex)
    elif pauli == 'X':
        return np.array([[0, 1], [1, 0]], dtype=complex)
    elif pauli == 'Y':
        np.array([[0, -1j], [1j, 0]], dtype=complex)
    elif pauli == 'Z':
        return np.array([[1, 0], [0, -1]], dtype=complex)
    else:
        raise ValueError(f"Unknown Pauli: {pauli}")


def _compute_pauli_expectation(state: StateVector, paulis: List[str]) -> float:
    """
    Compute expectation value ⟨ψ|P|ψ⟩ for a Pauli string.

    Uses the fact that Pauli operators have eigenvalues ±1.
    """
    # Build full matrix for the Pauli string
    n = state.n_qubits

    # Special handling for common cases to speed up computation
    if all(p == 'I' for p in paulis):
        return 1.0

    # Compute expectation using state decomposition
    # For Pauli strings, we can compute by looking at amplitudes
    # The expectation is Σ |α_i|² * eigenvalue_i

    probs = state.probabilities()
    expectation = 0.0

    for i, p in enumerate(probs):
        if p < 1e-15:
            continue

        # Compute eigenvalue of Pauli string for basis state |i⟩
        eigenvalue = 1.0
        for q, pauli_op in enumerate(paulis):
            if pauli_op == 'I':
                continue
            elif pauli_op == 'Z':
                # Z|0⟩ = +|0⟩, Z|1⟩ = -|1⟩
                bit = (i >> (n - 1 - q)) & 1
                eigenvalue *= 1 if bit == 0 else -1
            elif pauli_op in ('X', 'Y'):
                # X and Y flip the basis; expectation computed via off-diagonal elements
                # This is more complex - we need full state vector computation
                pass

        if any(p in ('X', 'Y') for p in paulis):
            # For X/Y terms, need full matrix multiplication
            # Build the matrix
            mat = np.array([[1.0]])
            for pauli_op in paulis:
                if pauli_op == 'I':
                    single = np.eye(2, dtype=complex)
                elif pauli_op == 'X':
                    single = np.array([[0, 1], [1, 0]], dtype=complex)
                elif pauli_op == 'Y':
                    single = np.array([[0, -1j], [1j, 0]], dtype=complex)
                elif pauli_op == 'Z':
                    single = np.array([[1, 0], [0, -1]], dtype=complex)
                mat = np.kron(mat, single)

            # ⟨ψ|P|ψ⟩ = ψ† P ψ
            expectation = float(np.vdot(state.amplitudes, mat @ state.amplitudes).real)
            return expectation
        else:
            expectation += eigenvalue * p

    return expectation


def expectation_value(state: StateVector,
                      hamiltonian: Union[MolecularHamiltonian, List[PauliTerm]]) -> float:
    """
    Compute expectation value ⟨ψ|H|ψ⟩ for a given quantum state.

    Args:
        state: Quantum state (StateVector)
        hamiltonian: Molecular Hamiltonian or list of Pauli terms

    Returns:
        Expectation value (energy) in Hartree

    Examples:
        >>> state = hardware_efficient_ansatz(params, n_qubits=2, depth=1)
        >>> h2 = get_hamiltonian("H2")
        >>> energy = expectation_value(state, h2)
    """
    if isinstance(hamiltonian, MolecularHamiltonian):
        terms = hamiltonian.terms
    else:
        terms = hamiltonian

    total_energy = 0.0

    for term in terms:
        pauli_exp = _compute_pauli_expectation(state, term.paulis)
        total_energy += term.coefficient * pauli_exp

    return float(total_energy.real)


# ==============================================================================
# VQE OPTIMIZATION
# ==============================================================================

def run_vqe(molecule: str,
            depth: int = 3,
            shots: int = 1024,
            max_iter: int = 100,
            tolerance: float = 1e-6,
            seed: Optional[int] = None) -> Dict:
    """
    Run VQE to find ground state energy of a molecule.

    Args:
        molecule: Molecule name ("H2", "caffeine_proxy")
        depth: Ansatz circuit depth
        shots: Number of measurement shots (for stochastic simulation)
        max_iter: Maximum optimization iterations
        tolerance: Convergence tolerance for energy change
        seed: Random seed for reproducibility

    Returns:
        Dictionary with results:
            {
                "energy": float,           # Optimized energy (Hartree)
                "convergence": List[float], # Energy per iteration
                "probs": np.ndarray,        # Final state probabilities
                "n_qubits": int,            # Number of qubits used
                "params": np.ndarray,       # Optimized parameters
                "iterations": int,          # Total iterations run
                "success": bool,            # Optimization converged
            }

    Examples:
        >>> result = run_vqe("H2", depth=3)
        >>> print(f"Energy: {result['energy']:.3f} Ha")  # Should be ~ -1.13
        >>> assert abs(result['energy'] + 1.13) < 0.1
    """
    if seed is not None:
        np.random.seed(seed)

    # Get Hamiltonian
    ham = get_hamiltonian(molecule)
    n_qubits = ham.n_qubits

    # Initial parameters (small random values)
    n_params = n_qubits * depth * 2
    initial_params = np.random.uniform(-0.1, 0.1, n_params)

    # Track convergence
    convergence = []
    iteration_count = [0]

    def energy_function(params):
        """Objective function for scipy optimizer."""
        # Generate state from parameters
        state = hardware_efficient_ansatz(params, n_qubits, depth)

        # Compute expectation value
        energy = expectation_value(state, ham)

        convergence.append(energy)
        iteration_count[0] += 1

        return energy

    # Optimize using COBYLA (derivative-free, good for noisy functions)
    result = minimize(
        energy_function,
        initial_params,
        method='COBYLA',
        options={'maxiter': max_iter, 'tol': tolerance}
    )

    # Get final state and probabilities
    final_state = hardware_efficient_ansatz(result.x, n_qubits, depth)
    final_probs = final_state.probabilities()

    # For stochastic simulation (shots-based), we can add sampling noise
    if shots > 0:
        # This would be used for actual hardware simulation
        # For now, we use exact expectation values
        pass

    return {
        "energy": float(result.fun),
        "convergence": convergence,
        "probs": final_probs,
        "n_qubits": n_qubits,
        "params": result.x,
        "iterations": iteration_count[0],
        "success": result.success,
        "molecule": molecule,
        "reference_energy": ham.reference_energy,
        "error": abs(result.fun - ham.reference_energy)
    }


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def save_hamiltonian_to_json(hamiltonian: MolecularHamiltonian,
                             filepath: str) -> None:
    """Save Hamiltonian to JSON file."""
    data = {
        "name": hamiltonian.name,
        "n_qubits": hamiltonian.n_qubits,
        "reference_energy": hamiltonian.reference_energy,
        "description": hamiltonian.description,
        "terms": [
            {"paulis": term.paulis, "coefficient": term.coefficient}
            for term in hamiltonian.terms
        ]
    }

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_hamiltonian_from_json(filepath: str) -> MolecularHamiltonian:
    """Load Hamiltonian from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    terms = [
        PauliTerm(paulis=t["paulis"], coefficient=t["coefficient"])
        for t in data["terms"]
    ]

    return MolecularHamiltonian(
        name=data["name"],
        n_qubits=data["n_qubits"],
        reference_energy=data["reference_energy"],
        description=data.get("description", ""),
        terms=terms
    )


def compare_with_reference(result: Dict) -> Dict:
    """
    Compare VQE result with reference (FCI) energy.

    Returns:
        Dictionary with comparison metrics
    """
    vqe_energy = result["energy"]
    ref_energy = result.get("reference_energy")

    if ref_energy is None:
        return {"error": "No reference energy available"}

    error = abs(vqe_energy - ref_energy)
    relative_error = error / abs(ref_energy) * 100

    return {
        "vqe_energy": vqe_energy,
        "reference_energy": ref_energy,
        "absolute_error": error,
        "relative_error_percent": relative_error,
        "chemical_accuracy": error < 0.0016  # ~1 kcal/mol threshold
    }


def benchmark_vqe(molecules: Optional[List[str]] = None,
                  depths: Optional[List[int]] = None) -> Dict:
    """
    Benchmark VQE across multiple molecules and circuit depths.

    Args:
        molecules: List of molecule names (default: ["H2", "caffeine_proxy"])
        depths: List of circuit depths to test (default: [1, 2, 3])

    Returns:
        Nested dictionary with results
    """
    if molecules is None:
        molecules = ["H2", "caffeine_proxy"]
    if depths is None:
        depths = [1, 2, 3]

    results = {}

    for mol in molecules:
        results[mol] = {}
        for d in depths:
            print(f"Running VQE: {mol}, depth={d}...")
            try:
                result = run_vqe(mol, depth=d, shots=1024)
                results[mol][d] = {
                    "energy": result["energy"],
                    "error": result["error"],
                    "iterations": result["iterations"]
                }
            except Exception as e:
                results[mol][d] = {"error": str(e)}

    return results


# ==============================================================================
# DEMO FUNCTIONS
# ==============================================================================

def demo_h2_vqe():
    """Run H2 VQE demo and print results."""
    print("=" * 60)
    print("H2 Molecule VQE Simulation")
    print("=" * 60)

    result = run_vqe("H2", depth=3, shots=1024, seed=42)

    print(f"\nResults:")
    print(f"  VQE Energy:      {result['energy']:.6f} Ha")
    print(f"  Reference Energy: {result['reference_energy']:.6f} Ha")
    print(f"  Error:           {result['error']:.6f} Ha")
    print(f"  Iterations:      {result['iterations']}")
    print(f"  Converged:       {result['success']}")

    # Print convergence
    print(f"\nConvergence (first 10 iterations):")
    for i, e in enumerate(result['convergence'][:10]):
        print(f"  Iteration {i+1}: {e:.6f} Ha")

    # Print final state probabilities
    print(f"\nFinal state probabilities:")
    for i, p in enumerate(result['probs']):
        if p > 0.01:
            binary = format(i, f'0{result["n_qubits"]}b')
            print(f"  |{binary}⟩: {p:.4f}")

    return result


if __name__ == "__main__":
    # Run demo when executed directly
    demo_h2_vqe()
