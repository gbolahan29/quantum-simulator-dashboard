"""
Quantum Circuit Utilities (NumPy-based simulator)

Core quantum operations for Grover, VQE, and basic circuit simulation.
Fallback implementation when Qiskit is unavailable.

Gate complexity: O(2^n) for n qubits - limit to <8 qubits for performance.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass, field


# ==============================================================================
# GATE DEFINITIONS (Unitary Matrices)
# ==============================================================================

PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)
HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
IDENTITY = np.eye(2, dtype=complex)
CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
], dtype=complex)


# ==============================================================================
# STATE VECTOR SIMULATOR
# ==============================================================================

@dataclass
class StateVector:
    """
    NumPy-based quantum state simulator.

    Attributes:
        n_qubits: Number of qubits in the system
        amplitudes: Complex state vector of size 2^n
    """
    n_qubits: int
    amplitudes: np.ndarray = field(default_factory=lambda: np.array([1.0 + 0.0j]))

    def __post_init__(self):
        if len(self.amplitudes) == 1:
            # Initialize to |0...0⟩ state
            dim = 2 ** self.n_qubits
            self.amplitudes = np.zeros(dim, dtype=complex)
            self.amplitudes[0] = 1.0 + 0.0j
        assert len(self.amplitudes) == 2 ** self.n_qubits, "State dimension mismatch"

    def copy(self) -> 'StateVector':
        """Create a copy of the state vector."""
        return StateVector(self.n_qubits, self.amplitudes.copy())

    def normalize(self) -> None:
        """Normalize the state vector to unit norm."""
        norm = np.linalg.norm(self.amplitudes)
        if norm > 1e-15:
            self.amplitudes /= norm

    def is_valid(self) -> bool:
        """Check if state is properly normalized."""
        norm = np.linalg.norm(self.amplitudes)
        return abs(norm - 1.0) < 1e-10

    def probabilities(self) -> np.ndarray:
        """Return measurement probabilities |⟨x|ψ⟩|²."""
        return np.abs(self.amplitudes) ** 2

    def __repr__(self) -> str:
        probs = self.probabilities()
        non_zero = [(i, p) for i, p in enumerate(probs) if p > 1e-6]
        return f"StateVector({self.n_qubits} qubits, {len(non_zero)} non-zero states)"


# ==============================================================================
# GATE APPLICATION
# ==============================================================================

def _single_qubit_gate_full(gate: np.ndarray, n_qubits: int, target: int) -> np.ndarray:
    """Construct full unitary for single-qubit gate on target qubit."""
    if n_qubits == 1:
        return gate

    # Build full 2^n x 2^n matrix via Kronecker products
    # I ⊗ I ⊗ ... ⊗ G ⊗ ... ⊗ I
    result = np.array([[1.0]])
    for q in range(n_qubits):
        if q == target:
            result = np.kron(result, gate)
        else:
            result = np.kron(result, IDENTITY)
    return result


def _two_qubit_gate_full(gate: np.ndarray, n_qubits: int, control: int, target: int) -> np.ndarray:
    """Construct full unitary for two-qubit gate (e.g., CNOT)."""
    if n_qubits == 2 and control == 0 and target == 1:
        return gate

    # For simplicity, decompose into basis operations
    # This is a simplified version - full decomposition would use tensor products
    result = np.eye(2 ** n_qubits, dtype=complex)

    # Apply CNOT via controlled operations
    for i in range(2 ** n_qubits):
        # Check if control qubit is |1⟩
        if (i >> (n_qubits - 1 - control)) & 1:
            # Flip target qubit
            j = i ^ (1 << (n_qubits - 1 - target))
            result[:, i] = 0
            result[j, i] = 1.0

    return result


def apply_gate(state: StateVector, gate: np.ndarray,
               targets: List[int], control: Optional[int] = None) -> StateVector:
    """
    Apply a quantum gate to the state vector.

    Args:
        state: Current quantum state
        gate: Unitary gate matrix (2x2 for single qubit, 4x4 for two qubit)
        targets: List of target qubits (indices 0 to n_qubits-1)
        control: Optional control qubit for controlled gates

    Returns:
        New StateVector after gate application
    """
    n = state.n_qubits

    if control is not None and len(targets) == 1:
        # Controlled gate (e.g., CNOT)
        full_unitary = _two_qubit_gate_full(gate, n, control, targets[0])
    elif len(targets) == 1:
        # Single qubit gate
        full_unitary = _single_qubit_gate_full(gate, n, targets[0])
    else:
        # Multi-qubit gate (direct application for 2-qubit gates)
        if len(targets) == 2 and gate.shape == (4, 4):
            # Apply 2-qubit gate directly
            new_state = StateVector(n, state.amplitudes.copy())
            # For CNOT-like gates
            ctrl, tgt = targets
            for i in range(2 ** n):
                if (i >> (n - 1 - ctrl)) & 1:  # Control is |1⟩
                    j = i ^ (1 << (n - 1 - tgt))  # Flip target
                    new_state.amplitudes[j] = state.amplitudes[i]
                # If control is |0⟩, state unchanged
            return new_state
        else:
            raise NotImplementedError(f"Gate shape {gate.shape} on {len(targets)} targets")

    new_amplitudes = full_unitary @ state.amplitudes
    return StateVector(n, new_amplitudes)


# ==============================================================================
# COMMON GATES AND ROTATIONS
# ==============================================================================

def apply_hadamard(state: StateVector, target: int) -> StateVector:
    """Apply Hadamard gate to target qubit."""
    return apply_gate(state, HADAMARD, [target])


def apply_pauli_x(state: StateVector, target: int) -> StateVector:
    """Apply X (NOT) gate to target qubit."""
    return apply_gate(state, PAULI_X, [target])


def apply_pauli_z(state: StateVector, target: int) -> StateVector:
    """Apply Z gate to target qubit."""
    return apply_gate(state, PAULI_Z, [target])


def apply_cnot(state: StateVector, control: int, target: int) -> StateVector:
    """Apply CNOT gate with control and target qubits."""
    return apply_gate(state, CNOT, [target], control=control)


def apply_rotation_z(state: StateVector, target: int, theta: float) -> StateVector:
    """Apply RZ(θ) rotation gate."""
    rz = np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)]
    ], dtype=complex)
    return apply_gate(state, rz, [target])


def apply_rotation_y(state: StateVector, target: int, theta: float) -> StateVector:
    """Apply RY(θ) rotation gate."""
    ry = np.array([
        [np.cos(theta / 2), -np.sin(theta / 2)],
        [np.sin(theta / 2), np.cos(theta / 2)]
    ], dtype=complex)
    return apply_gate(state, ry, [target])


# ==============================================================================
# PRE-BUILT CIRCUITS
# ==============================================================================

def create_bell() -> np.ndarray:
    """
    Create Bell state (|00⟩ + |11⟩)/√2.

    Returns:
        State vector amplitudes as complex128 NumPy array.
        Expected: [0.707..., 0, 0, 0.707...]

    Circuit:
        q0: H, CNOT(c)
        q1: CNOT(t)
    """
    state = StateVector(2)  # |00⟩
    state = apply_hadamard(state, 0)  # (|0⟩ + |1⟩)/√2 ⊗ |0⟩
    state = apply_cnot(state, 0, 1)  # (|00⟩ + |11⟩)/√2

    return state.amplitudes


def create_circuit(algo: str, n_qubits: int, **kwargs) -> Dict:
    """
    Build a quantum circuit template for specified algorithm.

    Args:
        algo: Algorithm name - "grover", "vqe", "bell", "ghz"
        n_qubits: Number of qubits
        **kwargs: Algorithm-specific parameters
            - target: Target state for Grover (int)
            - depth: Circuit depth for VQE (int)
            - params: Variational parameters for VQE (array)

    Returns:
        Dictionary with circuit info:
            {"type": str, "n_qubits": int, "gates": List[Dict], "state": StateVector}

    Examples:
        >>> create_circuit("grover", 3, target=5)
        >>> create_circuit("vqe", 2, depth=3, params=np.ones(6))
    """
    circuit = {
        "type": algo,
        "n_qubits": n_qubits,
        "gates": [],
        "state": None
    }

    if n_qubits > 8:
        import warnings
        warnings.warn(f"{n_qubits} qubits may be slow (O(2^{n_qubits}))", RuntimeWarning)

    if algo == "bell":
        if n_qubits != 2:
            raise ValueError("Bell state requires exactly 2 qubits")
        state = StateVector(2)
        circuit["gates"] = [{"gate": "H", "target": 0}, {"gate": "CNOT", "control": 0, "target": 1}]
        circuit["state"] = state

    elif algo == "ghz":
        # GHZ state: (|00...0⟩ + |11...1⟩)/√2
        state = StateVector(n_qubits)
        circuit["gates"].append({"gate": "H", "target": 0})
        state = apply_hadamard(state, 0)
        for i in range(1, n_qubits):
            circuit["gates"].append({"gate": "CNOT", "control": 0, "target": i})
            state = apply_cnot(state, 0, i)
        circuit["state"] = state

    elif algo == "grover":
        # Initialize superposition
        target = kwargs.get("target", 0)
        state = StateVector(n_qubits)
        circuit["gates"].append({"gate": "superposition", "targets": list(range(n_qubits))})
        for q in range(n_qubits):
            state = apply_hadamard(state, q)
        circuit["state"] = state
        circuit["target"] = target

    elif algo == "vqe":
        # VQE ansatz template (hardware-efficient)
        depth = kwargs.get("depth", 3)
        params = kwargs.get("params", None)
        n_params = n_qubits * depth * 2  # RY and RZ per qubit per layer
        if params is None:
            params = np.zeros(n_params)
        circuit["depth"] = depth
        circuit["params"] = params
        circuit["state"] = StateVector(n_qubits)

    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    return circuit


# ==============================================================================
# GROVER'S ALGORITHM
# ==============================================================================

def _grover_oracle(state: StateVector, target: int) -> StateVector:
    """Apply oracle that flips phase of target state |target⟩."""
    new_amps = state.amplitudes.copy()
    new_amps[target] *= -1  # Phase flip
    return StateVector(state.n_qubits, new_amps)


def _grover_diffusion(state: StateVector) -> StateVector:
    """Apply diffusion operator: 2|s⟩⟨s| - I where |s⟩ is uniform superposition."""
    n = state.n_qubits
    # Compute mean of all amplitudes
    mean = np.mean(state.amplitudes)
    # Apply: |ψ'⟩ = 2|s⟩⟨s|ψ⟩ - |ψ⟩ = 2*mean*ones - |ψ⟩
    new_amps = 2 * mean - state.amplitudes
    return StateVector(n, new_amps)


def grover_search(n_qubits: int, target: int,
                  iterations: Optional[int] = None,
                  noise_level: float = 0.0) -> Tuple[StateVector, List[Dict]]:
    """
    Perform Grover's search algorithm.

    Args:
        n_qubits: Number of qubits (search space size = 2^n_qubits)
        target: Target index to search for (0 to 2^n_qubits - 1)
        iterations: Number of Grover iterations (default: optimal ≈ π/4 * sqrt(N))
        noise_level: Depolarizing noise probability (0.0 to 1.0)

    Returns:
        (final_state, history) where history tracks probabilities per iteration

    Examples:
        >>> state, hist = grover_search(3, target=5)
        >>> probs = state.probabilities()
        >>> print(probs[5])  # Should be amplified (> 0.5 for 3 qubits)
    """
    if not 0 <= target < 2 ** n_qubits:
        raise ValueError(f"Target {target} out of range for {n_qubits} qubits")

    # Initialize to uniform superposition
    state = StateVector(n_qubits)
    for q in range(n_qubits):
        state = apply_hadamard(state, q)

    # Optimal iterations: π/4 * sqrt(N)
    if iterations is None:
        iterations = int(np.floor(np.pi / 4 * np.sqrt(2 ** n_qubits)))

    history = []

    for i in range(iterations):
        # Oracle: mark target state
        state = _grover_oracle(state, target)

        # Diffusion: amplify marked state
        state = _grover_diffusion(state)

        # Apply noise if requested
        if noise_level > 0:
            state = noise_model(state, noise_level)

        # Track target probability
        probs = state.probabilities()
        history.append({
            "iteration": i + 1,
            "target_prob": float(probs[target]),
            "entropy": float(-np.sum(probs * np.log(probs + 1e-10)))
        })

    return state, history


# ==============================================================================
# MEASUREMENT
# ==============================================================================

def measure(state: StateVector, shots: int = 1024,
            seed: Optional[int] = None) -> Dict[int, int]:
    """
    Simulate projective measurement in computational basis.

    Args:
        state: Quantum state to measure
        shots: Number of measurement repetitions
        seed: Random seed for reproducibility

    Returns:
        Dictionary mapping outcome (int) to count
        Example: {0: 512, 3: 512} for equal superposition of |00⟩ and |11⟩

    Note:
        Deterministic if state is basis state; stochastic otherwise.
    """
    if seed is not None:
        np.random.seed(seed)

    probs = state.probabilities()
    outcomes = np.random.choice(len(probs), size=shots, p=probs)

    # Count outcomes
    counts = {}
    for o in outcomes:
        counts[o] = counts.get(o, 0) + 1

    return counts


# ==============================================================================
# NOISE MODEL
# ==============================================================================

def noise_model(state: StateVector, p: float = 0.01,
                noise_type: str = "depolarizing") -> StateVector:
    """
    Apply quantum noise to state vector.

    Args:
        state: Input quantum state
        p: Noise probability (0.0 to 1.0)
        noise_type: Type of noise - "depolarizing", "amplitude_damping", "phase_flip"

    Returns:
        Noisy state vector (not re-normalized; call normalize() if needed)

    Examples:
        >>> noisy = noise_model(bell_state, p=0.05)
        >>> noisy.normalize()
    """
    if p <= 0:
        return state.copy()

    new_amps = state.amplitudes.copy()

    if noise_type == "depolarizing":
        # Depolarizing channel: (1-p)|ψ⟩ + p*I/2^n
        # Simplified: mix with maximally mixed state
        uniform = np.ones_like(new_amps) / np.sqrt(len(new_amps))
        new_amps = (1 - p) * new_amps + p * uniform

    elif noise_type == "amplitude_damping":
        # Amplitude damping: energy loss to environment
        # Simplified: decay of |1⟩ components
        damping_factor = np.sqrt(1 - p)
        for i in range(len(new_amps)):
            # Count 1s in binary representation
            num_ones = bin(i).count('1')
            if num_ones > 0:
                new_amps[i] *= damping_factor ** num_ones

    elif noise_type == "phase_flip":
        # Phase flip (dephasing) channel
        # Random Z gates applied with probability p
        for i in range(len(new_amps)):
            if np.random.random() < p:
                # Apply phase based on Hamming weight
                phase = (-1) ** bin(i).count('1')
                new_amps[i] *= phase

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    return StateVector(state.n_qubits, new_amps)


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def binary_to_int(bits: List[int]) -> int:
    """Convert list of bits [b0, b1, ..., bn] to integer."""
    return int(''.join(map(str, bits)), 2)


def int_to_binary(n: int, width: int) -> List[int]:
    """Convert integer to binary representation with fixed width."""
    return [int(c) for c in format(n, f'0{width}b')]


def state_fidelity(state1: StateVector, state2: StateVector) -> float:
    """
    Compute fidelity between two quantum states.

    Fidelity = |⟨ψ1|ψ2⟩|²
    """
    overlap = np.vdot(state1.amplitudes, state2.amplitudes)
    return float(np.abs(overlap) ** 2)


def trace_distance(state1: StateVector, state2: StateVector) -> float:
    """
    Compute trace distance between two pure states.

    T(ρ, σ) = sqrt(1 - |⟨ψ|φ⟩|²) for pure states
    """
    fidelity = state_fidelity(state1, state2)
    return float(np.sqrt(1 - fidelity))


# ==============================================================================
# VISUALIZATION HELPERS
# ==============================================================================

def get_bloch_coordinates(state: StateVector, qubit: int) -> Tuple[float, float, float]:
    """
    Get Bloch sphere coordinates for a single qubit.

    For multi-qubit states, traces out other qubits.

    Returns:
        (x, y, z) coordinates on Bloch sphere
    """
    n = state.n_qubits
    if n == 1:
        reduced = state.amplitudes
    else:
        # Compute reduced density matrix by tracing out other qubits
        dim = 2 ** n
        rho = np.outer(state.amplitudes, np.conj(state.amplitudes))
        reduced = np.zeros((2, 2), dtype=complex)

        for i in range(dim):
            for j in range(dim):
                # Check if all qubits except 'qubit' match
                i_q = (i >> (n - 1 - qubit)) & 1
                j_q = (j >> (n - 1 - qubit)) & 1

                # Trace condition: other qubits must be equal
                i_other = i & ~(1 << (n - 1 - qubit))
                j_other = j & ~(1 << (n - 1 - qubit))
                # Simplified: just extract the 2x2 block
                pass

        # Simplified for single qubit state extraction
        # For a proper implementation, need full partial trace
        amplitudes_0 = state.amplitudes[::2]  # qubit in |0⟩
        amplitudes_1 = state.amplitudes[1::2]  # qubit in |1⟩
        prob_0 = np.sum(np.abs(amplitudes_0) ** 2)
        prob_1 = np.sum(np.abs(amplitudes_1) ** 2)

        # For simplicity, return coordinates based on populations
        # A full implementation would compute off-diagonal elements
        alpha = np.sqrt(prob_0)
        beta = np.sqrt(prob_1)
        reduced = np.array([alpha, beta])

    # Bloch coordinates from single-qubit state α|0⟩ + β|1⟩
    # x = 2*Re(α*β*), y = 2*Im(α*β*), z = |α|² - |β|²
    alpha, beta = reduced[0], reduced[1]
    x = 2 * np.real(alpha * np.conj(beta))
    y = 2 * np.imag(alpha * np.conj(beta))
    z = np.abs(alpha) ** 2 - np.abs(beta) ** 2

    return (float(x), float(y), float(z))
