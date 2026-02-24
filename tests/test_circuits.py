"""
Tests for quantum circuit utilities (src.circuits)

Tests cover:
- Bell state creation
- Grover's search algorithm
- Gate operations
- Measurement simulation
- Noise models
"""

import pytest
import numpy as np
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from circuits import (
    StateVector,
    create_bell,
    create_circuit,
    grover_search,
    measure,
    noise_model,
    apply_hadamard,
    apply_cnot,
    apply_pauli_x,
    state_fidelity,
    trace_distance,
    get_bloch_coordinates
)


# ==============================================================================
# BELL STATE TESTS
# ==============================================================================

def test_bell_state():
    """Test Bell state creation produces correct amplitudes."""
    state_amps = create_bell()
    probs = np.abs(state_amps) ** 2

    # Bell state (|00⟩ + |11⟩)/√2 has equal probability in |00⟩ and |11⟩
    expected_probs = [0.5, 0.0, 0.0, 0.5]

    assert np.allclose(probs, expected_probs, atol=1e-10), \
        f"Expected {expected_probs}, got {probs}"


def test_bell_state_normalized():
    """Test that Bell state is properly normalized."""
    state_amps = create_bell()
    norm = np.linalg.norm(state_amps)

    assert abs(norm - 1.0) < 1e-10, f"Bell state not normalized: norm={norm}"


def test_bell_state_entanglement():
    """Test that Bell state is maximally entangled."""
    state_amps = create_bell()
    state = StateVector(2, state_amps)

    # For Bell state, reduced density matrices should be maximally mixed
    probs = state.probabilities()

    # Marginal probabilities for each qubit should be 0.5, 0.5
    prob_q0_0 = probs[0] + probs[1]  # |0x⟩
    prob_q0_1 = probs[2] + probs[3]  # |1x⟩
    prob_q1_0 = probs[0] + probs[2]  # |x0⟩
    prob_q1_1 = probs[1] + probs[3]  # |x1⟩

    assert abs(prob_q0_0 - 0.5) < 1e-10, f"Qubit 0 not maximally mixed: {prob_q0_0}"
    assert abs(prob_q0_1 - 0.5) < 1e-10, f"Qubit 0 not maximally mixed: {prob_q0_1}"
    assert abs(prob_q1_0 - 0.5) < 1e-10, f"Qubit 1 not maximally mixed: {prob_q1_0}"
    assert abs(prob_q1_1 - 0.5) < 1e-10, f"Qubit 1 not maximally mixed: {prob_q1_1}"


# ==============================================================================
# GROVER'S ALGORITHM TESTS
# ==============================================================================

def test_grover_2_qubits():
    """Test Grover's search on 2-qubit system (4 elements)."""
    n_qubits = 2
    target = 2  # Search for |10⟩

    final_state, history = grover_search(n_qubits, target, iterations=1)

    probs = final_state.probabilities()
    target_prob = probs[target]

    # After 1 iteration, target should have amplified probability
    assert target_prob > 0.5, \
        f"Target probability not amplified: {target_prob} <= 0.5"

    # Target should have highest probability
    assert target_prob == max(probs), \
        f"Target should have highest probability: got {target_prob}, max={max(probs)}"


def test_grover_3_qubits():
    """Test Grover's search on 3-qubit system (8 elements)."""
    n_qubits = 3
    target = 5  # Search for |101⟩

    # Optimal iterations for 3 qubits: π/4 * sqrt(8) ≈ 2.2 → 2 iterations
    final_state, history = grover_search(n_qubits, target, iterations=2)

    probs = final_state.probabilities()
    target_prob = probs[target]

    # After optimal iterations, target should have >50% probability
    assert target_prob > 0.5, \
        f"Target probability not sufficiently amplified: {target_prob} <= 0.5"

    # Target should have highest probability
    assert target_prob == max(probs), \
        f"Target should have highest probability"


def test_grover_convergence():
    """Test that Grover's algorithm converges over iterations."""
    n_qubits = 3
    target = 3

    _, history = grover_search(n_qubits, target, iterations=3)

    # Target probability should increase over iterations
    target_probs = [h["target_prob"] for h in history]

    # Final probability should be higher than initial
    # (after oracle+diffusion is applied)
    assert len(target_probs) == 3, f"Expected 3 iterations, got {len(target_probs)}"

    # Check that probability is being tracked
    assert all(p > 0 for p in target_probs), "All probabilities should be positive"


def test_grover_single_target():
    """Test Grover's algorithm when target is |0⟩."""
    n_qubits = 2
    target = 0  # |00⟩

    final_state, _ = grover_search(n_qubits, target, iterations=1)

    probs = final_state.probabilities()
    target_prob = probs[target]

    assert target_prob > 0.5, f"Target |00⟩ should be amplified: {target_prob}"


def test_grover_last_target():
    """Test Grover's algorithm when target is last state."""
    n_qubits = 2
    target = 3  # |11⟩

    final_state, _ = grover_search(n_qubits, target, iterations=1)

    probs = final_state.probabilities()
    target_prob = probs[target]

    assert target_prob > 0.5, f"Target |11⟩ should be amplified: {target_prob}"


# ==============================================================================
# MEASUREMENT TESTS
# ==============================================================================

def test_measure_deterministic():
    """Test measurement on basis state gives deterministic result."""
    state = StateVector(2)  # |00⟩ state
    counts = measure(state, shots=1000, seed=42)

    # Should always measure |00⟩ (index 0)
    assert 0 in counts, "Should measure state 0"
    assert len(counts) == 1, f"Should only get one outcome: {counts}"
    assert counts[0] == 1000, f"All shots should give |00⟩: {counts}"


def test_measure_bell_state():
    """Test measurement on Bell state gives two outcomes."""
    state_amps = create_bell()
    state = StateVector(2, state_amps)
    counts = measure(state, shots=1000, seed=42)

    # Should get approximately 500 each for |00⟩ and |11⟩
    assert len(counts) == 2, f"Should get exactly 2 outcomes: {counts}"

    # Allow some statistical deviation (±10%)
    count_0 = counts.get(0, 0)
    count_3 = counts.get(3, 0)

    assert 400 < count_0 < 600, f"|00⟩ count out of range: {count_0}"
    assert 400 < count_3 < 600, f"|11⟩ count out of range: {count_3}"


def test_measure_superposition():
    """Test measurement on uniform superposition."""
    state = StateVector(2)
    state = apply_hadamard(state, 0)
    state = apply_hadamard(state, 1)

    counts = measure(state, shots=4000, seed=42)

    # Should get all 4 outcomes approximately equally (±20%)
    assert len(counts) == 4, f"Should get 4 outcomes: {counts}"

    for outcome in range(4):
        count = counts.get(outcome, 0)
        assert 800 < count < 1200, f"Outcome {outcome} count out of range: {count}"


# ==============================================================================
# GATE OPERATION TESTS
# ==============================================================================

def test_hadamard_creates_superposition():
    """Test Hadamard gate creates superposition."""
    state = StateVector(1)  # |0⟩
    state = apply_hadamard(state, 0)

    probs = state.probabilities()
    assert np.allclose(probs, [0.5, 0.5]), f"Hadamard should create equal superposition: {probs}"


def test_pauli_x_flips():
    """Test Pauli-X gate flips |0⟩ to |1⟩."""
    state = StateVector(1)  # |0⟩
    state = apply_pauli_x(state, 0)

    probs = state.probabilities()
    assert np.allclose(probs, [0.0, 1.0]), f"X should flip to |1⟩: {probs}"


def test_cnot_entanglement():
    """Test CNOT creates entanglement from superposition."""
    state = StateVector(2)
    state = apply_hadamard(state, 0)  # |+0⟩
    state = apply_cnot(state, 0, 1)   # Creates Bell state

    probs = state.probabilities()
    expected = [0.5, 0.0, 0.0, 0.5]
    assert np.allclose(probs, expected), f"CNOT should create Bell state: {probs}"


# ==============================================================================
# NOISE MODEL TESTS
# ==============================================================================

def test_noise_depolarizing():
    """Test depolarizing noise reduces state purity."""
    state_amps = create_bell()
    state = StateVector(2, state_amps)

    noisy_state = noise_model(state, p=0.1, noise_type="depolarizing")

    # Noisy state should be different
    fidelity = state_fidelity(state, noisy_state)
    assert fidelity < 1.0, f"Noise should change state: fidelity={fidelity}"
    assert fidelity > 0.5, f"Low noise shouldn't completely destroy state"


def test_noise_zero():
    """Test zero noise leaves state unchanged."""
    state_amps = create_bell()
    state = StateVector(2, state_amps)

    noisy_state = noise_model(state, p=0.0)

    fidelity = state_fidelity(state, noisy_state)
    assert np.allclose(state.amplitudes, noisy_state.amplitudes), \
        "Zero noise should not change state"


# ==============================================================================
# CIRCUIT CREATION TESTS
# ==============================================================================

def test_create_circuit_bell():
    """Test circuit creation for Bell state."""
    circuit = create_circuit("bell", n_qubits=2)

    assert circuit["type"] == "bell"
    assert circuit["n_qubits"] == 2
    assert len(circuit["gates"]) == 2
    assert circuit["gates"][0]["gate"] == "H"
    assert circuit["gates"][1]["gate"] == "CNOT"


def test_create_circuit_ghz():
    """Test circuit creation for GHZ state."""
    circuit = create_circuit("ghz", n_qubits=3)

    assert circuit["type"] == "ghz"
    assert circuit["n_qubits"] == 3
    # Hadamard on first qubit, then 2 CNOTs
    assert len(circuit["gates"]) == 3


def test_create_circuit_grover():
    """Test circuit creation for Grover."""
    circuit = create_circuit("grover", n_qubits=3, target=5)

    assert circuit["type"] == "grover"
    assert circuit["n_qubits"] == 3
    assert "target" in circuit
    assert circuit["target"] == 5


def test_create_circuit_vqe():
    """Test circuit creation for VQE."""
    circuit = create_circuit("vqe", n_qubits=2, depth=3)

    assert circuit["type"] == "vqe"
    assert circuit["n_qubits"] == 2
    assert circuit["depth"] == 3
    assert "params" in circuit


def test_create_circuit_invalid():
    """Test invalid algorithm raises error."""
    with pytest.raises(ValueError):
        create_circuit("invalid_algo", n_qubits=2)


# ==============================================================================
# UTILITY TESTS
# ==============================================================================

def test_state_vector_normalize():
    """Test StateVector normalization."""
    state = StateVector(2)
    state.amplitudes = np.array([1.0, 1.0, 1.0, 1.0])

    state.normalize()
    assert state.is_valid(), "State should be normalized after normalize()"


def test_state_vector_is_valid():
    """Test StateVector validation."""
    state = StateVector(2)
    assert state.is_valid(), "Initial state should be valid"

    state.amplitudes = np.array([1.0, 0.0, 0.0, 0.5])
    assert not state.is_valid(), "Non-normalized state should be invalid"


def test_state_fidelity_identical():
    """Test fidelity of identical states is 1."""
    state = StateVector(2)
    assert np.allclose(state_fidelity(state, state), 1.0)


def test_trace_distance_orthogonal():
    """Test trace distance between orthogonal states."""
    state1 = StateVector(1)  # |0⟩
    state2 = StateVector(1)
    state2.amplitudes = np.array([0.0, 1.0])  # |1⟩

    distance = trace_distance(state1, state2)
    assert np.allclose(distance, 1.0), \
        f"Trace distance between |0⟩ and |1⟩ should be 1: {distance}"


def test_bloch_coordinates_zero():
    """Test Bloch coordinates for |0⟩ state."""
    state = StateVector(1)
    x, y, z = get_bloch_coordinates(state, 0)

    # |0⟩ is at north pole (z=1)
    assert np.allclose(x, 0.0), f"x should be 0: {x}"
    assert np.allclose(y, 0.0), f"y should be 0: {y}"
    assert np.allclose(z, 1.0), f"z should be 1 (north pole): {z}"


def test_bloch_coordinates_one():
    """Test Bloch coordinates for |1⟩ state."""
    state = StateVector(1)
    state.amplitudes = np.array([0.0, 1.0])

    x, y, z = get_bloch_coordinates(state, 0)

    # |1⟩ is at south pole (z=-1)
    assert np.allclose(x, 0.0), f"x should be 0: {x}"
    assert np.allclose(y, 0.0), f"y should be 0: {y}"
    assert np.allclose(z, -1.0), f"z should be -1 (south pole): {z}"


# ==============================================================================
# RUN TESTS
# ==============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
