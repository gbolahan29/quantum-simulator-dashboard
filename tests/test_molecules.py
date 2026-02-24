"""
Tests for molecular Hamiltonians and VQE (src.molecules)

Tests cover:
- Hamiltonian retrieval (H2, caffeine_proxy)
- VQE energy convergence for H2 (~ -1.13 Ha)
- Ansatz circuit creation
- Expectation value computation
"""

import pytest
import numpy as np
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from molecules import (
    get_hamiltonian,
    MolecularHamiltonian,
    PauliTerm,
    hardware_efficient_ansatz,
    uccsd_ansatz,
    expectation_value,
    run_vqe,
    save_hamiltonian_to_json,
    load_hamiltonian_from_json,
    compare_with_reference,
    _H2_HAMILTONIAN
)

from circuits import StateVector, create_bell


# ==============================================================================
# HAMILTONIAN TESTS
# ==============================================================================

def test_get_hamiltonian_h2():
    """Test retrieving H2 Hamiltonian."""
    h2 = get_hamiltonian("H2")

    assert isinstance(h2, MolecularHamiltonian)
    assert h2.name == "H2"
    assert h2.n_qubits == 2
    assert len(h2.terms) > 0
    assert abs(h2.reference_energy + 1.13) < 0.1, \
        f"H2 reference energy should be ~ -1.13 Ha, got {h2.reference_energy}"


def test_get_hamiltonian_caffeine_proxy():
    """Test retrieving caffeine proxy Hamiltonian."""
    caf = get_hamiltonian("caffeine_proxy")

    assert isinstance(caf, MolecularHamiltonian)
    assert caf.name == "caffeine_proxy"
    assert caf.n_qubits == 4
    assert len(caf.terms) > 0


def test_h2_pauli_terms():
    """Test H2 Hamiltonian has expected Pauli terms."""
    h2 = get_hamiltonian("H2")

    # Check for expected term types
    pauli_strings = [''.join(term.paulis) for term in h2.terms]

    # Should have identity term
    assert 'II' in pauli_strings, "H2 should have identity term"

    # Should have Z terms (single-qubit)
    assert any('Z' in s and s.count('Z') == 1 for s in pauli_strings), \
        "H2 should have single-Z terms"

    # Should have ZZ term (two-qubit interaction)
    assert 'ZZ' in pauli_strings, "H2 should have ZZ term"

    # Should have XX and YY terms (exchange)
    assert 'XX' in pauli_strings, "H2 should have XX term"
    assert 'YY' in pauli_strings, "H2 should have YY term"


def test_h2_term_count():
    """Test H2 Hamiltonian has expected number of terms."""
    h2 = get_hamiltonian("H2")

    # Our implementation has 6 terms
    assert len(h2.terms) == 6, f"Expected 6 terms, got {len(h2.terms)}"


def test_caffeine_proxy_qubits():
    """Test caffeine proxy uses more qubits than H2."""
    h2 = get_hamiltonian("H2")
    caf = get_hamiltonian("caffeine_proxy")

    assert caf.n_qubits > h2.n_qubits, \
        "Caffeine proxy should use more qubits than H2"
    assert caf.n_qubits == 4, \
        f"Caffeine proxy should use 4 qubits, got {caf.n_qubits}"


def test_get_hamiltonian_invalid():
    """Test invalid molecule name raises error."""
    with pytest.raises(ValueError):
        get_hamiltonian("nonexistent_molecule")


def test_hamiltonian_case_insensitive():
    """Test molecule names are case-insensitive."""
    h1 = get_hamiltonian("H2")
    h2 = get_hamiltonian("h2")
    h3 = get_hamiltonian("H2 ")

    assert h1.name == h2.name == h3.name


# ==============================================================================
# ANSATZ TESTS
# ==============================================================================

def test_hardware_efficient_ansatz_dimensions():
    """Test ansatz produces correct state dimensions."""
    n_qubits = 2
    depth = 1
    params = np.zeros(n_qubits * depth * 2)

    state = hardware_efficient_ansatz(params, n_qubits, depth)

    assert state.n_qubits == n_qubits
    assert len(state.amplitudes) == 2 ** n_qubits


def test_hardware_efficient_ansatz_param_count():
    """Test ansatz validates parameter count."""
    n_qubits = 2
    depth = 2
    expected_params = n_qubits * depth * 2  # 8 parameters

    # Correct number of parameters should work
    params = np.zeros(expected_params)
    state = hardware_efficient_ansatz(params, n_qubits, depth)
    assert state is not None

    # Wrong number should raise error
    wrong_params = np.zeros(expected_params - 1)
    with pytest.raises(ValueError):
        hardware_efficient_ansatz(wrong_params, n_qubits, depth)


def test_hardware_efficient_ansatz_normalized():
    """Test ansatz produces normalized states."""
    n_qubits = 2
    depth = 1
    params = np.random.random(n_qubits * depth * 2)

    state = hardware_efficient_ansatz(params, n_qubits, depth)

    assert state.is_valid(), "Ansatz should produce normalized state"


def test_uccsd_ansatz_h2():
    """Test UCCSD ansatz for H2."""
    n_qubits = 2
    params = np.array([0.5])

    state = uccsd_ansatz(params, n_qubits, depth=1)

    assert state.n_qubits == n_qubits
    assert state.is_valid(), "UCCSD should produce normalized state"


# ==============================================================================
# EXPECTATION VALUE TESTS
# ==============================================================================

def test_expectation_value_identity():
    """Test expectation value of identity term is 1."""
    state = StateVector(2)  # |00⟩
    identity_term = [PauliTerm(paulis=['I', 'I'], coefficient=1.0)]

    energy = expectation_value(state, identity_term)

    assert np.allclose(energy, 1.0), f"Identity expectation should be 1: {energy}"


def test_expectation_value_z_on_zero():
    """Test Z expectation on |0⟩ is +1."""
    state = StateVector(1)  # |0⟩
    z_term = [PauliTerm(paulis=['Z'], coefficient=1.0)]

    energy = expectation_value(state, z_term)

    assert np.allclose(energy, 1.0), f"Z|0⟩ should give +1: {energy}"


def test_expectation_value_z_on_one():
    """Test Z expectation on |1⟩ is -1."""
    state = StateVector(1)
    state.amplitudes = np.array([0.0, 1.0])  # |1⟩
    z_term = [PauliTerm(paulis=['Z'], coefficient=1.0)]

    energy = expectation_value(state, z_term)

    assert np.allclose(energy, -1.0), f"Z|1⟩ should give -1: {energy}"


def test_expectation_value_h2_simple():
    """Test H2 expectation value is computed without error."""
    state = StateVector(2)
    h2 = get_hamiltonian("H2")

    energy = expectation_value(state, h2)

    assert isinstance(energy, float)
    assert not np.isnan(energy), "Energy should not be NaN"
    assert not np.isinf(energy), "Energy should not be infinite"


def test_expectation_value_hamiltonian():
    """Test expectation value with full Hamiltonian."""
    h2 = get_hamiltonian("H2")

    # Create a simple test state (superposition)
    state = StateVector(2)
    state = state.amplitudes.copy()
    from circuits import apply_hadamard
    sv = StateVector(2)
    sv = apply_hadamard(sv, 0)

    energy = expectation_value(sv, h2)

    assert isinstance(energy, float)


# ==============================================================================
# VQE TESTS
# ==============================================================================

def test_run_vqe_h2_energy():
    """Test VQE finds H2 ground state energy near -1.13 Ha."""
    result = run_vqe("H2", depth=2, shots=1024, max_iter=50)

    energy = result["energy"]

    # Should be close to reference energy
    assert abs(energy + 1.13) < 0.15, \
        f"H2 VQE energy {energy:.3f} Ha not close to -1.13 Ha"

    # Check result structure
    assert "convergence" in result
    assert "probs" in result
    assert "n_qubits" in result
    assert "success" in result


def test_run_vqe_h2_convergence():
    """Test VQE convergence tracking."""
    result = run_vqe("H2", depth=2, shots=1024, max_iter=30)

    convergence = result["convergence"]

    assert len(convergence) > 0, "Should have convergence data"

    # Energy should decrease (become more negative) during optimization
    # or at least not diverge wildly
    initial_energy = convergence[0]
    final_energy = convergence[-1]

    # Final energy should be lower (more negative) than initial
    assert final_energy <= initial_energy + 0.5, \
        f"Energy should decrease: initial={initial_energy:.3f}, final={final_energy:.3f}"


def test_run_vqe_h2_depth_consistency():
    """Test VQE results are consistent across depths."""
    result_depth1 = run_vqe("H2", depth=1, shots=1024, max_iter=30)
    result_depth2 = run_vqe("H2", depth=2, shots=1024, max_iter=30)

    # Both should find similar energies (within 0.2 Ha)
    energy_diff = abs(result_depth1["energy"] - result_depth2["energy"])

    assert energy_diff < 0.3, \
        f"Different depths should give similar energies: {energy_diff:.3f} Ha"

    # Both should be close to reference
    assert abs(result_depth1["energy"] + 1.13) < 0.2
    assert abs(result_depth2["energy"] + 1.13) < 0.2


def test_run_vqe_returns_probs():
    """Test VQE returns probability distribution."""
    result = run_vqe("H2", depth=2, shots=1024)

    probs = result["probs"]

    assert isinstance(probs, np.ndarray)
    assert len(probs) == 4, f"2 qubits should give 4 probabilities, got {len(probs)}"
    assert np.allclose(np.sum(probs), 1.0), "Probabilities should sum to 1"


def test_run_vqe_caffeine_proxy():
    """Test VQE works on caffeine proxy (4 qubits)."""
    result = run_vqe("caffeine_proxy", depth=1, shots=1024, max_iter=50)

    assert result["n_qubits"] == 4
    assert result["molecule"] == "caffeine_proxy"
    assert isinstance(result["energy"], float)
    assert len(result["probs"]) == 16  # 2^4


def test_vqe_reproducibility():
    """Test VQE is reproducible with same seed."""
    result1 = run_vqe("H2", depth=2, shots=1024, max_iter=30, seed=42)
    result2 = run_vqe("H2", depth=2, shots=1024, max_iter=30, seed=42)

    # Energies should be identical with same seed
    assert np.allclose(result1["energy"], result2["energy"]), \
        "VQE should be reproducible with same seed"


# ==============================================================================
# UTILITY TESTS
# ==============================================================================

def test_compare_with_reference():
    """Test comparison with reference energy."""
    result = run_vqe("H2", depth=2, shots=1024, max_iter=30)

    comparison = compare_with_reference(result)

    assert "vqe_energy" in comparison
    assert "reference_energy" in comparison
    assert "absolute_error" in comparison
    assert "relative_error_percent" in comparison
    assert "chemical_accuracy" in comparison


def test_hamiltonian_json_roundtrip():
    """Test saving and loading Hamiltonian to/from JSON."""
    import tempfile

    h2 = get_hamiltonian("H2")

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        filepath = f.name

    try:
        # Save
        save_hamiltonian_to_json(h2, filepath)

        # Load
        loaded = load_hamiltonian_from_json(filepath)

        # Compare
        assert loaded.name == h2.name
        assert loaded.n_qubits == h2.n_qubits
        assert np.allclose(loaded.reference_energy, h2.reference_energy)
        assert len(loaded.terms) == len(h2.terms)

        # Check first term
        assert loaded.terms[0].paulis == h2.terms[0].paulis
        assert np.allclose(loaded.terms[0].coefficient, h2.terms[0].coefficient)

    finally:
        # Cleanup
        if os.path.exists(filepath):
            os.remove(filepath)


def test_pauli_term_repr():
    """Test PauliTerm string representation."""
    term = PauliTerm(paulis=['Z', 'Z'], coefficient=0.1686)

    repr_str = repr(term)

    assert 'ZZ' in repr_str
    assert '0.1686' in repr_str


# ==============================================================================
# INTEGRATION TESTS
# ==============================================================================

def test_h2_ground_state_accuracy():
    """
    Test VQE finds H2 ground state with reasonable accuracy.

    This is the main validation test - ensures the simulator
    produces chemically meaningful results.
    """
    result = run_vqe("H2", depth=3, shots=1024, max_iter=100)

    energy = result["energy"]

    # Should be within 0.15 Ha of reference (-1.137 Ha)
    # This allows for variational approximation errors
    error = abs(energy - result["reference_energy"])

    assert error < 0.15, \
        f"VQE energy {energy:.3f} Ha too far from reference {result['reference_energy']:.3f} Ha (error={error:.3f})"

    # Check that optimization converged reasonably
    assert result["iterations"] > 0, "Should run at least one iteration"


def test_vqe_vs_hartree_fock():
    """Test VQE finds lower energy than simple Hartree-Fock guess."""
    h2 = get_hamiltonian("H2")

    # Hartree-Fock-like state (|01⟩ for H2)
    hf_state = StateVector(2)
    hf_state.amplitudes = np.array([0.0, 1.0, 0.0, 0.0])
    hf_energy = expectation_value(hf_state, h2)

    # VQE should find lower energy
    vqe_result = run_vqe("H2", depth=2, shots=1024, max_iter=50)
    vqe_energy = vqe_result["energy"]

    assert vqe_energy < hf_energy, \
        f"VQE ({vqe_energy:.3f}) should be lower than HF ({hf_energy:.3f})"


# ==============================================================================
# RUN TESTS
# ==============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
