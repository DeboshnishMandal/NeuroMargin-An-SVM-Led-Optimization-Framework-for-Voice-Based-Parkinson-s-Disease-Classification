import numpy as np
from src.neuromargin.cvxopt_svm import rbf_kernel
from src.neuromargin.quantum_pca import simulate_qpca_phase_mapping


def test_rbf_kernel_properties():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    K = rbf_kernel(X, X, gamma=0.5)
    assert K.shape == (3, 3)
    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)
    assert np.all((K >= 0.0) & (K <= 1.0))


def test_qpca_phase_mapping():
    X = np.random.default_rng(42).normal(size=(24, 7))
    result = simulate_qpca_phase_mapping(X, top_k=3)
    assert np.isclose(result["trace"], 1.0)
    assert result["projections"].shape == (24, 3)
    assert result["phase_mapping_mae"] < 1e-8
    assert np.all(result["eigenvalues"] >= -1e-10)
