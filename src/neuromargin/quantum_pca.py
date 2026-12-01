"""Theory-oriented Quantum PCA demonstration using a classical simulator.

This module demonstrates the density-matrix and phase-estimation relationship
behind Quantum Principal Component Analysis (QPCA). It constructs the unitary
U = exp(i*pi*rho), where rho is a trace-one feature covariance matrix, and
recovers its eigenvalues from the unitary eigenphases.

IMPORTANT: This is a classical numerical simulation of the mathematical
phase/eigenvalue mapping. It is NOT a quantum circuit, does NOT use quantum
hardware, and does NOT demonstrate a quantum speedup. The underlying matrix
exponential/eigendecomposition are computed classically.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from sklearn.preprocessing import StandardScaler


def build_density_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize feature data and form rho = X.T X / trace(X.T X)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError("QPCA requires a 2D matrix with at least 2 rows and columns.")
    Xs = StandardScaler().fit_transform(X)
    covariance = (Xs.T @ Xs) / (X.shape[0] - 1)
    covariance = (covariance + covariance.T) / 2.0
    trace = float(np.trace(covariance))
    if trace <= 0 or not np.isfinite(trace):
        raise ValueError("Feature covariance has an invalid trace.")
    rho = covariance / trace
    return Xs, covariance, rho


def simulate_qpca_phase_mapping(X: np.ndarray, top_k: int = 10):
    """Classically simulate QPCA's ideal unitary eigenphase mapping.

    For rho with eigenvalues lambda in [0,1], U=exp(i*pi*rho) has eigenphases
    theta=pi*lambda. Therefore lambda=theta/pi=2*phase_fraction, where
    phase_fraction=theta/(2*pi). Eigenvectors of U and rho are shared.
    """
    Xs, covariance, rho = build_density_matrix(X)
    # A classical matrix exponential stands in for the ideal e^(i*pi*rho)
    # operation that a QPCA workflow would access through density-matrix
    # exponentiation (with the required quantum-state copies).
    unitary = expm(1j * np.pi * rho)
    unitary_values, unitary_vectors = np.linalg.eig(unitary)
    angles = np.mod(np.angle(unitary_values), 2.0 * np.pi)
    # Since lambda(rho) is in [0,1], ideal phases lie in [0, pi]. Small
    # negative round-off values wrap near 2*pi; map those numerical zeros back.
    angles = np.where(angles > np.pi + 1e-7, 0.0, angles)
    estimated_eigenvalues = np.clip(angles / np.pi, 0.0, 1.0)
    order = np.argsort(estimated_eigenvalues)[::-1]
    estimated_eigenvalues = estimated_eigenvalues[order]
    eigenvectors = np.real_if_close(unitary_vectors[:, order]).real
    # Normalize eigenvectors to protect against tiny numerical drift.
    eigenvectors /= np.maximum(np.linalg.norm(eigenvectors, axis=0), 1e-15)

    # Classical reference for validation of the simulated phase mapping.
    reference_values, reference_vectors = np.linalg.eigh(rho)
    ref_order = np.argsort(reference_values)[::-1]
    reference_values = reference_values[ref_order]
    reference_vectors = reference_vectors[:, ref_order]

    k = max(1, min(int(top_k), X.shape[1]))
    projections = Xs @ eigenvectors[:, :k]
    explained = estimated_eigenvalues[:k]
    return {
        "standardized_data": Xs,
        "covariance": covariance,
        "density_matrix": rho,
        "unitary": unitary,
        "eigenvalues": estimated_eigenvalues,
        "eigenvectors": eigenvectors,
        "reference_eigenvalues": reference_values,
        "reference_eigenvectors": reference_vectors,
        "projections": projections,
        "top_k": k,
        "trace": float(np.trace(rho)),
        "phase_mapping_mae": float(np.mean(np.abs(estimated_eigenvalues - reference_values))),
        "explained_variance_ratio": explained / max(float(np.sum(estimated_eigenvalues)), 1e-15),
    }
