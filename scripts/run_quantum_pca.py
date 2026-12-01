"""Run a theory-oriented, classical simulation of the QPCA phase mapping."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.neuromargin.quantum_pca import simulate_qpca_phase_mapping


def main():
    source = ROOT / "results/tables/extracted_training_features.csv"
    if not source.exists():
        raise FileNotFoundError("Run scripts/train.py first to create extracted_training_features.csv")
    df = pd.read_csv(source)
    excluded = {"path", "participant", "label"}
    feature_cols = [c for c in df.columns if c not in excluded]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    result = simulate_qpca_phase_mapping(X, top_k=min(10, X.shape[1]))

    out_tables = ROOT / "results/tables"
    out_figures = ROOT / "results/figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    n = len(result["eigenvalues"])
    pd.DataFrame({
        "component": np.arange(1, n + 1),
        "qpca_phase_estimated_eigenvalue": result["eigenvalues"],
        "classical_reference_eigenvalue": result["reference_eigenvalues"],
        "absolute_error": np.abs(result["eigenvalues"] - result["reference_eigenvalues"]),
    }).to_csv(out_tables / "quantum_pca_eigenvalues.csv", index=False)

    scores = result["projections"]
    labels = df["label"].to_numpy()[:len(scores)]
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, name in [(0, "Healthy"), (1, "PD")]:
        mask = labels == label
        ax.scatter(scores[mask, 0], scores[mask, 1], alpha=0.75, label=name)
    ax.set_xlabel("QPCA-simulated component 1")
    ax.set_ylabel("QPCA-simulated component 2")
    ax.set_title("Quantum PCA: classical simulation of phase-derived eigenspace")
    ax.legend(); fig.tight_layout()
    fig.savefig(out_figures / "quantum_pca_projection.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    top = min(15, n)
    idx = np.arange(1, top + 1)
    ax.plot(idx, result["eigenvalues"][:top], marker="o", label="Phase-derived estimate")
    ax.plot(idx, result["reference_eigenvalues"][:top], marker="x", linestyle="--", label="Classical reference")
    ax.set_xlabel("Component rank"); ax.set_ylabel("Normalized eigenvalue")
    ax.set_title("QPCA phase mapping versus classical eigenspectrum")
    ax.legend(); fig.tight_layout()
    fig.savefig(out_figures / "quantum_pca_eigenvalues.png", dpi=180)
    plt.close(fig)

    summary = f"""# Quantum PCA — theory-oriented simulation

## What was implemented
This experiment forms a trace-one covariance density matrix rho from the standardized MDVR-KCL acoustic feature matrix. It then classically evaluates U = exp(i*pi*rho), obtains the unitary eigenphases, and maps phase theta back to an eigenvalue lambda = theta/pi. The resulting eigenvalue spectrum and eigenspace are used for a low-dimensional projection.

## Mathematical interpretation
For a density matrix rho with eigenpairs (lambda_j, |u_j>), the unitary U = exp(i*pi*rho) has the same eigenvectors and eigenvalues exp(i*pi*lambda_j). Thus the phase of the unitary eigenvalue encodes lambda_j. This is the core eigenvalue/phase relationship used to explain Quantum PCA and quantum phase estimation.

## Validation of the simulation
Mean absolute eigenvalue difference from the direct classical eigendecomposition: {result['phase_mapping_mae']:.3e}.
Trace of rho: {result['trace']:.6f}.
Feature dimension: {X.shape[1]}.
Number of recordings used: {X.shape[0]}.

## Important limitation
This is a classical numerical simulation of the mathematical phase mapping. It does not implement a quantum circuit, quantum hardware, density-matrix exponentiation using quantum registers, or quantum phase estimation circuitry. It demonstrates the theory, not a quantum speedup. The QPCA projection is a separate mathematical analysis and is not used to train the primary CVXOPT RBF SVM.
"""
    (ROOT / "docs/QUANTUM_PCA_THEORY.md").write_text(summary, encoding="utf-8")
    print("Quantum PCA theory simulation complete.")
    print(f"Density matrix trace: {result['trace']:.6f}")
    print(f"Mean eigenvalue mapping error: {result['phase_mapping_mae']:.3e}")
    print("This is a classical simulation, not a quantum circuit or speedup.")


if __name__ == "__main__":
    main()
