# Quantum PCA — theory-oriented simulation

## What was implemented
This experiment forms a trace-one covariance density matrix rho from the standardized MDVR-KCL acoustic feature matrix. It then classically evaluates U = exp(i*pi*rho), obtains the unitary eigenphases, and maps phase theta back to an eigenvalue lambda = theta/pi. The resulting eigenvalue spectrum and eigenspace are used for a low-dimensional projection.

## Mathematical interpretation
For a density matrix rho with eigenpairs (lambda_j, |u_j>), the unitary U = exp(i*pi*rho) has the same eigenvectors and eigenvalues exp(i*pi*lambda_j). Thus the phase of the unitary eigenvalue encodes lambda_j. This is the core eigenvalue/phase relationship used to explain Quantum PCA and quantum phase estimation.

## Validation of the simulation
Mean absolute eigenvalue difference from the direct classical eigendecomposition: 7.400e-17.
Trace of rho: 1.000000.
Feature dimension: 143.
Number of recordings used: 72.

## Important limitation
This is a classical numerical simulation of the mathematical phase mapping. It does not implement a quantum circuit, quantum hardware, density-matrix exponentiation using quantum registers, or quantum phase estimation circuitry. It demonstrates the theory, not a quantum speedup. The QPCA projection is a separate mathematical analysis and is not used to train the primary CVXOPT RBF SVM.
