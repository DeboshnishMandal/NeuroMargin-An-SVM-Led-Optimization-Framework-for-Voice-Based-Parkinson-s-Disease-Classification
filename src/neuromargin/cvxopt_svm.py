"""CVXOPT-based RBF kernel SVM for NeuroMargin.

This module solves the soft-margin SVM dual as a convex quadratic program.
It is deliberately independent of scikit-learn's SVC implementation so the
optimization formulation is explicit and inspectable for the project.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    """Compute K(x, y) = exp(-gamma * ||x-y||^2)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    x2 = np.sum(X * X, axis=1)[:, None]
    y2 = np.sum(Y * Y, axis=1)[None, :]
    d2 = np.maximum(x2 + y2 - 2.0 * (X @ Y.T), 0.0)
    return np.exp(-float(gamma) * d2)


class CVXOPTRBFSVM:
    """Binary RBF SVM solved with CVXOPT quadratic programming.

    Input labels may be encoded as {0, 1} or {-1, +1}. The classifier exposes
    decision_function and predict, but intentionally does not expose
    predict_proba: the raw SVM margin is not a calibrated probability.
    """

    def __init__(self, C: float = 1.0, gamma: float | str = "scale",
                 class_weight: str | None = "balanced", support_tol: float = 1e-6):
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.support_tol = support_tol

    def fit(self, X, y):
        try:
            from cvxopt import matrix, solvers
        except ImportError as exc:
            raise ImportError(
                "CVXOPT is required for the custom SVM. Install it with: "
                "python -m pip install cvxopt"
            ) from exc

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be a 2D matrix with one label per row.")
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("CVXOPTRBFSVM currently supports binary classification only.")
        self.classes_ = classes
        y_signed = np.where(y == classes[1], 1.0, -1.0)
        self.n_features_in_ = X.shape[1]
        self.X_fit_ = X.copy()
        self.y_signed_ = y_signed

        if self.gamma == "scale":
            variance = float(np.var(X))
            gamma = 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
        elif self.gamma == "auto":
            gamma = 1.0 / X.shape[1]
        else:
            gamma = float(self.gamma)
        if gamma <= 0:
            raise ValueError("gamma must be positive.")
        self.gamma_ = gamma

        K = rbf_kernel(X, X, gamma)
        # Dual: minimize 1/2 alpha' P alpha - 1' alpha
        # s.t. 0 <= alpha_i <= C_i and y' alpha = 0.
        P = np.outer(y_signed, y_signed) * K
        P = (P + P.T) / 2.0
        P += np.eye(P.shape[0]) * 1e-10  # numerical regularization
        q = -np.ones(len(y_signed))
        n = len(y_signed)
        I = np.eye(n)
        G = np.vstack((-I, I))
        if self.class_weight == "balanced":
            counts = {c: int(np.sum(y == c)) for c in classes}
            upper = np.array([self.C * len(y) / (2.0 * counts[label]) for label in y])
        else:
            upper = np.full(n, float(self.C))
        h = np.concatenate((np.zeros(n), upper))
        A = y_signed.reshape(1, -1)
        b_eq = np.array([0.0])

        solvers.options["show_progress"] = False
        solvers.options["maxiters"] = 300
        sol = solvers.qp(
            matrix(P, tc="d"), matrix(q, tc="d"),
            matrix(G, tc="d"), matrix(h, tc="d"),
            matrix(A, tc="d"), matrix(b_eq, tc="d")
        )
        if sol["status"] != "optimal":
            raise RuntimeError(f"CVXOPT SVM QP did not converge: {sol['status']}")

        alpha = np.asarray(sol["x"]).reshape(-1)
        self.dual_coef_all_ = alpha * y_signed
        self.alpha_ = alpha
        self.support_ = np.flatnonzero(alpha > self.support_tol)
        if len(self.support_) == 0:
            raise RuntimeError("The QP returned no support vectors.")
        self.support_vectors_ = X[self.support_]
        self.support_labels_ = y_signed[self.support_]
        self.support_dual_ = alpha[self.support_]
        self.upper_bounds_ = upper
        self.upper_support_ = np.flatnonzero(alpha >= upper - 1e-5)
        self.objective_value_ = float(sol["primal objective"])
        self.qp_status_ = sol["status"]
        self.iterations_ = int(sol.get("iterations", 0))

        # Recover b from free support vectors where 0 < alpha_i < C_i.
        free = (alpha > self.support_tol) & (alpha < upper - 1e-5)
        if np.any(free):
            idx = np.flatnonzero(free)
        else:
            idx = self.support_
        decision_without_b = (self.dual_coef_all_[None, :] @ K[:, idx]).reshape(-1)
        self.intercept_ = float(np.mean(y_signed[idx] - decision_without_b))
        self.n_support_ = np.array([np.sum(y_signed[self.support_] == -1),
                                    np.sum(y_signed[self.support_] == 1)], dtype=int)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        K = rbf_kernel(X, self.X_fit_, self.gamma_)
        return K @ self.dual_coef_all_ + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return np.where(scores >= 0, self.classes_[1], self.classes_[0])


class ScaledCVXOPTRBFSVM:
    """Train-fold-only standardization wrapped around CVXOPTRBFSVM."""

    def __init__(self, C: float = 1.0, gamma: float | str = "scale",
                 class_weight: str | None = "balanced"):
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight

    def fit(self, X, y):
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(np.asarray(X, dtype=np.float64))
        self.model_ = CVXOPTRBFSVM(C=self.C, gamma=self.gamma,
                                   class_weight=self.class_weight).fit(Xs, y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def decision_function(self, X):
        return self.model_.decision_function(self.scaler_.transform(X))

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(X))
