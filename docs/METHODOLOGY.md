# NeuroMargin methodology (revised)

## Research workflow
The main WAV classification workflow uses the MDVR-KCL corpus. Each recording is decoded, converted to mono when needed, resampled to 16 kHz, and passed through the same feature extractor during both training and inference. The current extractor creates MFCC, delta-MFCC and delta-delta-MFCC statistics, RMS, zero-crossing rate, spectral centroid, bandwidth, rolloff, flatness, YIN pitch statistics, duration and silence fraction. Jitter and shimmer are not currently calculated by this implementation and must not be claimed as extracted features.

## Signal-processing inspection
The dashboard now displays the uploaded recording's time-domain waveform, short-time Fourier transform (STFT) spectrogram and FFT magnitude spectrum. These visualizations are inspection tools; they do not alter the model's feature vector. The feature extraction implementation remains in `src/neuromargin/audio.py`.

## Primary classifier: CVXOPT RBF SVM
The primary classifier is a custom soft-margin RBF kernel SVM. The dual problem is solved using CVXOPT quadratic programming:

Minimize `1/2 alpha^T P alpha - 1^T alpha`, subject to `0 <= alpha_i <= C_i` and `y^T alpha = 0`, where `P_ij = y_i y_j K(x_i, x_j)` and `K(x_i,x_j) = exp(-gamma ||x_i-x_j||^2)`.

The feature scaler is fitted on the training fold only. Class-balanced upper bounds are used for the dual variables. The learned support vectors and intercept define the decision function. The application displays a signed decision score, not a probability; no probability calibration is claimed.

The previous Scikit-learn RBF SVM is retained as a reference baseline, along with Logistic Regression, Random Forest and Extra Trees. The custom CVXOPT SVM is evaluated using the same participant-disjoint fold assignments.

## Validation
`StratifiedGroupKFold` groups recordings by participant so recordings from one person are not split between training and validation. This reduces participant-level leakage. The corpus is small (37 participants), so results remain exploratory and are not evidence of clinical validity or guaranteed generalization.

## Quantum PCA theory component
`src/neuromargin/quantum_pca.py` and `scripts/run_quantum_pca.py` provide a theory-oriented classical simulation of the QPCA density-matrix and eigenphase relationship. Standardized features form a trace-one covariance density matrix `rho`. The script evaluates `U = exp(i*pi*rho)` classically, obtains the unitary eigenphases, and maps phase `theta` to eigenvalue `lambda = theta/pi`. It compares this phase-derived spectrum against direct classical eigendecomposition and creates a projection visualization.

This is NOT a quantum circuit, quantum hardware implementation, physical density-matrix exponentiation, or a quantum speedup demonstration. It is a classical numerical simulation used to explain the mathematical idea behind Quantum PCA and quantum phase estimation. QPCA is a separate mathematical analysis and is not used to train the primary CVXOPT SVM.

## Reduced PCA emphasis and Conjugate Gradient
The conventional PCA plot has been removed from the main training workflow. The Quantum PCA simulation is shown as a separate theory component. Conjugate Gradient remains a separate numerical-method demonstration on a regularized covariance system; it is not the optimizer used by the SVM.

## Limitations
The MDVR-KCL cohort contains 37 participants. Voice recordings are affected by language, speaking task, age, sex, microphone, room acoustics and recording quality. Participant-disjoint validation is stronger than a random recording split but does not replace independent external validation. NeuroMargin is an educational research prototype, not a medical diagnostic or screening device.
