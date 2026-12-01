# NeuroMargin implementation update

## Added
- Custom binary RBF kernel SVM in `src/neuromargin/cvxopt_svm.py`, solved using CVXOPT's quadratic-programming solver.
- Participant-grouped out-of-fold evaluation of the CVXOPT model.
- Primary deployment model changed to the custom CVXOPT RBF SVM.
- Scikit-learn RBF SVM retained and saved separately as a reference baseline.
- CVXOPT fold diagnostics: support-vector counts, solver iterations and QP objective.
- Theory-oriented QPCA density-matrix/unitary phase-mapping simulation.
- QPCA eigenvalue comparison and projection figures.
- Uploaded-audio waveform, STFT spectrogram and FFT magnitude visualizations in Streamlit.
- Incremental bootstrap fingerprint includes the new SVM and QPCA code.

## Changed
- The app now reports an SVM decision score rather than displaying a probability. The custom SVM does not provide calibrated probabilities.
- Conventional PCA visualization removed from the main training script.
- CG remains a separate numerical-method demonstration.

## Scientific qualification
The QPCA module is a classical simulation of the mathematical phase/eigenvalue relationship. It does not implement a quantum circuit or quantum hardware and does not establish quantum speedup. It is not connected to the primary classifier's training features.

## Validation status
Python syntax compilation and the QPCA simulation were checked in the build environment. CVXOPT is not installed in the build environment and network access prevented installing it here; therefore the custom QP solver could not be executed end-to-end in this environment. The target Windows environment previously showed a cached CVXOPT CPython 3.13 wheel, and the launcher checks/imports CVXOPT before training. The first retraining run on the user's machine must complete successfully before treating the new CVXOPT metrics as verified.
