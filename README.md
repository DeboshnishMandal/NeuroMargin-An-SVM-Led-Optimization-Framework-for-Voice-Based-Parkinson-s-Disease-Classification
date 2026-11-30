# NeuroMargin
### An Optimization-Driven Voice-Based Parkinson's Disease Classification Framework

NeuroMargin is an experimental machine learning framework that explores Parkinson's disease classification using voice recordings. It combines digital signal processing, convex optimization, Support Vector Machines, and theoretical Quantum Principal Component Analysis (QPCA).

The project focuses on developing an optimization-driven classification approach using acoustic characteristics extracted from voice recordings.

---

## 1. Project Overview

Parkinson's disease can affect speech production, resulting in changes in vocal characteristics such as pitch, frequency, intensity, and voice stability.

NeuroMargin investigates whether these acoustic variations can be used to distinguish between healthy individuals and individuals with Parkinson's disease.

The framework uses an RBF Support Vector Machine implemented through CVXOPT quadratic programming as its primary classification model.

## 2. Key Features

- **Voice-Based Analysis:** Uses WAV recordings as the primary input modality.
- **Digital Signal Processing:** Waveform analysis, FFT, spectrograms, MFCCs, and acoustic feature extraction.
- **CVXOPT SVM:** Custom RBF-kernel SVM implemented using convex quadratic optimization.
- **SVM Baseline:** Comparison with the Scikit-learn RBF-SVM implementation.
- **Quantum PCA:** Theoretical exploration of quantum-inspired dimensionality reduction using mathematical concepts.
- **Participant-Grouped Validation:** Uses speaker-grouped validation to reduce data leakage.
- **Interactive Dashboard:** Streamlit interface for audio analysis, classification, and visualizations.

## 3. Mathematical Components

### Support Vector Machine (SVM)
The primary classifier uses an RBF kernel to model nonlinear relationships in acoustic feature space.

### Convex Optimization
CVXOPT solves the dual optimization problem:

\[
\max_{\alpha}\sum_i\alpha_i-
\frac{1}{2}\sum_i\sum_j
\alpha_i\alpha_jy_iy_jK(x_i,x_j)
\]

Subject to:

\[
0\leq\alpha_i\leq C
\]

\[
\sum_i\alpha_i y_i=0
\]

### Quantum Principal Component Analysis (QPCA)
QPCA is explored through a theoretical mathematical approach involving density matrices, eigenvalues, and quantum-inspired phase estimation concepts. It is a theoretical component rather than a physical quantum computing implementation.

### Signal Processing
Audio recordings are processed to extract acoustic information, including:
- Mel-Frequency Cepstral Coefficients (MFCCs)
- Frequency-domain characteristics
- Pitch-related features
- Signal energy
- Spectrogram representations

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| CVXOPT | Convex optimization |
| Scikit-learn | Baseline machine learning models |
| Librosa | Audio processing |
| NumPy | Numerical computation |
| SciPy | Scientific computing |
| Matplotlib | Data visualization |
| Streamlit | Interactive dashboard |

## 5. Datasets

The project uses publicly available Parkinson's voice datasets:

- **MDVR-KCL Dataset:** Voice recordings used for audio-based feature extraction and classification.
- **UCI Parkinson's Replicated Acoustic Features Dataset:** Acoustic feature data used for supplementary analysis.

Dataset sources:

- [MDVR-KCL Dataset – Zenodo](https://doi.org/10.5281/zenodo.2867216)
- [UCI Parkinson's Dataset](https://doi.org/10.24432/C5701F)

Please refer to the original dataset sources for their licensing and usage conditions.

## 6. Installation and Execution

### Prerequisites
- Windows 10/11
- Python 3.11 or compatible version supported by the project dependencies
- Git (optional)

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <REPOSITORY_FOLDER>
```

### Run the Project

If using the included launcher:

```bash
START_NEUROMARGIN.bat
```

The launcher is designed to automate environment setup, dependency installation, dataset preparation, and project execution.

The MDVR-KCL dataset requires a one-time download of approximately 600 MB. Once downloaded and extracted, the dataset is reused on subsequent runs.

### Launch the Dashboard Manually

If the environment has already been configured:

```bash
streamlit run app.py
```

*Note: The dashboard command assumes the Streamlit entry-point file is named `app.py`.*

## 7. Project Workflow

1. Load voice recordings.
2. Preprocess audio signals.
3. Extract acoustic features.
4. Analyze signal characteristics through visualizations.
5. Prepare features for classification.
6. Train the CVXOPT-based RBF-SVM.
7. Compare results with the Scikit-learn SVM baseline.
8. Evaluate performance using participant-grouped validation.
9. Display results through the Streamlit dashboard.

## 8. Intended Applications

NeuroMargin demonstrates how mathematical optimization and acoustic signal processing can be applied to biomedical machine learning research.

It provides an experimental platform for studying voice-based classification and comparing optimization-based machine learning approaches.

## 9. Limitations

- Results depend on the quality and size of the available datasets.
- Voice characteristics alone cannot establish a clinical diagnosis.
- QPCA is explored theoretically; no physical quantum computer or quantum speedup is demonstrated.
- The framework is an academic prototype and has not been clinically validated.

**NeuroMargin is intended for educational and research purposes only. It is not a medical diagnostic system.**

---

## 10. Acknowledgements

Developed as an academic project exploring the intersection of mathematical computing, convex optimization, digital signal processing, and machine learning.

**Project:** NeuroMargin  
**Domain:** Machine Learning | Mathematical Optimization | Signal Processing  
**Institution:** Amrita Vishwa Vidyapeetham, Bengaluru
