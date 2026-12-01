from pathlib import Path
import sys, joblib, pandas as pd, numpy as np, streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import librosa
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.neuromargin.audio import inspect_audio

st.set_page_config(page_title="NeuroMargin | Voice Research",page_icon="🧠",layout="wide")
st.title("🧠 NeuroMargin")
st.caption("Voice-based Parkinson's research prototype | Digital signal processing, CVXOPT RBF-SVM and Quantum PCA theory simulation")
model_path=ROOT/"models/voice_model.joblib"
if not model_path.exists():
    st.error("The model has not been trained yet. Close the dashboard and run START_NEUROMARGIN.bat again.")
    st.stop()
bundle=joblib.load(model_path)
model=bundle["model"]; cols=bundle["feature_columns"]
pages=st.tabs(["Voice analysis","Results & metrics","Acoustic features","Methodology & limitations"])
with pages[0]:
    st.subheader("Upload a WAV recording")
    st.write("Upload a clear voice recording. The model accepts mono or stereo WAV and resamples it to 16 kHz mono.")
    audio=st.file_uploader("Choose WAV file",type=["wav"])
    if audio:
        try:
            y,meta,feat=inspect_audio(audio)
            row=pd.DataFrame([feat]).reindex(columns=cols,fill_value=0)
            score=float(model.decision_function(row)[0])
            label=int(model.predict(row)[0])
            st.audio(audio)
            a,b,c=st.columns(3); a.metric("Duration",f"{meta['duration_seconds']} s"); b.metric("Original sample rate",f"{meta['original_sample_rate']} Hz"); c.metric("Model sample rate","16,000 Hz")
            st.divider()
            st.subheader("Experimental model output")
            if label==1: st.error("PD-associated voice pattern")
            else: st.success("Healthy-control-associated voice pattern")
            st.metric("CVXOPT SVM decision score",f"{score:.4f}")
            st.caption("The signed decision score indicates which side of the learned SVM boundary the recording falls on. It is not a probability.")
            st.warning("Research demonstration only. This is not a medical diagnosis or a validated screening test. The training corpus is small (37 participants), and a voice sample can be affected by language, age, sex, microphone, room acoustics, task, and recording quality. An arbitrary WAV may be outside the training distribution.")
            st.subheader("Signal-processing inspection")
            t = np.arange(len(y)) / 16000.0
            wave = go.Figure(); wave.add_trace(go.Scatter(x=t, y=y, mode="lines", name="Amplitude"))
            wave.update_layout(title="Voice waveform", xaxis_title="Time (seconds)", yaxis_title="Normalized amplitude", height=300)
            st.plotly_chart(wave, use_container_width=True)
            spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
            spec_db = librosa.amplitude_to_db(spec, ref=np.max)
            fig, ax = plt.subplots(figsize=(10, 3.5))
            img = ax.imshow(spec_db, origin="lower", aspect="auto", extent=[0, len(y)/16000, 0, 8000], cmap="magma")
            ax.set_title("Short-time Fourier transform spectrogram"); ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Frequency (Hz)")
            fig.colorbar(img, ax=ax, label="Magnitude (dB)"); st.pyplot(fig); plt.close(fig)
            spectrum = np.abs(np.fft.rfft(y)); freqs = np.fft.rfftfreq(len(y), d=1/16000)
            fft_fig = go.Figure(); fft_fig.add_trace(go.Scatter(x=freqs, y=spectrum, mode="lines", name="Magnitude"))
            fft_fig.update_layout(title="FFT magnitude spectrum", xaxis_title="Frequency (Hz)", yaxis_title="Magnitude", height=300)
            st.plotly_chart(fft_fig, use_container_width=True)
            with st.expander("Inspect extracted acoustic features"):
                st.dataframe(pd.DataFrame([feat]).T.rename(columns={0:"value"}),use_container_width=True)
        except Exception as e: st.error(f"Could not analyze this WAV: {e}")
with pages[1]:
    st.subheader("Participant-independent evaluation")
    m=ROOT/"results/tables/model_comparison.csv"
    if m.exists():
        df=pd.read_csv(m); st.dataframe(df,use_container_width=True)
        st.caption("Out-of-fold metrics use participant-grouped splits so recordings from one person do not appear in both training and test folds.")
    else: st.info("Run training first.")
    for fn,cap in [("model_comparison.png","Model comparison"),("confusion_matrix.png","Out-of-fold confusion matrix"),("roc_curve.png","Out-of-fold ROC curve")]:
        p=ROOT/"results/figures"/fn
        if p.exists(): st.image(str(p),caption=cap,use_container_width=True)
with pages[2]:
    st.subheader("Acoustic and mathematical visualizations")
    for fn,cap in [("class_distribution.png","Dataset class distribution"),("feature_importance.png","Random Forest feature importance — secondary analysis"),("cg_convergence.png","Conjugate Gradient convergence — separate numerical demonstration"),("quantum_pca_eigenvalues.png","Quantum PCA theory simulation: phase-derived eigenvalues"),("quantum_pca_projection.png","Quantum PCA theory simulation: feature projection")]:
        p=ROOT/"results/figures"/fn
        if p.exists(): st.image(str(p),caption=cap,use_container_width=True)
    qdoc=ROOT/"docs/QUANTUM_PCA_THEORY.md"
    if qdoc.exists():
        with st.expander("Quantum PCA mathematical notes"):
            st.markdown(qdoc.read_text(encoding="utf-8"))
    p=ROOT/"results/tables/dataset_summary.csv"
    if p.exists(): st.dataframe(pd.read_csv(p),use_container_width=True)
with pages[3]:
    st.subheader("Dataset and method")
    st.markdown("""
**Training corpus:** Mobile Device Voice Recordings at King's College London (MDVR-KCL), Zenodo record 2867216. The corpus contains English read-text and spontaneous-dialogue WAV recordings from 21 healthy controls and 16 participants with Parkinson's disease (37 participants total).

**Pipeline:** audio decoding → mono conversion → 16 kHz resampling → waveform/FFT/spectrogram inspection → MFCC/delta/spectral/pitch feature extraction → standardized CVXOPT RBF-SVM.

**Primary classifier:** A custom soft-margin RBF kernel SVM whose dual quadratic program is solved with CVXOPT. A Scikit-learn RBF SVM is retained as a reference baseline, alongside Logistic Regression, Random Forest and Extra Trees.

**Validation:** StratifiedGroupKFold participant-disjoint out-of-fold evaluation.

**Quantum PCA:** A theory-oriented classical simulation of the density-matrix/unitary phase mapping. It is a separate mathematical investigation, not the deployed classifier, not a quantum circuit, and not evidence of quantum speedup.

**Other mathematics:** Conjugate Gradient remains a separate numerical-method demonstration. Conventional PCA has been removed from the main training workflow.
""")
    st.warning("This is an educational research prototype, not a diagnostic device. Validation on 37 participants does not establish generalization to all populations, languages, recording devices, or speech tasks. Use clinical assessment for health decisions.")
    st.markdown("Dataset citation: Jaeger, H., Trivedi, D., & Stadtschnitzer, M. (2019). MDVR-KCL. Zenodo. https://doi.org/10.5281/zenodo.2867216 (CC BY 4.0).")
