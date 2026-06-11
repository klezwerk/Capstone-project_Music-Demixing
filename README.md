# Music Source Separation using U-Net

A deep-learning project implemented from scratch in PyTorch to separate a music mixture into its individual stems using spectrogram masking and a U-Net architecture.

* 🎤 **Vocals**
* 🥁 **Drums**
* 🎸 **Bass**
* 🎹 **Other Instruments**

---

## Pipeline & Architecture

1. **Mixture Waveform** $\rightarrow$ Short-Time Fourier Transform (STFT)
2. **U-Net Backbone** $\rightarrow$ Encoder-decoder with skip connections to preserve fine spectral details.
3. **Per-Stem Sigmoid Masks** $\rightarrow$ Predicts independent masks for each instrument to capture overlapping audio frequencies.
4. **Inverse STFT (ISTFT)** $\rightarrow$ Reconstructs the isolated output waveforms.

---

## Streamlit Web App

The repository includes an interactive Streamlit application to audibly compare your models built from scratch against state-of-the-art (SOTA) architectures.

To launch the app:
```bash
streamlit run app.py
```
---

## Technical Setup

### Hardware & Optimization
* **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)
* **Speed:** Mixed Precision Training (`torch.amp`)

### Configuration
* **Sample Rate:** 44100 Hz
* **Clip Length:** 7 seconds
* **STFT Params:** `N_FFT = 4096`, `HOP_LENGTH = 1024`
* **Optimizer:** AdamW (Learning Rate: `5e-4`)

---

## Dataset Structure
Designed for MUSDB-style directory layouts:

```text
dataset/
└── Track_Name/
    ├── mixture.wav
    ├── bass.wav
    ├── drums.wav
    ├── vocals.wav
    └── other.wav
```

## License
This project is intended for research and educational purposes.