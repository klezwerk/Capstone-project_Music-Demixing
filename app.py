#!/usr/bin/env python
# streamlit run app.py
"""Music Demixer — redesigned UI.

Left-hand sidebar lists "blocks" (Music Demixing is the first one).
Selecting a block opens its page on the right. The Music Demixing page lets you
upload a song, pick one or more models, run separation, and for every model
shows a panel with the stems as uniform gold rectangles, each with a waveform,
a rotary volume knob (circular drag) and a mute button.
"""

import base64
import io
import json
import os
import tempfile
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchaudio

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Model architectures (preserved)
# ──────────────────────────────────────────────────────────────────────────────


class TinyOneMaskInference(nn.Module):
    def __init__(self, num_features, hidden_size=96, num_layers=2, dropout=0.2):
        super().__init__()
        self.num_features = num_features
        self.input_norm = nn.LayerNorm(num_features)
        self.rnn = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.mask_head = nn.Sequential(
            nn.Linear(hidden_size * 2, num_features),
            nn.Sigmoid(),
        )

    def forward(self, mix_mag):
        x = torch.log1p(mix_mag)
        x = self.input_norm(x)
        x, _ = self.rnn(x)
        mask = self.mask_head(x)
        estimates = mix_mag * mask
        return {"mask": mask, "estimates": estimates}


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class LightweightUNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=2, base_channels=16):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16)
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base_channels * 16, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.final = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        import torch.nn.functional as F
        orig_freq, orig_time = x.shape[-2], x.shape[-1]
        pad_freq = (16 - orig_freq % 16) % 16
        pad_time = (16 - orig_time % 16) % 16
        x = F.pad(x, (0, pad_time, 0, pad_freq))
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        mask = torch.sigmoid(self.final(d1))
        return mask[..., :orig_freq, :orig_time]


class MultiStemUNet(nn.Module):
    """4-stem U-Net: input [B,2,F,T], output masks [B,n_stems,2,F,T] via softmax over stems."""

    def __init__(self, in_channels=2, n_stems=4, audio_channels=2, base_channels=16):
        super().__init__()
        self.n_stems = n_stems
        self.audio_channels = audio_channels
        out_channels = n_stems * audio_channels
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16)
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base_channels * 16, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.final = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        import torch.nn.functional as F
        B = x.shape[0]
        orig_freq, orig_time = x.shape[-2], x.shape[-1]
        pad_freq = (16 - orig_freq % 16) % 16
        pad_time = (16 - orig_time % 16) % 16
        x = F.pad(x, (0, pad_time, 0, pad_freq))
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        logits = self.final(d1)[..., :orig_freq, :orig_time]
        logits = logits.view(B, self.n_stems, self.audio_channels, orig_freq, orig_time)
        return torch.softmax(logits, dim=1)  # masks sum to 1 across stems


os.environ.setdefault("TORCH_HOME", "./models")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


# ──────────────────────────────────────────────────────────────────────────────
# Catalog
# ──────────────────────────────────────────────────────────────────────────────


MODEL_CATALOG = {
    "htdemucs": {
        "display":     "HTDemucs",
        "stems":       4,
        "sdr":         "~9.0 dB",
        "description": (
            "Hybrid Transformer Demucs — the standard 4-stem separator trained on MUSDB18-HQ. "
            "Combines a time-domain waveform branch with a spectrogram branch inside a "
            "Transformer encoder. Strong, well-rounded performance across most genres with a "
            "good balance of speed and quality."
        ),
        "paper":     "Défossez et al. (2022) · Hybrid Transformers for Music Source Separation",
        "paper_url": "https://arxiv.org/abs/2211.00847",
        "best_for":  ["rock", "general"],
    },
    "htdemucs_ft": {
        "display":     "HTDemucs Fine-Tuned",
        "stems":       4,
        "sdr":         "~9.4 dB",
        "description": (
            "Fine-tuned version of HTDemucs with additional training on high-quality stems. "
            "Noticeably cleaner vocals and bass separation — the recommended choice for pop, "
            "hip-hop, acoustic, and classical recordings where clean vocal isolation matters. "
            "Slightly slower than the base model."
        ),
        "paper":     "Défossez et al. (2022) · Hybrid Transformers for Music Source Separation",
        "paper_url": "https://arxiv.org/abs/2211.08553",
        "best_for":  ["pop", "hiphop", "acoustic", "jazz", "classical"],
    },
    "htdemucs_6s": {
        "display":     "HTDemucs 6-Stem",
        "stems":       6,
        "sdr":         "~8.5 dB",
        "description": (
            "6-stem variant of HTDemucs that additionally isolates guitar and piano on top of "
            "the standard four stems. Ideal for band recordings, jazz, and classical "
            "arrangements where individual instrument access is important. "
            "Heavier than the 4-stem models."
        ),
        "paper":     "Défossez et al. (2022) · Hybrid Transformers for Music Source Separation",
        "paper_url": "https://arxiv.org/abs/2211.00847",
        "best_for":  ["rock", "jazz", "classical", "general"],
    },
    "mdx_extra": {
        "display":     "MDX-Net Extra",
        "stems":       4,
        "sdr":         "~9.2 dB",
        "description": (
            "Winner of the Sony Music Demixing Challenge 2021. Based on a U-Net architecture "
            "that operates on complex spectrograms (STFT). Excels at electronic and "
            "heavily produced music with clean, precise spectral separation. "
            "Can struggle with live or heavily distorted recordings."
        ),
        "paper":     "Takahashi & Mitsufuji (2021) · D3Net for Music Source Separation",
        "paper_url": "https://arxiv.org/abs/2010.01733",
        "best_for":  ["electronic"],
    },
    "bs_roformer": {
        "display":     "BS-RoFormer",
        "stems":       2,
        "sdr":         "~12.97 dB (vocals)",
        "description": (
            "Band-Split RoPE Transformer — the current state-of-the-art for vocal isolation. "
            "Uses Rotary Position Embeddings (RoPE) inside a band-split framework to capture "
            "both local and global spectral-temporal structure. Dramatically outperforms all "
            "other models on vocal SDR (~13 dB vs ~8–9 dB for HTDemucs). "
            "Outputs vocals + instrumental. "
            "Requires: pip install \"audio-separator[cpu]\""
        ),
        "paper":     "Wang et al. (2023) · Music Source Separation with Band-split RoPE Transformer",
        "paper_url": "https://arxiv.org/abs/2309.02612",
        "best_for":  ["pop", "hiphop", "acoustic", "jazz", "classical", "rock", "electronic", "general"],
        "backend":   "audio_separator",
    },
    "unet_nilody_finetuned": {
        "display":     "UNet Nilody-model 2-stem",
        "stems":       2,
        "sdr":         "~7.0 dB (in-house)",
        "description": (
            "Fine-tuned version of the Lightweight UNet vocal model, trained with "
            "cross-track random remixing (70% probability) — vocals from one song combined "
            "with accompaniment from a different song — plus channel swap and polarity flip. "
            "Mean SI-SDR improvement: ~12.5 dB on held-out test set. "
            "Outputs vocals + instrumental."
        ),
        "paper":     "neuefische Capstone · LightweightUNet x-track fine-tune (2024)",
        "paper_url": "https://github.com/AIcrowd/music-demixing-challenge-starter-kit",
        "best_for":  [],
        "backend":   "lightweight_unet_finetuned",
    },
    "multi_stem_unet_nilody": {
        "display":     "UNet Nilody-model 4-stem",
        "stems":       4,
        "sdr":         "~6.0 dB (in-house)",
        "description": (
            "A compact 4-stem U-Net trained in-house from scratch on MoisesDB. "
            "Predicts soft masks for bass, drums, vocals, and other simultaneously via softmax, "
            "so masks sum to 1 at every time-frequency bin. "
            "Uses overlap-add chunked inference to handle full-length tracks."
        ),
        "paper":     "neuefische Capstone · MultiStemUNet (2024)",
        "paper_url": "https://github.com/AIcrowd/music-demixing-challenge-starter-kit",
        "best_for":  [],
        "backend":   "multi_stem_unet",
    },
}


# Icon for every possible stem name (background colour is uniform gold for all)
# Fallback waveform amplitudes (0.0–1.0) used before an audio file is uploaded
_WAVEFORM_BARS = [
    0.32, 0.48, 0.71, 0.55, 0.90, 0.42, 0.68, 0.95, 0.45, 0.28,
    0.65, 0.85, 0.35, 0.72, 0.50, 0.92, 0.30, 0.60, 0.80, 0.44,
    0.70, 0.55, 0.88, 0.40, 0.65, 0.92, 0.32, 0.70, 0.48, 0.78,
    0.60, 0.42, 0.74, 0.52, 0.84, 0.28, 0.65, 0.90, 0.50, 0.70,
    0.38, 0.62, 0.80, 0.45, 0.75, 0.55, 0.88, 0.32, 0.68, 0.92,
    0.48, 0.70, 0.40, 0.82, 0.58, 0.72, 0.35, 0.90, 0.50, 0.65,
]

STEM_ICONS = {
    "drums":        "🥁",
    "bass":         "🎸",
    "guitar":       "🎸",
    "piano":        "🎹",
    "other":        "🎼",
    "vocals":       "🎤",
    "instrumental": "🎶",
}


def model_stem_names(model_name: str) -> list:
    if model_name == "htdemucs_6s":
        return ["drums", "bass", "other", "vocals", "guitar", "piano"]
    return ["drums", "bass", "other", "vocals"]


def order_display_stems(display: dict) -> dict:
    preferred_order = ["drums", "bass", "guitar", "piano", "other", "instrumental", "vocals"]
    return {name: display[name] for name in preferred_order if name in display}


# ──────────────────────────────────────────────────────────────────────────────
# Model loading (cached)
# ──────────────────────────────────────────────────────────────────────────────


@st.cache_resource(show_spinner="Loading model…")
def get_model(model_name: str):
    from demucs.pretrained import get_model as _get
    device = "cuda" if torch.cuda.is_available() else "cpu"
    last_exc = None
    for attempt in range(4):
        try:
            model = _get(model_name)
            model.to(device)
            model.eval()
            return model, device
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2 ** attempt)  # 1s, 2s, 4s
    raise last_exc


@st.cache_resource(show_spinner="Loading Lightweight UNet…")
def get_lightweight_unet_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(
        os.path.dirname(__file__), "own_trained_models_checkpoints", "checkpoints",
        "lightweight_unet_vocals_3rd_try.pt",
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    base_channels = cfg.get("base_channels") or ckpt.get("base_channels", 16)
    n_fft       = cfg.get("n_fft")       or ckpt.get("n_fft", 2048)
    hop_length  = cfg.get("hop_length")  or ckpt.get("hop_length", 512)
    sample_rate = cfg.get("sample_rate") or ckpt.get("sample_rate", 44100)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "model_state" in ckpt:
        state_dict = ckpt["model_state"]
    else:
        state_dict = ckpt
    model = LightweightUNet(base_channels=base_channels)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device, n_fft, hop_length, sample_rate


@st.cache_resource(show_spinner="Loading UNet Nilody fine-tuned…")
def get_lightweight_unet_finetuned_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(
        os.path.dirname(__file__), "own_trained_models_checkpoints", "checkpoints",
        "lightweight_unet_vocals_6th_try_xtrack_remix.pt",
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_channels = ckpt.get("base_channels", 24)
    n_fft         = ckpt.get("n_fft", 1024)
    hop_length    = ckpt.get("hop_length", 256)
    sample_rate   = ckpt.get("sample_rate", 22050)
    model = LightweightUNet(base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, n_fft, hop_length, sample_rate


@st.cache_resource(show_spinner="Loading Multi-Stem UNet…")
def get_multi_stem_unet_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(
        os.path.dirname(__file__), "own_trained_models_checkpoints", "checkpoints",
        "lightweight_unet_4_stem_2nd_try.pt",
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_channels = ckpt.get("base_channels", 16)
    n_fft         = ckpt.get("n_fft", 1024)
    hop_length    = ckpt.get("hop_length", 256)
    sample_rate   = ckpt.get("sample_rate", 22050)
    clip_seconds  = ckpt.get("clip_seconds", 6)
    stems         = ckpt.get("stems", ["bass", "drums", "vocals", "other"])
    model = MultiStemUNet(in_channels=2, n_stems=len(stems), audio_channels=2,
                          base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, n_fft, hop_length, sample_rate, clip_seconds, stems


@st.cache_resource(show_spinner="Loading Multi-Stem UNet (2nd try)…")
def get_multi_stem_unet_model_v2():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(
        os.path.dirname(__file__), "own_trained_models_checkpoints", "checkpoints",
        "lightweight_unet_4_stem_2nd_try.pt",
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_channels = ckpt.get("base_channels", 16)
    n_fft         = ckpt.get("n_fft", 1024)
    hop_length    = ckpt.get("hop_length", 256)
    sample_rate   = ckpt.get("sample_rate", 22050)
    clip_seconds  = ckpt.get("clip_seconds", 6)
    stems         = ckpt.get("stems", ["bass", "drums", "vocals", "other"])
    model = MultiStemUNet(in_channels=2, n_stems=len(stems), audio_channels=2,
                          base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, n_fft, hop_length, sample_rate, clip_seconds, stems


@st.cache_resource(show_spinner="Loading BS-RoFormer…")
def get_bsroformer_separator():
    try:
        from audio_separator.separator import Separator
    except ImportError:
        raise ImportError(
            "audio-separator is not installed. "
            "Run: pip install \"audio-separator[cpu]\""
        )
    sep = Separator(
        model_file_dir=os.path.join(os.path.dirname(__file__), "models", "audio-separator"),
        output_format="WAV",
        use_autocast=torch.cuda.is_available(),
    )
    sep.load_model("model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    return sep


# ──────────────────────────────────────────────────────────────────────────────
# Audio loading + separation backends
# ──────────────────────────────────────────────────────────────────────────────


def load_audio_from_bytes(data: bytes, suffix: str):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp = f.name
    try:
        wav, sr = torchaudio.load(tmp)
        return wav.float(), sr
    except Exception:
        pass
    try:
        wav, sr = torchaudio.load(tmp, backend="ffmpeg")
        return wav.float(), sr
    except Exception:
        pass
    try:
        import librosa
        audio, sr = librosa.load(tmp, sr=None, mono=False)
        if audio.ndim == 1:
            audio = audio[None, :]
        return torch.tensor(audio, dtype=torch.float32), sr
    except Exception as e:
        raise RuntimeError(f"Could not load audio.\n{e}") from e
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _separate_demucs(file_bytes: bytes, filename: str, model_name: str):
    from demucs.apply import apply_model
    m, device = get_model(model_name)
    wav, sr = load_audio_from_bytes(file_bytes, Path(filename).suffix)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != m.samplerate:
        wav = torchaudio.functional.resample(wav, sr, m.samplerate)
    wav = wav.unsqueeze(0).to(device)
    with torch.no_grad():
        sources = apply_model(m, wav, split=True, shifts=1, progress=False)[0]
    source_names = list(getattr(m, "sources", model_stem_names(model_name)))
    raw = {name: sources[i].cpu().numpy()
           for i, name in enumerate(source_names)}
    return raw, m.samplerate


def _separate_bsroformer(file_bytes: bytes, filename: str):
    import soundfile as sf
    sep = get_bsroformer_separator()
    with tempfile.TemporaryDirectory() as tmp_in, \
         tempfile.TemporaryDirectory() as tmp_out:
        input_path = os.path.join(tmp_in, Path(filename).name)
        with open(input_path, "wb") as f:
            f.write(file_bytes)
        sep.output_dir = tmp_out
        outputs = sep.separate(input_path)
        vocals_path = next(p for p in outputs if "Vocals" in os.path.basename(p))
        inst_path   = next(p for p in outputs if "Instrumental" in os.path.basename(p))
        vocals_np, sr = sf.read(vocals_path, dtype="float32")
        inst_np,   _  = sf.read(inst_path,   dtype="float32")

    def to_stereo(a: np.ndarray) -> np.ndarray:
        if a.ndim == 1:
            return np.stack([a, a])
        return a.T

    return {"instrumental": to_stereo(inst_np), "vocals": to_stereo(vocals_np)}, sr


def _separate_lightweight_unet(file_bytes: bytes, filename: str):
    model, device, n_fft, hop_length, target_sr = get_lightweight_unet_model()
    return _run_unet_2stem(model, device, n_fft, hop_length, target_sr, file_bytes, filename)


def _separate_lightweight_unet_finetuned(file_bytes: bytes, filename: str):
    model, device, n_fft, hop_length, target_sr = get_lightweight_unet_finetuned_model()
    return _run_unet_2stem(model, device, n_fft, hop_length, target_sr, file_bytes, filename)


def _run_unet_2stem(model, device, n_fft, hop_length, target_sr, file_bytes, filename):
    wav, sr = load_audio_from_bytes(file_bytes, Path(filename).suffix)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    window = torch.hann_window(n_fft)
    specs, mags = [], []
    for ch in range(2):
        spec = torch.stft(wav[ch], n_fft=n_fft, hop_length=hop_length,
                          window=window, return_complex=True)
        specs.append(spec)
        mags.append(spec.abs())
    mag_input = torch.stack(mags, dim=0).unsqueeze(0).to(device)
    with torch.no_grad():
        mask = model(mag_input).squeeze(0).cpu()
    vocals_channels = []
    for ch in range(2):
        vocal_mag = mask[ch] * mags[ch]
        phase = torch.exp(1j * torch.angle(specs[ch]))
        vocal_wav = torch.istft(vocal_mag * phase, n_fft=n_fft, hop_length=hop_length,
                                window=window, length=wav.shape[1])
        vocals_channels.append(vocal_wav)
    vocals_np = np.clip(torch.stack(vocals_channels).numpy(), -1.0, 1.0)
    instrumental_np = wav.numpy() - vocals_np
    return {"vocals": vocals_np, "instrumental": instrumental_np}, sr


def _run_multi_stem_unet(loader, file_bytes, filename):
    model, device, n_fft, hop_length, target_sr, clip_seconds, stems = loader()
    wav, sr = load_audio_from_bytes(file_bytes, Path(filename).suffix)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    mixture = wav.numpy()
    window = torch.hann_window(n_fft)
    chunk_samples = int(clip_seconds * sr)
    hop_samples   = chunk_samples // 2
    n_samples     = mixture.shape[-1]
    n_stems       = len(stems)
    output = np.zeros((n_stems, 2, n_samples), dtype=np.float32)
    weight = np.zeros(n_samples, dtype=np.float32)
    starts = list(range(0, max(1, n_samples - chunk_samples + 1), hop_samples))
    if not starts or starts[-1] + chunk_samples < n_samples:
        starts.append(max(0, n_samples - chunk_samples))
    for start in starts:
        chunk = mixture[:, start:start + chunk_samples]
        orig_len = chunk.shape[-1]
        if orig_len < chunk_samples:
            chunk = np.pad(chunk, ((0, 0), (0, chunk_samples - orig_len)))
        chunk_t = torch.from_numpy(chunk)
        specs, mags = [], []
        for ch in range(2):
            spec = torch.stft(chunk_t[ch], n_fft=n_fft, hop_length=hop_length,
                              window=window, return_complex=True)
            specs.append(spec)
            mags.append(spec.abs())
        mag_input = torch.stack(mags, dim=0).unsqueeze(0).to(device)
        with torch.no_grad():
            masks = model(mag_input).squeeze(0).cpu()
        for s in range(n_stems):
            stem_channels = []
            for ch in range(2):
                stem_mag = masks[s, ch] * mags[ch]
                phase = torch.exp(1j * torch.angle(specs[ch]))
                stem_wav = torch.istft(stem_mag * phase, n_fft=n_fft, hop_length=hop_length,
                                       window=window, length=chunk_samples)
                stem_channels.append(stem_wav.numpy())
            output[s, :, start:start + orig_len] += np.stack(stem_channels)[:, :orig_len]
        weight[start:start + orig_len] += 1.0
    weight = np.maximum(weight, 1e-8)
    output = np.clip(output / weight[None, None, :], -1.0, 1.0)
    return {stem: output[i] for i, stem in enumerate(stems)}, sr


def _separate_multi_stem_unet(file_bytes, filename):
    return _run_multi_stem_unet(get_multi_stem_unet_model, file_bytes, filename)


def _separate_multi_stem_unet_v2(file_bytes, filename):
    return _run_multi_stem_unet(get_multi_stem_unet_model_v2, file_bytes, filename)


def run_separation(file_bytes: bytes, filename: str, model_name: str):
    backend = MODEL_CATALOG[model_name].get("backend")
    if backend == "audio_separator":
        return _separate_bsroformer(file_bytes, filename)
    if backend == "lightweight_unet":
        return _separate_lightweight_unet(file_bytes, filename)
    if backend == "lightweight_unet_finetuned":
        return _separate_lightweight_unet_finetuned(file_bytes, filename)
    if backend == "multi_stem_unet":
        return _separate_multi_stem_unet(file_bytes, filename)
    if backend == "multi_stem_unet_v2":
        return _separate_multi_stem_unet_v2(file_bytes, filename)
    return _separate_demucs(file_bytes, filename, model_name)


# ──────────────────────────────────────────────────────────────────────────────
# Audio encoding
# ──────────────────────────────────────────────────────────────────────────────


def _to_mp3_bytes(audio: np.ndarray, sr: int) -> bytes:
    import lameenc
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    enc = lameenc.Encoder()
    enc.set_bit_rate(128)
    enc.set_in_sample_rate(sr)
    enc.set_channels(2)
    enc.set_quality(2)
    mp3 = enc.encode(pcm.T.tobytes())
    mp3 += enc.flush()
    return bytes(mp3)


@st.cache_data(show_spinner=False)
def get_audio_duration(file_bytes: bytes, suffix: str) -> float:
    wav, sr = load_audio_from_bytes(file_bytes, suffix)
    return wav.shape[1] / sr


@st.cache_data(show_spinner=False)
def get_waveform_bars(file_bytes: bytes, suffix: str, n_points: int = 300) -> list:
    """Return n_points contrast-enhanced amplitudes (0.0–1.0) from a short excerpt."""
    wav, _ = load_audio_from_bytes(file_bytes, suffix)
    mono = wav.mean(dim=0).abs().numpy()
    # Zoom in: spread first quarter of the song across all n_points for more visible detail
    excerpt = mono[: max(1, len(mono) // 4)]
    chunk = max(1, len(excerpt) // n_points)
    points = [float(excerpt[i * chunk: (i + 1) * chunk].max()) for i in range(n_points)]
    lo, hi = min(points), max(points) or 1.0
    points = [(v - lo) / (hi - lo) if hi > lo else 0.5 for v in points]
    return [v ** 1.4 for v in points]


@st.cache_data(show_spinner=False)
def get_demix_result(file_bytes: bytes, filename: str, model_name: str):
    """Run separation and return MP3 bytes + base64 + sample rate + duration."""
    raw, sr = run_separation(file_bytes, filename, model_name)
    display = order_display_stems(raw)
    mp3 = {s: _to_mp3_bytes(a, sr) for s, a in display.items()}
    b64 = {s: base64.b64encode(data).decode("ascii") for s, data in mp3.items()}
    duration = list(display.values())[0].shape[1] / sr
    return mp3, b64, sr, duration


def safe_download_name(filename: str, stem: str) -> str:
    base = Path(filename).stem or "audio"
    safe_base = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in base).strip("_")
    safe_stem = stem.replace(" ", "_").lower()
    return f"{safe_base}_{safe_stem}.mp3"


# ──────────────────────────────────────────────────────────────────────────────
# Player HTML — Moises-Studio style
# ──────────────────────────────────────────────────────────────────────────────


def build_player(stem_b64: dict, instance_id: str) -> str:
    """Moises-Studio-style player: filled gold waveform per stem, grey when muted."""

    rows = []
    for stem in stem_b64:
        icon = STEM_ICONS.get(stem, "🎵")
        label = stem.capitalize()
        rows.append(f"""
        <div class="stem-row" id="row-{instance_id}-{stem}">
          <div class="stem-gadgets">
            <div class="btn-col">
              <button class="ctrl-btn mute-btn" type="button" data-stem="{stem}" title="Mute">M</button>
              <button class="ctrl-btn solo-btn" type="button" data-stem="{stem}" title="Solo">S</button>
            </div>
            <div class="stem-label">
              <span class="stem-icon">{icon}</span>
              <span class="stem-name">{label}</span>
            </div>
            <div class="knob-block">
              <svg class="knob" data-stem="{stem}" viewBox="-50 -50 100 100">
                <defs>
                  <radialGradient id="kg-{instance_id}-{stem}" cx="0.35" cy="0.35" r="0.8">
                    <stop offset="0%"   stop-color="#3a3a3a"/>
                    <stop offset="60%"  stop-color="#1a1a1a"/>
                    <stop offset="100%" stop-color="#080808"/>
                  </radialGradient>
                </defs>
                <path class="knob-track"
                      d="M -28.28 28.28 A 40 40 0 1 1 28.28 28.28"
                      fill="none" stroke="rgba(0,0,0,0.5)" stroke-width="5" stroke-linecap="round"/>
                <path class="knob-arc"
                      d="M -28.28 28.28 A 40 40 0 1 1 28.28 28.28"
                      fill="none" stroke="#f5c000" stroke-width="5" stroke-linecap="round"
                      stroke-dasharray="188.5" stroke-dashoffset="0"/>
                <circle r="30" fill="url(#kg-{instance_id}-{stem})" stroke="#000" stroke-width="1.5"/>
                <circle r="30" fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="1"/>
                <g class="rotor" transform="rotate(135)">
                  <circle cx="0" cy="-20" r="3.5" fill="#ffdd55"/>
                </g>
              </svg>
              <div class="knob-readout" data-stem="{stem}">100%</div>
            </div>
          </div>
          <div class="wave-wrap" id="wavewrap-{instance_id}-{stem}">
            <canvas id="wave-{instance_id}-{stem}" class="waveform"></canvas>
          </div>
        </div>""")

    stem_rows_html = "\n".join(rows)
    stem_data_js = "{" + ", ".join(f'"{s}": "{b64}"' for s, b64 in stem_b64.items()) + "}"

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif;
    background: transparent;
    color: #f0e8d0;
    padding: 6px 4px 14px;
    user-select: none;
  }}
  .panel {{
    background: transparent;
    border: none;
    border-radius: 12px;
    padding: 16px 16px 12px;
    overflow: hidden;
  }}
  .stem-row {{
    display: flex;
    align-items: stretch;
    gap: 10px;
    margin-bottom: 7px;
    height: 84px;
  }}
  .stem-gadgets {{
    display: flex;
    flex-direction: row;
    align-items: center;
    gap: 8px;
    width: 158px;
    min-width: 158px;
    padding: 4px 8px;
    background: #1c1c1c;
    border-radius: 7px;
    flex-shrink: 0;
  }}
  .btn-col {{
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .ctrl-btn {{
    width: 26px;
    height: 24px;
    border-radius: 5px;
    border: 1px solid rgba(245, 192, 0, 0.38);
    background: #222;
    color: #f5c000;
    font-size: .75rem;
    font-weight: 800;
    cursor: pointer;
    transition: all .12s;
    padding: 0;
    line-height: 1;
  }}
  .ctrl-btn:hover {{ border-color: #f5c000; color: #ffdd55; }}
  .mute-btn.active {{
    background: #5a1818;
    border-color: #e05555;
    color: #ffd0d0;
  }}
  .solo-btn.active {{
    background: #f5c000;
    border-color: #ffdd55;
    color: #1a0805;
  }}
  .stem-label {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 2px;
    flex: 1;
  }}
  .stem-icon {{
    font-size: 1.45rem;
    line-height: 1;
    filter: drop-shadow(0 1px 3px rgba(0,0,0,0.7));
  }}
  .stem-name {{
    font-size: .68rem;
    color: #f5c000;
    font-weight: 500;
    letter-spacing: .2px;
  }}
  .knob-block {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 2px;
  }}
  .knob {{
    width: 44px;
    height: 44px;
    cursor: grab;
    touch-action: none;
    filter: drop-shadow(0 2px 5px rgba(0,0,0,0.8));
  }}
  .knob:active {{ cursor: grabbing; }}
  .knob-readout {{
    font-size: .6rem;
    color: #f5c000;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .wave-wrap {{
    flex: 1;
    background: #1a1a1a;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
  }}
  .waveform {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: pointer;
  }}
  .transport {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
    padding: 9px 12px;
    background: #1a1a1a;
    border-radius: 8px;
  }}
  .rewind-btn {{
    background: transparent;
    border: 1px solid rgba(245,192,0,0.3);
    border-radius: 50%;
    width: 30px; height: 30px;
    font-size: .8rem;
    cursor: pointer;
    color: #f5c000;
    flex-shrink: 0;
    transition: all .12s;
    display: flex; align-items: center; justify-content: center;
  }}
  .rewind-btn:hover {{ border-color: #f5c000; color: #ffdd55; }}
  .play-btn {{
    background: #f5c000;
    border: none;
    border-radius: 50%;
    width: 38px; height: 38px;
    font-size: .95rem;
    cursor: pointer;
    color: #fff;
    flex-shrink: 0;
    transition: background .15s;
    font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 2px 10px rgba(245,192,0,0.45);
  }}
  .play-btn:hover {{ background: #e0a418; }}
  .play-btn:disabled {{ background: #2e2010; cursor: default; box-shadow: none; color: #555; }}
  .seek {{
    flex: 1;
    -webkit-appearance: none;
    appearance: none;
    height: 5px;
    background: linear-gradient(to right, #2a2a2a 0%, #f5c000 0%);
    border-radius: 3px;
    outline: none;
    cursor: pointer;
  }}
  .seek::-webkit-slider-thumb {{
    -webkit-appearance: none;
    width: 13px; height: 13px;
    background: #ffdd55;
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 0 6px rgba(245,192,0,0.7);
  }}
  .seek::-moz-range-progress {{ background: #2a2a2a; height: 5px; border-radius: 3px 0 0 3px; }}
  .seek::-moz-range-track    {{ background: #f5c000; height: 5px; border-radius: 3px; }}
  .time {{
    font-size: .76rem;
    color: #f5c000;
    min-width: 84px;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .load-status {{
    text-align: right;
    font-size: .72rem;
    color: #f5c000;
    min-height: 16px;
    margin-top: 4px;
    padding-right: 4px;
  }}
</style>
</head>
<body>
<div class="panel" id="panel-{instance_id}">
  <div class="transport">
    <button class="rewind-btn" id="rewind-{instance_id}" title="Rewind to start">⏮</button>
    <button class="play-btn" id="play-{instance_id}" disabled>▶</button>
    <input type="range" class="seek" id="seek-{instance_id}" min="0" max="1000" value="0">
    <span class="time" id="time-{instance_id}">0:00 / 0:00</span>
  </div>

  {stem_rows_html}

  <div class="load-status" id="status-{instance_id}">Loading stems…</div>
</div>

<script>
(function() {{
  const IID   = "{instance_id}";
  const panel = document.getElementById('panel-' + IID);
  const stemData = {stem_data_js};

  const WAVE_BG_ACTIVE = "#f5c000";
  const WAVE_BG_MUTED  = "#3a3a3a";
  const WAVE_FG        = "#000000";
  const PLAYHEAD       = "#f5c000";

  const actx   = new (window.AudioContext || window.webkitAudioContext)();
  const master  = actx.createGain();
  master.connect(actx.destination);

  const buffers    = {{}};
  const gainNodes  = {{}};
  const knobValues = {{}};
  const muted      = new Set();
  let soloedStem   = null;
  let sources      = null;
  let isPlaying    = false;
  let playStartedAt = 0;
  let pauseOffset  = 0;
  let totalDur     = 0;
  let rafId        = null;

  function byId(id) {{ return document.getElementById(id); }}

  function effectiveGain(stem) {{
    if (muted.has(stem)) return 0;
    if (soloedStem !== null && soloedStem !== stem) return 0;
    return (knobValues[stem] !== undefined) ? knobValues[stem] : 1;
  }}
  function refreshGain(stem) {{
    if (!gainNodes[stem]) return;
    gainNodes[stem].gain.setTargetAtTime(effectiveGain(stem), actx.currentTime, 0.01);
  }}
  function refreshAllGains() {{ Object.keys(gainNodes).forEach(refreshGain); }}

  function sizeCanvas(canvas) {{
    const p = canvas.parentElement;
    canvas.width  = p.clientWidth  || 400;
    canvas.height = p.clientHeight || 84;
  }}

  function drawWave(stem) {{
    const canvas = byId('wave-' + IID + '-' + stem);
    if (!canvas || !buffers[stem]) return;
    sizeCanvas(canvas);
    const W = canvas.width, H = canvas.height;
    const c = canvas.getContext('2d');
    const data  = buffers[stem].getChannelData(0);
    const isDimmed = muted.has(stem) || (soloedStem !== null && soloedStem !== stem);
    const bg = isDimmed ? WAVE_BG_MUTED : WAVE_BG_ACTIVE;
    const step  = Math.max(1, Math.ceil(data.length / W));
    const mid   = H / 2;
    const scale = mid * 0.88;

    // Fill background — gradient gold (bright bottom → dark bronze top) when active
    if (isDimmed) {{
      c.fillStyle = bg;
    }} else {{
      const grad = c.createLinearGradient(0, H, 0, 0);
      grad.addColorStop(0,    '#ffe040');
      grad.addColorStop(0.5,  '#c89000');
      grad.addColorStop(1,    '#6a4800');
      c.fillStyle = grad;
    }}
    c.fillRect(0, 0, W, H);

    // Draw black waveform shape on top
    c.beginPath();
    c.moveTo(0, mid);
    for (let x = 0; x < W; x++) {{
      let hi = 0;
      const s0 = x * step, s1 = Math.min(s0 + step, data.length);
      for (let i = s0; i < s1; i++) {{ if (data[i] > hi) hi = data[i]; }}
      c.lineTo(x, mid - hi * scale);
    }}
    for (let x = W - 1; x >= 0; x--) {{
      let lo = 0;
      const s0 = x * step, s1 = Math.min(s0 + step, data.length);
      for (let i = s0; i < s1; i++) {{ if (data[i] < lo) lo = data[i]; }}
      c.lineTo(x, mid - lo * scale);
    }}
    c.closePath();
    c.fillStyle = WAVE_FG;
    c.fill();
    canvas._snap = c.getImageData(0, 0, W, H);
  }}

  function drawAllWaves() {{ Object.keys(buffers).forEach(drawWave); }}

  function currentProgress() {{
    if (totalDur <= 0) return 0;
    return isPlaying
      ? Math.min((actx.currentTime - playStartedAt) / totalDur, 1)
      : Math.min(pauseOffset / totalDur, 1);
  }}

  function updateSeekBar(progress) {{
    const seek = byId('seek-' + IID);
    if (!seek) return;
    const p = (progress * 100).toFixed(3);
    seek.style.background =
      `linear-gradient(to right, #2a2a2a 0%, #2a2a2a ${{p}}%, #f5c000 ${{p}}%, #f5c000 100%)`;
  }}

  function paintPlayhead(progress) {{
    updateSeekBar(progress);
    Object.keys(buffers).forEach(stem => {{
      const canvas = byId('wave-' + IID + '-' + stem);
      if (!canvas || !canvas._snap) return;
      const c = canvas.getContext('2d');
      const W = canvas.width, H = canvas.height;
      c.putImageData(canvas._snap, 0, 0);
      const x = Math.round(progress * W);
      c.fillStyle = 'rgba(0,0,0,0.40)';
      c.fillRect(0, 0, x, H);
      c.fillStyle = PLAYHEAD;
      c.fillRect(x - 1, 0, 2, H);
    }});
  }}

  async function load() {{
    const names = Object.keys(stemData);
    let n = 0;
    await Promise.all(names.map(async name => {{
      const bin = atob(stemData[name]);
      const ab  = new ArrayBuffer(bin.length);
      const u8  = new Uint8Array(ab);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      buffers[name] = await actx.decodeAudioData(ab);
      gainNodes[name] = actx.createGain();
      gainNodes[name].connect(master);
      knobValues[name] = 1;
      totalDur = Math.max(totalDur, buffers[name].duration);
      drawWave(name);
      n++;
      byId('status-' + IID).textContent = n < names.length ? `Loading… ${{Math.round(n / names.length * 100)}}%` : '';
    }}));
    byId('play-' + IID).disabled = false;
    paintPlayhead(0);
    setTime(0);
    requestAnimationFrame(() => {{ drawAllWaves(); paintPlayhead(0); }});
    let resizeId = null;
    window.addEventListener('resize', () => {{
      clearTimeout(resizeId);
      resizeId = setTimeout(() => {{ drawAllWaves(); paintPlayhead(currentProgress()); }}, 150);
    }});
  }}

  function spawnSources(offset) {{
    if (sources) Object.values(sources).forEach(s => {{ try {{ s.stop(); }} catch(_) {{}} }});
    sources = {{}};
    const when = actx.currentTime + 0.05;
    Object.keys(buffers).forEach(stem => {{
      const src = actx.createBufferSource();
      src.buffer = buffers[stem];
      src.connect(gainNodes[stem]);
      src.start(when, offset);
      sources[stem] = src;
    }});
    playStartedAt = when - offset;
  }}
  function startPlay(offset) {{
    actx.resume().then(() => {{
      spawnSources(offset);
      isPlaying = true;
      byId('play-' + IID).textContent = '⏸';
      tick();
    }});
  }}
  function stopPlay() {{
    if (sources) Object.values(sources).forEach(s => {{ try {{ s.stop(); }} catch(_) {{}} }});
    sources = null;
    isPlaying = false;
    if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
    byId('play-' + IID).textContent = '▶';
  }}
  function fmt(s) {{
    return `${{Math.floor(s/60)}}:${{String(Math.floor(s%60)).padStart(2,'0')}}`;
  }}
  function setTime(t) {{
    byId('time-' + IID).textContent = `${{fmt(t)}} / ${{fmt(totalDur)}}`;
  }}
  function tick() {{
    if (!isPlaying) return;
    const elapsed = actx.currentTime - playStartedAt;
    if (elapsed >= totalDur) {{
      stopPlay(); pauseOffset = 0;
      byId('seek-' + IID).value = 0;
      setTime(0); paintPlayhead(0);
      return;
    }}
    const progress = elapsed / totalDur;
    byId('seek-' + IID).value = Math.round(progress * 1000);
    setTime(elapsed);
    paintPlayhead(progress);
    rafId = requestAnimationFrame(tick);
  }}

  byId('play-' + IID).addEventListener('click', () => {{
    if (isPlaying) {{ pauseOffset = actx.currentTime - playStartedAt; stopPlay(); }}
    else           {{ startPlay(pauseOffset); }}
  }});

  byId('rewind-' + IID).addEventListener('click', () => {{
    const wasPlaying = isPlaying;
    stopPlay(); pauseOffset = 0;
    byId('seek-' + IID).value = 0;
    setTime(0); paintPlayhead(0);
    if (wasPlaying) startPlay(0);
  }});

  byId('seek-' + IID).addEventListener('input', e => {{
    const progress = e.target.value / 1000;
    pauseOffset = progress * totalDur;
    setTime(pauseOffset);
    paintPlayhead(progress);
    if (isPlaying) startPlay(pauseOffset);
  }});

  panel.querySelectorAll('canvas.waveform').forEach(canvas => {{
    canvas.addEventListener('click', e => {{
      const rect = canvas.getBoundingClientRect();
      const progress = (e.clientX - rect.left) / rect.width;
      pauseOffset = progress * totalDur;
      byId('seek-' + IID).value = Math.round(progress * 1000);
      setTime(pauseOffset);
      paintPlayhead(progress);
      if (isPlaying) startPlay(pauseOffset);
    }});
  }});

  panel.querySelectorAll('.mute-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const stem = btn.dataset.stem;
      if (muted.has(stem)) {{ muted.delete(stem); btn.classList.remove('active'); }}
      else                 {{ muted.add(stem);    btn.classList.add('active');    }}
      drawWave(stem);
      paintPlayhead(currentProgress());
      refreshGain(stem);
    }});
  }});

  panel.querySelectorAll('.solo-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const stem = btn.dataset.stem;
      soloedStem = (soloedStem === stem) ? null : stem;
      // Clear all mutes when solo is activated
      if (soloedStem !== null) {{
        muted.clear();
        panel.querySelectorAll('.mute-btn').forEach(b => b.classList.remove('active'));
        drawAllWaves();
        paintPlayhead(currentProgress());
      }}
      panel.querySelectorAll('.solo-btn').forEach(b => {{
        b.classList.toggle('active', soloedStem !== null && b.dataset.stem === soloedStem);
      }});
      drawAllWaves();
      paintPlayhead(currentProgress());
      refreshAllGains();
    }});
  }});

  const KNOB_MIN_ANGLE = -135;
  const KNOB_MAX_ANGLE =  135;
  const KNOB_ARC_LEN   = 188.5;

  function setKnob(svg, value) {{
    value = Math.max(0, Math.min(1, value));
    svg.dataset.value = String(value);
    const stem = svg.dataset.stem;
    knobValues[stem] = value;
    const angle = KNOB_MIN_ANGLE + value * (KNOB_MAX_ANGLE - KNOB_MIN_ANGLE);
    svg.querySelector('.rotor').setAttribute('transform', `rotate(${{angle}})`);
    svg.querySelector('.knob-arc').setAttribute('stroke-dashoffset', String(KNOB_ARC_LEN * (1 - value)));
    const readout = panel.querySelector('.knob-readout[data-stem="' + stem + '"]');
    if (readout) readout.textContent = Math.round(value * 100) + '%';
    refreshGain(stem);
  }}

  panel.querySelectorAll('.knob').forEach(svg => {{
    setKnob(svg, 1);
    let dragging = false, lastY = 0;

    svg.addEventListener('mousedown', e => {{
      dragging = true; lastY = e.clientY; e.preventDefault();
    }});
    window.addEventListener('mousemove', e => {{
      if (!dragging) return;
      setKnob(svg, (parseFloat(svg.dataset.value) || 0) + (lastY - e.clientY) / 160);
      lastY = e.clientY;
    }});
    window.addEventListener('mouseup', () => {{ dragging = false; }});
    svg.addEventListener('touchstart', e => {{
      dragging = true; lastY = e.touches[0].clientY; e.preventDefault();
    }}, {{passive: false}});
    window.addEventListener('touchmove', e => {{
      if (!dragging) return;
      setKnob(svg, (parseFloat(svg.dataset.value) || 0) + (lastY - e.touches[0].clientY) / 160);
      lastY = e.touches[0].clientY;
    }}, {{passive: false}});
    window.addEventListener('touchend', () => {{ dragging = false; }});
    svg.addEventListener('dblclick', () => setKnob(svg, 1));
  }});

  load().catch(e => {{
    byId('status-' + IID).textContent = 'Error: ' + e.message;
  }});
}})();
</script>
</body>
</html>"""


# ──────────────────────────────────────────────────────────────────────────────
# Streamlit page
# ──────────────────────────────────────────────────────────────────────────────


st.set_page_config(page_title="Music Demixer", page_icon="🎵", layout="wide")


# Global CSS
st.markdown("""
<style>
/* ── Background: pure black ─────────────────────────────────────────────────── */
html {
    background-color: #000 !important;
    background-image: none !important;
    min-height: 100%;
    color: #f5c000;
}
body, .stApp {
    background: transparent !important;
    background-color: transparent !important;
}
[data-testid="stAppScrollContainer"],
[data-testid="stAppScrollContainer"] > div,
.main, [data-testid="stMainBlockContainer"],
[data-testid="stVerticalBlock"], .block-container {
    background: transparent !important;
    background-color: transparent !important;
}

/* Header */
header[data-testid="stHeader"] {
    background: rgba(0, 0, 0, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(245, 192, 0, 0.25);
}

/* ── Sidebar ──────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(0, 0, 0, 0.97) !important;
    border-right: 1px solid rgba(245, 192, 0, 0.22);
}
section[data-testid="stSidebar"] * { color: #f5c000; }
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(20, 20, 20, 0.6) !important;
    color: #f5c000 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 12px 14px !important;
    font-size: .95rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    transition: all 0.15s !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(20, 14, 0, 0.8) !important;
    border-color: rgba(245, 192, 0, 0.5) !important;
    color: #ffdd55 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
    background: #f5c000 !important;
    border-color: #f5c000 !important;
    color: #000 !important;
    font-weight: 700 !important;
}

/* ── Sidebar sub-nav buttons (result pages) ──────────────────────────────── */
section[data-testid="stSidebar"] .stButton > button[data-testid^="nav_result_"] {
    padding-left: 22px !important;
    font-size: .84rem !important;
    margin-left: 12px !important;
    width: calc(100% - 12px) !important;
    border-left: 2px solid rgba(245,192,0,0.5) !important;
    border-top-left-radius: 0 !important;
    border-bottom-left-radius: 0 !important;
    border-top: none !important;
    border-bottom: none !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"][data-testid^="nav_result_"] {
    border-left-color: #f5c000 !important;
    border-left-width: 3px !important;
}

/* ── Buttons (main area) ──────────────────────────────────────────────────── */
.main .stButton > button {
    background: rgba(20, 20, 20, 0.85) !important;
    color: #f5c000 !important;
    border: 1px solid rgba(245, 192, 0, 0.45) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.15s !important;
}
.main .stButton > button:hover {
    background: rgba(20, 14, 0, 0.9) !important;
    border-color: #f5c000 !important;
    color: #ffdd55 !important;
}
.main .stButton > button[kind="primary"],
.main .stButton > button[kind="primary"]:focus,
[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"],
[data-testid="stVerticalBlock"] .stButton > button[kind="primary"] {
    background: #f5c000 !important;
    border-color: #f5c000 !important;
    color: #000 !important;
    font-weight: 800 !important;
    box-shadow: 0 0 14px rgba(245,192,0,0.55), 0 0 4px rgba(245,192,0,0.3) !important;
    text-shadow: none !important;
}
.main .stButton > button[kind="primary"]:hover,
[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover {
    background: #f8d030 !important;
    border-color: #f8d030 !important;
    box-shadow: 0 0 22px rgba(245,192,0,0.75), 0 0 8px rgba(245,192,0,0.4) !important;
    color: #000 !important;
}
/* Fork icon immediately after the Demix Track button text (targets the <p> inside the button) */
.main .stButton > button[kind="primary"] p::after,
[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] p::after {
    content: '';
    display: inline-block;
    width: 26px;
    height: 17px;
    margin-left: 6px;
    vertical-align: middle;
    background: url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 28 22' fill='none' stroke='%231a1000' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><line x1='1' y1='11' x2='9' y2='11'/><line x1='9' y1='11' x2='22' y2='4'/><line x1='9' y1='11' x2='24' y2='11'/><line x1='9' y1='11' x2='22' y2='18'/><polyline points='19,1.5 22,4 19,6.5'/><polyline points='21,8.5 24,11 21,13.5'/><polyline points='19,15.5 22,18 19,20.5'/></svg>") center/contain no-repeat;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(10, 10, 10, 0.8) !important;
    border: 2px dashed rgba(245, 192, 0, 0.45) !important;
    border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"] * { color: #f5c000 !important; }

/* Multiselect */
[data-baseweb="select"] > div {
    background-color: rgba(10, 10, 10, 0.9) !important;
    border-color: rgba(245, 192, 0, 0.4) !important;
}
[data-baseweb="select"] span { color: #f5c000 !important; }
[data-baseweb="tag"] {
    background-color: rgba(20, 14, 0, 0.9) !important;
    color: #f5c000 !important;
}

/* Labels & general text */
label, .stSelectbox label, .stMultiSelect label, .stFileUploader label,
.stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2,
.stMarkdown h3, .stMarkdown h4, .stMarkdown h5 {
    color: #f5c000 !important;
    font-weight: 500;
}

/* Divider */
hr { border-color: rgba(245, 192, 0, 0.3) !important; opacity: 1; }

/* ── Progress bar ────────────────────────────────────────────────────────── */
[data-testid="stProgress"] > div {
    background: rgba(245,192,0,0.18) !important;
    border-radius: 4px !important;
}
[data-testid="stProgress"] > div > div {
    background: #f5c000 !important;
    border-radius: 4px !important;
}
[data-testid="stProgress"] p { color: #f5c000 !important; }

/* ── Upload shimmer bar ──────────────────────────────────────────────────── */
@keyframes upload-shimmer {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(500%); }
}
@keyframes upload-grow {
    0%   { width: 4%; }
    20%  { width: 35%; }
    60%  { width: 72%; }
    85%  { width: 88%; }
    100% { width: 93%; }
}
.upload-bar-wrap {
    display: flex; align-items: center; gap: 10px; margin: 6px 0 4px;
}
.upload-bar-label {
    color: #f5c000; font-size: .85rem; white-space: nowrap; flex-shrink: 0;
}
.upload-bar-track {
    flex: 1; height: 8px;
    background: rgba(245,192,0,0.18);
    border-radius: 4px; overflow: hidden; position: relative;
}
.upload-bar-fill {
    height: 100%; border-radius: 4px; position: relative; overflow: hidden;
    background: #f5c000;
    animation: upload-grow 4s cubic-bezier(.25,.8,.25,1) forwards;
}
.upload-bar-shimmer {
    position: absolute; top: 0; left: 0;
    width: 25%; height: 100%;
    background: linear-gradient(90deg,
        transparent 0%,
        rgba(255,255,180,0.9) 50%,
        transparent 100%);
    animation: upload-shimmer 1.1s ease-in-out infinite;
}

/* Scrollbar */
::-webkit-scrollbar { width: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(245, 192, 0, 0.45); border-radius: 3px; }

/* ── Multiselect: input box ───────────────────────────────────────────────── */
[data-baseweb="select"] > div:first-child {
    background: #000 !important;
    border-color: rgba(245,192,0,0.6) !important;
}
[data-baseweb="select"] input,
[data-baseweb="select"] input::placeholder { color: #f5c000 !important; opacity: 1 !important; }
[data-baseweb="select"] [data-baseweb="tag"],
[data-baseweb="select"] [data-baseweb="tag"] span,
[data-baseweb="select"] [data-baseweb="tag"] * {
    background: rgba(245,192,0,0.15) !important;
    border-color: rgba(245,192,0,0.5) !important;
    color: #f5c000 !important;
}

/* ── Multiselect: dropdown popup ─────────────────────────────────────────── */
[data-baseweb="popover"] { z-index: 9998 !important; }
[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background: #000 !important;
    border: 1px solid #f5c000 !important;
    border-radius: 8px !important;
    padding: 4px 0 !important;
}
/* Target the option row AND all child spans/divs inside it */
[data-baseweb="option"],
[data-baseweb="option"] *,
[role="option"],
[role="option"] * {
    background: #000 !important;
    color: #f5c000 !important;
    cursor: pointer !important;
}
[data-baseweb="option"]:hover,
[data-baseweb="option"]:hover *,
[role="option"]:hover,
[role="option"]:hover * {
    background: rgba(245,192,0,0.12) !important;
    color: #ffdd55 !important;
}
[aria-selected="true"][data-baseweb="option"],
[aria-selected="true"][data-baseweb="option"] * {
    background: rgba(245,192,0,0.18) !important;
    color: #ffdd55 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Custom favicon: downward triangle + golden soundwave ─────────────────────
_FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
    "<defs><linearGradient id='wg' x1='0' y1='1' x2='0' y2='0'>"
    "<stop offset='0%' stop-color='#ffe040'/>"
    "<stop offset='55%' stop-color='#c89000'/>"
    "<stop offset='100%' stop-color='#6a4800'/>"
    "</linearGradient></defs>"
    "<rect width='100' height='100' fill='#000000' rx='14'/>"
    "<circle cx='50' cy='50' r='44' fill='#000000' stroke='#ffe040' stroke-width='2.5'/>"
    "<rect x='1'  y='44' width='4' height='16' rx='1.5' fill='url(#wg)'/>"
    "<rect x='7'  y='40' width='4' height='24' rx='1.5' fill='url(#wg)'/>"
    "<rect x='13' y='45' width='4' height='14' rx='1.5' fill='url(#wg)'/>"
    "<rect x='19' y='36' width='4' height='32' rx='1.5' fill='url(#wg)'/>"
    "<rect x='25' y='43' width='4' height='18' rx='1.5' fill='url(#wg)'/>"
    "<rect x='31' y='33' width='4' height='38' rx='1.5' fill='url(#wg)'/>"
    "<rect x='37' y='40' width='4' height='24' rx='1.5' fill='url(#wg)'/>"
    "<rect x='43' y='29' width='4' height='46' rx='1.5' fill='url(#wg)'/>"
    "<rect x='49' y='25' width='4' height='54' rx='1.5' fill='url(#wg)'/>"
    "<rect x='55' y='31' width='4' height='42' rx='1.5' fill='url(#wg)'/>"
    "<rect x='61' y='38' width='4' height='28' rx='1.5' fill='url(#wg)'/>"
    "<rect x='67' y='34' width='4' height='36' rx='1.5' fill='url(#wg)'/>"
    "<rect x='73' y='42' width='4' height='20' rx='1.5' fill='url(#wg)'/>"
    "<rect x='79' y='37' width='4' height='30' rx='1.5' fill='url(#wg)'/>"
    "<rect x='85' y='45' width='4' height='14' rx='1.5' fill='url(#wg)'/>"
    "<rect x='91' y='40' width='4' height='22' rx='1.5' fill='url(#wg)'/>"
    "<rect x='97' y='44' width='4' height='16' rx='1.5' fill='url(#wg)'/>"
    "</svg>"
)
_fav_b64 = base64.b64encode(_FAVICON_SVG.encode()).decode()
_fav_url = f"data:image/svg+xml;base64,{_fav_b64}"
st.components.v1.html(f"""<script>
(function(){{
  var d = window.parent.document;

  // 1. Browser-tab favicon
  var l = d.querySelector("link[rel*='icon']");
  if (!l) {{ l = d.createElement('link'); d.head.appendChild(l); }}
  l.rel = 'shortcut icon'; l.type = 'image/svg+xml'; l.href = '{_fav_url}';

  // 2. Reset any stuck tooltip popup (runs on every page render)
  var tt = d.getElementById('model-tooltip-popup');
  if (tt) tt.style.display = 'none';

  // 3. Inject icon into the "Music Demixing" sidebar nav button only (match by text)
  var FAV = '{_fav_url}';
  function addNavIcon() {{
    d.querySelectorAll('[data-testid="stSidebar"] button').forEach(function(btn) {{
      if (btn._iconAdded) return;
      var p = btn.querySelector('p');
      if (!p || !p.textContent.trim().includes('Music Demixing')) return;
      btn._iconAdded = true;
      var img = d.createElement('img');
      img.src = FAV;
      img.style.cssText = 'width:20px;height:20px;vertical-align:middle;margin-right:6px;border-radius:3px;flex-shrink:0;';
      p.insertBefore(img, p.firstChild);
    }});
  }}
  var obs = new MutationObserver(addNavIcon);
  obs.observe(d.body, {{childList:true, subtree:true}});
  addNavIcon();
}})();
</script>""", height=1)
if hasattr(st, "logo"):
    st.logo(_fav_url)


# ── Navigation state ──────────────────────────────────────────────────────────


BLOCKS = [
    ("music_demixing", "", "Music Demixing"),
    ("models_info",    "📋",  "Models"),
]

if "active_block" not in st.session_state:
    st.session_state.active_block = "music_demixing"
if "uploaded_bytes" not in st.session_state:
    st.session_state.uploaded_bytes = None
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None
if "uploaded_dur" not in st.session_state:
    st.session_state.uploaded_dur = None
if "uploaded_waveform" not in st.session_state:
    st.session_state.uploaded_waveform = None
if "demix_results" not in st.session_state:
    st.session_state.demix_results = {}
if "demix_errors" not in st.session_state:
    st.session_state.demix_errors = {}
if "demix_requested" not in st.session_state:
    st.session_state.demix_requested = []
if "demix_timings" not in st.session_state:
    st.session_state.demix_timings = {}


# ── Sidebar ───────────────────────────────────────────────────────────────────


with st.sidebar:
    st.markdown(
        '<div style="font-size:1.3rem;font-weight:800;color:#ffdd55;'
        'padding:6px 4px 18px;border-bottom:1px solid rgba(245,192,0,0.35);margin-bottom:18px;">'
        '🎶 Studio</div>',
        unsafe_allow_html=True,
    )
    active = st.session_state.active_block
    for key, icon, label in BLOCKS:
        # Music Demixing is also "active" when a result sub-page is open
        is_active = active == key or (key == "music_demixing" and active.startswith("result_"))
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_block = key
            st.rerun()

        # Sub-buttons: one per completed demix result, indented under Music Demixing
        if key == "music_demixing":
            results = st.session_state.get("demix_results", {})
            requested = st.session_state.get("demix_requested", [])
            for model_name in requested:
                if model_name not in results:
                    continue
                info = MODEL_CATALOG[model_name]
                sub_key = f"result_{model_name}"
                is_sub_active = active == sub_key
                _t = st.session_state.get("demix_timings", {}).get(model_name)
                _tlabel = f"  ({int(_t//60)}m {int(_t%60)}s)" if _t else ""
                if st.button(
                    f"  └ {info['display']}{_tlabel}",
                    key=f"nav_{sub_key}",
                    type="primary" if is_sub_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.active_block = sub_key
                    st.rerun()

    st.markdown(
        '<div style="margin-top:auto;padding-top:24px;font-size:.78rem;color:#b08800;">'
        'Models cached in <code>./models/</code></div>',
        unsafe_allow_html=True,
    )


# ── Models reference page ─────────────────────────────────────────────────────


def render_models_page():
    st.markdown("""
    <div style="
        background: #000;
        border-radius: 16px;
        padding: 28px 28px 24px;
        margin-bottom: 22px;
        border: 1px solid rgba(245, 192, 0, 0.4);
        box-shadow: 0 4px 32px rgba(0, 0, 0, 0.5);
    ">
        <div style="font-size:1.8rem;font-weight:700;color:#f5e8c0;margin-bottom:8px;letter-spacing:-.5px;">
            📋 Models
        </div>
        <div style="color:#d4aa00;font-size:.95rem;line-height:1.6;">
            All separation models available in this app — architectures, benchmarks, and publications.
        </div>
    </div>
    """, unsafe_allow_html=True)

    for _, info in MODEL_CATALOG.items():
        paper     = info.get("paper", "")
        paper_url = info.get("paper_url", "")
        best_for_str = " · ".join(info["best_for"]) if info["best_for"] else "—"
        paper_html = (
            f"<a href='{paper_url}' target='_blank' rel='noopener' "
            f"style='color:#b08800;font-style:italic;text-decoration:none;'>{paper}</a>"
            if paper_url else
            f"<span style='color:#b08800;font-style:italic;'>{paper}</span>"
        )
        st.markdown(
            f"<div style='"
            f"background:#000;"
            f"border:1px solid rgba(245,192,0,0.35);"
            f"border-radius:12px;"
            f"padding:18px 22px;"
            f"margin-bottom:14px;"
            f"'>"
            f"<div style='display:flex;align-items:baseline;gap:14px;margin-bottom:6px;'>"
            f"<span style='color:#ffdd55;font-weight:700;font-size:1.05rem;'>{info['display']}</span>"
            f"<span style='color:#f5c000;font-size:.82rem;opacity:.75;'>{info['stems']} stems</span>"
            f"<span style='color:#f5c000;font-size:.82rem;opacity:.75;'>SDR {info['sdr']}</span>"
            f"</div>"
            f"<div style='color:#d4aa00;font-size:.9rem;line-height:1.55;margin-bottom:10px;'>{info['description']}</div>"
            f"<div style='display:flex;gap:20px;flex-wrap:wrap;'>"
            f"<span style='color:#886600;font-size:.78rem;'>🎵 Best for: <span style='color:#b08800;'>{best_for_str}</span></span>"
            f"<span style='color:#886600;font-size:.78rem;'>📄 {paper_html}</span>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ── Single-result page ────────────────────────────────────────────────────────


def render_result_page(model_name: str):
    info = MODEL_CATALOG[model_name]
    result = st.session_state.demix_results[model_name]
    fname = st.session_state.uploaded_name or "unknown"

    _hcol, _dcol = st.columns([8, 1])
    with _hcol:
        st.markdown(
            f"<div style='"
            f"background:#000;"
            f"border-radius:16px;"
            f"padding:24px 28px 20px;"
            f"margin-bottom:22px;"
            f"border:1px solid rgba(245,192,0,0.4);"
            f"box-shadow:0 4px 32px rgba(0,0,0,0.5);"
            f"'>"
            f"<div style='font-size:1.6rem;font-weight:700;color:#f5e8c0;margin-bottom:6px;'>"
            f"🎚️ {info['display']}</div>"
            f"<div style='color:#d4aa00;font-size:.9rem;'>"
            f"{info['stems']} stems · SDR {info['sdr']} · {fname}"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with _dcol:
        st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
        if st.button("🗑 Delete", key=f"del_{model_name}", help="Remove this result", use_container_width=True):
            st.session_state.demix_results.pop(model_name, None)
            st.session_state.demix_errors.pop(model_name, None)
            st.session_state.demix_timings.pop(model_name, None)
            if model_name in st.session_state.demix_requested:
                st.session_state.demix_requested.remove(model_name)
            st.session_state.active_block = "music_demixing"
            st.rerun()

    b64 = result["b64"]
    n_stems = len(b64)
    height = 174 + n_stems * 91
    instance_id = f"m{abs(hash(model_name)) % (10**8)}"
    html = build_player(stem_b64=b64, instance_id=instance_id)
    st.components.v1.html(html, height=height, scrolling=False)


def _demix_progress_html(
    models: list,
    start_ms: dict,
    final_s: dict,
    errors: dict,
    waveform_bars: list | None = None,
) -> str:
    """Animated per-model progress: continuous waveform silhouette + bar + timer."""
    amps  = waveform_bars if waveform_bars else _WAVEFORM_BARS
    WW, WH = 260, 54
    MID    = WH / 2
    N      = len(amps)

    # Build SVG polygon points: top edge L→R then bottom edge (mirrored) R→L
    def _poly(amp_list: list) -> str:
        top = [f"{i*WW/max(N-1,1):.2f},{MID - a*MID*0.93:.2f}" for i, a in enumerate(amp_list)]
        bot = [f"{i*WW/max(N-1,1):.2f},{MID + a*MID*0.93:.2f}"
               for i, a in reversed(list(enumerate(amp_list)))]
        return " ".join(top + bot)

    pts = _poly(amps)

    rows = []
    for model_name in models:
        display = MODEL_CATALOG[model_name]["display"]
        is_done = model_name in final_s
        is_run  = (not is_done) and (model_name in start_ms)
        is_err  = model_name in errors

        row_cls = (
            "dm-row dm-row-error"   if (is_done and is_err) else
            "dm-row dm-row-done"    if is_done else
            "dm-row dm-row-running" if is_run  else
            "dm-row dm-row-wait"
        )
        icon = "❌" if is_err else ("✔" if is_done else ("⚙" if is_run else "○"))

        if is_done:
            t = final_s[model_name]
            m, s = int(t // 60), int(t % 60)
            timer = f'<span class="dm-timer dm-t-done">{m}:{s:02d}</span>'
        elif is_run:
            timer = f'<span class="dm-timer" data-start-ms="{start_ms[model_name]}">0:00</span>'
        else:
            timer = '<span class="dm-timer dm-t-wait">—</span>'

        if is_done:
            bar = '<div class="dm-bar-fill dm-bar-done"></div>'
        elif is_run:
            bar = ('<div class="dm-bar-fill dm-bar-running">'
                   '<div class="dm-shimmer dm-bar-shimmer"></div></div>')
        else:
            bar = '<div class="dm-bar-fill" style="width:3%"></div>'

        uid = model_name.replace("-", "_")
        clip_w = int(WW * 0.18)   # bright stripe ≈ 18 % of total width

        if is_run:
            svg = (
                f'<svg width="{WW}" height="{WH}" viewBox="0 0 {WW} {WH}" '
                f'xmlns="http://www.w3.org/2000/svg" style="display:block">'
                f'<defs>'
                f'<clipPath id="dmc_{uid}">'
                f'<rect class="dm-clip-rect" x="-{clip_w}" y="0"'
                f' width="{clip_w}" height="{WH}"/>'
                f'</clipPath>'
                f'</defs>'
                f'<polygon points="{pts}" fill="#f5c000"/>'
                f'<polygon points="{pts}" fill="#ffffa0" clip-path="url(#dmc_{uid})"/>'
                f'</svg>'
            )
        else:
            svg = (
                f'<svg width="{WW}" height="{WH}" viewBox="0 0 {WW} {WH}" '
                f'xmlns="http://www.w3.org/2000/svg" style="display:block">'
                f'<polygon points="{pts}" fill="#f5c000"/>'
                f'</svg>'
            )

        rows.append(f"""
<div class="{row_cls}">
  <div class="dm-label"><span class="dm-icon">{icon}</span>{display}</div>
  <div class="dm-body">
    <div class="dm-wave-wrap">{svg}</div>
    <div class="dm-bar-track">{bar}</div>
    {timer}
  </div>
</div>""")

    clip_w = int(WW * 0.18)
    return f"""
<style>
@keyframes dm-clip-slide{{from{{x:-{clip_w}px}}to{{x:{WW}px}}}}
@keyframes dm-grow{{
  0%{{width:3%}} 8%{{width:18%}} 20%{{width:38%}}
  40%{{width:58%}} 65%{{width:74%}} 85%{{width:84%}} 100%{{width:90%}}
}}
@keyframes dm-sweep{{0%{{left:-30%}}100%{{left:115%}}}}
.dm-clip-rect{{animation:dm-clip-slide 1.4s linear infinite}}
.dm-container{{margin:10px 0 4px}}
.dm-row{{margin-bottom:12px}}
.dm-row-done{{opacity:.72}}.dm-row-wait{{opacity:.32}}
.dm-row-error{{opacity:.65}}
.dm-label{{font-size:.80rem;font-weight:700;color:#f5c000;
  margin-bottom:6px;display:flex;align-items:center;gap:6px}}
.dm-icon{{font-size:.78rem;opacity:.85}}
.dm-body{{display:flex;align-items:center;gap:12px}}
.dm-wave-wrap{{flex-shrink:0;line-height:0}}
.dm-bar-track{{flex:1;height:7px;background:rgba(245,192,0,.15);
  border-radius:4px;overflow:hidden;position:relative}}
.dm-bar-fill{{height:100%;background:#f5c000;border-radius:4px;
  position:relative;overflow:hidden;width:0%}}
.dm-bar-running{{animation:dm-grow 120s cubic-bezier(.04,.5,.75,.97) forwards}}
.dm-bar-done{{width:100%!important}}
.dm-shimmer{{position:absolute;top:0;height:100%;pointer-events:none;
  animation:dm-sweep 1.4s linear infinite}}
.dm-bar-shimmer{{width:32%;background:linear-gradient(90deg,
  transparent 0%,rgba(255,255,160,.95) 50%,transparent 100%)}}
.dm-timer{{font-size:.79rem;font-weight:700;color:#f5c000;
  min-width:36px;text-align:right;font-variant-numeric:tabular-nums;flex-shrink:0}}
.dm-t-wait{{opacity:.45}}.dm-t-done{{opacity:.72}}
</style>
<div class="dm-container">{"".join(rows)}</div>"""


# ── Music Demixing page ───────────────────────────────────────────────────────


def render_music_demixing_page():
    st.markdown(f"""
    <div style="
        background: #000;
        border-radius: 16px;
        padding: 28px 28px 24px;
        margin-bottom: 22px;
        border: 1px solid rgba(245, 192, 0, 0.4);
        box-shadow: 0 4px 32px rgba(0, 0, 0, 0.5);
    ">
        <div style="font-size:1.8rem;font-weight:700;color:#f5e8c0;margin-bottom:8px;letter-spacing:-.5px;display:flex;align-items:center;gap:10px;">
            <img src="{_fav_url}" width="36" height="36" style="border-radius:8px;flex-shrink:0;">
            Music Demixing
        </div>
        <div style="color:#d4aa00;font-size:.95rem;line-height:1.6;">
            Upload a song, pick the model(s) to run it through, and play the resulting stems with full per-stem control.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Step 1: upload ────────────────────────────────────────────────────────
    st.markdown("##### 1.  Upload a song")
    uploaded = st.file_uploader(
        "audio file",
        type=["mp3", "wav", "flac", "m4a", "ogg", "aiff"],
        label_visibility="collapsed",
    )

    if uploaded is None and st.session_state.uploaded_bytes is None:
        st.info("⬆️  Drag and drop an audio file, or click Browse.")
        return

    if uploaded is not None and (
        st.session_state.uploaded_name != uploaded.name
        or st.session_state.get("uploaded_size", -1) != uploaded.size
    ):
        _bar_ph = st.empty()
        _bar_ph.markdown(f"""
<div class="upload-bar-wrap">
  <span class="upload-bar-label">📂 {uploaded.name}</span>
  <div class="upload-bar-track">
    <div class="upload-bar-fill">
      <div class="upload-bar-shimmer"></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
        raw = uploaded.read()
        try:
            dur = get_audio_duration(raw, Path(uploaded.name).suffix)
        except Exception as exc:
            st.error(f"Could not read audio: {exc}")
            return
        st.session_state.uploaded_bytes    = raw
        st.session_state.uploaded_name     = uploaded.name
        st.session_state.uploaded_size     = uploaded.size
        st.session_state.uploaded_dur      = dur
        st.session_state.uploaded_waveform = get_waveform_bars(raw, Path(uploaded.name).suffix)
        st.session_state.demix_results     = {}
        st.rerun()

    fb    = st.session_state.uploaded_bytes
    fname = st.session_state.uploaded_name
    dur   = st.session_state.uploaded_dur
    st.success(f"**{fname}**  —  {dur/60:.1f} min  ·  {len(fb)/1e6:.1f} MB")

    # ── Step 2: model selection ───────────────────────────────────────────────
    st.markdown("##### 2.  Select model(s)")

    # Tooltip div + CSS lives in st.markdown (works fine — no script tags)
    st.markdown("""
<style>
#model-tooltip-popup {
    position: fixed; z-index: 999999;
    background: #000; border: 1px solid #f5c000;
    border-radius: 8px; padding: 12px 16px;
    font-size: .82rem; color: #f5c000;
    max-width: 320px; pointer-events: none; display: none;
    line-height: 1.55; box-shadow: 0 4px 24px rgba(0,0,0,0.9);
}
#model-tooltip-popup .tt-title { color: #ffdd55; font-weight: 700; font-size: .92rem; margin-bottom: 3px; }
#model-tooltip-popup .tt-sdr   { color: #f5c000; opacity: .8; font-size: .78rem; }
#model-tooltip-popup .tt-desc  { color: #d4aa00; margin: 6px 0 4px; }
#model-tooltip-popup .tt-paper { color: #886600; font-style: italic; font-size: .75rem; }
</style>
<div id="model-tooltip-popup"></div>
""", unsafe_allow_html=True)

    # JS injected via zero-height iframe — uses window.parent.document to reach the Streamlit page
    import json as _json
    _tooltip_data = {
        f"{v['display']}  ·  {v['stems']} stems": {
            "display": v["display"],
            "sdr":     v["sdr"],
            "desc":    v["description"],
            "paper":   v.get("paper", ""),
        }
        for v in MODEL_CATALOG.values()
    }
    _tooltip_js = _json.dumps(_tooltip_data)
    st.components.v1.html(f"""<script>
(function() {{
  var P    = window.parent;
  var pdoc = P.document;
  var TIPS = {_tooltip_js};
  var tip  = pdoc.getElementById('model-tooltip-popup');
  if (!tip) return;
  // Move tooltip to document.body so it escapes all Streamlit stacking contexts
  pdoc.body.appendChild(tip);
  tip.style.zIndex = '2147483647';
  tip.style.display = 'none';   // always reset on each page render

  function attachTips() {{
    pdoc.querySelectorAll('[role="option"]').forEach(function(el) {{
      if (el._ttAttached) return;
      el._ttAttached = true;
      var raw = el.textContent.trim();
      var key = Object.keys(TIPS).find(function(k) {{ return raw.startsWith(k.split('  ')[0]); }});
      if (!key) return;
      var d = TIPS[key];
      function placeTip(e) {{
        var tw = tip.offsetWidth  || 320;
        var th = tip.offsetHeight || 100;
        var mg = 12;
        var x = e.clientX + mg;
        var y = e.clientY - th;        // bottom edge at cursor by default
        if (x + tw > P.innerWidth  - mg) x = e.clientX - tw - mg;  // flip left
        if (x < mg) x = mg;
        if (y < mg) y = e.clientY + mg;                             // flip below
        if (y + th > P.innerHeight - mg) y = P.innerHeight - th - mg;
        tip.style.left = x + 'px';
        tip.style.top  = y + 'px';
      }}
      el.addEventListener('mouseenter', function(e) {{
        tip.innerHTML =
          '<div class="tt-title">' + d.display + '</div>' +
          '<div class="tt-sdr">SDR ' + d.sdr + '</div>' +
          '<div class="tt-desc">' + d.desc + '</div>' +
          (d.paper ? '<div class="tt-paper">&#128196; ' + d.paper + '</div>' : '');
        tip.style.display = 'block';
        placeTip(e);
      }});
      el.addEventListener('mousemove', function(e) {{ placeTip(e); }});
      el.addEventListener('mouseleave', function() {{ tip.style.display = 'none'; }});
    }});
  }}

  // Hide tooltip on any click (covers sidebar nav clicks while hovering an option)
  pdoc.addEventListener('mousedown', function() {{ tip.style.display = 'none'; }});

  var obs = new P.MutationObserver(attachTips);
  obs.observe(pdoc.body, {{ childList: true, subtree: true }});
  attachTips();
}})();
</script>""", height=0)

    selected_models = st.multiselect(
        "models",
        options=list(MODEL_CATALOG.keys()),
        default=["htdemucs"],
        format_func=lambda k: f"{MODEL_CATALOG[k]['display']}  ·  {MODEL_CATALOG[k]['stems']} stems",
        label_visibility="collapsed",
    )

    if selected_models:
        info_cols = st.columns(min(len(selected_models), 3))
        for i, m in enumerate(selected_models):
            with info_cols[i % len(info_cols)]:
                info = MODEL_CATALOG[m]
                st.markdown(
                    f"<div style='background:#000;padding:10px 12px;"
                    f"border-radius:8px;border:1px solid rgba(245,192,0,0.3);"
                    f"font-size:.82rem;margin-bottom:8px;'>"
                    f"<strong style='color:#ffdd55;'>{info['display']}</strong><br>"
                    f"<span style='color:#b08800;'>{info['stems']} stems · SDR {info['sdr']}</span><br>"
                    f"<span style='color:#d4aa00;font-size:.78rem;'>{info['description']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ── Step 3: run ───────────────────────────────────────────────────────────
    st.markdown("##### 3.  Run demixing")

    btn_area    = st.empty()
    run_clicked = btn_area.button(
        "Demix Track",
        type="primary",
        disabled=not selected_models,
        use_container_width=True,
    )
    progress_ph = st.empty()

    if run_clicked:
        # Remove only the models being re-run; preserve all other existing results
        for _m in selected_models:
            st.session_state.demix_results.pop(_m, None)
            st.session_state.demix_errors.pop(_m, None)
            st.session_state.demix_timings.pop(_m, None)
        # Keep previously run models in requested, append new ones at the end
        _prev = [m for m in st.session_state.demix_requested if m not in selected_models]
        st.session_state.demix_requested = _prev + list(selected_models)

        btn_area.markdown(
            "<div style='width:100%;height:44px;border:2px solid rgba(245,192,0,.4);"
            "border-radius:8px;display:flex;align-items:center;justify-content:center;"
            "color:#f5c000;font-weight:700;font-size:.95rem;letter-spacing:.02em;"
            "background:rgba(245,192,0,.06);'>⏳ Demixing in progress…</div>",
            unsafe_allow_html=True,
        )

        _start_ms: dict = {}
        _final_s:  dict = {}

        # Inject the JS timer via a 1-px iframe so it can reach the parent document
        # and keep .dm-timer elements ticking while Python is blocked.
        # clearInterval first so a second run_clicked always gets a fresh timer.
        st.components.v1.html("""<script>
clearInterval(window.parent._dmTimer);
window.parent._dmTimer = setInterval(function(){
  var els = window.parent.document.querySelectorAll('.dm-timer[data-start-ms]');
  for(var i=0;i<els.length;i++){
    var el=els[i];
    var e=Math.floor((Date.now()-parseInt(el.getAttribute('data-start-ms')))/1000);
    var m=Math.floor(e/60),s=e%60;
    el.textContent=m+':'+(s<10?'0':'')+s;
  }
},200);
</script>""", height=1)

        def _render():
            progress_ph.markdown(
                _demix_progress_html(
                    selected_models, _start_ms, _final_s,
                    st.session_state.demix_errors,
                    waveform_bars=st.session_state.get("uploaded_waveform"),
                ),
                unsafe_allow_html=True,
            )

        _render()

        for model_name in selected_models:
            _start_ms[model_name] = int(time.time() * 1000)
            _render()
            _t0 = time.time()

            try:
                mp3, b64, sr, dur_s = get_demix_result(fb, fname, model_name)
                elapsed = time.time() - _t0
                st.session_state.demix_timings[model_name] = elapsed
                st.session_state.demix_results[model_name] = {
                    "mp3": mp3, "b64": b64, "sr": sr, "duration": dur_s,
                }
                _final_s[model_name] = elapsed
            except Exception as exc:
                _final_s[model_name] = time.time() - _t0
                st.session_state.demix_errors[model_name] = repr(exc)
            except BaseException as exc:
                _exc_type = type(exc).__name__
                if "Stop" in _exc_type or "Rerun" in _exc_type:
                    raise
                _final_s[model_name] = time.time() - _t0
                st.session_state.demix_errors[model_name] = repr(exc)
            finally:
                import gc as _gc
                _gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            _render()

        btn_area.markdown(
            "<div style='width:100%;height:44px;border:2px solid #f5c000;"
            "border-radius:8px;display:flex;align-items:center;justify-content:center;"
            "color:#1a1000;font-weight:700;font-size:.95rem;letter-spacing:.02em;"
            "background:#f5c000;box-shadow:0 0 14px rgba(245,192,0,.45);'>🎉 Demixing complete!</div>",
            unsafe_allow_html=True,
        )
        time.sleep(0.8)
        for _m in st.session_state.demix_requested:
            if _m in st.session_state.demix_results:
                st.session_state.active_block = f"result_{_m}"
                break
        st.rerun()

    # ── Step 4: results summary (players live in the sub-tabs) ────────────────
    results   = st.session_state.demix_results
    errors    = st.session_state.get("demix_errors", {})
    requested = st.session_state.get("demix_requested", [])

    if not requested:
        return

    st.divider()
    st.markdown(
        f"##### 4.  Results &nbsp;<span style='font-size:.8rem;color:#f5c000;"
        f"opacity:.7;font-weight:400;'>({len(results)} of {len(requested)} model"
        f"{'s' if len(requested) != 1 else ''} demixed)</span>",
        unsafe_allow_html=True,
    )

    # Errors / warnings for failed models
    for m in requested:
        if m not in results:
            err = errors.get(m)
            if err:
                st.error(f"**{MODEL_CATALOG[m]['display']}** failed — {err}")
            else:
                st.warning(f"**{MODEL_CATALOG[m]['display']}** completed but returned no audio.")

    # Timings + hint to use sub-tabs
    if results:
        timings = st.session_state.get("demix_timings", {})
        _WAVE_BULLET = (
            "<span style='display:inline-flex;align-items:center;gap:2px;"
            "margin-right:7px;vertical-align:middle;'>"
            "<span style='width:2px;height:6px;background:#f5c000;border-radius:1px;display:inline-block;'></span>"
            "<span style='width:2px;height:12px;background:#f5c000;border-radius:1px;display:inline-block;'></span>"
            "<span style='width:2px;height:8px;background:#f5c000;border-radius:1px;display:inline-block;'></span>"
            "<span style='width:2px;height:14px;background:#f5c000;border-radius:1px;display:inline-block;'></span>"
            "<span style='width:2px;height:6px;background:#f5c000;border-radius:1px;display:inline-block;'></span>"
            "</span>"
        )
        lines = []
        for m in requested:
            if m not in timings:
                continue
            t = timings[m]
            t_str = f"{int(t//60)}m {int(t%60)}s" if t >= 60 else f"{t:.1f}s"
            lines.append(
                f"<div style='margin:4px 0;'>{_WAVE_BULLET}"
                f"<span style='color:#f5e8c0;font-weight:600;'>{MODEL_CATALOG[m]['display']}</span>"
                f"<span style='color:#b08800;'> — ⏱ {t_str}</span></div>"
            )
        if lines:
            st.markdown(
                "<div style='margin-top:4px;'>"
                "<span style='color:#f5c000;font-weight:700;'>Demix timings</span>"
                "<div style='margin-top:6px;'>" + "".join(lines) + "</div></div>",
                unsafe_allow_html=True,
            )


# ── Page router ───────────────────────────────────────────────────────────────


_active = st.session_state.active_block
if _active == "music_demixing":
    render_music_demixing_page()
elif _active == "models_info":
    render_models_page()
elif _active.startswith("result_"):
    _result_model = _active[len("result_"):]
    if _result_model in st.session_state.get("demix_results", {}):
        render_result_page(_result_model)
    else:
        st.warning("No result available for this model. Run demixing first.")
        st.session_state.active_block = "music_demixing"
        st.rerun()
else:
    st.info("Select a block from the sidebar.")