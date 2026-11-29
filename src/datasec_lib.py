"""Shared code for the DataSEC project: config, audio loading, log-Mel, models, perturbations.
The model definitions and the feature pipeline are copied unchanged from notebooks/01_midterm_baseline.ipynb."""
import json, random
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio, torchvision, soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / "configs" / "config.json"))
N_SAMPLES = int(CFG["sr"] * CFG["duration"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_wav(path, sr=CFG["sr"]):
    """Read with soundfile (torchaudio.load needs torchcodec in torchaudio>=2.9), mono, resample to 22.05 kHz."""
    w, s = sf.read(path, dtype="float32", always_2d=True)
    w = torch.from_numpy(w.mean(1))[None]
    return torchaudio.functional.resample(w, s, sr) if s != sr else w


def centre_crop_pad(x):
    """Same rule as the Midterm val/test pipeline: centre crop if longer than 4 s, zero-pad at the end if shorter.
    Returns the 4 s waveform and the number of valid (non-padded) samples."""
    T = x.shape[1]
    if T >= N_SAMPLES:
        s = (T - N_SAMPLES) // 2
        return x[:, s:s + N_SAMPLES], N_SAMPLES
    return F.pad(x, (0, N_SAMPLES - T)), T


class LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(CFG["sr"], CFG["n_fft"], CFG["win_length"], CFG["hop_length"],
                                                        f_min=CFG["f_min"], f_max=CFG["f_max"], n_mels=CFG["n_mels"], power=2.0)
        self.to_db = torchaudio.transforms.AmplitudeToDB("power", top_db=80)

    def forward(self, wav, normalise=True):          # wav: (B, T) -> (B, 1, 128, 345)
        spec = self.to_db(self.mel(wav))
        if normalise:                                  # per-clip normalisation, as in the Midterm
            m = spec.mean((1, 2), keepdim=True); sd = spec.std((1, 2), keepdim=True)
            spec = (spec - m) / (sd + 1e-6)
        return spec.unsqueeze(1)


# ---------------------------------------------------------------- models (identical to the Midterm notebook)
def conv_block(i, o, pool=(2, 2)):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(pool))


class SmallCNN(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.f = nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))
    def forward(self, x):
        return self.head(self.f(x).mean((2, 3)))


class MobileNetV3S(nn.Module):
    def __init__(self, n_cls, pretrained=True):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = torchvision.models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
        self.m = m
    def forward(self, x):
        return self.m(x.repeat(1, 3, 1, 1))


class CRNN(nn.Module):
    def __init__(self, n_cls, n_mels=CFG["n_mels"]):
        super().__init__()
        self.cnn = nn.Sequential(conv_block(1, 32, (2, 2)), conv_block(32, 64, (2, 2)),
                                 conv_block(64, 128, (2, 1)), conv_block(128, 128, (2, 1)))
        self.gru = nn.GRU(128 * (n_mels // 16), 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))
    def forward(self, x):
        h = self.cnn(x); B, C, M, T = h.shape
        o, _ = self.gru(h.permute(0, 3, 1, 2).reshape(B, T, C * M))
        return self.head(o.mean(1))


MODELS = {"small_cnn": SmallCNN, "mobilenetv3_small": MobileNetV3S, "crnn": CRNN}


def load_model(name, ckpt, n_cls=22):
    m = MODELS[name](n_cls, pretrained=False) if name == "mobilenetv3_small" else MODELS[name](n_cls)
    m.load_state_dict(torch.load(ckpt, map_location="cpu")); return m.to(DEVICE).eval()


# ---------------------------------------------------------------- perturbations (test time only)
# Waveform-level perturbations take (B, T) float tensors plus valid lengths; spectrogram-level perturbation
# (frequency masking) is applied to the normalised log-Mel. All randomness comes from a torch.Generator.
PERTURBATIONS = {
    "white_noise": dict(kind="wave", unit="SNR dB",          levels=[20, 10, 0]),
    "gain":        dict(kind="wave", unit="gain dB",         levels=[-12, -6, 6]),
    "time_shift":  dict(kind="wave", unit="shift s",         levels=[0.5, 1.0, 2.0]),
    "time_mask":   dict(kind="wave", unit="masked fraction", levels=[0.10, 0.25, 0.50]),
    "freq_mask":   dict(kind="spec", unit="masked Mel bins", levels=[16, 32, 64]),
    "mix_other":   dict(kind="wave", unit="SNR dB",          levels=[10, 5, 0]),
}


def _power(x, valid):
    mask = (torch.arange(x.shape[1], device=x.device)[None] < valid[:, None]).float()
    return (x ** 2 * mask).sum(1) / valid.clamp(min=1)


def apply_wave(kind, level, wav, valid, g, other=None):
    """wav (B,T), valid (B,), g torch.Generator on wav.device, other (B,T) = waveform of a clip of ANOTHER class."""
    B, T = wav.shape
    if kind == "white_noise":                       # additive Gaussian noise at the requested SNR (measured on the non-padded part)
        noise = torch.randn(B, T, generator=g, device=wav.device)
        scale = torch.sqrt(_power(wav, valid) / (10 ** (level / 10)) / noise.pow(2).mean(1).clamp(min=1e-12))
        return wav + noise * scale[:, None]
    if kind == "mix_other":                         # interfering sound from a different class at the requested SNR
        full = torch.full_like(valid, T)
        scale = torch.sqrt(_power(wav, valid) / (10 ** (level / 10)) / _power(other, full).clamp(min=1e-12))
        return wav + other * scale[:, None]
    if kind == "gain":
        return wav * 10 ** (level / 20)
    if kind == "time_shift":                        # circular shift by `level` seconds
        return torch.roll(wav, int(level * CFG["sr"]), dims=1)
    if kind == "time_mask":                         # 4 random intervals, each level*T/4 long (total = level * 4 s), set to zero
        out = wav.clone(); seg = int(level * T / 4)
        for b in range(B):
            for _ in range(4):
                s = int(torch.randint(0, T - seg + 1, (1,), generator=g, device=wav.device))
                out[b, s:s + seg] = 0
        return out
    raise ValueError(kind)


def apply_spec(kind, level, spec, g):
    """freq_mask: 2 random bands of level/2 Mel bins each, set to 0 (= the per-clip mean after normalisation)."""
    out = spec.clone(); B, _, M, _ = out.shape; w = level // 2
    for b in range(B):
        for _ in range(2):
            s = int(torch.randint(0, M - w + 1, (1,), generator=g, device=spec.device))
            out[b, :, s:s + w, :] = 0
    return out
