# %%
import random
import wave
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

from config import (
    DEDUPLICATED_PATHOLOGICAL_CSV,
    MFCC_DIR,
    PREPED_DIR,
    RAW_HEALTHY_DIR,
    RAW_PATHOLOGICAL_DIR,
)

# %% [markdown]
# ## Configuration

# %%
REC_TYPE = "phrase"
# REC_TYPE = "a_n"
# REC_TYPE = "i_n"
# REC_TYPE = "u_n"

RANDOM_STATE = 100
SAMPLE_RATE = 50000  # Keep full native 50 kHz bandwidth (5-25 kHz carries key pathology cues)
N_FFT = 2048
HOP_LENGTH_MEL = 512
HOP_LENGTH_RICH = 1024
N_MELS = 80
MAX_DURATION_SEC = 4.0

EPOCHS = 40
BATCH_SIZE = 32
USE_EXTRA_PATHOLOGICAL = True  # Add disjoint pathological speakers to train split only (balanced sampler)
MODELS_TO_RUN = ["att_rich", "hybrid_mel", "hybrid_rich"]

torch.set_num_threads(2)


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# %% [markdown]
# ## Audio loading & 50 kHz feature extraction / caching


# %%
def resolve_wav_path(row: pd.Series) -> Path:
    pid = str(row["person_id"])
    rec = str(row["recording"])
    subfolder = "sentences" if rec == "phrase" else "vowels"
    filename = f"{pid}-{rec}.wav"

    if int(row["label"]) == 0:
        return RAW_HEALTHY_DIR / pid / subfolder / filename
    return RAW_PATHOLOGICAL_DIR / str(row["type"]) / pid / subfolder / filename


def _read_wav_peak_norm(file_path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(file_path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    duration = len(y) / SAMPLE_RATE
    peak = np.max(np.abs(y))
    if peak > 1e-8:
        y = y / peak
    return y, duration


def _load_or_extract_mel(df: pd.DataFrame, cache_path: Path, desc: str) -> dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"Loading cached 50 kHz Mel cache from: {cache_path}")
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    target_len = int(SAMPLE_RATE * MAX_DURATION_SEC)
    target_frames = 1 + (target_len // HOP_LENGTH_MEL)
    mels, vfs, durs, ys, pids = [], [], [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        wav_path = resolve_wav_path(row)
        if not wav_path.exists():
            continue
        y, dur = _read_wav_peak_norm(wav_path)
        n_valid = min(target_frames, max(1, 1 + len(y) // HOP_LENGTH_MEL))
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode="constant")
        else:
            y = y[:target_len]

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH_MEL,
            n_mels=N_MELS,
            fmin=20,
            fmax=SAMPLE_RATE // 2,
        )
        log_mel = librosa.power_to_db(mel, ref=1.0).astype(np.float16)
        mels.append(log_mel[:, :target_frames])
        vfs.append(n_valid)
        durs.append(dur)
        ys.append(int(row["label"]))
        pids.append(str(row["person_id"]))

    result = {
        "mel": np.stack(mels),
        "valid_frames": np.array(vfs, dtype=np.int16),
        "durations": np.array(durs, dtype=np.float32),
        "y": np.array(ys, dtype=np.float32),
        "pids": np.array(pids),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    print(f"Saved 50 kHz Mel cache to: {cache_path}")
    return result


def _load_or_extract_rich(df: pd.DataFrame, cache_path: Path, desc: str) -> dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"Loading cached 50 kHz rich sequence cache from: {cache_path}")
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    target_len = int(SAMPLE_RATE * MAX_DURATION_SEC)
    target_frames = 1 + (target_len // HOP_LENGTH_RICH)
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)
    hi_idx = np.where(freqs >= 3000)[0]
    band_splits = np.array_split(hi_idx, 32)
    mel_fb = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=64, fmin=20, fmax=SAMPLE_RATE // 2
    )

    seqs, vfs, durs, ys, pids = [], [], [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        wav_path = resolve_wav_path(row)
        if not wav_path.exists():
            continue
        y, dur = _read_wav_peak_norm(wav_path)
        n_valid = min(target_frames, max(1, 1 + len(y) // HOP_LENGTH_RICH))
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode="constant")
        else:
            y = y[:target_len]

        S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH_RICH))
        P = S**2

        mel = librosa.power_to_db(mel_fb @ P + 1e-12, ref=1.0)
        hi_bands = np.stack(
            [librosa.power_to_db(P[b].mean(axis=0) + 1e-12, ref=1.0) for b in band_splits],
            axis=0,
        )
        flat = librosa.feature.spectral_flatness(S=S + 1e-12)
        cent = librosa.feature.spectral_centroid(S=S, sr=SAMPLE_RATE) / (SAMPLE_RATE / 2)
        bw = librosa.feature.spectral_bandwidth(S=S, sr=SAMPLE_RATE) / (SAMPLE_RATE / 2)
        ro85 = librosa.feature.spectral_rolloff(S=S, sr=SAMPLE_RATE, roll_percent=0.85) / (SAMPLE_RATE / 2)
        ro95 = librosa.feature.spectral_rolloff(S=S, sr=SAMPLE_RATE, roll_percent=0.95) / (SAMPLE_RATE / 2)
        contrast = librosa.feature.spectral_contrast(S=S, sr=SAMPLE_RATE, n_bands=6, fmin=100.0)
        zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH_RICH)
        rms = np.log(librosa.feature.rms(S=S) + 1e-8)

        seq = np.concatenate([mel, hi_bands, flat, cent, bw, ro85, ro95, contrast, zcr, rms], axis=0)
        seqs.append(seq[:, :target_frames].astype(np.float16))
        vfs.append(n_valid)
        durs.append(dur)
        ys.append(int(row["label"]))
        pids.append(str(row["person_id"]))

    result = {
        "seq": np.stack(seqs),
        "vf": np.array(vfs, dtype=np.int16),
        "dur": np.array(durs, dtype=np.float32),
        "y": np.array(ys, dtype=np.float32),
        "pids": np.array(pids),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    print(f"Saved 50 kHz rich sequence cache to: {cache_path}")
    return result


def pool_time_2x(mel: np.ndarray, vf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = (mel.shape[-1] // 2) * 2
    m = mel[:, :, :T].reshape(mel.shape[0], mel.shape[1], T // 2, 2).mean(axis=-1)
    v = np.clip((vf + 1) // 2, 1, T // 2)
    return m.astype(np.float32), v.astype(np.int64)


def extract_global_stats(
    mels: np.ndarray,
    vfs: np.ndarray,
    durs: np.ndarray,
    pids: np.ndarray,
    df_meta: pd.DataFrame,
    desc: str,
) -> np.ndarray:
    feats = []
    for m, v in tqdm(zip(mels, vfs), total=len(mels), desc=desc):
        x = m[:, : int(v)].astype(np.float32)
        energy = x.mean(axis=0)
        thr = np.percentile(energy, 25)
        xa = x[:, energy >= thr] if (energy >= thr).sum() >= 5 else x

        d1 = librosa.feature.delta(x)
        d2 = librosa.feature.delta(x, order=2)
        mf = librosa.feature.mfcc(S=x, n_mfcc=40)
        dmf = librosa.feature.delta(mf)
        d2mf = librosa.feature.delta(mf, order=2)

        b_means = [x[i : i + 10].mean() for i in range(0, 80, 10)]
        b_stds = [x[i : i + 10].std() for i in range(0, 80, 10)]
        b_ratios = [b_means[i] - b_means[0] for i in range(1, 8)]

        feats.append(
            np.concatenate(
                [
                    x.mean(1),
                    x.std(1),
                    np.percentile(x, 10, axis=1),
                    np.percentile(x, 50, axis=1),
                    np.percentile(x, 90, axis=1),
                    xa.mean(1),
                    xa.std(1),
                    d1.std(1),
                    d2.std(1),
                    mf.mean(1),
                    mf.std(1),
                    dmf.std(1),
                    d2mf.std(1),
                    np.array(b_means + b_stds + b_ratios, dtype=np.float32),
                ]
            )
        )
    F_arr = np.nan_to_num(np.stack(feats).astype(np.float32))

    vq_cols = ["jitter_local", "jitter_rap", "shimmer_local", "shimmer_apq3", "hnr"]
    meta_idx = df_meta.assign(pid_s=df_meta["person_id"].astype(str)).set_index("pid_s")[vq_cols]
    vq_arr = meta_idx.loc[pids].values.astype(np.float32)

    return np.hstack([F_arr, vq_arr, durs[:, None].astype(np.float32)]).astype(np.float32)


# %% [markdown]
# ## Augmentation & model definition


# %%
def spec_augment(x: torch.Tensor, fmask: int = 12, tmask: int = 24, p: float = 0.75) -> torch.Tensor:
    out = x.clone()
    B, C_d, T_d = out.shape
    for i in range(B):
        if random.random() < p:
            f = random.randint(1, fmask)
            f0 = random.randint(0, max(0, C_d - f))
            out[i, f0 : f0 + f, :] = 0.0
        if random.random() < p:
            t = random.randint(1, tmask)
            t0 = random.randint(0, max(0, T_d - t))
            out[i, :, t0 : t0 + t] = 0.0
        if random.random() < 0.35:
            out[i] += torch.randn_like(out[i]) * 0.05
    return out


class MaskedAttentiveStatsPool(nn.Module):
    """Learnable attentive mean+std pooling ignoring zero-padded tail frames."""

    def __init__(self, ch: int, hidden: int = 32):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(ch, hidden, 1),
            nn.Tanh(),
            nn.Conv1d(hidden, 1, 1),
        )

    def forward(self, h: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
        T = h.shape[2]
        mask = torch.arange(T, device=h.device).unsqueeze(0) < vf.unsqueeze(1)
        logits = self.attn(h).squeeze(1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(1)
        mean = (h * w).sum(dim=2)
        var = (((h - mean.unsqueeze(2)) ** 2) * w).sum(dim=2)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=1)


class TDNNResBlock(nn.Module):
    def __init__(self, ch: int, k: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.conv = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
        )
        self.se = nn.Sequential(
            nn.Linear(ch, ch // 4),
            nn.SiLU(inplace=True),
            nn.Linear(ch // 4, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        w = self.se(h.mean(dim=2)).unsqueeze(2)
        return F.silu(x + h * w)


class VoiceTDNN(nn.Module):
    """Frequency-aware dilated 1D ResNet-SE with masked attentive statistics pooling
    and optional global acoustic feature fusion branch."""

    def __init__(self, in_ch: int, stat_dim: int = 0, hidden: int = 64, dropout: float = 0.35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 5, padding=2, bias=False),
            nn.BatchNorm1d(hidden),
            nn.SiLU(inplace=True),
        )
        self.b1 = TDNNResBlock(hidden, 3, dilation=1, dropout=0.15)
        self.b2 = TDNNResBlock(hidden, 3, dilation=2, dropout=0.15)
        self.b3 = TDNNResBlock(hidden, 3, dilation=4, dropout=0.15)
        self.proj = nn.Sequential(
            nn.Conv1d(hidden * 3, hidden * 2, 1, bias=False),
            nn.BatchNorm1d(hidden * 2),
            nn.SiLU(inplace=True),
        )
        self.pool = MaskedAttentiveStatsPool(hidden * 2)
        self.stat_dim = stat_dim
        if stat_dim > 0:
            self.stat_net = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(stat_dim, 96),
                nn.BatchNorm1d(96),
                nn.SiLU(inplace=True),
                nn.Dropout(0.35),
                nn.Linear(96, 64),
                nn.SiLU(inplace=True),
            )
            head_in = hidden * 4 + 64
        else:
            head_in = hidden * 4

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self, x: torch.Tensor, vf: torch.Tensor, s: torch.Tensor | None = None
    ) -> torch.Tensor:
        h1 = self.b1(self.stem(x))
        h2 = self.b2(h1)
        h3 = self.b3(h2)
        h = self.proj(torch.cat([h1, h2, h3], dim=1))
        feat = self.pool(h, vf)
        if self.stat_dim > 0 and s is not None:
            feat = torch.cat([feat, self.stat_net(s)], dim=1)
        return self.head(feat).squeeze(1)


# %% [markdown]
# ## Training & evaluation


# %%
def train_model(
    name: str,
    X_tr_full: np.ndarray,
    y_tr_full: np.ndarray,
    vf_tr_full: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    vf_te: np.ndarray,
    S_tr_full: np.ndarray | None = None,
    S_te: np.ndarray | None = None,
    extra: tuple | None = None,
    lr: float = 1e-3,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, float]]:
    set_seed(seed)
    idx = np.arange(len(y_tr_full))
    tr_i, va_i = train_test_split(
        idx, test_size=0.15, random_state=RANDOM_STATE, stratify=y_tr_full
    )

    X_tr, y_tr, vf_tr = X_tr_full[tr_i], y_tr_full[tr_i], vf_tr_full[tr_i]
    X_va, y_va, vf_va = X_tr_full[va_i], y_tr_full[va_i], vf_tr_full[va_i]
    S_tr = S_tr_full[tr_i] if S_tr_full is not None else None
    S_va = S_tr_full[va_i] if S_tr_full is not None else None

    if extra is not None:
        eX, ey, evf, eS = extra
        X_tr = np.concatenate([X_tr, eX], axis=0)
        y_tr = np.concatenate([y_tr, ey], axis=0)
        vf_tr = np.concatenate([vf_tr, evf], axis=0)
        if S_tr is not None and eS is not None:
            S_tr = np.concatenate([S_tr, eS], axis=0)

    # Per-frequency-bin standardization using ONLY training split statistics
    mu = X_tr.mean(axis=(0, 2), keepdims=True)
    sd = X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd
    X_te_n = (X_te - mu) / sd

    if S_tr is not None:
        scaler = StandardScaler()
        S_tr = scaler.fit_transform(S_tr).astype(np.float32)
        S_va = scaler.transform(S_va).astype(np.float32)
        S_te_n = scaler.transform(S_te).astype(np.float32)
        ds = TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(y_tr),
            torch.from_numpy(vf_tr),
            torch.from_numpy(S_tr),
        )
        va_S_t = torch.from_numpy(S_va).to(DEVICE)
        te_S_t = torch.from_numpy(S_te_n).to(DEVICE)
        stat_dim = S_tr.shape[1]
    else:
        ds = TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(y_tr),
            torch.from_numpy(vf_tr),
        )
        va_S_t = None
        te_S_t = None
        stat_dim = 0

    if extra is not None:
        counts = np.bincount(y_tr.astype(int))
        weights = np.array([1.0 / counts[int(c)] for c in y_tr], dtype=np.float64)
        sampler = WeightedRandomSampler(weights, num_samples=len(y_tr), replacement=True)
        train_loader = DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler)
    else:
        train_loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    va_X_t = torch.from_numpy(X_va).to(DEVICE)
    va_vf_t = torch.from_numpy(vf_va).to(DEVICE)
    te_X_t = torch.from_numpy(X_te_n).to(DEVICE)
    te_vf_t = torch.from_numpy(vf_te).to(DEVICE)

    model = VoiceTDNN(X_tr.shape[1], stat_dim=stat_dim, hidden=64, dropout=0.35).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_test_probs = None
    best_metrics = {}

    epoch_bar = tqdm(range(1, EPOCHS + 1), desc=name)
    for epoch in epoch_bar:
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            xb = batch[0].to(DEVICE)
            yb = batch[1].to(DEVICE)
            vfb = batch[2].to(DEVICE)
            sb = batch[3].to(DEVICE) if stat_dim > 0 else None

            xb = spec_augment(xb)
            yb_smooth = yb * 0.92 + 0.04
            if random.random() < 0.4:
                lam = float(np.random.beta(0.3, 0.3))
                perm = torch.randperm(xb.size(0), device=DEVICE)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                yb_smooth = lam * yb_smooth + (1.0 - lam) * yb_smooth[perm]
                vfb = torch.maximum(vfb, vfb[perm])
                if sb is not None:
                    sb = lam * sb + (1.0 - lam) * sb[perm]

            optimizer.zero_grad()
            logits = model(xb, vfb, sb)
            loss = criterion(logits, yb_smooth)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += loss.item() * yb.size(0)

        scheduler.step()
        train_loss = running_loss / len(ds)

        model.eval()
        with torch.no_grad():
            val_logits = model(va_X_t, va_vf_t, va_S_t)
            val_loss = criterion(val_logits, torch.from_numpy(y_va).to(DEVICE)).item()
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_preds = (val_probs >= 0.5).astype(int)
            val_acc = accuracy_score(y_va, val_preds)
            val_auc = roc_auc_score(y_va, val_probs)

        epoch_bar.set_postfix(
            tr_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_acc:.4f}",
            val_auc=f"{val_auc:.4f}",
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            with torch.no_grad():
                best_test_probs = torch.sigmoid(model(te_X_t, te_vf_t, te_S_t)).cpu().numpy()
            best_metrics = {
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_auc": val_auc,
            }

    preds = (best_test_probs >= 0.5).astype(int)
    best_metrics.update(
        {
            "test_acc": accuracy_score(y_te, preds),
            "test_auc": roc_auc_score(y_te, best_test_probs),
            "test_precision": precision_score(y_te, preds, zero_division=0),
            "test_recall": recall_score(y_te, preds, zero_division=0),
            "test_f1": f1_score(y_te, preds, zero_division=0),
        }
    )
    tqdm.write(
        f"[{name}] Best ep={best_metrics['epoch']:02d} | "
        f"Val L={best_metrics['val_loss']:.4f}, Acc={best_metrics['val_acc']:.4f}, AUC={best_metrics['val_auc']:.4f} | "
        f"Test Acc={best_metrics['test_acc']:.4f}, AUC={best_metrics['test_auc']:.4f}, F1={best_metrics['test_f1']:.4f}"
    )
    return best_test_probs, best_metrics


# %% [markdown]
# ## Main pipeline


# %%
def main() -> None:
    csv_path = PREPED_DIR / f"bin-{REC_TYPE}.csv"
    df_bp = pd.read_csv(csv_path)

    mel_bp_data = _load_or_extract_mel(
        df_bp, MFCC_DIR / f"bin-{REC_TYPE}-50k-mel.npz", f"Extracting bin-{REC_TYPE} 50k Mel"
    )
    rich_bp_data = _load_or_extract_rich(
        df_bp, MFCC_DIR / f"bin-{REC_TYPE}-50k-rich.npz", f"Extracting bin-{REC_TYPE} 50k Rich"
    )

    mel_bp, vf_bp = pool_time_2x(
        mel_bp_data["mel"].astype(np.float32), mel_bp_data["valid_frames"]
    )
    y_bp = mel_bp_data["y"].astype(np.float32)
    dur_bp = mel_bp_data["durations"]
    pids_bp = mel_bp_data["pids"]

    # Align rich sequence array to mel person_id order
    rich_bp_map = {p: i for i, p in enumerate(rich_bp_data["pids"])}
    rich_bp = rich_bp_data["seq"][[rich_bp_map[p] for p in pids_bp]].astype(np.float32)

    S_bp = extract_global_stats(
        mel_bp_data["mel"], mel_bp_data["valid_frames"], dur_bp, pids_bp, df_bp, "Global stats (bin)"
    )

    extra_mel = extra_rich = extra_vf = extra_y = extra_S = None
    if USE_EXTRA_PATHOLOGICAL:
        df_p = pd.read_csv(DEDUPLICATED_PATHOLOGICAL_CSV).dropna()
        df_p = df_p[df_p["recording"] == REC_TYPE].copy()
        bp_pid_set = set(df_bp["person_id"].astype(str))
        df_extra = df_p[~df_p["person_id"].astype(str).isin(bp_pid_set)].copy()

        mel_ex_data = _load_or_extract_mel(
            df_extra,
            MFCC_DIR / f"extra-{REC_TYPE}-50k-mel.npz",
            f"Extracting extra-{REC_TYPE} 50k Mel",
        )
        rich_ex_data = _load_or_extract_rich(
            df_extra,
            MFCC_DIR / f"extra-{REC_TYPE}-50k-rich.npz",
            f"Extracting extra-{REC_TYPE} 50k Rich",
        )

        extra_mel, extra_vf = pool_time_2x(
            mel_ex_data["mel"].astype(np.float32), mel_ex_data["valid_frames"]
        )
        extra_y = mel_ex_data["y"].astype(np.float32)
        pids_ex = mel_ex_data["pids"]
        rich_ex_map = {p: i for i, p in enumerate(rich_ex_data["pids"])}
        extra_rich = rich_ex_data["seq"][[rich_ex_map[p] for p in pids_ex]].astype(np.float32)
        extra_S = extract_global_stats(
            mel_ex_data["mel"],
            mel_ex_data["valid_frames"],
            mel_ex_data["durations"],
            pids_ex,
            df_extra,
            "Global stats (extra)",
        )
        print(f"Loaded {len(extra_y)} extra disjoint pathological training speakers.")

    # Exact same 80/20 stratified split as src/ml/4_binary_training.py
    tr_full, te_i = train_test_split(
        np.arange(len(y_bp)), test_size=0.2, random_state=RANDOM_STATE, stratify=y_bp
    )
    y_te = y_bp[te_i]
    print(f"Hold-out split -> Train+Val: {len(tr_full)}, Test: {len(te_i)}")

    all_probs = []
    if "att_rich" in MODELS_TO_RUN:
        ex_arg = (extra_rich, extra_y, extra_vf, None) if USE_EXTRA_PATHOLOGICAL else None
        p, _ = train_model(
            "1. AttTDNN 110ch-rich",
            rich_bp[tr_full], y_bp[tr_full], vf_bp[tr_full],
            rich_bp[te_i], y_te, vf_bp[te_i],
            extra=ex_arg, lr=1e-3, seed=101,
        )
        all_probs.append(p)

    if "hybrid_mel" in MODELS_TO_RUN:
        ex_arg = (extra_mel, extra_y, extra_vf, extra_S) if USE_EXTRA_PATHOLOGICAL else None
        p, _ = train_model(
            "2. Hybrid AttTDNN 80Mel+Stats",
            mel_bp[tr_full], y_bp[tr_full], vf_bp[tr_full],
            mel_bp[te_i], y_te, vf_bp[te_i],
            S_tr_full=S_bp[tr_full], S_te=S_bp[te_i],
            extra=ex_arg, lr=8e-4, seed=102,
        )
        all_probs.append(p)

    if "hybrid_rich" in MODELS_TO_RUN:
        ex_arg = (extra_rich, extra_y, extra_vf, extra_S) if USE_EXTRA_PATHOLOGICAL else None
        p, _ = train_model(
            "3. Hybrid AttTDNN 110ch+Stats",
            rich_bp[tr_full], y_bp[tr_full], vf_bp[tr_full],
            rich_bp[te_i], y_te, vf_bp[te_i],
            S_tr_full=S_bp[tr_full], S_te=S_bp[te_i],
            extra=ex_arg, lr=8e-4, seed=103,
        )
        all_probs.append(p)

    ens_probs = np.mean(all_probs, axis=0)
    ens_preds = (ens_probs >= 0.5).astype(int)

    print("\n" + "=" * 50)
    print(f"TEST RESULTS ({REC_TYPE}, ensemble of {len(all_probs)} model(s))")
    print("=" * 50)
    print(f"Accuracy:  {accuracy_score(y_te, ens_preds):.4f}")
    print(f"ROC AUC:   {roc_auc_score(y_te, ens_probs):.4f}")
    print(f"Precision: {precision_score(y_te, ens_preds, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_te, ens_preds, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_te, ens_preds, zero_division=0):.4f}")


if __name__ == "__main__":
    main()
