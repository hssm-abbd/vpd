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
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import (
    DEDUPLICATED_PATHOLOGICAL_CSV,
    HEALTHY_CSV,
    MFCC_DIR,
    PREPED_DIR,
    RAW_HEALTHY_DIR,
    RAW_PATHOLOGICAL_DIR,
)

# %% [markdown]
# ## Configuration

# %%
RANDOM_STATE = 100
SAMPLE_RATE = 50000
N_FFT = 2048
N_MELS = 80

# Best combination from multi-recording experiments: phrase + iau (AUC 0.9503)
USE_PHRASE = True
USE_IAU = True
USE_VOWELS = False  # Set True to also fuse a_n, i_n, u_n via shared encoder

EPOCHS = 35
BATCH_SIZE = 32
LEARNING_RATE = 8e-4
MODELS_TO_RUN = ["pure_tdnn", "hybrid_tdnn"]  # Equal-weight ensemble

torch.set_num_threads(2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# %% [markdown]
# ## Audio loading & 50 kHz multi-recording caching


# %%
def _read_wav_50k(path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    dur = len(y) / SAMPLE_RATE
    peak = np.max(np.abs(y))
    if peak > 1e-8:
        y = y / peak
    return y, dur


def _mel_to_stats(log_mel: np.ndarray, n_mfcc: int = 30) -> np.ndarray:
    energy = log_mel.mean(axis=0)
    thr = np.percentile(energy, 25)
    xa = log_mel[:, energy >= thr] if (energy >= thr).sum() >= 5 else log_mel
    d1 = librosa.feature.delta(log_mel) if log_mel.shape[1] >= 9 else np.zeros_like(log_mel)
    mf = librosa.feature.mfcc(S=log_mel, n_mfcc=n_mfcc)
    dmf = librosa.feature.delta(mf) if mf.shape[1] >= 9 else np.zeros_like(mf)
    b_means = [log_mel[i : i + 10].mean() for i in range(0, N_MELS, 10)]
    b_stds = [log_mel[i : i + 10].std() for i in range(0, N_MELS, 10)]
    b_ratios = [b_means[i] - b_means[0] for i in range(1, 8)]
    return np.nan_to_num(
        np.concatenate(
            [
                log_mel.mean(1),
                log_mel.std(1),
                np.percentile(log_mel, 10, axis=1),
                np.percentile(log_mel, 50, axis=1),
                np.percentile(log_mel, 90, axis=1),
                xa.mean(1),
                xa.std(1),
                d1.std(1),
                mf.mean(1),
                mf.std(1),
                dmf.std(1),
                np.array(b_means + b_stds + b_ratios, dtype=np.float32),
            ]
        ).astype(np.float32)
    )


def _load_or_extract_rec(
    bp_df: pd.DataFrame, rec_name: str, hop: int, max_sec: float, is_sentence: bool = False
) -> dict[str, np.ndarray]:
    cache_path = MFCC_DIR / f"bin-{rec_name}-50k-mel.npz"
    if cache_path.exists():
        print(f"Loading cached 50 kHz {rec_name} from: {cache_path}")
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    mel_fb = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=20, fmax=SAMPLE_RATE // 2)
    sub = "sentences" if is_sentence else "vowels"
    target_frames = 1 + int(SAMPLE_RATE * max_sec) // hop
    N = len(bp_df)

    mels = np.zeros((N, N_MELS, target_frames), dtype=np.float16)
    vfs = np.zeros(N, dtype=np.int16)
    durs = np.zeros(N, dtype=np.float32)
    present = np.zeros(N, dtype=bool)
    stats_list = [None] * N
    stat_dim = 0

    for i, (_, row) in enumerate(tqdm(bp_df.iterrows(), total=N, desc=f"Extracting 50k {rec_name}")):
        pid, lbl = str(row["person_id"]), int(row["label"])
        p = (
            RAW_HEALTHY_DIR / pid / sub / f"{pid}-{rec_name}.wav"
            if lbl == 0
            else RAW_PATHOLOGICAL_DIR / str(row["type"]) / pid / sub / f"{pid}-{rec_name}.wav"
        )
        if not p.exists():
            continue
        y, dur = _read_wav_50k(p)
        durs[i] = dur
        present[i] = True
        P = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=hop)) ** 2
        lm = librosa.power_to_db(mel_fb @ P + 1e-12, ref=1.0).astype(np.float32)
        st = _mel_to_stats(lm)
        stats_list[i] = st
        stat_dim = len(st)
        nv = min(target_frames, lm.shape[1])
        vfs[i] = max(1, nv)
        mels[i, :, :nv] = lm[:, :nv].astype(np.float16)

    stats = np.zeros((N, stat_dim), dtype=np.float32)
    for i, s in enumerate(stats_list):
        if s is not None:
            stats[i] = s

    result = {"mel": mels, "vf": vfs, "dur": durs, "present": present, "stats": stats}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    print(f"Saved cache to: {cache_path}")
    return result


def pool_time_2x(mel: np.ndarray, vf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = (mel.shape[-1] // 2) * 2
    m = mel[:, :, :T].reshape(mel.shape[0], mel.shape[1], T // 2, 2).mean(axis=-1)
    v = np.clip((vf + 1) // 2, 1, T // 2)
    return m.astype(np.float32), v.astype(np.int64)


def load_multirec_data() -> dict:
    bp_df = pd.read_csv(PREPED_DIR / "bin-phrase.csv")
    bp_pids = bp_df["person_id"].astype(str).tolist()
    y = bp_df["label"].values.astype(np.float32)

    # phrase cache uses keys (mel, valid_frames, durations, y, pids)
    d_p = _load_or_extract_rec(bp_df, "phrase", hop=512, max_sec=4.0, is_sentence=True)
    if "pids" in d_p:
        p_map = {p: i for i, p in enumerate(d_p["pids"])}
        idx_p = [p_map[p] for p in bp_pids]
        mel_p_raw = d_p["mel"][idx_p]
        vf_p_raw = d_p["valid_frames"][idx_p]
        dur_p = d_p["durations"][idx_p].astype(np.float32)
    else:
        mel_p_raw, vf_p_raw, dur_p = d_p["mel"], d_p["vf"], d_p["dur"].astype(np.float32)

    xp, vfp = pool_time_2x(mel_p_raw.astype(np.float32), vf_p_raw)
    sp = np.stack(
        [_mel_to_stats(mel_p_raw[i, :, : int(vf_p_raw[i])].astype(np.float32)) for i in tqdm(range(len(y)), desc="Stats phrase")]
    )

    d_i = _load_or_extract_rec(bp_df, "iau", hop=8192, max_sec=40.0, is_sentence=False)
    xi = d_i["mel"].astype(np.float32)
    vfi = d_i["vf"].astype(np.int64)
    si = d_i["stats"].astype(np.float32)
    dur_i = d_i["dur"].astype(np.float32)

    v_mels, v_vfs, v_pres, v_stats, v_durs = [], [], [], [], []
    if USE_VOWELS:
        for r in ["a_n", "i_n", "u_n"]:
            d = _load_or_extract_rec(bp_df, r, hop=1024, max_sec=3.0, is_sentence=False)
            v_mels.append(d["mel"].astype(np.float32))
            v_vfs.append(d["vf"].astype(np.int64))
            v_pres.append(d["present"])
            v_stats.append(d["stats"].astype(np.float32))
            v_durs.append(d["dur"].astype(np.float32))
        xv = np.stack(v_mels, axis=1)
        vfv = np.stack(v_vfs, axis=1)
        vm = np.stack(v_pres, axis=1)
    else:
        xv = np.zeros((len(y), 1, N_MELS, 1), dtype=np.float32)
        vfv = np.ones((len(y), 1), dtype=np.int64)
        vm = np.zeros((len(y), 1), dtype=bool)

    # Parselmouth voice-quality CSV features
    h = pd.read_csv(HEALTHY_CSV).dropna()
    p = pd.read_csv(DEDUPLICATED_PATHOLOGICAL_CSV).dropna()
    all_df = pd.concat([h, p], ignore_index=True)
    all_df["pid_s"] = all_df["person_id"].astype(str)
    vq_cols = ["jitter_local", "jitter_rap", "shimmer_local", "shimmer_apq3", "hnr"]
    vqs = {}
    for r in ["phrase", "iau", "a_n", "i_n", "u_n"]:
        sub = all_df[all_df["recording"] == r].set_index("pid_s")[vq_cols]
        arr = np.zeros((len(bp_pids), len(vq_cols)), dtype=np.float32)
        for i, pid in enumerate(bp_pids):
            if pid in sub.index:
                arr[i] = sub.loc[pid].values
        vqs[r] = arr

    sv = [np.hstack([v_stats[k], vqs[r], v_durs[k][:, None]]) for k, r in enumerate(["a_n", "i_n", "u_n"])] if USE_VOWELS else []
    return {
        "y": y,
        "xp": xp, "vfp": vfp, "sp": np.hstack([sp, vqs["phrase"], dur_p[:, None]]),
        "xi": xi, "vfi": vfi, "si": np.hstack([si, vqs["iau"], dur_i[:, None]]),
        "xv": xv, "vfv": vfv, "vm": vm, "sv": sv,
    }


# %% [markdown]
# ## Model definition


# %%
def spec_aug(x: torch.Tensor, fmask: int = 10, tmask: int = 20, p: float = 0.7) -> torch.Tensor:
    out = x.clone()
    B, C_d, T_d = out.shape
    for i in range(B):
        if random.random() < p:
            f = random.randint(1, fmask)
            f0 = random.randint(0, max(0, C_d - f))
            out[i, f0 : f0 + f, :] = 0.0
        if random.random() < p:
            t = random.randint(1, max(1, min(tmask, T_d // 3)))
            t0 = random.randint(0, max(0, T_d - t))
            out[i, :, t0 : t0 + t] = 0.0
        if random.random() < 0.35:
            out[i] += torch.randn_like(out[i]) * 0.05
    return out


class MaskedAttentiveStatsPool(nn.Module):
    def __init__(self, ch: int, hidden: int = 24):
        super().__init__()
        self.attn = nn.Sequential(nn.Conv1d(ch, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, 1, 1))

    def forward(self, h: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
        T = h.shape[2]
        mask = torch.arange(T, device=h.device).unsqueeze(0) < vf.unsqueeze(1)
        logits = self.attn(h).squeeze(1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(1)
        mean = (h * w).sum(dim=2)
        var = (((h - mean.unsqueeze(2)) ** 2) * w).sum(dim=2)
        return torch.cat([mean, torch.sqrt(var.clamp(min=1e-6))], dim=1)


class TDNNBlock(nn.Module):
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
            nn.Linear(ch, max(8, ch // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(8, ch // 4), ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        return F.silu(x + h * self.se(h.mean(dim=2)).unsqueeze(2))


class BranchEncoder(nn.Module):
    def __init__(self, in_ch: int = N_MELS, hidden: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 5, padding=2, bias=False),
            nn.BatchNorm1d(hidden),
            nn.SiLU(inplace=True),
        )
        self.b1 = TDNNBlock(hidden, 3, dilation=1)
        self.b2 = TDNNBlock(hidden, 3, dilation=2)
        self.b3 = TDNNBlock(hidden, 3, dilation=4)
        self.proj = nn.Sequential(
            nn.Conv1d(hidden * 3, hidden * 2, 1, bias=False),
            nn.BatchNorm1d(hidden * 2),
            nn.SiLU(inplace=True),
        )
        self.pool = MaskedAttentiveStatsPool(hidden * 2)
        self.out_dim = hidden * 4

    def forward(self, x: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
        h1 = self.b1(self.stem(x))
        h2 = self.b2(h1)
        h3 = self.b3(h2)
        h = self.proj(torch.cat([h1, h2, h3], dim=1))
        return self.pool(h, vf)


class MultiRecVoiceNet(nn.Module):
    """Multi-stream attentive dilated 1D ResNet-SE fusing phrase, iau, optional vowels,
    and optional global acoustic summary statistics."""

    def __init__(
        self,
        use_phrase: bool = True,
        use_iau: bool = True,
        use_vowels: bool = False,
        stat_dim: int = 0,
        hidden: int = 48,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.use_phrase = use_phrase
        self.use_iau = use_iau
        self.use_vowels = use_vowels
        self.stat_dim = stat_dim

        total_dim = 0
        if use_phrase:
            self.enc_phrase = BranchEncoder(N_MELS, hidden)
            total_dim += self.enc_phrase.out_dim
        if use_iau:
            self.enc_iau = BranchEncoder(N_MELS, hidden)
            total_dim += self.enc_iau.out_dim
        if use_vowels:
            self.enc_vowel = BranchEncoder(N_MELS, hidden // 2 + 8)
            total_dim += self.enc_vowel.out_dim * 2
        if stat_dim > 0:
            self.stat_net = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(stat_dim, 128),
                nn.BatchNorm1d(128),
                nn.SiLU(inplace=True),
                nn.Dropout(0.4),
                nn.Linear(128, 64),
                nn.SiLU(inplace=True),
            )
            total_dim += 64

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_dim, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, xp=None, vfp=None, xi=None, vfi=None, xv=None, vfv=None, vm=None, s=None):
        feats = []
        if self.use_phrase:
            feats.append(self.enc_phrase(xp, vfp))
        if self.use_iau:
            feats.append(self.enc_iau(xi, vfi))
        if self.use_vowels:
            B, V, C, T = xv.shape
            e = self.enc_vowel(xv.view(B * V, C, T), vfv.view(B * V)).view(B, V, -1)
            m = vm.float().unsqueeze(-1)
            v_mean = (e * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            v_max = e.masked_fill(~vm.unsqueeze(-1), -1e9).max(dim=1).values
            v_max = torch.where(m.sum(dim=1) > 0, v_max, torch.zeros_like(v_max))
            feats.extend([v_mean, v_max])
        if self.stat_dim > 0 and s is not None:
            feats.append(self.stat_net(s))
        return self.head(torch.cat(feats, dim=1)).squeeze(1)


# %% [markdown]
# ## Training & evaluation


# %%
def _norm_seq(tr: np.ndarray, va: np.ndarray, te: np.ndarray, mask_tr: np.ndarray | None = None):
    if tr.ndim == 3:
        mu = tr.mean(axis=(0, 2), keepdims=True)
        sd = tr.std(axis=(0, 2), keepdims=True) + 1e-6
        return (tr - mu) / sd, (va - mu) / sd, (te - mu) / sd
    valid_tr = tr[mask_tr]
    mu = valid_tr.mean(axis=(0, 2), keepdims=True)
    sd = valid_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    return (tr - mu[None]) / sd[None], (va - mu[None]) / sd[None], (te - mu[None]) / sd[None]


def train_one_model(name: str, data: dict, use_stats: bool, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    set_seed(seed)
    y = data["y"]
    tr_full, te_i = train_test_split(np.arange(len(y)), test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    tr_i, va_i = train_test_split(tr_full, test_size=0.15, random_state=RANDOM_STATE, stratify=y[tr_full])

    xp_tr, xp_va, xp_te = _norm_seq(data["xp"][tr_i], data["xp"][va_i], data["xp"][te_i])
    xi_tr, xi_va, xi_te = _norm_seq(data["xi"][tr_i], data["xi"][va_i], data["xi"][te_i])
    if USE_VOWELS:
        xv_tr, xv_va, xv_te = _norm_seq(data["xv"][tr_i], data["xv"][va_i], data["xv"][te_i], data["vm"][tr_i])
    else:
        xv_tr, xv_va, xv_te = data["xv"][tr_i], data["xv"][va_i], data["xv"][te_i]

    if use_stats:
        parts_tr, parts_va, parts_te = [], [], []
        if USE_PHRASE:
            parts_tr.append(data["sp"][tr_i]); parts_va.append(data["sp"][va_i]); parts_te.append(data["sp"][te_i])
        if USE_IAU:
            parts_tr.append(data["si"][tr_i]); parts_va.append(data["si"][va_i]); parts_te.append(data["si"][te_i])
        if USE_VOWELS:
            for k in range(3):
                m_tr = data["vm"][tr_i, k]
                med = np.median(data["sv"][k][tr_i][m_tr], axis=0)
                a = data["sv"][k][tr_i].copy(); a[~m_tr] = med
                b = data["sv"][k][va_i].copy(); b[~data["vm"][va_i, k]] = med
                c = data["sv"][k][te_i].copy(); c[~data["vm"][te_i, k]] = med
                parts_tr.append(a); parts_va.append(b); parts_te.append(c)
        sc = StandardScaler()
        s_tr = sc.fit_transform(np.hstack(parts_tr)).astype(np.float32)
        s_va = sc.transform(np.hstack(parts_va)).astype(np.float32)
        s_te = sc.transform(np.hstack(parts_te)).astype(np.float32)
        stat_dim = s_tr.shape[1]
    else:
        s_tr = np.zeros((len(tr_i), 1), dtype=np.float32)
        s_va = np.zeros((len(va_i), 1), dtype=np.float32)
        s_te = np.zeros((len(te_i), 1), dtype=np.float32)
        stat_dim = 0

    ds = TensorDataset(
        torch.from_numpy(xp_tr), torch.from_numpy(data["vfp"][tr_i]),
        torch.from_numpy(xi_tr), torch.from_numpy(data["vfi"][tr_i]),
        torch.from_numpy(xv_tr), torch.from_numpy(data["vfv"][tr_i]), torch.from_numpy(data["vm"][tr_i]),
        torch.from_numpy(s_tr), torch.from_numpy(y[tr_i]),
    )
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    va_t = tuple(
        torch.from_numpy(a).to(DEVICE)
        for a in (xp_va, data["vfp"][va_i], xi_va, data["vfi"][va_i], xv_va, data["vfv"][va_i], data["vm"][va_i], s_va)
    )
    te_t = tuple(
        torch.from_numpy(a).to(DEVICE)
        for a in (xp_te, data["vfp"][te_i], xi_te, data["vfi"][te_i], xv_te, data["vfv"][te_i], data["vm"][te_i], s_te)
    )
    y_va, y_te = y[va_i], y[te_i]

    model = MultiRecVoiceNet(USE_PHRASE, USE_IAU, USE_VOWELS, stat_dim=stat_dim, hidden=48).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    crit = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_vp, best_tp = None, None
    best_info = ""

    bar = tqdm(range(1, EPOCHS + 1), desc=name)
    for ep in bar:
        model.train()
        running = 0.0
        for xp_b, vfp_b, xi_b, vfi_b, xv_b, vfv_b, vm_b, s_b, y_b in loader:
            xp_b, vfp_b = xp_b.to(DEVICE), vfp_b.to(DEVICE)
            xi_b, vfi_b = xi_b.to(DEVICE), vfi_b.to(DEVICE)
            xv_b, vfv_b, vm_b = xv_b.to(DEVICE), vfv_b.to(DEVICE), vm_b.to(DEVICE)
            s_b, y_b = s_b.to(DEVICE), y_b.to(DEVICE)

            if USE_PHRASE:
                xp_b = spec_aug(xp_b)
            if USE_IAU:
                xi_b = spec_aug(xi_b)
            if USE_VOWELS:
                B, V, C, T = xv_b.shape
                xv_b = spec_aug(xv_b.view(B * V, C, T), fmask=8, tmask=16).view(B, V, C, T)

            ys = y_b * 0.92 + 0.04
            if random.random() < 0.4:
                lam = float(np.random.beta(0.3, 0.3))
                perm = torch.randperm(y_b.size(0), device=DEVICE)
                xp_b = lam * xp_b + (1 - lam) * xp_b[perm]
                xi_b = lam * xi_b + (1 - lam) * xi_b[perm]
                xv_b = lam * xv_b + (1 - lam) * xv_b[perm]
                s_b = lam * s_b + (1 - lam) * s_b[perm]
                ys = lam * ys + (1 - lam) * ys[perm]
                vfp_b = torch.maximum(vfp_b, vfp_b[perm])
                vfi_b = torch.maximum(vfi_b, vfi_b[perm])
                vfv_b = torch.maximum(vfv_b, vfv_b[perm])
                vm_b = vm_b | vm_b[perm]

            opt.zero_grad()
            logits = model(xp_b, vfp_b, xi_b, vfi_b, xv_b, vfv_b, vm_b, s_b if use_stats else None)
            loss = crit(logits, ys)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            running += loss.item() * y_b.size(0)
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = model(*va_t[:-1], va_t[-1] if use_stats else None)
            vloss = crit(vl, torch.from_numpy(y_va).to(DEVICE)).item()
            vp = torch.sigmoid(vl).cpu().numpy()
            vacc = accuracy_score(y_va, vp >= 0.5)
            vauc = roc_auc_score(y_va, vp)
        bar.set_postfix(tr_loss=f"{running/len(ds):.4f}", val_loss=f"{vloss:.4f}", val_acc=f"{vacc:.4f}", val_auc=f"{vauc:.4f}")
        if vloss < best_loss:
            best_loss = vloss
            best_vp = vp
            with torch.no_grad():
                best_tp = torch.sigmoid(model(*te_t[:-1], te_t[-1] if use_stats else None)).cpu().numpy()
            best_info = (
                f"[{name}] best ep={ep:02d} | Val L={vloss:.4f} Acc={vacc:.4f} AUC={vauc:.4f} | "
                f"Test Acc={accuracy_score(y_te, best_tp >= 0.5):.4f} AUC={roc_auc_score(y_te, best_tp):.4f} "
                f"F1={f1_score(y_te, best_tp >= 0.5):.4f}"
            )
    tqdm.write(best_info)
    return best_vp, best_tp, y_te


def main() -> None:
    data = load_multirec_data()
    y = data["y"]
    tr_full, _ = train_test_split(np.arange(len(y)), test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    _, va_i = train_test_split(tr_full, test_size=0.15, random_state=RANDOM_STATE, stratify=y[tr_full])
    y_va = y[va_i]

    vps, tps = [], []
    y_te = None
    if "pure_tdnn" in MODELS_TO_RUN:
        vp, tp, y_te = train_one_model("1. MultiRec pure TDNN", data, use_stats=False, seed=102)
        vps.append(vp); tps.append(tp)
    if "hybrid_tdnn" in MODELS_TO_RUN:
        vp, tp, y_te = train_one_model("2. MultiRec Hybrid TDNN", data, use_stats=True, seed=103)
        vps.append(vp); tps.append(tp)

    ens_va = np.mean(vps, axis=0)
    ens_te = np.mean(tps, axis=0)

    # Calibrate threshold strictly on validation set (never test!)
    best_thr, best_va_acc = 0.5, 0.0
    for thr in np.linspace(0.30, 0.70, 81):
        a = accuracy_score(y_va, ens_va >= thr)
        if a > best_va_acc:
            best_va_acc, best_thr = a, float(thr)

    print("\n" + "=" * 54)
    print(f"TEST RESULTS (phrase={USE_PHRASE}, iau={USE_IAU}, vowels={USE_VOWELS})")
    print("=" * 54)
    for label, thr in [("thr=0.50", 0.50), (f"val-tuned thr={best_thr:.2f}", best_thr)]:
        pr = (ens_te >= thr).astype(int)
        print(
            f"{label:18s} | Acc={accuracy_score(y_te, pr):.4f}  AUC={roc_auc_score(y_te, ens_te):.4f}  "
            f"P={precision_score(y_te, pr):.4f}  R={recall_score(y_te, pr):.4f}  F1={f1_score(y_te, pr):.4f}"
        )


if __name__ == "__main__":
    main()
