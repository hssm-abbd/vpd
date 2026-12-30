"""Feature extraction and caching for Lee & Lee (2023) SVD reproduction.

Extracts 20th-order MFCC and 20th-order LPC frame sequences from the sustained
normal-pitch vowels /a_n/, /i_n/, and /u_n/ for the exact 687 normal and 1354
pathological speakers in the Saarbruecken Voice Database (Table 1 of the paper).

Paper settings (Sections 2.3 & 3.1):
- Sample rate: 50 kHz, 16-bit mono
- Window size: 40 ms (2000 samples)
- Overlap rate: 50% (hop = 20 ms = 1000 samples)
- MFCC: pre-emphasis, Hamming window, FFT, 24 overlapping triangular mel
  filterbanks, log power (squared mel spectrum), DCT -> 20 coefficients
- LPC: 20th-order linear prediction coefficients (a_1..a_20) per frame
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

from config import RAW_HEALTHY_DIR, RAW_PATHOLOGICAL_DIR

MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_DIR / "data"
CACHE_PATH = DATA_DIR / "svd_features_50k.npz"

VOWELS: tuple[str, ...] = ("a_n", "i_n", "u_n")
SAMPLE_RATE = 50_000
WIN_LENGTH = 2_000  # 40 ms @ 50 kHz
HOP_LENGTH = 1_000  # 20 ms hop (50% overlap)
N_FFT = 2_048
N_MELS = 24
ORDER = 20
PREEMPH = 0.97

# Fixed window used for cached feature extraction
_HAMMING_WIN = np.hamming(WIN_LENGTH).astype(np.float64)


@dataclass(frozen=True)
class SpeakerEntry:
    person_id: str
    label: int  # 0 = normal (minority, paper positive class), 1 = pathological
    pathology: str
    wav_paths: tuple[Path, Path, Path]


def discover_speakers() -> list[SpeakerEntry]:
    """Return the exact 687 healthy + 1354 pathological SVD speakers with all 3 vowels."""
    entries: list[SpeakerEntry] = []

    healthy_ids = sorted(
        (p.name for p in RAW_HEALTHY_DIR.iterdir() if p.is_dir()),
        key=lambda s: int(s) if s.isdigit() else s,
    )
    for pid in healthy_ids:
        vdir = RAW_HEALTHY_DIR / pid / "vowels"
        wavs = tuple(vdir / f"{pid}-{v}.wav" for v in VOWELS)
        if all(w.exists() for w in wavs):
            entries.append(SpeakerEntry(pid, 0, "healthy", wavs))

    path_map: dict[str, SpeakerEntry] = {}
    for pathology_dir in sorted(p for p in RAW_PATHOLOGICAL_DIR.iterdir() if p.is_dir()):
        for sp_dir in sorted(p for p in pathology_dir.iterdir() if p.is_dir()):
            pid = sp_dir.name
            if pid in path_map:
                continue
            vdir = sp_dir / "vowels"
            wavs = tuple(vdir / f"{pid}-{v}.wav" for v in VOWELS)
            if all(w.exists() for w in wavs):
                path_map[pid] = SpeakerEntry(pid, 1, pathology_dir.name, wavs)

    for pid in sorted(path_map, key=lambda s: int(s) if s.isdigit() else s):
        entries.append(path_map[pid])

    return entries


def read_wav_float(path: Path) -> tuple[np.ndarray, int]:
    """Read 16-bit mono PCM WAV scaled to [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return y, sr


def frame_signal(y: np.ndarray, win_length: int = WIN_LENGTH, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Return framed & Hamming-windowed signal of shape (n_frames, win_length)."""
    if len(y) < win_length:
        y = np.pad(y, (0, win_length - len(y)), mode="constant")
    frames = librosa.util.frame(y, frame_length=win_length, hop_length=hop_length).T
    return frames * _HAMMING_WIN[None, :]


def extract_mfcc_frames(y: np.ndarray, sr: int = SAMPLE_RATE, preemph: float = PREEMPH) -> np.ndarray:
    """Extract (n_frames, 20) MFCCs matching paper Section 2.3.

    Uses 40 ms Hamming window, 50% overlap, 24 mel filters, log power spectrum,
    and DCT-II producing 20 coefficients.
    """
    sig = librosa.effects.preemphasis(y, coef=preemph) if preemph > 0 else y
    frames = frame_signal(sig)
    spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1)) ** 2  # (T, N_FFT//2 + 1)
    mel_fb = librosa.filters.mel(
        sr=sr, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=sr / 2.0
    )
    mel_power = spec @ mel_fb.T  # (T, 24)
    # Match paper phrasing ("log power of each filter bank output") via librosa's dB scaling
    log_mel = librosa.power_to_db(mel_power.T, ref=1.0, top_db=None)  # (24, T)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=ORDER, dct_type=2, norm="ortho")  # (20, T)
    return np.nan_to_num(mfcc.T.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def lpc_levinson_batch(frames: np.ndarray, order: int = ORDER, eps: float = 1e-12) -> np.ndarray:
    """Vectorized FFT autocorrelation + Levinson-Durbin LPC returning (n_frames, order) a_1..a_p."""
    n_frames, length = frames.shape
    nfft = 1 << (2 * length - 1).bit_length()
    F = np.fft.rfft(frames, n=nfft, axis=-1)
    ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=-1)[:, : order + 1]

    # Guard silent or near-zero energy frames
    silent = ac[:, 0] <= eps
    ac[silent, 0] = 1.0
    ac[silent, 1:] = 0.0

    # Tiny diagonal stabilization (prevents instability on near-periodic 50 kHz vowels)
    ac[:, 0] *= 1.0 + 1e-8

    a = np.zeros((n_frames, order + 1), dtype=np.float64)
    a[:, 0] = 1.0
    err = ac[:, 0].copy()

    for i in range(1, order + 1):
        acc = ac[:, i].copy()
        if i > 1:
            acc += np.sum(a[:, 1:i] * ac[:, i - 1 : 0 : -1], axis=1)
        k = -acc / np.maximum(err, eps)
        k = np.clip(k, -0.9999, 0.9999)
        prev = a[:, 1:i].copy()
        a[:, i] = k
        if i > 1:
            a[:, 1:i] = prev + k[:, None] * prev[:, ::-1]
        err = err * (1.0 - k * k)

    coeffs = a[:, 1:]  # exclude a_0 = 1
    return np.nan_to_num(coeffs.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_lpc_frames(y: np.ndarray, preemph: float = 0.0) -> np.ndarray:
    """Extract (n_frames, 20) LPC coefficients (a_1..a_20) per 40 ms Hamming frame."""
    sig = librosa.effects.preemphasis(y, coef=preemph) if preemph > 0 else y
    frames = frame_signal(sig)
    return lpc_levinson_batch(frames, order=ORDER)


def load_or_extract_all(cache_path: Path = CACHE_PATH, force: bool = False) -> dict[str, np.ndarray]:
    """Load cached frame-level features or extract them for all 2041 SVD speakers.

    Stores ragged arrays indexed by ``offsets`` of shape (2041, 3, 2) where
    ``offsets[s, v] = [start, end]`` indexes into the stacked frame arrays:
    - ``mfcc``: pre-emphasized 20-D MFCC frames (shape: total_frames, 20)
    - ``lpc``: raw (no pre-emphasis) 20-D LPC frames (shape: total_frames, 20)
    - ``lpc_pre``: pre-emphasized 20-D LPC frames (shape: total_frames, 20)
    - ``y``: speaker labels (2041,), 0 = normal, 1 = pathological
    - ``pids``: speaker IDs (2041,)
    - ``pathologies``: pathology folder names (2041,)
    - ``durations``: wav durations in seconds (2041, 3)
    """
    if cache_path.exists() and not force:
        data = np.load(cache_path, allow_pickle=False)
        return {k: data[k] for k in data.files}

    entries = discover_speakers()
    n_normal = sum(e.label == 0 for e in entries)
    n_path = sum(e.label == 1 for e in entries)
    print(f"Discovered {len(entries)} SVD speakers ({n_normal} normal, {n_path} pathological).")

    mfcc_list: list[np.ndarray] = []
    lpc_list: list[np.ndarray] = []
    lpc_pre_list: list[np.ndarray] = []
    offsets = np.zeros((len(entries), len(VOWELS), 2), dtype=np.int64)
    durations = np.zeros((len(entries), len(VOWELS)), dtype=np.float32)

    cursor = 0
    for s_idx, entry in enumerate(tqdm(entries, desc="Extracting SVD MFCC/LPC (50 kHz)")):
        for v_idx, wav_path in enumerate(entry.wav_paths):
            y, sr = read_wav_float(wav_path)
            if sr != SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
                sr = SAMPLE_RATE
            durations[s_idx, v_idx] = len(y) / sr

            m = extract_mfcc_frames(y, sr=sr, preemph=PREEMPH)
            l_raw = extract_lpc_frames(y, preemph=0.0)
            l_pre = extract_lpc_frames(y, preemph=PREEMPH)

            n_f = len(m)
            assert n_f == len(l_raw) == len(l_pre)
            mfcc_list.append(m)
            lpc_list.append(l_raw)
            lpc_pre_list.append(l_pre)
            offsets[s_idx, v_idx, 0] = cursor
            offsets[s_idx, v_idx, 1] = cursor + n_f
            cursor += n_f

    result = {
        "mfcc": np.concatenate(mfcc_list, axis=0),
        "lpc": np.concatenate(lpc_list, axis=0),
        "lpc_pre": np.concatenate(lpc_pre_list, axis=0),
        "offsets": offsets,
        "durations": durations,
        "y": np.array([e.label for e in entries], dtype=np.int64),
        "pids": np.array([e.person_id for e in entries]),
        "pathologies": np.array([e.pathology for e in entries]),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    print(f"Saved {cursor} total frames across {len(entries)} speakers to {cache_path}")
    return result


def _resize_time(mat_20_t: np.ndarray, target_t: int, mode: str) -> np.ndarray:
    """Convert (20, T_var) into fixed (20, target_t) via 'pad', 'crop', or 'interp'."""
    t_var = mat_20_t.shape[1]
    if mode == "interp":
        if t_var == target_t:
            return mat_20_t.astype(np.float32)
        if t_var == 1:
            return np.repeat(mat_20_t, target_t, axis=1).astype(np.float32)
        src_x = np.linspace(0.0, 1.0, t_var, dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, target_t, dtype=np.float32)
        out = np.empty((mat_20_t.shape[0], target_t), dtype=np.float32)
        for r in range(mat_20_t.shape[0]):
            out[r] = np.interp(dst_x, src_x, mat_20_t[r])
        return out
    if mode == "center_crop_pad":
        if t_var >= target_t:
            start = (t_var - target_t) // 2
            return mat_20_t[:, start : start + target_t].astype(np.float32)
        pad_total = target_t - t_var
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        return np.pad(mat_20_t, ((0, 0), (pad_l, pad_r)), mode="edge").astype(np.float32)
    if mode == "pad":
        if t_var >= target_t:
            return mat_20_t[:, :target_t].astype(np.float32)
        return np.pad(mat_20_t, ((0, 0), (0, target_t - t_var)), mode="constant").astype(np.float32)
    raise ValueError(f"Unknown resize mode: {mode}")


def build_speaker_tensors(
    cache: dict[str, np.ndarray],
    feature_key: str,
    representation: str = "vowels_3ch",
    target_t: int = 64,
    time_mode: str = "interp",
) -> tuple[np.ndarray, np.ndarray]:
    """Build speaker-level tensors (N=2041, ...) and labels y (N=2041,).

    Supported representations:
    - ``vowels_3ch``: (N, 3, 20, target_t) — 3 vowels stacked as channels
    - ``concat_1ch``: (N, 1, 20, 3 * target_t) — 3 vowels concatenated in time
    - ``mean_20``: (N, 20) — speaker mean of 20 coefficients across all 3 vowels
    - ``mean_60``: (N, 60) — per-vowel mean (3 x 20)
    - ``stats_120``: (N, 120) — per-vowel mean + std (3 x 2 x 20)
    - ``single_a_n`` / ``single_i_n`` / ``single_u_n``: (N, 1, 20, target_t)
    """
    frames = cache[feature_key]  # (total_frames, 20)
    offsets = cache["offsets"]  # (N, 3, 2)
    y = cache["y"].astype(np.int64)
    n = len(y)

    if representation == "vowels_3ch":
        X = np.empty((n, 3, ORDER, target_t), dtype=np.float32)
        for s in range(n):
            for v in range(3):
                a, b = offsets[s, v]
                X[s, v] = _resize_time(frames[a:b].T, target_t, time_mode)
        return X, y

    if representation == "concat_1ch":
        X = np.empty((n, 1, ORDER, 3 * target_t), dtype=np.float32)
        for s in range(n):
            parts = [
                _resize_time(frames[offsets[s, v, 0] : offsets[s, v, 1]].T, target_t, time_mode)
                for v in range(3)
            ]
            X[s, 0] = np.concatenate(parts, axis=1)
        return X, y

    if representation.startswith("single_"):
        v_name = representation.removeprefix("single_")
        v_idx = VOWELS.index(v_name)
        X = np.empty((n, 1, ORDER, target_t), dtype=np.float32)
        for s in range(n):
            a, b = offsets[s, v_idx]
            X[s, 0] = _resize_time(frames[a:b].T, target_t, time_mode)
        return X, y

    if representation == "mean_20":
        X = np.empty((n, ORDER), dtype=np.float32)
        for s in range(n):
            a0, b0 = offsets[s, 0]
            a1, b1 = offsets[s, 1]
            a2, b2 = offsets[s, 2]
            cat = np.concatenate([frames[a0:b0], frames[a1:b1], frames[a2:b2]], axis=0)
            X[s] = cat.mean(axis=0)
        return X, y

    if representation == "mean_60":
        X = np.empty((n, 3 * ORDER), dtype=np.float32)
        for s in range(n):
            X[s] = np.concatenate(
                [frames[offsets[s, v, 0] : offsets[s, v, 1]].mean(axis=0) for v in range(3)]
            )
        return X, y

    if representation == "stats_120":
        X = np.empty((n, 6 * ORDER), dtype=np.float32)
        for s in range(n):
            parts = []
            for v in range(3):
                seg = frames[offsets[s, v, 0] : offsets[s, v, 1]]
                parts.extend([seg.mean(axis=0), seg.std(axis=0)])
            X[s] = np.concatenate(parts)
        return X, y

    raise ValueError(f"Unknown representation: {representation}")


if __name__ == "__main__":
    data = load_or_extract_all(force=False)
    normal_mask = np.zeros(len(data["mfcc"]), dtype=bool)
    for s in range(len(data["y"])):
        if data["y"][s] == 0:
            for v in range(3):
                a, b = data["offsets"][s, v]
                normal_mask[a:b] = True

    print("Cached shapes:")
    for k in ("mfcc", "lpc", "lpc_pre", "offsets", "durations", "y"):
        print(f"  {k}: {data[k].shape} ({data[k].dtype})")
    print(f"Normal count: {(data['y'] == 0).sum()}, Pathological count: {(data['y'] == 1).sum()}")
    print(f"Normal total frames (all 3 vowels): {normal_mask.sum()}")
    for key in ("mfcc", "lpc", "lpc_pre"):
        arr = data[key][normal_mask]
        print(
            f"Normal {key} 5th(idx4): min={arr[:,4].min():.2f} max={arr[:,4].max():.2f} "
            f"mean={arr[:,4].mean():.2f} std={arr[:,4].std():.2f} | "
            f"15th(idx14): min={arr[:,14].min():.2f} max={arr[:,14].max():.2f} "
            f"mean={arr[:,14].mean():.2f} std={arr[:,14].std():.2f}"
        )
