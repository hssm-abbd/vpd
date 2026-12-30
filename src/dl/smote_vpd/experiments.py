"""Experiment runner reproducing Lee & Lee (Appl. Sci. 2023, 13, 3571).

Supports two evaluation protocols:
1. ``paper_leaky``: Follows the paper's Figure 1 and Section 3.1 directly —
   oversamples the full dataset (687 normal + 1354 pathological -> 1354 + 1354)
   BEFORE splitting 70%/30% across N stratified splits. This mirrors the
   paper's reported confusion matrix totals (balanced test set: ~407 + 407 = 814;
   imbalanced test set: ~206 + 408 = 614).
2. ``leak_free``: Splits the real 2041 speakers FIRST into 70%/30%, fits any
   feature scaling and oversampling strictly on the training split, and evaluates
   on the untouched real imbalanced test split.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.dl.smote_vpd.features import build_speaker_tensors, load_or_extract_all
from src.dl.smote_vpd.models import (
    PAPER_TABLE4,
    PAPER_TABLE5,
    PaperCNN,
    PaperFNN,
    compute_paper_metrics,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OVERSAMPLERS = ("SMOTE", "ADASYN", "Borderline-SMOTE")
FEATURES = ("MFCC", "LPC")
MODELS = ("FNN", "CNN")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_oversampler(name: str, k: int = 4, random_state: int = 42):
    if name == "SMOTE":
        return SMOTE(k_neighbors=k, random_state=random_state)
    if name == "ADASYN":
        return ADASYN(n_neighbors=k, random_state=random_state)
    if name == "Borderline-SMOTE":
        return BorderlineSMOTE(k_neighbors=k, random_state=random_state)
    raise ValueError(f"Unknown oversampler: {name}")


def resample_array(
    X: np.ndarray,
    y: np.ndarray,
    oversampler_name: str,
    k: int = 4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten arbitrary (N, ...) tensor, apply k-NN oversampling, and reshape back."""
    orig_shape = X.shape[1:]
    X_flat = X.reshape(len(X), -1)
    sampler = make_oversampler(oversampler_name, k=k, random_state=random_state)
    X_res, y_res = sampler.fit_resample(X_flat, y)
    return X_res.reshape((len(X_res),) + orig_shape).astype(np.float32), y_res.astype(np.int64)


def train_and_eval_one_split(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr_cnn: float,
    lr_fnn: float,
    momentum: float,
    dropout: float,
    fnn_hidden: tuple[int, int],
    seed: int,
    scaling: str = "none",
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    set_seed(seed)

    # Optional scaling fit strictly on X_train
    if scaling == "standard":
        tr_flat = X_train.reshape(len(X_train), -1)
        te_flat = X_test.reshape(len(X_test), -1)
        scaler = StandardScaler()
        tr_flat = scaler.fit_transform(tr_flat).astype(np.float32)
        te_flat = scaler.transform(te_flat).astype(np.float32)
        X_train = tr_flat.reshape(X_train.shape)
        X_test = te_flat.reshape(X_test.shape)
    elif scaling != "none":
        raise ValueError(f"Unknown scaling mode: {scaling}")

    if model_name == "FNN":
        X_tr_t = torch.from_numpy(X_train.reshape(len(X_train), -1))
        X_te_t = torch.from_numpy(X_test.reshape(len(X_test), -1))
        model: nn.Module = PaperFNN(X_tr_t.shape[1], hidden_dims=fnn_hidden, num_classes=2)
        lr = lr_fnn
    elif model_name == "CNN":
        if X_train.ndim != 4:
            raise ValueError(f"CNN expects 4D tensor (N, C, H, W), got {X_train.shape}")
        X_tr_t = torch.from_numpy(X_train)
        X_te_t = torch.from_numpy(X_test)
        model = PaperCNN(
            in_channels=X_train.shape[1],
            input_hw=(X_train.shape[2], X_train.shape[3]),
            num_classes=2,
            dropout=dropout,
            dense_units=512,
        )
        lr = lr_cnn
    else:
        raise ValueError(f"Unknown model: {model_name}")

    X_tr_t = X_tr_t.to(device)
    y_tr_t = torch.from_numpy(y_train.astype(np.int64)).to(device)
    n_train = len(X_tr_t)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        final_loss = total_loss / n_train

    model.eval()
    with torch.no_grad():
        preds = []
        for start in range(0, len(X_te_t), 256):
            xb = X_te_t[start : start + 256].to(device)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
        y_pred = np.concatenate(preds, axis=0)

    metrics = compute_paper_metrics(y_test, y_pred)
    metrics["final_train_loss"] = float(final_loss)
    return metrics


def _paper_ref(model_name: str, feat_name: str, oversampler: str) -> dict[str, float]:
    if oversampler == "none":
        return PAPER_TABLE4[(model_name, feat_name)]
    return PAPER_TABLE5[(model_name, feat_name, oversampler)]


def run_experiment_suite(
    *,
    tag: str,
    representation: str = "vowels_3ch",
    target_t: int = 64,
    time_mode: str = "interp",
    lpc_key: str = "lpc",
    protocols: tuple[str, ...] = ("paper_leaky", "leak_free"),
    models: tuple[str, ...] = MODELS,
    features: tuple[str, ...] = FEATURES,
    oversamplers: tuple[str, ...] = ("none",) + OVERSAMPLERS,
    n_splits: int = 10,
    test_size: float = 0.30,
    k_neighbors: int = 4,
    random_state: int = 42,
    epochs: int = 100,
    batch_size: int = 64,
    lr_cnn: float = 1e-3,
    lr_fnn: float = 1e-5,
    momentum: float = 0.9,
    dropout: float = 0.3,
    fnn_hidden: tuple[int, int] = (256, 128),
    scaling: str = "none",
    threads: int = 4,
    results_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_or_extract_all()

    feat_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for feat_name in features:
        key = "mfcc" if feat_name == "MFCC" else lpc_key
        feat_arrays[feat_name] = build_speaker_tensors(
            cache,
            feature_key=key,
            representation=representation,
            target_t=target_t,
            time_mode=time_mode,
        )
        X_tmp, y_tmp = feat_arrays[feat_name]
        print(
            f"Loaded {feat_name} ({key}): X={X_tmp.shape}, "
            f"normal={(y_tmp == 0).sum()}, pathol={(y_tmp == 1).sum()}"
        )

    all_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "config": {
            "tag": tag,
            "representation": representation,
            "target_t": target_t,
            "time_mode": time_mode,
            "lpc_key": lpc_key,
            "protocols": list(protocols),
            "models": list(models),
            "features": list(features),
            "oversamplers": list(oversamplers),
            "n_splits": n_splits,
            "test_size": test_size,
            "k_neighbors": k_neighbors,
            "random_state": random_state,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr_cnn": lr_cnn,
            "lr_fnn": lr_fnn,
            "momentum": momentum,
            "dropout": dropout,
            "fnn_hidden": list(fnn_hidden),
            "scaling": scaling,
            "device": str(device),
            "threads": threads,
        },
        "runs": {},
    }

    t_start_all = time.time()
    for protocol in protocols:
        for feat_name in features:
            X_orig, y_orig = feat_arrays[feat_name]
            # Precompute oversampled datasets once for paper_leaky protocol
            leaky_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            if protocol == "paper_leaky":
                for os_name in oversamplers:
                    if os_name == "none":
                        leaky_cache[os_name] = (X_orig, y_orig)
                    else:
                        t0 = time.time()
                        X_bal, y_bal = resample_array(
                            X_orig, y_orig, os_name, k=k_neighbors, random_state=random_state
                        )
                        leaky_cache[os_name] = (X_bal, y_bal)
                        print(
                            f"  [{protocol}] Oversampled {feat_name} with {os_name}: "
                            f"{X_bal.shape} (0:{(y_bal==0).sum()}, 1:{(y_bal==1).sum()}) "
                            f"in {time.time() - t0:.2f}s"
                        )

            for os_name in oversamplers:
                # For leak_free + none, it's identical to paper_leaky + none — reuse split results
                if protocol == "leak_free" and os_name == "none" and "paper_leaky" in protocols:
                    for model_name in models:
                        src_key = f"paper_leaky|{model_name}|{feat_name}|none"
                        if src_key in details["runs"]:
                            dst_key = f"leak_free|{model_name}|{feat_name}|none"
                            details["runs"][dst_key] = details["runs"][src_key]
                            row = next(
                                r
                                for r in all_rows
                                if r["protocol"] == "paper_leaky"
                                and r["model"] == model_name
                                and r["feature"] == feat_name
                                and r["oversampler"] == "none"
                            ).copy()
                            row["protocol"] = "leak_free"
                            all_rows.append(row)
                    continue

                if protocol == "paper_leaky":
                    X_pool, y_pool = leaky_cache[os_name]
                    splitter = StratifiedShuffleSplit(
                        n_splits=n_splits, test_size=test_size, random_state=random_state
                    )
                    splits = list(splitter.split(X_pool, y_pool))
                else:
                    splitter = StratifiedShuffleSplit(
                        n_splits=n_splits, test_size=test_size, random_state=random_state
                    )
                    raw_splits = list(splitter.split(X_orig, y_orig))
                    splits = raw_splits

                for model_name in models:
                    t0 = time.time()
                    split_metrics: list[dict[str, float]] = []
                    for fold_idx, (tr_i, te_i) in enumerate(splits):
                        if protocol == "paper_leaky":
                            X_tr, y_tr = X_pool[tr_i], y_pool[tr_i]
                            X_te, y_te = X_pool[te_i], y_pool[te_i]
                        else:
                            X_tr_raw, y_tr_raw = X_orig[tr_i], y_orig[tr_i]
                            X_te, y_te = X_orig[te_i], y_orig[te_i]
                            if os_name == "none":
                                X_tr, y_tr = X_tr_raw, y_tr_raw
                            else:
                                X_tr, y_tr = resample_array(
                                    X_tr_raw,
                                    y_tr_raw,
                                    os_name,
                                    k=k_neighbors,
                                    random_state=random_state + fold_idx,
                                )

                        fold_seed = random_state + fold_idx * 100
                        m = train_and_eval_one_split(
                            model_name,
                            X_tr,
                            y_tr,
                            X_te,
                            y_te,
                            epochs=epochs,
                            batch_size=batch_size,
                            lr_cnn=lr_cnn,
                            lr_fnn=lr_fnn,
                            momentum=momentum,
                            dropout=dropout,
                            fnn_hidden=fnn_hidden,
                            seed=fold_seed,
                            scaling=scaling,
                            device=device,
                        )
                        split_metrics.append(m)

                    elapsed = time.time() - t0
                    keys = ("accuracy", "precision", "recall", "specificity", "g_value", "f1")
                    agg = {f"{k}_mean": float(np.mean([m[k] for m in split_metrics])) for k in keys}
                    agg.update(
                        {f"{k}_std": float(np.std([m[k] for m in split_metrics])) for k in keys}
                    )
                    # Mean per-fold confusion matrix rounded to int (matches paper's single-test-size CM)
                    mean_cm = {
                        c: float(np.mean([m[c] for m in split_metrics]))
                        for c in ("tp", "fn", "fp", "tn")
                    }
                    sum_cm = {
                        c: int(np.sum([m[c] for m in split_metrics]))
                        for c in ("tp", "fn", "fp", "tn")
                    }
                    ref = _paper_ref(model_name, feat_name, os_name)

                    run_key = f"{protocol}|{model_name}|{feat_name}|{os_name}"
                    details["runs"][run_key] = {
                        "splits": split_metrics,
                        "summary": agg,
                        "mean_cm": mean_cm,
                        "sum_cm": sum_cm,
                        "paper_ref": ref,
                        "elapsed_sec": elapsed,
                    }

                    row = {
                        "protocol": protocol,
                        "model": model_name,
                        "feature": feat_name,
                        "oversampler": os_name,
                        "acc_mean": agg["accuracy_mean"],
                        "acc_std": agg["accuracy_std"],
                        "recall_mean": agg["recall_mean"],
                        "recall_std": agg["recall_std"],
                        "spec_mean": agg["specificity_mean"],
                        "spec_std": agg["specificity_std"],
                        "g_mean": agg["g_value_mean"],
                        "g_std": agg["g_value_std"],
                        "f1_mean": agg["f1_mean"],
                        "f1_std": agg["f1_std"],
                        "tp_mean": mean_cm["tp"],
                        "fn_mean": mean_cm["fn"],
                        "fp_mean": mean_cm["fp"],
                        "tn_mean": mean_cm["tn"],
                        "paper_acc": ref["accuracy"],
                        "paper_recall": ref["recall"],
                        "paper_spec": ref["specificity"],
                        "paper_g": ref["g_value"],
                        "paper_f1": ref["f1"],
                        "elapsed_sec": round(elapsed, 2),
                    }
                    all_rows.append(row)
                    print(
                        f"[{protocol:11s}] {model_name:3s} | {feat_name:4s} | {os_name:16s} | "
                        f"Acc={agg['accuracy_mean']*100:5.2f}%±{agg['accuracy_std']*100:4.2f} "
                        f"(paper {ref['accuracy']*100:5.2f}%) | "
                        f"Rec={agg['recall_mean']:.3f} Spec={agg['specificity_mean']:.3f} "
                        f"G={agg['g_value_mean']:.3f} F1={agg['f1_mean']:.3f} | "
                        f"{elapsed:.1f}s",
                        flush=True,
                    )

    details["total_elapsed_sec"] = time.time() - t_start_all
    df = pd.DataFrame(all_rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{tag}_summary.csv"
    json_path = results_dir / f"{tag}_details.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"\nSaved summary CSV to {csv_path}")
    print(f"Saved details JSON to {json_path}")
    print(f"Total elapsed: {details['total_elapsed_sec']:.1f}s")
    return df, details


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reproduce Lee & Lee (2023) SVD SMOTE experiments")
    p.add_argument("--tag", default="repro")
    p.add_argument("--representation", default="vowels_3ch")
    p.add_argument("--target-t", type=int, default=64)
    p.add_argument("--time-mode", default="interp", choices=("interp", "center_crop_pad", "pad"))
    p.add_argument("--lpc-key", default="lpc", choices=("lpc", "lpc_pre"))
    p.add_argument("--protocols", nargs="+", default=["paper_leaky", "leak_free"])
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--features", nargs="+", default=list(FEATURES))
    p.add_argument("--oversamplers", nargs="+", default=["none", *OVERSAMPLERS])
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--test-size", type=float, default=0.30)
    p.add_argument("--k-neighbors", type=int, default=4)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-cnn", type=float, default=1e-3)
    p.add_argument("--lr-fnn", type=float, default=1e-5)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--fnn-hidden", type=int, nargs=2, default=[256, 128])
    p.add_argument("--scaling", default="none", choices=("none", "standard"))
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment_suite(
        tag=args.tag,
        representation=args.representation,
        target_t=args.target_t,
        time_mode=args.time_mode,
        lpc_key=args.lpc_key,
        protocols=tuple(args.protocols),
        models=tuple(args.models),
        features=tuple(args.features),
        oversamplers=tuple(args.oversamplers),
        n_splits=args.n_splits,
        test_size=args.test_size,
        k_neighbors=args.k_neighbors,
        random_state=args.random_state,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_cnn=args.lr_cnn,
        lr_fnn=args.lr_fnn,
        momentum=args.momentum,
        dropout=args.dropout,
        fnn_hidden=(args.fnn_hidden[0], args.fnn_hidden[1]),
        scaling=args.scaling,
        threads=args.threads,
    )
