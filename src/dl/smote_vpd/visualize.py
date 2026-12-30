"""Generate reproduction figures matching Figures 5-10 of Lee & Lee (2023)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dl.smote_vpd.experiments import RESULTS_DIR, resample_array
from src.dl.smote_vpd.features import build_speaker_tensors, load_or_extract_all
from src.dl.smote_vpd.models import (
    PAPER_TABLE4,
    PAPER_TABLE5,
)

OVERSAMPLERS = ("SMOTE", "ADASYN", "Borderline-SMOTE")


def _plot_waveforms(
    feature_key: str,
    title_prefix: str,
    out_path: Path,
    representation: str = "vowels_3ch",
    target_t: int = 64,
    time_mode: str = "interp",
    k_neighbors: int = 4,
    random_state: int = 42,
) -> None:
    cache = load_or_extract_all()
    X, y = build_speaker_tensors(
        cache, feature_key=feature_key, representation=representation, target_t=target_t, time_mode=time_mode
    )
    # Normal samples across all 3 vowels concatenated per coefficient (idx 4 = 5th, idx 14 = 15th)
    def normal_series(X_arr: np.ndarray, y_arr: np.ndarray, coeff_idx: int) -> np.ndarray:
        norm = X_arr[y_arr == 0]  # (N_norm, C, 20, T)
        return norm[:, :, coeff_idx, :].reshape(-1)

    rows = [("Original Samples", X, y)]
    for name in OVERSAMPLERS:
        Xr, yr = resample_array(X, y, name, k=k_neighbors, random_state=random_state)
        rows.append((name, Xr, yr))

    fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=False)
    for r_idx, (label, Xr, yr) in enumerate(rows):
        for c_idx, coeff in enumerate((4, 14)):
            ax = axes[r_idx, c_idx]
            vals = normal_series(Xr, yr, coeff)
            ax.plot(vals, color="black", linewidth=0.25)
            ax.set_title(f"{label} - {title_prefix} {coeff + 1}th (n={len(vals):,})", fontsize=9)
            ax.set_ylabel(f"{title_prefix} values", fontsize=8)
            if r_idx == 3:
                ax.set_xlabel("Number of frame samples", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"{title_prefix} 5th and 15th coefficients of normal voices before/after oversampling",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def _draw_cm(ax: plt.Axes, tp: float, fn: float, fp: float, tn: float, title: str) -> None:
    mat = np.array([[tp, fn], [fp, tn]], dtype=np.float64)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
    ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            color = "white" if norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1], ["Normal", "Pathol."], fontsize=8)
    ax.set_yticks([0, 1], ["Normal", "Pathol."], fontsize=8)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)
    ax.set_title(title, fontsize=9)


def _plot_cm_grid(details: dict, protocol: str, out_dir: Path) -> None:
    runs = details["runs"]

    # Fig 7: Imbalanced 2x2
    fig, axes = plt.subplots(2, 2, figsize=(7, 6))
    pairs = [("FNN", "MFCC"), ("FNN", "LPC"), ("CNN", "MFCC"), ("CNN", "LPC")]
    for ax, (m, f) in zip(axes.flat, pairs):
        key = f"{protocol}|{m}|{f}|none"
        if key not in runs:
            ax.axis("off")
            continue
        cm = runs[key]["mean_cm"]
        acc = runs[key]["summary"]["accuracy_mean"] * 100
        _draw_cm(ax, cm["tp"], cm["fn"], cm["fp"], cm["tn"], f"{f} + {m} (Acc={acc:.2f}%)")
    fig.suptitle(f"Imbalanced SVD mean confusion matrices ({protocol})", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    p = out_dir / f"fig7_imbalanced_cm_{protocol}.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print(f"Saved {p}")

    # Fig 8 (FNN) & Fig 9 (CNN): Balanced 2x3
    for model_name, fig_name in (("FNN", "fig8_fnn_balanced_cm"), ("CNN", "fig9_cnn_balanced_cm")):
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6))
        for r_idx, f in enumerate(("MFCC", "LPC")):
            for c_idx, os_name in enumerate(OVERSAMPLERS):
                ax = axes[r_idx, c_idx]
                key = f"{protocol}|{model_name}|{f}|{os_name}"
                if key not in runs:
                    ax.axis("off")
                    continue
                cm = runs[key]["mean_cm"]
                acc = runs[key]["summary"]["accuracy_mean"] * 100
                _draw_cm(ax, cm["tp"], cm["fn"], cm["fp"], cm["tn"], f"{f} + {os_name}\n(Acc={acc:.2f}%)")
        fig.suptitle(f"{model_name} balanced confusion matrices ({protocol})", fontsize=11, fontweight="bold")
        plt.tight_layout(rect=(0, 0, 1, 0.94))
        p = out_dir / f"{fig_name}_{protocol}.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        print(f"Saved {p}")


def _plot_fig10_comparison(details: dict, out_path: Path) -> None:
    runs = details["runs"]
    has_leaky = any(k.startswith("paper_leaky|") for k in runs)
    has_clean = any(k.startswith("leak_free|") for k in runs)

    # Panel A: Imbalanced accuracies (Paper vs Repro)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 2.5]})

    imb_combos = [("FNN", "MFCC"), ("FNN", "LPC"), ("CNN", "MFCC"), ("CNN", "LPC")]
    x1 = np.arange(len(imb_combos))
    w1 = 0.36
    paper_imb = [PAPER_TABLE4[c]["accuracy"] * 100 for c in imb_combos]
    repro_proto = "paper_leaky" if has_leaky else "leak_free"
    repro_imb = [
        runs[f"{repro_proto}|{m}|{f}|none"]["summary"]["accuracy_mean"] * 100
        if f"{repro_proto}|{m}|{f}|none" in runs
        else 0.0
        for m, f in imb_combos
    ]
    b1 = ax1.bar(x1 - w1 / 2, paper_imb, w1, label="Paper (Fig. 10a)", color="#4c72b0")
    b2 = ax1.bar(x1 + w1 / 2, repro_imb, w1, label="Reproduced", color="#dd8452")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(x1, [f"{m}\n{f}" for m, f in imb_combos], fontsize=8)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)", fontsize=9)
    ax1.set_title("(a) Class-imbalanced SVD", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel B: Balanced accuracies (Paper vs Paper-protocol leaky vs Leak-free)
    bal_combos = [
        (m, f, o) for m in ("FNN", "CNN") for f in ("MFCC", "LPC") for o in OVERSAMPLERS
    ]
    x2 = np.arange(len(bal_combos))
    series = [("Paper (Fig. 10b)", [PAPER_TABLE5[c]["accuracy"] * 100 for c in bal_combos], "#4c72b0")]
    if has_leaky:
        series.append(
            (
                "Repro: Paper protocol (leaky)",
                [
                    runs[f"paper_leaky|{m}|{f}|{o}"]["summary"]["accuracy_mean"] * 100
                    if f"paper_leaky|{m}|{f}|{o}" in runs
                    else 0.0
                    for m, f, o in bal_combos
                ],
                "#dd8452",
            )
        )
    if has_clean:
        series.append(
            (
                "Repro: Leak-free (split first)",
                [
                    runs[f"leak_free|{m}|{f}|{o}"]["summary"]["accuracy_mean"] * 100
                    if f"leak_free|{m}|{f}|{o}" in runs
                    else 0.0
                    for m, f, o in bal_combos
                ],
                "#55a868",
            )
        )

    w2 = 0.8 / len(series)
    for idx, (label, vals, color) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * w2
        bars = ax2.bar(x2 + offset, vals, w2, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90,
            )

    short_os = {"SMOTE": "SM", "ADASYN": "AD", "Borderline-SMOTE": "BS"}
    ax2.set_xticks(x2, [f"{m}\n{f}\n{short_os[o]}" for m, f, o in bal_combos], fontsize=7)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Accuracy (%)", fontsize=9)
    ax2.set_title("(b) Oversampled SVD: Paper vs Leaky Repro vs Leak-Free", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper center", ncol=3, frameon=True)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def _plot_metrics_gap(details: dict, out_path: Path) -> None:
    """Compare Recall, Specificity, G-value, and F1 across Paper, Leaky Repro, and Leak-Free."""
    runs = details["runs"]
    combos = [(m, f, o) for m in ("FNN", "CNN") for f in ("MFCC", "LPC") for o in OVERSAMPLERS]
    short_os = {"SMOTE": "SM", "ADASYN": "AD", "Borderline-SMOTE": "BS"}
    labels = [f"{m}-{f}-{short_os[o]}" for m, f, o in combos]
    x = np.arange(len(combos))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    metric_specs = [
        ("recall", "Recall (Normal / Minority)"),
        ("specificity", "Specificity (Pathological / Majority)"),
        ("g_value", "G-mean (sqrt(Recall * Spec))"),
        ("f1", "F1 Score (Normal positive)"),
    ]
    for ax, (mk, title) in zip(axes.flat, metric_specs):
        p_vals = [PAPER_TABLE5[c][mk] for c in combos]
        ax.plot(x, p_vals, "o-", label="Paper (Table 5)", color="#4c72b0", linewidth=1.8)
        if any(k.startswith("paper_leaky|") for k in runs):
            l_vals = [runs[f"paper_leaky|{m}|{f}|{o}"]["summary"][f"{mk}_mean"] for m, f, o in combos]
            ax.plot(x, l_vals, "s--", label="Repro: Paper protocol (leaky)", color="#dd8452", linewidth=1.8)
        if any(k.startswith("leak_free|") for k in runs):
            c_vals = [runs[f"leak_free|{m}|{f}|{o}"]["summary"][f"{mk}_mean"] for m, f, o in combos]
            ax.plot(x, c_vals, "^-.", label="Repro: Leak-free", color="#55a868", linewidth=1.8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xticks(x, labels, rotation=40, ha="right", fontsize=8)

    fig.suptitle("Evaluation Metrics: Published vs Oversample-Before-Split vs Leak-Free", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_all_figures(tag: str, results_dir: Path = RESULTS_DIR) -> None:
    json_path = results_dir / f"{tag}_details.json"
    details = json.loads(json_path.read_text(encoding="utf-8"))
    cfg = details["config"]
    fig_dir = results_dir / f"figures_{tag}"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _plot_waveforms(
        "mfcc",
        "MFCC",
        fig_dir / "fig5_mfcc_oversampling.png",
        representation=cfg["representation"],
        target_t=cfg["target_t"],
        time_mode=cfg["time_mode"],
        k_neighbors=cfg["k_neighbors"],
        random_state=cfg["random_state"],
    )
    _plot_waveforms(
        cfg["lpc_key"],
        "LPC",
        fig_dir / "fig6_lpc_oversampling.png",
        representation=cfg["representation"],
        target_t=cfg["target_t"],
        time_mode=cfg["time_mode"],
        k_neighbors=cfg["k_neighbors"],
        random_state=cfg["random_state"],
    )

    for proto in cfg["protocols"]:
        _plot_cm_grid(details, proto, fig_dir)

    _plot_fig10_comparison(details, fig_dir / "fig10_accuracy_comparison.png")
    _plot_metrics_gap(details, fig_dir / "metrics_comparison.png")


def merge_and_save(tags: list[str], out_tag: str, results_dir: Path = RESULTS_DIR) -> None:
    """Merge details JSON and summary CSV from multiple runs (e.g., FNN + CNN) into one."""
    import pandas as pd

    merged_runs: dict = {}
    dfs = []
    base_cfg: dict = {}
    total_elapsed = 0.0
    for t in tags:
        d = json.loads((results_dir / f"{t}_details.json").read_text(encoding="utf-8"))
        if not base_cfg:
            base_cfg = dict(d["config"])
            base_cfg["tag"] = out_tag
            base_cfg["merged_from"] = tags
        merged_runs.update(d["runs"])
        total_elapsed += float(d.get("total_elapsed_sec", 0.0))
        dfs.append(pd.read_csv(results_dir / f"{t}_summary.csv"))

    # Deduplicate keeping latest if overlap
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(
        subset=["protocol", "model", "feature", "oversampler"], keep="last"
    )
    base_cfg["models"] = sorted(df["model"].unique().tolist())
    base_cfg["protocols"] = [p for p in ("paper_leaky", "leak_free") if p in df["protocol"].unique()]

    out_details = {
        "config": base_cfg,
        "runs": merged_runs,
        "total_elapsed_sec": total_elapsed,
    }
    (results_dir / f"{out_tag}_summary.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    (results_dir / f"{out_tag}_details.json").write_text(
        json.dumps(out_details, indent=2), encoding="utf-8"
    )
    print(f"Merged {tags} -> {out_tag} ({len(df)} rows)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate reproduction figures")
    p.add_argument("--tag", required=True)
    p.add_argument("--merge", nargs="+", default=None, help="Optional source tags to merge into --tag first")
    args = p.parse_args()
    if args.merge:
        merge_and_save(args.merge, args.tag)
    generate_all_figures(args.tag)
