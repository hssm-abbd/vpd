"""Models, evaluation metrics, and published target numbers for Lee & Lee (2023).

Architecture specs from Section 3.1 & Table 2:
- CNN:
  - 4 consecutive 2D Conv layers (kernel 3x3, ReLU) with 64, 64, 32, 32 filters
  - 4 MaxPool2d(2x2) layers
  - Dropout(0.3)
  - Dense layer with 512 nodes + ReLU
  - Output layer with 2 neurons (paper text has a copy-paste typo saying 'four neurons',
    carried over from Ref [38], while all experiments are strictly binary)
  - Optimizer: SGD + momentum, lr=0.001, epochs=100, Cross-Entropy loss
- FNN:
  - 2 hidden layers (paper does not specify widths; configurable via hidden_dims)
  - ReLU activation
  - Output layer with 2 neurons
  - Optimizer: SGD + momentum, lr=0.00001, epochs=100, Cross-Entropy loss

Metric convention (Section 3.2, Table 3, Eqs. 1-5):
- POSITIVE CLASS = Normal (label 0, minority)
- NEGATIVE CLASS = Pathological (label 1, majority)
  TP = actual normal predicted normal
  FN = actual normal predicted pathological
  FP = actual pathological predicted normal
  TN = actual pathological predicted pathological
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


class PaperCNN(nn.Module):
    """4-layer 2D CNN from Lee & Lee (2023), Section 3.1 & Table 2."""

    def __init__(
        self,
        in_channels: int,
        input_hw: tuple[int, int],
        num_classes: int = 2,
        dropout: float = 0.3,
        dense_units: int = 512,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_hw[0], input_hw[1])
            flat_dim = int(self.features(dummy).numel())

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(flat_dim, dense_units),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(dense_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = torch.flatten(h, start_dim=1)
        return self.classifier(h)


class PaperFNN(nn.Module):
    """2-hidden-layer FNN from Lee & Lee (2023), Section 3.1 & Table 2."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, int] = (256, 128),
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.ReLU(inplace=True),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_paper_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute confusion matrix and metrics with Normal (0) as the positive class."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    tp = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 0) & (y_pred == 1)))
    fp = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 1) & (y_pred == 1)))

    total = tp + fn + fp + tn
    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    g_value = math.sqrt(recall * specificity)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "g_value": g_value,
        "f1": f1,
    }


# Exact published values from Table 4, Table 5, Figures 7-10 of Appl. Sci. 2023, 13, 3571
PAPER_TABLE4: dict[tuple[str, str], dict[str, float]] = {
    ("FNN", "MFCC"): {"recall": 0.43, "specificity": 0.88, "g_value": 0.62, "f1": 0.51, "accuracy": 0.7296},
    ("FNN", "LPC"): {"recall": 0.35, "specificity": 0.90, "g_value": 0.56, "f1": 0.45, "accuracy": 0.7134},
    ("CNN", "MFCC"): {"recall": 0.44, "specificity": 0.87, "g_value": 0.62, "f1": 0.51, "accuracy": 0.7231},
    ("CNN", "LPC"): {"recall": 0.27, "specificity": 0.95, "g_value": 0.51, "f1": 0.40, "accuracy": 0.6694},
}

PAPER_TABLE5: dict[tuple[str, str, str], dict[str, float]] = {
    ("FNN", "MFCC", "SMOTE"): {"recall": 0.85, "specificity": 0.85, "g_value": 0.85, "f1": 0.85, "accuracy": 0.8489},
    ("FNN", "MFCC", "ADASYN"): {"recall": 0.70, "specificity": 0.69, "g_value": 0.69, "f1": 0.69, "accuracy": 0.6953},
    ("FNN", "MFCC", "Borderline-SMOTE"): {"recall": 0.85, "specificity": 0.84, "g_value": 0.85, "f1": 0.85, "accuracy": 0.8501},
    ("FNN", "LPC", "SMOTE"): {"recall": 0.92, "specificity": 0.91, "g_value": 0.91, "f1": 0.91, "accuracy": 0.9152},
    ("FNN", "LPC", "ADASYN"): {"recall": 0.92, "specificity": 0.91, "g_value": 0.91, "f1": 0.91, "accuracy": 0.9115},
    ("FNN", "LPC", "Borderline-SMOTE"): {"recall": 0.91, "specificity": 0.90, "g_value": 0.90, "f1": 0.90, "accuracy": 0.9079},
    ("CNN", "MFCC", "SMOTE"): {"recall": 0.88, "specificity": 0.88, "g_value": 0.88, "f1": 0.88, "accuracy": 0.8796},
    ("CNN", "MFCC", "ADASYN"): {"recall": 0.80, "specificity": 0.78, "g_value": 0.79, "f1": 0.80, "accuracy": 0.7936},
    ("CNN", "MFCC", "Borderline-SMOTE"): {"recall": 0.82, "specificity": 0.81, "g_value": 0.81, "f1": 0.82, "accuracy": 0.8194},
    ("CNN", "LPC", "SMOTE"): {"recall": 1.00, "specificity": 0.97, "g_value": 0.98, "f1": 0.99, "accuracy": 0.9889},
    ("CNN", "LPC", "ADASYN"): {"recall": 0.95, "specificity": 0.92, "g_value": 0.94, "f1": 0.93, "accuracy": 0.9361},
    ("CNN", "LPC", "Borderline-SMOTE"): {"recall": 0.99, "specificity": 0.98, "g_value": 0.98, "f1": 0.98, "accuracy": 0.9828},
}

# Confusion matrices (tp, fn, fp, tn) from Figs 7, 8, 9 (rows=Normal/Pathol, cols=Pred Normal/Pathol)
PAPER_CMS_IMBALANCED: dict[tuple[str, str], tuple[int, int, int, int]] = {
    ("FNN", "MFCC"): (89, 117, 49, 359),
    ("FNN", "LPC"): (72, 134, 42, 366),
    ("CNN", "MFCC"): (91, 115, 55, 353),
    ("CNN", "LPC"): (56, 150, 20, 388),
}

PAPER_CMS_BALANCED: dict[tuple[str, str, str], tuple[int, int, int, int]] = {
    ("FNN", "MFCC", "SMOTE"): (347, 60, 63, 344),
    ("FNN", "MFCC", "ADASYN"): (284, 123, 125, 282),
    ("FNN", "MFCC", "Borderline-SMOTE"): (347, 60, 62, 345),
    ("FNN", "LPC", "SMOTE"): (374, 33, 36, 371),
    ("FNN", "LPC", "ADASYN"): (373, 34, 38, 369),
    ("FNN", "LPC", "Borderline-SMOTE"): (371, 36, 39, 368),
    ("CNN", "MFCC", "SMOTE"): (359, 48, 50, 357),
    ("CNN", "MFCC", "ADASYN"): (325, 82, 86, 321),
    ("CNN", "MFCC", "Borderline-SMOTE"): (335, 72, 75, 332),
    ("CNN", "LPC", "SMOTE"): (407, 0, 9, 398),
    ("CNN", "LPC", "ADASYN"): (387, 20, 32, 375),
    ("CNN", "LPC", "Borderline-SMOTE"): (403, 4, 10, 397),
}
