# %%
import numpy as np
import matplotlib.pyplot as plt

# %%
def plot_model_performance(models, metrics, values):

    values = np.array(values)

    x = np.arange(len(models))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = []

    for i, metric in enumerate(metrics):
        bar = ax.bar(
            x + (i - (len(metrics) - 1) / 2) * width,
            values[:, i],
            width,
            label=metric
        )
        bars.append(bar)

    # Labels
    ax.set_xlabel("Model")
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(models)

    # Y-axis from 0 to 100
    ax.set_ylim(0, 105)

    ax.legend()

    # Add values above bars
    for bar_group in bars:
        for bar in bar_group:
            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=9
            )

    plt.tight_layout()
    plt.show()

# %%
#Binary
models = [
    "SVM",
    "Random Forest",
    "Logistic Regression"
]

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

values = [
    [79.92, 81.15, 77.95, 79.52],
    [79.13, 85.58, 70.08, 77.06],
    [76.77, 76.98, 76.37, 76.67]
]

plot_model_performance(models, metrics, values)

# %%
#Multi
models = [
    "SVM",
    "Random Forest",
    "Logistic Regression"
]

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

values = [
    [58.04, 58.12, 58.04, 57.99],
    [55.36, 55.05, 55.36, 55.18],
    [51.78, 55.08, 51.78, 52.62]
]

plot_model_performance(models, metrics, values)
