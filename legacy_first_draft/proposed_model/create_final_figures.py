from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


COMPARISON_PATH = Path(
    "results/final_comparison/all_model_comparison.csv"
)

FIGURE_DIR = Path("results/final_figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

comparison = pd.read_csv(COMPARISON_PATH)

# Improve model labels for the figures.
comparison["Model"] = comparison["Model"].replace({
    "Baseline Conv-AE": "Conv-AE Baseline",
    "UA-MTL-LSTM-AE (Ablation)": "UA-MTL-LSTM-AE",
})

# ---------------------------------------------------------
# Figure 1: F1-score comparison
# ---------------------------------------------------------
f1_table = comparison.pivot(
    index="Task",
    columns="Model",
    values="F1-score",
)

ax = f1_table.plot(
    kind="bar",
    figsize=(9, 5),
)

ax.set_title("F1-Score Comparison on the Held-Out Test2 Dataset")
ax.set_xlabel("")
ax.set_ylabel("F1-score")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Model")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "test2_f1_score_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# ---------------------------------------------------------
# Figure 2: Uncertainty-detection metrics
# ---------------------------------------------------------
uncertainty = comparison[
    comparison["Task"] == "Uncertainty Detection"
].copy()

uncertainty_plot = uncertainty.set_index("Model")[
    ["Precision", "Recall", "Accuracy", "F1-score"]
]

ax = uncertainty_plot.plot(
    kind="bar",
    figsize=(10, 5),
)

ax.set_title("Test2 Uncertainty-Detection Performance")
ax.set_xlabel("")
ax.set_ylabel("Metric value")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Metric")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "test2_uncertainty_metrics.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# ---------------------------------------------------------
# Figure 3: Unsafe-state metrics
# ---------------------------------------------------------
unsafe = comparison[
    comparison["Task"] == "Unsafe-State Detection"
].copy()

unsafe_plot = unsafe.set_index("Model")[
    ["Precision", "Recall", "Accuracy", "F1-score"]
]

ax = unsafe_plot.plot(
    kind="bar",
    figsize=(10, 5),
)

ax.set_title("Test2 Unsafe-State Detection Performance")
ax.set_xlabel("")
ax.set_ylabel("Metric value")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Metric")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "test2_unsafe_state_metrics.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# ---------------------------------------------------------
# Figure 4: UA-LSTM-AE training history
# ---------------------------------------------------------
ua_history_path = Path(
    "results/ua_lstm_ae_logsplit/training_history.csv"
)

if ua_history_path.exists():
    history = pd.read_csv(ua_history_path)

    if {"loss", "val_loss"}.issubset(history.columns):
        plt.figure(figsize=(8, 5))
        plt.plot(
            history["epoch"] + 1,
            history["loss"],
            label="Training loss",
        )
        plt.plot(
            history["epoch"] + 1,
            history["val_loss"],
            label="Validation loss",
        )

        plt.title("UA-LSTM-AE Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "ua_lstm_ae_training_history.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

# ---------------------------------------------------------
# Figure 5: UA-MTL-LSTM-AE validation AUC history
# ---------------------------------------------------------
mtl_history_path = Path(
    "results/ua_mtl_lstm_ae/training_history.csv"
)

if mtl_history_path.exists():
    history = pd.read_csv(mtl_history_path)

    auc_columns = [
        column for column in history.columns
        if "safety_output_auc" in column
    ]

    if auc_columns:
        plt.figure(figsize=(8, 5))

        for column in auc_columns:
            label = column.replace("_", " ").title()
            plt.plot(
                history["epoch"] + 1,
                history[column],
                label=label,
            )

        plt.title("UA-MTL-LSTM-AE Safety AUC History")
        plt.xlabel("Epoch")
        plt.ylabel("AUC")
        plt.ylim(0, 1.05)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "ua_mtl_lstm_ae_auc_history.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

# ---------------------------------------------------------
# Ablation summary table
# ---------------------------------------------------------
ablation = comparison[
    [
        "Model",
        "Task",
        "Precision",
        "Recall",
        "Accuracy",
        "F1-score",
        "Precision_vs_Baseline",
        "Recall_vs_Baseline",
        "Accuracy_vs_Baseline",
        "F1-score_vs_Baseline",
    ]
].copy()

ablation["Interpretation"] = ""

ablation.loc[
    (
        ablation["Model"] == "UA-LSTM-AE"
    )
    & (
        ablation["Task"] == "Uncertainty Detection"
    ),
    "Interpretation",
] = "Best proposed uncertainty-detection result"

ablation.loc[
    (
        ablation["Model"] == "UA-LSTM-AE"
    )
    & (
        ablation["Task"] == "Unsafe-State Detection"
    ),
    "Interpretation",
] = "Competitive but slightly below baseline"

ablation.loc[
    ablation["Model"] == "UA-MTL-LSTM-AE",
    "Interpretation",
] = "Multi-task ablation; lower F1 than the main model"

ablation.to_csv(
    "results/final_comparison/ablation_summary.csv",
    index=False,
)

print("Final figures and ablation summary created: OK")
print("\nSaved figures:")

for path in sorted(FIGURE_DIR.glob("*.png")):
    print(path)

print(
    "\nSaved table:",
    "results/final_comparison/ablation_summary.csv",
)
