from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUT_DIR = Path("results/conference_outputs")
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

METRICS = [
    "Precision",
    "Recall",
    "Accuracy",
    "F1-score",
    "AUC",
]

per_seed = pd.read_csv(
    "results/final_seed_evaluation/three_seed_metrics.csv"
)

summary = pd.read_csv(
    "results/final_seed_evaluation/"
    "three_seed_mean_std_summary.csv"
)

baseline_paths = [
    Path("baseline_all_metrics.csv"),
    Path("results/baseline_all_metrics.csv"),
]

baseline_path = next(
    (path for path in baseline_paths if path.exists()),
    None,
)

if baseline_path is None:
    raise FileNotFoundError(
        "baseline_all_metrics.csv was not found."
    )

baseline = pd.read_csv(baseline_path)


# ---------------------------------------------------------
# Table 1: Test1 and Test2 three-seed mean ± SD
# ---------------------------------------------------------
grouped = (
    per_seed.groupby(
        ["Model", "Dataset", "Task"],
        as_index=False,
    )[METRICS]
    .agg(["mean", "std"])
)

grouped.columns = [
    "_".join(column).strip("_")
    if isinstance(column, tuple)
    else column
    for column in grouped.columns
]

grouped = grouped.reset_index()

grouped.to_csv(
    TABLE_DIR / "test1_test2_mean_std_numeric.csv",
    index=False,
)

formatted_rows = []

for _, row in grouped.iterrows():
    formatted_row = {
        "Model": row["Model"],
        "Dataset": row["Dataset"],
        "Task": row["Task"],
    }

    for metric in METRICS:
        formatted_row[metric] = (
            f"{row[f'{metric}_mean']:.4f} ± "
            f"{row[f'{metric}_std']:.4f}"
        )

    formatted_rows.append(formatted_row)

formatted_table = pd.DataFrame(formatted_rows)

formatted_table.to_csv(
    TABLE_DIR / "test1_test2_mean_std_formatted.csv",
    index=False,
)


# ---------------------------------------------------------
# Table 2: Baseline versus proposed Test2 results
# ---------------------------------------------------------
comparison_rows = []

task_models = {
    "Uncertainty Detection": "UA-LSTM-AE",
    "Unsafe-State Detection": "MV-UA-MTL-LSTM-AE",
}

for task, proposed_model in task_models.items():
    baseline_row = baseline[
        baseline["Dataset"]
        .astype(str)
        .str.contains("Test2", case=False, na=False)
        & baseline["Task"].astype(str).eq(task)
    ]

    proposed_row = summary[
        summary["Task"].astype(str).eq(task)
        & summary["Model"].astype(str).eq(proposed_model)
    ]

    if baseline_row.empty:
        raise ValueError(
            f"Baseline Test2 result missing for: {task}"
        )

    if proposed_row.empty:
        raise ValueError(
            f"Proposed summary missing for: {task}"
        )

    baseline_row = baseline_row.iloc[0]
    proposed_row = proposed_row.iloc[0]

    row = {
        "Task": task,
        "Baseline_Model": "Baseline Conv-AE",
        "Proposed_Model": proposed_model,
    }

    for metric in METRICS:
        baseline_value = (
            float(baseline_row[metric])
            if metric in baseline_row.index
            and pd.notna(baseline_row[metric])
            else np.nan
        )

        proposed_mean = float(
            proposed_row[f"{metric}_Mean"]
        )

        proposed_sd = float(
            proposed_row[f"{metric}_SD"]
        )

        row[f"Baseline_{metric}"] = baseline_value
        row[f"Proposed_{metric}_Mean"] = proposed_mean
        row[f"Proposed_{metric}_SD"] = proposed_sd

        row[f"{metric}_Gain"] = (
            proposed_mean - baseline_value
            if not np.isnan(baseline_value)
            else np.nan
        )

    comparison_rows.append(row)

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    TABLE_DIR / "test2_baseline_vs_proposed.csv",
    index=False,
)


# ---------------------------------------------------------
# Figure 1: Test2 F1-score comparison
# ---------------------------------------------------------
tasks = ["Uncertainty", "Unsafe State"]

baseline_f1 = comparison[
    "Baseline_F1-score"
].to_numpy()

proposed_f1 = comparison[
    "Proposed_F1-score_Mean"
].to_numpy()

proposed_f1_sd = comparison[
    "Proposed_F1-score_SD"
].to_numpy()

x = np.arange(len(tasks))
width = 0.34

fig, ax = plt.subplots(figsize=(8, 5))

bars_baseline = ax.bar(
    x - width / 2,
    baseline_f1,
    width,
    label="Baseline Conv-AE",
)

bars_proposed = ax.bar(
    x + width / 2,
    proposed_f1,
    width,
    yerr=proposed_f1_sd,
    capsize=5,
    label="Proposed Model",
)

ax.set_ylabel("F1-score")
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.set_ylim(0.70, 1.02)
ax.set_title("Test2 F1-Score Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.25)

for bars in [bars_baseline, bars_proposed]:
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "test2_f1_score_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    FIGURE_DIR / "test2_f1_score_comparison.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------
# Figure 2: All performance metrics
# ---------------------------------------------------------
for task_index, task_name in enumerate(tasks):
    metric_names = [
        "Precision",
        "Recall",
        "Accuracy",
        "F1-score",
    ]

    baseline_values = [
        comparison.iloc[task_index][
            f"Baseline_{metric}"
        ]
        for metric in metric_names
    ]

    proposed_values = [
        comparison.iloc[task_index][
            f"Proposed_{metric}_Mean"
        ]
        for metric in metric_names
    ]

    proposed_sd = [
        comparison.iloc[task_index][
            f"Proposed_{metric}_SD"
        ]
        for metric in metric_names
    ]

    x_metric = np.arange(len(metric_names))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x_metric - width / 2,
        baseline_values,
        width,
        label="Baseline Conv-AE",
    )

    ax.bar(
        x_metric + width / 2,
        proposed_values,
        width,
        yerr=proposed_sd,
        capsize=4,
        label="Proposed Model",
    )

    ax.set_xticks(x_metric)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0.65, 1.03)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Test2 {task_name} Performance"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    filename = (
        task_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    fig.savefig(
        FIGURE_DIR
        / f"test2_{filename}_metrics.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURE_DIR
        / f"test2_{filename}_metrics.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Figure 3: Three-seed stability
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))

for task, model in task_models.items():
    selected = per_seed[
        (per_seed["Dataset"] == "Test2-Evaluation")
        & (per_seed["Task"] == task)
        & (per_seed["Model"] == model)
    ].sort_values("Seed")

    label = (
        "Uncertainty Branch"
        if task == "Uncertainty Detection"
        else "Unsafe-State Branch"
    )

    ax.plot(
        selected["Seed"],
        selected["F1-score"],
        marker="o",
        linewidth=2,
        label=label,
    )

ax.set_xlabel("Random Seed")
ax.set_ylabel("Test2 F1-score")
ax.set_xticks([42, 52, 62])
ax.set_ylim(0.84, 1.00)
ax.set_title("Three-Seed Performance Stability")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "three_seed_f1_stability.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    FIGURE_DIR / "three_seed_f1_stability.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------
# Figure 4: F1 improvement visual
# ---------------------------------------------------------
f1_gains = comparison[
    "F1-score_Gain"
].to_numpy()

fig, ax = plt.subplots(figsize=(8, 4.5))

for index, gain in enumerate(f1_gains):
    ax.hlines(
        y=index,
        xmin=0,
        xmax=gain,
        linewidth=3,
    )

    ax.plot(
        gain,
        index,
        "o",
        markersize=10,
    )

    ax.text(
        gain + 0.003,
        index,
        f"+{gain:.4f}",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

ax.axvline(0, linewidth=1)
ax.set_yticks([0, 1])
ax.set_yticklabels(tasks)
ax.set_xlabel("Absolute F1-score Improvement")
ax.set_title("Performance Gain over Baseline")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "f1_score_gain_visual.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    FIGURE_DIR / "f1_score_gain_visual.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------
# Figure 5: Qualitative unsafe-state timeline
# ---------------------------------------------------------
prediction_path = Path(
    "results/mv_ua_mtl_lstm_ae/"
    "test2_mv_window_predictions.csv"
)

if prediction_path.exists():
    predictions = pd.read_csv(prediction_path)

    seed42_row = per_seed[
        (per_seed["Seed"] == 42)
        & (
            per_seed["Task"]
            == "Unsafe-State Detection"
        )
        & (
            per_seed["Dataset"]
            == "Test2-Evaluation"
        )
    ].iloc[0]

    threshold = float(seed42_row["Threshold"])

    candidate_logs = []

    for keys, group in predictions.groupby(
        ["log_folder", "log_name"],
        sort=False,
    ):
        risky_count = group["win_risky"].sum()

        if risky_count > 0:
            candidate_logs.append(
                (
                    float(
                        group[
                            "safety_probability"
                        ].max()
                    ),
                    keys,
                    group.copy(),
                )
            )

    if candidate_logs:
        candidate_logs.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        _, selected_keys, selected_log = (
            candidate_logs[0]
        )

        selected_log = selected_log.reset_index(
            drop=True
        )

        selected_log["window_index"] = np.arange(
            len(selected_log)
        )

        selected_log.to_csv(
            TABLE_DIR
            / "qualitative_selected_test2_log.csv",
            index=False,
        )

        fig, ax = plt.subplots(
            figsize=(11, 5)
        )

        ax.plot(
            selected_log["window_index"],
            selected_log["safety_probability"],
            linewidth=2,
            label="Predicted unsafe probability",
        )

        ax.axhline(
            threshold,
            linestyle="--",
            linewidth=2,
            label=f"Decision threshold = {threshold:.3f}",
        )

        risky_mask = (
            selected_log["win_risky"]
            .astype(int)
            .to_numpy()
        )

        ax.fill_between(
            selected_log["window_index"],
            0,
            1,
            where=risky_mask == 1,
            alpha=0.18,
            transform=ax.get_xaxis_transform(),
            label="Ground-truth risky window",
        )

        ax.set_xlabel("Temporal Window Index")
        ax.set_ylabel("Unsafe Probability")
        ax.set_ylim(0, 1.03)
        ax.set_title(
            "Qualitative Unsafe-State Prediction "
            "for a Test2 Flight Log"
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / "qualitative_unsafe_timeline.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig.savefig(
            FIGURE_DIR
            / "qualitative_unsafe_timeline.pdf",
            bbox_inches="tight",
        )

        plt.close(fig)


print("Conference tables and figures completed: OK")
print("Tables:", TABLE_DIR)
print("Figures:", FIGURE_DIR)

for path in sorted(FIGURE_DIR.glob("*.png")):
    print("Created:", path)
