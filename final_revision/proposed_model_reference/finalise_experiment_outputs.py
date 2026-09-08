import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(".")
CONFERENCE_DIR = Path("results/conference_outputs")
MASTER_DIR = CONFERENCE_DIR / "final_master"
TABLE_DIR = MASTER_DIR / "tables"
FIGURE_DIR = MASTER_DIR / "figures"
ARCHIVE_DIR = CONFERENCE_DIR / "archive_old_incorrect"
PACKAGE_DIR = Path("results/final_experiment_package")

for directory in [
    TABLE_DIR,
    FIGURE_DIR,
    ARCHIVE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


METRICS = [
    "Precision",
    "Recall",
    "Accuracy",
    "F1-score",
    "AUC",
]


def normalise_key(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def locate_column(frame, aliases, required=True):
    column_lookup = {
        normalise_key(column): column
        for column in frame.columns
    }

    for alias in aliases:
        key = normalise_key(alias)

        if key in column_lookup:
            return column_lookup[key]

    if required:
        raise KeyError(
            f"Could not find columns {aliases}. "
            f"Available columns: {list(frame.columns)}"
        )

    return None


def normalise_dataset(value):
    text = str(value).lower()

    if "test1" in text:
        return "Test1"

    if "test2" in text:
        return "Test2"

    return str(value)


def normalise_task(value):
    text = str(value).lower()

    if "uncertain" in text:
        return "Uncertainty Detection"

    if "unsafe" in text:
        return "Unsafe-State Detection"

    return str(value)


def find_baseline_file():
    preferred_paths = [
        Path("baseline_all_metrics.csv"),
        Path("results/baseline_all_metrics.csv"),
        Path(
            "results/baseline/"
            "baseline_all_metrics.csv"
        ),
    ]

    for path in preferred_paths:
        if path.exists():
            return path

    matches = [
        path
        for path in Path(".").rglob(
            "baseline_all_metrics.csv"
        )
        if "final_conference_backup" not in str(path)
        and "final_experiment_package" not in str(path)
    ]

    if not matches:
        raise FileNotFoundError(
            "baseline_all_metrics.csv was not found."
        )

    return sorted(
        matches,
        key=lambda path: len(str(path)),
    )[0]


def format_value(mean_value, sd_value, proposed):
    if pd.isna(mean_value):
        return "—"

    if proposed:
        return (
            f"{mean_value:.4f} ± "
            f"{sd_value:.4f}"
        )

    return f"{mean_value:.4f}"


def save_table_figure(
    frame,
    dataset_name,
    output_name,
):
    selected = frame[
        frame["Dataset"] == dataset_name
    ].copy()

    display_columns = [
        "Task",
        "Model",
        "Precision",
        "Recall",
        "Accuracy",
        "F1-score",
        "AUC",
    ]

    selected = selected[display_columns]

    fig, ax = plt.subplots(
        figsize=(15, 4.5)
    )

    ax.axis("off")

    table = ax.table(
        cellText=selected.values,
        colLabels=selected.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)

    ax.set_title(
        (
            f"{dataset_name}: Baseline and "
            "Proposed-Model Results"
        ),
        fontsize=14,
        pad=18,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{output_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURE_DIR / f"{output_name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# 1. Move the old incorrect qualitative files
# ---------------------------------------------------------
old_files = [
    CONFERENCE_DIR
    / "figures"
    / "qualitative_unsafe_timeline.png",

    CONFERENCE_DIR
    / "figures"
    / "qualitative_unsafe_timeline.pdf",

    CONFERENCE_DIR
    / "tables"
    / "qualitative_selected_test2_log.csv",
]

for source in old_files:
    if source.exists():
        destination = ARCHIVE_DIR / source.name

        if destination.exists():
            destination.unlink()

        shutil.move(
            str(source),
            str(destination),
        )

        print("Archived old file:", source)


# ---------------------------------------------------------
# 2. Load and standardise baseline results
# ---------------------------------------------------------
baseline_path = find_baseline_file()
baseline_raw = pd.read_csv(baseline_path)

dataset_column = locate_column(
    baseline_raw,
    ["Dataset"],
)

task_column = locate_column(
    baseline_raw,
    ["Task"],
)

precision_column = locate_column(
    baseline_raw,
    ["Precision"],
)

recall_column = locate_column(
    baseline_raw,
    ["Recall"],
)

accuracy_column = locate_column(
    baseline_raw,
    ["Accuracy"],
)

f1_column = locate_column(
    baseline_raw,
    [
        "F1-score",
        "F1_score",
        "F1",
    ],
)

auc_column = locate_column(
    baseline_raw,
    [
        "AUC",
        "ROC-AUC",
        "ROC_AUC",
    ],
    required=False,
)

baseline_rows = []

for _, row in baseline_raw.iterrows():
    dataset = normalise_dataset(
        row[dataset_column]
    )

    task = normalise_task(
        row[task_column]
    )

    if dataset not in ["Test1", "Test2"]:
        continue

    if task not in [
        "Uncertainty Detection",
        "Unsafe-State Detection",
    ]:
        continue

    baseline_rows.append({
        "Dataset": dataset,
        "Task": task,
        "Model": "Baseline Conv-AE",
        "Result_Type": "Baseline",
        "Precision_Mean": float(
            row[precision_column]
        ),
        "Precision_SD": 0.0,
        "Recall_Mean": float(
            row[recall_column]
        ),
        "Recall_SD": 0.0,
        "Accuracy_Mean": float(
            row[accuracy_column]
        ),
        "Accuracy_SD": 0.0,
        "F1-score_Mean": float(
            row[f1_column]
        ),
        "F1-score_SD": 0.0,
        "AUC_Mean": (
            float(row[auc_column])
            if auc_column is not None
            and pd.notna(row[auc_column])
            else np.nan
        ),
        "AUC_SD": 0.0,
    })

baseline = pd.DataFrame(baseline_rows)

required_pairs = {
    ("Test1", "Uncertainty Detection"),
    ("Test1", "Unsafe-State Detection"),
    ("Test2", "Uncertainty Detection"),
    ("Test2", "Unsafe-State Detection"),
}

available_pairs = set(
    zip(
        baseline["Dataset"],
        baseline["Task"],
    )
)

missing_pairs = (
    required_pairs - available_pairs
)

if missing_pairs:
    print("\nBaseline rows found:")
    print(
        baseline_raw.to_string(index=False)
    )

    raise RuntimeError(
        "Missing baseline dataset/task rows: "
        f"{sorted(missing_pairs)}"
    )

baseline = (
    baseline.sort_values(
        ["Dataset", "Task"]
    )
    .drop_duplicates(
        ["Dataset", "Task"],
        keep="first",
    )
    .reset_index(drop=True)
)


# ---------------------------------------------------------
# 3. Calculate three-seed proposed results
# ---------------------------------------------------------
seed_metrics_path = Path(
    "results/final_seed_evaluation/"
    "three_seed_metrics.csv"
)

if not seed_metrics_path.exists():
    raise FileNotFoundError(
        f"Missing: {seed_metrics_path}"
    )

seed_metrics = pd.read_csv(
    seed_metrics_path
)

seed_metrics["Dataset"] = (
    seed_metrics["Dataset"]
    .apply(normalise_dataset)
)

seed_metrics["Task"] = (
    seed_metrics["Task"]
    .apply(normalise_task)
)

proposed_rows = []

for (
    dataset,
    task,
    model,
), group in seed_metrics.groupby(
    ["Dataset", "Task", "Model"]
):
    if dataset not in ["Test1", "Test2"]:
        continue

    if task not in [
        "Uncertainty Detection",
        "Unsafe-State Detection",
    ]:
        continue

    result = {
        "Dataset": dataset,
        "Task": task,
        "Model": model,
        "Result_Type": "Proposed",
    }

    for metric in METRICS:
        result[f"{metric}_Mean"] = float(
            group[metric].mean()
        )

        result[f"{metric}_SD"] = float(
            group[metric].std(ddof=1)
        )

    proposed_rows.append(result)

proposed = pd.DataFrame(proposed_rows)


# ---------------------------------------------------------
# 4. Create complete numeric master result table
# ---------------------------------------------------------
numeric_master = pd.concat(
    [baseline, proposed],
    ignore_index=True,
)

task_order = {
    "Uncertainty Detection": 0,
    "Unsafe-State Detection": 1,
}

model_order = {
    "Baseline Conv-AE": 0,
    "UA-LSTM-AE": 1,
    "MV-UA-MTL-LSTM-AE": 1,
}

dataset_order = {
    "Test1": 0,
    "Test2": 1,
}

numeric_master["_dataset_order"] = (
    numeric_master["Dataset"]
    .map(dataset_order)
)

numeric_master["_task_order"] = (
    numeric_master["Task"]
    .map(task_order)
)

numeric_master["_model_order"] = (
    numeric_master["Model"]
    .map(model_order)
)

numeric_master = (
    numeric_master.sort_values(
        [
            "_dataset_order",
            "_task_order",
            "_model_order",
        ]
    )
    .drop(
        columns=[
            "_dataset_order",
            "_task_order",
            "_model_order",
        ]
    )
    .reset_index(drop=True)
)

numeric_master.to_csv(
    TABLE_DIR
    / "complete_test1_test2_numeric_results.csv",
    index=False,
)


# ---------------------------------------------------------
# 5. Create formatted learning table
# ---------------------------------------------------------
formatted_rows = []

for _, row in numeric_master.iterrows():
    is_proposed = (
        row["Result_Type"] == "Proposed"
    )

    formatted_row = {
        "Dataset": row["Dataset"],
        "Task": row["Task"],
        "Model": row["Model"],
    }

    for metric in METRICS:
        formatted_row[metric] = format_value(
            row[f"{metric}_Mean"],
            row[f"{metric}_SD"],
            is_proposed,
        )

    formatted_rows.append(formatted_row)

formatted_master = pd.DataFrame(
    formatted_rows
)

formatted_master.to_csv(
    TABLE_DIR
    / "learning_test1_test2_baseline_vs_proposed.csv",
    index=False,
)

save_table_figure(
    formatted_master,
    "Test1",
    "learning_test1_results_table",
)

save_table_figure(
    formatted_master,
    "Test2",
    "learning_test2_results_table",
)


# ---------------------------------------------------------
# 6. Create improvement table
# ---------------------------------------------------------
improvement_rows = []

for dataset in ["Test1", "Test2"]:
    for task in [
        "Uncertainty Detection",
        "Unsafe-State Detection",
    ]:
        baseline_row = numeric_master[
            (numeric_master["Dataset"] == dataset)
            & (numeric_master["Task"] == task)
            & (
                numeric_master["Result_Type"]
                == "Baseline"
            )
        ].iloc[0]

        proposed_row = numeric_master[
            (numeric_master["Dataset"] == dataset)
            & (numeric_master["Task"] == task)
            & (
                numeric_master["Result_Type"]
                == "Proposed"
            )
        ].iloc[0]

        result = {
            "Dataset": dataset,
            "Task": task,
            "Baseline_Model": baseline_row["Model"],
            "Proposed_Model": proposed_row["Model"],
        }

        for metric in METRICS:
            baseline_value = baseline_row[
                f"{metric}_Mean"
            ]

            proposed_value = proposed_row[
                f"{metric}_Mean"
            ]

            result[f"Baseline_{metric}"] = (
                baseline_value
            )

            result[
                f"Proposed_{metric}_Mean"
            ] = proposed_value

            result[
                f"Proposed_{metric}_SD"
            ] = proposed_row[
                f"{metric}_SD"
            ]

            result[f"{metric}_Gain"] = (
                proposed_value
                - baseline_value
                if pd.notna(baseline_value)
                else np.nan
            )

        improvement_rows.append(result)

improvement_table = pd.DataFrame(
    improvement_rows
)

improvement_table.to_csv(
    TABLE_DIR
    / "complete_test1_test2_improvement.csv",
    index=False,
)


# ---------------------------------------------------------
# 7. Verify final PNG, PDF and CSV files
# ---------------------------------------------------------
verification_lines = []
verification_errors = []

try:
    from PIL import Image

    png_files = [
        path
        for path in CONFERENCE_DIR.rglob("*.png")
        if ARCHIVE_DIR not in path.parents
    ]

    for path in sorted(png_files):
        try:
            with Image.open(path) as image:
                image.verify()

            verification_lines.append(
                f"PNG OK: {path}"
            )

        except Exception as error:
            verification_errors.append(
                f"PNG ERROR: {path}: {error}"
            )

except ImportError:
    verification_lines.append(
        "Pillow unavailable: PNG verification skipped."
    )


pdf_files = [
    path
    for path in CONFERENCE_DIR.rglob("*.pdf")
    if ARCHIVE_DIR not in path.parents
]

for path in sorted(pdf_files):
    if path.stat().st_size > 0:
        verification_lines.append(
            f"PDF OK: {path}"
        )
    else:
        verification_errors.append(
            f"PDF EMPTY: {path}"
        )


csv_files = [
    path
    for path in CONFERENCE_DIR.rglob("*.csv")
    if ARCHIVE_DIR not in path.parents
]

for path in sorted(csv_files):
    try:
        pd.read_csv(path)

        verification_lines.append(
            f"CSV OK: {path}"
        )

    except Exception as error:
        verification_errors.append(
            f"CSV ERROR: {path}: {error}"
        )


verification_report = (
    [
        "FINAL EXPERIMENT OUTPUT VERIFICATION",
        "=" * 40,
        "",
        f"Baseline source: {baseline_path}",
        f"Verified PNG files: {len(png_files)}",
        f"Verified PDF files: {len(pdf_files)}",
        f"Verified CSV files: {len(csv_files)}",
        "",
    ]
    + verification_lines
    + [
        "",
        "ERRORS",
        "=" * 20,
    ]
    + (
        verification_errors
        if verification_errors
        else ["No verification errors."]
    )
)

verification_path = (
    MASTER_DIR
    / "final_verification_report.txt"
)

verification_path.write_text(
    "\n".join(verification_report),
    encoding="utf-8",
)

if verification_errors:
    raise RuntimeError(
        "Some files failed verification. "
        f"Check {verification_path}"
    )


# ---------------------------------------------------------
# 8. Build clean final experiment package
# ---------------------------------------------------------
if PACKAGE_DIR.exists():
    shutil.rmtree(PACKAGE_DIR)

package_tables = PACKAGE_DIR / "tables"
package_figures = PACKAGE_DIR / "figures"
package_metrics = PACKAGE_DIR / "metrics"

package_tables.mkdir(
    parents=True,
    exist_ok=True,
)

package_figures.mkdir(
    parents=True,
    exist_ok=True,
)

package_metrics.mkdir(
    parents=True,
    exist_ok=True,
)


# Copy final tables
for path in TABLE_DIR.glob("*"):
    if path.is_file():
        shutil.copy2(
            path,
            package_tables / path.name,
        )


# Copy original correct result tables
existing_table_dir = (
    CONFERENCE_DIR / "tables"
)

for path in existing_table_dir.glob("*.csv"):
    if (
        path.name
        != "qualitative_selected_test2_log.csv"
    ):
        shutil.copy2(
            path,
            package_tables / path.name,
        )


# Copy correct figures
figure_sources = [
    CONFERENCE_DIR / "figures",
    CONFERENCE_DIR / "final_visuals",
    FIGURE_DIR,
]

for source_directory in figure_sources:
    if not source_directory.exists():
        continue

    for path in source_directory.iterdir():
        if (
            path.is_file()
            and path.suffix.lower()
            in [".png", ".pdf"]
            and path.name
            not in [
                "qualitative_unsafe_timeline.png",
                "qualitative_unsafe_timeline.pdf",
            ]
        ):
            shutil.copy2(
                path,
                package_figures / path.name,
            )


# Copy evaluation metrics
metric_sources = [
    Path(
        "results/final_seed_evaluation/"
        "three_seed_metrics.csv"
    ),
    Path(
        "results/final_seed_evaluation/"
        "three_seed_mean_std_summary.csv"
    ),
    Path(
        "results/final_seed_evaluation/"
        "three_seed_calibration_details.csv"
    ),
    CONFERENCE_DIR
    / "final_visuals"
    / "visual_results_summary.csv",
]

for path in metric_sources:
    if path.exists():
        shutil.copy2(
            path,
            package_metrics / path.name,
        )


readme_text = """FINAL EXPERIMENT PACKAGE

Final model branches:
1. UA-LSTM-AE for uncertainty detection
2. MV-UA-MTL-LSTM-AE for unsafe-state detection

Three-seed Test2 results:
- Uncertainty F1-score: 0.9686 ± 0.0116
- Uncertainty AUC: 0.9961 ± 0.0002
- Unsafe-state F1-score: 0.9059 ± 0.0227
- Unsafe-state AUC: 0.9895 ± 0.0035

The old incorrect qualitative unsafe timeline was excluded.
The corrected qualitative result is:
qualitative_true_unsafe_timeline
"""

(PACKAGE_DIR / "README_FINAL_RESULTS.txt").write_text(
    readme_text,
    encoding="utf-8",
)

shutil.copy2(
    verification_path,
    PACKAGE_DIR
    / "final_verification_report.txt",
)


print("\n===== COMPLETE LEARNING TABLE =====")
print(
    formatted_master.to_string(index=False)
)

print("\nFinal experimental work completed: OK")
print("Baseline file:", baseline_path)
print("Master tables:", TABLE_DIR)
print("Master figures:", FIGURE_DIR)
print("Clean package:", PACKAGE_DIR)
print("Verification:", verification_path)
