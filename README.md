# UA-SafeNav

## Dual-Branch Uncertainty and Unsafe-State Detection for Safe UAV Navigation in Urban Environments

[![IEEE Xplore](https://img.shields.io/badge/IEEE-Xplore-00629B)](https://ieeexplore.ieee.org/document/11769209)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICCWAMTIP72078.2026.11769209-blue)](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769209)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13.1-FF6F00)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C)](https://pytorch.org/)
[![Research](https://img.shields.io/badge/Research-UAV%20Safety-green)](https://github.com/rafrio99/UA-SafeNav)

Official implementation of **UA-SafeNav: Dual-Branch Uncertainty and Unsafe-State Detection for Safe UAV Navigation in Urban Environments**.

Published in **IEEE ICCWAMTIP 2026**.

**[IEEE Xplore](https://ieeexplore.ieee.org/document/11769209) | [DOI](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769209) | [Citation](#citation)**

UA-SafeNav is a dual-branch temporal deep learning framework for offline UAV flight-log safety assessment.

The framework independently performs:

- **Uncertainty detection** using UA-LSTM-AE.
- **Unsafe-state detection** using MV-UA-MTL-LSTM-AE.

UA-SafeNav integrates temporal sequence modelling, reconstruction-based anomaly detection, multi-head self-attention, obstacle-context fusion, multi-task learning, and calibrated flight-log-level decision-making.

---

## Overview

Safe UAV operation requires reliable identification of abnormal flight behaviour and potentially unsafe conditions.

Behavioural uncertainty and unsafe states are related but are not necessarily equivalent. An uncertain flight may remain safe, while an unsafe condition may arise without substantial behavioural uncertainty.

UA-SafeNav addresses this distinction through two complementary assessment branches.

### Branch A: UA-LSTM-AE

The uncertainty detection branch employs:

- Univariate temporal sequence modelling
- The `r_zero` flight variable
- LSTM encoder-decoder architecture
- Reconstruction-based uncertainty scoring
- Window-level anomaly assessment
- Flight-log-level aggregation
- Test1-based aggregation and threshold calibration
- Fixed Test2 evaluation

### Branch B: MV-UA-MTL-LSTM-AE

The unsafe-state detection branch uses multivariable flight information:

- `x_zero`
- `y_zero`
- `z_zero`
- `r_zero`
- Obstacle-distance information

The architecture incorporates:

- Bidirectional LSTM temporal modelling
- Four-head temporal self-attention
- Residual connections
- Layer normalisation
- Latent LSTM representation
- Obstacle-context fusion
- Sequence reconstruction
- Multi-task learning
- Unsafe-state classification

The reconstruction pathway processes the four temporal flight variables, while the classification pathway additionally incorporates obstacle-distance context.

Both branches produce separate flight-log-level assessment outputs.

---

## Key Features

- Dual-branch UAV flight-log assessment
- Reconstruction-based uncertainty detection
- Multivariable unsafe-state classification
- Temporal anomaly detection
- LSTM and bidirectional LSTM architectures
- Multi-head temporal self-attention
- Obstacle-aware feature fusion
- Multi-task reconstruction and classification
- Flight-log-level aggregation
- Independent aggregation and threshold calibration
- Controlled three-seed evaluation
- Comparison against stronger temporal baselines
- Component-level ablation analysis
- Reproducibility resources and experimental evidence

---

## Framework Architecture

```text
                    UAV Flight Logs
                           |
                           v
              Flight-Log Preprocessing
                           |
                           v
              Temporal Windows (L = 25)
                           |
            +--------------+--------------+
            |                             |
            v                             v
       Branch A                      Branch B
      UA-LSTM-AE                MV-UA-MTL-LSTM-AE
            |                             |
       r_zero Input              Multivariable Input
            |                             |
       LSTM Encoder               Bidirectional LSTM
            |                             |
       LSTM Decoder              Temporal Self-Attention
            |                             |
   Reconstruction Error          Latent Representation
            |                             |
            |                   Obstacle-Context Fusion
            |                             |
            |                  Multi-Task Learning Heads
            |                             |
            v                             v
   Uncertainty Scores          Unsafe-State Probabilities
            |                             |
   Flight-Log Aggregation       Flight-Log Aggregation
            |                             |
    Test1 Calibration             Test1 Calibration
            |                             |
    Fixed Test2 Decision          Fixed Test2 Decision
            |                             |
            +--------------+--------------+
                           |
                           v
              Dual-Branch Safety Assessment
```

UA-SafeNav produces assessment outputs from recorded flight information. It does not directly generate UAV control or navigation commands.

---

## Mathematical Formulation

### 1. Flight-State Representation

The multivariable state of flight log $i$ at time step $t$ is represented as:

$$
x_{i,t} = [x_{\mathrm{zero}},y_{\mathrm{zero}},z_{\mathrm{zero}},r_{\mathrm{zero}},d_{\mathrm{obs}}]_{i,t}^{T}
$$

where:

- $x_{\mathrm{zero}}$, $y_{\mathrm{zero}}$, and $z_{\mathrm{zero}}$ are recorded flight variables.
- $r_{\mathrm{zero}}$ is the temporal variable used by the uncertainty branch.
- $d_{\mathrm{obs}}$ denotes obstacle distance.

### 2. Temporal Windowing

Each complete flight log is segmented into consecutive temporal windows:

$$
W_{i,n} = [x_{i,n},x_{i,n+1},\ldots,x_{i,n+L-1}]
$$

The experimental window length is:

$$
L = 25
$$

Each window retains its original flight-log identifier.

### 3. Reconstruction-Based Uncertainty Detection

The UA-LSTM-AE branch derives uncertainty scores from sequence reconstruction errors:

$$
e_{i,n}^{u} = \frac{1}{L}\sum_{t=1}^{L}(r_{i,n,t}-\hat{r}_{i,n,t})^2
$$

where:

- $r_{i,n,t}$ is the observed temporal value.
- $\hat{r}_{i,n,t}$ is the reconstructed value.
- $e_{i,n}^{u}$ is the window-level uncertainty score.

The window-level scores are aggregated into a flight-log uncertainty score:

$$
U_i = A_u(e_{i,1}^{u},e_{i,2}^{u},\ldots,e_{i,N_i}^{u})
$$

The final uncertainty prediction is:

$$
\hat{y}_i^u = I(U_i>\tau_u)
$$

where $A_u$ is the selected aggregation rule and $\tau_u$ is the uncertainty decision threshold.

### 4. Temporal Self-Attention

The unsafe-state branch derives temporal query, key, and value representations:

$$
Q = HW_Q
$$

$$
K = HW_K
$$

$$
V = HW_V
$$

The attention-enhanced hidden representation is:

$$
H' = \mathrm{LN}(H+\mathrm{MHA}(Q,K,V))
$$

where:

- $\mathrm{MHA}$ denotes four-head temporal self-attention.
- $\mathrm{LN}$ denotes layer normalisation.
- $H$ denotes the bidirectional temporal representation.

### 5. Obstacle-Context Fusion

Obstacle-distance information is processed through a separate context pathway:

$$
o_{i,n} = g_{\mathrm{obs}}(d_{i,n}^{\mathrm{obs}})
$$

The unsafe-state probability is estimated using the temporal latent representation and obstacle context:

$$
p_{i,n}^{s} = \sigma(g_{\mathrm{cls}}([z_{i,n};o_{i,n}]))
$$

where:

- $z_{i,n}$ denotes the temporal latent representation.
- $o_{i,n}$ denotes the learned obstacle context.
- $p_{i,n}^{s}$ denotes the window-level unsafe-state probability.

### 6. Multi-Task Learning Objective

The reconstruction and classification objectives are jointly optimised:

$$
L_{\mathrm{MTL}} = \lambda_{\mathrm{rec}}L_{\mathrm{rec}}+\lambda_{\mathrm{cls}}L_{\mathrm{cls}}
$$

where:

- $L_{\mathrm{rec}}$ is the sequence reconstruction loss.
- $L_{\mathrm{cls}}$ is the unsafe-state classification loss.
- $\lambda_{\mathrm{rec}}$ and $\lambda_{\mathrm{cls}}$ control the respective loss contributions.

### 7. Unsafe-State Decision

Window-level unsafe-state probabilities are aggregated as:

$$
S_i = A_s(p_{i,1}^{s},p_{i,2}^{s},\ldots,p_{i,N_i}^{s})
$$

The final unsafe-state prediction is:

$$
\hat{y}_i^s = I(S_i>\tau_s)
$$

where $A_s$ is the selected aggregation rule and $\tau_s$ is the unsafe-state decision threshold.

### 8. Final Dual-Branch Output

UA-SafeNav retains the uncertainty and unsafe-state predictions independently:

$$
y_i^{\mathrm{UA-SafeNav}} = [\hat{y}_i^u,\hat{y}_i^s]^T
$$

| Uncertainty | Unsafe State | Assessment |
|---:|---:|---|
| 0 | 0 | Certain–Safe |
| 1 | 0 | Uncertain–Safe |
| 0 | 1 | Certain–Unsafe |
| 1 | 1 | Uncertain–Unsafe |

These categories describe calibrated model predictions rather than guaranteed physical safety conditions.

---

## Dataset

The experiments use the UAV flight-log dataset introduced in:

**When Uncertainty Leads to Unsafety: Empirical Insights into the Role of Uncertainty in Unmanned Aerial Vehicle Safety.**

Authors: Sajad Khatiri, Fatemeh Mohammadi Amin, Sebastiano Panichella, and Paolo Tonella.

Published in *Empirical Software Engineering*, 2025.

- [Original Dataset Paper](https://doi.org/10.1007/s10664-025-10697-z)
- [Original Replication Package](https://zenodo.org/doi/10.5281/zenodo.10393522)

The original dataset is not redistributed in this repository.

Researchers should obtain the dataset and supporting resources from the original authors and comply with their corresponding licensing conditions.

---

## Evaluation Protocol

The dataset is organised at the complete flight-log level.

| Data Split | Purpose |
|---|---|
| Train | Model learning |
| Test1 | Aggregation-rule selection and threshold calibration |
| Test2 | Final evaluation |

All temporal windows originating from the same flight log must remain within the same data split to prevent information leakage.

The unsafe-state branch uses window-level risky supervision during training. Test1 calibration and Test2 reporting use the authoritative flight-log-level unsafe-state target.

### Experimental Settings

| Setting | Value |
|---|---|
| Temporal window length | 25 |
| Training seeds | 42, 52, 62 |
| Number of training seeds | 3 |
| Evaluation level | Complete flight log |
| Calibration dataset | Test1 |
| Final evaluation dataset | Test2 |
| Temporal attention heads | 4 |
| Result reporting | Mean ± standard deviation |

The selected aggregation rules and decision thresholds are fixed before Test2 evaluation.

Test2 must not be used to tune model decision thresholds or select aggregation rules.

---

## Repository Structure

```text
UA-SafeNav/
│
├── legacy_first_draft/
│   ├── dataset_generation/
│   ├── proposed_model/
│   └── surrealist_extension/
│
├── final_revision/
│   ├── proposed_model_reference/
│   ├── ablations/
│   └── baselines/
│       ├── tranad/
│       ├── anomaly_transformer/
│       └── timesnet/
│
├── scripts/
│   ├── build_final_reviewer2_evidence.py
│   ├── make_fig3_results.py
│   └── recheck_timesnet_unsafe.py
│
├── results/
│   └── summary/
│
├── figures/
│   └── results/
│
├── requirements-tensorflow.txt
├── requirements-baselines.txt
├── LICENSE
├── README.md
└── .gitignore
```

---

## Development Stages

### Legacy First Draft

```text
legacy_first_draft/
```

This directory preserves the initial development-stage resources, including:

- Dataset preparation utilities
- Initial uncertainty-detection implementation
- Initial unsafe-state detection implementation
- Training and calibration scripts
- Evaluation utilities
- Supporting experimental code

These resources are retained for development-history transparency.

They should not be confused with the final published experimental configuration.

### Final Revision

```text
final_revision/
```

This directory contains the revised experimental implementations and reference resources associated with the final paper.

The proposed-model reference files are located in:

```text
final_revision/proposed_model_reference/
```

Use the final-revision resources when investigating the published results.

---

## Main Final-Revision Files

### Proposed Model Architectures

```text
final_revision/proposed_model_reference/ua_lstm_ae.py
final_revision/proposed_model_reference/ua_mtl_lstm_ae.py
final_revision/proposed_model_reference/mv_ua_mtl_lstm_ae.py
```

### Training Scripts

```text
train_ua_lstm_ae.py
train_ua_lstm_ae_logsplit.py
train_mv_ua_mtl_lstm_ae.py
```

### Evaluation Scripts

```text
evaluate_ua_lstm_ae.py
evaluate_ua_lstm_ae_logsplit.py
evaluate_ua_mtl_lstm_ae.py
evaluate_mv_ua_mtl_lstm_ae.py
```

### Calibration Scripts

```text
calibrate_ua_lstm_ae.py
calibrate_ua_lstm_ae_unsafe.py
```

### Final Result Utilities

```text
evaluate_final_seed_runs.py
build_final_comparison.py
build_selected_final_results.py
finalise_experiment_outputs.py
```

These files include reference implementations and experiment-specific utilities.

Some scripts retain original package imports, local dataset locations, checkpoint paths, and output directory assumptions that must be resolved before execution in a new environment.

---

## Compared Methods

### Uncertainty Detection

- Original dataset baseline
- TranAD
- Anomaly Transformer
- UA-LSTM-AE

### Unsafe-State Detection

- Original dataset baseline
- TimesNet
- MV-UA-MTL-LSTM-AE

The stronger temporal baselines are evaluated under the corresponding UA-SafeNav flight-log-level protocol.

The original dataset baselines are retained as previously published reference results.

---

## Stronger Temporal Baseline Adapters

UA-SafeNav-specific baseline adapters are located in:

```text
final_revision/baselines/
```

### TranAD

```text
final_revision/baselines/tranad/run_tranad_uasafenav.py
```

### Anomaly Transformer

```text
final_revision/baselines/anomaly_transformer/run_anomaly_transformer_uasafenav.py
```

### TimesNet

```text
final_revision/baselines/timesnet/run_timesnet_uasafenav.py
```

The complete third-party model repositories are not redistributed.

Researchers must obtain the required upstream implementations, prepare their dependencies, and configure the corresponding import paths.

The original third-party licensing and attribution requirements remain applicable.

---

# Installation and Reproduction

The following setup instructions assume a Linux or compatible Unix-like environment.

The proposed TensorFlow models and stronger PyTorch baselines use separate environments.

Do not install both requirement files into the same Python environment because their pinned dependency versions differ.

---

## 1. Clone the Repository

```bash
git clone https://github.com/rafrio99/UA-SafeNav.git
cd UA-SafeNav
```

Verify the repository contents:

```bash
pwd
ls -la
```

The repository root should contain:

```text
legacy_first_draft/
final_revision/
scripts/
results/
figures/
requirements-tensorflow.txt
requirements-baselines.txt
README.md
LICENSE
```

---

## 2. Create the TensorFlow Environment

The TensorFlow environment is intended for the proposed UA-SafeNav models and associated TensorFlow-based experimental utilities.

Python 3.10 is a suggested compatible interpreter version.

The exact original Python patch version is not recorded in the supplied requirements file.

### Option A: Using Conda

```bash
conda create -n uasafenav_tf python=3.10 -y
conda activate uasafenav_tf
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-tensorflow.txt
```

Verify package compatibility:

```bash
python -m pip check
```

### Option B: Using venv

```bash
python3.10 -m venv .venv_tf
source .venv_tf/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-tensorflow.txt
```

Choose either Conda or venv. Both are alternative environment-management approaches.

### TensorFlow Dependency Versions

The supplied requirement file specifies:

```text
tensorflow==2.13.1
numpy==1.24.3
pandas==2.2.3
scikit-learn==1.5.2
scipy==1.11.4
matplotlib==3.8.4
```

See [requirements-tensorflow.txt](requirements-tensorflow.txt).

### Verify TensorFlow Installation

```bash
python - <<'PY'
import sys
import tensorflow as tf
import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib

print("Python:", sys.version)
print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("SciPy:", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))
print("Build information:", tf.sysconfig.get_build_info())
PY
```

### TensorFlow GPU Compatibility

TensorFlow 2.13 uses the following tested GPU software configuration on Linux:

```text
CUDA:   11.8
cuDNN:   8.6
```

These versions describe TensorFlow's tested build configuration and are not a verified record of the original experimental workstation.

A compatible NVIDIA driver and accessible CUDA/cuDNN libraries are required for GPU execution.

Installing the TensorFlow Python package alone does not guarantee GPU availability.

Official TensorFlow installation documentation:

https://www.tensorflow.org/install/source#gpu

Check the available NVIDIA GPU:

```bash
nvidia-smi
```

### Verify Basic TensorFlow Execution

```bash
python - <<'PY'
import tensorflow as tf

x = tf.constant([1.0, 2.0, 3.0])
y = x * 2

print("TensorFlow result:", y.numpy())
print("Available GPUs:", tf.config.list_physical_devices("GPU"))
print("Basic TensorFlow execution: PASS")
PY
```

This is a basic execution check, not an end-to-end model reproduction test.

---

## 3. Create the PyTorch Baseline Environment

Use a separate environment for TranAD, Anomaly Transformer, and TimesNet.

If the TensorFlow Conda environment is active, deactivate it first:

```bash
conda deactivate
```

Create the baseline environment:

```bash
conda create -n uasafenav_baselines python=3.10 -y
conda activate uasafenav_baselines
```

Alternatively, using venv:

```bash
python3.10 -m venv .venv_baselines
source .venv_baselines/bin/activate
```

If another virtual environment is active, deactivate it before creating or activating the baseline environment.

### Install PyTorch

The baseline requirements specify PyTorch 2.6.0.

For example, install the CUDA 11.8 build on a compatible Linux system:

```bash
python -m pip install --upgrade pip

python -m pip install torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu118
```

Install the remaining pinned dependencies:

```bash
python -m pip install -r requirements-baselines.txt
```

PyTorch 2.6.0 is also available with CUDA 12.4 and CUDA 12.6 builds.

Select the appropriate CUDA-enabled build for your NVIDIA driver and computational environment.

CUDA 11.8 is provided as a compatible installation example. The exact original PyTorch CUDA build is not specified in the repository requirements.

Official PyTorch version-specific installation instructions:

https://pytorch.org/get-started/previous-versions/

### Baseline Dependency Versions

```text
torch==2.6.0
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.5.2
scipy==1.14.1
```

See [requirements-baselines.txt](requirements-baselines.txt).

### Verify PyTorch Installation

```bash
python - <<'PY'
import sys
import torch
import numpy as np
import pandas as pd
import sklearn
import scipy

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("SciPy:", scipy.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
PY
```

Check dependency compatibility:

```bash
python -m pip check
```

### Verify Basic PyTorch CUDA Execution

```bash
python - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA is not available"

x = torch.tensor([1.0, 2.0, 3.0], device="cuda")
y = x * 2

torch.cuda.synchronize()

print("GPU:", torch.cuda.get_device_name(0))
print("Result:", y.cpu().tolist())
print("Basic PyTorch CUDA execution: PASS")
PY
```

This confirms basic GPU tensor execution only.

---

## 4. Environment Comparison

| Dependency | TensorFlow Environment | PyTorch Baseline Environment |
|---|---|---|
| Suggested Python | 3.10 | 3.10 |
| TensorFlow | 2.13.1 | N/A |
| PyTorch | N/A | 2.6.0 |
| NumPy | 1.24.3 | 1.26.4 |
| Pandas | 2.2.3 | 2.2.3 |
| Scikit-learn | 1.5.2 | 1.5.2 |
| SciPy | 1.11.4 | 1.14.1 |
| Matplotlib | 3.8.4 | Not pinned |

The environments should remain separate.

Additional dependencies required by the original dataset utilities and third-party baseline repositories must be prepared independently.

---

## 5. Prepare the UAV Flight-Log Dataset

Obtain the original dataset from its official replication package:

https://zenodo.org/doi/10.5281/zenodo.10393522

The reference training scripts expect processed dataset resources, including:

```text
datasets/train_dataset.csv
```

The original dataset and generated intermediate files are not included in this repository.

Inspect the available dataset preparation utilities:

```bash
find legacy_first_draft/dataset_generation \
  -type f | sort
```

Inspect dataset path references in the final implementation:

```bash
grep -R -n \
  --include="*.py" \
  -E 'datasets/|dataset.csv' \
  final_revision/
```

The prepared training data must retain the required flight-log identifiers and recorded flight variables.

Reference fields include:

```text
log_folder
log_name
x_zero
y_zero
z_zero
r_zero
obstacle-distance
win_risky
```

Individual scripts may require additional fields.

Preserve the original dataset labels, flight-log identifiers, preprocessing rules, and split boundaries.

Do not substitute window-level risky labels for the authoritative final log-level unsafe-state target.

---

## 6. Prepare Required Local Modules

The reference TensorFlow training scripts import local model modules using the `proposed_model` package namespace.

Examples include:

```python
from proposed_model.ua_lstm_ae import build_ua_lstm_ae
```

```python
from proposed_model.mv_ua_mtl_lstm_ae import (
    build_mv_ua_mtl_lstm_ae,
)
```

They also reference the original dataset-processing module:

```python
from superialist.model import CNNModel
```

These package namespaces must be importable in the experimental environment.

The final reference files are provided under:

```text
final_revision/proposed_model_reference/
```

Prepare the package layout so that the original imports resolve to the intended model versions.

The original dataset-processing dependencies must also be obtained and configured using the original replication resources.

Do not silently substitute the legacy model implementation for the final revised architecture.

Inspect the local package references:

```bash
grep -R -n \
  --include="*.py" \
  -E '^from proposed_model|^from superialist' \
  final_revision/
```

Verify the required imports after configuring the package paths:

```bash
python - <<'PY'
from proposed_model.ua_lstm_ae import build_ua_lstm_ae
from proposed_model.mv_ua_mtl_lstm_ae import build_mv_ua_mtl_lstm_ae
from superialist.model import CNNModel

print("UA-LSTM-AE import: PASS")
print("MV-UA-MTL-LSTM-AE import: PASS")
print("Dataset-processing module import: PASS")
PY
```

This verification requires the package layout and external resources to have been prepared beforehand.

---

## 7. Inspect the Final Training Scripts

List the available final-revision Python files:

```bash
find final_revision/proposed_model_reference \
  -type f -name "*.py" | sort
```

The reference uncertainty training script is:

```text
final_revision/proposed_model_reference/train_ua_lstm_ae_logsplit.py
```

The reference unsafe-state training script is:

```text
final_revision/proposed_model_reference/train_mv_ua_mtl_lstm_ae.py
```

Inspect the training settings and local paths before execution:

```bash
grep -nE \
  'SEED|BATCH_SIZE|MAX_EPOCHS|MODEL_DIR|RESULT_DIR' \
  final_revision/proposed_model_reference/train_ua_lstm_ae_logsplit.py \
  final_revision/proposed_model_reference/train_mv_ua_mtl_lstm_ae.py
```

The inspected reference scripts contain the following default settings:

| Setting | UA-LSTM-AE Log-Split Reference | MV-UA-MTL-LSTM-AE Reference |
|---|---:|---:|
| Default seed | 42 | 42 |
| Batch size | 256 | 128 |
| Maximum epochs | 100 | 100 |

These are the defaults recorded in the reference scripts. They should not be interpreted as a complete specification of every final three-seed experiment.

The published evaluation uses:

```text
42
52
62
```

Some reference scripts contain hardcoded seed values and output locations rather than configurable command-line arguments.

Consequently, preparing the final three-seed runs requires confirming the intended experiment configuration and isolating each seed's checkpoints and result directories.

The original reference scripts should be preserved.

---

## 8. Reproduce the Final Experiments

The published experimental workflow consists of:

1. Obtain the original UAV flight-log dataset.
2. Prepare Train, Test1, and Test2 at complete flight-log level.
3. Preserve the original flight-log identifiers.
4. Construct temporal windows of length 25.
5. Prepare the final uncertainty-detection model.
6. Prepare the final unsafe-state detection model.
7. Train the corresponding models using seeds 42, 52, and 62.
8. Evaluate candidate aggregation rules using Test1.
9. Calibrate decision thresholds using Test1.
10. Freeze the selected aggregation-threshold pairs.
11. Evaluate the fixed models and calibrated procedure on Test2.
12. Evaluate the stronger temporal baselines.
13. Conduct the final unsafe-state ablation experiments.
14. Aggregate the three-seed numerical results.
15. Generate the final experimental evidence and result figures.

The repository provides reference scripts and numerical evidence for these stages.

A fully automated, portable end-to-end training command is not currently documented.

Exact execution requires the original dataset resources, model package layout, experiment-specific paths, appropriate checkpoints, and third-party baseline implementations.

---

## Aggregation Analysis

The candidate log-level aggregation strategies are:

- Maximum
- Mean
- 90th percentile
- 95th percentile
- Top-five mean

The Test1 aggregation results are:

| Aggregation | F1-score | AUC |
|---|---:|---:|
| Maximum | 0.8816 | 0.9796 |
| Mean | 0.9305 | 0.9949 |
| P90 | 0.9211 | **0.9954** |
| P95 | 0.9181 | 0.9911 |
| Top-five mean | **0.9434** | 0.9895 |

The top-five mean provides the highest Test1 F1-score, while P90 provides the highest Test1 AUC.

No single aggregation rule dominates all evaluation criteria.

These results support selecting the aggregation rule and corresponding decision threshold using Test1 rather than assuming that one rule is universally optimal.

---

## Final Test2 Results

The reported values correspond to the final experimental comparison in the published IEEE paper.

### Uncertainty Detection

| Model | Precision | Recall | Accuracy | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| Original baseline | 0.9568 | 0.9337 | 0.9668 | 0.9451 | N/A |
| TranAD | 0.8070 ± 0.0000 | 0.5542 ± 0.0000 | 0.8229 ± 0.0000 | 0.6571 ± 0.0000 | 0.9311 ± 0.0000 |
| Anomaly Transformer | 0.9551 ± 0.0329 | 0.7590 ± 0.0515 | 0.9151 ± 0.0178 | 0.8451 ± 0.0355 | 0.9849 ± 0.0076 |
| **UA-LSTM-AE** | 0.9502 ± 0.0225 | **0.9880 ± 0.0000** | **0.9803 ± 0.0075** | **0.9686 ± 0.0116** | **0.9961 ± 0.0002** |

UA-LSTM-AE achieves the highest F1-score, recall, accuracy, and AUC among the evaluated uncertainty-detection models.

Its precision remains slightly below the original baseline and Anomaly Transformer.

### Unsafe-State Detection

| Model | Precision | Recall | Accuracy | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| Original baseline | 0.7407 | 0.8696 | 0.8893 | 0.8000 | N/A |
| **MV-UA-MTL-LSTM-AE** | 0.8733 ± 0.0634 | 0.9444 ± 0.0293 | 0.9496 ± 0.0149 | 0.9059 ± 0.0227 | 0.9895 ± 0.0035 |
| TimesNet | **0.9623 ± 0.0270** | **0.9493 ± 0.0691** | **0.9772 ± 0.0131** | **0.9543 ± 0.0283** | **0.9964 ± 0.0002** |

MV-UA-MTL-LSTM-AE improves upon the original dataset baseline.

However, TimesNet achieves higher overall unsafe-state classification performance.

UA-SafeNav therefore does not claim universal classification superiority.

Its principal contribution is the complementary dual-branch assessment framework and calibrated flight-log-level predictions.

---

## Performance Improvements

### Uncertainty Detection

Compared with the original dataset baseline:

| Metric | Original Baseline | UA-LSTM-AE | Absolute Change |
|---|---:|---:|---:|
| Precision | 0.9568 | 0.9502 | -0.0066 |
| Recall | 0.9337 | 0.9880 | +0.0543 |
| Accuracy | 0.9668 | 0.9803 | +0.0135 |
| F1-score | 0.9451 | 0.9686 | +0.0235 |

The relative F1-score improvement is approximately **2.49%**.

### Unsafe-State Detection

Compared with the original dataset baseline:

| Metric | Original Baseline | MV-UA-MTL-LSTM-AE | Absolute Change |
|---|---:|---:|---:|
| Precision | 0.7407 | 0.8733 | +0.1326 |
| Recall | 0.8696 | 0.9444 | +0.0748 |
| Accuracy | 0.8893 | 0.9496 | +0.0603 |
| F1-score | 0.8000 | 0.9059 | +0.1059 |

The relative improvements include:

- **F1-score:** 13.24%
- **Accuracy:** 6.78%
- **Precision:** 17.90%
- **Recall:** 8.60%

These comparisons are based on the reported aggregate values.

The original baseline results are single-model reference values, while the proposed results represent three-seed means.

Statistical significance is not established by these percentage comparisons.

Original dataset baseline AUC values were unavailable, so direct AUC improvement over those baselines is not claimed.

---

## Three-Seed Performance

The final experiments use independent random seeds:

```text
42
52
62
```

### UA-LSTM-AE

```text
Precision:  0.9502 ± 0.0225
Recall:     0.9880 ± 0.0000
Accuracy:   0.9803 ± 0.0075
F1-score:   0.9686 ± 0.0116
AUC:        0.9961 ± 0.0002
```

### MV-UA-MTL-LSTM-AE

```text
Precision:  0.8733 ± 0.0634
Recall:     0.9444 ± 0.0293
Accuracy:   0.9496 ± 0.0149
F1-score:   0.9059 ± 0.0227
AUC:        0.9895 ± 0.0035
```

All reported variations are standard deviations across the corresponding three-seed experiments.

The limited number of independent training runs does not establish statistical significance.

---

## Ablation Study

The final unsafe-state ablation resources are located in:

```text
final_revision/ablations/
```

Main implementation files:

```text
mv_ablation_models.py
run_mv_ablation.py
```

The component-level evaluation investigates:

- Bidirectional temporal modelling
- Temporal self-attention
- Auxiliary sequence reconstruction
- Obstacle-distance context

### Final Three-Seed Test2 Ablation Results

| Configuration | F1-score |
|---|---:|
| Full MV-UA-MTL-LSTM-AE | 0.9059 ± 0.0227 |
| Without bidirectionality | 0.9067 ± 0.0484 |
| Without attention | 0.8746 ± 0.0435 |
| Without reconstruction | 0.9326 ± 0.0277 |
| Without obstacle distance | 0.4566 ± 0.0209 |

Removing obstacle-distance information produces the largest observed performance degradation.

Removing temporal attention also decreases the mean F1-score.

Removing bidirectionality produces comparable mean performance, while removing the reconstruction objective increases the measured classification F1-score.

The reconstruction pathway should therefore be interpreted as an auxiliary multi-task objective, rather than as a component that necessarily improves classification accuracy.

These findings do not establish that every architectural component independently improves all evaluation metrics.

---

## ROC and Precision–Recall Analysis

The final evaluation examines:

- Receiver operating characteristic curves
- Precision–recall curves
- Area under the ROC curve
- Confusion matrices
- Three-seed performance variation

The final mean AUC values are:

| Branch | Mean AUC |
|---|---:|
| UA-LSTM-AE | 0.9961 ± 0.0002 |
| MV-UA-MTL-LSTM-AE | 0.9895 ± 0.0035 |

The uncertainty branch demonstrates strong discrimination across the evaluated runs.

The unsafe-state branch also achieves high AUC, with greater variation across training seeds.

---

## Verified Result Files

The numerical evidence used for the final manuscript revision is provided in:

```text
results/summary/
```

Available summary files include:

```text
three_seed_metrics.csv
three_seed_mean_std_summary.csv
three_seed_calibration_details.csv

Reviewer2_Final_Performance_Evidence.csv
Reviewer2_Final_Ablation_Evidence.csv
Reviewer2_Final_Aggregation_Evidence.csv
```

These files support inspection of the reported performance, calibration, aggregation, and ablation results.

### Inspect Available Result Files

```bash
find results/summary -type f | sort
```

To inspect a CSV result file:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

path = Path("results/summary/three_seed_mean_std_summary.csv")

assert path.is_file(), f"Missing result file: {path}"

df = pd.read_csv(path)

print("Rows:", len(df))
print(df.to_string(index=False))
PY
```

This command reads the retained numerical evidence without retraining any model.

---

## Result Figures

The archived ablation and aggregation figures are provided in:

```text
figures/results/
```

Available figure files:

```text
fig3_reviewer2_results.png
fig3_reviewer2_results.pdf
```

### Ablation and Aggregation Analysis

![UA-SafeNav Ablation and Aggregation Results](figures/results/fig3_reviewer2_results.png)

The figure illustrates the unsafe-state ablation performance and Test1 aggregation comparison.

### Regenerate the Archived Analysis Figure

Activate the TensorFlow environment, which includes the required NumPy and Matplotlib versions:

```bash
conda activate uasafenav_tf
```

From the repository root, execute:

```bash
python scripts/make_fig3_results.py
```

The current script generates:

```text
reviewer2_revision/outputs/fig3_reviewer2_results.png
reviewer2_revision/outputs/fig3_reviewer2_results.pdf
```

Verify the generated outputs:

```bash
ls -lh reviewer2_revision/outputs/fig3_reviewer2_results.*
```

The generated figure is based on numerical values embedded in the plotting script.

Regenerating this figure does not rerun the original experiments.

The archived figures remain under:

```text
figures/results/
```

---

## Helper Scripts

### Final Evidence Consolidation

```text
scripts/build_final_reviewer2_evidence.py
```

Consolidates performance, ablation, and aggregation results into manuscript-related numerical evidence.

### Figure Generation

```text
scripts/make_fig3_results.py
```

Generates the archived ablation and aggregation analysis figure.

### TimesNet Re-Evaluation

```text
scripts/recheck_timesnet_unsafe.py
```

Supports re-evaluation of TimesNet outputs against the intended unsafe-state evaluation target.

Some helper scripts depend on original experimental outputs and local directory assumptions that are not included in the public repository.

Inspect their input and output paths before execution.

---

## Evaluation Metrics

UA-SafeNav reports the following metrics at complete flight-log level:

- Precision
- Recall
- Accuracy
- F1-score
- Area under the ROC curve
- True positives
- True negatives
- False positives
- False negatives

The evaluation also considers:

- ROC curves
- Precision–recall curves
- Aggregation sensitivity
- Component-level ablation
- Three-seed stability

The uncertainty and unsafe-state branches are evaluated separately.

---

## Reproducibility Resources

The repository provides:

- Legacy development-stage resources
- Final-revision model reference implementations
- Dataset preparation utilities
- Training and evaluation references
- Calibration utilities
- Stronger temporal baseline adapters
- Component-level ablation code
- Three-seed performance summaries
- Aggregation analysis
- Experimental evidence CSV files
- Archived result figures
- TensorFlow dependency specification
- PyTorch dependency specification

The repository does not redistribute:

- Original raw datasets
- Trained model checkpoints
- Large intermediate prediction files
- Complete third-party baseline repositories
- All original diagnostic outputs

Strict numerical reproduction requires preparing the missing external resources and resolving experiment-specific paths and dependencies.

---

## Limitations

The current research has several limitations:

- Evaluation is based on one offline UAV flight-log dataset.
- Uncertainty and unsafe-state predictions are calibrated statistical assessments rather than guaranteed safety decisions.
- TimesNet achieves higher overall unsafe-state classification performance.
- The original dataset baselines do not provide directly comparable AUC values.
- Some architectural ablations achieve comparable or improved classification performance.
- The reconstruction objective does not necessarily improve unsafe-state F1-score.
- Statistical significance is not established from three independent training seeds.
- Runtime deployment and onboard computational efficiency have not been established.
- The evaluation does not demonstrate causal relationships between uncertainty and unsafe behaviour.
- The framework does not directly generate UAV navigation or control commands.
- Broader dataset generalisation requires further evaluation.
- Complete end-to-end reproduction requires external datasets, compatible dependencies, and original experiment resources.

The reported results should be interpreted within the controlled experimental protocol described in the published paper.

---

## Future Work

Potential research directions include:

- Evaluation on additional UAV flight-log datasets
- Cross-environment generalisation
- Runtime feasibility assessment
- Improved uncertainty calibration
- Additional temporal modelling approaches
- Broader multi-seed evaluation
- Improved obstacle-context representations
- Integration with civilian UAV safety decision-support systems

---

## Paper

**UA-SafeNav: Dual-Branch Uncertainty and Unsafe-State Detection for Safe UAV Navigation in Urban Environments**

### Authors

- Yeasin Arafat (First Author)
- Chaimae Lahlali (Corresponding Author)
- Masud Jabir
- Siddhartha Kumar Das
- Kavya Kabi Tamrakar

### Affiliation

School of Computer Science and Engineering,  
University of Electronic Science and Technology of China (UESTC),  
Chengdu, Sichuan, China.

### Publication Information

| Item | Details |
|---|---|
| Publisher | IEEE |
| Publication type | Peer-reviewed conference paper |
| Publication status | Published |
| Publication year | 2026 |
| Conference | 2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP) |
| First author | Yeasin Arafat |
| Corresponding author | Chaimae Lahlali |
| IEEE document ID | 11769209 |
| DOI | 10.1109/ICCWAMTIP72078.2026.11769209 |

**Published Paper:**  
https://ieeexplore.ieee.org/document/11769209

**DOI:**  
https://doi.org/10.1109/ICCWAMTIP72078.2026.11769209

The published work introduces a calibrated dual-branch flight-log assessment framework that combines reconstruction-based uncertainty detection with multivariable, obstacle-aware unsafe-state classification.

---

## Research Keywords

- Artificial Intelligence (AI)
- Deep Learning
- UAV Navigation Safety
- UAV Flight-Log Analysis
- Uncertainty Detection
- Unsafe-State Detection
- Temporal Anomaly Detection
- Time-Series Classification
- LSTM Autoencoders
- Bidirectional LSTM
- Multi-Head Self-Attention
- Multi-Task Learning
- Obstacle-Context Fusion
- Decision Threshold Calibration
- Flight-Log Safety Assessment

---

## Citation

If you find this work useful in your research, please cite our published IEEE paper:

```bibtex
@inproceedings{ua_safenav2026,
  title     = {{UA-SafeNav}: Dual-Branch Uncertainty and Unsafe-State Detection for Safe {UAV} Navigation in Urban Environments},
  author    = {Arafat, Yeasin and Lahlali, Chaimae and Jabir, Masud and Das, Siddhartha Kumar and Tamrakar, Kavya Kabi},
  booktitle = {2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP)},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICCWAMTIP72078.2026.11769209},
  url       = {https://ieeexplore.ieee.org/document/11769209}
}
```

---

## Acknowledgements

We acknowledge the authors of the original UAV flight-log dataset and replication package used in this research.

We also acknowledge the original developers of TranAD, Anomaly Transformer, and TimesNet.

The corresponding publications and upstream resources should be cited when using their datasets or implementations.

---

## License

The original UA-SafeNav software implementation is released under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

External datasets, third-party implementations, pretrained model resources, and the published IEEE paper remain subject to their respective copyright and licensing conditions.

---

## Contact

For questions, reproducibility issues, or bug reports, please open an issue in this GitHub repository.

### First Author and Repository Maintainer

**Name:** Yeasin Arafat

**Affiliation:** School of Computer Science and Engineering, University of Electronic Science and Technology of China (UESTC).

**Academic Email:** yeasinarafat@std.uestc.edu.cn

**Personal Email:** rafrio99@gmail.com

**GitHub:** https://github.com/rafrio99

### Corresponding Author

**Name:** Chaimae Lahlali

**Academic Email:** lahlalichaimae@std.uestc.edu.cn

### Project Links

**Repository:** https://github.com/rafrio99/UA-SafeNav

**Published Paper:** https://ieeexplore.ieee.org/document/11769209

**DOI:** https://doi.org/10.1109/ICCWAMTIP72078.2026.11769209
