# UA-SafeNav

## Dual-Branch Uncertainty and Unsafe-State Detection for Safe UAV Navigation in Urban Environments

This repository contains the implementation and reproducibility resources for:

**UA-SafeNav: Dual-Branch Uncertainty and Unsafe-State Detection for Safe UAV Navigation in Urban Environments**

UA-SafeNav is a dual-branch temporal UAV flight-log assessment framework that separately performs:

- **Uncertainty detection** using **UA-LSTM-AE**
- **Unsafe-state detection** using **MV-UA-MTL-LSTM-AE**

The framework performs temporal windowing, branch-specific prediction, flight-log-level aggregation, Test1-based calibration, and fixed Test2 evaluation.

---

## Overview

UA-SafeNav separates uncertainty assessment from unsafe-state assessment because abnormal or uncertain flight behaviour does not necessarily correspond to an immediate unsafe condition.

### Branch A: UA-LSTM-AE

The uncertainty branch:

- uses the temporal `r_zero` sequence
- applies an LSTM encoder-decoder
- derives reconstruction-based uncertainty scores
- aggregates window-level scores at flight-log level
- calibrates the aggregation rule and decision threshold on Test1
- applies the fixed calibrated procedure to Test2

### Branch B: MV-UA-MTL-LSTM-AE

The unsafe-state branch uses:

- `x_zero`
- `y_zero`
- `z_zero`
- `r_zero`
- obstacle-distance information

The final architecture includes:

- bidirectional LSTM temporal modelling
- four-head temporal self-attention
- residual connection
- layer normalisation
- latent LSTM representation
- obstacle-context fusion
- reconstruction objective
- unsafe-state classification head

The two branches retain separate final log-level assessment outputs.

---

## Evaluation Protocol

The temporal window length used in the experiments is:

```text
L = 25
```

The data are organised into:

- **Train** — model learning
- **Test1** — aggregation-rule selection and threshold calibration
- **Test2** — final evaluation using the Test1-selected procedure

All windows originating from the same flight log remain within the same split.

For the unsafe-state branch, model training uses the available window-level risky supervision, whereas Test1 calibration and Test2 reporting use the authoritative log-level unsafe-state target.

The final experiments use three random seeds:

```text
42
52
62
```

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
└── .gitignore
```

---

## Development Stages

### `legacy_first_draft/`

This directory contains the original implementation developed during the first experimental stage of UA-SafeNav.

It includes:

- dataset-generation utilities
- original UA-LSTM-AE implementation
- original MV-UA-MTL-LSTM-AE implementation
- training scripts
- calibration scripts
- evaluation scripts
- original result-generation utilities
- supporting development-stage code

This directory is retained for development-history transparency.

### `final_revision/`

This directory contains the corrected and revised implementation corresponding to the final manuscript experiments.

For reproducing the final reported results, use:

```text
final_revision/
```

The main proposed-model implementation is located in:

```text
final_revision/proposed_model_reference/
```

---

## Main Final-Revision Files

Important model files include:

```text
final_revision/proposed_model_reference/ua_lstm_ae.py
final_revision/proposed_model_reference/ua_mtl_lstm_ae.py
final_revision/proposed_model_reference/mv_ua_mtl_lstm_ae.py
```

Important training and evaluation files include:

```text
train_ua_lstm_ae.py
train_ua_lstm_ae_logsplit.py
train_mv_ua_mtl_lstm_ae.py

evaluate_ua_lstm_ae.py
evaluate_ua_lstm_ae_logsplit.py
evaluate_ua_mtl_lstm_ae.py
evaluate_mv_ua_mtl_lstm_ae.py

calibrate_ua_lstm_ae.py
calibrate_ua_lstm_ae_unsafe.py

evaluate_final_seed_runs.py
build_final_comparison.py
build_selected_final_results.py
finalise_experiment_outputs.py
```

---

## Stronger Temporal Baselines

The final revision evaluates stronger temporal baselines in addition to the original dataset baselines.

### Uncertainty Detection

- **TranAD**
- **Anomaly Transformer**

### Unsafe-State Detection

- **TimesNet**

UA-SafeNav-specific adapters are included under:

```text
final_revision/baselines/
```

The adapter files are:

```text
final_revision/baselines/tranad/run_tranad_uasafenav.py
final_revision/baselines/anomaly_transformer/run_anomaly_transformer_uasafenav.py
final_revision/baselines/timesnet/run_timesnet_uasafenav.py
```

The complete official third-party repositories are not redistributed in this repository.

Users should obtain the official implementations from their respective upstream repositories and follow the corresponding original licences and attribution requirements.

---

## Ablation Study

The final unsafe-state ablation implementation is located in:

```text
final_revision/ablations/
```

Main files:

```text
mv_ablation_models.py
run_mv_ablation.py
```

The evaluated variants are:

- no bidirectionality
- no temporal attention
- no reconstruction objective
- no obstacle-distance context

Final three-seed Test2 F1-scores are:

| Variant | F1-score |
|---|---:|
| Full MV-UA-MTL-LSTM-AE | 0.9059 ± 0.0227 |
| No bidirectionality | 0.9067 ± 0.0484 |
| No attention | 0.8746 ± 0.0435 |
| No reconstruction | 0.9326 ± 0.0277 |
| No obstacle distance | 0.4566 ± 0.0209 |

Removing obstacle-distance information produces the largest degradation, indicating the importance of obstacle context for unsafe-state assessment.

The reconstruction objective should be interpreted as an auxiliary multi-task objective rather than as a component that necessarily improves classification F1-score.

---

## Aggregation Analysis

Candidate log-level aggregation rules include:

- maximum
- mean
- 90th percentile
- 95th percentile
- top-five mean

Test1 results are:

| Aggregation | F1-score | AUC |
|---|---:|---:|
| Maximum | 0.8816 | 0.9796 |
| Mean | 0.9305 | 0.9949 |
| P90 | 0.9211 | 0.9954 |
| P95 | 0.9181 | 0.9911 |
| Top-five mean | 0.9434 | 0.9895 |

Top-five mean provides the highest Test1 F1-score, while P90 provides the highest Test1 AUC.

These results support selecting the aggregation rule and decision threshold on Test1 instead of fixing a single aggregation rule a priori.

---

## Final Test2 Results

### Uncertainty Detection

| Model | Precision | Recall | Accuracy | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| Original baseline | 0.9568 | 0.9337 | 0.9668 | 0.9451 | N/A |
| TranAD | 0.8070 ± 0.0000 | 0.5542 ± 0.0000 | 0.8229 ± 0.0000 | 0.6571 ± 0.0000 | 0.9311 ± 0.0000 |
| Anomaly Transformer | 0.9551 ± 0.0329 | 0.7590 ± 0.0515 | 0.9151 ± 0.0178 | 0.8451 ± 0.0355 | 0.9849 ± 0.0076 |
| **UA-LSTM-AE** | **0.9502 ± 0.0225** | **0.9880 ± 0.0000** | **0.9803 ± 0.0075** | **0.9686 ± 0.0116** | **0.9961 ± 0.0002** |

UA-LSTM-AE achieves the highest F1-score and AUC among the evaluated uncertainty-detection models.

Its precision remains close to the original baseline but is slightly lower than the original baseline and Anomaly Transformer.

---

### Unsafe-State Detection

| Model | Precision | Recall | Accuracy | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| Original baseline | 0.7407 | 0.8696 | 0.8893 | 0.8000 | N/A |
| MV-UA-MTL-LSTM-AE | 0.8733 ± 0.0634 | 0.9444 ± 0.0293 | 0.9496 ± 0.0149 | 0.9059 ± 0.0227 | 0.9895 ± 0.0035 |
| **TimesNet** | **0.9623 ± 0.0270** | **0.9493 ± 0.0691** | **0.9772 ± 0.0131** | **0.9543 ± 0.0283** | **0.9964 ± 0.0002** |

TimesNet achieves higher overall unsafe-state classification performance than MV-UA-MTL-LSTM-AE.

UA-SafeNav therefore does **not** claim universal classifier superiority.

Its contribution lies in:

- complementary dual-branch flight-log assessment
- temporal uncertainty modelling
- obstacle-aware unsafe-state assessment
- Test1-based aggregation and threshold calibration
- separate interpretable log-level outputs

---

## Three-Seed Performance

The final UA-SafeNav branches are evaluated using random seeds:

```text
42
52
62
```

Final mean ± standard deviation results are:

### UA-LSTM-AE

```text
Precision : 0.9502 ± 0.0225
Recall    : 0.9880 ± 0.0000
Accuracy  : 0.9803 ± 0.0075
F1-score  : 0.9686 ± 0.0116
AUC       : 0.9961 ± 0.0002
```

### MV-UA-MTL-LSTM-AE

```text
Precision : 0.8733 ± 0.0634
Recall    : 0.9444 ± 0.0293
Accuracy  : 0.9496 ± 0.0149
F1-score  : 0.9059 ± 0.0227
AUC       : 0.9895 ± 0.0035
```

---

## Verified Result Files

Final evidence files are provided in:

```text
results/summary/
```

Included files:

```text
three_seed_metrics.csv
three_seed_mean_std_summary.csv
three_seed_calibration_details.csv

Reviewer2_Final_Performance_Evidence.csv
Reviewer2_Final_Ablation_Evidence.csv
Reviewer2_Final_Aggregation_Evidence.csv
```

These files contain the verified numerical summaries used for the final manuscript revision.

---

## Result Figures

Final ablation and aggregation result figures are available under:

```text
figures/results/
```

Included files:

```text
fig3_reviewer2_results.png
fig3_reviewer2_results.pdf
```

The figure is generated using:

```text
scripts/make_fig3_results.py
```

---

## Dataset

The original UAV flight-log dataset is **not redistributed** in this repository.

Users should obtain the dataset from its original source and comply with the corresponding licence and usage conditions.

The included preprocessing and dataset-generation utilities demonstrate how the data are transformed into the temporal format required by UA-SafeNav.

---

## Installation

The proposed UA-SafeNav models and the stronger PyTorch baselines were evaluated using separate environments.

### TensorFlow Environment

This environment is used for the proposed UA-SafeNav models.

Install with:

```bash
pip install -r requirements-tensorflow.txt
```

Tested key package versions:

```text
tensorflow==2.13.1
numpy==1.24.3
pandas==2.2.3
scikit-learn==1.5.2
scipy==1.11.4
matplotlib==3.8.4
```

---

### PyTorch Baseline Environment

This environment is used for the stronger temporal baselines.

Install with:

```bash
pip install -r requirements-baselines.txt
```

Tested key package versions:

```text
torch==2.6.0
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.5.2
scipy==1.14.1
```

The TensorFlow and PyTorch environments are intentionally kept separate because their tested dependency versions differ.

The baseline experiments were executed using a CUDA-enabled PyTorch environment.

---

## Reproducing the Final Experiments

A typical reproduction workflow is:

```text
1. Obtain the UAV flight-log dataset.

2. Prepare Train, Test1, and Test2 splits at complete flight-log level.

3. Ensure that windows from the same flight log never appear in
   multiple splits.

4. Generate temporal windows with:
   L = 25

5. Train UA-LSTM-AE.

6. Train MV-UA-MTL-LSTM-AE.

7. Repeat final training/evaluation using seeds:
   42, 52, and 62.

8. Evaluate candidate aggregation rules on Test1.

9. Calibrate the corresponding decision thresholds using Test1.

10. Freeze the selected aggregation-threshold pair.

11. Apply the fixed procedure to Test2.

12. Run the stronger baseline experiments.

13. Run the final ablation experiments.

14. Generate the final evidence summary files.

15. Generate the ablation and aggregation result figure.
```

Test2 should not be used for aggregation-rule or threshold tuning.

Some scripts may require local dataset paths to be adapted before execution.

---

## Helper Scripts

The following helper scripts are provided:

```text
scripts/build_final_reviewer2_evidence.py
scripts/make_fig3_results.py
scripts/recheck_timesnet_unsafe.py
```

### `build_final_reviewer2_evidence.py`

Consolidates the final performance, ablation, and aggregation evidence into reviewer-ready summary files.

### `make_fig3_results.py`

Generates the final ablation and aggregation figure.

### `recheck_timesnet_unsafe.py`

Re-evaluates TimesNet outputs using the authoritative unsafe-state evaluation target.

---

## Important Notes

- This repository contains both the original development-stage implementation and the final revised implementation.
- Use `final_revision/` when reproducing the final manuscript results.
- `legacy_first_draft/` is retained for development-history transparency.
- Old diagnostic outputs are intentionally excluded.
- Raw datasets are not included.
- Model checkpoints are not included.
- Large intermediate prediction files are not included.
- Complete third-party baseline repositories are not redistributed.
- Third-party implementations remain subject to their original licences.
- UA-SafeNav performs offline flight-log assessment and does not directly generate UAV control or navigation commands.
- The reported experiments are based on one offline UAV flight-log dataset.
- Broader dataset validation and runtime deployment remain future work.

---

## License

The original UA-SafeNav code in this repository is released under the **MIT License**.

See:

```text
LICENSE
```

Third-party baseline implementations remain subject to their respective original licences.

---

## Citation

If you use UA-SafeNav in your research, please cite the corresponding manuscript:

```bibtex
@inproceedings{uasafenav2026,
  title  = {UA-SafeNav: Dual-Branch Uncertainty and Unsafe-State Detection for Safe UAV Navigation in Urban Environments},
  author = {Arafat, Yeasin and Lahlali, Chaimae and Mahamud, Md Shakib and Jabir, Masud and Zamir, Muhammad},
  year   = {2026}
}
```

The final bibliographic information will be updated after publication.

---

## Contact

For questions, reproducibility issues, or bug reports, please open an issue in this GitHub repository.

**Yeasin Arafat**

Email: `yeasinarafat@std.uestc.edu.cn`

Personal Email: `rafrio99@gmail.com`

---

## Repository

https://github.com/rafrio99/UA-SafeNav
