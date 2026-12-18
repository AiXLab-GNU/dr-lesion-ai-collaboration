# Image AI and lesion-based model collaboration for diabetic retinopathy grading

Code and summary results for the manuscript

> Kim JH, Han YS, Choi H, Lee S, Jang KJ, Lee I. Comparison and collaboration of an image AI and a lesion-based model
> for diabetic retinopathy grading. *Translational Vision Science & Technology* (under review).

An image AI and a lesion-based model (grades from the counts and areas of six lesion types) made errors on different
images. Averaging their grade probabilities nearly halved the AI's errors on FGADR (QWK 0.826 → 0.907), and
re-reading only the images on which the two calls disagreed found most AI errors. This repository holds the analysis
code, the locked configurations and the summary results behind every table and figure.

## Check the reported numbers (no data needed)

```bash
# Python 3.8 or later; standard library only
python projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/code/verify_dr_collab_reported_numbers.py
```

The script reads the released summary files and recomputes 40 key values in the Abstract, Tables 3–4, Figures 3, 5 and 6
and Supplementary Table S6 (for example QWK 0.907, stacking accuracy 87.0%, 78 → 43 AI errors, and the external review
signals). It prints PASS/FAIL for each and exits with 0 when all match.

## What is included

| Path | Content |
| --- | --- |
| `projects/P003_ophthalmic_foundation_model_validation/experiments/E122_quantification_rule_error_audit/src/` | All analysis scripts (models, combination, review, external test, local refitting, simulations) |
| `.../E122_quantification_rule_error_audit/configs/` | Configurations locked before the confirmatory runs |
| `.../E122_quantification_rule_error_audit/artifacts/runs/` | Summary results (CSV, JSON, TXT); no images or per-image values |
| `projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/experiments/E049_*/src/`, `E061_*/src/`, `E068_*/src/` | Image AI (EfficientNetV2-S grader) and lesion-measurement modules imported by the analysis scripts |
| `projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/code/` | Number verification and figure scripts |

The folder layout of the original research repository is kept so that the scripts run without changes. Run every
command from the repository root.

## Map from the manuscript to the code

| Manuscript item | Script (`E122_quantification_rule_error_audit/src/`) | Result folder (`artifacts/runs/`) |
| --- | --- | --- |
| FGADR-tuned image AI | `finetune_fgadr_image_ai.py` | `fgadr_image_ai_finetune_v09` |
| Lesion-based DR model | `train_fgadr_grade_from_lesion_features.py` | `fgadr_grade_from_lesion_features_v09` |
| Automated lesion segmenter | `train_fgadr_lesion_measurer.py` | `fgadr_lesion_measurer_v08` |
| Combination and stacking (Table 3) | `combine_fgadr_ai_and_lesion_features.py`, `summarize_fgadr_grading_methods.py` | `fgadr_ai_lesion_combination_v09` |
| Error overlap and confidence (Figure 3) | `analyze_fgadr_combination_confidence_mechanism.py`, `analyze_fgadr_ai_lesion_agreement.py` | `fgadr_combination_confidence_mechanism_v09`, `fgadr_ai_lesion_agreement_v09` |
| External test, prespecified (MAPLES-DR, DDR) | `run_external_lesion_ai_replication.py` | `external_lesion_ai_replication_v11` |
| Local refitting (Figure 6B) | `posthoc_external_within_cohort_lesion_model.py` | `external_lesion_ai_replication_v11` |
| Review vs AI uncertainty (Table 4, Figure 5) | `posthoc_uncertainty_review_comparison.py` | `uncertainty_review_comparison_v14` |
| Accuracy of lesion values (Supplementary Table S7) | `analyze_fgadr_measurement_accuracy_threshold.py` | `fgadr_measurement_accuracy_threshold_v10` |
| Level of lesion information (Supplementary Table S7) | `analyze_fgadr_lesion_checklist_granularity.py` | `fgadr_lesion_checklist_granularity_v12` |
| Amount of training data | `analyze_fgadr_data_efficiency.py`, `finetune_fgadr_image_ai.py` | `fgadr_data_efficiency_v13` |
| Training-free lesion rule (Supplementary Table S6) | `audit_fgadr_ground_truth_reasons.py`, `analyze_brset_rule_error_audit.py` | `fgadr_ground_truth_reason_v07`, `brset_rule_error_audit_v08_fgadr_measurer` |

## Data

No images or per-image values are redistributed. Obtain each dataset from its provider under its own terms and place
it under `resources/datasets/public_dr/`:

| Dataset | Use | Folder | Source |
| --- | --- | --- | --- |
| FGADR (Seg-set, 1842 images) | Development | `fgadr/seg_set/` | On request from the authors of Zhou et al., *IEEE Trans Med Imaging* 2021 |
| MAPLES-DR | External (lesion annotations) | `maples_dr/extracted/` | Lepetit-Aimon et al., *Sci Data* 2024 |
| Messidor-2 and adjudicated grades | External (images and grades for MAPLES-DR) | `messidor2/extracted/`, `messidor2/google_adjudicated_grades/` | ADCIS; Krause et al., *Ophthalmology* 2018 |
| DDR | External | `ddr/extracted/DDR-dataset/` | Li et al., *Inf Sci* 2019 (GitHub) |
| BRSET | Training-free lesion rule | `brset/` | PhysioNet (credentialed access) |

Intermediate per-image files are written to `work/` (for example `work/e122_fgadr/`); keep that folder private, as the
data-use terms of the datasets require.

Model weights are not included. The public-data image AI was initialized from an EfficientNetV2-S grader pretrained on
APTOS 2019 and EyePACS (Kaggle competition data, expected under `resources/datasets/kaggle_dr/` when retraining it);
weights are available from the corresponding authors on reasonable request.

## Environment

Python 3.12, PyTorch 2.13 with CUDA 13.0 (an NVIDIA A100 80GB was used), scikit-learn 1.9; see `requirements.txt`.
Training and inference require a GPU. The analysis plan, seeds, folds and bootstrap settings are described in
Supplementary Material S1 and S3 of the manuscript.

## Licence and citation

Code: MIT License (`LICENSE`). Summary results under `artifacts/runs/`: CC BY 4.0. Please cite the manuscript
(`CITATION.cff`).

Contact: Jin Hyun Kim (jin.kim@gnu.ac.kr) and Yong Seop Han (medcabin@naver.com), co-corresponding authors.
