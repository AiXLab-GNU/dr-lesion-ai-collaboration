# Image AI and lesion-based model collaboration for diabetic retinopathy grading

Code, locked configurations and summary results for the manuscript

> Kim JH, Han YS, Choi H, Lee S, Jang KJ, Lee I. Comparison and collaboration of an image AI and a lesion-based model
> for diabetic retinopathy grading. *Translational Vision Science & Technology* (under review).

Every number in the manuscript's tables and figures comes from a summary file in this repository, and a script
recomputes the key numbers from those files without any image data.

## Contents

1. [Summary of the study](#1-summary-of-the-study)
2. [Check the reported numbers in one minute](#2-check-the-reported-numbers-in-one-minute)
3. [Repository layout](#3-repository-layout)
4. [Analysis plan: prespecified and post hoc analyses](#4-analysis-plan-prespecified-and-post-hoc-analyses)
5. [From manuscript item to code and result file](#5-from-manuscript-item-to-code-and-result-file)
6. [Reproducing the analyses](#6-reproducing-the-analyses)
7. [Data](#7-data)
8. [What is not included, and why](#8-what-is-not-included-and-why)
9. [Environment](#9-environment)
10. [Licence, citation and contact](#10-licence-citation-and-contact)

## 1. Summary of the study

Diabetic retinopathy (DR) grades are defined by lesions, but an image AI gives only a grade. We built a
**lesion-based DR model** that grades from lesion information alone (counts and areas of six lesion types:
microaneurysms, haemorrhages, hard exudates, cotton-wool spots, IRMA and new vessels), kept it separate from the
**image AI**, and tested two ways for them to work together:

- **Combination**: average the two models' grade probabilities and take the most probable grade. Nothing is trained.
- **Review**: re-read only the images on which the two calls disagree.

Main results (FGADR development test set, 277 images, unless stated otherwise):

| Result | Value |
| --- | --- |
| Stand-alone performance, image AI vs lesion-based model | QWK 0.826 vs 0.807; 78 vs 74 errors, only 27 shared |
| Combination (equal-weight average) | QWK 0.907 (gain +0.081; 95% CI, 0.036–0.132), accuracy 84.5%, AI errors 78 → 43 |
| Combination with weights learned on validation data (stacking) | QWK 0.916, accuracy 87.0% |
| Best previously reported on FGADR (Zhou et al. 2021, separate grading set) | QWK 0.848, accuracy 86.0% |
| Review: disagreeing images | 39% of images held 78% of AI errors |
| External, prespecified (MAPLES-DR, DDR), without retraining | No combination gain (primary verdict); AI accuracy lower on disagreeing images (difference 0.176 and 0.139) |
| External, after local refitting (post hoc) | Re-reading 29%–43% of images found 78%–80% of AI errors; DDR combination gain +0.081 |

Collaboration required accurate lesion values matched to the local site: the lesion-based model had to be refitted
on each site's own annotations.

## 2. Check the reported numbers in one minute

No data, GPU or third-party package is needed (Python 3.8 or later, standard library only). From the repository root:

```bash
python projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/code/verify_dr_collab_reported_numbers.py
```

The script reads the summary files under `artifacts/runs/`, recomputes 40 values reported in the Abstract, Tables 3–4,
Figures 3, 5 and 6 and Supplementary Table S6, and compares them at the precision printed in the manuscript:

```
PASS  Image AI QWK                                 reported 0.826     recomputed 0.8260
PASS  Combination QWK                              reported 0.907     recomputed 0.9070
PASS  Stacking accuracy (%)                        reported 87.0      recomputed 87.0000
PASS  Combination errors                           reported 43        recomputed 43.0000
PASS  MAPLES review signal: accuracy difference    reported 0.176     recomputed 0.1759
PASS  S6: specificity (from counts)                reported 0.805     recomputed 0.8051
...
40/40 checks passed
```

Error counts are recomputed from the per-grade correct counts, and the specificity in Supplementary Table S6 from the
stored confusion counts, so the check does not simply copy a stored number. The exit code is 0 only when all checks
pass.

`release_manifest.json` lists the SHA-256 of every file in this release. To check a copy for changes:

```bash
python -c "import json,hashlib;m=json.load(open('release_manifest.json'));print(all(hashlib.sha256(open(f,'rb').read()).hexdigest()==h for f,h in m.items()))"
```

## 3. Repository layout

The release keeps the folder layout of the original research repository, so that the scripts' relative paths work
without changes. Run every command from the repository root.

```
.
├── README.md, LICENSE, CITATION.cff, requirements.txt, release_manifest.json
└── projects/P003_ophthalmic_foundation_model_validation/
    ├── experiments/E122_quantification_rule_error_audit/     main analysis
    │   ├── src/              analysis scripts (one script per analysis step)
    │   ├── configs/          configurations locked before the confirmatory runs (*_locked.yaml)
    │   └── artifacts/runs/   summary results, one folder per analysis version (CSV, JSON, TXT)
    └── studies/diabetic_retinopathy/
        ├── experiments/
        │   ├── E049_sota_accuracy_first_dr_grading/src/              image AI (EfficientNetV2-S grader: training, inference)
        │   ├── E061_near_sota_dr_grading_clinical_feature_use/src/   lesion quantification helpers
        │   └── E068_grade4_algorithm_assisted_truth_bridge/src/      lesion segmenter (training, calibration, inference)
        └── code/
            ├── verify_dr_collab_reported_numbers.py      number check (Section 2)
            └── render_dr_collab_site_marking_figure.py   Figure 6, drawn from summary values
```

Folders used by the scripts:

| Folder | Content | Shared? |
| --- | --- | --- |
| `resources/datasets/public_dr/` | Datasets you obtain from the providers (Section 7) | No |
| `work/` (for example `work/e122_fgadr/`, `work/e122_external/`) | Intermediate per-image files: predictions, lesion values, splits, model weights | No: keep private, as the data-use terms require |
| `.../E122_quantification_rule_error_audit/artifacts/runs/` | Summary results | Yes (this release) |

`.gitignore` excludes `resources/` and `work/`.

## 4. Analysis plan: prespecified and post hoc analyses

The analysis was carried out as a sequence of amendments to one analysis plan. Script docstrings and result folder
names refer to these numbers; Supplementary Material S1 of the manuscript gives the full history and the verdict on
each prediction. Configurations named `*_locked.yaml` were fixed before the corresponding results were computed.

| Amendment | Analysis | Status | Result folder (`artifacts/runs/`) |
| --- | --- | --- | --- |
| 1–6 | Training-free lesion rule as a review signal in BRSET | Prespecified | `brset_rule_error_audit_v01` to `_v03_measurement_enhanced` |
| 7 | The same rule on FGADR, expert and automated lesion values | Exploratory | `fgadr_ground_truth_reason_v07` |
| 8 | Automated lesion segmenter trained on FGADR | Exploratory | `fgadr_lesion_measurer_v08`, `brset_rule_error_audit_v08_fgadr_measurer` |
| 9 | FGADR-tuned image AI, lesion-based DR model, combination | Exploratory (recorded after computation) | `fgadr_image_ai_finetune_v09`, `fgadr_grade_from_lesion_features_v09`, `fgadr_ai_lesion_combination_v09`, `fgadr_ai_lesion_agreement_v09`; `fgadr_combination_confidence_mechanism_v09` (post hoc) |
| 10 | Accuracy of lesion values and combination gain (simulation) | Prespecified exploratory | `fgadr_measurement_accuracy_threshold_v10` |
| 11 | External test on MAPLES-DR (primary) and DDR (secondary) | **Prespecified confirmatory** | `external_lesion_ai_replication_v11` |
| 11, post hoc | Local refitting of the lesion-based model in each external dataset | Post hoc | `external_lesion_ai_replication_v11/posthoc_within_cohort_lesion_model_v01.csv` |
| 12 | Level of lesion information (presence checklist, count bins, counts, counts + areas) | Post hoc, conditions fixed before computation | `fgadr_lesion_checklist_granularity_v12` |
| 13 | Amount of training data | Conditions fixed before computation | `fgadr_data_efficiency_v13` |
| 14 | Review by disagreement vs review by AI uncertainty | Post hoc | `uncertainty_review_comparison_v14` |

The single primary verdict was the combination gain in MAPLES-DR without retraining (amendment 11). It was not
supported (ΔQWK −0.146), and the manuscript reports it as such.

## 5. From manuscript item to code and result file

Scripts are in `projects/P003_ophthalmic_foundation_model_validation/experiments/E122_quantification_rule_error_audit/src/`
and result folders in `.../artifacts/runs/`, unless a full path is given.

| Manuscript item | Script | Result file |
| --- | --- | --- |
| Table 3: stand-alone models, combination, stacking | `combine_fgadr_ai_and_lesion_features.py` | `fgadr_ai_lesion_combination_v09/fgadr_ai_lesion_combination_results_v01.txt` |
| Table 3: referable and any-DR metrics of every method | `summarize_fgadr_grading_methods.py` | `fgadr_ai_lesion_agreement_v09/fgadr_grading_method_summary_v01.txt` |
| Figure 3: error overlap and confidence | `analyze_fgadr_combination_confidence_mechanism.py` | `fgadr_combination_confidence_mechanism_v09/*.txt` |
| Figure 4, Supplementary Figure S3: calls changed by combination | `analyze_fgadr_ai_lesion_agreement.py` | `fgadr_ai_lesion_agreement_v09/fgadr_ai_lesion_agreement_results_v01.txt` |
| Table 4, Figure 5: review in development and external data | `run_external_lesion_ai_replication.py`, `posthoc_uncertainty_review_comparison.py` | `external_lesion_ai_replication_v11/`, `uncertainty_review_comparison_v14/uncertainty_review_comparison_v01.csv` |
| Supplementary Tables S5c–S5d: disagreement vs AI uncertainty | `posthoc_uncertainty_review_comparison.py` | `uncertainty_review_comparison_v14/` (temperatures in `temperatures_v01.json`) |
| Prespecified external verdicts | `run_external_lesion_ai_replication.py evaluate` | `external_lesion_ai_replication_v11/external_replication_results_v01.csv`, `external_replication_summary_v01.json` |
| Figure 6B: local refitting | `posthoc_external_within_cohort_lesion_model.py` | `external_lesion_ai_replication_v11/posthoc_within_cohort_lesion_model_v01.csv` |
| Figure 6 (drawing) | `projects/.../studies/diabetic_retinopathy/code/render_dr_collab_site_marking_figure.py` | Summary values above |
| Supplementary Table S6: training-free lesion rule | `audit_fgadr_ground_truth_reasons.py`, `analyze_brset_rule_error_audit.py` | `fgadr_ground_truth_reason_v07/summary.json`, `brset_rule_error_audit_v08_fgadr_measurer/` |
| Supplementary Table S7: accuracy of lesion values | `analyze_fgadr_measurement_accuracy_threshold.py` | `fgadr_measurement_accuracy_threshold_v10/` |
| Supplementary Table S7: level of lesion information | `analyze_fgadr_lesion_checklist_granularity.py` | `fgadr_lesion_checklist_granularity_v12/` |
| Supplementary Figure S5: amount of training data | `analyze_fgadr_data_efficiency.py`, `finetune_fgadr_image_ai.py` | `fgadr_data_efficiency_v13/` |
| Automated segmenter, per-lesion Dice | `train_fgadr_lesion_measurer.py` | `fgadr_lesion_measurer_v08/` |

## 6. Reproducing the analyses

Full reproduction needs the datasets (Section 7), the public-data image AI weights (Section 8) and an NVIDIA GPU.
Steps marked GPU were run on one NVIDIA A100 80GB and do not fall back to the CPU; set `CUDA_VISIBLE_DEVICES` first.
Define the analysis folder once:

```bash
E122=projects/P003_ophthalmic_foundation_model_validation/experiments/E122_quantification_rule_error_audit
```

**Step 1. Public-data AI predictions and expert lesion values on FGADR** (amendment 7)

```bash
CUDA_VISIBLE_DEVICES=0 python $E122/src/audit_fgadr_ground_truth_reasons.py infer   # GPU: AI probabilities; lesion values from expert masks
python $E122/src/audit_fgadr_ground_truth_reasons.py analyze                        # Supplementary Table S6, FGADR rows
```

**Step 2. Data split and automated lesion segmenter** (amendment 8)

```bash
python $E122/src/train_fgadr_lesion_measurer.py split    # grade-stratified 70/15/15 split (1290/275/277); near duplicates kept together
for t in microaneurysm hemorrhage hard_exudate soft_exudate irma neovascularization; do
  for s in 20261202 20261203; do
    CUDA_VISIBLE_DEVICES=0 python $E122/src/train_fgadr_lesion_measurer.py train $t $s       # GPU
    CUDA_VISIBLE_DEVICES=0 python $E122/src/train_fgadr_lesion_measurer.py calibrate $t $s   # GPU
  done
done
CUDA_VISIBLE_DEVICES=0 python $E122/src/train_fgadr_lesion_measurer.py measure fgadr       # GPU: lesion values from the segmenter
python $E122/src/train_fgadr_lesion_measurer.py evaluate
```

**Step 3. FGADR-tuned image AI, lesion-based DR model and combination** (amendment 9)

```bash
for s in 20261204 20261205 20261206; do
  CUDA_VISIBLE_DEVICES=0 python $E122/src/finetune_fgadr_image_ai.py $s                    # GPU, three seeds averaged
done
R=$E122/artifacts/runs
python $E122/src/train_fgadr_grade_from_lesion_features.py | tee $R/fgadr_grade_from_lesion_features_v09/fgadr_grade_from_lesion_features_results_v01.txt
python $E122/src/combine_fgadr_ai_and_lesion_features.py   | tee $R/fgadr_ai_lesion_combination_v09/fgadr_ai_lesion_combination_results_v01.txt
python $E122/src/summarize_fgadr_grading_methods.py        | tee $R/fgadr_ai_lesion_agreement_v09/fgadr_grading_method_summary_v01.txt
python $E122/src/analyze_fgadr_ai_lesion_agreement.py      | tee $R/fgadr_ai_lesion_agreement_v09/fgadr_ai_lesion_agreement_results_v01.txt
python $E122/src/analyze_fgadr_combination_confidence_mechanism.py
```

The lesion-based DR model is chosen on the 275 validation images from logistic regression and gradient boosting grids;
the 277 test images are evaluated once.

**Step 4. Accuracy and level of lesion information** (amendments 10 and 12, CPU)

```bash
python $E122/src/analyze_fgadr_measurement_accuracy_threshold.py --jobs 32
python $E122/src/analyze_fgadr_lesion_checklist_granularity.py
```

**Step 5. External test** (amendment 11; configuration `configs/external_lesion_ai_replication_locked.yaml`)

```bash
python $E122/src/run_external_lesion_ai_replication.py manifest                       # MAPLES-DR ∩ Messidor-2 (162 images), DDR (185 images)
CUDA_VISIBLE_DEVICES=0 python $E122/src/run_external_lesion_ai_replication.py infer   # GPU
python $E122/src/run_external_lesion_ai_replication.py features
python $E122/src/run_external_lesion_ai_replication.py evaluate                       # prespecified verdicts
python $E122/src/posthoc_external_within_cohort_lesion_model.py                       # post hoc local refitting
```

**Step 6. Review by disagreement vs AI uncertainty** (amendment 14, CPU)

```bash
python $E122/src/posthoc_uncertainty_review_comparison.py
```

**Step 7. Amount of training data** (amendment 13)

```bash
for n in 25 50 100 200 300 600; do
  for d in $(seq 20261209 20261218); do
    CUDA_VISIBLE_DEVICES=0 python $E122/src/finetune_fgadr_image_ai.py 20261204 $n $d    # GPU, 10 draws per size
  done
done
python $E122/src/analyze_fgadr_data_efficiency.py
```

**Statistics.** Intervals are 95% percentile intervals from 2000 bootstrap samples, resampled by image in FGADR and
DDR, by bilateral group in MAPLES-DR and by patient in BRSET; differences are computed in pairs on the same sample.
Seeds are fixed in the scripts and configurations. GPU steps can differ in the last digit because of GPU
non-determinism; the CPU steps are deterministic given their inputs. The multiple-comparison policy, seeds, folds and
temperature fitting are described in Supplementary Material S3 of the manuscript.

## 7. Data

No images or per-image values are redistributed. Obtain each dataset from its provider under its own terms and place
it under `resources/datasets/public_dr/`:

| Dataset | Role in the study | Expected folder | Source and terms |
| --- | --- | --- | --- |
| FGADR Seg-set (1842 images; pixel-level masks of six lesion types; grades) | Development | `fgadr/seg_set/` | Zhou et al., *IEEE Trans Med Imaging* 2021; on request from its authors; non-commercial research use, no redistribution |
| MAPLES-DR (lesion annotations for Messidor images) | External, primary (lesion values) | `maples_dr/extracted/` | Lepetit-Aimon et al., *Sci Data* 2024 |
| Messidor-2 and adjudicated grades | External, primary (images and grades) | `messidor2/extracted/`, `messidor2/google_adjudicated_grades/` | Decencière et al., *Image Anal Stereol* 2014; Krause et al., *Ophthalmology* 2018 |
| DDR (lesion subset of the grading test split) | External, secondary | `ddr/extracted/DDR-dataset/` | Li et al., *Inf Sci* 2019 |
| BRSET | Training-free lesion rule | `brset/` | PhysioNet, credentialed access |
| APTOS 2019 and EyePACS | Pretraining of the public-data image AI only | `resources/datasets/kaggle_dr/` | Kaggle competition data |

In MAPLES-DR the lesion annotators and the graders were different people. In FGADR the same graders made both, so
FGADR results are an upper bound for collaboration with independent lesion information.

## 8. What is not included, and why

| Not included | Reason | How to obtain |
| --- | --- | --- |
| Images and lesion masks | Provider terms forbid redistribution | From the providers (Section 7) |
| Per-image predictions and lesion values | Derived from data that may not be redistributed | Regenerated by Steps 1–5 |
| Public-data image AI weights | Trained on competition data under separate terms | On reasonable request to the corresponding authors |
| FGADR-tuned image AI and FGADR-trained segmenter weights | Trained on data that may not be redistributed | Retrained by Steps 2–3 |
| MAPLES-DR-trained lesion segmenters used for the BRSET rule and the post-processed rows of Supplementary Table S6 (amendments 1–7) | Belong to a separate study | On reasonable request; the main results of the manuscript do not use them |
| Vessel and optic disc segmentation code used to post-process those lesion values | Third-party code under its own licence | AutoMorph (Zhou et al., *Transl Vis Sci Technol* 2022), expected under `resources/third_party/AutoMorph-sparse/` |

The released summary results contain no image identifiers. The export that produced this repository refuses any file
with a per-image column, a local path or a personal name.

## 9. Environment

| Component | Version used |
| --- | --- |
| Python | 3.12 |
| PyTorch, torchvision | 2.13.0, 0.28.0 (CUDA 13.0) |
| scikit-learn | 1.9.0 |
| NumPy, pandas, SciPy | 2.5.1, 3.0.5, 1.18.0 |
| GPU | NVIDIA A100 80GB, one device per run |

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

CPU steps run on a standard workstation; the lesion-accuracy simulation (Step 4) uses 32 parallel jobs by default
(`--jobs`).

## 10. Licence, citation and contact

- Code: MIT License (`LICENSE`).
- Summary results under `artifacts/runs/`: Creative Commons Attribution 4.0 (CC BY 4.0).
- Please cite the manuscript (`CITATION.cff`); the citation will be updated on publication.

Contact: Jin Hyun Kim (jin.kim@gnu.ac.kr) and Yong Seop Han (medcabin@naver.com), co-corresponding authors.
Questions and problems are welcome as GitHub Issues.
