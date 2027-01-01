# XMorph reproducibility report

## Author report

Sepehr Salem Ghahfarokhi reports reproducing the paper’s results in his own runs. The exact run dates, code revision, dataset manifest, split assignments and metric exports for those runs have not been linked here. The historical experiments below are documented separately.

## Recorded experiments

The project summary dated 2026-03-29 describes the following CE-T1 MRI experiments. The date identifies the summary. The individual execution dates and exact code revision were not recorded in that summary.

| Experiment | Samples and evaluation | Recorded result |
|---|---|---|
| Three-class classification, Fusion A (PCA) | 3,064 tumor samples, stratified five-fold cross-validation | 95.53% accuracy |
| Three-class classification, fine-tuned ResNet50 | Same reported sample count and evaluation design | 97.39% accuracy |
| Binary segmentation, DeepLabV3 v2 | 3,564 samples, intended stratified 60/20/20 split, seed 42 | Dice 0.884 |

The [paper](https://arxiv.org/abs/2602.21178) reports 96.0% classification accuracy and Dice 0.932. The available records do not establish identical model settings or partitions across these experiments. The table describes historical results only. Patient separation remains unconfirmed for these runs.

## Public preview and remaining checks

The source for this preview is the lab's Python scripts. The upstream snapshot is 539d008b76b08781b5614cbfcbf77ac55d43bc9c. Keep Script/ and src/ intact for historical work.

* Three segmentation loaders now match (class, sample_id) and compare loaded membership with the manifest. The original DeepLabV3 v2 log counted 2,403 + 876 + 875 loads for 3,564 entries. These 590 excess assignments are not a count of unique duplicated patients. The original split files and source patient mapping are needed for a retrospective overlap audit.
* The shared split helper uses five stratified group folds, approximately 60/20/20 for segmentation. It rejects incomplete class coverage. This does not detect incorrect patient metadata or copied images stored under unrelated IDs.
* The 36-feature extractor retains the Drive variance-based boundary weights, normalized to mean one. It also accepts masks encoded as 0/1. Group A uses the original radius signal. Group B computes weighted contour descriptors. The nonlinear measures are experimental and not proof of chaotic dynamics.
* The new evaluation is a reduced, fixed-parameter comparison of radiomics and optional frozen embeddings plus PCA. It uses the same masks for all cases, supplied by the dataset. It does not replicate the previous 28-feature selection, tuning, ensemble, fine-tuned CNN, Grad-CAM++, SHAP or LLM stages. No activation map is presented as an explanation of XGBoost.
* For a new performance evaluation, verify the original patient mapping, archive the split manifests privately, rerun training on real data and compare manual-mask and predicted-mask performance separately. For end-to-end tests, the segmentation training set must exclude all evaluation patients. Use nested or cross-fitted masks for training. Report per-center test results, class counts and patient-level uncertainty. Do not use the fixed segmentation split to generate masks for all classifier folds.
* Before distributing code or weights, confirm ownership, licensing, upstream terms and data permissions. Review historical repository assets before including them in an archive.
