# Revision results (December 2026)

Supplementary data for the revised article “Multi-criteria selection and optimization of neural networks for speech emotion recognition”. In the revision, the feature set and the configurations are selected by **validation** accuracy; the test subsets are used only to report the accuracy of the selected configurations.

## Splits and seeds

* Sentence groups (language × sentence number) are split into test (10 %), validation (10 %) and training (80 %) subsets.
* Repetition *r* = 0…4 uses seed *r* for both the split and the weight initialization.
* The split for class separability (Henze–Penrose divergence) and the random choice of the 300 calibration recordings for full integer quantization use seed 42.

## `feature-selection/`

* `networks_val.csv` — validation and test accuracy of the auxiliary CNN for each candidate feature subset and repetition (notebook `notebooks/sec-mkr-1-val.ipynb`).
* `selection_val.json` — subset selected by validation accuracy and its share of the accuracy-weight interval (RMS + MFCC + spectral contrast, 68.6 %).

## `validation/`

* `quantized_val.csv` — validation accuracy of each of the 105 configurations in each repetition; `check_accuracy` is the test accuracy recomputed for repetition 0 to verify that the re-converted models are identical to the original ones.
* `quantized_val_summary.csv` — mean and standard deviation of validation and test accuracy per configuration (test accuracy from the original quantization run).

**Note on MHA int8.** With TensorFlow 2.21 the full-integer conversion of the MHA networks differs from the original conversion (repetition-0 check: up to 68 p.p. difference for these 7 configurations), while the other 98 configurations are reproduced exactly. For these 7 configurations the published test accuracy is used in the validation-based selection; each of them is dominated by 18–88 configurations (no slower, no larger) by 2.5–10 p.p., so the selection does not depend on their accuracy.

## `selection/`

Same procedure as in the original selection notebook: Pareto set by accuracy, inference time and file size; min–max normalization over the Pareto set; exact areas of the parts of the expert weight region. Inference times and file sizes are from the original measurement.

* `fronts_val.csv` — Pareto sets by validation accuracy with normalized criteria and optimality shares.
* `winners_val.csv` — selected configuration for each processor.
* `sensitivity_val.csv` — winners and shares when the weight region is enlarged ×1.5 or narrowed ×0.5, for a normal distribution around the mean expert weights, for the mean weights, for each expert’s weights and when each expert is left out.
* `winners_per_repeat_val.csv` — winners when the validation accuracy of a single repetition is used.
* `paired_diff_1p4pp.csv` — per-repetition test-accuracy differences between CNN 80 000 (dynamic-range) and CNN 40 000 (f32): mean 1.43 p.p., 95 % CI 0.31–2.55 p.p., p = 0.024 (paired t-test with the Nadeau–Bengio correction).

## `timing-2026-12/`

Repeated measurement with the updated `bench.py`: one thread, 3 series × 400 calls after 30 warm-ups, with quartiles and 5th/95th percentiles.

* Intel Xeon @ 2.20 GHz in Kaggle (CPUID family 6, model 79 — Broadwell), Intel Core i5-1135G7 (local), Arm Neoverse N2 in GitHub Actions (3 runs).
* `other-x86/` — GitHub Actions x86 runners no longer provide AMD EPYC 7763: four attempts ran on Intel Xeon 6975P-C (×2), Intel Xeon Platinum 8573C and AMD EPYC 9V74, all with AVX-512 VNNI. Included for reference; dynamic-range quantization speeds up CNN 40 000 by 2.7–3.3 times on them.

## `notebooks/`

* `sec-mkr-1-val.ipynb` — second stage of feature selection by validation accuracy (deterministic TensorFlow ops); uses the outputs of `sec-mkr-1`.
* `model_validation_cells.py` — validation accuracy of the saved models in all quantization variants; requires the outputs of `sec-mkr-1`, `sec-mkr-2` and `sec-mkr-3`.
