# EarlyExitProject presentation figures

Ten 16:9 figures describe **epoch 100 of the dense CIFAR ResNet-56**. Use the 2560 × 1440 PNGs for the reserved slides and the matching single-page PDFs for vector display or print. Each figure has four noise panels and eight axes. No averaging across corruptions, epochs or architectures enters these figures.

| Strategy | CIFAR-10 | CIFAR-100 |
|---|---|---|
| Confidence | [PNG](figures/cifar10_confidence.png) · [PDF](figures/cifar10_confidence.pdf) | [PNG](figures/cifar100_confidence.png) · [PDF](figures/cifar100_confidence.pdf) |
| Nearest neighbor | [PNG](figures/cifar10_nearest_neighbor.png) · [PDF](figures/cifar10_nearest_neighbor.pdf) | [PNG](figures/cifar100_nearest_neighbor.png) · [PDF](figures/cifar100_nearest_neighbor.pdf) |
| E²CM | [PNG](figures/cifar10_e2cm.png) · [PDF](figures/cifar10_e2cm.pdf) | [PNG](figures/cifar100_e2cm.png) · [PDF](figures/cifar100_e2cm.pdf) |
| Patience | [PNG](figures/cifar10_patience.png) · [PDF](figures/cifar10_patience.pdf) | [PNG](figures/cifar100_patience.png) · [PDF](figures/cifar100_patience.pdf) |
| Hybrid | [PNG](figures/cifar10_hybrid.png) · [PDF](figures/cifar10_hybrid.pdf) | [PNG](figures/cifar100_hybrid.png) · [PDF](figures/cifar100_hybrid.pdf) |

## Data and scope

Each severity-0 point uses official clean **test** images. That single condition is repeated visually at the start of four panels and counted once in the CSV. Levels 1–5 come from CIFAR-C Gaussian, impulse (salt and pepper), shot (Poisson) and speckle arrays. Each condition contains the same 10,000 ordered test IDs within its dataset. Severity is an ordinal benchmark level; equal severity numbers across different corruptions do not imply equal physical noise magnitude. The separate custom PNG generator has its own parameterization.

| Dataset | Epoch-100 checkpoint SHA-256 | Decision-inclusive full-depth operations per image |
|---|---|---:|
| CIFAR-10 | `7e08d84a59034c7d0e3714ce77e35bbf2cafe9c41a22d6ba860deba57fe6af35` | 252,830,995 |
| CIFAR-100 | `d6476d1e50a291ff245c2b0427f0c10ee16e7e6d4c77c1773c4c1e33f3817e73` | 252,842,695 |

The primary checkpoint has one trained linear classifier after the stem and three in each of 27 blocks, followed by the original final classifier. The backbone and final classifier were frozen during exit-head training. The original mixed model has a linear head at the end of stage 1 and an MLP at the end of stage 2. The separate patience-2 control enables those same sites (dense heads 28 and 55) using the dense snapshot's linear weights. [Model](../../models/resnet56.py) · [Dense trainer](../../models/train_82_exit_heads.py)

**Coverage.** All 21 requested conditions are present at epochs 20, 40, 60, 80 and 100 for both datasets, both trained architectures, and the two-site patience control. The dense CIFAR-10 and both mixed runs also have all 95 corruption/severity combinations plus clean test and validation at the sampled epochs. Dense CIFAR-100 has that broader coverage at epoch 20; epochs 40–100 contain the four target noises, clean test and validation. [Coverage by run, epoch and operating point](data/completeness_report.csv)

## Reading the strategy settings

| Strategy | Verified operating points | Decision |
|---|---|---|
| Confidence | 0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95, 0.99 | Stop at the first head whose maximum softmax probability is **at least** the cutoff. |
| Nearest neighbor | Agreement 0.20, 0.40, 0.60, 0.80, 0.99; k = 50 / 200 for CIFAR-10 / 100 | Find training-partition neighbors by Euclidean distance on normalized head logits. Stop if the fraction of neighbor **predictions** matching the query prediction **exceeds** the cutoff. |
| E²CM | CIFAR-10: 0.12, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90. CIFAR-100: 0.012, 0.015, 0.020, 0.03, 0.05, 0.10, 0.20 | Each exit has one training-feature centroid per class. Divide each Euclidean distance by the mean distance of all training features at that site to that centroid. Apply softmax to the negatives and stop when the maximum **exceeds** the cutoff. |
| Patience | 2, 3, 4, 5, 6 | Stop after this many consecutive matching intermediate predictions. A class change resets the streak. The mixed and two-site controls support patience 2. |
| Hybrid | Same eight confidence cutoffs | Check confidence only at the first head. Otherwise stop at the first consecutive matching pair, including heads 1–2. The final classifier handles any remaining images. |

The dense evaluator explicitly adds confidence 0.75 and expands the patience grid beyond the base config. The plotting script checks the saved manifests against the evaluator's effective settings. All operating points are shown. No threshold or epoch was selected by optimizing corrupted-test accuracy. Any future deployment choice should be made on held-out clean validation before assessing its test performance. [Config](../../config/config.txt) · [Evaluator](../../evaluations/compare_82_exit_strategies.py) · [Stopping rules](../../utils/early_exit_strategies.py) · [Reference scores](../../utils/exit_references.py)

## Savings and oracle

**Estimated compute saved (%) = 100 × (1 − mean policy operations / full-depth operations).** Saved accuracy, routing rates and savings are fractions before conversion. The denominator runs the ordinary backbone and final classifier. The numerator includes each visited predictor and decision. The convention counts two scalar operations per convolution or linear MAC and includes pooling, activations and strategy-specific arithmetic. For k-NN it charges exhaustive comparisons against training references and estimated top-k selection. This is a model of conditional inference; the evaluator actually collects predictions in a shared full forward pass. Reference fitting, memory movement, wall-clock time and energy are outside the estimate. Historical fvcore path-only curves in the original report use a different convention. [Compute model](../../utils/exit_compute.py)

The dashed baseline gives full-depth accuracy on the accuracy axes and zero savings on the cost axes. The starred line uses the earliest correct prediction, including the final prediction; if every candidate is wrong, the cost calculation charges final fallback. On E²CM figures its intermediate candidates are class-mean predictions. All other figures use trained-head predictions. Its savings use the strategy's own operation schedule, so its cost can differ across strategies even when its accuracy is identical. Its accuracy is an analytical ceiling for the available predictions. Its savings need not exceed the savings of an inaccurate policy. [Oracle and outcome definitions](../../utils/early_exit_metrics.py)

## Files and reproducibility

- [Four-noise measurements](data/four_noise_results.csv) has **1,386 rows**: two datasets × 21 conditions × 33 settings. Each dataset contributes 168 confidence, 105 k-NN, 147 E²CM, 105 patience and 168 hybrid rows. Oracle measurements are companion columns in the applicable policy row. Blanks denote inapplicable settings or unavailable conditional accuracies (for example, an empty hybrid outcome group).
- [Saturation table](data/threshold_saturation.csv) separates zero exits, nonzero early-exit rates up to and including 1%, and rates above 1%. It separately flags positive savings and savings of at least 5%. The 1% and 5% cutoffs are descriptive conventions. Accuracy delta is in percentage points. Fallback counts are split by whether any intermediate candidate actually predicted the true label.
- [Coverage inventory](data/completeness_report.csv) keeps mixed, dense and control architectures separate. A complete condition has an individual JSON and its prediction NPZ. Missing conditions are listed by name. Existing CSV summary rows are checked for agreement; a missing summary CSV by itself never makes a condition incomplete.
- [Findings](findings.md) gives examples from the measured tradeoffs and explains comparisons you can defend in the presentation.

From the repository root in the `early-exit` environment, this command regenerates all ten figures and the three CSVs from existing records. It additionally verifies CIFAR pixel-and-label identities against your local official downloads. It does no model training or inference.

```bash
python -m evaluations.report_presentation --verify-images
```

Without `--verify-images`, the exporter uses saved identities, ordered labels, final predictions, checksums and checkpoint files. It verifies the chosen epoch's condition NPZ checksums and recalculates accuracy, cost, oracle outcomes and fallback partitions from per-image decisions. Use `--metrics-dir <directory>` once per ambiguous run/epoch if you have multiple compatible version-suffixed folders.

For an earlier snapshot this command produces supplementary figures and CSVs under `supplements/epoch_040/`. The ten primary figures continue to identify epoch 100.

```bash
python -m evaluations.report_presentation --epoch 40
```

For code review, follow one CSV row from `source_file` and `source_npz` to its selected exit for each image, histogram of exit locations, and cumulative operation costs in its sibling manifest. The reporting code was prepared with AI assistance. The plotted points come from the recorded evaluation and explicit Python calculations. [Extraction](../../evaluations/presentation_records.py) · [Figure generation](../../evaluations/report_presentation.py)
