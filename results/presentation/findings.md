# What noise changes about early exiting

All primary results use **82 linear intermediate heads, head-training epoch 100**, on the frozen CIFAR ResNet-56. The CIFAR-10 snapshot starts with `7e08d84a59` and the CIFAR-100 snapshot with `d6476d1e50`. Each point uses the same 10,000 official test image IDs within its dataset. Compute saved includes routing overhead. The source CSV records full hashes, files, counts and operating points. [Measurements](data/four_noise_results.csv)

## Keeping accuracy depends on the noise

The table holds two operating points fixed across all four noises to illustrate how the conclusion changes. Values are **accuracy / compute saved**, in percent, at severity 5. Full depth always has zero savings. These are descriptive comparisons from the sweep; deployment settings would be chosen on clean validation.

| Dataset | Noise | Full-depth accuracy | Confidence 0.99 | k-NN 0.20 |
|---|---|---:|---:|---:|
| CIFAR-10 | Gaussian | 26.97 | 27.21 / 0.88 | 27.08 / 99.08 |
| CIFAR-10 | Salt and pepper | 19.87 | 20.33 / 2.56 | 26.72 / 99.04 |
| CIFAR-10 | Poisson | 32.51 | 32.91 / 1.21 | 26.96 / 99.08 |
| CIFAR-10 | Speckle | 37.12 | 37.62 / 1.79 | 27.05 / 99.07 |
| CIFAR-100 | Gaussian | 6.64 | 6.86 / 0.86 | 8.87 / 94.21 |
| CIFAR-100 | Salt and pepper | 5.09 | 5.21 / 0.36 | 8.12 / 93.38 |
| CIFAR-100 | Poisson | 8.01 | 8.07 / 0.95 | 8.81 / 94.22 |
| CIFAR-100 | Speckle | 9.49 | 9.67 / 1.03 | 8.67 / 94.22 |

**Noise severity can erase the benefit of extra depth.** With CIFAR-10 Gaussian noise, full-depth accuracy fell from **75.49% to 37.51% to 26.97%** at severities 1, 3 and 5. Confidence 0.99 tracked that decline (75.20%, 37.37%, 27.21%), while its savings shrank from 5.22% to 1.38% to 0.88%. Under severe impulse noise, shallow k-NN preserved more correct predictions than full depth on both datasets. Under severe CIFAR-10 speckle, the same rule gave up **10.07 percentage points** of accuracy. Small differences are descriptive measurements from this test set; no significance test or independent training repeats were used.

**At similar compute, the rule still matters.** For CIFAR-10 Poisson severity 3, E²CM at 0.15 saved **91.45%** and reached **21.41% accuracy**. Patience 3 saved **91.46%** and reached **27.47%**. Conversely, on CIFAR-10 Gaussian severity 5, E²CM at 0.30 reached **28.58%** with **7.83% savings**, exceeding the full-depth 26.97%. A threshold number alone does not align the compute budgets of two rules.

## Early-exit frequency and actual compute savings answer different questions

- **Confidence.** On clean CIFAR-10, moving the cutoff from 0.50 to 0.99 increased accuracy from **63.39% to 94.04%** and cut savings from **51.24% to 11.45%**. Across the 21 conditions, 0.99 still routed **59.44–95.56%** early on CIFAR-10 and **31.21–71.30%** on CIFAR-100. It saved less than 5% on **14/21** and **21/21** conditions respectively. Exiting near the end can save little even when many images exit early.
- **Class means.** CIFAR-10 cutoffs **0.70 and 0.90** produced exactly zero early exits in all 21 conditions. At **0.50**, just **3–23 of 10,000** exited. On clean test at 0.70, accuracy equaled full depth (94.18%) while centroid checks cost an extra **0.35%**. Among 10,000 fallbacks, **9,950 had a correct intermediate class-mean prediction** and 50 had none. On CIFAR-100, 0.20 was near-saturated in **20/21** conditions, with **28–272** early exits across the full set of conditions.
- **Nearest neighbor.** CIFAR-10 used 50 neighbors and 10-dimensional logits; all measured settings saved at least **89.74%**. CIFAR-100 used 200 neighbors and 100-dimensional logits. At 0.99 every one of the 21 conditions had negative savings (**−261.00% to −196.87%**). Clean accuracy was **58.50%** for **−225.22%** savings, or about **3.25 times** the full-depth operation count. Even 0.80 crossed below zero for impulse severities 1 and 2 (**−19.33%** and **−20.92%**). Routing earlier than the final classifier can still cost more after repeated searches. These estimates price exhaustive search; actual runtime depends on the search implementation.
- **Patience.** On clean CIFAR-100, moving from 2 to 6 matching heads cut wrong early exits from **8,943 to 4,181**, increased accuracy from **10.57% to 50.60%**, and reduced savings from **95.14% to 37.14%**. Longer agreement was less helpful under corruption. On CIFAR-10 Gaussian severity 5, patience 2 reached **26.80%** accuracy; patience 6 reached **19.56%**, with wrong early exits increasing from **7,320 to 7,579**. Adjacent classifiers can sustain a wrong prediction.
- **Hybrid.** At cutoff 0.75 on clean CIFAR-100, **3** images exited on first-head confidence, **9,997** on later agreement, and **0** fell back. Accuracy matched patience 2 at **10.57%**. Across the four-noise grid, first-head confidence accounted for **0–3** exits per condition on CIFAR-100 and **13–16** on CIFAR-10. Overlapping hybrid curves follow directly from the agreement branch handling almost every image. [Routing and saturation counts](data/threshold_saturation.csv)

## What the controls and oracle establish

**Density changes what “agreement” means.** On clean CIFAR-100, patience 2 on dense heads 28 and 55 alone achieved **60.20% accuracy / 11.52% savings**. Enabling all 82 linear heads from that very same snapshot gave **10.57% / 95.14%**. The original mixed two-head model achieved **64.22% / 9.16%** using its separately trained linear and MLP heads. The first pair isolates the effect of enabling more head locations. No control is pooled into the ten figures. [Dense and two-site source](../../checkpoints/cifar100/cifar-100-final-82-linear-heads/metrics/epoch_100_exit_strategies_all/clean.json) · [Original mixed source](../../checkpoints/cifar100/cifar-100-final-linear-mlp-heads/metrics/epoch_100_exit_strategies_all/clean.json)

**Knowing where the correct answer first appears is valuable.** On CIFAR-10 Gaussian severity 5, the trained-head oracle was correct on **91.69%** of images, versus **27.21%** for confidence 0.99. Of the **4,056** images that went to full depth, **3,711** had a correct intermediate prediction that did not trigger an exit, and **345** had none. On CIFAR-100 at the same severity, the trained-head oracle reached **39.39%** and the class-mean oracle **34.20%**. They see different candidate predictions. Neither can run without the answer label. An oracle can also consume more compute than a policy that guesses early and often gets the answer wrong.

For the talk, show a matched-compute pair, then show one case where high accuracy merely reflects fallback. Together they explain why accuracy, exit frequency and decision-inclusive savings all belong in the evaluation.
