# Comparing CIFAR-10 exit strategies at 82 sites

Run these commands from the project root in the `early-exit` environment. Both use
the saved linear heads from epochs 20, 40, 60, 80 and 100 of the final CIFAR-10 run.

## 1. Evaluate clean validation

This scores all five strategies on the same 5,000 held-out images at each epoch,
scores the two-site control, and pairs the results with the saved mixed-head run.

```bash
python -m evaluations.compare_82_exit_strategies \
  --run-dir checkpoints/cifar10/cifar-10-final-82-linear-heads \
  --two-head-run checkpoints/cifar10/cifar-10-final-linear-mlp-heads \
  --epochs 20 40 60 80 100 --conditions validation --workers 8 --device cuda
```

## 2. Evaluate clean and corrupted test images

This adds clean test and all 19 CIFAR-10-C corruptions at severities 1 through 5.
It resumes completed conditions with matching inputs and settings. Use validation
to select an operating point before interpreting test outcomes. Exact nearest
neighbor is included and can take substantial time.

```bash
python -m evaluations.compare_82_exit_strategies \
  --run-dir checkpoints/cifar10/cifar-10-final-82-linear-heads \
  --two-head-run checkpoints/cifar10/cifar-10-final-linear-mlp-heads \
  --epochs 20 40 60 80 100 --conditions all --workers 8 --device cuda
```

## Reading the results

- **Patience** requires 2, 3, 4, 5 or 6 consecutive matching intermediate predictions.
  A change of class resets the streak. Full depth handles images without a qualifying streak.
- **Hybrid** exits if the first head reaches the chosen confidence. Otherwise it
  exits on the first pair of consecutive matching heads, including heads 1 and 2.
  Its agreement length is always 2. Hybrid and confidence both use thresholds
  0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95 and 0.99. The hybrid report gives
  image counts and conditional accuracy for first-head exits, agreement and fallback.
- **Class means (E2CM) and exact nearest neighbor** use the training partition for
  references and the dataset-specific operating points in `config/config.txt`.
- **The two controls** both use patience 2. The original mixed model uses its own
  linear and MLP heads. The two-linear control reads only stage 1 block 9 output
  and stage 2 block 9 output (dense heads 28 and 55) from the same dense snapshot.
  Comparing this control with dense patience 2 isolates the effect of enabling the
  other 80 heads. Compute savings account for each consulted head and decision
  relative to running the frozen backbone and final classifier. Inference is
  simulated from a shared forward pass. GPU latency is a separate measurement.

## Where the files go

Each checkpoint's `metrics/epoch_NNN_exit_strategies_all/` folder contains the
manifest, condition JSONs, per-image NPZs and a dense-policy `summary.csv`.
The manifest records the cost profiles and control sites. Each JSON includes
counts across 82 exits plus full depth for every setting. Its
`details.two_site_control` entry holds the stage-end control's metrics and counts.
In the NPZ, `two_site_control_exit_indices` indexes the two enabled sites and
fallback as 0, 1 and 2. Hybrid group counts, numbers correct and accuracies appear
in each hybrid row of the JSON and CSV. A changed evaluation specification uses
a distinct metrics directory. Reference caches live in `metrics/exit_strategy_references/`.

Reports appear under `results/82_exit_strategies/cifar10/cifar-10-final-82-linear-heads/`.
The per-epoch PDFs cover all five strategies. The paired patience PDF has one
panel per epoch with all five streaks and both controls on shared axes. Clean
validation and clean test have separate pages. Each corruption page averages
over the same completed corruptions at one severity. The report verifies the
common backbone, compute convention, input identity, sample order, labels and
full-depth predictions against the original two-exit records.

To rebuild the PDFs from saved results without inference, supply the exact five
metrics directories printed by your run. For the default directory names in Bash:

```bash
python -m evaluations.report_82_exit_strategies \
  --metrics-dir checkpoints/cifar10/cifar-10-final-82-linear-heads/metrics/epoch_{020,040,060,080,100}_exit_strategies_all \
  --two-head-run checkpoints/cifar10/cifar-10-final-linear-mlp-heads
```

For another trained 82-head run, supply its directory to `--run-dir`. Omit
`--two-head-run` for standalone per-epoch reports, or supply the corresponding
mixed-head run with matching archived evaluation conditions for paired reports.

## Four-noise report

This report uses clean **test** images for severity 0, then Gaussian
(`gaussian_noise`), salt and pepper (`impulse_noise`), Poisson (`shot_noise`)
and speckle (`speckle_noise`) at severities 1 through 5. Each of the five
epochs needs 21 saved test conditions. The report reads individual committed
condition records, so an interrupted sweep can be used before it has exported
its summary CSV. It pairs the dense and mixed models using the same backbone,
image IDs, labels, final predictions and compute convention.

This command shows how many of the 21 conditions are available at each epoch:

```bash
python -m evaluations.report_four_noise --dataset cifar100 --status
```

This command builds the report from saved metrics after all five epochs are
ready. Use `--dataset cifar10` for CIFAR-10. To preview a completed subset, add
`--epochs 20` (or a list). Preview files go in a separate, epoch-labeled folder.
For version-suffixed records use `--metrics-dir` with the exact directory for
each selected epoch.

```bash
python -m evaluations.report_four_noise --dataset cifar100
```

To prioritize just the conditions this report needs, the following example
scores the four remaining CIFAR-100 snapshots on clean test and the four
noises. The evaluator still runs all five routing strategies. Repeat the
original full-sweep command later to fill in the other corruptions. In-progress
conditions restart; already committed matching conditions are reused.

```bash
python -m evaluations.compare_82_exit_strategies \
  --run-dir checkpoints/cifar100/cifar-100-final-82-linear-heads \
  --two-head-run checkpoints/cifar100/cifar-100-final-linear-mlp-heads \
  --epochs 40 60 80 100 \
  --conditions clean gaussian_noise impulse_noise shot_noise speckle_noise \
  --workers 8 --device cuda
```

Find the PDFs under `results/82_exit_strategies/<dataset>/<dense-run>/four_noise/`:

- `confidence/threshold_0.50/` through `confidence/threshold_0.99/` contain three
  PDFs per threshold: accuracy by severity, estimated compute saved by severity,
  and accuracy versus compute saved at each severity. Each chart shows the
  selected training epochs. The dashed line in the accuracy charts uses the
  frozen final classifier. Negative savings mean the estimated head and routing
  overhead exceeded the compute avoided.
- `confidence/threshold_overview.pdf` connects the eight confidence thresholds
  within each epoch. `confidence/architecture_comparison.pdf` compares the dense
  and original mixed models, one epoch and severity per page. Compare their
  accuracy at similar compute savings as well as at the same threshold.
- `hybrid/`, `patience/`, `e2cm/`, and `nearest_neighbor/` contain separate
  four-noise reports using the saved strategy settings. The additional patience
  architecture comparison includes the two-linear-head control at patience 2.

Epochs refer to snapshots from one training run. The variation between them
describes changes during exit-head training, rather than uncertainty across
independent training runs.
