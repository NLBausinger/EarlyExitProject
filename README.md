# EarlyExitProject

This study measures how image corruption changes classification accuracy,
compute, and exit behavior for CIFAR-10 and CIFAR-100 ResNet-56 models.

- [Configuration](config/config.txt) defines the architecture, training defaults,
  and sweep settings. Existing checkpoints retain their historical configuration.
- [Research readings](research/README.md) cover the four practical policies and
  robustness under corruption.
- Local data and the trained exit-head checkpoints are shared experiment assets.


## CIFAR-C two-exit study

[Archived results report](archive/pre-config-rerun/results/cifar_c/report.pdf) · [Archived condition index](archive/pre-config-rerun/results/cifar_c/index.html)

## Directories

- `data/` holds the noise generator and local datasets. Organized data lives in `data/datasets/cifar10/` and `data/datasets/cifar100/`.
- `utils/` contains dataset and clean model evaluation utilities.
- `config/config.txt` supplies settings for the original ResNet-56 baseline runs.
- [research/](research/README.md): reading list and PyTorch references.

Start with MNIST 0 versus 1 as a learning exercise; research targets are CIFAR-10 and CIFAR-100. Evaluate compute savings above a stipulated, revisitable minimum accuracy, confidence across exits, and confusion matrices as noise increases.

## Current rerun

The default configuration trains a ResNet-56 with two intermediate classifiers (the outputs of stages 1 and 2) and one final classifier. On CIFAR-10 and CIFAR-100, backbone training uses random crop, horizontal flip, and one randomly positioned 8×8 Cutout square per image. The square is filled with the training-set channel means. Validation, testing, and frozen-head training use clean preprocessing. Use the default configuration for the rerun. The baseline recipes below reproduce the historical settings.

## Backbone training configs

[config/config.txt](config/config.txt) contains both original backbone
recipes. Select the dataset with `--dataset` and its original recipe with
`--baseline-recipe`.

| Dataset | Baseline weight decay |
| --- | ---: |
| CIFAR-10 | 0.0001 |
| CIFAR-100 | 0.0005 |

Both recipes use milestones at epochs 100 and 150 and learning rates of
0.1, 0.01, and 0.001. For example, from the repository root:

```bash
python -m models.resnet56 --config config/config.txt --dataset cifar100 \
  --baseline-recipe --model-name cifar100-baseline
```

Omitting `--baseline-recipe` uses the default training schedule in
`config/config.txt`. The dataset-specific `.py` files forward existing
commands to the same baseline recipes.

## Two-exit evaluation

[Compute metrics](evaluations/compute_metrics.py) uses the ResNet-56 heads at the end of stage 1 and stage 2. Run the examples from the repository root with PyTorch, torchvision, NumPy, scikit-learn, and `fvcore` installed in your Python environment. The script reads the dataset name, normalization, and split indices from the checkpoint. The default data root is `data/`. The loader also supports a flat data root with the extracted CIFAR dataset.

### Validate exit heads after every epoch

Run this command from the project root to train both exit heads on the saved CIFAR-100 backbone for 100 epochs. Each epoch uses the original training split, then scores the two exits and final classifier on the backbone's clean validation split. All eight validation thresholds share that epoch's weights and predictions.

```bash
python -m models.train_exit_heads \
  --model checkpoints/cifar100/seed42-5070ti-wd5e-4-backbone/backbone.pt \
  --run-dir checkpoints/cifar100/seed42-5070ti-wd5e-4-head-curves
```

For CIFAR-10, use `checkpoints/cifar10/seed42-5070ti-wd1e-4-backbone/backbone.pt` and a fresh CIFAR-10 run directory. Defaults are 100 epochs, Adam at 0.001, a batch size of 128, four data workers, and CUDA.

Each run writes one cumulative JSON under `metrics/` per clean validation threshold (0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95, 0.99), such as `two_exits_validation_threshold_0.6_metrics.json`. Each file records the training settings, source and backbone fingerprints, and an ordered `epochs` list. A row identifies the epoch, its shared head checkpoint (relative to the run folder), training loss, full-depth and policy accuracy, per-exit counts and errors, and estimated FLOPs.

The trainer uses Matplotlib to save `metrics/accuracy_vs_compute.png` (300 DPI) and `metrics/accuracy_vs_compute.pdf` (vector) at the end of a run. New runs plot every epoch at all eight clean-validation thresholds: one combined figure, eight individual figures, and an oracle comparison. Each is saved as a PNG and PDF. Archived three-threshold histories retain their original plots. The outlined point shows the largest positive estimated savings within an illustrative 0.50-percentage-point drop from full-depth accuracy. The line follows the Pareto frontier of the measured choices, including full depth.

This command regenerates both figures for each listed run from its saved JSON histories.

```bash
python -m evaluations.plot_accuracy_compute --run-dir \
  checkpoints/cifar10/seed42-5070ti-wd1e-4-head-curves \
  checkpoints/cifar100/seed42-5070ti-wd5e-4-head-curves
```

After choosing an epoch and threshold on clean validation, pass its `heads/epoch_NNN.pt` as `--model` to the confidence or oracle evaluator. For confidence evaluation, also pass the chosen `--threshold`. Keep the run and its original backbone together in the same relative layout. The loader checks the backbone's fingerprint when restoring a pair of heads.

### Checkpoint names

Each training run lives under `checkpoints/<dataset>/<run>/`. A baseline run has `backbone.pt` and `backbone_history.json`. A run that trains the early exits has `two_exits.pt` and `two_exits_history.json`. Evaluation reports go in the run's `metrics/` folder. The report names record the split, any noise condition, and the confidence threshold or oracle policy.

Baseline training uses `--model-name` as the run folder name by default. For exit-head training, choose the run and checkpoint path with `--output-model`. Reuse that checkpoint for each threshold and noise condition.

The [reference two-exit checkpoint](archive/pre-config-rerun/checkpoints/cifar10/seed42-5070ti-two-exits/two_exits.pt) reproduces the preliminary CIFAR-10 results.

The first command loads the saved CIFAR-10 baseline, trains only the two exit heads for 10 epochs, and evaluates the confidence policy on the original validation split. The policy chooses the first head whose highest softmax probability meets the threshold, with the final classifier as the fallback. `--device cuda` uses the GPU and `--workers 4` uses four CPU processes to prepare batches.

```bash
python -m evaluations.compute_metrics \
  --model checkpoints/cifar10/seed42-original-backbone/backbone.pt \
  --train-heads-epochs 10 \
  --output-model checkpoints/cifar10/seed42-two-exits-run01/two_exits.pt \
  --threshold 0.90 \
  --device cuda \
  --workers 4
```

This saves `two_exits.pt` and `two_exits_history.json` in the run directory, plus `metrics/two_exits_validation_threshold_0.9_metrics.json`. The JSON records the exit distribution, per-head accuracy, policy and full-depth accuracy, estimated FLOP savings, and underthinking and overthinking counts.

The next command loads the trained heads and evaluates a different confidence threshold on validation data. It writes a separate JSON report. Choose the threshold on validation data before using `--split test` for held-out reporting.

```bash
python -m evaluations.compute_metrics \
  --model checkpoints/cifar10/seed42-two-exits-run01/two_exits.pt \
  --threshold 0.70 \
  --device cuda \
  --workers 4
```

The evaluator collects all three predictions in a full forward pass and simulates the exit decisions. The FLOP estimate counts the backbone and each classifier visited along the chosen path. Actual inference latency requires a separate measurement with an inference path that stops computation early.

### Testing the effect of noise

Choose the confidence threshold on clean validation images, then keep the checkpoint and threshold fixed. Use the official clean test set and the same test image IDs at each noise severity. Both evaluators accept the following input options.

| Input | Options |
| --- | --- |
| Official clean test images | `--split test` |
| Official CIFAR-C Gaussian noise, level 1 of 5 | `--split test --corruption gaussian_noise --severity 1` |
| Generated PNGs, Gaussian standard deviation 0.05 | `--split test --png-condition gaussian_0.05` |
| Generated clean PNGs | `--split test --png-condition clean` |

In the grouped layout, CIFAR-C reads its archive or extracted directory under `data/datasets/<dataset>/`. Generated PNGs live in `data/datasets/<dataset>/generated/<condition>/`. A flat data root still supports CIFAR-C at the root and PNGs under `<dataset>/<condition>/`. Both inputs use the original clean dataset for label-order checks and the checkpoint's training normalization. CIFAR-C levels and the generator's noise parameters use different scales.

The following command evaluates the trained CIFAR-10 confidence policy on the first official Gaussian noise level. It writes a condition-specific JSON in the run's `metrics/` folder.

```bash
python -m evaluations.compute_metrics \
  --model checkpoints/cifar10/seed42-5070ti-two-exits/two_exits.pt \
  --split test --corruption gaussian_noise --severity 1 \
  --threshold 0.75 --device cuda --workers 4
```

For the label-informed oracle on the same images, use `evaluations.oracleMetrics` with the same model and input options and omit `--threshold`. Confidence reports include the number of wrong predictions among images routed to each exit and the fraction wrong among all early exits. A zero denominator is recorded as JSON `null`. FLOPs estimate model arithmetic per image, including visited heads, with one fused multiply-add counted as one operation. Confidence checks, routing overhead, and GPU timing are outside this estimate.

The primary test uses all 10,000 images. For a separate sensitivity check, add `--exclude-test-duplicates` to each comparison. It excludes test images that exactly match an image in the original training dataset (including the validation subset) and gives the report a distinct filename.

The `.gitkeep` files preserve empty directories in Git. Repository links use relative paths for access across machines. Dataset downloads and machine-specific paths will be decided later.

Desired utility functions:

Add noise based on specified percentages for -
salt and pepper
uniform noise
distortion
gaussian
bending noise
fixed pattern noise
periodic noise
...

### CIFAR-C threshold and strategy supplement

Open [the strategy supplement](results/cifar_c/strategy_supplement.pdf) for the five routing rules,
the clean-validation comparison, and the epoch, severity, corruption, and early-error
graphs at every measured setting. The first page lists the page range for each strategy.
The [one-page graph guide](results/cifar_c/strategy_supplement_explanations.pdf) explains
each panel and works through the clean CIFAR-10 example on page 10.
Add `--explanations-only` to the command below to rebuild just the guide.

Run this command from the project root in the evaluation environment to rebuild the PDF
from the saved five-epoch metrics for both datasets. It reads the confidence baselines
and the five-strategy summaries. Model training and inference are already complete.

```bash
python -m evaluations.report_exit_strategies
```

### Train all 82 linear exit heads

From the repository root, this command trains 82 new linear classifiers on the
saved CIFAR-10 backbone for 100 epochs. For CIFAR-100, use its final backbone
and a separate run directory.

```bash
python -m models.train_82_exit_heads --model checkpoints/cifar10/cifar-10-final-backbone/backbone.pt --run-dir checkpoints/cifar10/cifar-10-final-82-linear-heads --epochs 100 --workers 8 --device cuda
```

The trainer caches pooled features from the original clean training and validation
splits in RAM once. It keeps the backbone, batch normalization and full-depth
classifier frozen. Each new run has one shared `backbone.pt`, a `heads/epoch_NNN.pt`
snapshot containing all 82 heads from that epoch, and `metrics/training_history.json`.
The history records loss and accuracy for each head in the listed exit order.
Load any snapshot with `utils.eval_model.load_model`. The two-exit CIFAR-C report
runner expects the original two-head layout.

For a trained 82-head snapshot, use the [82-exit evaluation and report commands](results/82_exit_strategies/README.md).
They score all five routing strategies at epochs 20, 40, 60, 80 and 100, save raw measurements alongside the checkpoint, and plot accuracy versus estimated compute savings for patience 2 through 6. The comparison includes the original mixed heads and a control that enables only the two stage-end heads from the dense run.

### Compare stopping rules on the final checkpoints

From the project root in the `early-exit` environment, this command scores the
same saved heads with confidence, two-head agreement (patience), and a hybrid
rule. It checks all eight confidence thresholds and the oracle against the
saved reports. This small replay uses both datasets at epoch 20 on clean test
images and severity-1 Gaussian noise.

```bash
python -m evaluations.compare_exit_strategies --epochs 20 --conditions clean gaussian_noise --severities 1 --verify-baseline
```

This command runs the three rules on clean validation, clean test, and all 19
official CIFAR-C corruptions at all five severities. Its defaults use CIFAR-10
and CIFAR-100 at head epochs 20, 40, 60, 80, and 100. Repeat it to resume.

```bash
python -m evaluations.compare_exit_strategies --verify-baseline
```

Use `--strategies confidence` for just the historical threshold sweep and its
oracle. Use `--strategies all` to include E²CM and exact nearest neighbor.
For example, this command runs every strategy on the CIFAR-10 clean
validation split at epoch 20.

```bash
python -m evaluations.compare_exit_strategies --datasets cifar10 --epochs 20 --conditions validation --strategies all
```

| Rule | When an image exits |
| --- | --- |
| Confidence | Stop at the first head whose maximum class probability reaches the cutoff. |
| Patience | Stop at head 2 if the early heads predict the same class. |
| Hybrid | Stop at head 1 when its confidence reaches the cutoff. Otherwise stop at head 2 only if both predictions agree. |
| E²CM | Use the predicted class and score from distances to training-set class means at each exit. |
| Nearest neighbor | Stop when enough neighboring training examples share the head's predicted class. Exact search adds evaluation time. |

Every rule falls back to the final head. Confidence and hybrid each use
0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95 and 0.99. Agreement gives one
operating point. E²CM and nearest neighbor take their grids from
`config/config.txt` and fit their references on the saved training indices.
Use the clean validation rows to choose a checkpoint and cutoff before
interpreting performance on test corruptions.

Open the head-training run under `checkpoints/<dataset>/`. Its `heads/` folder
holds the epoch weights. The comparison for each snapshot goes in its sibling
`metrics/epoch_<NNN>_exit_strategies/` folder. For example, the CIFAR-10 epoch-20
summary is `checkpoints/cifar10/cifar-10-final-linear-mlp-heads/metrics/epoch_020_exit_strategies/summary.csv`.
Each row gives the accuracy, three exit counts and estimated computation for
one rule and condition. Use `compute_savings` to compare all methods with
routing overhead included. Use `estimated_path_savings_fraction` to compare
the three head-based methods with the historical FLOP convention. Both are
estimates from simulated exits. The patience row also counts wrong agreements
that the final head would have corrected.

The manifest identifies the weights, policy settings, source files and cost
conventions. Read `clean.json`, `validation.json`, or a corruption report such as
`gaussian_noise_1.json` next to the summary. Matching files in `predictions/`
contain aligned image IDs, labels, predictions and routing decisions.
A confidence-only sweep uses the suffix `_confidence` and a five-strategy sweep
uses `_all`. Changed evaluation settings receive their own directory. Repeat
the same command to resume. Use `--output-dir` for an external results root.

### Per-epoch oracle validation

Head training also writes `metrics/two_exits_validation_oracle_metrics.json`. Each epoch uses the same clean validation predictions as the confidence thresholds. The oracle uses the true label to choose the earliest correct classifier and charges the full path when all classifiers miss. Labels are used only for evaluation. Each row links to the head snapshot and records accuracy, estimated FLOPs, exit counts, and how many images every head missed. The plotting script produces `oracle_accuracy_vs_compute.png` and a matching PDF showing all oracle epochs and a final-epoch comparison with the confidence policies.

## Training the nonlinear heads

Run from the repository root in PowerShell. These archived examples train 82 MLP heads
per checkpoint on its saved training split and select heads on its saved
validation split. The default hidden width is the channel width of each tap.
DirectML extracts frozen features and the trainer optimizes heads on the CPU.

```powershell
.\.venv-directml\Scripts\python.exe -B -m utils.train_exit_heads --model archive/pre-config-rerun/checkpoints/cifar10/seed42-original-backbone/backbone.pt --device directml --architecture mlp
.\.venv-directml\Scripts\python.exe -B -m utils.train_exit_heads --model archive/pre-config-rerun/checkpoints/cifar100/seed42-directml-diagnostics/cifar100_resnet56_diagnostics_seed42_directml.pt --device directml --architecture mlp
```


The commands save architecture-specific checkpoints, histories, and official
clean per-head accuracy reports. The final classifier and BatchNorm buffers
remain frozen during training.

## Running the experiments

Start with a bounded pilot. The generated variants retain their native on-disk
names. Use separate variant lists when the dataset trees use different names.

```powershell
.\.venv-directml\Scripts\python.exe -B -m utils.eval_strategies --device directml --architecture linear --strategies all --limit 32 --run-name pilot --cifar10-variants official_clean gaussian_0.50 --cifar100-variants official_clean cifar100Gaussian50
```


Use the commands below to sweep the available data with confidence, patience,
and E²CM. Set `--strategies all` to include exact nearest neighbor, or
select only `nearest_neighbor` for a separate sweep. Select and time a
representative set before launching the exact search on every variant.

```powershell
.\.venv-directml\Scripts\python.exe -B -m utils.eval_strategies --device directml --architecture linear --strategies confidence patience e2cm --calibrate --cache-eval-features --run-name native_grid_linear
.\.venv-directml\Scripts\python.exe -B -m utils.eval_strategies --device directml --architecture mlp --strategies confidence patience e2cm --calibrate --cache-eval-features --run-name native_grid_mlp
```


Repeat a command to resume. The evaluator commits one aggregate JSON and one
compact prediction NPZ per variant, then refreshes `summary.csv`. Each run
lives in a directory identified by its checkpoint, configuration, code, sample
limit, and backend. The optional frozen feature cache uses about 18 GB for the
available grid. It is shared across head architectures when frozen weights,
preprocessing, ordered inputs, backend, and batch shape agree.

## Interpreting the outputs

- `official_clean` uses the original test archive. The CIFAR-10 `clean`
  PNGs use per-image intensity rescaling. CIFAR-100 has eight native Poisson
  photon counts. Result rows retain the generator parameter as well as a
  midgray standard-deviation coordinate for plotting Poisson.
- `--calibrate` marks one operating point per strategy using the original
  held-out validation split. It maximizes estimated compute savings among
  settings meeting 95% of final-classifier validation accuracy by default.
  If no setting meets the target, it selects the most accurate setting and
  records the unmet target. Other test rows are exploratory sweep results.
- Exit selection is simulated from a shared full forward pass. Compute savings
  are theoretical scalar-operation estimates. They include previous heads and
  strategy decisions. Nearest-neighbor search can yield negative savings.
  The cost profile charges an exhaustive search at each visited NN exit.
  The evaluator skips that search when every training reference has the
  same head prediction, which fixes the agreement for any neighbor count.
- Oracle-related rates use all samples unless the column ends in
  `_given_oracle`. A separate category tracks images with no correct exit.
  Confidence, patience, and nearest neighbor use the same head predictions.
  E²CM uses its own class predictions with the common final classifier.

## Exporting analysis and figures

Pass each completed run directory once to the paired analyzer. The report
includes validation-selected clean results and native-grid corruption
comparisons. The paired CSV also retains settings from the exploratory sweep.

```powershell
.\.venv-directml\Scripts\python.exe -B -m utils.analyze_early_exit --run-dir PATH_TO_RUN --output-dir PATH_TO_REPORT
.\.venv-directml\Scripts\python.exe -B -m utils.exit_classification --run-dir PATH_TO_RUN --output-dir PATH_TO_REPORT
.\.venv-directml\Scripts\python.exe -B -m utils.render_exit_figures --summary PATH_TO_SUMMARY_CSV --output-dir PATH_TO_FIGURES
```

Repeat `--run-dir` or `--summary` to compare multiple runs. Add head-training
reports using `--head-report DATASET:ARCH=CSV` to include the clean per-head
comparison. The classification export includes confusion matrices and
one-vs-rest metrics. ECE and Brier scores require full probability vectors,
which the compact experimental records do not retain.
