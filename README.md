# EarlyExitProject

Research question: Given a neural network with an exit protocol, to what extent does noise affect the usefulness of the early exit protocol?

## Directories

- `data/` holds the noise generator and local datasets. Organized data lives in `data/datasets/cifar10/` and `data/datasets/cifar100/`.
- `utils/` contains dataset and clean model evaluation utilities.
- `config/config.txt` supplies settings for the original ResNet-56 baseline runs.
- [research/](research/README.md): reading list and PyTorch references.

Start with MNIST 0 versus 1 as a learning exercise; research targets are CIFAR-10 and CIFAR-100. Evaluate compute savings above a stipulated, revisitable minimum accuracy, confidence across exits, and confusion matrices as noise increases.

## Backbone training configs

Both datasets use [the same ResNet-56 model](models/resnet56.py) and inherit the shared settings in [config/config](config/config). For training, pair the dataset with its config.

| Dataset | Training config | Weight decay |
| --- | --- | ---: |
| CIFAR-10 | [config/cifar10.py](config/cifar10.py) | 0.0001 |
| CIFAR-100 | [config/cifar100.py](config/cifar100.py) | 0.0005 |

## Two-exit evaluation

[Compute metrics](evaluations/compute_metrics.py) uses the ResNet-56 heads at the end of stage 1 and stage 2. Run the examples from the repository root with PyTorch, torchvision, NumPy, scikit-learn, and `fvcore` installed in your Python environment. The script reads the dataset name, normalization, and split indices from the checkpoint. The default data root is `data/`. The loader also supports a flat data root with the extracted CIFAR dataset.

### Validate exit heads after every epoch

Run this command from the project root to train both exit heads on the saved CIFAR-100 backbone for 100 epochs. Each epoch uses the original training split, then scores the two exits and final classifier on the backbone's clean validation split. The three confidence thresholds share that epoch's weights and predictions.

```bash
python -m models.train_exit_heads \
  --model checkpoints/cifar100/seed42-5070ti-wd5e-4-backbone/backbone.pt \
  --run-dir checkpoints/cifar100/seed42-5070ti-wd5e-4-head-curves
```

For CIFAR-10, use `checkpoints/cifar10/seed42-5070ti-wd1e-4-backbone/backbone.pt` and a fresh CIFAR-10 run directory. Defaults are 100 epochs, Adam at 0.001, a batch size of 128, four data workers, and CUDA.

Each run writes three cumulative files under `metrics/`, named `two_exits_validation_threshold_0.5_metrics.json`, `two_exits_validation_threshold_0.75_metrics.json`, and `two_exits_validation_threshold_0.9_metrics.json`. Each file records the training settings, source and backbone fingerprints, and an ordered `epochs` list. A row identifies the epoch, its shared head checkpoint (relative to the run folder), training loss, full-depth and policy accuracy, per-exit counts and errors, and estimated FLOPs.

The trainer uses Matplotlib to save `metrics/accuracy_vs_compute.png` (300 DPI) and `metrics/accuracy_vs_compute.pdf` (vector) at the end of a run. Every epoch and threshold is plotted. The outlined point shows the largest positive estimated savings within an illustrative 0.50-percentage-point drop from full-depth accuracy. The line follows the Pareto frontier of the measured choices, including full depth.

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

The [reference two-exit checkpoint](checkpoints/cifar10/seed42-5070ti-two-exits/two_exits.pt) reproduces the preliminary CIFAR-10 results.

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

### Per-epoch oracle validation

Head training also writes `metrics/two_exits_validation_oracle_metrics.json`. Each epoch uses the same clean validation predictions as the three confidence thresholds. The oracle uses the true label to choose the earliest correct classifier and charges the full path when all classifiers miss. Labels are used only for evaluation. Each row links to the head snapshot and records accuracy, estimated FLOPs, exit counts, and how many images every head missed. The plotting script produces `oracle_accuracy_vs_compute.png` and a matching PDF showing all oracle epochs and a final-epoch comparison with the confidence policies.
