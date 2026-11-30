# EarlyExitProject

This study measures how image corruption changes classification accuracy,
compute, and exit behavior for CIFAR-10 and CIFAR-100 ResNet-56 models.

- [Configuration](config/config.txt) defines the architecture, training defaults,
  and sweep settings. Existing checkpoints retain their historical configuration.
- [Research readings](research/README.md) cover the four practical policies and
  robustness under corruption.
- Local data and the trained exit-head checkpoints are shared experiment assets.

## Training the nonlinear heads

Run from the repository root in PowerShell. These commands train 82 MLP heads
per checkpoint on its saved training split and select heads on its saved
validation split. The default hidden width is the channel width of each tap.
DirectML extracts frozen features and the trainer optimizes heads on the CPU.

```powershell
.\.venv-directml\Scripts\python.exe -B -m utils.train_exit_heads --model checkpoints/cifar10_resnet56_average_seed42.pt --device directml --architecture mlp
.\.venv-directml\Scripts\python.exe -B -m utils.train_exit_heads --model checkpoints/cifar100_resnet56_diagnostics_seed42_directml.pt --device directml --architecture mlp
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
