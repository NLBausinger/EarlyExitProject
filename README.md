# EarlyExitProject

Research question: Given a neural network with an exit protocol, to what extent does noise affect the usefulness of the early exit protocol?

## Directories

- `data/` holds local datasets and the noise generator.
- `utils/` contains dataset and clean model evaluation utilities.
- `config/config.txt` supplies settings for the original ResNet-56 baseline runs.
- [research/](research/README.md): reading list and PyTorch references.

Start with MNIST 0 versus 1 as a learning exercise; research targets are CIFAR-10 and CIFAR-100. Evaluate compute savings above a stipulated, revisitable minimum accuracy, confidence across exits, and confusion matrices as noise increases.

## Two-exit evaluation

[Compute metrics](evaluations/compute_metrics.py) uses the ResNet-56 heads at the end of stage 1 and stage 2. Run the examples from the repository root with PyTorch, torchvision, NumPy, scikit-learn, and `fvcore` installed in your Python environment. The script reads the dataset name, normalization, and split indices from the checkpoint. It expects the extracted CIFAR dataset in `data/`.

The first command loads the saved CIFAR-10 baseline, trains only the two exit heads for 10 epochs, and evaluates the confidence policy on the original validation split. The policy chooses the first head whose highest softmax probability meets the threshold, with the final classifier as the fallback. `--device cuda` uses the GPU and `--workers 4` uses four CPU processes to prepare batches.

```bash
python -m evaluations.compute_metrics \
  --model checkpoints/cifar10_resnet56_average_seed42.pt \
  --train-heads-epochs 10 \
  --output-model checkpoints/cifar10_resnet56_two_exits.pt \
  --threshold 0.90 \
  --device cuda \
  --workers 4
```

This saves `cifar10_resnet56_two_exits_threshold_0.9.pt` and `cifar10_resnet56_two_exits_validation_threshold_0.9_metrics.json` in `checkpoints/`. The JSON records the exit distribution, per-head accuracy, policy and full-depth accuracy, estimated FLOP savings, and underthinking and overthinking counts.

The next command loads the trained heads and evaluates a different confidence threshold on validation data. It writes a separate JSON report. Choose the threshold on validation data before using `--split test` for held-out reporting.

```bash
python -m evaluations.compute_metrics \
  --model checkpoints/cifar10_resnet56_two_exits_threshold_0.9.pt \
  --threshold 0.70 \
  --device cuda \
  --workers 4
```

The evaluator collects all three predictions in a full forward pass and simulates the exit decisions. The FLOP estimate counts the backbone and each classifier visited along the chosen path. Actual inference latency requires a separate measurement with an inference path that stops computation early.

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
