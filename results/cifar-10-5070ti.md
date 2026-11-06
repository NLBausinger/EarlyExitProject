# Preliminary CIFAR-10 results

`5070ti` is a unique identifier for this run. This report compares inference policies on 5,000 clean CIFAR-10 validation images. The model is ResNet-56 with two exit heads at the ends of stages 1 and 2. The exit heads were trained with the backbone and final classifier frozen. The checkpoint weights match across the thresholds reported below.

| Inference policy | Accuracy | Images exiting early | Estimated FLOP savings |
|---|---:|---:|---:|
| Full-depth baseline | 93.30% | 0% | 0% |
| [Confidence threshold 0.90][threshold-09] | 93.26% | 0.54% | 0.16% |
| [Confidence threshold 0.75][threshold-075] | 93.00% | 7.14% | 2.34% |
| [Confidence threshold 0.50][threshold-05] | 88.66% | 38.08% | 13.59% |
| [Earliest-correct oracle][oracle] | 95.84% | 66.26% | 33.51% |

At threshold 0.75, the confidence policy saved 2.34% of estimated FLOPs at a cost of 0.30 percentage points of validation accuracy. At 0.50, it saved more compute and lost 4.64 percentage points. The oracle uses the true label to select the earliest correct prediction, giving a benchmark for what the trained heads could achieve with perfect routing.

The evaluator simulates exit decisions from a full forward pass and estimates the compute for each chosen path. These results cover clean validation images. The next experiment is to hold the threshold fixed and measure how noise changes accuracy, exit frequency, and estimated compute savings.

## Replication artifacts

- [Full-depth baseline checkpoint](../checkpoints/cifar10_resnet56_average_seed42_5070ti.pt) is the starting point for training the two exit heads.
- [Trained two-exit checkpoint](../checkpoints/cifar10_resnet56_two_exits_seed42_5070ti.pt) reproduces the confidence and oracle evaluations with the evaluator code from the `early-exit-metrics` branch. It contains the model weights, normalization, and validation indices. The confidence threshold is set at evaluation time.

[threshold-09]: ../checkpoints/cifar10_resnet56_two_exits_seed42_5070ti_validation_threshold_0.9_metrics.json
[threshold-075]: ../checkpoints/cifar10_resnet56_two_exits_seed42_5070ti_validation_threshold_0.75_metrics.json
[threshold-05]: ../checkpoints/cifar10_resnet56_two_exits_seed42_5070ti_validation_threshold_0.5_metrics.json
[oracle]: ../checkpoints/cifar10_resnet56_two_exits_seed42_5070ti_validation_oracle_metrics.json
