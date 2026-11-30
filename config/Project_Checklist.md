EarlyExitProject configuration and experiment checklist
Updated: 2026-10-11. This is an additive reference.
Decision labels:
- Agreed: explicitly requested or agreed by the user.
- Baseline default: part of the initial recipe accepted broadly; not individually reviewed.
- Proposal: assistant-suggested detail awaiting discussion; not a requirement.
- Open decision: an unresolved choice needed to define implementation.
- Recorded: an observation about the configuration as last read on 2026-10-11, not approval of its contents.
Checkboxes track implementation or completion only. Agreement does not mean implementation is complete. Existing settings and proposals are retained for review; no configuration values are changed by this document.
Naming conventions
- [x] Agreed — Model-related configuration names use RESNET_.
- [x] Agreed — Preserve user-specified names: RESNET_LEARNING_RATES, RESNET_SEEDS, RESNET_TRAINING_POOLING_MODE.
- [x] Recorded — The authoritative configuration is config/config.txt.
Current configuration inventory
Historical inventory from the extensionless configuration as read on 2026-10-11. The live configuration preserves the config.txt runtime values.
Explicitly chosen names: RESNET_LEARNING_RATES, RESNET_SEEDS, RESNET_TRAINING_POOLING_MODE. The last of these was not yet present in the configuration.
The inventory below includes the explicitly chosen names above. The remaining names were introduced by the assistant to represent baseline defaults or supporting details; their spelling and necessity remain reviewable:
RESNET_ARCHITECTURE, RESNET_DATASETS, RESNET_NUM_CLASSES,
RESNET_SEPARATE_MODEL_PER_DATASET, RESNET_PRETRAINED, RESNET_INPUT_SIZE,
RESNET_TRAIN_SAMPLES, RESNET_VALIDATION_SAMPLES, RESNET_TEST_SPLIT,
RESNET_STRATIFIED_SPLIT, RESNET_SPLIT_SEED, RESNET_SEEDS,
RESNET_OPTIMIZER, RESNET_MOMENTUM, RESNET_WEIGHT_DECAY, RESNET_BATCH_SIZE,
RESNET_EPOCHS, RESNET_LR_SCHEDULER, RESNET_LR_MILESTONES, RESNET_LR_GAMMA,
RESNET_LEARNING_RATES, RESNET_LOSS, RESNET_LABEL_SMOOTHING,
RESNET_CHECKPOINT_METRIC, RESNET_CHECKPOINT_MODE,
RESNET_RANDOM_CROP_PADDING, RESNET_HORIZONTAL_FLIP_PROBABILITY,
RESNET_NORMALIZATION, RESNET_TRAINING_NOISE, RESNET_EVAL_AUGMENTATION,
RESNET_EVAL_BATCHNORM_MODE, RESNET_DETERMINISTIC,
RESNET_RECORD_SOFTWARE_VERSIONS, RESNET_SAVE_SPLIT_INDICES,
RESNET_EXIT_HEAD_TRAINING, RESNET_EXIT_LOCATIONS, RESNET_EXIT_HEAD_ARCHITECTURE.
Clean baseline
- [ ] Baseline default — Proposed baseline stored in config: CIFAR ResNet-56; separate CIFAR-10 and CIFAR-100 models; from scratch.
- [ ] Baseline default — Stored recipe: SGD; momentum 0.9; weight decay 0.0001; batch 128; 200 epochs; learning rates (0.1, 0.01, 0.001), milestones (100, 150); seed (42,).
- [ ] Baseline default — Stored split: stratified 45,000 train / 5,000 validation; official test set held for reporting.
- [ ] Baseline default — Stored augmentation: crop padding 4 and horizontal flip 0.5; training-split normalization; clean training.
- [ ] Proposal — Implement configuration loading and validate supported values.
- [ ] Proposal — Resolve learning-rate schedule from one authoritative representation; verify rate changes match configured epochs.
- [ ] Agreed — Train and evaluate both baselines. No training completion is asserted here.
Exit placement and heads
- [ ] Agreed — User requested heads at every layer and after every residual block.
- [ ] Open decision — Working interpretation from discussion: each convolutional-layer output and each completed residual-block output, including its skip connection.
- [ ] Open decision — Specify exact attachment points relative to convolution, batch normalization, activation, and residual addition; assign stable exit IDs.
- [ ] Open decision — Populate RESNET_EXIT_LOCATIONS (currently None).
- [ ] Proposal — Implement proposed pooling -> linear classifier, with 10 or 100 outputs and input width adapted to each location.
- [ ] Open decision — Populate RESNET_EXIT_HEAD_ARCHITECTURE (currently None); pooling is configurable.
- [ ] Baseline default — Stored head-training design: train backbone first, then freeze it while training clean-data exit heads.
- [ ] Proposal — Fix frozen backbone batch-normalization statistics during head training; define head optimizer and training budget.
- [ ] Proposal — Use identical exit locations across exit strategies.
- [ ] Proposal — Define oracle as earliest available trained head predicting the true label; record the case where no exit is correct.
Pooling configuration
- [ ] Agreed — User-specified variable: RESNET_TRAINING_POOLING_MODE.
- [ ] Agreed — Requested choices: MAX, AVERAGE, GLOBAL, L2, STOCHASTIC.
- [ ] Agreed — Add this setting to config and implement its mapping; it is not currently present.
- [ ] Open decision — Treat GLOBAL as scope, not a distinct reduction operation. Define any compatibility alias explicitly.
- [ ] Proposal — Supporting names suggested by assistant, not adopted replacements:
  RESNET_FINAL_POOLING_MODE, RESNET_EXIT_POOLING_MODE, RESNET_POOLING_SCOPE.
- [ ] Open decision — Define whether RESNET_TRAINING_POOLING_MODE governs final pooling, exit pooling, or both; document precedence if separate controls are introduced.
- [ ] Proposal — Make interchangeable head pooling implementations return one scalar per channel.
- [ ] Open decision — Define L2 as unnormalized norm or normalized RMS; record the choice.
- [ ] Open decision — Define stochastic sampling probabilities, behavior for signed/zero activations, seed handling, and evaluation behavior.
- [ ] Proposal — Validate each supported mode's output dimensions and forward/backward behavior before long training runs.
- [ ] Proposal — Preserve the configured pooling definition for each saved model; stochastic pooling may need distinct, explicitly defined training and evaluation behavior.
- [ ] Proposal — Retrain exit heads when their pooling changes; train a new baseline when final pooling changes.
- [ ] Agreed — Test noise robustness empirically; no pooling mode is presumed superior.
Run records and later noise evaluation
- [ ] Agreed — User intends to save model parameters plus performance metrics across configurations, then evaluate those models under noise.
- [ ] Agreed — Save model parameters, configuration, and performance metrics for each model variant.
- [ ] Proposal — Supporting run metadata: backbone and exit-head checkpoints, run ID, dataset, training/split seeds, split indices, normalization statistics, selected epoch, and software/hardware versions.
- [ ] Proposal — Save clean loss/accuracy per final classifier and per exit; keep validation and test metrics separate.
- [ ] Proposal — Record pooling definitions and exact exit/head architecture with each run.
- [ ] Proposal — Associate noise evaluations with the same run/checkpoint IDs; preserve labels and image identities.
- [ ] Proposal — Evaluate the same checkpoint and normalization across clean/noisy inputs in evaluation mode.
- [ ] Proposal — Record noise type, severity, generation seed, exit strategy and thresholds, accuracy, exit distribution, and compute cost.
- [ ] Proposal — Include executed heads and decision-rule overhead in compute measurements.
- [ ] Proposal — Select settings/thresholds using validation data; reserve test data for reporting.
- [ ] Proposal — Keep pooling comparisons explicit experimental variants with fixed data splits and comparable training budgets.
Session sequence
- [ ] Agreed — Session 1: finish clean training and evaluation.
- [ ] Agreed — Generate Session 1 handoff only when user says "generate the handoff prompt."
- [ ] Agreed — Session 2: create noisy CIFAR-10/100 datasets with specified parameter grids and preserved labels.
- [ ] Agreed — Session 2 handoff must carry instructions for Session 3.
- [ ] Agreed — Session 3: define confidence thresholds, patience streak requirements, E2MC thresholds, NN similarity thresholds, and other agreed strategy parameters.

## Historical backbone recipes

The extensionless configuration specified weight decay 0.0001, milestones
(100, 150), rates (0.1, 0.01, 0.001), and gamma 0.1. The CIFAR-10 backbone
used that recipe. The selected CIFAR-100 diagnostics backbone used the same
schedule with weight decay 0.0005. The consolidated configuration preserves
the later config.txt schedule and weight decay. Its explicit rates define the
schedule. The old exit-location placeholder was superseded by the four
attachment-point settings. See the saved checkpoints for exact training
metadata.
