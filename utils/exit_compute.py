"""Theoretical per-image operation counts at the ResNet-56 exit positions."""

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from torch import nn

from models.resnet56 import ALL_EXIT_IDS


CONVENTION = (
    "Scalar operation equivalents, with two operations per convolution or linear MAC. "
    "Count bias adds, inference BatchNorm as an affine multiply and add, ReLU, residual "
    "adds, global average pooling, argmax and policy arithmetic. Count a comparison, "
    "division, exponent or square root as one operation each. Exclude memory movement, "
    "reference fitting, and kernel dispatch. Costs model theoretical conditional "
    "inference. The evaluator's full-forward simulation executes all backbone blocks."
)


@dataclass(frozen=True)
class ComputeProfile:
    exit_ids: tuple
    costs: np.ndarray
    backbone_costs: np.ndarray
    predictor_costs: np.ndarray
    decision_costs: np.ndarray
    overheads: np.ndarray
    backbone_conv_macs: np.ndarray
    final_classifier_cost: int
    total_baseline: int
    convention: str


def _convolution_cost(layer, height, width):
    spatial = tuple(
        (side + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
        for side, pad, dilation, kernel, stride in zip(
            (height, width), layer.padding, layer.dilation, layer.kernel_size, layer.stride
        )
    )
    values = layer.out_channels * spatial[0] * spatial[1]
    macs = values * (layer.in_channels // layer.groups) * layer.kernel_size[0] * layer.kernel_size[1]
    operations = 2 * macs + (values if layer.bias is not None else 0)
    return (*spatial, values, macs, operations)


def _classifier_cost(classifier):
    layers = classifier if isinstance(classifier, nn.Sequential) else (classifier,)
    cost = 0
    for layer in layers:
        if isinstance(layer, nn.Linear):
            width = layer.out_features
            cost += 2 * layer.in_features * width + (width if layer.bias is not None else 0)
        elif isinstance(layer, nn.ReLU):
            cost += width
        else:
            raise ValueError(f"Unsupported classifier layer in compute profile: {type(layer).__name__}")
    return cost


def _softmax_decision_cost(classes):
    # Stable softmax, subsequent argmax, and a threshold test.
    return 3 * classes + 3 * (classes - 1) + 1


def compute_profile(model, strategy, *, reference_count=None, k=None, bank=None, active_exit_ids=None):
    """Profile one policy for a 32x32 RGB sample, with final fallback last.

    Every predictor and decision before and at a selected intermediate exit
    contributes to the policy cost. The baseline is the backbone plus ordinary
    final classification, without intermediate work. A feature bank is optional
    for nearest-neighbor reference counts when it supplies the training size.
    """
    strategy = {"e2mc": "e2cm", "nearest_neighbor": "nn"}.get(strategy, strategy)
    if strategy not in {"confidence", "hybrid", "patience", "e2cm", "nn", "oracle"}:
        raise ValueError(f"Unsupported strategy: {strategy}")
    if reference_count is None and bank is not None:
        reference_count = bank.reference_count
    if strategy == "nn" and (
        not isinstance(reference_count, (int, np.integer))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= reference_count
    ):
        raise ValueError("Nearest-neighbor compute needs integers with 1 <= k <= reference_count.")

    height, width, values, macs, operations = _convolution_cost(model.stem[0], 32, 32)
    backbone_costs = [operations + 3 * values]  # BatchNorm and ReLU.
    convolution_macs = [macs]
    feature_sizes = [values]

    for block in model.blocks:
        height, width, values, macs, operations = _convolution_cost(block.conv1, height, width)
        first_cost = backbone_costs[-1] + operations + 3 * values
        first_macs = convolution_macs[-1] + macs
        height, width, values, macs, operations = _convolution_cost(block.conv2, height, width)
        second_cost = first_cost + operations + 2 * values  # BatchNorm.
        second_macs = first_macs + macs
        output_cost = second_cost + 2 * values  # Residual add and ReLU.
        backbone_costs.extend((first_cost, second_cost, output_cost))
        convolution_macs.extend((first_macs, second_macs, second_macs))
        feature_sizes.extend((values, values, values))


    final_classes = model.final_head.classifier.out_features
    # A global mean costs H*W-1 adds and one division for each channel.
    final_classifier_cost = feature_sizes[-1] + _classifier_cost(model.final_head.classifier) + final_classes - 1
    total_baseline = backbone_costs[-1] + final_classifier_cost
    # Only registered heads incur policy overhead; the final path still traverses every block.
    final_backbone_cost, final_macs = backbone_costs[-1], convolution_macs[-1]
    # A masked routing policy only pays for classifiers that it actually consults.
    active = tuple(model.exit_ids if active_exit_ids is None else active_exit_ids)
    if not active or active != tuple(name for name in model.exit_ids if name in active):
        raise ValueError("Active exits must be registered once each and in backbone order.")
    sites = [ALL_EXIT_IDS.index(name) for name in active]
    backbone_costs = [backbone_costs[i] for i in sites]
    convolution_macs = [convolution_macs[i] for i in sites]
    feature_sizes = [feature_sizes[i] for i in sites]
    predictor_costs, decision_costs = [], []
    for index, (exit_id, elements) in enumerate(zip(active, feature_sizes)):
        head = model.exit_heads[exit_id]
        classifier = head.classifier
        first_linear = classifier[0] if isinstance(classifier, nn.Sequential) else classifier
        dimensions = first_linear.in_features
        predictor = elements
        if strategy == "e2cm":
            # Per class, Euclidean distance takes D subtractions, D squares,
            # D-1 additions and one root. Scale the distance and negate it.
            predictor += final_classes * (3 * dimensions + 2)
            decision = _softmax_decision_cost(final_classes)
        else:
            predictor += _classifier_cost(classifier)
            decision = final_classes - 1
            if strategy == "hybrid":
                # Exit 1 uses softmax confidence. Exit 2 compares its argmax with exit 1.
                decision = _softmax_decision_cost(final_classes) if index == 0 else final_classes
            elif strategy == "confidence":
                decision = _softmax_decision_cost(final_classes)
            elif strategy == "patience" and index > 0:
                decision += 3  # Prediction agreement, possible increment, and threshold.
            elif strategy == "nn":
                # Normalize query logits. Count pairwise dot products and addition
                # of precomputed squared norms. Charge estimated top-k selection
                # by a comparison heap, then agreement, averaging and threshold.
                predictor += 3 * final_classes
                decision += reference_count * (2 * final_classes + 1 + max(1, ceil(log2(k))))
                decision += 2 * k + 1
        predictor_costs.append(predictor)
        decision_costs.append(decision)

    backbone_costs = np.asarray([*backbone_costs, final_backbone_cost], dtype=np.int64)
    predictor_costs = np.asarray([*predictor_costs, 0], dtype=np.int64)
    decision_costs = np.asarray([*decision_costs, 0], dtype=np.int64)
    overheads = np.cumsum(predictor_costs + decision_costs)
    costs = backbone_costs + overheads
    costs[-1] += final_classifier_cost
    convention = CONVENTION
    if strategy == "nn":
        convention += (
            " Nearest-neighbor cost models exhaustive norm-dot-product distances with "
            "precomputed reference norms and estimates top-k comparisons via a heap."
        )

    return ComputeProfile(
        exit_ids=(*active, "final"),
        costs=costs,
        backbone_costs=backbone_costs,
        predictor_costs=predictor_costs,
        decision_costs=decision_costs,
        overheads=overheads,
        backbone_conv_macs=np.asarray([*convolution_macs, final_macs], dtype=np.int64),
        final_classifier_cost=final_classifier_cost,
        total_baseline=total_baseline,
        convention=convention,
    )

