# Research readings

Start with the first four readings this week. The last two are optional background introduced during our discussion. These are online readings, with the supplied BranchyNet PDF also available locally. Detailed notes can grow gradually.

## Core readings

1. **BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks** — Teerapittayanon, McDanel, and Kung.
   - [Paper](https://arxiv.org/abs/1709.01686) · [Supplied PDF](../BranchyNet_Fast_Inference_via_Early_Exiting_from_Deep_Neural_Networks.pdf)
   - Focus: Sections III–V. How do exit classifiers and thresholds trade accuracy for computation?
2. **Understanding the Robustness of Multi-Exit Models under Common Corruptions** — Mehra et al.
   - [Paper](https://arxiv.org/abs/2212.01562)
   - Start with the introduction and conclusion. Does noise cause unnecessary computation, incorrect early exits, or both?
3. **On Calibration of Modern Neural Networks** — Guo et al.
   - [Paper](https://proceedings.mlr.press/v70/guo17a.html)
   - Question: How can we check whether a reported confidence level is trustworthy?
4. **Benchmarking Neural Network Robustness to Common Corruptions and Perturbations** — Hendrycks and Dietterich.
   - [Paper](https://arxiv.org/abs/1903.12261)
   - Question: How is corruption severity defined, and what can we adapt for CIFAR-10/CIFAR-100?

## Optional background

5. **Unprocessing Images for Learned Raw Denoising** — Brooks et al.
   - [Paper](https://arxiv.org/abs/1811.11127)
   - Background on low-light shot noise, read noise, and processed-image noise.
6. **Early-exit deep neural networks for distorted images: providing an efficient edge offloading** — Pacheco, Oliveira, and Couto.
   - [Paper](https://arxiv.org/abs/2108.09343)
   - Related work using distortion-specific exit branches.

## PyTorch references

- [Tensor operations](https://docs.pytorch.org/docs/stable/torch.html)
- [Intermediate feature extraction](https://docs.pytorch.org/vision/stable/feature_extraction.html)
- [Benchmarking utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [Profiler](https://docs.pytorch.org/docs/stable/profiler.html)
- [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Reading notes

For each reading, record one useful idea, one unfamiliar term, and one open question.
