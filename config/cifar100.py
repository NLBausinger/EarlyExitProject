"""ResNet-56 training settings for CIFAR-100."""

from pathlib import Path
from runpy import run_path

# Compatibility entry point for existing training commands.
settings = run_path(str(Path(__file__).with_name("config.txt")))
globals().update(settings["backbone_baseline"]("cifar100"))
