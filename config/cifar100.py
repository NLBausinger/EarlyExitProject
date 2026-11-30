"""ResNet-56 training settings for CIFAR-100."""

from pathlib import Path
from runpy import run_path

# Both datasets share the baseline recipe in config/config.
globals().update({
    name: value
    for name, value in run_path(str(Path(__file__).with_name("config"))).items()
    if name.startswith("RESNET_")
})
RESNET_WEIGHT_DECAY = 0.0005
