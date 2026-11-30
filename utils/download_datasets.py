from pathlib import Path

from torchvision.datasets import CIFAR10, CIFAR100

if __package__:
    from .cifar_paths import cifar_root
else:
    from cifar_paths import cifar_root

DATA_ROOT = Path("data")

for name, dataset in (("cifar10", CIFAR10), ("cifar100", CIFAR100)):
    root = str(cifar_root(DATA_ROOT, name))
    dataset(root=root, train=True, download=True)
    dataset(root=root, train=False, download=True)

print("CIFAR-10 and CIFAR-100 downloaded successfully.")