from torchvision.datasets import CIFAR10, CIFAR100

DATA_ROOT = "./data"

CIFAR10(root=DATA_ROOT, train=True, download=True)
CIFAR10(root=DATA_ROOT, train=False, download=True)

CIFAR100(root=DATA_ROOT, train=True, download=True)
CIFAR100(root=DATA_ROOT, train=False, download=True)

print("CIFAR-10 and CIFAR-100 downloaded successfully.")