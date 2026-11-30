"""Locate CIFAR data in a grouped or flat data directory."""


def cifar_root(data_root, dataset_name):
    """Use the dataset's subdirectory when it exists."""
    organized = data_root / "datasets" / dataset_name
    return organized if organized.is_dir() else data_root
