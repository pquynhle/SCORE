from typing import Callable
from datasets.isic import get_isic
from datasets.wb_data import get_wb
from datasets.celeb import get_celeb
from datasets.domainconfoundeddatasets import get_chestxray
from datasets.knee_data import get_knee



DATASETS = {
    "isic": get_isic,
    'wb': get_wb,
    'celeb': get_celeb,
    'chestxray-covid': get_chestxray,
    'knee': get_knee
}


def get_dataset(dataset_name: str) -> Callable:
    """
    Get dataset by name.
    :param dataset_name: Name of the dataset.
    :return: Dataset.

    """
    if dataset_name in DATASETS:
        dataset = DATASETS[dataset_name]
        print(f"Loading {dataset_name}")
        return dataset
    else:
        raise KeyError(f"DATASET {dataset_name} not defined.")