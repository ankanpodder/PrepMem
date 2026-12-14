"""Dataset registry: ``get_dataset(name, data_root)`` for wtq, tabfact and tablebench."""
from __future__ import annotations

from prepmem.datasets.base import Dataset
from prepmem.datasets.tabfact import TabFactDataset
from prepmem.datasets.tablebench import TableBenchDataset
from prepmem.datasets.wtq import WTQDataset

DATASETS = ("wtq", "tabfact", "tablebench")

_CLASSES = {"wtq": WTQDataset, "tabfact": TabFactDataset, "tablebench": TableBenchDataset}


def get_dataset(name: str, data_root: str = "data", **kwargs) -> Dataset:
    """Instantiate a dataset by name. Extra kwargs go to the class
    (``root_override`` for wtq, ``file`` for tablebench)."""
    key = str(name).lower()
    if key not in _CLASSES:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return _CLASSES[key](data_root, **kwargs)


__all__ = ["DATASETS", "Dataset", "get_dataset", "WTQDataset", "TabFactDataset",
           "TableBenchDataset"]
