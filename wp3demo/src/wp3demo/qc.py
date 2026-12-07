"""Read the WP1 class-QC results from the local copy of the Zenodo table.

WP1 publishes the results as ``combined_classes_results.csv`` in Zenodo record
23324188 (doi 10.5281/zenodo.23324188, CC-BY-4.0, Sammut and Gresova 2026).
genomic-benchmarks-data downloads the same file on each new computer.
This module reads the copy at ``config.path("wp1_qc")``, so no internet is necessary.

Adapted from genomic-benchmarks-data (Apache-2.0), genomic_benchmarks_data/_core/qc.py
(_parse_class_qc, get_class_qc_results), commit 0bb77ff008d8876286bf17f47ea8664a6badc692.
Changes: reads a local copy of the CSV with pandas; returns a table, not a nested dict.
"""

from __future__ import annotations

from functools import cache

import pandas as pd

from . import config


@cache
def table() -> pd.DataFrame:
    """All WP1 class-QC rows: collection, dataset_name, split, check, flag, accuracy, au_pr, au_roc."""
    return pd.read_csv(config.path("wp1_qc"))


def class_qc(collection: str, dataset: str, split: str) -> pd.DataFrame:
    """The WP1 class-QC checks of one dataset split, one row per check."""
    t = table()
    sel = t[(t.collection == collection) & (t.dataset_name == dataset) & (t.split == split)]
    if sel.empty:
        have = sorted(set(zip(t.collection, t.dataset_name)))
        raise KeyError(f"No WP1 QC rows for {collection}/{dataset}/{split}. Datasets: {have}")
    return sel.set_index("check")[["flag", "au_roc", "au_pr", "accuracy"]]
