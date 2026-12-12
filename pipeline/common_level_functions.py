"""
A collection of useful functions for handling level conversion and filtering.
"""

from collections.abc import Iterable
from pathlib import Path

import asdf
import numpy as np
from astropy.time import Time
from scipy.sparse import csr_array

from .spectrogram import SparseDetArray


def _get_time_slice(
    time_array: Iterable[Time], start: Time, end: Time
) -> slice[int, int]:
    """Computes a slice object for monotonically increasing time data."""
    t_vals = time_array.mjd if hasattr(time_array, "mjd") else time_array
    s_val = start.mjd if hasattr(start, "mjd") else start
    e_val = end.mjd if hasattr(end, "mjd") else end

    idx_start = np.searchsorted(t_vals, s_val, side="left")
    idx_end = np.searchsorted(t_vals, e_val, side="right")

    return slice(idx_start, idx_end)


def filter_by_time(data: asdf.AsdfFile, start: Time, end: Time):
    """Filters the provided ASDF data structure by time."""
    targets = [
        ("temperatures", "times"),
        ("science", "time_mids"),
    ]
    for block_key, time_key in targets:
        if block_key not in data:
            continue
        slc = _get_time_slice(data[block_key][time_key], start, end)
        for dataset_key in data[block_key].keys():
            if isinstance(data[block_key][dataset_key], dict):
                array = build_csr(data[block_key][dataset_key]).todense()
                csr = csr_array(array[slc])
                data[block_key][dataset_key] = make_csr_tree(csr)
            else:
                if "energy" in dataset_key:
                    continue
                data[block_key][dataset_key] = data[block_key][dataset_key][slc]


def load_sparse_counts(af: asdf.AsdfFile) -> SparseDetArray:
    """Load csr_arrays for level1 data."""
    counts = {}
    for det in range(4):
        counts[det] = build_csr(af["science"][det])
    return counts


def build_csr(csr_tree: dict) -> csr_array:
    """Use the csr tree (from make_csr_tree) to make a csr_array."""
    return csr_array(
        (
            csr_tree["counts"],
            csr_tree["indices"],
            csr_tree["indptr"],
        ),
        shape=tuple(csr_tree["shape"]),
    )


def write_asdf(
    temps_data: dict,
    science_data: dict,
    file_name: str | Path,
    compression: str,
):
    """Write the level-N data to an ASDF file."""
    tree = {"temperatures": temps_data, "science": science_data}
    af = asdf.AsdfFile(tree=tree)
    af.write_to(fd=file_name, all_array_compression=compression)
    af.close()


def make_csr_tree(arr: csr_array) -> dict:
    """Makes a dictionary for saving the CSR (sparse) matrix data to ASDF."""
    return {
        "sparse_format": "CSR",
        "shape": list(arr.shape),
        "counts": arr.data,
        "indices": arr.indices,
        "indptr": arr.indptr,
    }
