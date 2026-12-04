"""
Level1 data loader.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import asdf
import astropy.units as u
import numpy as np
from astropy.time import Time
from scipy.sparse import csr_array

from .spectrogram import QuadSpectrogram, SparseDetArray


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
            data[block_key][dataset_key] = data[block_key][dataset_key][slc]


def load_sparse_counts(af: asdf.AsdfFile) -> SparseDetArray:
    """Load csr_arrays for level1 data."""
    counts = {}
    for det in range(4):
        counts[det] = csr_array(
            (
                af["science"][det]["counts"],
                af["science"][det]["indices"],
                af["science"][det]["indptr"],
            ),
            shape=tuple(af["science"][det]["shape"]),
        )
    return counts


@dataclass
class Level1:
    file: Path
    time_filter: tuple[Time, Time] | None = None

    def __post_init__(self):
        self.af = asdf.open(self.file)
        if self.time_filter is not None:
            filter_by_time(self.af, *self.time_filter)
        self._adc_edges = np.arange(0, 1001, 1)
        self.spectrogram = QuadSpectrogram(
            self._counts, self._time_edges, self._adc_edges
        )

    @property
    def xscale(self) -> int:
        return self.spectrogram.xscale

    @property
    def yscale(self) -> int:
        return self.spectrogram.yscale

    @property
    def counts(self) -> SparseDetArray:
        if self.xscale != 1 or self.yscale != 1:
            return self.spectrogram.counts
        else:
            return self._counts

    @property
    def _counts(self) -> SparseDetArray:
        """Reconstruct the csr_array objects from the asdf file."""
        return load_sparse_counts(self.af)

    @property
    def time_edges(self) -> Time:
        if self.xscale != 1:
            return self.spectrogram.time_edges
        else:
            return self._time_edges

    @property
    def _time_edges(self) -> Time:
        left = self.time_mids - self.time_deltas / 2
        bins = np.concatenate((left, np.array([left[-1] + self.time_deltas[0]])))

        return bins

    @property
    def adc_edges(self) -> np.ndarray:
        return np.linspace(0, 1000, 1000 // self.yscale + 1)

    @property
    def time_mids(self) -> u.Quantity:
        return self.af["science"]["time_mids"]

    @property
    def time_deltas(self) -> u.Quantity:
        return self.af["science"]["time_deltas"]

    @property
    def temperatures(self) -> u.Quantity:
        """Replace LYSO temperatures with DET3 temperatures."""
        temperatures = self.af["temperatures"]["temperatures"].T
        temperatures[0, :] = temperatures[3, :]
        return temperatures

    @property
    def temperature_times(self) -> u.Quantity:
        return self.af["temperatures"]["times"]

    def rebin(
        self, xscale: int, yscale: int
    ) -> tuple[SparseDetArray, Time, u.Quantity | np.ndarray]:
        """Rebin the spectra."""
        return self.spectrogram.rebin(xscale, yscale)

    def __del__(self):
        self.af.close()
