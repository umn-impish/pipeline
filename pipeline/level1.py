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

from .common_level_functions import load_sparse_counts, filter_by_time
from .spectrogram import QuadSpectrogram, SparseDetArray


@dataclass
class Level1:
    file: Path
    time_filter: tuple[Time, Time] | None = None

    def __post_init__(self):
        self.af = asdf.open(self.file)
        if self.time_filter is not None:
            filter_by_time(self.af, *self.time_filter)
        adc_edges = np.arange(0, 1001, 1)
        self.spectrogram = QuadSpectrogram(
            load_sparse_counts(self.af),
            self._build_time_edges(),
            adc_edges,
        )

    def _build_time_edges(self) -> Time:
        left = self.time_mids - self.time_deltas / 2
        right_edge = left[-1] + self.time_deltas[-1]
        return np.concatenate((left, np.array([right_edge])))

    @property
    def xscale(self) -> int:
        return self.spectrogram.xscale

    @property
    def yscale(self) -> int:
        return self.spectrogram.yscale

    @property
    def counts(self) -> SparseDetArray:
        return self.spectrogram.counts

    @property
    def time_edges(self) -> Time:
        return self.spectrogram.time_edges

    @property
    def adc_edges(self) -> u.Quantity | np.ndarray:
        return self.spectrogram.yedges

    @property
    def time_mids(self) -> u.Quantity:
        return self.af["science"]["time_mids"]

    @property
    def time_deltas(self) -> u.Quantity:
        return self.af["science"]["time_deltas"]

    @property
    def temperatures(self) -> u.Quantity:
        """Replace LYSO temperatures with DET3 temperatures."""
        temps = np.array(self.af["temperatures"]["temperatures"].T, copy=True) * self.af["temperatures"]["temperatures"].unit
        temps[0, :] = temps[3, :]
        return temps

    @property
    def temperature_times(self) -> u.Quantity:
        return self.af["temperatures"]["times"]

    def rebin(
        self, xscale: int, yscale: int
    ) -> tuple[SparseDetArray, Time, u.Quantity | np.ndarray]:
        """Rebin the spectra."""
        return self.spectrogram.rebin(xscale, yscale)

    def close(self) -> None:
        if hasattr(self, "af") and self.af is not None:
            self.af.close()

    def __del__(self):
        self.close()
