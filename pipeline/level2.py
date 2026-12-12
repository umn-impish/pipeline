"""
Level 2 data loader.
"""

from dataclasses import dataclass
from pathlib import Path

import asdf
import astropy.units as u
import numpy as np
from astropy.time import Time

from .common_level_functions import filter_by_time, load_sparse_counts
from .spectrogram import QuadSpectrogram, SparseDetArray


@dataclass
class Level2:
    file: Path
    time_filter: tuple[Time, Time] | None = None

    def __post_init__(self):
        self.af = asdf.open(self.file)
        if self.time_filter is not None:
            filter_by_time(self.af, *self.time_filter)
        self.spectrogram = QuadSpectrogram(
            self._counts,
            self.af["science"]["time_mids"],
            self.af["science"]["time_deltas"],
            self._energy_edges
        )

    @property
    def xscale(self) -> int:
        return self.spectrogram.xscale

    @property
    def yscale(self) -> int:
        return self.spectrogram.yscale

    @property
    def counts(self) -> u.Quantity:
        if self.xscale != 1 or self.yscale != 1:
            return self.spectrogram.counts
        else:
            return self._counts

    @property
    def _counts(self) -> SparseDetArray:
        """Reconstruct the csr_array objects from the asdf file."""
        return load_sparse_counts(self.af)

    @property
    def energy_edges(self) -> u.Quantity:
        if self.xscale != 1:
            return self.spectrogram.yedges
        else:
            return self._energy_edges

    @property
    def _energy_edges(self) -> u.Quantity:
        return self.af["science"]["energy_edges"]

    @property
    def time_edges(self) -> Time:
        return self.spectrogram.time_edges

    @property
    def time_mids(self) -> Time:
        return self.spectrogram.time_mids

    @property
    def time_deltas(self) -> u.Quantity:
        return self.spectrogram.time_deltas

    @property
    def science_temperatures(self) -> u.Quantity:
        return self.af["science"]["avg_temps"]

    @property
    def temperatures(self) -> u.Quantity:
        return self.af["temperatures"]["temperatures"]

    def rebin(
        self, xscale: int, yscale: int
    ) -> tuple[SparseDetArray, Time, u.Quantity | np.ndarray]:
        """Rebin the spectra."""
        return self.spectrogram.rebin(xscale, yscale)

    def __del__(self):
        self.af.close()
