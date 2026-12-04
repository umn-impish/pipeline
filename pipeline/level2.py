"""
Level 2 data loader.
"""

from dataclasses import dataclass
from pathlib import Path

import asdf
import astropy.units as u
import numpy as np
from astropy.time import Time
from scipy.sparse import csr_array

from .spectrogram import QuadSpectrogram, SparseDetArray


def load_sparse_counts(af: asdf.AsdfFile) -> SparseDetArray:
    """Load csr_arrays for level1 data."""
    counts = {}
    for det in range(4):
        counts[det] = csr_array(
            (af[det]["counts"], af[det]["indices"], af[det]["indptr"]),
            shape=tuple(af[det]["shape"]),
        )
    return counts


@dataclass
class Level2:
    file: Path

    def __post_init__(self):
        self.af = asdf.open(self.file)
        self.spectrogram = QuadSpectrogram(
            self._counts, self._time_edges, self._energy_edges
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
    def time_edges(self) -> Time:
        if self.xscale != 1:
            return self.spectrogram.time_edges
        else:
            return self._time_edges

    @property
    def _time_edges(self) -> Time:
        return self.af["time_edges"]

    @property
    def energy_edges(self) -> u.Quantity:
        if self.xscale != 1:
            return self.spectrogram.yedges
        else:
            return self._energy_edges

    @property
    def _energy_edges(self) -> u.Quantity:
        return self.af["energy_edges"]

    @property
    def temperatures(self) -> u.Quantity:
        return self.af["temperatures"]

    def rebin(
        self, xscale: int, yscale: int
    ) -> tuple[SparseDetArray, Time, u.Quantity | np.ndarray]:
        """Rebin the spectra."""
        return self.spectrogram.rebin(xscale, yscale)

    def __del__(self):
        self.af.close()
