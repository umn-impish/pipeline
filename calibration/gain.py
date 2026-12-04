"""
Basic API for reading the gain data from ASDF.
"""

from dataclasses import dataclass
from pathlib import Path

import asdf
import astropy.units as u
import numpy as np

from . import GAIN_FILE


@dataclass
class Gain:
    file: Path = GAIN_FILE

    def __post_init__(self):
        with asdf.open(self.file) as af:
            self.temperatures: u.Quantity = af.tree["temperatures"]
            self.tables: dict = {i: af.tree[i] for i in range(4)}

    def __getitem__(self, key: tuple[u.Quantity, int]) -> u.Quantity:
        det, temperature = key
        ind = np.abs(self.temperatures - temperature).argmin()
        return [e.value for e in self.tables[det][ind][:]] * self.tables[det][0][0].unit

    @property
    def det_numbers(self) -> list[int]:
        return list(self.tables.keys())

    @property
    def adc_edges(self) -> np.ndarray:
        return np.arange(0, 1001, 1)

    @property
    def temperature_edges(self) -> u.Quantity:
        last = self.temperatures[1] - self.temperatures[0] + self.temperatures[-1]
        return np.concatenate((self.temperatures, [last]))
        # return self.temperatures.insert(self.temperatures, last)

    def det_array(self, det: int) -> np.ndarray:
        """Returns the table for the specified detector
        structured as a numpy array. Useful for plotting.
        """
        return np.column_stack(
            [self.tables[det][col] for col in self.tables[det].colnames]
        )

    @property
    def array(self) -> np.ndarray:
        """Returns all gain tables combined into a single numpy array."""
        arrs = [self.det_array(d) for d in self.det_numbers]
        return np.array(arrs)
