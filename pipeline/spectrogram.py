import astropy.units as u
import numpy as np
from yaff.rebin_flux import rebin_histogram_cdf

from astropy.time import Time
from scipy.sparse import csr_array

SparseDetArray = dict[int, csr_array]


class QuadSpectrogram:
    def __init__(
        self, counts: SparseDetArray, time_edges: Time, yedges: u.Quantity | np.ndarray
    ):
        self._counts = counts
        self._time_edges = time_edges
        self._yedges = yedges
        self.xscale: int = 1
        self.yscale: int = 1

    @property
    def counts(self) -> SparseDetArray:
        if self.xscale != 1 or self.yscale != 1:
            return self._rebinned_counts
        else:
            return self._counts

    @property
    def time_edges(self) -> Time:
        if self.xscale != 1:
            return self._new_time_edges()
        else:
            return self._time_edges

    @property
    def yedges(self) -> u.Quantity | np.ndarray:
        if self.yscale != 1:
            return self._new_yedges()
        else:
            return self._yedges

    def rebin(
        self, xscale: int, yscale: int
    ) -> tuple[SparseDetArray, Time, u.Quantity | np.ndarray]:
        """Rebin the spectra."""
        self.xscale = xscale
        self.yscale = yscale
        self._rebinned_counts = self._rebin_counts()

        return self._rebinned_counts, self.time_edges, self.yedges

    def _rebin_counts(self) -> SparseDetArray:

        rebinned: SparseDetArray = {}
        for det, counts in self._counts.items():
            if self.xscale != 1:
                remainder = counts.shape[0] % self.xscale
                if remainder == 0:
                    weird = counts
                else:
                    weird = counts[:-remainder, :]
                counts = weird.reshape((-1, self.xscale, len(self._yedges) - 1)).sum(
                    axis=1
                )
            if self.yscale != 1:
                old_edges = self._yedges
                new_edges = self.yedges
                curr_yrebin = []
                for time_ind in range(counts.shape[0]):
                    curr_yrebin.append(
                        rebin_histogram_cdf(old_edges, counts[time_ind], new_edges)
                    )
                counts = np.array(curr_yrebin)
            rebinned[det] = csr_array(counts)

        return rebinned

    def _new_time_edges(self) -> Time:

        time_edges = self._time_edges[:: self.xscale]
        if time_edges.shape[0] == self._rebinned_counts[0].shape[0]:
            time_edges = np.concatenate(
                (time_edges, np.array([time_edges[-1] + (time_edges[1] - time_edges[0])]))
            )

        return time_edges

    def _new_yedges(self) -> u.Quantity | np.ndarray:
        return np.linspace(
            self._yedges.min(), self._yedges.max(), len(self._yedges) // self.yscale + 1
        )
