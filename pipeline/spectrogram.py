import astropy.units as u
import numpy as np
from astropy.time import Time
from scipy.sparse import csr_array

SparseDetArray = dict[int, csr_array]


class QuadSpectrogram:
    def __init__(
        self, counts: SparseDetArray, time_mids: Time, time_deltas: u.Quantity, yedges: u.Quantity | np.ndarray
    ):
        self._counts = counts
        self._time_mids = time_mids
        self._time_deltas = time_deltas
        self._yedges = yedges
        self._xscale: int = 1
        self._yscale: int = 1
        self._rebinned_counts: SparseDetArray = counts

    @property
    def xscale(self) -> int:
        return self._xscale

    @property
    def yscale(self) -> int:
        return self._yscale

    @property
    def counts(self) -> SparseDetArray:
        return self._rebinned_counts

    @property
    def time_mids(self) -> Time:
        if self._xscale == 1:
            return self._time_mids.copy()
        # Chop off the extra bins that don't divide evenly by xscale
        offset = self._time_mids.size % self._xscale + 1
        starts = self._time_mids[: -offset: self._xscale] - self._time_deltas[: -offset: self._xscale] / 2

        return starts + self.time_deltas / 2

    @property
    def time_deltas(self) -> u.Quantity:
        if self._xscale == 1:
            return self._time_deltas.copy()
        # Chop off the extra bins that don't divide evenly by xscale
        offset = self._time_mids.size % self._xscale + 1
        return np.add.reduceat(
            self._time_deltas[:-offset],
            np.arange(0, self._time_deltas.size - offset, self._xscale),
        )

    @property
    def time_edges(self) -> Time:
        left = self.time_mids - self.time_deltas / 2
        right_edge = left[-1] + self.time_deltas[-1]

        return np.concatenate((left, np.array([right_edge])))

    @property
    def yedges(self) -> u.Quantity | np.ndarray:
        if self._yscale == 1:
            return self._yedges
        n_ybins = (len(self._yedges) - 1) // self._yscale
        return np.linspace(self._yedges.min(), self._yedges.max(), n_ybins + 1)

    def rebin(
        self, xscale: int, yscale: int
    ) -> tuple[SparseDetArray, Time, u.Quantity | np.ndarray]:
        """Rebin the spectra along time (xscale) and the y-axis (yscale)."""
        max_x = len(self._time_mids)
        max_y = len(self._yedges) - 1
        if not (1 <= xscale <= max_x):
            raise ValueError(f"xscale must be between 1 and {max_x}, got {xscale}.")
        if not (1 <= yscale <= max_y):
            raise ValueError(f"yscale must be between 1 and {max_y}, got {yscale}.")

        self._xscale = xscale
        self._yscale = yscale
        self._rebinned_counts = self._rebin_counts()
        return self.counts, self.time_edges, self.yedges

    def _rebin_counts(self) -> SparseDetArray:
        if self._xscale == 1 and self._yscale == 1:
            return self._counts

        y_matrix = self._y_rebin_matrix() if self._yscale != 1 else None
        rebinned: SparseDetArray = {}

        for det, counts in self._counts.items():
            if self._xscale != 1:
                x_matrix, n_used = self._x_rebin_matrix(counts.shape[0])
                counts = x_matrix @ counts[:n_used]
            if y_matrix is not None:
                counts = counts @ y_matrix
            rebinned[det] = counts

        return rebinned

    def _x_rebin_matrix(self, n_times: int) -> tuple[csr_array, int]:
        """Build a sparse matrix that sums consecutive time bins by ``self._xscale``.

        Any trailing time bins beyond the largest multiple of ``self._xscale`` are
        excluded via ``n_used``.

        Args:
            n_times: Total number of time bins in the input spectrogram.

        Returns:
            A tuple ``(matrix, n_used)`` where ``matrix`` is a CSR array of shape
            ``(n_times // self._xscale, n_used)`` and ``n_used`` is the number of
            leading time rows consumed from the input array.

        Example:
            With ``n_times = 7`` and ``self._xscale = 3``, ``n_new = 2`` and
            ``n_used = 6`` (dropping the 7th row):

            >>> x_mat, n_used = spec._x_rebin_matrix(7)
            >>> x_mat.toarray()
            array([[1, 1, 1, 0, 0, 0],
                   [0, 0, 0, 1, 1, 1]])
            >>> (x_mat @ counts[:n_used]).shape
            (2, n_ybins)
        """
        n_new = n_times // self._xscale
        n_used = n_new * self._xscale
        indptr = np.arange(0, n_used + 1, self._xscale)
        indices = np.arange(n_used)
        data = np.ones(n_used, dtype=np.uint32)  # TODO: read from __init__, move dtype def to pipeline/__init__?
        return csr_array((data, indices, indptr), shape=(n_new, n_used)), n_used

    def _y_rebin_matrix(self) -> csr_array:
        """Build a sparse fractional-overlap matrix for rebinning along the y-axis.

        Each entry ``(i, j)`` gives the fraction of original y-bin ``i`` that
        overlaps new y-bin ``j``, assuming uniform distribution of counts within
        each original bin.

        Returns:
            A sparse CSR matrix of shape ``(n_old_ybins, n_new_ybins)`` for
            right-multiplying a counts array along its y-axis.

        Example:
            Suppose ``_yedges = [0, 2, 4, 6]`` (3 bins of width 2) and
            ``self.yedges = [0, 3, 6]`` (2 bins of width 3):

            >>> y_mat = spec._y_rebin_matrix()
            >>> y_mat.toarray()
            array([[1. , 0. ],
                   [0.5, 0.5],
                   [0. , 1. ]])
            >>> (counts @ y_mat).shape
            (n_times, 2)
        """
        old = np.asarray(self._yedges, dtype=float)
        new = np.asarray(self.yedges, dtype=float)
        overlap = np.maximum(
            0.0,
            np.minimum(old[1:, None], new[None, 1:])
            - np.maximum(old[:-1, None], new[None, :-1]),
        )
        weights = overlap / (old[1:] - old[:-1])[:, None]
        return csr_array(weights)
