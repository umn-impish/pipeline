"""
Convert level 1 data into level 2 data.
"""

import argparse
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.time import Time
from scipy.sparse import csr_array
from yaff.rebin_flux import rebin_histogram_cdf

from calibration.gain import Gain
from pipeline import progress_bar
from pipeline.common_level_functions import make_csr_tree, write_asdf
from pipeline.level1 import Level1

from . import COUNTS_DTYPE

LEVEL2_FILE_FORMAT = "impish-{year:04}-{doy:03}-{hour:02}-level2.asdf"


def rebinning_bar(i: int, length: int):
    """Progress bar indicating the number of detector that have
    been rebinned to level2.
    """
    progress_bar.pprint(i, length, prefix="Rebinning detectors:", suffix="Complete")


def main():

    parser = argparse.ArgumentParser(
        description="Process level1 data into level2.",
        epilog="Example of use: python level2.py impish-2026-336-*-level1.asdf",
    )
    _ = parser.add_argument(
        "files", type=str, nargs="+", help="level1 data file(s) to convert"
    )
    _ = parser.add_argument(
        "-x",
        "--xscale",
        default=1,
        type=int,
        help="scaling factor to apply to number of time bins",
        required=False,
    )
    _ = parser.add_argument(
        "-c",
        "--compression",
        default="zlib",
        help="compression for the level2 asdf file, passed to asdf.AsdfFile.write_to",
        type=str,
        required=False,
    )
    args = parser.parse_args()
    files = [Path(f) for f in sorted(args.files)]
    gain = Gain()
    for file in files:
        print(f"processing: {file}")

        lvl1 = Level1(file)
        lvl1.rebin(xscale=args.xscale, yscale=1)

        time_bound = Time((lvl1.temperature_times[0], lvl1.temperature_times[-1]))
        time_mask = (lvl1.time_edges > time_bound[0]) & (
            lvl1.time_edges < time_bound[-1]
        )
        inds = (
            np.digitize(lvl1.time_edges[time_mask].unix, lvl1.temperature_times.unix)
            - 1
        )
        inds[inds == -1] = 0
        avg_temps = np.round(
            (lvl1.temperatures[:, inds] + lvl1.temperatures[:, inds - 1]) / 2, 2
        )
        print(
            f"trimming spectra from {len(lvl1.time_edges)} time bins down to {np.sum(time_mask)} bins"
        )

        gain_inds = np.digitize(avg_temps, gain.temperature_edges) - 1
        gain_inds[gain_inds == -1] = 0

        energies = gain.array[np.arange(4)[:, None], gain_inds]
        de = energies[..., 1:2] - energies[..., 0:1]  # shape: (4, num_times, 1)
        energy_edges = np.concatenate([energies, energies[..., -1:] + de], axis=-1)

        # energy_bin_width = 0.5  # keV
        # common_bins = np.arange(0, 300, energy_bin_width)
        common_bins = np.linspace(0, 400, 1001)

        sparse_rebinned = {}
        for det in range(4):
            rebinning_bar(det + 1, 4)
            dense_det = lvl1.counts[det].todense()
            det_rebinned = []
            for time_ind in range(energy_edges.shape[1] - 1):
                edges = energy_edges[det, time_ind, :]
                counts = dense_det[time_ind]
                det_rebinned.append(rebin_histogram_cdf(edges, counts, common_bins))
            sparse_rebinned[det] = make_csr_tree(csr_array(det_rebinned, dtype=COUNTS_DTYPE))
            del dense_det, det_rebinned

        print(avg_temps.shape, lvl1.time_edges[time_mask].shape)

        tree = {
            "science": {
                **sparse_rebinned,
                "time_edges": lvl1.time_edges[time_mask],
                "energy_edges": common_bins * u.keV,
                "average_temperatures": avg_temps,
                "time_mids": lvl1.time_mids,
                "time_deltas": lvl1.time_deltas,
            },
            "temperatures": {
                "temperatures": lvl1.temperatures,
                "times": lvl1.temperature_times,
            },
        }

        outdir = Path("./level2")
        if not outdir.exists():
            outdir.mkdir()
        filename = str(file.name).replace("level1", "level2")
        outpath = outdir / filename
        write_asdf(tree["temperatures"], tree["science"], outpath, args.compression)
        print(f"wrote level 2 data to {outpath}")


if __name__ == "__main__":
    main()
