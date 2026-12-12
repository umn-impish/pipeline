"""
Convert raw science data into level 1.
"""

import argparse
from pathlib import Path

from scipy.sparse import csr_array

from pipeline import file_grabbers, science, temperatures
from pipeline.common_level_functions import make_csr_tree, write_asdf

from . import COUNTS_DTYPE

LEVEL1_FILE_FORMAT = "impish-{year:04}-{doy:03}-{hour:02}-level1.asdf"


def main():

    parser = argparse.ArgumentParser(
        description="Process level0 data into level1.",
        epilog="Example of use: python level1.py 2026 176 14 ./science ./temperature",
    )
    _ = parser.add_argument("year", help="UTC year", type=int)
    _ = parser.add_argument("doy", help="UTC day of year", type=int)
    _ = parser.add_argument("hour", help="UTC hour of day [0-23]", type=int)
    _ = parser.add_argument(
        "science_dir", help="directory with the science files", type=str
    )
    _ = parser.add_argument(
        "temperature_dir", help="directory with the temperature files", type=str
    )
    _ = parser.add_argument(
        "-c",
        "--compression",
        default="zlib",
        help="compression for the asdf file, passed to asdf.AsdfFile.write_to",
        type=str,
        required=False,
    )
    arg = parser.parse_args()
    year: int = arg.year
    doy: int = arg.doy
    hour: int = arg.hour

    temperature_files: list[Path] = []
    science_files: list[Path] = []
    try:
        temperature_files += file_grabbers.get_temperature_files(
            year, doy, hour, directory=Path(arg.temperature_dir)
        )
    except ValueError as e:
        raise ValueError(
            f"No temperature files found with the specified parameters:\n\t{arg}"
        ) from e
    try:
        science_files += file_grabbers.get_science_files(
            year, doy, hour, Path(arg.science_dir)
        )
    except ValueError as e:
        raise ValueError(
            f"No science files found with the specified parameters:\n\t{arg}"
        ) from e

    science_temps = temperatures.load_science_temperatures(temperature_files)
    science_data = science.load_science_data(science_files)

    # Sparsify
    sparse_science = {
        "time_mids": science_data["time_mids"],
        "time_deltas": science_data["time_deltas"],
        **{
            d: make_csr_tree(
                csr_array(science_data["counts"][:, d, :].value, dtype=COUNTS_DTYPE)
            )
            for d in range(4)
        },
    }

    outdir = Path("./level1")
    if not outdir.exists():
        outdir.mkdir()
    outpath = outdir / LEVEL1_FILE_FORMAT.format(year=year, doy=doy, hour=hour)
    write_asdf(science_temps, sparse_science, outpath, arg.compression)
    print(f"wrote level 1 data to {outpath}")


if __name__ == "__main__":
    main()
