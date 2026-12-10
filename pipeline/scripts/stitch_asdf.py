import argparse
from pathlib import Path

import numpy as np
from parse import parse
from scipy.sparse import vstack

from pipeline.common_level_functions import make_csr_tree, write_asdf
from pipeline.level1 import Level1
from pipeline.level2 import Level2

SUPPORTED_LEVELS = {
    1: Level1,
    2: Level2,
}
LEVEL_FILE_FORMAT = "impish-{date}-level{level}.asdf"


def main():
    parser = argparse.ArgumentParser(
        description="Combines the provided level1/2 files into a single file.",
        epilog="Example of use: python stitch_asdf.py impish-2026-336-*-level1.asdf",
    )
    parser.add_argument("files", type=str, nargs="+", help="asdf files to stitch into one")
    args = parser.parse_args()

    files = sorted(Path(file) for file in args.files)
    if len(files) < 2:
        parser.error("Must provide at least two asdf files to stitch together")

    file_info = [parse(LEVEL_FILE_FORMAT, file.name) for file in files]
    if any(info is None for info in file_info):
        parser.error(f"All filenames must match {LEVEL_FILE_FORMAT!r}")

    levels = {int(info["level"]) for info in file_info}
    if len(levels) != 1:
        parser.error("All files must be from the same data level")

    data_level = levels.pop()
    try:
        loader = SUPPORTED_LEVELS[data_level]
    except KeyError:
        parser.error(f"Level {data_level} file stitching is not supported")

    print("stitching the following files:")
    for file in files:
        print(f"\t{file}")

    loaded_data = []
    tree_parts = {"science": {}, "temperatures": {}}
    count_parts = {detector: [] for detector in range(4)}

    try:
        for file in files:
            data = loader(file)
            loaded_data.append(data)

            for block_name, block_parts in tree_parts.items():
                for key, values in data.af[block_name].items():
                    if key in (0, 1, 2, 3, "energy_edges"):
                        continue
                    block_parts.setdefault(key, []).append(values)

            for detector in count_parts:
                count_parts[detector].append(data.counts[detector])

        science = {
            detector: make_csr_tree(vstack(parts, format="csr"))
            for detector, parts in count_parts.items()
        }
        for block_parts in tree_parts.values():
            for key, parts in block_parts.items():
                block_parts[key] = np.concatenate(parts, axis=-1)

        match data_level:
            case 1:
                science["adc_edges"] = loaded_data[-1].adc_edges
            case 2:
                science["energy_edges"] = loaded_data[-1].energy_edges
        science.update(tree_parts["science"])
        temperatures = tree_parts["temperatures"]

        first, last = file_info[0], file_info[-1]
        merged_name = (
            f"impish-{first['date']}-{last['date']}-level{data_level}.asdf"
        )
        write_asdf(temperatures, science, merged_name, compression="zlib")
        print(f"wrote merged file to {merged_name}")
    finally:
        for data in loaded_data:
            data.af.close()


if __name__ == "__main__":
    main()
