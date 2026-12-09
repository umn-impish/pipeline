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


# TODO: add check to make sure all files are the same level?


def main():
    parser = argparse.ArgumentParser(
        description="Combines the provided level1/2 files into a single file.",
        epilog="Example of use: python stitch_asdf.py impish-2026-336-*-level1.asdf",
    )
    _ = parser.add_argument(
        "files", type=str, nargs="+", help="asdf files to stitch into one"
    )
    _ = parser.add_argument(
        "-l", "--level", type=int, nargs="+", help="asdf files to stitch into one"
    )
    args = parser.parse_args()

    files = sorted(Path(f) for f in args.files)
    first = parse(LEVEL_FILE_FORMAT, str(files[0].name))
    last = parse(LEVEL_FILE_FORMAT, str(files[-1].name))
    data_level = int(first["level"])
    try:
        Loader = SUPPORTED_LEVELS[data_level]
    except KeyError:
        print(f"Level {data_level} file stitching is not supported!")
    print("stitching the following files:")
    for file in files:
        print(f"\t{file}")
    if len(files) == 1:
        raise ValueError("Must provide at least two asdf files to stitch together")

    tree = {"science": {}, "temperatures": {}}
    combined = {d: [] for d in range(4)}
    for file in files:
        data = Loader(file)
        for key in tree:
            for k, i in data.af[key].items():
                if k in range(4) or k == "energy_edges":
                    continue
                if k not in tree[key]:
                    tree[key][k] = [i]
                else:
                    tree[key][k].append(i)
        for d in range(4):
            combined[d].append(data.counts[d])
    stitched = {d: make_csr_tree(vstack(l)) for d, l in combined.items()}
    for key in tree:
        for k, i in tree[key].items():
            tree[key][k] = np.concatenate(i, axis=-1)
    tree["science"] = {**stitched, "energy_edges": data.energy_edges, **tree["science"]}

    merged_name = f"impish-{first['date']}-{last['date']}-level{first['level']}.asdf"
    write_asdf(tree["temperatures"], tree["science"], merged_name, compression="zlib")
    print(f"wrote merged file to {merged_name}")


if __name__ == "__main__":
    main()
