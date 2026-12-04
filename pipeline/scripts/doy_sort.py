import argparse
from pathlib import Path

PREFIXES = {
    "debug": "debug-waveform_",
    "health": "impish_health_",
    "science": "science_",
    "temperature": "impish_temperatures_",
}


def main():

    parser = argparse.ArgumentParser(
        description="Sort unsorted data from IMPISH (level 0) by DOY; makes a dir for each DOY",
        epilog="Example of use: python doy_sort.py dir/with/data -d",
    )
    _ = parser.add_argument("in_dir", type=str, help="directory with the data")
    _ = parser.add_argument(
        "-o",
        "--out_dir",
        default=None,
        type=str,
        help="directory to put the DOY dirs in",
    )
    _ = parser.add_argument(
        "-d", "--debug", action="store_true", help="sort debug data"
    )
    _ = parser.add_argument(
        "-e", "--health", action="store_true", help="sort health data"
    )
    _ = parser.add_argument(
        "-s", "--science", action="store_true", help="sort science data"
    )
    _ = parser.add_argument(
        "-t", "--temperature", action="store_true", help="sort temperature data"
    )
    args = parser.parse_args()
    in_dir = Path(args.in_dir)
    if args.out_dir is None:
        out_dir = in_dir
    else:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(exist_ok=True)
    flags = {
        "debug": args.debug,
        "health": args.health,
        "science": args.science,
        "temperature": args.temperature,
    }
    for name, flag in flags.items():
        if flag:
            dash_ind = 2 if name == "debug" else 1
            files = sorted(in_dir.glob(f"{PREFIXES[name]}*"))
            print(f"sorting {len(files)} {name} files")
            for file in files:
                doy = str(file.name).split("-")[dash_ind]
                doy_dir = out_dir / doy
                if not doy_dir.exists():
                    doy_dir.mkdir()
                file.move_into(doy_dir)


if __name__ == "__main__":
    main()
