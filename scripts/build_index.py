"""Rebuild <runs>/index.csv (one row per run) from each run's manifest.json, or show an existing table.

Examples:
    python scripts/build_index.py runs                 # rebuild (also done after every probe run and video)
    python scripts/build_index.py runs --print         # rebuild and print a compact table
    python scripts/build_index.py --show runs/pace/index_remote.csv   # print a table without rebuilding
"""

from __future__ import annotations

import argparse

from tactile_map.eval.index import build_index, format_index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="?", default="runs")
    parser.add_argument("--print", action="store_true", help="print a compact table after rebuilding")
    parser.add_argument("--show", metavar="CSV", help="only print this index file")
    args = parser.parse_args()
    if args.show:
        print(format_index(args.show))
        return
    path = build_index(args.runs)
    print(f"wrote {path}")
    if args.print:
        print(format_index(path))


if __name__ == "__main__":
    main()
