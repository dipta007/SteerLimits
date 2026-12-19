"""Write the JSON files of the project page from judged demo cells.

Reads outputs/<model>/demo (scripts/demo_sweep.py) and outputs/<model>/compose/full_pool/test
(scripts/compose.py), both after scripts/judge.py.

    uv run python scripts/build_demo_data.py
"""

import argparse

from steer import pagedata


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--dest", default="docs/static/data")
    args = ap.parse_args()
    pagedata.build(args.outputs, args.dest)


if __name__ == "__main__":
    main()
