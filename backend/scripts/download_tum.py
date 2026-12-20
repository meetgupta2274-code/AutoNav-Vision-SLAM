"""Download a TUM RGB-D benchmark sequence into data/datasets/.

    python scripts/download_tum.py freiburg1_xyz        # ~0.4 GB, easy desk sequence (camera: tum_fr1)
    python scripts/download_tum.py freiburg1_desk       # harder, faster motion
    python scripts/download_tum.py freiburg3_long_office_household   # long loop (camera: tum_fr3)

Dataset: https://cvg.cit.tum.de/data/datasets/rgbd-dataset (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://cvg.cit.tum.de/rgbd/dataset"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence", help="e.g. freiburg1_xyz")
    ap.add_argument("--out", type=Path, default=Path("data/datasets"))
    args = ap.parse_args()

    fr = args.sequence.split("_")[0]  # freiburg1
    name = f"rgbd_dataset_{args.sequence}"
    url = f"{BASE}/{fr}/{name}.tgz"
    args.out.mkdir(parents=True, exist_ok=True)
    tgz = args.out / f"{name}.tgz"
    if not tgz.exists():
        print(f"downloading {url}")

        def progress(blocks: int, block_size: int, total: int) -> None:
            if total > 0 and blocks % 200 == 0:
                print(f"  {100 * blocks * block_size / total:5.1f} %", end="\r")

        urllib.request.urlretrieve(url, tgz, progress)  # noqa: S310 - fixed https URL
        print()
    print(f"extracting {tgz.name}")
    with tarfile.open(tgz) as tar:
        tar.extractall(args.out, filter="data")
    print(f"done: {args.out / name}")
    print(f"run:  python scripts/run_slam.py --tum {args.out / name} --camera tum_{fr.replace('freiburg', 'fr')}")


if __name__ == "__main__":
    main()
