"""Train the ORB visual vocabulary used for loop detection.

    python scripts/train_vocabulary.py data/datasets/rgbd_dataset_freiburg1_xyz data/datasets/synthetic_room

Reads every n-th image of each folder (TUM sequences: the rgb/ subfolder),
extracts ORB descriptors exactly like the SLAM does, clusters them into
visual words (k-majority) and saves config/vocabulary/orb_vocab.npz.
A vocabulary trained on varied scenes works for new scenes too; more
variety (indoor, outdoor, textures) makes place recognition more reliable.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonav.slam.features import OrbExtractor  # noqa: E402
from autonav.slam.vocabulary import OrbVocabulary  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "config" / "vocabulary" / "orb_vocab.npz"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--every", type=int, default=4, help="use every n-th image")
    ap.add_argument("--words", type=int, default=4096)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    extractor = OrbExtractor(n_features=1500)
    descs, img_ids = [], []
    n_img = 0
    for folder in args.folders:
        src = folder / "rgb" if (folder / "rgb").is_dir() else folder
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)[:: args.every]
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            if img.shape[1] != args.width:
                s = args.width / img.shape[1]
                img = cv2.resize(img, (args.width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            fs = extractor.detect(img)
            if len(fs):
                descs.append(fs.descriptors)
                img_ids.append(np.full(len(fs), n_img))
                n_img += 1
        print(f"{folder}: {len(files)} images")
    D = np.concatenate(descs)
    ids = np.concatenate(img_ids)
    print(f"{len(D)} descriptors from {n_img} images; clustering into {args.words} words...")
    t = time.perf_counter()
    vocab = OrbVocabulary.train(D, args.words, args.iterations, image_ids=ids)
    vocab.save(args.out)
    print(f"saved {args.out} in {time.perf_counter() - t:.0f} s")


if __name__ == "__main__":
    main()
