"""Bag of visual words for place recognition (the idea behind DBoW2 in ORB-SLAM).

Each ORB descriptor is replaced by its nearest "visual word" from a vocabulary
learned offline (k-majority clustering of binary descriptors, see
``scripts/train_vocabulary.py``). A keyframe then becomes a sparse histogram of
words weighted by TF-IDF, and two keyframes are compared with the DBoW L1
score (1 = identical, 0 = nothing in common). An inverted index (word ->
keyframes) makes the search cheap even with many keyframes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BowVector = dict[int, float]

_BF = cv2.BFMatcher(cv2.NORM_HAMMING)


@dataclass
class OrbVocabulary:
    words: np.ndarray  # (K,32) uint8 cluster centres
    idf: np.ndarray  # (K,) inverse document frequency

    @property
    def size(self) -> int:
        return len(self.words)

    # ---------------------------------------------------------------- load/save
    @classmethod
    def load(cls, path: str | Path) -> OrbVocabulary:
        data = np.load(path)
        return cls(data["words"].astype(np.uint8), data["idf"].astype(np.float64))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, words=self.words, idf=self.idf)

    # -------------------------------------------------------------------- usage
    def word_ids(self, descriptors: np.ndarray) -> np.ndarray:
        if len(descriptors) == 0:
            return np.zeros(0, dtype=np.int64)
        matches = _BF.match(descriptors, self.words)
        ids = np.empty(len(descriptors), dtype=np.int64)
        for m in matches:
            ids[m.queryIdx] = m.trainIdx
        return ids

    def transform(self, descriptors: np.ndarray) -> BowVector:
        """TF-IDF weighted, L1-normalised word histogram."""
        ids = self.word_ids(descriptors)
        if len(ids) == 0:
            return {}
        words, counts = np.unique(ids, return_counts=True)
        w = counts / len(ids) * self.idf[words]
        total = w.sum()
        if total <= 0:
            return {}
        return {int(k): float(v) for k, v in zip(words, w / total)}

    @staticmethod
    def score(a: BowVector, b: BowVector) -> float:
        """DBoW L1 score: 1 - 0.5 * |a - b|_1 for L1-normalised vectors (shared words only matter)."""
        if len(a) > len(b):
            a, b = b, a
        s = 0.0
        for w, va in a.items():
            vb = b.get(w)
            if vb is not None:
                s += abs(va) + abs(vb) - abs(va - vb)
        return 0.5 * s

    # ----------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        descriptors: np.ndarray,
        n_words: int = 4096,
        iterations: int = 8,
        image_ids: np.ndarray | None = None,
        seed: int = 0,
    ) -> OrbVocabulary:
        """k-majority clustering (k-means for binary descriptors)."""
        rng = np.random.default_rng(seed)
        centres = descriptors[rng.choice(len(descriptors), n_words, replace=False)].copy()
        bits = np.unpackbits(descriptors, axis=1)  # (N,256)
        for _ in range(iterations):
            assign = np.array([m.trainIdx for m in _BF.match(descriptors, centres)])
            sums = np.zeros((n_words, 256), dtype=np.int64)
            np.add.at(sums, assign, bits)
            counts = np.bincount(assign, minlength=n_words)
            filled = counts > 0
            centres[filled] = np.packbits((sums[filled] * 2 > counts[filled, None]).astype(np.uint8), axis=1)
            # Empty clusters get a random descriptor so no word is wasted.
            empty = np.flatnonzero(~filled)
            if len(empty):
                centres[empty] = descriptors[rng.choice(len(descriptors), len(empty), replace=False)]
        vocab = cls(centres, np.ones(n_words))
        if image_ids is not None:
            assign = vocab.word_ids(descriptors)
            n_images = len(np.unique(image_ids))
            pairs = np.unique(np.c_[assign, image_ids], axis=0)  # (word, image) once each
            docs = np.bincount(pairs[:, 0], minlength=n_words)
            vocab.idf = np.log(n_images / np.maximum(docs, 1))
        return vocab


class KeyframeDatabase:
    """Inverted index from visual words to the keyframes that contain them."""

    def __init__(self) -> None:
        self.index: dict[int, set[int]] = defaultdict(set)
        self.vectors: dict[int, BowVector] = {}

    def add(self, kf_id: int, bow: BowVector) -> None:
        self.vectors[kf_id] = bow
        for w in bow:
            self.index[w].add(kf_id)

    def erase(self, kf_id: int) -> None:
        bow = self.vectors.pop(kf_id, None)
        if bow:
            for w in bow:
                self.index[w].discard(kf_id)

    def clear(self) -> None:
        self.index.clear()
        self.vectors.clear()

    def query(self, bow: BowVector, exclude: set[int], min_score: float) -> list[tuple[int, float]]:
        """Keyframes (not in ``exclude``) scoring at least ``min_score``, best first."""
        shared: dict[int, int] = defaultdict(int)
        for w in bow:
            for kf_id in self.index.get(w, ()):
                if kf_id not in exclude:
                    shared[kf_id] += 1
        if not shared:
            return []
        # Like DBoW2: only score keyframes that share a decent number of words.
        min_common = 0.8 * max(shared.values())
        out = []
        for kf_id, n in shared.items():
            if n < min_common:
                continue
            s = OrbVocabulary.score(bow, self.vectors[kf_id])
            if s >= min_score:
                out.append((kf_id, s))
        return sorted(out, key=lambda x: -x[1])
