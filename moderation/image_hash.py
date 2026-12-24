"""Visual component, option (b): detect reused images with perceptual hashing.

pHash (DCT of a 32x32 greyscale thumbnail, 64-bit hash) is robust to
re-compression, resizing, brightness changes and small overlays. A mirrored
re-post defeats it, so each stored image also keeps the hash of its mirror
(one extra 64-bit value per image).

Two images are "the same" when the Hamming distance is <= threshold. The
threshold (14 bits out of 64) comes from scripts/eval_images.py: highest F1
between copies with common edits and different posters (results/images.json).
"""
from __future__ import annotations

from dataclasses import dataclass

import imagehash
from PIL import Image, ImageOps

DEFAULT_THRESHOLD = 14


def phash(img: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(img.convert("RGB"))


@dataclass
class Match:
    id: str
    distance: int


class ImageIndex:
    """In-memory index with a linear scan: fine for a demo. In production the
    hashes would go in a BK-tree or a multi-index hash table (sub-linear search)."""

    def __init__(self, threshold: int = DEFAULT_THRESHOLD):
        self.threshold = threshold
        self._items: list[tuple[str, imagehash.ImageHash, imagehash.ImageHash]] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, image_id: str, img: Image.Image) -> None:
        rgb = img.convert("RGB")
        self._items.append((image_id, phash(rgb), phash(ImageOps.mirror(rgb))))

    def query(self, img: Image.Image) -> list[Match]:
        h = phash(img)
        found = []
        for image_id, h_img, h_mirror in self._items:
            d = int(min(h - h_img, h - h_mirror))
            if d <= self.threshold:
                found.append(Match(image_id, d))
        return sorted(found, key=lambda m: m.distance)
