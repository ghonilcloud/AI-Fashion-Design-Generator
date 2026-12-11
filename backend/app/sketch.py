"""Shared sketch preprocessing for generation and evaluation.

Why this exists: the dataset sketches are CMYK JPEGs. PIL decodes them as a
green, low-contrast image (gray range 0-79); OpenCV decodes them correctly.
Generation and metrics must see the same clean sketch, so both use this module.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

INK_THRESHOLD = 200          # gray < this counts as a drawn line
CANNY_LOW_THRESHOLD = 100
CANNY_HIGH_THRESHOLD = 200
PAD_FRACTION = 0.05          # white margin around the garment, relative to the square side
MIN_GAP_FRACTION = 0.01      # blank-row gap (share of image height) that separates the caption from the garment
LABEL_MAX_HEIGHT_FRACTION = 0.05  # bottom ink bands shorter than this are captions


def read_gray(path: str | Path) -> np.ndarray:
    """Decode any sketch (CMYK/RGB JPEG, PNG with alpha) to uint8 gray, white background."""
    data = np.fromfile(str(path), dtype=np.uint8)  # np.fromfile: cv2.imread fails on non-ASCII Windows paths
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image, alpha=255.0 / max(int(image.max()), 1))
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:  # transparent PNG -> composite on white
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def garment_bbox(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the garment drawing, without the caption label under it.

    Ink rows are split into horizontal bands separated by blank rows. A garment outline is
    vertically continuous, so a short band at the bottom is the caption and is dropped.
    """
    ink = gray < INK_THRESHOLD
    rows = np.flatnonzero(ink.any(axis=1))
    if rows.size == 0:
        return 0, 0, gray.shape[1], gray.shape[0]
    min_gap = max(2, int(MIN_GAP_FRACTION * gray.shape[0]))
    breaks = np.flatnonzero(np.diff(rows) > min_gap)
    bands = np.split(rows, breaks + 1)
    while len(bands) > 1 and (bands[-1][-1] - bands[-1][0]) < LABEL_MAX_HEIGHT_FRACTION * gray.shape[0]:
        bands.pop()  # caption / label line(s)
    y0, y1 = int(bands[0][0]), int(bands[-1][-1]) + 1
    cols = np.flatnonzero(ink[y0:y1].any(axis=0))
    return int(cols[0]), y0, int(cols[-1]) + 1, y1


def prepare_sketch_gray(path: str | Path, size: int = 512) -> np.ndarray:
    """Clean square sketch: label removed, garment centred on white, aspect ratio kept (no stretching)."""
    gray = read_gray(path)
    x0, y0, x1, y1 = garment_bbox(gray)
    crop = gray[y0:y1, x0:x1]
    side = int(max(crop.shape) * (1 + 2 * PAD_FRACTION))
    canvas = np.full((side, side), 255, dtype=np.uint8)
    top = (side - crop.shape[0]) // 2
    left = (side - crop.shape[1]) // 2
    canvas[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def prepare_sketch(path: str | Path, size: int = 512) -> Image.Image:
    """RGB PIL version of `prepare_sketch_gray` (black lines on white)."""
    return Image.fromarray(prepare_sketch_gray(path, size)).convert("RGB")


def canny_control_image(
    path: str | Path,
    size: int = 512,
    low_threshold: int = CANNY_LOW_THRESHOLD,
    high_threshold: int = CANNY_HIGH_THRESHOLD,
) -> Image.Image:
    """Canny edge map (white edges on black), the input format the Canny ControlNets were trained on."""
    edges = cv2.Canny(prepare_sketch_gray(path, size), low_threshold, high_threshold)
    return Image.fromarray(edges).convert("RGB")


if __name__ == "__main__":
    # ponytail: self-check on a synthetic CMYK-free sketch: box garment + small label below it.
    import tempfile

    img = np.full((400, 300), 255, np.uint8)
    cv2.rectangle(img, (100, 50), (200, 250), 0, 3)       # garment
    cv2.putText(img, "Dress", (120, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)  # label
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "s.png"
        cv2.imwrite(str(p), img)
        x0, y0, x1, y1 = garment_bbox(read_gray(p))
        assert y1 < 300, f"label not excluded: bbox {(x0, y0, x1, y1)}"
        out = prepare_sketch_gray(p, 128)
        assert out.shape == (128, 128) and out[0, 0] == 255
        edges = np.asarray(canny_control_image(p, 128))
        assert edges[0, 0, 0] == 0 and edges.max() == 255
    print("sketch.py self-check ok")
