"""Structural fidelity between the input sketch and a generated render.

All comparisons happen on the same 512x512 square frame that ControlNet received
(`backend.app.sketch.prepare_sketch_gray`), so sketch and render are pixel-aligned.

- silhouette_iou   IoU of the filled garment shapes (higher = better; 1 = identical outline)
- boundary_f1      F1 of edge pixels matched within `tolerance_px` (higher = better). Tolerant to the
                   1-3 px shifts that exact edge overlap punishes.
- chamfer_px       symmetric mean distance between the two edge sets, in pixels at 512 px (lower = better)
- edge_iou         exact edge-pixel overlap, the paper's original "Sketch IoU" (kept to explain its near-zero values)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.app.sketch import CANNY_HIGH_THRESHOLD, CANNY_LOW_THRESHOLD, INK_THRESHOLD, prepare_sketch_gray

SIZE = 512
TOLERANCE_PX = 3
# Renders use half the sketch thresholds: garment and background are often close in colour, and at 100/200 the
# outline breaks. Lower values (30/60, 20/40) start to pick up background texture.
RENDER_CANNY = (CANNY_LOW_THRESHOLD // 2, CANNY_HIGH_THRESHOLD // 2)


def _fill_outer(mask: np.ndarray) -> np.ndarray:
    """Close gaps, then fill everything inside the outer contours.

    An outline with a gap fills to almost nothing, so the closing kernel grows until the fill covers
    clearly more than the outline itself (a render's shoulder line can break for ~10 px).
    """
    for k in (7, 15, 31):
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(closed)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        if filled.sum() > 2 * closed.sum():  # interior got filled
            break
    return filled.astype(bool)


def sketch_silhouette(sketch_gray: np.ndarray) -> np.ndarray:
    return _fill_outer(sketch_gray < INK_THRESHOLD)


def render_silhouette(render_rgb: np.ndarray) -> np.ndarray:
    """Garment mask of a render: fill the outer contour of its (texture-blurred) edges.

    Edge-based rather than colour-based: generated backgrounds often have smooth vignettes, which
    produce no edges but would pass a colour-distance threshold.
    """
    edges = _render_edges(render_rgb)
    mask = _fill_outer(cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # ponytail: keep components >= 5% of the largest one; drops specks, keeps multi-part garments.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= 0.05 * areas.max())
    return np.isin(labels, keep)


def _sketch_edges(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(gray, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD) > 0


def _render_edges(rgb: np.ndarray) -> np.ndarray:
    """Edges found in any colour channel (greyscale hides a garment that is as bright as its background)."""
    blurred = cv2.GaussianBlur(rgb, (5, 5), 0)  # suppress fabric texture
    return np.any([cv2.Canny(channel, *RENDER_CANNY) > 0 for channel in cv2.split(blurred)], axis=0)


def _distance_to(edges: np.ndarray) -> np.ndarray:
    """Per-pixel distance to the nearest edge pixel."""
    if not edges.any():
        return np.full(edges.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)


def compare(sketch_gray: np.ndarray, render_rgb: np.ndarray, tolerance_px: int = TOLERANCE_PX) -> dict[str, float]:
    """All structural metrics for one aligned sketch/render pair (both SIZE x SIZE)."""
    s_mask, r_mask = sketch_silhouette(sketch_gray), render_silhouette(render_rgb)
    union = np.logical_or(s_mask, r_mask).sum()
    s_edges = _sketch_edges(sketch_gray)
    r_edges = _render_edges(render_rgb)

    d_to_sketch, d_to_render = _distance_to(s_edges), _distance_to(r_edges)
    precision = float((d_to_sketch[r_edges] <= tolerance_px).mean()) if r_edges.any() else 0.0
    recall = float((d_to_render[s_edges] <= tolerance_px).mean()) if s_edges.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    chamfer = (
        float((d_to_sketch[r_edges].mean() + d_to_render[s_edges].mean()) / 2)
        if r_edges.any() and s_edges.any() else float("nan")
    )
    edge_union = np.logical_or(s_edges, r_edges).sum()
    return {
        "silhouette_iou": float(np.logical_and(s_mask, r_mask).sum() / union) if union else 0.0,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "chamfer_px": chamfer,
        "edge_iou": float(np.logical_and(s_edges, r_edges).sum() / edge_union) if edge_union else 0.0,
    }


def structural_metrics(sketch_path: str | Path, render_path: str | Path) -> dict[str, float]:
    sketch = prepare_sketch_gray(sketch_path, SIZE)
    render = np.asarray(Image.open(render_path).convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS))
    return compare(sketch, render)
