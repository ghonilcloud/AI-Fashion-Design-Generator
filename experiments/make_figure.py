"""Paper figure: one sketch under every condition (rows = backbones, columns = ControlNet scale x prompt strategy).

Needs `pip install pymupdf`.

    python experiments/make_figure.py --sketch Skirt-21 --out ../paper/ieee_template/figures/examples.pdf
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
import pymupdf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.sketch import prepare_sketch  # noqa: E402
from experiments.build_prompts import read_manifest  # noqa: E402

BACKBONES = {"sd_v1_5": "SD 1.5", "ssd_1b": "SSD-1B", "sdxl": "SDXL"}
STRATEGIES = {"direct": "Direct", "rule_based": "Rule-based", "llm": "LLM"}
SCALES = {0.0: "No ControlNet (scale 0)", 0.5: "ControlNet scale 0.5", 1.0: "ControlNet scale 1.0"}
WIDTH, LEFT, TOP, GAP = 516.0, 13.0, 22.0, 6.0  # points; 516 = IEEE two-column text width
TILE = (WIDTH - LEFT - 3 * GAP) / 10
TILE_PX = 300  # about 430 dpi in print
FONT = Path("C:/Windows/Fonts/times.ttf")  # a font file, so it gets embedded (IEEE rejects PDFs with unembedded fonts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sketch", required=True)
    parser.add_argument("--results", default="experiments/results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = PROJECT_ROOT / args.results
    runs = pd.read_csv(results / "raw_results.csv")
    runs = runs[(runs["sketch_id"] == args.sketch) & (runs["seed"] == args.seed) & (runs["status"] == "ok")]
    runs = runs.set_index(["model_key", "controlnet_conditioning_scale", "prompt_strategy"])["generated_image_path"]
    sketch_path = next(PROJECT_ROOT / r["sketch_path"] for r in read_manifest() if r["sketch_id"] == args.sketch)

    doc = pymupdf.open()
    page = doc.new_page(width=WIDTH, height=TOP + 3 * TILE)
    page.insert_font(fontname="times", fontfile=str(FONT))
    font = pymupdf.Font(fontfile=str(FONT))

    def draw(image: Image.Image, x: float, row: int) -> None:
        buffer = io.BytesIO()
        image.convert("RGB").resize((TILE_PX, TILE_PX), Image.Resampling.LANCZOS).save(buffer, "JPEG", quality=92)
        y = TOP + row * TILE
        page.insert_image(pymupdf.Rect(x, y, x + TILE - 1, y + TILE - 1), stream=buffer.getvalue())

    def label(text: str, x: float, y: float, size: float, rotate: int = 0) -> None:
        """Text centred on x (or on y when rotated), in Times."""
        half = font.text_length(text, size) / 2
        page.insert_text((x, y + half) if rotate else (x - half, y), text, fontname="times", fontsize=size, rotate=rotate)

    draw(prepare_sketch(sketch_path, TILE_PX), LEFT, 1)
    label("Input sketch", LEFT + TILE / 2, TOP + TILE - 2, 7.5)
    for row, (model, name) in enumerate(BACKBONES.items()):
        label(name, 9, TOP + (row + 0.5) * TILE, 8, rotate=90)
        for i, (scale, scale_name) in enumerate(SCALES.items()):
            x0 = LEFT + TILE + GAP + i * (3 * TILE + GAP)
            if row == 0:
                label(scale_name, x0 + 1.5 * TILE, 8, 8)
            for j, (strategy, strategy_name) in enumerate(STRATEGIES.items()):
                if row == 0:
                    label(strategy_name, x0 + (j + 0.5) * TILE, 18, 7.5)
                draw(Image.open(results / "images" / Path(runs.loc[(model, scale, strategy)]).name), x0 + j * TILE, row)
    doc.subset_fonts()
    doc.save(args.out, deflate=True, garbage=3)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
