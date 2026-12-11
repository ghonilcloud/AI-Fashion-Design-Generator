"""Compute all image metrics for the generated grid (runs on CPU; no GPU needed).

    python experiments/evaluate.py [--results experiments/results]

Reads raw_results.csv, writes metrics.csv (one row per image: run info + metrics).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.build_prompts import read_manifest  # noqa: E402
from experiments.metrics.kansei import kansei_scores, profile_text  # noqa: E402
from experiments.metrics.structure import structural_metrics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="experiments/results")
    args = parser.parse_args()
    results = PROJECT_ROOT / args.results

    runs = pd.read_csv(results / "raw_results.csv")
    runs = runs[runs["status"] == "ok"].drop_duplicates("run_id", keep="last").reset_index(drop=True)
    sketches = {row["sketch_id"]: row for row in read_manifest()}
    profiles = {row["kansei_profile"]: profile_text(row["tones_list"], row["kansei_list"]) for row in sketches.values()}

    # Image paths are stored relative to the project root of the GPU machine; resolve them here.
    images = [results / "images" / Path(p).name for p in runs["generated_image_path"]]
    missing = [str(p) for p in images if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")

    print(f"Structure metrics for {len(runs)} images...")
    structure = [structural_metrics(PROJECT_ROOT / sketches[s]["sketch_path"], img)
                 for s, img in zip(runs["sketch_id"], images)]
    print("CLIP Kansei metrics...")
    kansei = kansei_scores(images, list(runs["kansei_profile"]), profiles)

    out = pd.concat([runs, pd.DataFrame(structure), pd.DataFrame(kansei)], axis=1)
    out.to_csv(results / "metrics.csv", index=False)
    print(f"Wrote {results / 'metrics.csv'}  ({len(out)} rows)")
    print("Kansei profile texts:", profiles)


if __name__ == "__main__":
    main()
