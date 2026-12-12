"""Generate the paper's image grid on a GPU machine (Kaggle, a laptop, RunPod...).

Only generates images and timing. Metrics are computed afterwards on any machine.
Prompts come from datasets/manifests/prompts.json (made by build_prompts.py), so no Gemini key is needed here.

    python experiments/run_experiment.py --grid pilot     # 2 sketches, every condition, quick check
    python experiments/run_experiment.py --grid all       # main + ablation (resumable: finished runs are skipped)

Grids:
    main      21 sketches x {direct, rule_based, llm} x {sd_v1_5, ssd_1b, sdxl} x ControlNet 1.0 x seeds {42,43,44}
    ablation  21 sketches x {direct, rule_based, llm} x {sd_v1_5, ssd_1b, sdxl} x ControlNet {0.0 (off), 0.5} x seeds {42,43,44}
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.build_prompts import PROMPTS_JSON, read_manifest  # noqa: E402

STRATEGIES = ["direct", "rule_based", "llm"]
MODELS = ["sd_v1_5", "ssd_1b", "sdxl"]
STEPS = 20
CFG = 7.5
GRIDS = {
    "main": dict(models=MODELS, cnet=[1.0], seeds=[42, 43, 44]),
    "ablation": dict(models=MODELS, cnet=[0.0, 0.5], seeds=[42, 43, 44]),
}

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
RAW_CSV = RESULTS_DIR / "raw_results.csv"
IMAGES_DIR = RESULTS_DIR / "images"
CSV_FIELDS = [
    "run_id", "status", "grid", "sketch_id", "category", "kansei_profile", "prompt_strategy", "model_key",
    "base_model", "controlnet_model", "image_size", "num_inference_steps", "guidance_scale",
    "controlnet_conditioning_scale", "seed", "generated_image_path", "diffusion_seconds", "peak_vram_gb",
    "cpu_offload", "timestamp", "error",
]


def build_runs(grid_names: list[str], sketches: list[dict[str, str]]) -> list[dict[str, Any]]:
    runs = []
    for grid in grid_names:
        cfg = GRIDS[grid]
        for model, sketch, strategy, cnet, seed in product(cfg["models"], sketches, STRATEGIES, cfg["cnet"], cfg["seeds"]):
            run_id = f"{sketch['sketch_id']}__{strategy}__{model}__cnet{cnet}__seed{seed}"
            runs.append(dict(run_id=run_id, grid=grid, sketch=sketch, strategy=strategy, model=model, cnet=cnet, seed=seed))
    # Model-major order: each model is loaded once (and fits on small GPUs). Then by seed, so a run that is cut
    # short still leaves complete seeds.
    return sorted(runs, key=lambda r: (MODELS.index(r["model"]), r["seed"]))


def environment_info() -> dict[str, Any]:
    import diffusers
    import torch
    import transformers

    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "gpu": None,
        "gpu_vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_vram_gb=round(props.total_memory / 1024**3, 1))
    return info


def done_run_ids() -> set[str]:
    if not RAW_CSV.exists():
        return set()
    with RAW_CSV.open(newline="", encoding="utf-8") as handle:
        return {row["run_id"] for row in csv.DictReader(handle) if row["status"] == "ok"}


def append_row(row: dict[str, Any]) -> None:
    new = not RAW_CSV.exists()
    with RAW_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in CSV_FIELDS})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=["pilot", "main", "ablation", "all"], default="pilot")
    parser.add_argument("--models", default=",".join(MODELS), help="comma list, to split work across sessions")
    parser.add_argument("--device", default=None, help="cuda (default when available) or cpu")
    parser.add_argument("--steps", type=int, default=STEPS, help="override only for smoke tests")
    args = parser.parse_args()

    import torch

    from backend.app.image_generator import clear_pipeline_cache, generate_fashion_design, resolve_model_config

    sketches = read_manifest()
    prompts = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))["prompts"]
    grid_names = ["main", "ablation"] if args.grid in ("all", "pilot") else [args.grid]
    if args.grid == "pilot":
        sketches = [s for s in sketches if s["sketch_id"] in ("Jacket-06", "Skirt-21")]
    wanted_models = set(args.models.split(","))
    runs = [r for r in build_runs(grid_names, sketches) if r["model"] in wanted_models]
    if args.grid == "pilot":
        runs = [r for r in runs if r["seed"] == 42]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    env = environment_info()
    (RESULTS_DIR / f"environment_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(env, indent=2))
    print(f"Environment: {env}")

    finished = done_run_ids()
    todo = [r for r in runs if r["run_id"] not in finished]
    print(f"{len(runs)} runs in grid, {len(runs) - len(todo)} already done, {len(todo)} to go.")

    current_model = None
    for i, run in enumerate(todo, 1):
        sketch = run["sketch"]
        sketch_path = PROJECT_ROOT / sketch["sketch_path"]
        kwargs = dict(
            sketch_path=sketch_path,
            prompt=prompts[sketch["sketch_id"]][run["strategy"]],
            output_path=IMAGES_DIR,
            model_key=run["model"],
            num_inference_steps=args.steps,
            guidance_scale=CFG,
            controlnet_conditioning_scale=run["cnet"],
            seed=run["seed"],
            prompt_strategy=run["strategy"],
            sketch_id=sketch["sketch_id"],
            device=args.device,
        )
        if run["model"] != current_model:
            clear_pipeline_cache()
            current_model = run["model"]
            print(f"Loading {current_model} and warming up (not timed)...")
            generate_fashion_design(**{**kwargs, "num_inference_steps": 2, "output_path": RESULTS_DIR / "warmup"})

        row = dict(
            run_id=run["run_id"], grid=run["grid"], sketch_id=sketch["sketch_id"], category=sketch["category"],
            kansei_profile=sketch["kansei_profile"], prompt_strategy=run["strategy"], model_key=run["model"],
            num_inference_steps=args.steps, guidance_scale=CFG, controlnet_conditioning_scale=run["cnet"],
            seed=run["seed"], timestamp=datetime.now().isoformat(timespec="seconds"),
            **{k: resolve_model_config(run["model"])[k] for k in ("base_model", "controlnet_model", "image_size")},
        )
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            meta = generate_fashion_design(**kwargs)  # returns after the image is decoded to CPU, so GPU work is done
            row["diffusion_seconds"] = round(time.perf_counter() - start, 3)
            row["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
            row.update(status="ok", generated_image_path=Path(meta["output_path"]).relative_to(PROJECT_ROOT).as_posix(),
                       cpu_offload=meta["cpu_offload"])
            print(f"[{i}/{len(todo)}] {run['run_id']}  {row['diffusion_seconds']} s")
        except Exception as exc:  # keep going; failed runs are retried on the next invocation
            row.update(status="error", error=str(exc)[:500])
            print(f"[{i}/{len(todo)}] FAILED {run['run_id']}: {exc}")
        append_row(row)

    print("Done.")


if __name__ == "__main__":
    main()
