# Experiments

Four steps; only step 2 needs a GPU.

| Step | Command | Where |
|---|---|---|
| 1. Prompts (once) | `python experiments/build_prompts.py` | local, needs Gemini key |
| 2. Images | `python experiments/run_experiment.py --grid pilot` then `--grid all` | GPU machine, see `RUN_ON_GPU.md` |
| 3. Metrics | `python experiments/evaluate.py` | any machine (CPU is fine) |
| 4. Tables + statistics | `python experiments/analyze.py` | any machine |

## Grid (1701 images: 21 x 3 strategies x 3 backbones x 3 ControlNet scales x 3 seeds)

- **main**: 21 sketches × prompt strategy {direct, rule_based, llm} × backbone {sd_v1_5, ssd_1b, sdxl}
  × ControlNet 1.0 × seeds {42, 43, 44}; 20 steps, CFG 7.5, UniPC scheduler.
- **ablation**: ControlNet {0.0 (off), 0.5} × 3 strategies × 3 backbones × 21 sketches, seeds 42/43/44
  (ControlNet 1.0 comes from the main grid).

Prompts are generated once per sketch and strategy (`datasets/manifests/prompts.json`) and reused for every
backbone and seed. All strategies share the same style prefix, so only the Kansei wording differs.

## Metrics (`metrics.csv`)

| Metric | Meaning | Better |
|---|---|---|
| `silhouette_iou` | overlap of filled garment shapes, sketch vs render | higher |
| `boundary_f1` | edge pixels matched within 3 px (precision/recall also stored) | higher |
| `chamfer_px` | mean distance between edge sets, px at 512 | lower |
| `edge_iou` | exact edge overlap (the original "Sketch IoU"; kept to explain its low values) | higher |
| `clip_kansei` | CLIP ViT-L/14 cosine to the target Kansei profile text (same text for all strategies) | higher |
| `kansei_margin` | target-profile cosine minus mean of the other profiles | > 0 |
| `kansei_correct` | target profile ranked first among 3 (chance = 0.33) | higher |

Latency (`diffusion_seconds`) is per image with a warm model; peak VRAM and CPU offload are logged per run,
and GPU/software versions in `environment_*.json`.

## Statistics (`analysis/`)

Seeds are averaged within each sketch (unit = sketch, n = 21). Means with 95% percentile-bootstrap CIs;
Friedman test across conditions with Kendall's W; pairwise Wilcoxon signed-rank with Holm correction and
rank-biserial r. `tables.md` collects every table.

`results_smoke_cpu/` is a CPU smoke test (SD 1.5, 4 steps, 2 sketches) used to validate the pipeline; not for the paper.
