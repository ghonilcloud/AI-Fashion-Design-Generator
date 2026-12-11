# AI Fashion Design Generator

AI Fashion Design Generator is a research prototype for emotionally descriptive CAD-style fashion generation. It combines Kansei descriptors, LLM-based prompt generation, deterministic rule-based prompt baselines, and sketch-guided diffusion models to turn flat garment sketches into styled fashion concept renders.

The project supports both an interactive FastAPI/frontend demo and a reproducible experiment workflow for paper results.

## Project Overview

The pipeline is:

1. A user or experiment runner provides a CAD-style fashion sketch.
2. The design intent is described through tone labels and Kansei descriptors.
3. A prompt is generated using either:
   - `direct`: the user's keywords only (baseline).
   - `rule_based`: a deterministic template creates a non-LLM baseline prompt.
   - `llm`: Gemini expands the descriptors and sketch context into an image prompt.
4. Stable Diffusion + ControlNet generates a sketch-guided fashion image.
5. Experiments evaluate structural fidelity (silhouette IoU, boundary F1, Chamfer), CLIP Kansei alignment, latency, and peak VRAM.

Supported model keys:

- `sd_v1_5`
- `sdxl`
- `ssd_1b`

## Setup

Use Python 3.11 or newer.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install required packages:

```bash
pip install -r requirements.txt
```

Required environment variables:

```env
GEMINI_API_KEY=your_gemini_api_key_here
HUGGINGFACE_TOKEN=your_huggingface_token_here
```

`GEMINI_API_KEY` is required for LLM prompt generation. `HUGGINGFACE_TOKEN` is used for downloading diffusion and ControlNet model weights when needed.

## Dataset Format

Place CAD sketch images in a folder such as:

```text
datasets/cad_sketches/
  sketch_001.png
  sketch_002.png
```

Supported image extensions for experiments:

```text
.png, .jpg, .jpeg, .webp, .bmp
```

## Running A Single Generation

### CLI

Run the interactive CLI:

```bash
python tools/generate_design.py datasets/cad_sketches/sketch_001.png
```

The CLI asks for tones, Kansei words, and prompt strategy, then generates an image using the default generation settings.

Optional generation settings can be passed as flags:

```bash
python tools/generate_design.py datasets/cad_sketches/sketch_001.png --model-key sdxl --num-inference-steps 20 --guidance-scale 7.5 --controlnet-conditioning-scale 0.75 --seed 42
```

### Web App

Start the backend and frontend:

```bash
python start_server.py
```

Open:

```text
http://localhost:8000
```

The frontend supports simple generation by default and optional Advanced Settings for prompt strategy, model, inference steps, CFG scale, ControlNet scale, and seed.

### API

Health check:

```bash
curl http://localhost:8000/health
```

Generate one design:

```bash
curl -X POST http://localhost:8000/api/generate-design \
  -F "image=@datasets/cad_sketches/sketch_001.png" \
  -F "kansei_text=Fashion design based on selected tones and Kansei words" \
  -F "tones=Elegant" \
  -F "kansei_words=Airy" \
  -F "prompt_strategy=llm" \
  -F "model_key=sd_v1_5" \
  -F "num_inference_steps=20" \
  -F "guidance_scale=7.5" \
  -F "controlnet_conditioning_scale=1.0" \
  -F "seed=42"
```

## Running the Paper Experiments

See `experiments/README.md` for the grid, metrics and statistics, and `RUN_ON_GPU.md` for running the image
generation on Kaggle or an NVIDIA laptop. In short:

```bash
python experiments/build_prompts.py            # local, Gemini key; caches all prompts
python tools/make_gpu_package.py               # zip for the GPU machine (no secrets)
python experiments/run_experiment.py --grid all  # on the GPU machine
python experiments/evaluate.py                 # metrics, CPU is fine
python experiments/analyze.py                  # tables + statistics -> experiments/results/analysis/
```

Sketches are loaded through `backend/app/sketch.py` (correct CMYK decoding, caption removal, aspect-preserving
padding) and passed to ControlNet as Canny edge maps.

## Docker

Docker support is included for deployment-oriented runs:

```bash
docker build -t ai-fashion-design-generator .
docker run -p 8000:8000 --gpus all ai-fashion-design-generator
```

## License

No license file is currently included. Add a `LICENSE` file before public redistribution or reuse.
