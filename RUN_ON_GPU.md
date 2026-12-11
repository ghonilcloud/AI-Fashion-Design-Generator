# Running the image grid on a GPU

The GPU machine only generates images. Prompts are already in `datasets/manifests/prompts.json`,
so **no API key is needed** and nothing is sent to Gemini. Metrics are computed later on the author's laptop.

What you get back: `experiments/results/` (images, `raw_results.csv`, `environment_*.json`).

- Pilot: 30 images, about 10 minutes on a T4 (most of it is model downloads, ~12 GB).
- Full grid: 693 images, about 3 hours on a T4, about 5–7 hours on an 8 GB laptop GPU.
- The run is **resumable**: if it stops, run the same command again and it skips finished images.
- Run the whole grid on **one** machine: the paper compares model speeds, which is only fair on the same GPU.

---

## Option A — Kaggle (free)

1. Sign in at kaggle.com. Verify your phone number (Settings → Phone verification); GPUs and Internet need it.
2. **Datasets → New Dataset** → upload `gpu_package.zip` → name it e.g. `fashion-kansei-gpu` → Create.
3. **Code → New Notebook** → File → **Import Notebook** → upload `kaggle_run.ipynb` (inside the zip, in `project/`).
4. In the notebook's right panel:
   - **Input → Add Input** → your dataset.
   - **Settings → Accelerator → GPU T4 x2**. **Internet → On**.
5. Run cells 1–4 one by one (the pilot). In **Output**, download `pilot.zip` and send it to Oneal.
6. When the pilot looks right: **Save Version → Save & Run All (Commit)**. This runs the full grid in the
   background (you can close the browser). When the version finishes, open it → **Output** → download `results.zip`.

Kaggle gives a weekly GPU quota (about 30 h) and a 12 h limit per run; this job needs about 3–4 h.

---

## Option B — a Windows laptop with an NVIDIA GPU (8 GB+ VRAM)

Check first: Task Manager → Performance → GPU shows an **NVIDIA** card with **Dedicated GPU memory ≥ 8 GB**
(6 GB works but SDXL becomes slow). Update the NVIDIA driver (GeForce Experience or nvidia.com).

1. Install **Python 3.11** from python.org (tick "Add python.exe to PATH").
2. Unzip `gpu_package.zip`, open PowerShell inside the `project` folder (Shift + right-click → Open PowerShell).
3. Create the environment and install (about 10 minutes, ~4 GB download):

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

4. Check the GPU is visible (must print `True` and the card name):

```powershell
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

   If it prints `False`, the torch install is CPU-only: re-run step 3's torch line, or pick the matching
   command at pytorch.org → Get Started (Windows, Pip, CUDA).

5. Pilot (send `experiments\results` to Oneal afterwards):

```powershell
.venv\Scripts\python experiments\run_experiment.py --grid pilot
```

6. Full grid (plug in the charger, set Windows power mode to Best performance, disable sleep):

```powershell
.venv\Scripts\python experiments\run_experiment.py --grid all
```

7. Zip `experiments\results` and send it back:

```powershell
Compress-Archive -Path experiments\results -DestinationPath results.zip
```

On GPUs under 12 GB, SDXL and SSD-1B run with CPU offload automatically (`cpu_offload` column = True);
that is slower but works, and it is recorded so the paper can report it.
