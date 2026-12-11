"""Zip exactly what a GPU machine needs (code, sketches, manifest, prompts). Never includes .env.

    python tools/make_gpu_package.py   ->  ../gpu_package.zip
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "gpu_package.zip"
INCLUDE = ["backend/__init__.py", "backend/app", "experiments", "datasets", "requirements.txt",
           "RUN_ON_GPU.md", "kaggle_run.ipynb"]
SKIP_PARTS = {"__pycache__", "results", "media", ".env"}

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for item in INCLUDE:
        path = ROOT / item
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for f in files:
            rel = f.relative_to(ROOT)
            if SKIP_PARTS.intersection(rel.parts) or any(part.startswith("results") for part in rel.parts) or f.name.startswith(".env"):
                continue
            zf.write(f, Path("project") / rel)
names = zipfile.ZipFile(OUT).namelist()
assert not any(".env" in n for n in names), "refusing: .env in package"
print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(names)} files)")
