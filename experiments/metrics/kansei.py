"""Kansei alignment with CLIP, comparable across prompt strategies.

Every image is scored against the SAME garment-agnostic Kansei text for its target profile
(not against its own prompt, which differs per strategy and would make the comparison unfair).

- clip_kansei     cosine(image, target profile text). Absolute CLIP cosines sit in a narrow band (~0.15-0.35)
                  and are only meaningful relative to each other.
- kansei_margin   cosine(target) - mean cosine(other profiles). > 0 means the image is closer to its own
                  Kansei profile than to the alternatives; this is the interpretable quantity.
- kansei_correct  1 if the target profile has the highest cosine of all profiles (zero-shot; chance = 1/7).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

CLIP_MODEL = "openai/clip-vit-large-patch14"  # torchmetrics' default CLIPScore model


def profile_text(tones: list[str], kansei: list[str]) -> str:
    return f"a fashion design, {' and '.join(tones).lower()} style, {', '.join(kansei).lower()}"


@lru_cache(maxsize=1)
def _clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval(), CLIPProcessor.from_pretrained(CLIP_MODEL), device


def _normalize(x):
    x = getattr(x, "pooler_output", x)  # transformers >= 5 wraps the projected embeddings in an output object
    return x / x.norm(dim=-1, keepdim=True)


def kansei_scores(image_paths: list[str | Path], targets: list[str], profiles: dict[str, str]) -> list[dict[str, float]]:
    """Score images; `targets[i]` is the profile id of image i, `profiles` maps id -> text."""
    import torch
    from PIL import Image

    model, processor, device = _clip()
    ids = list(profiles)
    with torch.inference_mode():
        t = processor(text=[profiles[i] for i in ids], return_tensors="pt", padding=True).to(device)
        text = _normalize(model.get_text_features(**t))
        results = []
        for start in range(0, len(image_paths), 16):
            batch = [Image.open(p).convert("RGB") for p in image_paths[start : start + 16]]
            img = _normalize(model.get_image_features(**processor(images=batch, return_tensors="pt").to(device)))
            sims = (img @ text.T).cpu()
            for row, target in zip(sims, targets[start : start + 16]):
                j = ids.index(target)
                others = torch.cat([row[:j], row[j + 1 :]])
                results.append({
                    "clip_kansei": float(row[j]),
                    "kansei_margin": float(row[j] - others.mean()),
                    "kansei_correct": int(int(row.argmax()) == j),
                })
    return results
