# Datasets

`cad_sketches/` holds the 21 CAD-style flat sketches used in the paper (provided by the course lecturer).
They are A4 portrait CMYK JPEGs with a caption under the garment; always load them through
`backend/app/sketch.py`, which decodes CMYK correctly, removes the caption and pads to a square.

`manifests/sketches_21.csv` — one row per sketch:

```csv
sketch_id,sketch_path,category,garment_type,kansei_profile,tones,kansei_words
```

Each sketch has one target Kansei profile; profiles are assigned round-robin within category order (7 sketches each):

| Profile | Tones | Kansei words |
|---|---|---|
| P1 | Elegant; Minimalist | Airy; Fluid; Soft |
| P2 | Street; Futuristic | Structured; Geometric; Contrast |
| P3 | Romantic; Playful | Layered; Ornamental; Vibrant |

`manifests/prompts.json` — the direct, rule-based and LLM prompt for every sketch, plus the Gemini model,
temperature, instruction text and access date. Created by `experiments/build_prompts.py`.
