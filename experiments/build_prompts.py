"""Generate every prompt ONCE per sketch and strategy, before any GPU run.

The GPU machine (Kaggle / friend's laptop) then needs no Gemini key, and every backbone and seed
receives the identical prompt for a given sketch and strategy.

    python experiments/build_prompts.py              # fills missing prompts
    python experiments/build_prompts.py --overwrite  # regenerates all LLM prompts
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import generator  # noqa: E402

MANIFEST = PROJECT_ROOT / "datasets" / "manifests" / "sketches_21.csv"
PROMPTS_JSON = PROJECT_ROOT / "datasets" / "manifests" / "prompts.json"


def read_manifest(path: Path = MANIFEST) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["tones_list"] = [t for t in row["tones"].split(";") if t]
        row["kansei_list"] = [k for k in row["kansei_words"].split(";") if k]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data = json.loads(PROMPTS_JSON.read_text(encoding="utf-8")) if PROMPTS_JSON.exists() else {"prompts": {}}
    data["meta"] = {
        "gemini_model": generator.GEMINI_MODEL,
        "gemini_temperature": generator.GEMINI_TEMPERATURE,
        "llm_max_words": generator.LLM_MAX_WORDS,
        "style_prefix": generator.STYLE_PREFIX,
        "accessed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    for row in read_manifest():
        entry = data["prompts"].setdefault(row["sketch_id"], {})
        sketch_path = PROJECT_ROOT / row["sketch_path"]
        common = dict(selected_tones=row["tones_list"], selected_kansei=row["kansei_list"], garment_type=row["garment_type"])
        entry["direct"] = generator.build_direct_prompt(**common)
        entry["rule_based"] = generator.build_rule_based_prompt(**common)
        instruction = generator.build_gemini_instruction(row["tones_list"], row["kansei_list"], garment_type=row["garment_type"])
        if entry.get("llm_instruction") == instruction and not args.overwrite:
            continue  # already generated with the current instruction
        for attempt in range(5):
            try:
                start = time.perf_counter()
                text = generator.call_gemini_for_prompt(instruction, sketch_path=sketch_path)
                break
            except Exception as exc:  # free-tier 429s: wait out the minute window
                if "429" not in str(exc) or attempt == 4:
                    raise
                print("rate limited, waiting 60 s")
                time.sleep(60)
        entry["llm_seconds"] = round(time.perf_counter() - start, 3)
        entry["llm_raw"] = text
        entry["llm_instruction"] = instruction
        entry["llm"] = generator.refine_for_image_model(text)
        print(f"{row['sketch_id']}: {len(text.split())} words, {entry['llm_seconds']} s")
        PROMPTS_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")  # save as we go
        time.sleep(4.5)  # ponytail: free tier allows 15 requests/min; drop the sleep on a paid key

    PROMPTS_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {PROMPTS_JSON}")


if __name__ == "__main__":
    main()
