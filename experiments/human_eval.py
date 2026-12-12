"""Human evaluation: build the rating-form images, then analyse the Google Form ratings.

    python experiments/human_eval.py build
    python experiments/human_eval.py analyze --responses responses.csv

build   -> <results>/human_eval/S01.png .. S14.png, key.csv (hidden answer key), form_items.md
analyze -> <results>/human_eval/ratings.csv, analysis.md

Each set shows one sketch and designs A, B, C: one per backbone, in shuffled order, all at the same ControlNet scale
and seed 42. The three prompt strategies rotate over the backbones, so every set also holds each strategy once.
7 sketches (one per Kansei profile) x ControlNet 0.5 and 1.0 = 14 sets, 42 images. Each sketch appears once in the
first half and once in the second, half of them at 0.5 first, so that ControlNet scale is not mixed up with fatigue.
Raters score every design from 1 to 5: Q1 (expresses the target feelings), Q2 (keeps the sketch's shape).
Q3 at the end rates the usefulness of such designs. Form text: paper/human_eval/form_questions.md (outside the repo).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.sketch import prepare_sketch  # noqa: E402
from experiments.analyze import MODEL_ORDER, STRATEGY_ORDER, bootstrap_ci, compare_conditions, to_md  # noqa: E402
from experiments.build_prompts import MANIFEST  # noqa: E402

SCALES = [0.5, 1.0]
IMAGE_SEED = 42
LETTERS = ["A", "B", "C"]
PANEL, GAP, LABEL_H = 320, 12, 44
QCOL = re.compile(r"^(Q[12]) \((S\d\d)\).*\[([ABC])\]\s*$")  # grid export: "Q1 (S01): question text [A]"
METRIC_FOR = {"Q1": "kansei_margin", "Q2": "boundary_f1"}
SCALE = "controlnet_conditioning_scale"
FACTORS = {"prompt_strategy": STRATEGY_ORDER, "model_key": MODEL_ORDER, SCALE: SCALES}


def design_sets(manifest: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One row per rated image: set, letter and its hidden condition. Depends only on the manifest and the seed."""
    rng = np.random.default_rng(seed)
    used: dict[str, int] = {}
    sketches = []
    for _, group in manifest.groupby("kansei_profile"):  # one sketch per profile, from the least used garment category
        group = group.iloc[rng.permutation(len(group))]
        pick = min(group.itertuples(), key=lambda r: used.get(r.category, 0))
        used[pick.category] = used.get(pick.category, 0) + 1
        sketches.append((pick.sketch_id, pick.kansei_profile))
    sketches = [sketches[i] for i in rng.permutation(len(sketches))]

    rows = []
    for half in (0, 1):
        for i, (sketch_id, profile) in enumerate(sketches):
            scale_idx = (i + half) % 2
            rotation = i + scale_idx  # a different backbone-strategy pairing at each scale
            order = rng.permutation(len(MODEL_ORDER))
            for letter, m in zip(LETTERS, order):
                rows.append({"set": f"S{half * len(sketches) + i + 1:02d}", "letter": letter, "sketch_id": sketch_id,
                             "kansei_profile": profile, "model_key": MODEL_ORDER[m],
                             "prompt_strategy": STRATEGY_ORDER[(m + rotation) % 3], SCALE: SCALES[scale_idx]})
    return pd.DataFrame(rows)


def composite(sketch_path: Path, design_paths: list[Path]) -> Image.Image:
    """Sketch | A | B | C, labelled, on white."""
    panels = [prepare_sketch(sketch_path, PANEL)] + [Image.open(p).convert("RGB").resize((PANEL, PANEL)) for p in design_paths]
    sheet = Image.new("RGB", (len(panels) * (PANEL + GAP) + GAP, PANEL + LABEL_H + GAP), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=30)
    for i, (panel, label) in enumerate(zip(panels, ["Sketch", *LETTERS])):
        x = GAP + i * (PANEL + GAP)
        sheet.paste(panel, (x, LABEL_H))
        draw.text((x + PANEL // 2, LABEL_H // 2), label, fill="black", font=font, anchor="mm")
    return sheet


def form_items(key: pd.DataFrame, manifest: pd.DataFrame) -> str:
    lines = ["# Form sections, in order\n"]
    info = manifest.set_index("sketch_id")
    for code, rows in key.groupby("set"):
        tones, words = (info.at[rows["sketch_id"].iloc[0], c].replace(";", ", ").lower() for c in ("tones", "kansei_words"))
        lines.append(f"- **{code} — Target feelings: {tones.capitalize()} — {words}** — image `{code}.png`")
    return "\n".join(lines) + "\n"


def build(results: Path, seed: int) -> None:
    manifest = pd.read_csv(MANIFEST)
    key = design_sets(manifest, seed)
    raw = pd.read_csv(results / "raw_results.csv")
    raw = raw[(raw["status"] == "ok") & (raw["seed"] == IMAGE_SEED)].drop_duplicates("run_id", keep="last")
    key = key.merge(raw[["sketch_id", "model_key", "prompt_strategy", SCALE, "run_id", "generated_image_path"]],
                    on=["sketch_id", "model_key", "prompt_strategy", SCALE], how="left", validate="one_to_one")
    missing = key[key["run_id"].isna()]
    if not missing.empty:
        sys.exit(f"{len(missing)} of {len(key)} images are not in the results, e.g. {missing.iloc[0].to_dict()}")

    out = results / "human_eval"
    out.mkdir(exist_ok=True)
    paths = manifest.set_index("sketch_id")["sketch_path"]
    for code, rows in key.groupby("set"):
        designs = [results / "images" / Path(p).name for p in rows["generated_image_path"]]
        composite(PROJECT_ROOT / paths[rows["sketch_id"].iloc[0]], designs).save(out / f"{code}.png")
    key.drop(columns="generated_image_path").to_csv(out / "key.csv", index=False)
    (out / "form_items.md").write_text(form_items(key, manifest), encoding="utf-8")
    print(f"{key['set'].nunique()} sets, {len(key)} images -> {out}")


def krippendorff_interval(units: list[list[float]]) -> float:
    """Krippendorff's alpha with the interval (squared) difference; each unit is the list of scores one image got."""
    units = [np.asarray(u, float) for u in units if len(u) > 1]
    if not units:
        return float("nan")
    values = np.concatenate(units)
    n = len(values)
    pairs = lambda v: ((v[:, None] - v[None, :]) ** 2).sum()  # over ordered pairs
    expected = pairs(values) / (n * (n - 1))
    observed = sum(pairs(u) / (len(u) - 1) for u in units) / n
    return float("nan") if expected == 0 else float(1 - observed / expected)


def read_ratings(resp: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    group_col = next((c for c in resp.columns if "describes you" in c.lower()), None)
    rows = []
    for col in resp.columns:
        m = QCOL.match(col.strip())
        if not m:
            continue
        question, code, letter = m.groups()
        for rater, answer in resp[col].items():
            score = re.match(r"[1-5]", str(answer).strip())
            if score:
                group = str(resp.at[rater, group_col]) if group_col else ""
                rows.append({"rater": rater, "fashion_rater": group.lower().startswith("fashion design"),
                             "question": question, "set": code, "letter": letter, "rating": int(score[0])})
    if not rows:
        sys.exit("No ratings found: grid titles must start with 'Q1 (S01)' / 'Q2 (S01)' and have rows A, B, C.")
    return pd.DataFrame(rows).merge(key, on=["set", "letter"], validate="many_to_one")


def per_image(ratings: pd.DataFrame) -> pd.DataFrame:
    """Mean over raters -> one row per image with columns Q1 and Q2."""
    index = ["sketch_id", "run_id", *FACTORS]
    return ratings.pivot_table(index=index, columns="question", values="rating", aggfunc="mean").reset_index()


def rating_summary(ratings: pd.DataFrame) -> list[str]:
    images = per_image(ratings)
    lines = []
    for q in ("Q1", "Q2"):
        r = ratings[ratings["question"] == q]
        alpha = krippendorff_interval(r.groupby(["set", "letter"])["rating"].apply(list).tolist())
        lines.append(f"- **{q}**: mean {r['rating'].mean():.2f} (SD {r['rating'].std():.2f}), {r['rater'].nunique()} raters, "
                     f"{len(r)} ratings; Krippendorff alpha (interval) = {alpha:.2f}")
        for factor, levels in FACTORS.items():
            cells = []
            for level in levels:
                v = images[images[factor] == level].groupby("sketch_id")[q].mean().to_numpy()
                lo, hi = bootstrap_ci(v)
                cells.append(f"{level} {v.mean():.2f} [{lo:.2f}, {hi:.2f}]")
            lines.append(f"  - {factor}: " + ", ".join(cells))
    return lines


def analyze(results: Path, responses: Path) -> None:
    out = results / "human_eval"
    resp = pd.read_csv(responses)
    ratings = read_ratings(resp, pd.read_csv(out / "key.csv"))
    ratings.to_csv(out / "ratings.csv", index=False)
    md = ["# Human evaluation (generated by experiments/human_eval.py)\n",
          "Ratings 1-5. Means over sketches (n = 7) [95% bootstrap CI].\n", "## All raters\n", *rating_summary(ratings), ""]
    for name, part in (("Fashion-design raters", ratings[ratings["fashion_rater"]]), ("Other raters", ratings[~ratings["fashion_rater"]])):
        if not part.empty:
            md += [f"## {name}\n", *rating_summary(part), ""]

    images = per_image(ratings)
    md.append("## Tests (raters averaged per image, blocks = sketches)\n")
    for factor, levels in FACTORS.items():
        md += [to_md(compare_conditions(images, factor, levels, ["sketch_id"], metrics=["Q1", "Q2"])), ""]

    useful = next((c for c in resp.columns if c.strip().startswith("Q3")), None)
    if useful:
        score = pd.to_numeric(resp[useful], errors="coerce").dropna()
        md.append(f"## Q3 usefulness\n\nmean {score.mean():.2f}, median {score.median():g}, range {score.min():g}-{score.max():g}, n = {len(score)} raters\n")

    if (results / "metrics.csv").exists():
        both = images.merge(pd.read_csv(results / "metrics.csv")[["run_id", *METRIC_FOR.values()]], on="run_id", validate="one_to_one")
        md.append("## Agreement with automatic metrics (Spearman over images)\n")
        for q, metric in METRIC_FOR.items():
            rho = stats.spearmanr(both[q], both[metric])
            md.append(f"- {q} vs {metric}: rho = {rho.statistic:.2f}, p = {rho.pvalue:.3g} (n = {len(both)} images)")

    (out / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "analyze"])
    parser.add_argument("--results", default="experiments/results")
    parser.add_argument("--seed", type=int, default=0, help="random seed for sketch choice and A/B/C order (build)")
    parser.add_argument("--responses", help="Google Forms CSV export (analyze)")
    args = parser.parse_args()
    results = PROJECT_ROOT / args.results
    if args.command == "build":
        build(results, args.seed)
    else:
        analyze(results, Path(args.responses))


if __name__ == "__main__":
    main()
