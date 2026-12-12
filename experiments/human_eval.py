"""Human evaluation: build the forced-choice form images, then analyse the Google Form votes.

    python experiments/human_eval.py build --model sdxl
    python experiments/human_eval.py analyze --responses responses.csv

build   -> <results>/human_eval/S01.png .. S13.png, key.csv (hidden answer key), form_items.md
analyze -> <results>/human_eval/votes.csv, analysis.md

Each set shows the sketch and designs A, B, C (the three prompt strategies, shuffled per set) from one backbone,
ControlNet 1.0, seed 42. 12 sets (4 sketches per Kansei profile, spread over categories) + 1 repeated set with the
letters reshuffled. Raters answer Q1 (best expresses the target feelings) and Q2 (best keeps the sketch's shape).
Form text and design: paper/human_eval/form_questions.md (outside the repo).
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
from experiments.analyze import STRATEGY_ORDER, bootstrap_ci  # noqa: E402
from experiments.build_prompts import MANIFEST  # noqa: E402

SHOWN = {  # target feelings as written on the form
    "P1": "Elegant, minimalist — airy, fluid, soft",
    "P2": "Street, futuristic — structured, geometric, contrasting",
    "P3": "Romantic, playful — layered, ornamental, vibrant",
}
PER_PROFILE = 4
REPEAT_OF = 3  # the last set repeats set S03
PANEL, GAP, LABEL_H = 320, 12, 44
QCOL = re.compile(r"^(Q[12]) \((S\d\d)\)")  # form question titles start with "Q1 (S01)" / "Q2 (S01)"
METRIC_FOR = {"Q1": "kansei_margin", "Q2": "boundary_f1"}


def select_sketches(sets: pd.DataFrame, rng: np.random.Generator) -> list[str]:
    """PER_PROFILE sketches per Kansei profile, taking one per garment category in turn."""
    picked = []
    for _, prof in sets.groupby("kansei_profile"):
        groups = [sorted(g["sketch_id"]) for _, g in prof.groupby("category")]
        rng.shuffle(groups)
        round_robin = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
        picked += round_robin[:PER_PROFILE]
    return picked


def composite(sketch_path: Path, design_paths: list[Path]) -> Image.Image:
    """Sketch | A | B | C, labelled, on white."""
    panels = [prepare_sketch(sketch_path, PANEL)] + [Image.open(p).convert("RGB").resize((PANEL, PANEL)) for p in design_paths]
    sheet = Image.new("RGB", (len(panels) * (PANEL + GAP) + GAP, PANEL + LABEL_H + GAP), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=30)
    for i, (panel, label) in enumerate(zip(panels, ["Sketch", "A", "B", "C"])):
        x = GAP + i * (PANEL + GAP)
        sheet.paste(panel, (x, LABEL_H))
        draw.text((x + PANEL // 2, LABEL_H // 2), label, fill="black", font=font, anchor="mm")
    return sheet


def build(results: Path, model: str, seed: int) -> None:
    raw = pd.read_csv(results / "raw_results.csv")
    raw = raw[(raw["status"] == "ok") & (raw["model_key"] == model)
              & (raw["controlnet_conditioning_scale"] == 1.0) & (raw["seed"] == 42)]
    complete = raw.groupby("sketch_id").filter(lambda g: set(g["prompt_strategy"]) >= set(STRATEGY_ORDER))
    if complete.empty:
        sys.exit(f"No sketch has all three strategies for model {model} at ControlNet 1.0, seed 42.")
    rng = np.random.default_rng(seed)
    sketches = select_sketches(complete.drop_duplicates("sketch_id"), rng)
    rng.shuffle(sketches)
    order = sketches + sketches[REPEAT_OF - 1 : REPEAT_OF]
    sketch_paths = pd.read_csv(MANIFEST).set_index("sketch_id")["sketch_path"]

    out = results / "human_eval"
    out.mkdir(exist_ok=True)
    key, items = [], [f"# Form sections, in order ({model}, ControlNet 1.0, seed 42)\n"]
    for i, sid in enumerate(order, 1):
        code = f"S{i:02d}"
        rows = complete[complete["sketch_id"] == sid].set_index("prompt_strategy")
        letters = [str(s) for s in rng.permutation(STRATEGY_ORDER)]
        composite(PROJECT_ROOT / sketch_paths[sid], [PROJECT_ROOT / rows.loc[s, "generated_image_path"] for s in letters]).save(out / f"{code}.png")
        profile = rows["kansei_profile"].iloc[0]
        key.append({"set": code, "sketch_id": sid, "kansei_profile": profile, "model_key": model,
                    "A": letters[0], "B": letters[1], "C": letters[2],
                    "repeat_of": f"S{REPEAT_OF:02d}" if i > len(sketches) else ""})
        items.append(f"- **{code} — Target feelings: {SHOWN[profile]}** — image `{code}.png`")
    pd.DataFrame(key).to_csv(out / "key.csv", index=False)
    (out / "form_items.md").write_text("\n".join(items) + "\n", encoding="utf-8")
    print(f"{len(order)} sets ({len(sketches)} sketches, {len(order) - len(sketches)} repeated) -> {out}")


def krippendorff_nominal(units: list[list[str]]) -> float:
    """Krippendorff's alpha for nominal labels; each unit is the list of labels it received."""
    labels = sorted({v for u in units for v in u})
    idx = {v: i for i, v in enumerate(labels)}
    o = np.zeros((len(labels), len(labels)))  # coincidence matrix
    for u in units:
        for a in range(len(u)):
            for b in range(len(u)):
                if a != b:
                    o[idx[u[a]], idx[u[b]]] += 1 / (len(u) - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    expected = n**2 - (n_c**2).sum()  # sum over c != k of n_c * n_k
    return float("nan") if expected == 0 else float(1 - (n - 1) * (n - np.trace(o)) / expected)


def read_votes(responses: Path, key: pd.DataFrame) -> pd.DataFrame:
    resp = pd.read_csv(responses)
    group_col = next((c for c in resp.columns if "describes you" in c.lower()), None)
    rows = []
    for col in resp.columns:
        m = QCOL.match(col.strip())
        if not m:
            continue
        question, code = m.groups()
        for rater, answer in resp[col].items():
            if str(answer).strip() in ("A", "B", "C"):
                group = str(resp.at[rater, group_col]) if group_col else ""
                rows.append({"rater": rater, "fashion_rater": group.lower().startswith("fashion design"),
                             "question": question, "set": code, "sketch_id": key.at[code, "sketch_id"],
                             "strategy": key.at[code, str(answer).strip()], "repeat_of": key.at[code, "repeat_of"]})
    return pd.DataFrame(rows)


def shares_per_sketch(votes: pd.DataFrame) -> pd.DataFrame:
    """Sketch x strategy table of vote shares; a strategy nobody chose gets 0, not a missing column."""
    return pd.crosstab(votes["sketch_id"], votes["strategy"], normalize="index").reindex(columns=STRATEGY_ORDER, fill_value=0)


def vote_summary(votes: pd.DataFrame) -> list[str]:
    lines = []
    for q, v in votes.groupby("question"):
        per_sketch = shares_per_sketch(v)
        counts = v["strategy"].value_counts().reindex(STRATEGY_ORDER, fill_value=0)
        chi = stats.chisquare(counts)
        alpha = krippendorff_nominal(v.groupby("set")["strategy"].apply(list).tolist())
        shares = ", ".join(f"{s} {per_sketch[s].mean():.2f} [{lo:.2f}, {hi:.2f}]"
                           for s in STRATEGY_ORDER for lo, hi in [bootstrap_ci(per_sketch[s].to_numpy())])
        lines.append(f"- **{q}** ({len(v)} votes, {v['rater'].nunique()} raters): {shares}; "
                     f"chi2({len(STRATEGY_ORDER) - 1}) = {chi.statistic:.2f}, p = {chi.pvalue:.3g}; Krippendorff alpha = {alpha:.2f}")
    return lines


def analyze(results: Path, responses: Path) -> None:
    out = results / "human_eval"
    key = pd.read_csv(out / "key.csv", keep_default_na=False).set_index("set")
    votes = read_votes(responses, key)
    if votes.empty:
        sys.exit("No answers found: question titles must start with 'Q1 (S01)' / 'Q2 (S01)'.")
    votes.to_csv(out / "votes.csv", index=False)
    main = votes[votes["repeat_of"] == ""]

    md = ["# Human evaluation (generated by experiments/human_eval.py)\n",
          "Vote share per strategy, mean over sketches [95% bootstrap CI]; chi-square against equal shares.\n",
          "## All raters\n", *vote_summary(main), ""]
    for name, part in (("Fashion-design raters", main[main["fashion_rater"]]), ("Other raters", main[~main["fashion_rater"]])):
        if not part.empty:
            md += [f"## {name}\n", *vote_summary(part), ""]

    md.append("## Consistency (repeated set, same strategy chosen)\n")
    for _, rep in votes[votes["repeat_of"] != ""].groupby("set"):
        orig = votes[votes["set"] == rep["repeat_of"].iloc[0]]
        pairs = rep.merge(orig, on=["rater", "question"], suffixes=("_rep", "_orig"))
        for q, p in pairs.groupby("question"):
            md.append(f"- {q}: {(p['strategy_rep'] == p['strategy_orig']).mean():.2f} of {len(p)} raters")

    metrics_csv = results / "metrics.csv"
    if metrics_csv.exists():
        m = pd.read_csv(metrics_csv)
        m = m[(m["model_key"] == key["model_key"].iloc[0]) & (m["controlnet_conditioning_scale"] == 1.0) & (m["seed"] == 42)]
        md.append("\n## Agreement with automatic metrics (Spearman over images)\n")
        for q, v in main.groupby("question"):
            share = shares_per_sketch(v).rename_axis(columns="prompt_strategy").stack().rename("share").reset_index()
            share = share.merge(m, on=["sketch_id", "prompt_strategy"])
            rho = stats.spearmanr(share["share"], share[METRIC_FOR[q]])
            md.append(f"- {q} share vs {METRIC_FOR[q]}: rho = {rho.statistic:.2f}, p = {rho.pvalue:.3g} (n = {len(share)} images)")

    (out / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "analyze"])
    parser.add_argument("--results", default="experiments/results")
    parser.add_argument("--model", default="sdxl", help="backbone for the stimuli (build)")
    parser.add_argument("--seed", type=int, default=0, help="random seed for sketch choice and A/B/C order (build)")
    parser.add_argument("--responses", help="Google Forms CSV export (analyze)")
    args = parser.parse_args()
    results = PROJECT_ROOT / args.results
    if args.command == "build":
        build(results, args.model, args.seed)
    else:
        analyze(results, Path(args.responses))


if __name__ == "__main__":
    main()
