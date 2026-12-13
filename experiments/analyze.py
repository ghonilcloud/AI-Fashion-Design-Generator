"""Paper tables and statistics from metrics.csv.

    python experiments/analyze.py [--results experiments/results]

Writes <results>/analysis/: *.csv plus tables.md (ready to paste).

Unit of analysis = sketch. Seeds are averaged within each sketch first, so the 3 seeds count as
repeated measurements, not as independent samples. CIs: percentile bootstrap over sketches.
Tests: Friedman across conditions (blocks = sketches), pairwise Wilcoxon signed-rank with Holm correction,
effect sizes Kendall's W (Friedman) and matched-pairs rank-biserial r (Wilcoxon).
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.build_prompts import PROMPTS_JSON  # noqa: E402

METRICS = {  # name -> higher is better?
    "silhouette_iou": True, "boundary_f1": True, "chamfer_px": False, "edge_iou": True,
    "clip_kansei": True, "kansei_margin": True, "kansei_correct": True,
}
STRATEGY_ORDER = ["direct", "rule_based", "llm"]
MODEL_ORDER = ["sd_v1_5", "ssd_1b", "sdxl"]
RNG = np.random.default_rng(0)


def bootstrap_ci(values: np.ndarray, n: int = 5000) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    means = RNG.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def per_sketch(df: pd.DataFrame, by: list[str], metrics: list[str] = list(METRICS)) -> pd.DataFrame:
    """Average seeds within sketch -> one row per (sketch, condition)."""
    return df.groupby(by + ["sketch_id"], as_index=False)[metrics].mean()


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in per_sketch(df, by).groupby(by, sort=False):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)), n_sketches=len(g))
        for m in METRICS:
            lo, hi = bootstrap_ci(g[m].to_numpy())
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = g[m].mean(), lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def compare_conditions(df: pd.DataFrame, factor: str, levels: list, blocks: list[str],
                       metrics: list[str] = list(METRICS)) -> pd.DataFrame:
    """Friedman + Holm-corrected pairwise Wilcoxon for every metric; blocks identify matched units."""
    wide_all = per_sketch(df, [factor] + [b for b in blocks if b != "sketch_id"], metrics)
    rows = []
    for m in metrics:
        wide = wide_all.pivot_table(index=blocks, columns=factor, values=m).reindex(columns=levels).dropna()
        n = len(wide)
        row = {"metric": m, "factor": factor, "n_blocks": n}
        try:
            chi2, p = stats.friedmanchisquare(*[wide[l] for l in levels])
            row.update(friedman_chi2=chi2, friedman_p=p, kendalls_w=chi2 / (n * (len(levels) - 1)))
        except ValueError:
            row.update(friedman_chi2=np.nan, friedman_p=np.nan, kendalls_w=np.nan)
        pairs = list(combinations(levels, 2))
        raw_p, effects = [], []
        for a, b in pairs:
            diff = (wide[b] - wide[a]).to_numpy()
            nz = diff[diff != 0]
            if len(nz) == 0:
                raw_p.append(1.0); effects.append(0.0); continue
            raw_p.append(stats.wilcoxon(wide[b], wide[a]).pvalue)
            ranks = stats.rankdata(np.abs(nz))
            effects.append((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())  # rank-biserial, + means b > a
        order = np.argsort(raw_p)
        holm, running = np.empty(len(raw_p)), 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(raw_p) - rank) * raw_p[i]))
            holm[i] = running
        for (a, b), p_raw, p_holm, r in zip(pairs, raw_p, holm, effects):
            row[f"{b}_vs_{a}_diff"] = (wide[b] - wide[a]).mean()
            row[f"{b}_vs_{a}_p_holm"] = p_holm
            row[f"{b}_vs_{a}_r"] = r
        rows.append(row)
    return pd.DataFrame(rows)


def balanced_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Backbones run at several ControlNet scales, keeping only the seeds present at every scale."""
    scales = df["controlnet_conditioning_scale"].nunique()
    keep = df.groupby(["model_key", "seed"], observed=True)["controlnet_conditioning_scale"].transform("nunique") == scales
    return df[keep]


def latency_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("model_key", sort=False)
    out = pd.DataFrame({
        "images": g.size(),
        "mean_s": g["diffusion_seconds"].mean(),
        "sd_s": g["diffusion_seconds"].std(),
        "median_s": g["diffusion_seconds"].median(),
        "p95_s": g["diffusion_seconds"].quantile(0.95),
        "peak_vram_gb": g["peak_vram_gb"].max(),
        "cpu_offload": g["cpu_offload"].max(),
        "image_size": g["image_size"].first(),
    }).reindex([m for m in MODEL_ORDER if m in g.groups])
    return out.reset_index()


def seed_variability(df: pd.DataFrame) -> pd.DataFrame:
    """Mean within-sketch SD across seeds: how much the result moves when only the seed changes."""
    sd = df.groupby(["model_key", "prompt_strategy", "sketch_id"])[list(METRICS)].std()
    return sd.groupby(["model_key", "prompt_strategy"]).mean().reset_index()


def to_md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    rows = [[f"{v:.4g}" if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def fmt(summary: pd.DataFrame, keys: list[str]) -> str:
    cols = [m for m in METRICS]
    lines = ["| " + " | ".join(keys + cols) + " |", "|" + "---|" * (len(keys) + len(cols))]
    for _, r in summary.iterrows():
        cells = [str(r[k]) for k in keys]
        for m in cols:
            cells.append(f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]" if pd.notna(r[m]) else "–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="experiments/results")
    args = parser.parse_args()
    results = PROJECT_ROOT / args.results
    out = results / "analysis"
    out.mkdir(exist_ok=True)

    df = pd.read_csv(results / "metrics.csv")
    df["prompt_strategy"] = pd.Categorical(df["prompt_strategy"], STRATEGY_ORDER, ordered=True)
    df["model_key"] = pd.Categorical(df["model_key"], MODEL_ORDER, ordered=True)
    df = df.sort_values(["model_key", "prompt_strategy"])
    main_grid = df[df["controlnet_conditioning_scale"] == 1.0]
    abl = balanced_ablation(df)

    md = ["# Results tables (generated by experiments/analyze.py)\n",
          "Mean [95% bootstrap CI over sketches]; seeds averaged within sketch first.\n"]

    s = summarize(main_grid, ["model_key", "prompt_strategy"])
    s.to_csv(out / "main_by_model_strategy.csv", index=False)
    md += ["## RQ1/RQ3 — main grid (ControlNet 1.0), by backbone and prompt strategy\n", fmt(s, ["model_key", "prompt_strategy"]), ""]

    s = summarize(main_grid, ["prompt_strategy"])
    s.to_csv(out / "main_by_strategy.csv", index=False)
    md += ["## RQ1 — prompt strategy, pooled over backbones\n", fmt(s, ["prompt_strategy"]), ""]

    tests = pd.concat([
        compare_conditions(main_grid[main_grid["model_key"] == m], "prompt_strategy", STRATEGY_ORDER, ["sketch_id"]).assign(model_key=m)
        for m in MODEL_ORDER if (main_grid["model_key"] == m).any()
    ] + [compare_conditions(main_grid, "prompt_strategy", STRATEGY_ORDER, ["sketch_id"]).assign(model_key="pooled")])
    tests.to_csv(out / "tests_prompt_strategy.csv", index=False)
    md += ["## RQ1 — tests across prompt strategies\n", to_md(tests), ""]

    scale = "controlnet_conditioning_scale"
    levels = sorted(abl[scale].unique())
    models = [m for m in MODEL_ORDER if (abl["model_key"] == m).any()]
    s = summarize(abl, ["model_key", scale])
    s.to_csv(out / "ablation_controlnet.csv", index=False)
    by_strategy = summarize(abl, ["model_key", scale, "prompt_strategy"])
    by_strategy.to_csv(out / "ablation_controlnet_by_strategy.csv", index=False)
    seeds = {m: sorted(int(x) for x in abl.loc[abl["model_key"] == m, "seed"].unique()) for m in models}
    md += [f"## RQ2 — ControlNet ablation (seeds {seeds})\n", fmt(s, ["model_key", scale]), "",
           fmt(by_strategy, ["model_key", scale, "prompt_strategy"]), ""]
    if len(levels) > 2:  # strategies (and backbones, when pooled) are averaged within sketch: n = sketches
        t = pd.concat([compare_conditions(abl[abl["model_key"] == m], scale, levels, ["sketch_id"]).assign(model_key=m) for m in models]
                      + [compare_conditions(abl, scale, levels, ["sketch_id"]).assign(model_key="pooled")])
        t.to_csv(out / "tests_controlnet.csv", index=False)
        md += ["## RQ2 — tests across ControlNet scales\n", to_md(t), ""]

    if len(models) > 2:
        t = pd.concat([compare_conditions(abl[abl[scale] == c], "model_key", models, ["sketch_id"]).assign(**{scale: c}) for c in levels])
        t.to_csv(out / "tests_backbone.csv", index=False)
        md += ["## RQ3 — tests across backbones, per ControlNet scale\n", to_md(t), ""]

    lat = latency_table(main_grid)
    prompts = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))["prompts"].values()
    llm_s = np.array([p["llm_seconds"] for p in prompts if "llm_seconds" in p])
    lat.to_csv(out / "latency.csv", index=False)
    md += ["## RQ3 — latency (diffusion only, warm model, per image)\n", to_md(lat),
           f"\nLLM prompt generation (Gemini, once per sketch): mean {llm_s.mean():.2f} s, SD {llm_s.std(ddof=1):.2f} s, n = {len(llm_s)}.\n"]

    var = seed_variability(main_grid)
    var.to_csv(out / "seed_variability.csv", index=False)
    md += ["## Robustness — mean within-sketch SD across seeds\n", to_md(var), ""]

    cols = ["run_id", "generated_image_path", "boundary_f1", "silhouette_iou", "kansei_margin"]
    fails = pd.concat([main_grid.nsmallest(5, "boundary_f1")[cols].assign(reason="lowest boundary F1"),
                       main_grid.nsmallest(5, "kansei_margin")[cols].assign(reason="lowest Kansei margin")])
    fails.to_csv(out / "failure_candidates.csv", index=False)
    md += ["## Failure-case candidates\n", to_md(fails), ""]

    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
