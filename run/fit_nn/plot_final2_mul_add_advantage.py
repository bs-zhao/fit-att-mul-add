#!/usr/bin/env python3
"""Plot Final2 Mul-minus-Add advantages from original S6 and dual-prior-cross CSVs.

Figure 1: aRACE_g-generated data classified by DDM4 and RACE4 (paired n=1000).
Figure 2: real data classified by DDM4 and RACE4.
Each classifier has ONE bar: Mul minus Add (0=equal, positive=Mul advantage).
Run from anywhere; output is saved as high-resolution PNG, editable SVG and CSV.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = [("food_equal", "Food Equal"),
            ("krajbich2010", "Krajbich2010"),
            ("tavares2017", "Tavares2017")]
MODELS = {
    "DDM4": ["aDDM_1", "aDDM_2", "aDDM_t", "aDDM_g"],
    "RACE4": ["aRACE_1", "aRACE_2", "aRACE_t", "aRACE_g"],
}
LABELS = ["NoAtt", "AttOnly", "Mul", "Add"]


def require(df, cols, path):
    missing = set(cols) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f"{path}: empty or missing columns: {sorted(missing)}")


def check_probs(df, cols, path):
    x = df[cols].to_numpy(dtype=float)
    if not np.isfinite(x).all() or x.min() < -1e-6 or x.max() > 1 + 1e-6:
        raise ValueError(f"{path}: invalid posterior probabilities")
    if not np.allclose(x.sum(axis=1), 1, atol=1e-3):
        raise ValueError(f"{path}: four model probabilities do not sum to 1")


def summarize(df, family, *, generated, path):
    names = MODELS[family]
    prefix = "DDM" if family == "DDM4" else "RACE"
    probcols = ([f"{prefix}_p_{s}" for s in LABELS] if generated else names)
    winnercol = f"{prefix}_best_model" if generated else "best_model"
    require(df, probcols + [winnercol], path)
    check_probs(df, probcols, path)
    best = df[winnercol].to_numpy()
    if not np.isin(best, names).all():
        raise ValueError(f"{path}: invalid {family} winner")
    expected = np.asarray(names)[df[probcols].to_numpy().argmax(axis=1)]
    if not (expected == best).all():
        raise ValueError(f"{path}: {family} winner differs from posterior argmax")
    mul, add = df[probcols[2]], df[probcols[3]]
    return {
        "n": len(df),
        "best_advantage_pp": 100 * ((best == names[2]).mean() - (best == names[3]).mean()),
        "posterior_advantage_pp": 100 * (mul.mean() - add.mean()),
        "pairwise_mul_gt_add_pct": 100 * (mul > add).mean(),
    }


def load_results(data_root, seed, expected_n):
    simulated, real = {}, {}
    for slug, display in DATASETS:
        root = data_root / f"{slug}_final2"
        real[slug] = {}
        real_ids = {}
        for family, names in MODELS.items():
            path = root / "classifier" / "__".join(names) / "formal" / "real_data" / "model_probabilities.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing real-data results: {path}")
            df = pd.read_csv(path)
            require(df, ["subj"], path)
            if df["subj"].duplicated().any():
                raise ValueError(f"{path}: duplicate participants")
            real_ids[family] = set(df["subj"].astype(str))
            real[slug][family] = summarize(df, family, generated=False, path=path)
        if real_ids["DDM4"] != real_ids["RACE4"]:
            raise ValueError(f"{slug}: real-data classifiers have different subjects")

        path = (root / "cross_architecture" /
                "generated_aRACE_g__tested_DDM4_RACE4" / "formal" /
                f"seed_{seed}" / "per_simulation.csv")
        if not path.is_file():
            raise FileNotFoundError(f"Missing paired prior cross results: {path}")
        df = pd.read_csv(path)
        require(df, ["sim_id", "generator", "true_gamma"], path)
        if expected_n and len(df) != expected_n:
            raise ValueError(f"{path}: expected {expected_n} rows, found {len(df)}")
        if df["sim_id"].duplicated().any() or not df["generator"].eq("aRACE_g").all():
            raise ValueError(f"{path}: bad simulated IDs or generator")
        gamma = df["true_gamma"].to_numpy(dtype=float)
        if not np.isfinite(gamma).all() or gamma.min() < 0 or gamma.max() > 2:
            raise ValueError(f"{path}: gamma outside Final2 U(0,2)")
        simulated[slug] = {family: summarize(df, family, generated=True, path=path)
                           for family in MODELS}
        print(f"[LOADED] {display}: real n={real[slug]['DDM4']['n']}; prior n={len(df)}")
    return simulated, real


def draw(results, *, generated, output, formats, dpi):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.8), sharey=True,
                             layout="constrained")
    title = ("Prior-generated RACE-Add data" if generated else "Real participant data")
    fig.suptitle(f"{title}: Mul − Add advantage", fontsize=17, fontweight="bold")
    metrics = [("best_advantage_pp", "Best-model share difference (pp)"),
               ("posterior_advantage_pp", "Mean posterior difference (pp)")]
    for col, (slug, display) in enumerate(DATASETS):
        data = results[slug]
        for row, (key, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            vals = np.array([data[f][key] for f in MODELS])
            colors = ["#B8524B" if x < 0 else "#287D9F" for x in vals]
            bars = ax.bar([0, 1], vals, width=.56, color=colors, zorder=3)
            ax.axhline(0, color="#222222", lw=1.3, zorder=4)
            ax.set_ylim(-105, 25)
            ax.set_yticks([-100, -75, -50, -25, 0, 25])
            ax.set_xlim(-.55, 1.55)
            ax.set_xticks([0, 1], ["DDM4", "RACE4"])
            ax.grid(axis="y", color="#D6D6D6", lw=.6, zorder=0)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"{display} (n = {data['DDM4']['n']:,})",
                             fontweight="semibold", pad=12)
            for bar, value in zip(bars, vals):
                y = value / 2 if value < -22 else value - 6 if value < 0 else value + 3
                ax.text(bar.get_x() + bar.get_width()/2, y, f"{value:+.1f}",
                        color="white" if value < -22 else "#222222",
                        ha="center", va="center", fontweight="bold", fontsize=10)
            delta = vals[0] - vals[1]
            ax.text(.98, .92, f"DDM − RACE: {delta:+.1f} pp",
                    transform=ax.transAxes, ha="right", va="top",
                    color="#333333", fontsize=9)
            if generated and row == 0:
                ddm = data["DDM4"]["pairwise_mul_gt_add_pct"]
                race = data["RACE4"]["pairwise_mul_gt_add_pct"]
                ax.text(.5, .04, f"Pairwise Mul > Add: {ddm:.1f}% / {race:.1f}%",
                        transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=8, bbox=dict(facecolor="white", edgecolor="none",
                                              alpha=.9, boxstyle="round,pad=.2"))
    fig.supxlabel("Classifier family", y=.01)
    fig.text(.5, -.006,
             "Advantage = Mul − Add; zero = equality; positive = Mul favored; "
             "negative = Add favored. pp = percentage points.",
             ha="center", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        dest = output.with_suffix("." + fmt)
        fig.savefig(dest, dpi=dpi, bbox_inches="tight", facecolor="white")
        print("[SAVED]", dest)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    parser.add_argument("--data-root", type=Path, default=repo / "outputs")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--expected-n", type=int, default=1000,
                        help="Set 0 to disable number-of-simulations check")
    parser.add_argument("--formats", nargs="+", choices=("png", "svg"),
                        default=("png", "svg"))
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if args.dpi < 72 or args.expected_n < 0:
        parser.error("dpi must be >= 72 and expected-n must be >= 0")
    out = args.output_dir or args.data_root / "final2_mul_add_figures"
    generated, real = load_results(args.data_root, args.seed, args.expected_n)
    draw(generated, generated=True,
         output=out / "figure1_prior_RACEAdd_mul_minus_add",
         formats=args.formats, dpi=args.dpi)
    draw(real, generated=False,
         output=out / "figure2_real_data_mul_minus_add",
         formats=args.formats, dpi=args.dpi)
    target = out / "figure_data.csv"
    with target.open("w", newline="", encoding="utf-8") as fp:
        fields = ["source", "dataset", "classifier", "n",
                  "best_model_mul_minus_add_pp", "mean_posterior_mul_minus_add_pp",
                  "pairwise_mul_gt_add_pct"]
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for source, data in [("generated_RACE_Add", generated), ("real_data", real)]:
            for slug, _ in DATASETS:
                for family in MODELS:
                    x = data[slug][family]
                    writer.writerow(dict(
                        source=source, dataset=slug, classifier=family, n=x["n"],
                        best_model_mul_minus_add_pp=f"{x['best_advantage_pp']:.8f}",
                        mean_posterior_mul_minus_add_pp=f"{x['posterior_advantage_pp']:.8f}",
                        pairwise_mul_gt_add_pct=f"{x['pairwise_mul_gt_add_pct']:.8f}",
                    ))
    print("[SAVED]", target)


if __name__ == "__main__":
    main()
