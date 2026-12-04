#!/usr/bin/env python3
"""Publication-style result suite across Final1, Final2, Final3 and future FinalN.

Figures:
  1. RACE-Add prior simulation classified by DDM4 and RACE4: Mul - Add.
  2. Real participants classified by DDM4 and RACE4: Mul - Add.
  3. Eight-model real-data comparison.
  4. S5 MODEL recovery (DDM4, RACE4, ALL8), confusion matrices.

Missing inputs are explicitly reported; corresponding panels remain blank.
All figures are exported as PNG, SVG and PDF, plus figure_data.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = (("food_equal", "Food Equal"), ("krajbich2010", "Krajbich2010"),
            ("tavares2017", "Tavares2017"))
DDM = ("aDDM_1", "aDDM_2", "aDDM_t", "aDDM_g")
RACE = ("aRACE_1", "aRACE_2", "aRACE_t", "aRACE_g")
FAMILIES = {"DDM4": DDM, "RACE4": RACE, "ALL8": DDM + RACE}
LABELS = ("NoAtt", "AttOnly", "Mul", "Add")
SHORT = {"aDDM_1": "D-N", "aDDM_2": "D-Att", "aDDM_t": "D-Mul",
         "aDDM_g": "D-Add", "aRACE_1": "R-N", "aRACE_2": "R-Att",
         "aRACE_t": "R-Mul", "aRACE_g": "R-Add"}
BLUE = "#277da1"
RED = "#b95451"
GREY = "#bdc4cb"


def read(path, required):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"empty CSV: {path}")
    absent = sorted(set(required) - set(df.columns))
    if absent:
        raise ValueError(f"{path}: missing columns {absent}")
    return df


def validate_probabilities(df, cols, path):
    x = df[list(cols)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or np.any(x < -1e-6):
        raise ValueError(f"{path}: invalid/non-finite probabilities")
    if not np.allclose(x.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError(f"{path}: probabilities do not sum to one")


def real_path(root, family):
    models = FAMILIES[family]
    folder = root / "classifier"
    if family != "ALL8":
        folder = folder / "__".join(models)
    return folder / "formal" / "real_data" / "model_probabilities.csv"


def recovery_path(root, family):
    models = FAMILIES[family]
    folder = root / "classifier"
    if family != "ALL8":
        folder = folder / "__".join(models)
    # Confirmed OSC S5 output layout: formal/diagnostics/, NOT model_recovery/.
    return folder / "formal" / "diagnostics" / "confusion_counts.csv"


def real_metrics(path, family):
    models = FAMILIES[family]
    df = read(path, [*models, "best_model", "subj"])
    validate_probabilities(df, models, path)
    if df["subj"].astype(str).duplicated().any():
        raise ValueError(f"duplicate real subjects: {path}")
    predicted = np.asarray(models)[df[list(models)].to_numpy().argmax(axis=1)]
    if not np.array_equal(predicted, df["best_model"].to_numpy()):
        raise ValueError(f"best_model disagrees with probability argmax: {path}")
    return {
        "n": len(df), "subject_ids": set(df["subj"].astype(str)),
        "best": {m: int((df["best_model"] == m).sum()) for m in models},
        "means": {m: float(df[m].mean()) for m in models},
    }


def cross_path(root, seed):
    base = root / "cross_architecture"
    dual = (base / "generated_aRACE_g__tested_DDM4_RACE4" / "formal"
            / f"seed_{seed}" / "per_simulation.csv")
    single = (base / "generated_aRACE_g__tested_DDM4" / "formal"
              / f"seed_{seed}" / "per_simulation.csv")
    if dual.is_file():
        return dual, "dual"
    if single.is_file():
        return single, "ddm_only"
    return dual, "missing"


def cross_metrics(path, family):
    models = FAMILIES[family]
    prefix = "DDM" if family == "DDM4" else "RACE"
    cols = [f"{prefix}_p_{x}" for x in LABELS]
    df = read(path, ["sim_id", "generator", "true_gamma", f"{prefix}_best_model", *cols])
    validate_probabilities(df, cols, path)
    if df["sim_id"].duplicated().any() or not df["generator"].eq("aRACE_g").all():
        raise ValueError(f"sim IDs / generator invalid: {path}")
    actual = np.asarray(models)[df[cols].to_numpy().argmax(axis=1)]
    if not np.array_equal(actual, df[f"{prefix}_best_model"].to_numpy()):
        raise ValueError(f"winner/probabilities inconsistent: {path}")
    winner = df[f"{prefix}_best_model"]
    return {
        "n": len(df),
        "best": {m: int((winner == m).sum()) for m in models},
        "means": {m: float(df[c].mean()) for m, c in zip(models, cols)},
        "pairwise_mul_pct": float(100 * (df[cols[2]] > df[cols[3]]).mean()),
    }


def recovery_matrix(path, models):
    # Actual S5 diagnostics/confusion_counts.csv: first unnamed index column,
    # four/eight named columns, rows named by true generating model.
    df = pd.read_csv(path, index_col=0)
    if not set(models).issubset(df.index.astype(str)) or not set(models).issubset(df.columns):
        raise ValueError(f"recovery matrix not keyed by expected models: {path}")
    counts = df.loc[list(models), list(models)].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts.sum(axis=1) == 0).any():
        raise ValueError(f"invalid recovery counts: {path}")
    return counts / counts.sum(axis=1, keepdims=True)


def placeholder(ax, message="Missing data"):
    ax.set_facecolor("#f5f5f5")
    ax.text(.5, .5, message, ha="center", va="center", color="#777",
            transform=ax.transAxes, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#dddddd")


def finish(fig, base):
    for suffix in (".png", ".svg", ".pdf"):
        fig.savefig(base.with_suffix(suffix), dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def advantage(results, output, version, generated, rows):
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8), constrained_layout=True)
    heading = "RACE-Add prior simulation" if generated else "Real participants"
    fig.suptitle(f"{version.upper()} | {heading}: Mul − Add",
                 fontsize=17, fontweight="bold")
    metrics = (("best", "Best-model share difference (pp)"),
               ("means", "Mean posterior difference (pp)"))
    for col, (slug, display) in enumerate(DATASETS):
        for row, (kind, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(display, fontsize=12, fontweight="bold")
            ax.set_ylim(-105, 25)
            ax.set_yticks([-100, -75, -50, -25, 0, 25])
            ax.grid(axis="y", color="#dddddd", linewidth=.6, zorder=0)
            ax.axhline(0, color="#333333", linewidth=1.25, zorder=2)
            ax.set_xticks([0, 1], ("DDM4", "RACE4"))
            if col == 0:
                ax.set_ylabel(ylabel)
            ddm = results[slug].get("DDM4")
            race = results[slug].get("RACE4")
            if ddm is None and race is None:
                placeholder(ax)
                continue
            values = []
            for fam, record in (("DDM4", ddm), ("RACE4", race)):
                if record is None:
                    values.append(np.nan)
                else:
                    models = FAMILIES[fam]
                    if kind == "best":
                        v = 100 * (record["best"][models[2]] - record["best"][models[3]]) / record["n"]
                    else:
                        v = 100 * (record["means"][models[2]] - record["means"][models[3]])
                    values.append(v)
                    rows.append({"figure": 1 if generated else 2, "dataset": slug,
                                 "family": fam, "metric": kind + "_mul_minus_add_pp",
                                 "value": v, "n": record["n"]})
            for idx, v in enumerate(values):
                if np.isnan(v):
                    ax.text(idx, -40, "Missing", rotation=90, ha="center", color="#888")
                    continue
                bar = ax.bar(idx, v, width=.57, color=BLUE if v >= 0 else RED, zorder=3)
                text_y = v / 2 if v < -18 else (v - 6 if v < 0 else v + 4)
                ax.text(idx, text_y, f"{v:+.1f}", ha="center", va="center",
                        color="white" if v < -18 else "#222", fontweight="bold")
            if not np.isnan(values).any():
                delta = values[0] - values[1]
                ax.text(.98, .92, f"DDM − RACE: {delta:+.1f} pp",
                        transform=ax.transAxes, ha="right", va="top", fontsize=9)
            if generated and row == 0 and ddm is not None and race is not None:
                ax.text(.5, .05,
                        f"Mul > Add: {ddm['pairwise_mul_pct']:.1f}% / {race['pairwise_mul_pct']:.1f}%",
                        transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=9, bbox=dict(facecolor="white", alpha=.92,
                                              edgecolor="none", pad=2))
    fig.supxlabel("Classifier (DDM4 / RACE4)")
    finish(fig, output)


def plot_all8(results, output, version, rows):
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.8), constrained_layout=True)
    fig.suptitle(f"{version.upper()} | ALL8 real-data model comparison",
                 fontsize=17, fontweight="bold")
    for col, (slug, display) in enumerate(DATASETS):
        record = results[slug]
        for ridx, (kind, ylabel) in enumerate((("best", "Best-model share (%)"),
                                                 ("means", "Mean posterior (%)"))):
            ax = axes[ridx, col]
            if ridx == 0:
                ax.set_title(display, fontsize=12, fontweight="bold")
            if col == 0:
                ax.set_ylabel(ylabel)
            if record is None:
                placeholder(ax)
                continue
            vals = ([100 * record["best"][m] / record["n"] for m in FAMILIES["ALL8"]]
                    if kind == "best" else
                    [100 * record["means"][m] for m in FAMILIES["ALL8"]])
            x = np.arange(8)
            ax.bar(x, vals, color=[BLUE]*4+[RED]*4, width=.72)
            ax.set_xticks(x, [SHORT[m] for m in FAMILIES["ALL8"]],
                          rotation=50, ha="right", fontsize=8)
            ax.set_ylim(0, 103)
            ax.grid(axis="y", linewidth=.5, color="#e0e0e0")
            for i, v in enumerate(vals):
                if v > 2:
                    ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=7)
                rows.append({"figure": 3, "dataset": slug,
                             "family": SHORT[FAMILIES["ALL8"][i]],
                             "metric": kind + "_percent", "value": v,
                             "n": record["n"]})
    finish(fig, output)


def plot_recovery(results, output, version, rows):
    fig, axes = plt.subplots(3, 3, figsize=(13.8, 12.6), constrained_layout=True)
    fig.suptitle(f"{version.upper()} | S5 model recovery",
                 fontsize=17, fontweight="bold")
    im = None
    for ridx, family in enumerate(("DDM4", "RACE4", "ALL8")):
        models = FAMILIES[family]
        for col, (slug, display) in enumerate(DATASETS):
            ax = axes[ridx, col]
            ax.set_title(f"{display} | {family}", fontsize=11)
            matrix = results[slug].get(family)
            if matrix is None:
                placeholder(ax)
                continue
            im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="equal")
            ax.set_xticks(range(len(models)), [SHORT[m] for m in models],
                          rotation=50, ha="right", fontsize=8)
            ax.set_yticks(range(len(models)), [SHORT[m] for m in models], fontsize=8)
            if col == 0:
                ax.set_ylabel("True generator")
            if ridx == 2:
                ax.set_xlabel("Predicted")
            for i in range(len(models)):
                for j in range(len(models)):
                    value = float(matrix[i, j])
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            fontsize=7 if len(models) == 8 else 9,
                            color="white" if value > .6 else "#222")
                    rows.append({"figure": 4, "dataset": slug, "family": family,
                                 "metric": f"{models[i]}_to_{models[j]}",
                                 "value": value, "n": ""})
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.02, pad=.01,
                     label="Recovery probability")
    finish(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True,
                        help="final1, final2, final3, final4, ...")
    parser.add_argument("--outputs-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "outputs")
    parser.add_argument("--save-root", type=Path)
    parser.add_argument("--cross-seed", type=int, default=20261102)
    args = parser.parse_args()
    if not args.version.startswith("final") or not args.version[5:].isdigit():
        parser.error("--version should be final1, final2, final3, ...")
    out = args.save_root or args.outputs_root / "summary_figures" / args.version
    out.mkdir(parents=True, exist_ok=True)

    generated, real, all8, recovery = {}, {}, {}, {}
    missing, rows = [], []
    for slug, _ in DATASETS:
        root = args.outputs_root / f"{slug}_{args.version}"
        generated[slug], real[slug], recovery[slug] = {}, {}, {}
        for family in ("DDM4", "RACE4"):
            path = real_path(root, family)
            try:
                real[slug][family] = real_metrics(path, family)
            except (FileNotFoundError, ValueError, KeyError) as err:
                real[slug][family] = None
                missing.append(f"[{slug}] FIG2 real {family}: missing/invalid S6 output: {err}. Run S4 -> S5 -> S6 for {family}.")
        if all(real[slug].values()):
            if real[slug]["DDM4"]["subject_ids"] != real[slug]["RACE4"]["subject_ids"]:
                missing.append(f"[{slug}] FIG2: DDM4 and RACE4 real-subject sets differ.")
        path, kind = cross_path(root, args.cross_seed)
        for family in ("DDM4", "RACE4"):
            if family == "RACE4" and kind == "ddm_only":
                generated[slug][family] = None
                missing.append(f"[{slug}] FIG1 RACE4: only DDM4 prior cross exists; run paired RACE-Add -> DDM4/RACE4 cross.")
                continue
            try:
                generated[slug][family] = cross_metrics(path, family)
            except (FileNotFoundError, ValueError, KeyError) as err:
                generated[slug][family] = None
                missing.append(f"[{slug}] FIG1 prior cross {family}: {err}. Requires S4 {family} and RACE-Add prior simulation.")
        path = real_path(root, "ALL8")
        try:
            all8[slug] = real_metrics(path, "ALL8")
        except (FileNotFoundError, ValueError, KeyError) as err:
            all8[slug] = None
            missing.append(f"[{slug}] FIG3 ALL8: missing/invalid S6 output: {err}. Run S4 -> S5 -> S6 for ALL8.")
        for family in ("DDM4", "RACE4", "ALL8"):
            path = recovery_path(root, family)
            try:
                recovery[slug][family] = recovery_matrix(path, FAMILIES[family])
            except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError) as err:
                recovery[slug][family] = None
                missing.append(f"[{slug}] FIG4 {family} model recovery: {err}. Run S4 -> S5 for {family}.")

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    advantage(generated, out / "figure1_prior_RACEAdd_mul_minus_add",
              args.version, True, rows)
    advantage(real, out / "figure2_real_data_mul_minus_add",
              args.version, False, rows)
    plot_all8(all8, out / "figure3_all8_real_data_comparison", args.version, rows)
    plot_recovery(recovery, out / "figure4_model_recovery", args.version, rows)
    pd.DataFrame(rows, columns=["figure", "dataset", "family", "metric", "value", "n"]).to_csv(
        out / "figure_data.csv", index=False)
    report = out / "missing_report.txt"
    report.write_text("\n".join(missing) + ("\n" if missing else "No missing data.\n"), encoding="utf-8")
    print(f"[SAVED] Four figures (PNG/SVG/PDF) + figure_data.csv -> {out}")
    print(f"[MISSING] {len(missing)} issue(s): {report}")
    for item in missing:
        print(" -", item)


if __name__ == "__main__":
    main()
