"""Reproduce every number and figure in the README (about one minute)."""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rankings import analysis
from rankings.data import load, per_student, repair

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#b8b6ae", "#33322e"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def label(name: str) -> str:
    return name.replace("_inr", " (INR)").replace("_", " ").capitalize().replace("Phd", "PhD").replace("inr", "INR")


def plot_trust(table: pd.DataFrame) -> None:
    top = table.head(12).iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"wspace": 0.08})
    colour = np.where(top["p_corrected"] < 0.05, BLUE, GREY)
    left.barh([label(n) for n in top.index], top["mean_abs_shap"], color=colour, height=0.7)
    left.set_xlabel("Mean |SHAP| (rank positions)")
    left.set_title("Importance")
    right.barh([label(n) for n in top.index], top["top5_share"], color=colour, height=0.7)
    right.set_xlim(0, 1)
    right.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    right.set_xlabel("Resampled datasets with this feature in the top 5")
    right.set_title("Stability")
    for ax in (left, right):
        ax.tick_params(length=0)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)],
               labels=["Beats shuffled ranks (corrected p < 0.05)", "Could be luck"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.45, 1.03))
    fig.savefig("assets/shap_trust.png")
    plt.close(fig)


def plot_local(x, y, prediction, base, values, rows) -> None:
    fig, axes = plt.subplots(1, len(rows), figsize=(13, 4.2), gridspec_kw={"wspace": 0.85})
    for ax, i in zip(axes, rows):
        order = np.argsort(np.abs(values[i]))[-7:]
        ax.barh([label(x.columns[j]) for j in order], values[i][order], color=np.where(values[i][order] < 0, BLUE, ORANGE), height=0.7)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(f"Ranked {int(y[i])}, predicted {prediction[i]:.0f}")
        ax.set_xlabel("Change in predicted rank")
        ax.tick_params(length=0)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
               labels=["Improves the rank", "Worsens the rank"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.savefig("assets/shap_two_universities.png")
    plt.close(fig)


def main() -> None:
    Path("assets").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    raw, rank = load()
    y, x = rank.to_numpy(float), repair(raw)
    summary = {"universities": len(y), "features": x.shape[1], "baseline_mae": analysis.mean_baseline_mae(y)}

    for name, features in {"totals": x, "per_student": per_student(x)}.items():
        prediction, base, values = analysis.leave_one_out(features, y)
        test = analysis.permutation_test(features, y)
        table = pd.DataFrame({"mean_abs_shap": np.abs(values).mean(axis=0), "p": test["feature_p"],
                              "p_corrected": test["feature_p_corrected"], "top5_share": analysis.top_k_stability(features, y),
                              "spearman_with_rank": [spearmanr(features[c], y)[0] for c in features],
                              "spearman_with_size": [spearmanr(features[c], x["total_students"])[0] for c in features]},
                             index=features.columns).sort_values("mean_abs_shap", ascending=False)
        table.to_csv(f"results/shap_{name}.csv", float_format="%.4f", index_label="feature")
        summary[name] = {**analysis.scores(y, prediction), "model_p": test["model_p"],
                         "features_beating_luck": int((table["p_corrected"] < 0.05).sum()),
                         "features_with_uncorrected_p_below_5pct": int((table["p"] < 0.05).sum())}
        print(name, "\n", table.head(12).round(3).to_string(), "\n")
        if name == "totals":
            plot_trust(table)
            plot_local(features, y, prediction, base, values, [0, len(y) - 1])
            pd.DataFrame({"rank": rank, "predicted": prediction.round(1)}).to_csv("results/held_out_predictions.csv", index=False)

    size_only, _, _ = analysis.leave_one_out(x[["total_students"]], y)
    summary["size_only"] = analysis.scores(y, size_only)
    Path("results/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
