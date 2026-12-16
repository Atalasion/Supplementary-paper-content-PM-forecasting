"""Summarize results/ into Table 3 and Figures 4-7 of the manuscript (600 dpi).

    python report.py --results results --out figures
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

MODEL_ORDER = ["Persistence", "LSTM", "GRU", "CNN-LSTM", "CNN-GRU", "Proposed", "Proposed-plain"]
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "savefig.dpi": 600})


def load(folder, max_gap, seed):
    runs = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]
    runs = [r for r in runs if r["max_gap"] == max_gap and r["seed"] == seed]
    rows = [{"model": r["model"], "horizon": r["horizon"], **s} for r in runs for s in r["stations"]]
    histories = {(r["model"], r["horizon"]): r["history"] for r in runs if "history" in r}
    return pd.DataFrame(rows), histories


def table3(metrics):
    table = metrics.pivot_table(index="horizon", columns="model", values="R2", aggfunc="mean")
    return table[[m for m in MODEL_ORDER if m in table]]


def station_panels(metrics, columns, ylabel, path):
    """One panel per station, each metric against forecast lead time."""
    fig, axes = plt.subplots(3, 3, figsize=(7.25, 5.6), sharex=True, sharey=True)
    for station, ax in zip(range(1, 9), axes.flat):
        part = metrics[metrics["station"] == station].sort_values("horizon")
        for column, color, marker in zip(columns, (BLUE, ORANGE), "o^"):
            ax.plot(part["horizon"], part[column], color=color, marker=marker, ms=3, lw=1.1, label=column)
        ax.set_title(f"Station {station}")
        ax.grid(True, ls="--", lw=0.4, alpha=0.6)
        ax.set_xticks(range(0, 241, 48))
        ax.tick_params(labelbottom=True)
        if station > 5:
            ax.set_xlabel("Forecast horizon (h)")
        if station % 3 == 1:
            ax.set_ylabel(ylabel)
        if "R2" in columns:
            ax.axhline(0, color="0.4", lw=0.8)
    axes.flat[-1].axis("off")
    if len(columns) > 1:
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def loss_curve(history, path):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    epochs = range(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], color=BLUE, label="Training loss")
    ax.plot(epochs, history["val"], color=ORANGE, label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="MAE (scaled)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--max-gap", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-horizon", type=int, default=24)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, histories = load(args.results, args.max_gap, args.seed)
    metrics.to_csv(out / "station_metrics.csv", index=False, float_format="%.4f")
    table = table3(metrics)
    table.to_csv(out / "table3.csv", float_format="%.2f")
    print(table.round(2).to_string())

    proposed = metrics[metrics["model"] == "Proposed"]
    loss_curve(histories["Proposed", args.loss_horizon], out / "Figure 4.png")
    station_panels(proposed, ["R2"], "R²", out / "Figure 5.png")
    station_panels(proposed, ["RMSE", "MAE"], "Error (µg/m³)", out / "Figure 6.png")
    station_panels(proposed, ["NRMSE", "NMAE"], "Normalized error", out / "Figure 7.png")


if __name__ == "__main__":
    main()
