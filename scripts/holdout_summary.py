"""Recalculate the holdout metrics in Table 12 without access to individual rows."""

import argparse
from pathlib import Path

# Actual classes in rows, predictions in columns. Order: other fault, APS fault.
# Source: reports/scania-aps.pdf, Table 12. Logistic regression uses raw features.
MATRICES = {
    "Logistic regression": ((11400, 383), (13, 204)),
    "XGBoost": ((11211, 572), (6, 211)),
    "Random Forest": ((11292, 491), (5, 212)),
}
MISS_COST = 500
ALARM_COST = 10


def metrics(matrix):
    (tn, fp), (fn, tp) = matrix
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    cost = MISS_COST * fn + ALARM_COST * fp
    return (recall + specificity) / 2, recall, specificity, precision, cost


def plot_results(directory):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap

    directory.mkdir(exist_ok=True)
    ink, gray = "#172E35", "#47606B"
    teal, rust = "#09634F", "#983B1B"
    plt.rcParams.update({"text.color": ink, "font.size": 12, "font.family": "DejaVu Sans"})

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.45))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.67, bottom=0.145, wspace=0.11)
    fig.text(0.022, 0.90, "Holdout confusion matrices", fontsize=20, weight="bold")
    fig.text(0.022, 0.82, "12,000 faults   /   Rows: actual class   /   Columns: predicted class", color=gray)
    labels = (("True negatives", "False alarms"), ("Missed APS", "Detected APS"))
    for i, (model, matrix) in enumerate(MATRICES.items()):
        ax = axes[i]
        ax.set_title(model, fontsize=15, weight="bold", pad=10)
        ax.imshow([[1, 0], [0, 1]], cmap=ListedColormap(
            ["#FBEDE6", "#E1F2EC"]), aspect="auto")
        ax.set_xticks([0, 1], ["Other", "APS"])
        ax.set_yticks([0, 1], ["Other", "APS"] if i == 0 else ["", ""])
        ax.tick_params(length=0, pad=9, labelcolor=gray)
        ax.spines[:].set_visible(False)
        ax.axhline(0.5, color="white", lw=3)
        ax.axvline(0.5, color="white", lw=3)
        for row, counts in enumerate(matrix):
            for col, value in enumerate(counts):
                color = teal if row == col else rust
                ax.text(col, row - 0.09, f"{value:,}", ha="center", va="center",
                        weight="bold", fontsize=21, color=color)
                ax.text(col, row + 0.19, labels[row][col], ha="center", va="center",
                        fontsize=11, color=color)
    fig.savefig(directory / "holdout-matrices.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 3.75))
    fig.subplots_adjust(left=0.236, right=0.98, top=0.68, bottom=0.055)
    fig.text(0.022, 0.88, "Reference cost by error type", fontsize=20, weight="bold")
    alarm_color = "#36596B"
    fig.legend(handles=[Patch(color=rust, label="Missed APS failures × 500"),
                        Patch(color=alarm_color, label="False alarms × 10")],
               loc="upper left", bbox_to_anchor=(0.012, 0.837), ncol=2, frameon=False)
    for i, matrix in enumerate(MATRICES.values()):
        (tn, fp), (fn, tp) = matrix
        missed, alarms = fn * MISS_COST, fp * ALARM_COST
        ax.barh(i, missed, height=0.64, color=rust)
        ax.barh(i, alarms, left=missed, height=0.64, color=alarm_color)
        for x, value in [(missed / 2, missed), (missed + alarms / 2, alarms)]:
            ax.text(x, i, f"{value:,}", ha="center", va="center", color="white", weight="bold")
        ax.text(missed + alarms + 170, i, f"{missed + alarms:,}", va="center", weight="bold")
    ax.set_yticks(range(len(MATRICES)), list(MATRICES))
    ax.tick_params(length=0, pad=12, labelcolor=ink)
    ax.invert_yaxis()
    ax.set_xlim(0, 11500)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    fig.savefig(directory / "holdout-cost.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Regenerate both figures with Matplotlib")
    args = parser.parse_args()
    print(f"{'Model':<22} {'BA':>7} {'Recall':>8} {'Specificity':>12} {'Precision':>10} {'Cost':>8}")
    for name, matrix in MATRICES.items():
        ba, recall, specificity, precision, cost = metrics(matrix)
        print(f"{name:<22} {ba:7.4f} {recall:8.4f} {specificity:12.4f} {precision:10.4f} {cost:8,}")
    if args.plot:
        plot_results(Path(__file__).resolve().parents[1] / "figures")
