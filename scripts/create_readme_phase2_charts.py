"""
Create the Phase 2 README charts from the committed result files.

  python scripts/create_readme_phase2_charts.py

Reads:  results/phase2/known_boards/test_metrics.json
        results/phase2/unseen_boards/test_metrics.json
        results/phase2/calibration/calibration_summary_plateau.json
Writes: git_assets/protocol_comparison.png
        git_assets/threshold_tradeoff.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(".")
OUT = ROOT / "git_assets"

# Categorical slots 1 and 2 of the reference palette (validated, light surface).
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_SOFT = "#555555"
GRID = "#e4e4e4"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": INK_SOFT,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "text.color": INK,
    }
)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def protocol_comparison():
    known = json.load(open(ROOT / "results/phase2/known_boards/test_metrics.json"))
    unseen = json.load(open(ROOT / "results/phase2/unseen_boards/test_metrics.json"))

    metrics = [
        ("mAP@0.50", "mAP50"),
        ("mAP@0.50:0.95", "mAP50-95"),
        ("Precision", "precision"),
        ("Recall", "recall"),
    ]
    classes = ["missing_hole", "mouse_bite", "open_circuit"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.25, 1]}
    )

    def grouped(ax, labels, k_vals, u_vals):
        width = 0.36
        xs = range(len(labels))
        b1 = ax.bar([x - width / 2 for x in xs], k_vals, width, color=BLUE,
                    label=f"Known boards ({known['test_images']} test images)")
        b2 = ax.bar([x + width / 2 for x in xs], u_vals, width, color=ORANGE,
                    label=f"Unseen boards ({unseen['test_images']} test images)")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                        f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score")
        clean(ax)

    grouped(
        ax1,
        [m[0] for m in metrics],
        [known[m[1]] for m in metrics],
        [unseen[m[1]] for m in metrics],
    )
    ax1.set_title("Overall", loc="left", fontsize=12, color=INK_SOFT)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.28), ncol=2)

    grouped(
        ax2,
        [c.replace("_", " ") for c in classes],
        [known["per_class"][c]["mAP50"] for c in classes],
        [unseen["per_class"][c]["mAP50"] for c in classes],
    )
    ax2.set_title("mAP@0.50 per class", loc="left", fontsize=12, color=INK_SOFT)

    fig.suptitle(
        "YOLOv8n test accuracy: boards seen in training vs boards never seen",
        fontsize=15, fontweight="bold", x=0.01, ha="left",
    )
    fig.text(
        0.01, 0.005,
        "Same recipe for both (30 epochs, 416 px, seed 42), one run each. Known-board test images share source "
        "photos with training images; unseen-board test images come from two boards held out entirely.",
        fontsize=9, color=INK_SOFT, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "protocol_comparison.png", dpi=170)
    plt.close(fig)


def threshold_tradeoff():
    d = json.load(open(ROOT / "results/phase2/calibration/calibration_summary_plateau.json"))
    rows = d["valid_table"]
    t = [r["T"] for r in rows]
    recall = [r["image_recall"] * 100 for r in rows]
    alarm = [r["neg_alarm"] * 100 for r in rows]
    t_fail, t_unc = d["T_fail"], d["T_uncertain"]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [1.15, 1]})

    a1.plot(t, recall, color=BLUE, linewidth=2.2, marker="o", markersize=5)
    a1.set_ylabel("Defective images with\na detection at or above T (%)")
    a1.set_ylim(-4, 108)

    a2.plot(t, alarm, color=ORANGE, linewidth=2.2, marker="o", markersize=5)
    a2.set_ylabel("Defect-free crops falsely\nalarmed at or above T (%)")
    a2.set_ylim(-0.3, 6)
    a2.set_xlabel("Confidence threshold T")
    a2.set_xlim(0.03, 0.97)

    for ax in (a1, a2):
        clean(ax)
        for x in (t_unc, t_fail):
            ax.axvline(x, color="#777777", linestyle="--", linewidth=1.2)

    # label the chosen thresholds in the empty area below the curve
    a1.text(t_unc + 0.01, 55, f"UNCERTAIN\nT = {t_unc:.2f}", va="center", fontsize=10, color=INK_SOFT)
    a1.text(t_fail + 0.01, 55, f"FAIL\nT = {t_fail:.2f}", va="center", fontsize=10, color=INK_SOFT)

    fig.suptitle("Validation split: what each confidence threshold catches and falsely flags",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.text(
        0.01, 0.005,
        f"{d['valid_result']['positives']} defective validation images, {d['valid_result']['negatives']} defect-free "
        "300x300 crops cut from label-free board regions (per-crop rates, optimistic: many crops are plain substrate). "
        "Calibrated on known boards only.",
        fontsize=8.5, color=INK_SOFT, ha="left", va="bottom", wrap=True,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "threshold_tradeoff.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    protocol_comparison()
    threshold_tradeoff()
    print("wrote", OUT / "protocol_comparison.png", "and", OUT / "threshold_tradeoff.png")
