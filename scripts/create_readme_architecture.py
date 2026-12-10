"""
Draw the system architecture figure for the README.

  python scripts/create_readme_architecture.py

Writes git_assets/system_architecture_phase2.png. Every number on it comes from
a result file or measurement documented in the README.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("git_assets/system_architecture_phase2.png")

INK = "#191919"
SOFT = "#555555"
BLUE, BLUE_BG = "#257de0", "#eaf2fc"
ORANGE, ORANGE_BG = "#f47230", "#fdf0e8"
GREEN, GREEN_BG = "#008a17", "#e8f5ea"
GREY_BG = "#f4f5f7"

fig, ax = plt.subplots(figsize=(17.5, 8.6))
ax.set_xlim(0, 170)
ax.set_ylim(0, 86)
ax.axis("off")


def box(x, y, w, h, title, lines, edge, fill, title_size=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                linewidth=1.8, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=INK)
    ax.text(x + 2.2, y + h - 9.2, "\n".join(lines), ha="left", va="top", fontsize=9.8,
            color=SOFT, linespacing=1.5)


def arrow(x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=18,
                                 linewidth=2, color="#777777"))


ax.text(1, 84.5, "PCB Edge Inspection: system overview", fontsize=19, fontweight="bold", color=INK, va="top")
ax.text(1, 80.2, "YOLOv8n defect detection served by FastAPI on a Jetson Orin Nano, with a single-image path and a live-stream path",
        fontsize=11.5, color=SOFT, va="top")

y0, h = 29, 44
w = 25
gap = 3.6
xs = [1 + i * (w + gap) for i in range(6)]

box(xs[0], y0, w, h, "Input",
    ["Upload an image", "", "or", "", "Live camera", "Logitech C270", "1280 x 720, USB"], BLUE, BLUE_BG)
box(xs[1], y0, w, h, "FastAPI backend",
    ["POST /inspect", "   one image", "POST /stream/step", "   latest camera frame", "POST /stream/start", "   new board / reset",
     "Dashboard served from", "the same app"], BLUE, BLUE_BG)
box(xs[2], y0, w, h, "YOLOv8n detector",
    ["TensorRT FP16", "Jetson Orin Nano", "416 x 416 input", "", "confidence floor 0.10", "", "missing_hole", "mouse_bite", "open_circuit"],
    BLUE, BLUE_BG)
box(xs[3], y0, w, h, "Frame quality check",
    ["Runs on the same frame", "as the detector. A frame", "that is too dark, bright", "or blurry is unusable.", "", "initial cutoffs:", "brightness 35 to 200", "sharpness >= 15", "",
     "(not yet tuned on", "real boards)"], ORANGE, ORANGE_BG)
box(xs[4], y0, w, h, "Decision engine",
    ["Single image:", " FAIL   conf >= 0.45", " UNCERTAIN  >= 0.10", " ERROR  on failure", " PASS  off by default", "",
     "Live stream:", " defect confirmed if seen", " in 3 of the last 5 frames"], GREEN, GREEN_BG, 13)
box(xs[5], y0, w, h, "Operator dashboard",
    ["Boxes drawn on video", "(solid = confirmed,", " dashed = unconfirmed)", "Verdict badge and reason", "Verdict strip, last 40",
     "frames", "Session summary and", "counters"], BLUE, BLUE_BG)

for i in range(5):
    arrow(xs[i] + w + 0.9, xs[i + 1] - 0.9, y0 + h / 2)

# measured results strip
cards = [
    ("Known-board test", "96.0% mAP@0.50", "116 images; test images share source\nphotos with training images", BLUE),
    ("Unseen-board test", "88.3% mAP@0.50", "263 images from 2 boards held out\nof training entirely", ORANGE),
    ("Upload path on the Jetson", "about 27 ms / image", "mean of 5 warm requests (smoke test),\nincludes decoding and quality check", GREEN),
    ("Live mode on the Jetson", "about 10 fps", "34 to 39 ms per step, measured in\ntwo screen recordings", GREEN),
]
cw = (168 - 3 * 2.5) / 4
for i, (t, big, small, col) in enumerate(cards):
    x = 1 + i * (cw + 2.5)
    ax.add_patch(FancyBboxPatch((x, 2.5), cw, 22, boxstyle="round,pad=0.3,rounding_size=1.4",
                                linewidth=1.5, edgecolor="#d5d7db", facecolor=GREY_BG))
    ax.add_patch(plt.Rectangle((x + 0.3, 2.9), 1.1, 21.2, color=col, linewidth=0))
    ax.text(x + 3.2, 22, t, fontsize=10.5, color=SOFT, va="top")
    ax.text(x + 3.2, 17.6, big, fontsize=16, fontweight="bold", color=INK, va="top")
    ax.text(x + 3.2, 10.8, small, fontsize=9.4, color=SOFT, va="top", linespacing=1.5)

fig.savefig(OUT, dpi=130, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
