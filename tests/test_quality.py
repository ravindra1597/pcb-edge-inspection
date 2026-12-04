from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quality import assess_frame_quality


def textured(brightness=128, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 40, (240, 320, 3))
    return np.clip(brightness + noise, 0, 255).astype(np.uint8)


def test_good_frame_ok():
    result = assess_frame_quality(textured())
    assert result["ok"] and result["reason"] == ""


def test_dark_frame():
    result = assess_frame_quality(textured(brightness=8))
    assert not result["ok"] and "dark" in result["reason"]


def test_bright_frame():
    result = assess_frame_quality(np.full((240, 320, 3), 250, np.uint8))
    assert not result["ok"] and "bright" in result["reason"]


def test_blurry_frame():
    import cv2

    blurred = cv2.GaussianBlur(textured(), (0, 0), 12)
    result = assess_frame_quality(blurred)
    assert not result["ok"] and "blur" in result["reason"]


def test_grayscale_input_supported():
    gray = textured()[..., 0]
    assert assess_frame_quality(gray)["ok"]


def test_empty_frame():
    assert not assess_frame_quality(None)["ok"]
    assert not assess_frame_quality(np.zeros((0, 0, 3), np.uint8))["ok"]


def test_washed_out_frame():
    # brightness ~210: above the 200 cutoff, below the old 225 one
    frame = np.clip(210 + np.random.default_rng(1).normal(0, 20, (240, 320, 3)), 0, 255).astype(np.uint8)
    result = assess_frame_quality(frame)
    assert not result["ok"] and "bright" in result["reason"]
