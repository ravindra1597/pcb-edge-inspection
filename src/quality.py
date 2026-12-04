"""
Frame quality check.

A frame that is too dark, too bright or blurred cannot be trusted as evidence
that a board is clean. "No detection" on such a frame must not become PASS.

Defaults are deliberately loose and are meant to be calibrated on real camera
frames (see Phase 2 plan); they only catch clearly unusable frames.
"""
import numpy as np


def assess_frame_quality(
    image,
    min_brightness=35.0,
    max_brightness=200.0,
    min_sharpness=15.0,
):
    """
    image: numpy array, BGR/RGB (H, W, 3) or grayscale (H, W), uint8.

    Returns a dict:
        ok         True if the frame is usable
        reason     "" if ok, otherwise a short human-readable reason
        brightness mean grayscale level (0-255)
        sharpness  variance of the Laplacian (higher = sharper)
    """
    import cv2  # imported here so the module can be imported without OpenCV

    if image is None or getattr(image, "size", 0) == 0:
        return {"ok": False, "reason": "empty frame", "brightness": 0.0, "sharpness": 0.0}

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < min_brightness:
        reason = "image too dark"
    elif brightness > max_brightness:
        reason = "image too bright"
    elif sharpness < min_sharpness:
        reason = "image too blurry"
    else:
        reason = ""

    return {
        "ok": reason == "",
        "reason": reason,
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 2),
    }
