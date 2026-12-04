"""
Stream-level decision logic.

A single frame can contain a false detection (glare, reflection, noise).
StreamDecider only reports a defect once it has been seen consistently:

    * A defect is CONFIRMED when a detection of the same class, at an
      overlapping location (IoU >= iou_threshold), appears in at least k of the
      last N frames (default 3 of 5).
    * FAIL     - at least one confirmed defect with confidence >= fail_threshold.
    * PASS     - only if allow_pass is True, and the last clean_needed frames in
                 a row were usable and had no detection above uncertain_threshold.
    * UNCERTAIN - everything else, with a reason that says what is missing.
    * ERROR    - set by update_error(); never a verdict about the board.

PASS is disabled by default (allow_pass=False) until it has been validated on
defect-free images.

Pure Python: no camera, no model, no OpenCV. Feed it the detections of each frame.
"""
from collections import deque


def iou(a, b):
    """Intersection over union of two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class StreamDecider:
    def __init__(
        self,
        window=5,
        k=3,
        clean_needed=5,
        iou_threshold=0.3,
        fail_threshold=0.60,
        uncertain_threshold=0.40,
        allow_pass=False,
    ):
        if not 1 <= k <= window:
            raise ValueError("k must be between 1 and window")
        self.window = window
        self.k = k
        self.clean_needed = clean_needed
        self.iou_threshold = iou_threshold
        self.fail_threshold = fail_threshold
        self.uncertain_threshold = uncertain_threshold
        self.allow_pass = allow_pass
        self.reset()

    def reset(self):
        """Call when a new board is placed in front of the camera."""
        self.frames = deque(maxlen=self.window)  # each item: list of detections (usable frame) or None
        self.clean_run = 0
        self.frame_count = 0

    # ------------------------------------------------------------------
    def update(self, detections, quality_ok=True, quality_reason=""):
        """
        detections: list of {"class_name", "confidence", "bbox": [x1,y1,x2,y2]}
                    for ONE frame (already above the detector's confidence floor).
        quality_ok: result of the frame-quality check.
        """
        self.frame_count += 1
        relevant = [d for d in detections if d["confidence"] >= self.uncertain_threshold]

        if quality_ok:
            self.frames.append(relevant)
            self.clean_run = self.clean_run + 1 if not relevant else 0
        else:
            self.frames.append(None)  # unusable frame: no evidence either way
            self.clean_run = 0

        confirmed, unconfirmed = self._confirm(relevant) if quality_ok else ([], [])
        reliable = [d for d in confirmed if d["confidence"] >= self.fail_threshold]

        if reliable:
            names = sorted({d["class_name"] for d in reliable})
            status = "FAIL"
            reason = f"Confirmed defect(s) in {self.k} of the last {self.window} frames: {', '.join(names)}"
        elif confirmed:
            status = "UNCERTAIN"
            reason = "Defect seen consistently but only at low confidence. Manual review recommended."
        elif unconfirmed:
            status = "UNCERTAIN"
            reason = f"Possible defect in this frame, not yet confirmed (needs {self.k} of {self.window} frames)."
        elif not quality_ok:
            status = "UNCERTAIN"
            reason = f"Frame not usable: {quality_reason or 'poor image quality'}."
        elif self.allow_pass and self.clean_run >= self.clean_needed:
            status = "PASS"
            reason = f"{self.clean_run} consecutive clean frames."
        elif self.allow_pass:
            status = "UNCERTAIN"
            reason = f"Clean so far: {self.clean_run} of {self.clean_needed} frames needed for PASS."
        else:
            status = "UNCERTAIN"
            reason = "No defect detected, but PASS is disabled until it is validated on defect-free boards."

        return {
            "status": status,
            "reason": reason,
            "confirmed_defects": confirmed,
            "unconfirmed_defects": unconfirmed,
            "clean_frames": self.clean_run,
            "frames_in_window": len(self.frames),
            "frame_count": self.frame_count,
        }

    def update_error(self, message):
        """Camera or inference failure. Not a statement about the board."""
        self.clean_run = 0
        return {
            "status": "ERROR",
            "reason": message,
            "confirmed_defects": [],
            "unconfirmed_defects": [],
            "clean_frames": 0,
            "frames_in_window": len(self.frames),
            "frame_count": self.frame_count,
        }

    # ------------------------------------------------------------------
    def _confirm(self, current):
        """Split the current frame's detections into confirmed / unconfirmed."""
        confirmed, unconfirmed = [], []
        past = [f for f in list(self.frames)[:-1] if f]  # earlier usable frames with detections
        for det in current:
            support = 1  # the current frame itself
            for frame in past:
                if any(
                    other["class_name"] == det["class_name"]
                    and iou(det["bbox"], other["bbox"]) >= self.iou_threshold
                    for other in frame
                ):
                    support += 1
            (confirmed if support >= self.k else unconfirmed).append(det)
        return confirmed, unconfirmed
