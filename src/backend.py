import os
from pathlib import Path
from time import perf_counter

import cv2

from .inference import PCBDefectDetector
from .decision_engine import make_decision
from .quality import assess_frame_quality


def _env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# Operating thresholds chosen on the validation split
# (scripts/calibrate_thresholds.py, results/phase2/calibration/).
# They can be overridden with environment variables.
CONF_FLOOR = _env_float("PCB_CONF_FLOOR", 0.10)
FAIL_THRESHOLD = _env_float("PCB_FAIL_THRESHOLD", 0.45)
UNCERTAIN_THRESHOLD = _env_float("PCB_UNCERTAIN_THRESHOLD", 0.10)

# PASS is OFF unless explicitly enabled. It was validated on defect-free
# CROPS of known boards only, not on complete defect-free boards.
ALLOW_PASS = os.getenv("PCB_ALLOW_PASS", "0").strip().lower() in ("1", "true", "yes")


class PCBInspectionBackend:
    """
    End-to-end PCB inspection backend.

    Pipeline:
        image
        -> frame quality check
        -> YOLO inference
        -> structured detections
        -> decision engine
        -> structured inspection result
    """

    def __init__(
        self,
        confidence_threshold=CONF_FLOOR,
        fail_threshold=FAIL_THRESHOLD,
        uncertain_threshold=UNCERTAIN_THRESHOLD,
        allow_pass=ALLOW_PASS,
    ):
        if confidence_threshold > uncertain_threshold:
            raise ValueError(
                "The detector confidence floor must not be above the "
                "UNCERTAIN threshold, or low-confidence detections are lost."
            )

        self.detector = PCBDefectDetector(
            confidence_threshold=confidence_threshold
        )

        self.fail_threshold = fail_threshold
        self.uncertain_threshold = uncertain_threshold
        self.allow_pass = allow_pass

    def thresholds(self):
        return {
            "confidence_floor": self.detector.confidence_threshold,
            "fail": self.fail_threshold,
            "uncertain": self.uncertain_threshold,
            "pass_enabled": self.allow_pass,
        }

    def inspect(self, image_path):
        start_time = perf_counter()

        detection_result = self.detector.predict(image_path)

        quality = assess_frame_quality(cv2.imread(str(image_path)))

        decision = make_decision(
            detection_result["detections"],
            fail_threshold=self.fail_threshold,
            uncertain_threshold=self.uncertain_threshold,
            quality_ok=quality["ok"],
            quality_reason=quality["reason"],
            allow_pass=self.allow_pass,
        )

        elapsed_ms = (perf_counter() - start_time) * 1000

        return {
            "image": detection_result["image"],
            "image_width": detection_result["image_width"],
            "image_height": detection_result["image_height"],
            "status": decision["status"],
            "reason": decision["reason"],
            "defect_count": detection_result["defect_count"],
            "detections": detection_result["detections"],
            "quality": quality,
            "thresholds": self.thresholds(),
            "inference_pipeline_ms": round(elapsed_ms, 2),
        }


if __name__ == "__main__":
    backend = PCBInspectionBackend()

    test_images = list(
        Path("data/pcb_defects/valid/images").glob("*")
    )

    if not test_images:
        raise FileNotFoundError("No validation images found.")

    result = backend.inspect(test_images[0])

    print("\n=== PCB BACKEND RESULT ===")

    for key, value in result.items():
        print(f"{key}: {value}")
