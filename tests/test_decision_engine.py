from pathlib import Path
import sys

# Allow imports from src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from decision_engine import make_decision


def test_fail():
    detections = [
        {
            "class_id": 0,
            "class_name": "missing_hole",
            "confidence": 0.82,
            "bbox": [10, 20, 30, 40],
        }
    ]

    result = make_decision(detections)

    assert result["status"] == "FAIL"
    print("FAIL case passed")


def test_uncertain_low_confidence():
    detections = [
        {
            "class_id": 2,
            "class_name": "open_circuit",
            "confidence": 0.50,
            "bbox": [10, 20, 30, 40],
        }
    ]

    result = make_decision(detections)

    assert result["status"] == "UNCERTAIN"
    print("Low-confidence UNCERTAIN case passed")


def test_uncertain_no_detection():
    result = make_decision([])

    assert result["status"] == "UNCERTAIN"
    print("No-detection UNCERTAIN case passed")




# ---------------------------------------------------------------------
# Phase 2: PASS state and frame quality
# ---------------------------------------------------------------------

def test_pass_is_off_by_default():
    # Old behaviour is preserved: no detection -> UNCERTAIN
    assert make_decision([])["status"] == "UNCERTAIN"


def test_pass_when_enabled_and_frame_usable():
    result = make_decision([], allow_pass=True)
    assert result["status"] == "PASS"


def test_no_pass_on_unusable_frame():
    result = make_decision([], allow_pass=True, quality_ok=False, quality_reason="image too dark")
    assert result["status"] == "UNCERTAIN"
    assert "too dark" in result["reason"]


def test_defect_still_fails_on_poor_quality_frame():
    detections = [
        {"class_id": 1, "class_name": "mouse_bite", "confidence": 0.9, "bbox": [0, 0, 10, 10]}
    ]
    result = make_decision(detections, allow_pass=True, quality_ok=False)
    assert result["status"] == "FAIL"


def test_low_confidence_blocks_pass():
    detections = [
        {"class_id": 2, "class_name": "open_circuit", "confidence": 0.45, "bbox": [0, 0, 10, 10]}
    ]
    result = make_decision(detections, allow_pass=True)
    assert result["status"] == "UNCERTAIN"


def test_boundaries():
    def det(c):
        return [{"class_id": 0, "class_name": "missing_hole", "confidence": c, "bbox": [0, 0, 5, 5]}]

    assert make_decision(det(0.60))["status"] == "FAIL"
    assert make_decision(det(0.5999))["status"] == "UNCERTAIN"
    assert make_decision(det(0.40), allow_pass=True)["status"] == "UNCERTAIN"
    assert make_decision(det(0.3999), allow_pass=True)["status"] == "PASS"


if __name__ == "__main__":
    test_fail()
    test_uncertain_low_confidence()
    test_uncertain_no_detection()
    test_pass_is_off_by_default()
    test_pass_when_enabled_and_frame_usable()
    test_no_pass_on_unusable_frame()
    test_defect_still_fails_on_poor_quality_frame()
    test_low_confidence_blocks_pass()
    test_boundaries()

    print("\nAll decision-engine tests passed.")
