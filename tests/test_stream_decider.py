from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stream_decider import StreamDecider, iou


def det(cls="missing_hole", conf=0.8, box=(100, 100, 140, 140)):
    return {"class_id": 0, "class_name": cls, "confidence": conf, "bbox": list(box)}


def run(decider, frames):
    """frames: list of detection lists; returns the list of statuses."""
    return [decider.update(f)["status"] for f in frames]


def test_iou_basics():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_single_noisy_frame_does_not_fail():
    d = StreamDecider()
    statuses = run(d, [[], [], [det()], [], []])
    assert "FAIL" not in statuses
    assert statuses[2] == "UNCERTAIN"  # seen once: possible, not confirmed


def test_defect_confirmed_after_k_frames():
    d = StreamDecider(window=5, k=3)
    statuses = run(d, [[det()], [det()], [det()]])
    assert statuses == ["UNCERTAIN", "UNCERTAIN", "FAIL"]


def test_k_of_n_allows_misses():
    d = StreamDecider(window=5, k=3)
    statuses = run(d, [[det()], [], [det()], [], [det()]])
    assert statuses[-1] == "FAIL"


def test_detections_at_different_places_do_not_confirm():
    d = StreamDecider(window=5, k=3)
    boxes = [(0, 0, 30, 30), (200, 200, 230, 230), (400, 100, 430, 130)]
    statuses = run(d, [[det(box=b)] for b in boxes])
    assert "FAIL" not in statuses


def test_different_class_does_not_confirm():
    d = StreamDecider(window=5, k=3)
    frames = [[det("missing_hole")], [det("mouse_bite")], [det("open_circuit")]]
    assert "FAIL" not in run(d, frames)


def test_slightly_moving_defect_still_confirms():
    d = StreamDecider(window=5, k=3, iou_threshold=0.3)
    frames = [[det(box=(100 + i * 3, 100, 140 + i * 3, 140))] for i in range(3)]
    assert run(d, frames)[-1] == "FAIL"


def test_low_confidence_defect_confirmed_is_uncertain_not_fail():
    d = StreamDecider(window=5, k=3)
    result = None
    for _ in range(3):
        result = d.update([det(conf=0.5)])
    assert result["status"] == "UNCERTAIN"
    assert result["confirmed_defects"]


def test_detections_below_uncertain_threshold_are_ignored():
    d = StreamDecider(allow_pass=True, clean_needed=3)
    statuses = run(d, [[det(conf=0.3)]] * 3)
    assert statuses[-1] == "PASS"


def test_pass_disabled_by_default():
    d = StreamDecider(clean_needed=3)
    assert set(run(d, [[]] * 10)) == {"UNCERTAIN"}


def test_pass_needs_consecutive_clean_frames():
    d = StreamDecider(allow_pass=True, clean_needed=5)
    statuses = run(d, [[]] * 5)
    assert statuses[:4] == ["UNCERTAIN"] * 4
    assert statuses[4] == "PASS"


def test_possible_defect_resets_clean_run():
    d = StreamDecider(allow_pass=True, clean_needed=3)
    statuses = run(d, [[], [], [det(conf=0.5)], [], []])
    assert "PASS" not in statuses
    assert d.update([])["status"] == "PASS"  # third clean frame in a row


def test_bad_quality_frame_never_counts_as_clean():
    d = StreamDecider(allow_pass=True, clean_needed=3)
    d.update([])
    d.update([])
    result = d.update([], quality_ok=False, quality_reason="image too dark")
    assert result["status"] == "UNCERTAIN"
    assert "too dark" in result["reason"]
    assert result["clean_frames"] == 0
    assert d.update([])["status"] == "UNCERTAIN"  # must start counting again


def test_fail_clears_when_defect_leaves_window():
    d = StreamDecider(window=5, k=3)
    run(d, [[det()]] * 3)
    statuses = run(d, [[]] * 5)
    assert statuses[-1] == "UNCERTAIN"  # PASS disabled, but no longer FAIL


def test_reset_for_new_board():
    d = StreamDecider(window=5, k=3)
    run(d, [[det()]] * 3)
    d.reset()
    assert d.update([det()])["status"] == "UNCERTAIN"


def test_error_is_not_a_verdict():
    d = StreamDecider(allow_pass=True, clean_needed=2)
    d.update([])
    result = d.update_error("camera disconnected")
    assert result["status"] == "ERROR"
    assert d.update([])["status"] == "UNCERTAIN"  # clean run was reset


def test_invalid_k_rejected():
    for k in (0, 6):
        try:
            StreamDecider(window=5, k=k)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
