from src.stream_decider import StreamDecider
from src.stream_session import StreamSession


def det(cls="mouse_bite", conf=0.8, box=(10, 10, 50, 50)):
    return {"class_name": cls, "confidence": conf, "bbox": list(box)}


def analysis(detections=None, ok=True, reason=""):
    return {
        "detections": detections or [],
        "quality": {"ok": ok, "reason": reason, "brightness": 100, "sharpness": 100},
    }


def make(allow_pass=False):
    return StreamSession(
        StreamDecider(fail_threshold=0.45, uncertain_threshold=0.10, allow_pass=allow_pass)
    )


def test_counts_and_confirmed_defect_tally():
    s = make()
    for _ in range(3):
        s.step(analysis([det()]), latency_ms=30)
    summary = s.summary()
    assert summary["frames"] == 3
    # frames 1 and 2 are unconfirmed (UNCERTAIN), frame 3 is confirmed (FAIL)
    assert summary["status_counts"]["UNCERTAIN"] == 2
    assert summary["status_counts"]["FAIL"] == 1
    assert summary["confirmed_defect_frames"] == {"mouse_bite": 1}
    assert summary["avg_latency_ms"] == 30.0
    assert summary["last_status"] == "FAIL"


def test_two_boxes_of_one_class_count_once_per_frame():
    s = make()
    boxes = [det(box=(10, 10, 50, 50)), det(box=(200, 200, 240, 240))]
    for _ in range(3):
        s.step(analysis(boxes), latency_ms=10)
    assert s.summary()["confirmed_defect_frames"] == {"mouse_bite": 1}


def test_unusable_frames_are_counted_and_never_fail():
    s = make()
    for _ in range(4):
        d = s.step(analysis(ok=False, reason="image too dark"), latency_ms=5)
        assert d["status"] == "UNCERTAIN"
    assert s.summary()["unusable_frames"] == 4


def test_error_is_counted_separately_and_has_no_latency():
    s = make()
    d = s.step_error("Camera is not ready yet.")
    assert d["status"] == "ERROR"
    summary = s.summary()
    assert summary["status_counts"]["ERROR"] == 1
    assert summary["avg_latency_ms"] is None


def test_reset_clears_everything_including_the_frame_window():
    s = make()
    for _ in range(3):
        s.step(analysis([det()]), latency_ms=20)
    s.reset()
    summary = s.summary()
    assert summary["frames"] == 0 and summary["history"] == []
    # a single detection after reset must not be confirmed by old frames
    d = s.step(analysis([det()]), latency_ms=20)
    assert d["status"] == "UNCERTAIN"


def test_history_is_capped():
    s = StreamSession(StreamDecider(), history_size=5)
    for _ in range(12):
        s.step(analysis(), latency_ms=1)
    assert len(s.summary()["history"]) == 5


def test_pass_flag_is_reported():
    assert make(allow_pass=True).summary()["pass_enabled"] is True
    assert make(allow_pass=False).summary()["pass_enabled"] is False
