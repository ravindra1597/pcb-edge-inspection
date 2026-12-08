"""
API-level tests for the live stream endpoints. The YOLO model and the camera
are replaced by stubs, so this runs without weights, a GPU or a webcam.
"""
import importlib
import sys
import types

import numpy as np
import pytest

SCRIPT = {"dets": []}  # detections the stub model returns for the next frame


class _T:
    def __init__(self, a):
        self.a = np.array(a, dtype=float)

    def __getitem__(self, i):
        return _T(self.a[i]) if self.a.ndim > 0 else self

    def __float__(self):
        return float(self.a)

    def __int__(self):
        return int(self.a)

    def tolist(self):
        return self.a.tolist()


class _Box:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = _T([cls]), _T([conf]), _T([xyxy])


class _Result:
    names = {0: "missing_hole", 1: "mouse_bite", 2: "open_circuit"}
    orig_shape = (240, 320)

    def __init__(self):
        self.boxes = [_Box(c, p, b) for c, p, b in SCRIPT["dets"]]


class _YOLO:
    def __init__(self, path):
        pass

    def predict(self, source, conf, device, verbose):
        return [_Result()]


class _FakeCamera:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.frame = np.clip(120 + rng.normal(0, 40, (240, 320, 3)), 0, 255).astype(np.uint8)
        self.ready = True
        self.fail_open = False

    def ensure_started(self):
        if self.fail_open:
            raise RuntimeError("Camera 0 could not be opened.")

    def wait_until_ready(self, timeout=5.0):
        return self.ready

    def get_frame(self):
        return self.frame.copy()

    def stop(self):
        pass

    def status(self):
        return {"running": True, "ready": self.ready, "error": None}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    (tmp_path / "model.pt").write_bytes(b"x")
    monkeypatch.setenv("PCB_MODEL_PATH", str(tmp_path / "model.pt"))
    for var in ("PCB_ALLOW_PASS", "PCB_FAIL_THRESHOLD", "PCB_UNCERTAIN_THRESHOLD", "PCB_CONF_FLOOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_YOLO))
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        monkeypatch.delitem(sys.modules, name)

    api = importlib.import_module("src.api")
    fake = _FakeCamera()
    monkeypatch.setattr(api, "camera", fake)
    SCRIPT["dets"] = []

    with TestClient(api.app) as c:
        c.fake_camera = fake
        yield c

    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        sys.modules.pop(name, None)


def step(client):
    r = client.post("/stream/step")
    assert r.status_code == 200
    return r.json()


def test_start_returns_empty_summary(client):
    s = client.post("/stream/start").json()
    assert s["frames"] == 0 and s["pass_enabled"] is False


def test_defect_is_confirmed_on_the_third_frame(client):
    client.post("/stream/start")
    SCRIPT["dets"] = [(1, 0.8, [10, 10, 50, 50])]
    results = [step(client) for _ in range(3)]
    assert [r["status"] for r in results] == ["UNCERTAIN", "UNCERTAIN", "FAIL"]
    last = results[-1]
    assert last["confirmed_defects"][0]["class_name"] == "mouse_bite"
    assert last["image_width"] == 320 and last["image_height"] == 240
    assert last["quality"]["ok"] is True
    assert last["thresholds"]["fail"] == 0.45
    assert last["summary"]["confirmed_defect_frames"] == {"mouse_bite": 1}
    assert last["summary"]["frames"] == 3


def test_clean_frames_are_uncertain_while_pass_is_disabled(client):
    client.post("/stream/start")
    r = step(client)
    assert r["status"] == "UNCERTAIN"
    assert "PASS is disabled" in r["reason"]


def test_new_board_resets_the_window(client):
    client.post("/stream/start")
    SCRIPT["dets"] = [(1, 0.8, [10, 10, 50, 50])]
    for _ in range(3):
        step(client)
    client.post("/stream/start")
    assert step(client)["status"] == "UNCERTAIN"


def test_camera_failure_is_an_error_status_not_an_http_error(client):
    client.post("/stream/start")
    client.fake_camera.fail_open = True
    r = step(client)
    assert r["status"] == "ERROR"
    assert "could not be opened" in r["reason"]
    assert r["summary"]["status_counts"]["ERROR"] == 1


def test_camera_not_ready_is_an_error_status(client):
    client.post("/stream/start")
    client.fake_camera.ready = False
    assert step(client)["status"] == "ERROR"


def test_summary_endpoint_matches_steps(client):
    client.post("/stream/start")
    for _ in range(4):
        step(client)
    assert client.get("/stream/summary").json()["frames"] == 4


def test_single_image_inspect_still_works(client, tmp_path):
    import cv2

    path = tmp_path / "board.jpg"
    cv2.imwrite(str(path), client.fake_camera.frame)
    SCRIPT["dets"] = [(0, 0.7, [10, 10, 50, 50])]
    with open(path, "rb") as f:
        r = client.post("/inspect", files={"file": ("board.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "FAIL" and body["image"] == "board.jpg"


def test_inspect_timer_includes_image_decoding(client, tmp_path, monkeypatch):
    """inference_pipeline_ms must cover reading the file, not only inference."""
    import time

    import cv2

    import src.backend as backend_module

    real_imread = cv2.imread

    def slow_imread(path, *args):
        time.sleep(0.15)
        return real_imread(path, *args)

    monkeypatch.setattr(backend_module.cv2, "imread", slow_imread)

    path = tmp_path / "board.jpg"
    cv2.imwrite(str(path), client.fake_camera.frame)
    with open(path, "rb") as f:
        body = client.post("/inspect", files={"file": ("board.jpg", f, "image/jpeg")}).json()

    assert body["inference_pipeline_ms"] >= 150
