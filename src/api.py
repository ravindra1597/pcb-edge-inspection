from contextlib import asynccontextmanager
from pathlib import Path
import shutil
import tempfile
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .backend import PCBInspectionBackend
from .camera import CameraService
from .runtime_info import get_runtime_info
from .stream_decider import StreamDecider
from .stream_session import StreamSession


# The camera is opened lazily on first use, so the API still starts
# normally on machines without a camera (for example the Windows laptop).
camera = CameraService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    camera.stop()


app = FastAPI(
    title="PCB Edge Inspection API",
    description="Backend API for PCB defect detection and inspection decisions.",
    version="2.1.0",
    lifespan=lifespan,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static",
)

# Load model once when the API process starts.
backend = PCBInspectionBackend()

# What the backend is actually running on (static for the process).
RUNTIME_INFO = get_runtime_info(
    backend.detector.model_path,
    backend.detector.device,
)


# One live-inspection session at a time (one camera, one operator).
# It uses the same thresholds as the single-image path.
stream_session = StreamSession(
    StreamDecider(
        fail_threshold=backend.fail_threshold,
        uncertain_threshold=backend.uncertain_threshold,
        allow_pass=backend.allow_pass,
    )
)
stream_lock = Lock()


@app.get("/")
def root():
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
    }


@app.get("/runtime")
def runtime():
    """Device, engine, precision and input size the backend is running."""
    return RUNTIME_INFO


# ---------------------------------------------------------------
# Camera
# ---------------------------------------------------------------

def _start_camera_or_503():
    try:
        camera.ensure_started()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


@app.get("/camera/status")
def camera_status():
    return camera.status()


@app.get("/camera/stream")
def camera_stream():
    """Live MJPEG preview for the browser."""
    _start_camera_or_503()

    return StreamingResponse(
        camera.mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/camera/snapshot")
def camera_snapshot():
    """
    Return the current camera frame as a single JPEG.

    The frontend shows this exact frame and then sends it to
    /inspect, so the frame inspected is the frame the user saw.
    """
    _start_camera_or_503()

    if not camera.wait_until_ready(timeout=5.0):
        raise HTTPException(
            status_code=503,
            detail="Camera is not ready yet. Try again in a moment.",
        )

    jpeg = camera.get_jpeg(quality=95)

    if jpeg is None:
        raise HTTPException(
            status_code=503,
            detail="Could not capture a frame from the camera.",
        )

    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


# ---------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------

@app.post("/inspect")
async def inspect_pcb(file: UploadFile = File(...)):
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported file type. "
                "Please upload JPG, JPEG, PNG, or BMP."
            ),
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = Path(temp_file.name)

        result = backend.inspect(temp_path)

        # Replace temporary local filename with the original upload name.
        result["image"] = file.filename

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inspection failed: {str(exc)}",
        )

    finally:
        await file.close()

        if temp_path and temp_path.exists():
            temp_path.unlink()


# ---------------------------------------------------------------
# Live stream inspection
# ---------------------------------------------------------------

def _stream_payload(decision, analysis, latency_ms):
    return {
        "status": decision["status"],
        "reason": decision["reason"],
        "confirmed_defects": decision["confirmed_defects"],
        "unconfirmed_defects": decision["unconfirmed_defects"],
        "clean_frames": decision["clean_frames"],
        "frames_in_window": decision["frames_in_window"],
        "frame_count": decision["frame_count"],
        "detections": analysis["detections"] if analysis else [],
        "image_width": analysis["image_width"] if analysis else None,
        "image_height": analysis["image_height"] if analysis else None,
        "quality": analysis["quality"] if analysis else None,
        "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
        "thresholds": backend.thresholds(),
        "summary": stream_session.summary(),
    }


@app.post("/stream/start")
def stream_start():
    """Start a new live session (new board): clears the frame window and counters."""
    with stream_lock:
        stream_session.reset()
        return stream_session.summary()


@app.get("/stream/summary")
def stream_summary():
    with stream_lock:
        return stream_session.summary()


@app.post("/stream/step")
def stream_step():
    """
    Inspect the camera's latest frame and update the live session.

    The server takes the frame itself, so no image is uploaded. A camera or
    inference failure is returned as an ERROR status (HTTP 200) so the live
    view can keep running and show what went wrong.
    """
    with stream_lock:
        start = perf_counter()

        try:
            camera.ensure_started()

            if not camera.wait_until_ready(timeout=5.0):
                raise RuntimeError("Camera is not ready yet.")

            frame = camera.get_frame()

            if frame is None:
                raise RuntimeError("Could not capture a frame from the camera.")

            analysis = backend.analyze_frame(frame, label="camera")

        except Exception as exc:  # noqa: BLE001
            decision = stream_session.step_error(str(exc))
            return _stream_payload(decision, None, None)

        latency_ms = (perf_counter() - start) * 1000
        decision = stream_session.step(analysis, latency_ms)

        return _stream_payload(decision, analysis, latency_ms)
