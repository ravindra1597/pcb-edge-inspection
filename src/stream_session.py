"""
One live-inspection session: the stream decision logic plus running counters.

A session starts when the operator presses Start (or "New board") and keeps
counting until the next reset. It is pure Python (no camera, no model), so it
can be unit-tested directly.
"""
from collections import deque
from time import monotonic

from .stream_decider import StreamDecider

STATUSES = ("FAIL", "UNCERTAIN", "PASS", "ERROR")


class StreamSession:
    def __init__(self, decider: StreamDecider, history_size=40):
        self.decider = decider
        self.history_size = history_size
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Start a new board / new session."""
        self.decider.reset()
        self.status_counts = {s: 0 for s in STATUSES}
        self.confirmed_frames = {}   # class name -> frames with a confirmed defect
        self.unusable_frames = 0     # frames rejected by the quality check
        self.latency_sum = 0.0
        self.latency_max = 0.0
        self.latency_n = 0
        self.history = deque(maxlen=self.history_size)
        self.started_at = monotonic()
        self.last_status = None

    # ------------------------------------------------------------------
    def step(self, analysis, latency_ms):
        """
        analysis: output of PCBInspectionBackend.analyze_frame().
        Returns the stream decision for this frame.
        """
        quality = analysis["quality"]

        decision = self.decider.update(
            analysis["detections"],
            quality_ok=quality["ok"],
            quality_reason=quality["reason"],
        )

        if not quality["ok"]:
            self.unusable_frames += 1

        self._count(decision, latency_ms)
        return decision

    def step_error(self, message):
        """Camera or inference failure: counted, but not a board verdict."""
        decision = self.decider.update_error(message)
        self._count(decision, None)
        return decision

    def _count(self, decision, latency_ms):
        status = decision["status"]
        self.status_counts[status] += 1
        self.last_status = status
        self.history.append(status)

        # one count per class per frame, however many boxes it has
        for name in {d["class_name"] for d in decision["confirmed_defects"]}:
            self.confirmed_frames[name] = self.confirmed_frames.get(name, 0) + 1

        if latency_ms is not None:
            self.latency_sum += latency_ms
            self.latency_n += 1
            self.latency_max = max(self.latency_max, latency_ms)

    # ------------------------------------------------------------------
    def summary(self):
        elapsed = max(monotonic() - self.started_at, 1e-9)
        frames = sum(self.status_counts.values())
        return {
            "frames": frames,
            "elapsed_s": round(elapsed, 1),
            "fps": round(frames / elapsed, 1) if frames else 0.0,
            "avg_latency_ms": round(self.latency_sum / self.latency_n, 1) if self.latency_n else None,
            "max_latency_ms": round(self.latency_max, 1) if self.latency_n else None,
            "status_counts": dict(self.status_counts),
            "confirmed_defect_frames": dict(self.confirmed_frames),
            "unusable_frames": self.unusable_frames,
            "history": list(self.history),
            "last_status": self.last_status,
            "pass_enabled": self.decider.allow_pass,
        }
