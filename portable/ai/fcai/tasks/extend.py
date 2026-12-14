"""AI Extend Clip: video (Wan 2.1 VACE) and/or ambient audio (granular continuation)."""

from __future__ import annotations

import pathlib

from .. import media
from ..jobs import Job, TaskError
from . import extend_audio, extend_video


def run(job: Job, req: dict) -> dict:
    want_video = bool(req.get("frames"))
    want_audio = bool(req.get("audio"))
    if not (want_video or want_audio):
        raise TaskError("Select a clip with video or audio to extend.", "bad_request")
    out: dict = {}
    if want_audio:
        a = req["audio"]
        x, sr = media.read_wav(a["path"])
        seconds = float(a.get("seconds") or req.get("seconds") or 2.0)
        if req.get("edge") == "start":
            x = x[::-1]
        y = extend_audio.extend(x, sr, seconds, seed=int(req.get("seed", 0)))
        if req.get("edge") == "start":
            y = y[::-1]
        p = pathlib.Path(req["outDir"]) / f"{req.get('stem', 'generative_extend')}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        media.write_wav(p, y, sr)
        out["audio"] = {"path": str(p), "seconds": len(y) / sr, "sampleRate": sr}
        job.progress(0.02 if want_video else 1.0, "Audio extended")
    if want_video:
        out.update(extend_video.run(job, req))
    parts = [p for p in ("video", "audio") if p in out]
    out["message"] = "Extended " + " and ".join(parts)
    return out
