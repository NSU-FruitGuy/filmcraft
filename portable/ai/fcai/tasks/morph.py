"""AI Smooth Cut: a flow-based morph across a jump cut, rendered with RIFE.

For each frame of the transition the editor sends the outgoing clip's frame (A) and the
incoming clip's frame (B) at that moment (each held at its last/first frame when the media has
no handles). RIFE warps A and B toward each other and blends them at an eased time, so a
speaker's head slides from one position to the other instead of jumping. Without RIFE weights a
plain cross-dissolve would be the result, so the weights are required here.
"""

from __future__ import annotations

import pathlib

from .. import media, models
from ..jobs import Job, TaskError


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def run(job: Job, req: dict, interp_factory=None) -> dict:
    pairs = req.get("pairs") or []
    if not pairs:
        raise TaskError("AI Smooth Cut got no frames.", "bad_request")
    out_dir = pathlib.Path(req["outDir"])
    stem = req.get("stem", "morph_cut")
    w, h = (int(v) for v in req["sourceSize"])
    if interp_factory is None:
        models.ensure("rife-4.25", job, bool(req.get("allowDownload", True)), share=(0.0, 0.05))
        from ..rife import Rife

        job.progress(0.05, "Loading RIFE…")
        rife = models.CACHE.get("rife-4.25", lambda: Rife(str(models.path_of("rife-4.25")), models.device()))
        interp = rife.interpolate
    else:
        interp = interp_factory()
    n = len(pairs)
    frames = []
    for i, pr in enumerate(pairs):
        a = media.resize(media.read_rgb(pr["a"]), (w, h))
        b = media.resize(media.read_rgb(pr["b"]), (w, h))
        t = ease((i + 0.5) / n) if "t" not in pr else float(pr["t"])
        frames.append(a if t <= 0 else b if t >= 1 else interp(a, b, t))
        job.progress(0.05 + 0.9 * (i + 1) / n, f"Morphing frame {i + 1} of {n}")
    written = media.write_sequence(out_dir, stem, frames)
    return {"video": {"first": written[0], "count": n, "fps": float(req["fps"]), "width": w, "height": h}, "message": f"Rendered {n} frames"}
