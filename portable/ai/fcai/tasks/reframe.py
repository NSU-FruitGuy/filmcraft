"""AI Reframe: track the subject of a clip so a narrower (or wider) frame follows it.

Per analysed frame the subject point comes from, in order of preference:
1. faces (YuNet, OpenCV Zoo, MIT): the largest, most confident faces dominate;
2. people (RT-DETR R50, Apache-2.0), for people seen from behind or too small for a face;
3. visual saliency (frequency-tuned, Achanta et al. 2009) when there is nobody in shot.
The path is split at shot changes, gaps are filled from neighbouring frames, and it is smoothed
the way the Motion Preset asks (Slower / Default / Faster), with a small dead zone so the
frame holds still while the subject does.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import media, models
from ..jobs import Job, TaskError

SIGMA_SECONDS = {0: 1.2, 1: 0.6, 2: 0.25}  # Slower Motion, Default, Faster Motion
DEADBAND = {0: 0.05, 1: 0.03, 2: 0.015}


# ------------------------------------------------------------------------------- detectors
class Faces:
    def __init__(self, model_path: str):
        self.det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), 0.7, 0.3, 50)

    def __call__(self, rgb: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        h, w = rgb.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if faces is None:
            return []
        return [(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])) for f in faces]


class People:
    def __init__(self, path: str):
        torch = models.torch_mod()
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.torch = torch
        self.dev = models.device()
        self.proc = AutoImageProcessor.from_pretrained(path)
        self.model = AutoModelForObjectDetection.from_pretrained(path).to(self.dev).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.person = labels.get("person", 0)

    def __call__(self, rgb: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        torch = self.torch
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            inputs = self.proc(images=rgb, return_tensors="pt").to(self.dev)
            out = self.model(**inputs)
            res = self.proc.post_process_object_detection(out, target_sizes=torch.tensor([[h, w]]), threshold=0.5)[0]
        boxes = []
        for score, label, box in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
            if label == self.person:
                x0, y0, x1, y1 = box
                boxes.append((x0, y0, x1 - x0, y1 - y0, score))
        return boxes


def saliency_point(rgb: np.ndarray) -> tuple[float, float]:
    """Centroid of a frequency-tuned saliency map (Achanta et al. 2009: each pixel's Lab
    distance from the frame's mean colour), normalised 0..1, with a gentle pull to the centre."""
    small = cv2.resize(rgb, (96, max(8, int(96 * rgb.shape[0] / rgb.shape[1]))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
    sal = np.square(lab - lab.reshape(-1, 3).mean(0)).sum(axis=2)
    hh, ww = sal.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    sal *= 1.0 - 0.5 * (((xx + 0.5) / ww - 0.5) ** 2 + ((yy + 0.5) / hh - 0.5) ** 2)
    thr = np.quantile(sal, 0.85)
    m = np.where(sal >= thr, sal - thr, 0.0)
    s = m.sum()
    if s <= 1e-9:
        return 0.5, 0.5
    return float((m * (xx + 0.5)).sum() / s / ww), float((m * (yy + 0.5)).sum() / s / hh)


def subject_of(boxes, w: int, h: int, head_bias: float) -> tuple[float, float] | None:
    if not boxes:
        return None
    wts = np.array([(bw * bh) ** 0.75 * max(sc, 1e-3) for _, _, bw, bh, sc in boxes])
    big = wts.max()
    wts = np.where(wts >= big * 0.25, wts, wts * 0.1)  # small background faces count little
    xs = np.array([x + bw / 2 for x, _, bw, _, _ in boxes])
    ys = np.array([y + bh * head_bias for _, y, _, bh, _ in boxes])
    return float((xs * wts).sum() / wts.sum() / w), float((ys * wts).sum() / wts.sum() / h)


# ------------------------------------------------------------------------------- path logic
def shot_changes(frames: list[np.ndarray], threshold: float = 0.55) -> list[int]:
    """Indices where a new shot starts (always includes 0)."""
    cuts, prev = [0], None
    for i, f in enumerate(frames):
        hsv = cv2.cvtColor(cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL) < threshold:
            cuts.append(i)
        prev = hist
    return cuts


def fill_gaps(vals: list[tuple[float, float] | None]) -> np.ndarray:
    n = len(vals)
    known = [i for i, v in enumerate(vals) if v is not None]
    out = np.full((n, 2), 0.5)
    if not known:
        return out
    for i in range(n):
        if vals[i] is not None:
            out[i] = vals[i]
    ks = np.array(known)
    for c in range(2):
        out[:, c] = np.interp(np.arange(n), ks, out[ks, c])
    return out


def smooth(path: np.ndarray, rate: float, preset: int) -> np.ndarray:
    sigma = max(0.5, SIGMA_SECONDS.get(preset, 0.6) * rate)
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(path)
    for c in range(path.shape[1]):
        padded = np.pad(path[:, c], r, mode="edge")
        out[:, c] = np.convolve(padded, k, mode="valid")
    # dead zone: hold still while the subject stays near the framed point
    db = DEADBAND.get(preset, 0.03)
    held = out.copy()
    for i in range(1, len(out)):
        d = out[i] - held[i - 1]
        dist = float(np.hypot(*d))
        held[i] = held[i - 1] if dist < db else held[i - 1] + d * (1 - db / dist)
    # the dead zone lags; ease back toward the smoothed path so a held frame never drifts far
    return held * 0.5 + out * 0.5


def track(frames: list[np.ndarray], rate: float, preset: int, faces=None, people=None, progress=None) -> list[dict]:
    raw: list[tuple[float, float] | None] = []
    sources = []
    for i, f in enumerate(frames):
        h, w = f.shape[:2]
        p, src = None, "saliency"
        if faces is not None:
            p = subject_of(faces(f), w, h, head_bias=0.6)
            src = "face" if p else src
        if p is None and people is not None:
            p = subject_of(people(f), w, h, head_bias=0.3)
            src = "person" if p else src
        if p is None:
            p = saliency_point(f)
        raw.append(p)
        sources.append(src)
        if progress is not None:
            progress((i + 1) / len(frames))
    cuts = shot_changes(frames) + [len(frames)]
    path = np.zeros((len(frames), 2))
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = fill_gaps(raw[a:b])
        path[a:b] = smooth(seg, rate, preset)
    return [{"i": i, "u": round(float(u), 5), "v": round(float(v), 5), "source": s} for i, ((u, v), s) in enumerate(zip(path, sources))]


def run(job: Job, req: dict) -> dict:
    frames_in = req.get("frames") or []
    if not frames_in:
        raise TaskError("AI Reframe got no frames.", "bad_request")
    allow = bool(req.get("allowDownload", True))
    rate = float(req.get("rate", 8.0))
    preset = int(req.get("preset", 1))
    models.ensure("yunet", job, allow, share=(0.0, 0.02))
    faces = models.CACHE.get("yunet", lambda: Faces(str(models.path_of("yunet"))))
    people = None
    if req.get("people", True):
        try:
            models.ensure("rtdetr-r50", job, allow, share=(0.02, 0.1))
            people = models.CACHE.get("rtdetr-r50", lambda: People(str(models.path_of("rtdetr-r50"))))
        except Exception as e:  # noqa: BLE001 - faces and saliency still work
            job.progress(None, f"People detection unavailable ({e}); using faces and saliency")
    job.progress(0.1, "Reading frames…")
    frames = [media.read_rgb(p) for p in frames_in]
    points = track(frames, rate, preset, faces, people, lambda f: job.progress(0.1 + 0.85 * f, f"Analysing frame {int(f * len(frames))} of {len(frames)}"))
    counts = {s: sum(1 for p in points if p["source"] == s) for s in ("face", "person", "saliency")}
    return {"points": points, "counts": counts, "message": f"Tracked {len(points)} frames ({counts['face']} with faces)"}
