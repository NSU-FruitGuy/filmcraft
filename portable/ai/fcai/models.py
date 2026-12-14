"""The open models the tools use: where they come from, their licences, and downloads.

Every model is fetched on first use (or from AI Setup) into <portable root>/models/<id>/.
Nothing is downloaded without the person asking for a tool that needs it.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import ssl
import threading
import time
import urllib.request

from . import paths
from .jobs import Cancelled, Job, TaskError

REGISTRY: dict[str, dict] = {
    "wan-vace-1.3b": {
        "title": "Wan 2.1 VACE 1.3B",
        "used_for": "AI Extend Clip (video)",
        "kind": "hf",
        "repo": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        "revision": "main",
        "allow": ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"],
        "approx_bytes": 18_600_000_000,
        "license": "Apache-2.0",
        "url": "https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers",
    },
    "rife-4.25": {
        "title": "RIFE 4.25 frame interpolation",
        "used_for": "AI Smooth Cut, and AI Extend Clip frame timing",
        "kind": "url",
        "urls": [
            "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl",
        ],
        "file": "flownet_v4.25.pkl",
        "bytes": 24_636_301,
        "sha256": "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2",
        "license": "MIT",
        "url": "https://github.com/hzwer/Practical-RIFE",
    },
    "yunet": {
        "title": "YuNet face detector (OpenCV Zoo)",
        "used_for": "AI Reframe",
        "kind": "url",
        "urls": [
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        ],
        "file": "face_detection_yunet_2023mar.onnx",
        "bytes": 232_589,
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "license": "MIT",
        "url": "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
    },
    "rtdetr-r50": {
        "title": "RT-DETR R50 object detector",
        "used_for": "AI Reframe (people seen from behind or far away)",
        "kind": "hf",
        "repo": "PekingU/rtdetr_r50vd",
        "revision": "main",
        "allow": ["config.json", "preprocessor_config.json", "model.safetensors"],
        "approx_bytes": 172_000_000,
        "license": "Apache-2.0",
        "url": "https://huggingface.co/PekingU/rtdetr_r50vd",
    },
}

_locks: dict[str, threading.Lock] = {k: threading.Lock() for k in REGISTRY}


def model_dir(mid: str) -> pathlib.Path:
    return paths.MODELS / mid


def _marker(mid: str) -> pathlib.Path:
    return model_dir(mid) / ".complete.json"


def installed(mid: str) -> bool:
    return _marker(mid).is_file()


def path_of(mid: str) -> pathlib.Path:
    spec = REGISTRY[mid]
    return model_dir(mid) / spec["file"] if spec["kind"] == "url" else model_dir(mid)


def size_text(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def status() -> list[dict]:
    out = []
    for mid, s in REGISTRY.items():
        n = s.get("bytes") or s.get("approx_bytes") or 0
        out.append({
            "id": mid, "title": s["title"], "usedFor": s["used_for"], "license": s["license"],
            "url": s["url"], "bytes": n, "size": size_text(n), "installed": installed(mid),
        })
    return out


def need(mid: str) -> pathlib.Path:
    """The model's path, or a `model_missing` error the editor turns into a download offer."""
    if installed(mid):
        return path_of(mid)
    s = REGISTRY[mid]
    n = s.get("bytes") or s.get("approx_bytes") or 0
    raise TaskError(
        f"{s['title']} is not downloaded yet ({size_text(n)}, {s['license']}).",
        "model_missing", model=mid, title=s["title"], size=size_text(n), license=s["license"],
    )


def ensure(mid: str, job: Job | None, allow_download: bool, share: tuple[float, float] = (0.0, 1.0)) -> pathlib.Path:
    """The model's path; downloads it first when allowed (progress mapped into `share`)."""
    if installed(mid):
        return path_of(mid)
    if not allow_download:
        need(mid)
    download(mid, job, share)
    return path_of(mid)


# ---------------------------------------------------------------------------------- downloads
def _ssl_context() -> ssl.SSLContext:
    try:  # the Windows certificate store (proxies with their own CA work as they do in the browser)
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:  # noqa: BLE001
        pass
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def _dir_bytes(d: pathlib.Path) -> int:
    total = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def download(mid: str, job: Job | None, share: tuple[float, float] = (0.0, 1.0)) -> None:
    spec = REGISTRY[mid]
    lo, hi = share
    with _locks[mid]:
        if installed(mid):
            return
        d = model_dir(mid)
        d.mkdir(parents=True, exist_ok=True)

        def report(done: int, total: int) -> None:
            if job is not None:
                frac = done / total if total else 0.0
                job.progress(lo + (hi - lo) * min(frac, 1.0), f"Downloading {spec['title']}: {size_text(done)} of {size_text(total)}")

        if spec["kind"] == "url":
            _download_url(spec, d, report, job)
        else:
            _download_hf(spec, d, report, job)
        _marker(mid).write_text(json.dumps({"id": mid, "at": time.time(), "license": spec["license"]}))


def _download_url(spec: dict, d: pathlib.Path, report, job: Job | None) -> None:
    target = d / spec["file"]
    part = d / (spec["file"] + ".part")
    errors = []
    for url in spec["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FilmCraft-AI/1.0"})
            with urllib.request.urlopen(req, context=_ssl_context(), timeout=60) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or spec.get("bytes") or 0)
                h, done = hashlib.sha256(), 0
                while True:
                    if job is not None:
                        job.check()
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    report(done, total)
            if spec.get("sha256") and h.hexdigest() != spec["sha256"]:
                raise ValueError(f"checksum mismatch ({h.hexdigest()[:12]}…)")
            os.replace(part, target)
            return
        except Exception as e:  # noqa: BLE001 - try the next mirror
            if isinstance(e, Cancelled):
                part.unlink(missing_ok=True)
                raise
            errors.append(f"{url}: {e}")
            part.unlink(missing_ok=True)
    raise TaskError("Download failed. " + " | ".join(errors), "download_failed")


def _download_hf(spec: dict, d: pathlib.Path, report, job: Job | None) -> None:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as e:  # pragma: no cover - part of the engine's requirements
        raise TaskError(f"huggingface_hub is missing: {e}", "setup")
    import fnmatch

    api = HfApi()
    try:
        entries = [e for e in api.list_repo_tree(spec["repo"], revision=spec["revision"], recursive=True) if hasattr(e, "size") and getattr(e, "size", None) is not None]
    except Exception as e:  # noqa: BLE001
        raise TaskError(f"Cannot reach Hugging Face to download {spec['title']}: {e}", "download_failed")
    files = [(e.path, e.size) for e in entries if any(fnmatch.fnmatch(e.path, p) for p in spec["allow"])]
    if not files:
        raise TaskError(f"{spec['repo']} has none of the expected files", "download_failed")
    total = sum(s for _, s in files)
    done_before = 0
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.5):
            report(min(total, _dir_bytes(d)), total)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    try:
        for path, size in files:
            if job is not None:
                job.check()
            dest = d / path
            if dest.is_file() and dest.stat().st_size == size:
                done_before += size
                continue
            hf_hub_download(spec["repo"], path, revision=spec["revision"], local_dir=str(d))
    except Exception as e:  # noqa: BLE001
        if isinstance(e, Cancelled):
            raise
        raise TaskError(f"Download of {spec['title']} failed: {e}. Run the tool again to resume.", "download_failed")
    finally:
        stop.set()
    # local_dir keeps resumable metadata in .cache; it is not needed once complete
    shutil.rmtree(d / ".cache", ignore_errors=True)
    report(total, total)


# ------------------------------------------------------------------------------- runtime bits
def torch_mod():
    """PyTorch, made safe for computers without an NVIDIA driver.

    The CUDA builds of PyTorch crash (access violation) in torch.cuda.is_current_stream_capturing()
    when no CUDA driver is present, and transformers calls it while encoding prompts. Without a
    CUDA device nothing can be capturing, so the answer is False."""
    import torch

    if not getattr(torch, "_fcai_safe", False):
        try:
            if not torch.cuda.is_available():
                torch.cuda.is_current_stream_capturing = lambda: False
        except Exception:  # noqa: BLE001
            pass
        torch._fcai_safe = True
    return torch


def device():
    torch = torch_mod()

    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def gpu_info() -> dict:
    try:
        torch = torch_mod()

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"cuda": True, "name": p.name, "vram_gb": round(p.total_memory / 2**30, 1), "torch": torch.__version__}
        return {"cuda": False, "name": "CPU only", "torch": torch.__version__}
    except Exception as e:  # noqa: BLE001
        return {"cuda": False, "name": f"PyTorch unavailable: {e}"}


class Cache:
    """Loaded pipelines kept between jobs, dropped after `idle` seconds without use."""

    def __init__(self, idle: float = 600.0):
        self.idle = idle
        self.items: dict[str, tuple[object, float]] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._reaper, daemon=True, name="fcai-cache").start()

    def get(self, key: str, load):
        with self.lock:
            hit = self.items.get(key)
            if hit is not None:
                self.items[key] = (hit[0], time.time())
                return hit[0]
        obj = load()
        with self.lock:
            # one big pipeline at a time: 16 GB cards cannot hold two
            if key.startswith("pipe:"):
                for k in [k for k in self.items if k.startswith("pipe:")]:
                    del self.items[k]
                _free()
            self.items[key] = (obj, time.time())
        return obj

    def clear(self) -> None:
        with self.lock:
            self.items.clear()
        _free()

    def _reaper(self) -> None:
        while True:
            time.sleep(30)
            now = time.time()
            with self.lock:
                stale = [k for k, (_, t) in self.items.items() if now - t > self.idle]
                for k in stale:
                    del self.items[k]
            if stale:
                _free()


def _free() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


CACHE = Cache()
