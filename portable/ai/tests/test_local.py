"""Engine tests that need no PyTorch: media I/O, audio extension, reframe tracking, the HTTP
API and job flow, and AI Extend Clip's planning/retiming with a stand-in pipeline.

Run: python -I -m pytest -q ai/tests/test_local.py   (or python ai/tests/test_local.py)
Set FCAI_TEST_YUNET=<onnx> and FCAI_TEST_FACE=<jpg> to also run the real face detector.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import types
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fcai import media  # noqa: E402
from fcai.jobs import Job, JobManager  # noqa: E402
from fcai.tasks import extend_audio, extend_video, morph, reframe  # noqa: E402

TMP = pathlib.Path(tempfile.mkdtemp(prefix="fcai-test-"))


def test_png_and_wav_round_trip():
    img = (np.random.default_rng(1).random((37, 53, 3)) * 255).astype(np.uint8)
    p = TMP / "é ü.png"  # non-ASCII path, as on a Windows desktop with accents
    media.write_png(p, img)
    assert np.array_equal(media.read_rgb(p), img)
    x = np.random.default_rng(2).standard_normal((4800, 2)).astype(np.float32) * 0.1
    w = TMP / "a.wav"
    media.write_wav(w, x, 48000)
    y, sr = media.read_wav(w)
    assert sr == 48000 and y.shape == x.shape and np.allclose(x, y)


def test_model_size_multiples():
    assert media.model_size(1920, 1080, 832 * 480, 16) == (848, 480)
    w, h = media.model_size(1080, 1920, 832 * 480, 16)
    assert w % 16 == 0 and h % 16 == 0 and h > w


def _ambience(sr, seconds, seed=0):
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    white = rng.standard_normal(n)
    # pink-ish noise plus mains hum: a typical room tone
    b = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / sr)
    b[1:] /= np.sqrt(f[1:])
    pink = np.fft.irfft(b, n)
    pink /= np.abs(pink).max()
    t = np.arange(n) / sr
    hum = 0.05 * np.sin(2 * np.pi * 60 * t) + 0.02 * np.sin(2 * np.pi * 120 * t)
    mono = 0.2 * pink + hum
    return np.stack([mono, 0.9 * mono], 1).astype(np.float32)


def _band_energies(x, sr):
    spec = np.abs(np.fft.rfft(x[:, 0])) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    bands = [(20, 200), (200, 1000), (1000, 4000), (4000, 12000)]
    e = np.array([spec[(f >= a) & (f < b)].sum() for a, b in bands])
    return e / e.sum()


def test_audio_extension_matches_texture_and_joins_cleanly():
    sr = 48000
    x = _ambience(sr, 8.0)
    y = extend_audio.extend(x, sr, 3.0, seed=3)
    assert y.shape == (3 * sr, 2)
    tail = x[-6 * sr:]
    # level within 1.5 dB, spectral balance close
    lvl = 20 * np.log10(np.sqrt(np.mean(y[:, 0] ** 2)) / np.sqrt(np.mean(tail[:, 0] ** 2)))
    assert abs(lvl) < 1.5, lvl
    assert np.abs(_band_energies(y, sr) - _band_energies(tail, sr)).max() < 0.08
    # channel relationship kept (the right channel is 0.9 x left)
    assert abs(np.sqrt(np.mean(y[:, 1] ** 2)) / np.sqrt(np.mean(y[:, 0] ** 2)) - 0.9) < 0.05
    # the join: the first new sample continues the last real one (no click)
    step = abs(float(y[0, 0] - x[-1, 0]))
    typical = float(np.median(np.abs(np.diff(x[-sr:, 0]))))
    assert step < 12 * typical + 1e-3, (step, typical)
    # silence stays silence
    assert not extend_audio.extend(np.zeros((sr, 2), np.float32), sr, 1.0).any()


def test_reframe_tracks_a_moving_subject_and_resets_at_cuts():
    frames = []
    for i in range(40):
        f = np.full((90, 160, 3), 40, np.uint8)
        if i < 25:
            x = 20 + i * 4  # a bright object moving right
            f[30:60, x:x + 20] = (230, 200, 160)
        else:
            f[:] = (10, 60, 120)  # a new shot: different colours, subject on the left
            f[20:70, 15:45] = (250, 250, 250)
        frames.append(f)
    pts = reframe.track(frames, rate=8.0, preset=2)
    assert len(pts) == 40
    us = [p["u"] for p in pts]
    assert us[20] > us[2] + 0.2, us[:25]  # follows the move
    assert us[30] < 0.45  # after the cut the path jumps to the new subject, no glide
    assert abs(us[25] - us[30]) < 0.15
    assert reframe.shot_changes(frames)[:2] == [0, 25]


def test_reframe_faces_when_available():
    onnx, face = os.environ.get("FCAI_TEST_YUNET"), os.environ.get("FCAI_TEST_FACE")
    if not (onnx and face):
        print("  (face detector test skipped: FCAI_TEST_YUNET/FCAI_TEST_FACE not set)")
        return
    det = reframe.Faces(onnx)
    img = media.read_rgb(face)
    boxes = det(img)
    assert boxes, "no face found"
    u, v = reframe.subject_of(boxes, img.shape[1], img.shape[0], 0.75)
    print(f"  face subject at ({u:.2f}, {v:.2f}) of {len(boxes)} face(s)")
    assert 0.2 < u < 0.8 and 0.2 < v < 0.9
    pts = reframe.track([img] * 6, rate=8.0, preset=1, faces=det)
    assert all(p["source"] == "face" for p in pts)


def test_extend_video_plan_and_retime():
    for fps, n in [(23.976, 48), (25.0, 50), (30.0, 60), (59.94, 120), (24.0, 1)]:
        g, total = extend_video.plan(n, fps)
        assert (total - 1) % 4 == 0 and g % 4 == 0
        assert g + 1 >= n / fps * 16 + 1  # enough model frames to cover the time
    idx = extend_video.context_indices(48, 24.0)
    assert len(idx) == 17 and idx[-1] == 47 and idx == sorted(idx)
    # retime 16 fps ramps to 24 fps: values interpolate linearly
    gen = [np.full((4, 4, 3), v, np.uint8) for v in range(0, 160, 10)]  # value = 10 * index
    out = extend_video.retime(gen, 12, 24.0, extend_video.blend)
    vals = [int(f[0, 0, 0]) for f in out]
    expect = [round(10 * j / 24 * 16) for j in range(1, 13)]
    assert all(abs(a - b) <= 1 for a, b in zip(vals, expect)), (vals, expect)


class _FakeGenerator:
    def __init__(self, device="cpu"):
        pass

    def manual_seed(self, s):
        return self


def _fake_torch():
    if "torch" not in sys.modules:
        sys.modules["torch"] = types.SimpleNamespace(Generator=_FakeGenerator)


class _FakePipe:
    """Stands in for WanVACEPipeline: checks the inputs and returns the conditioning frames
    for the masked part and a brightening ramp for the rest (as floats 0..1)."""

    def __init__(self):
        self.calls = []

    def __call__(self, video, mask, prompt, negative_prompt, height, width, num_frames, num_inference_steps, guidance_scale, generator, output_type, callback_on_step_end):
        assert len(video) == len(mask) == num_frames and (num_frames - 1) % 4 == 0
        assert all(im.size == (width, height) for im in video) and height % 16 == 0 and width % 16 == 0
        assert output_type == "np"
        self.calls.append(dict(h=height, w=width, f=num_frames, prompt=prompt))
        for i in range(num_inference_steps):
            callback_on_step_end(self, i, 0, {})
        out = []
        last = None
        for im, m in zip(video, mask):
            a = np.asarray(im, dtype=np.float32) / 255.0
            if np.asarray(m).max() == 0:
                last = a * 0.9  # the model's re-rendering is a little darker
                out.append(last)
            else:
                last = np.clip(last + 0.01, 0, 1)
                out.append(last)
        return types.SimpleNamespace(frames=[np.stack(out)])


def _job():
    return Job("t", "extend", {}, "gpu")


def test_extend_video_with_stand_in_pipeline_end_and_start():
    _fake_torch()
    src = TMP / "src"
    src.mkdir(exist_ok=True)
    paths = []
    for i in range(30):
        f = np.zeros((108, 192, 3), np.uint8)
        f[..., 0] = 100 + i  # red ramps up over time
        f[..., 1] = 80
        p = src / f"f{i:03d}.png"
        media.write_png(p, f)
        paths.append(str(p))
    pipe = _FakePipe()
    for edge in ("end", "start"):
        req = {"frames": paths, "fps": 24.0, "count": 12, "sourceSize": [384, 216], "edge": edge, "outDir": str(TMP / f"out-{edge}"), "stem": "ge", "steps": 3, "rife": False}
        res = extend_video.run(_job(), req, pipe_factory=lambda: pipe)
        assert res["video"]["count"] == 12
        first = media.read_rgb(res["video"]["first"])
        assert first.shape == (216, 384, 3)
        seq = [media.read_rgb(pathlib.Path(res["video"]["first"]).with_name(f"ge_{i:05d}.png")) for i in range(12)]
        edge_real = 129 if edge == "end" else 100
        near = seq[0] if edge == "end" else seq[-1]  # the frame next to the clip
        # colour matched to the real edge frame despite the darker re-rendering
        assert abs(int(near[..., 0].mean()) - edge_real) <= 6, (edge, near[..., 0].mean())
    assert pipe.calls[0]["w"] == 848 and pipe.calls[0]["h"] == 480


def test_morph_with_stand_in_interpolator():
    a = np.zeros((40, 64, 3), np.uint8)
    b = np.full((40, 64, 3), 200, np.uint8)
    pa, pb = TMP / "ma.png", TMP / "mb.png"
    media.write_png(pa, a)
    media.write_png(pb, b)
    pairs = [{"a": str(pa), "b": str(pb)} for _ in range(8)]
    res = morph.run(_job(), {"pairs": pairs, "outDir": str(TMP / "morph"), "sourceSize": [64, 40], "fps": 24}, interp_factory=lambda: extend_video.blend)
    vals = [media.read_rgb(pathlib.Path(res["video"]["first"]).with_name(f"morph_cut_{i:05d}.png"))[0, 0, 0] for i in range(8)]
    assert vals == sorted(vals) and vals[0] < 30 and vals[-1] > 170, vals


def test_http_api_and_job_flow():
    from fcai import server

    def slow(job, req):
        for i in range(5):
            job.progress(i / 5, f"step {i}")
            time.sleep(0.05)
        return {"echo": req.get("x"), "message": "ok"}

    def runners():
        return {"extend": ("gpu", slow), "morph": ("gpu", slow), "reframe": ("gpu", slow), "download": ("io", slow)}

    orig = server._runners
    server._runners = runners
    try:
        port_file = TMP / "ready.json"
        t = threading.Thread(target=server.serve, args=(0, "secret", 0, str(port_file)), daemon=True)
        t.start()
        for _ in range(100):
            if port_file.exists():
                break
            time.sleep(0.05)
        port = json.loads(port_file.read_text())["port"]

        def call(method, path, body=None, token="secret"):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=json.dumps(body).encode() if body is not None else None)
            req.add_header("X-FCAI-Token", token)
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        assert call("GET", "/api/ping", token="nope")[0] == 401
        code, j = call("POST", "/api/jobs", {"task": "extend", "x": 7})
        assert code == 200 and j["state"] in ("queued", "running")
        jid = j["id"]
        for _ in range(100):
            code, j = call("GET", f"/api/jobs/{jid}")
            if j["state"] == "done":
                break
            time.sleep(0.05)
        assert j["state"] == "done" and j["result"]["echo"] == 7
        code, j = call("POST", "/api/jobs", {"task": "nope"})
        assert code == 400
        code, j = call("POST", "/api/jobs", {"task": "morph"})
        call("POST", f"/api/jobs/{j['id']}/cancel")
        time.sleep(0.4)
        assert call("GET", f"/api/jobs/{j['id']}")[1]["state"] == "cancelled"
        assert call("POST", "/api/shutdown", {})[0] == 200
    finally:
        server._runners = orig


def test_model_missing_error_shape():
    from fcai import models
    from fcai.jobs import TaskError

    os.environ["FCAI_MODELS"] = str(TMP / "models")
    try:
        models.need("wan-vace-1.3b")
    except TaskError as e:
        assert e.code == "model_missing" and e.extra["model"] == "wan-vace-1.3b"
    else:
        raise AssertionError("expected model_missing")


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"run  {name}", flush=True)
            try:
                fn()
                print(f"ok   {name}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                import traceback

                traceback.print_exc()
                print(f"FAIL {name}: {e}")
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
