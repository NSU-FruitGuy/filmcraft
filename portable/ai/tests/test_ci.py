"""Engine tests with the real libraries (PyTorch, diffusers, transformers), for CI on the
exact Python environment the portable app installs. CPU only; small or tiny models:

- RIFE 4.25 with its real weights: the middle frame between two shifted squares shows one
  square in the middle (a flow-based morph), not two half-bright squares (a dissolve).
- AI Extend Clip through diffusers' real WanVACEPipeline built from tiny random components
  (the same recipe as diffusers' own tests), so every argument and shape we pass is checked.
- RT-DETR loads and runs through transformers' object-detection API.

Run: python -I ai/tests/test_ci.py
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
TMP = pathlib.Path(tempfile.mkdtemp(prefix="fcai-ci-"))
os.environ.setdefault("FCAI_MODELS", str(TMP / "models"))

from fcai import media, models, paths  # noqa: E402
from fcai.jobs import Job  # noqa: E402

paths.MODELS = pathlib.Path(os.environ["FCAI_MODELS"])
paths.setup_env()


def _job(task="t"):
    return Job("ci", task, {}, "gpu")


def test_rife_morphs_rather_than_dissolves():
    from fcai.rife import Rife

    models.download("rife-4.25", None)
    import torch

    rife = Rife(str(models.path_of("rife-4.25")), torch.device("cpu"), half=False)
    a = np.full((128, 192, 3), 30, np.uint8)
    b = a.copy()
    a[44:84, 40:80] = 230  # square at x 40..80
    b[44:84, 100:140] = 230  # moved to x 100..140
    mid = rife.interpolate(a, b, 0.5)
    assert mid.shape == a.shape
    col = mid[44:84].mean(axis=(0, 2))
    bright = np.where(col > 150)[0]
    assert len(bright) > 20, f"no solid square in the middle frame: {col.round()}"
    centre = bright.mean()
    print(f"  RIFE middle square centred at x={centre:.1f} (expected ~90)")
    assert 75 < centre < 105
    # a dissolve would leave both squares at half brightness
    assert col[45:75].mean() < 120 and col[105:135].mean() < 120


def _tiny_wan_vace():
    import torch
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanVACEPipeline, WanVACETransformer3DModel
    from transformers import AutoConfig, AutoTokenizer, T5EncoderModel

    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True])
    scheduler = FlowMatchEulerDiscreteScheduler(shift=7.0)
    config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-t5")
    text_encoder = T5EncoderModel(config).eval()
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-t5")
    transformer = WanVACETransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16, text_dim=32,
        freq_dim=256, ffn_dim=32, num_layers=3, cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
        vace_layers=[0, 2], vace_in_channels=96,
    )
    return WanVACEPipeline(transformer=transformer, vae=vae, scheduler=scheduler, text_encoder=text_encoder, tokenizer=tokenizer, transformer_2=None)


def test_generative_extend_through_real_wan_vace_pipeline():
    from fcai.tasks import extend

    src = TMP / "clip"
    src.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(24):
        f = np.zeros((72, 128, 3), np.uint8)
        f[..., 0] = 90 + 2 * i
        f[20:50, 10 + 3 * i: 30 + 3 * i] = 220
        p = src / f"ctx_{i:05d}.png"
        media.write_png(p, f)
        frames.append(str(p))
    x = (np.random.default_rng(0).standard_normal((48000 * 2, 2)) * 0.05).astype(np.float32)
    media.write_wav(src / "ctx.wav", x, 48000)
    pipe = _tiny_wan_vace()
    from fcai.tasks import extend_video

    for edge in ("end", "start"):
        req = {
            "frames": frames, "fps": 24.0, "count": 12, "sourceSize": [256, 144], "edge": edge,
            "outDir": str(TMP / f"ge-{edge}"), "stem": "ge", "steps": 2, "modelArea": 64 * 32, "rife": False,
            "audio": {"path": str(src / "ctx.wav"), "seconds": 0.5}, "prompt": "",
        }
        orig = extend_video.run
        extend_video.run = lambda job, r, _o=orig: _o(job, r, pipe_factory=lambda: pipe)
        try:
            res = extend.run(_job("extend"), req)
        finally:
            extend_video.run = orig
        assert res["video"]["count"] == 12, res
        img = media.read_rgb(res["video"]["first"])
        assert img.shape == (144, 256, 3)
        y, sr = media.read_wav(res["audio"]["path"])
        assert sr == 48000 and y.shape == (24000, 2)
        print(f"  {edge}: {res['message']}, model input {res['model']['size']} x {res['model']['frames']} frames")


def test_people_detector_loads_and_runs():
    from fcai.tasks import reframe

    models.download("rtdetr-r50", None)
    det = reframe.People(str(models.path_of("rtdetr-r50")))
    img = (np.random.default_rng(0).random((240, 320, 3)) * 255).astype(np.uint8)
    boxes = det(img)
    assert isinstance(boxes, list)
    print(f"  RT-DETR ran; {len(boxes)} people in noise (expected 0)")


def test_yunet_downloads_and_loads():
    from fcai.tasks import reframe

    models.download("yunet", None)
    det = reframe.Faces(str(models.path_of("yunet")))
    assert det(np.zeros((120, 160, 3), np.uint8)) == []


if __name__ == "__main__":
    failed = 0
    only = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and (not only or any(o in name for o in only)):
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
