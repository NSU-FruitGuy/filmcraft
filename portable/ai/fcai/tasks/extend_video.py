"""AI Extend Clip, video: new frames that continue a clip past its last (or first) frame.

Model: Wan 2.1 VACE 1.3B (Apache-2.0) through diffusers' WanVACEPipeline, in its video
extension mode: the clip's last second is given as conditioning frames (mask black), the frames
to make are grey (mask white). Wan works at 16 fps and about 832x480, so:

1. context frames are picked from the clip at 16 fps steps back from its edge;
2. the model renders the context again plus the new frames;
3. colour drift is taken out by comparing the model's re-rendering of the edge frame with the
   real one (Lab mean/std);
4. the new frames are retimed to the clip's own frame rate with RIFE (or a cross-dissolve when
   RIFE is not available) and scaled to the clip's size (Lanczos).

A start-edge extension runs the same steps on the reversed clip and reverses the result.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np

from .. import media, models
from ..jobs import Job, TaskError

MODEL_ID = "wan-vace-1.3b"
MODEL_FPS = 16.0
MODEL_AREA = 832 * 480
CONTEXT_FRAMES = 17  # 4k+1 so the conditioning fills whole latent frames (1 s at 16 fps)
NEGATIVE = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards, scene cut, transition"
)
DEFAULT_PROMPT = (
    "The shot continues seamlessly: the same scene, subjects, lighting, lens and camera movement, "
    "natural continuous motion, photorealistic cinematic footage."
)


def plan(n_out: int, fps: float) -> tuple[int, int]:
    """(generated model frames G, total frames F) for `n_out` frames at `fps`: enough 16 fps
    frames to cover the time plus one, rounded so that F - 1 is a multiple of 4."""
    need = math.ceil(n_out / fps * MODEL_FPS) + 1
    g = max(4, int(math.ceil(need / 4.0)) * 4)
    return g, CONTEXT_FRAMES + g


def context_indices(n_have: int, fps: float) -> list[int]:
    """Indices into the clip's edge frames (chronological, last = edge) of the 16 fps context."""
    last = n_have - 1
    idx = []
    for k in range(CONTEXT_FRAMES - 1, -1, -1):
        i = int(round(last - k * fps / MODEL_FPS))
        idx.append(min(last, max(0, i)))
    return idx


def load_pipeline():
    torch = models.torch_mod()
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline

    path = str(models.path_of(MODEL_ID))
    dev = models.device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(path, vae=vae, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    if dev.type == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30
        if vram >= 30:
            pipe.to(dev)
        else:
            # 16 GB cards: each part goes to the GPU only while it runs
            pipe.enable_model_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        try:
            pipe.vae.enable_tiling()
        except Exception:  # noqa: BLE001 - tiling is an optimisation only
            pass
    return pipe


def retime(gen: list[np.ndarray], n_out: int, fps: float, interp) -> list[np.ndarray]:
    """Frames at the clip's rate from 16 fps frames. gen[0] is the edge frame (time 0);
    output frame j (1..n_out) is at time j / fps."""
    out = []
    for j in range(1, n_out + 1):
        p = j / fps * MODEL_FPS
        i = int(math.floor(p))
        f = p - i
        if i + 1 >= len(gen):
            out.append(gen[-1])
        elif f < 1e-3:
            out.append(gen[i])
        elif f > 1 - 1e-3:
            out.append(gen[i + 1])
        else:
            out.append(interp(gen[i], gen[i + 1], f))
    return out


def blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t + 0.5).astype(np.uint8)


def run(job: Job, req: dict, pipe_factory=None, interp_factory=None) -> dict:
    frames_in = req.get("frames") or []
    if len(frames_in) < 2:
        raise TaskError("AI Extend Clip needs at least two frames of the clip.", "bad_request")
    fps = float(req["fps"])
    n_out = int(req["count"])
    if n_out < 1:
        raise TaskError("Nothing to generate.", "bad_request")
    src_w, src_h = (int(v) for v in req["sourceSize"])
    edge = req.get("edge", "end")
    out_dir = pathlib.Path(req["outDir"])
    stem = req.get("stem", "generative_extend")
    allow = bool(req.get("allowDownload", True))

    job.progress(0.0, "Reading the clip's frames…")
    paths = list(frames_in)
    if edge == "start":
        paths = paths[::-1]  # the start edge is extended on the reversed clip
    pick = context_indices(len(paths), fps)
    ctx = [media.read_rgb(paths[i]) for i in pick]
    real_edge = ctx[-1]

    w, h = media.model_size(src_w, src_h, int(req.get("modelArea") or MODEL_AREA), 16)
    g, total = plan(n_out, fps)
    gray = np.full((h, w, 3), 128, np.uint8)
    from PIL import Image

    video = [Image.fromarray(media.resize(f, (w, h))) for f in ctx] + [Image.fromarray(gray)] * g
    mask = [Image.new("L", (w, h), 0)] * CONTEXT_FRAMES + [Image.new("L", (w, h), 255)] * g

    if pipe_factory is None:
        models.ensure(MODEL_ID, job, allow, share=(0.0, 0.45))
        if bool(req.get("rife", True)):
            try:
                models.ensure("rife-4.25", job, allow, share=(0.45, 0.47))
            except TaskError:
                pass  # retiming falls back to cross-dissolves
        job.progress(0.48, "Loading Wan 2.1 VACE (first use takes a minute)…")
        pipe = models.CACHE.get(f"pipe:{MODEL_ID}", load_pipeline)
    else:
        pipe = pipe_factory()

    torch = models.torch_mod()

    steps = int(req.get("steps", 30))
    seed = int(req.get("seed", 0))
    prompt = (req.get("prompt") or "").strip() or DEFAULT_PROMPT
    gen_device = "cpu"

    def on_step(p, i, t, kw):
        job.progress(0.5 + 0.4 * (i + 1) / steps, f"Generating frames: step {i + 1} of {steps}")
        return kw

    job.progress(0.5, f"Generating {g} new frames at {w}x{h}…")
    result = pipe(
        video=video,
        mask=mask,
        prompt=prompt,
        negative_prompt=NEGATIVE,
        height=h,
        width=w,
        num_frames=total,
        num_inference_steps=steps,
        guidance_scale=float(req.get("guidance", 5.0)),
        generator=torch.Generator(device=gen_device).manual_seed(seed),
        output_type="np",
        callback_on_step_end=on_step,
    )
    frames = np.asarray(result.frames[0])  # (F, h, w, 3) floats in 0..1
    if frames.shape[0] < total:
        raise TaskError(f"the model returned {frames.shape[0]} frames, expected {total}", "internal")
    gen = [media.float_to_u8(f) for f in frames[CONTEXT_FRAMES - 1: total]]  # gen[0] = edge, re-rendered

    job.progress(0.92, "Matching colour and timing…")
    corrected = media.match_color(gen[1:], gen[0], real_edge)
    seq16 = [media.resize(real_edge, (w, h))] + corrected  # time 0 is the real edge frame

    interp = blend
    if interp_factory is not None:
        interp = interp_factory()
    elif bool(req.get("rife", True)) and models.installed("rife-4.25"):
        from ..rife import Rife

        rife = models.CACHE.get("rife-4.25", lambda: Rife(str(models.path_of("rife-4.25")), models.device()))
        interp = rife.interpolate
    timed = retime(seq16, n_out, fps, interp)
    final = [media.resize(f, (src_w, src_h)) for f in timed]
    if edge == "start":
        final = final[::-1]
    job.progress(0.97, "Writing frames…")
    written = media.write_sequence(out_dir, stem, final)
    return {
        "video": {"first": written[0], "count": len(written), "fps": fps, "width": src_w, "height": src_h},
        "model": {"id": MODEL_ID, "size": [w, h], "frames": total, "steps": steps, "seed": seed},
        "message": f"Generated {len(written)} frames",
    }
