"""Frames and audio on disk: PNG sequences and WAV files, plus a few image helpers.

Images are uint8 RGB arrays (H, W, 3). Audio is float32 (frames, channels).
Paths go through numpy so non-ASCII Windows paths work (cv2.imread/imwrite do not).
"""

from __future__ import annotations

import os
import pathlib
import struct

import cv2
import numpy as np


# ------------------------------------------------------------------------------------- images
def read_rgb(path: str | os.PathLike) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    if img.dtype != np.uint8:  # 16-bit PNG
        img = (img.astype(np.float32) / 257.0).round().clip(0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img)


def write_png(path: str | os.PathLike, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError(f"cannot encode {path}")
    tmp = str(path) + ".part"
    buf.tofile(tmp)
    os.replace(tmp, str(path))


def resize(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize to (width, height): area filter down, Lanczos up."""
    w, h = size
    if rgb.shape[1] == w and rgb.shape[0] == h:
        return rgb
    down = w * h < rgb.shape[0] * rgb.shape[1]
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if down else cv2.INTER_LANCZOS4)


def model_size(src_w: int, src_h: int, area: int, multiple: int) -> tuple[int, int]:
    """A (width, height) with about `area` pixels, the source's aspect, sides multiples of `multiple`."""
    aspect = src_w / max(1, src_h)
    w = (area * aspect) ** 0.5
    h = w / aspect
    rw = max(multiple, int(round(w / multiple)) * multiple)
    rh = max(multiple, int(round(h / multiple)) * multiple)
    return rw, rh


def float_to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def match_color(frames: list[np.ndarray], generated_ref: np.ndarray, real_ref: np.ndarray, strength: float = 1.0) -> list[np.ndarray]:
    """Shift `frames` by the per-channel Lab mean/std difference between `generated_ref` and
    `real_ref` (Reinhard). Used to take out the colour drift of a generated continuation: the
    model's re-rendering of the last real frame is compared with the real one."""
    def stats(img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        return lab.mean(0), lab.std(0) + 1e-3

    gm, gs = stats(resize(generated_ref, (real_ref.shape[1], real_ref.shape[0])))
    rm, rs = stats(real_ref)
    gain = 1.0 + (np.clip(rs / gs, 0.5, 2.0) - 1.0) * strength
    out = []
    for f in frames:
        lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab = (lab - gm) * gain + gm + (rm - gm) * strength
        out.append(cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))
    return out


def sequence_paths(out_dir: str | os.PathLike, stem: str, count: int) -> list[pathlib.Path]:
    d = pathlib.Path(out_dir)
    return [d / f"{stem}_{i:05d}.png" for i in range(count)]


def write_sequence(out_dir: str | os.PathLike, stem: str, frames: list[np.ndarray]) -> list[str]:
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = sequence_paths(out_dir, stem, len(frames))
    for p, f in zip(paths, frames):
        write_png(p, f)
    return [str(p) for p in paths]


# -------------------------------------------------------------------------------------- audio
def read_wav(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """PCM 16/24/32-bit or IEEE float 32/64 WAV (also RF64-free WAVE_FORMAT_EXTENSIBLE)."""
    b = pathlib.Path(path).read_bytes()
    if len(b) < 12 or b[0:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack_from("<I", b, pos + 4)[0]
        body = b[pos + 8: pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    tag, ch, rate, _, _, bits = struct.unpack_from("<HHIIHH", fmt, 0)
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]
    if tag == 3 and bits == 32:
        x = np.frombuffer(data, dtype="<f4")
    elif tag == 3 and bits == 64:
        x = np.frombuffer(data, dtype="<f8").astype(np.float32)
    elif tag == 1 and bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 24:
        raw = np.frombuffer(data[: len(data) // 3 * 3], dtype=np.uint8).reshape(-1, 3)
        v = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif tag == 1 and bits == 32:
        x = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported WAV format {tag}/{bits}-bit")
    n = len(x) // ch
    return np.ascontiguousarray(x[: n * ch].reshape(n, ch).astype(np.float32)), rate


def write_wav(path: str | os.PathLike, x: np.ndarray, rate: int) -> None:
    """32-bit float WAV (WAVE_FORMAT_IEEE_FLOAT), the format FilmCraft writes itself."""
    x = np.asarray(x, dtype="<f4")
    if x.ndim == 1:
        x = x[:, None]
    n, ch = x.shape
    data = np.ascontiguousarray(x).tobytes()
    fmt = struct.pack("<HHIIHHH", 3, ch, rate, rate * ch * 4, ch * 4, 32, 0)
    fact = struct.pack("<I", n)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<I", 4) + fact
    body += b"data" + struct.pack("<I", len(data)) + data
    tmp = str(path) + ".part"
    with open(tmp, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    os.replace(tmp, str(path))
