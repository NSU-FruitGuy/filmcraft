"""AI Extend Clip, audio: continue ambience and room tone past the end of a clip.

This is for ambient sound (room tone, traffic,
wind, crowd walla), not for dialogue or music. Method: granular texture synthesis from the
clip's own tail. The extension starts with a copy of the tail that follows the point most like
the clip's last 30 ms (so the join is continuous), then crossfades into overlap-added grains
drawn from the quieter, steadier parts of the tail, with the level matched to the tail.
"""

from __future__ import annotations

import numpy as np

TAIL_SECONDS = 6.0


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)) + 1e-12)


def _frame_energy(mono: np.ndarray, hop: int) -> np.ndarray:
    n = len(mono) // hop
    if n == 0:
        return np.array([_rms(mono)])
    return np.sqrt(np.mean(np.square(mono[: n * hop].reshape(n, hop)), axis=1) + 1e-12)


def _best_continuation(mono: np.ndarray, sr: int, min_gap: int) -> int:
    """Index in `mono` whose preceding 30 ms best matches the last 30 ms (normalised
    cross-correlation), at least `min_gap` samples before the end."""
    w = max(32, int(0.03 * sr))
    if len(mono) < 2 * w + min_gap:
        return max(w, len(mono) // 3)
    ref = mono[-w:] - mono[-w:].mean()
    ref /= np.linalg.norm(ref) + 1e-9
    search = mono[: len(mono) - min_gap]
    # sliding normalised correlation via FFT
    n = len(search)
    nfft = 1 << int(np.ceil(np.log2(n + w)))
    corr = np.fft.irfft(np.fft.rfft(search, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)[: n - w + 1]
    csum = np.concatenate([[0.0], np.cumsum(search, dtype=np.float64)])
    csq = np.concatenate([[0.0], np.cumsum(np.square(search, dtype=np.float64))])
    sums = csum[w:] - csum[:-w]
    sq = csq[w:] - csq[:-w]
    norm = np.sqrt(np.maximum(sq - sums * sums / w, 1e-12))
    score = corr / norm
    start = int(np.argmax(score[: len(score)]))
    return start + w  # the sample right after the matched window


def extend(x: np.ndarray, sr: int, seconds: float, seed: int = 0, progress=None) -> np.ndarray:
    """Return `seconds` of audio that continues `x` (frames, channels) float32."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    n_out = int(round(seconds * sr))
    ch = x.shape[1]
    if n_out <= 0:
        return np.zeros((0, ch), np.float32)
    tail = x[-int(TAIL_SECONDS * sr):] if len(x) > int(TAIL_SECONDS * sr) else x
    if len(tail) < int(0.1 * sr) or _rms(tail) < 1e-6:
        return np.zeros((n_out, ch), np.float32)  # silence continues as silence
    rng = np.random.default_rng(seed)
    mono = tail.mean(axis=1)

    # grain length from the tail length: long grains keep tonal ambience intact
    grain = int(np.clip(len(tail) / 8, 0.08 * sr, 0.40 * sr))
    grain -= grain % 2
    hop = grain // 2
    win = np.sin(np.pi * (np.arange(grain) + 0.5) / grain).astype(np.float32)  # sqrt-Hann: constant power at 50 %

    # where grains may come from: frames whose energy is near the tail's median (skip bumps,
    # door slams and syllables that would repeat audibly)
    e = _frame_energy(mono, hop)
    med = np.median(e)
    ok = np.where((e <= med * 1.6) & (e >= med * 0.4))[0]
    starts = ok * hop
    starts = starts[starts + grain <= len(tail)]
    if len(starts) < 4:
        starts = np.arange(0, max(1, len(tail) - grain), hop)

    # 1) a continuous lead-in from the best-matching point
    lead_len = min(len(tail) // 3, int(0.5 * sr), n_out)
    k = _best_continuation(mono, sr, min_gap=lead_len + 1)
    k = min(k, len(tail) - lead_len)
    lead = tail[k:k + lead_len].copy()

    # 2) granular texture for the rest
    total = n_out + grain
    tex = np.zeros((total + grain, ch), np.float32)
    pos, last, i = 0, -grain * 4, 0
    while pos < total:
        for _ in range(8):  # avoid picking a grain right next to the previous one
            s = int(rng.choice(starts))
            if abs(s - last) > grain:
                break
        g = tail[s:s + grain]
        if len(g) < grain:
            g = np.pad(g, ((0, grain - len(g)), (0, 0)))
        tex[pos:pos + grain] += g * win[:, None]
        last, pos, i = s, pos + hop, i + 1
        if progress is not None and i % 64 == 0:
            progress(min(1.0, pos / total))
    tex = tex[:n_out]

    # level: match the tail (per channel)
    for c in range(ch):
        tex[:, c] *= _rms(tail[:, c]) / _rms(tex[:, c]) if _rms(tex[:, c]) > 1e-9 else 0.0

    # join: lead-in, then an equal-power crossfade into the texture
    out = tex.copy()
    if lead_len > 0:
        fade = min(lead_len // 2, int(0.15 * sr))
        out[: lead_len - fade] = lead[: lead_len - fade]
        if fade > 0:
            t = (np.arange(fade, dtype=np.float32) + 0.5) / fade
            a, b = np.cos(t * np.pi / 2)[:, None], np.sin(t * np.pi / 2)[:, None]
            out[lead_len - fade: lead_len] = lead[lead_len - fade:] * a + tex[lead_len - fade: lead_len] * b
    return np.clip(out, -1.0, 1.0).astype(np.float32)
