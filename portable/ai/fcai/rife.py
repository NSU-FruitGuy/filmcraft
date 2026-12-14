"""RIFE 4.25 frame interpolation (Real-Time Intermediate Flow Estimation).

Network code: IFNet_HDv3 v4.25 from Practical-RIFE (Copyright (c) 2021 hzwer, MIT) as
packaged in vs-rife (Copyright (c) 2021 HolyWu, MIT). Weights: flownet_v4.25.pkl (MIT),
published by hzwer and mirrored in the vs-rife GitHub releases.
Huang et al., "Real-Time Intermediate Flow Estimation for Video Frame Interpolation", ECCV 2022.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _warp(ten_input, ten_flow, flow_div, grid):
    dtype = ten_input.dtype
    ten_input = ten_input.to(torch.float)
    ten_flow = ten_flow.to(torch.float)
    ten_flow = torch.cat([ten_flow[:, 0:1] / flow_div[0], ten_flow[:, 1:2] / flow_div[1]], 1)
    g = (grid + ten_flow).permute(0, 2, 3, 1)
    return F.grid_sample(input=ten_input, grid=g, mode="bilinear", padding_mode="border", align_corners=True).to(dtype)


def _conv(cin, cout, k=3, s=1, p=1, d=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel_size=k, stride=s, padding=p, dilation=d, bias=True), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = x.clamp(0.0, 1.0)
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(_conv(in_planes, c // 2, 3, 2, 1), _conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear")
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear") / scale
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear")
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNet(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()
        self.scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]

    def forward(self, img0, img1, timestep, flow_div, grid, f0, f1):
        img0 = img0.clamp(0.0, 1.0)
        img1 = img1.clamp(0.0, 1.0)
        warped0, warped1 = img0, img1
        flow = mask = feat = None
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        for i in range(5):
            if flow is None:
                flow, mask, feat = blocks[i](torch.cat((img0, img1, f0, f1, timestep), 1), None, scale=self.scale_list[i])
            else:
                wf0 = _warp(f0, flow[:, :2], flow_div, grid)
                wf1 = _warp(f1, flow[:, 2:4], flow_div, grid)
                fd, m0, feat = blocks[i](torch.cat((warped0, warped1, wf0, wf1, timestep, mask, feat), 1), flow, scale=self.scale_list[i])
                mask = m0
                flow = flow + fd
            warped0 = _warp(img0, flow[:, :2], flow_div, grid)
            warped1 = _warp(img1, flow[:, 2:4], flow_div, grid)
        mask = torch.sigmoid(mask)
        return warped0 * mask + warped1 * (1 - mask)


class Rife:
    """Interpolates between two RGB uint8 frames at any time 0 < t < 1."""

    MODULO = 64

    def __init__(self, weights: str, device: torch.device, half: bool | None = None):
        self.device = device
        self.dtype = torch.float16 if (half if half is not None else device.type == "cuda") else torch.float32
        try:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - an older pickle layout; the file's SHA-256 was checked on download
            state = torch.load(weights, map_location="cpu", weights_only=False)
        if "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        # the published checkpoints prefix every key with "module."
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self._state = state
        self._nets: dict[float, IFNet] = {}
        self._grids: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _net(self, scale: float) -> IFNet:
        net = self._nets.get(scale)
        if net is None:
            net = IFNet(scale)
            missing, _unexpected = net.load_state_dict(self._state, strict=False)
            if missing:
                raise RuntimeError(f"RIFE weights do not match the 4.25 network: missing {list(missing)[:4]}")
            net.eval().to(self.device, self.dtype)
            self._nets[scale] = net
        return net

    def _grid(self, pw: int, ph: int):
        key = (pw, ph)
        if key not in self._grids:
            div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], dtype=torch.float, device=self.device)
            hor = torch.linspace(-1.0, 1.0, pw, dtype=torch.float, device=self.device).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
            ver = torch.linspace(-1.0, 1.0, ph, dtype=torch.float, device=self.device).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
            self._grids[key] = (div, torch.cat([hor, ver], 1))
        return self._grids[key]

    @staticmethod
    def scale_for(w: int, h: int) -> float:
        """Coarser flow for big frames (as Practical-RIFE suggests for 4K)."""
        return 0.5 if max(w, h) > 2560 else 1.0

    @torch.inference_mode()
    def interpolate(self, a: np.ndarray, b: np.ndarray, t: float, scale: float | None = None) -> np.ndarray:
        if a.shape != b.shape:
            raise ValueError("RIFE needs two frames of the same size")
        h, w = a.shape[:2]
        scale = scale or self.scale_for(w, h)
        tmp = max(self.MODULO, int(self.MODULO / scale))
        pw, ph = math.ceil(w / tmp) * tmp, math.ceil(h / tmp) * tmp
        pad = (0, pw - w, 0, ph - h)

        def tensor(img):
            x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1).unsqueeze(0)
            x = x.to(self.dtype) / 255.0
            return F.pad(x, pad) if any(pad) else x

        net = self._net(scale)
        i0, i1 = tensor(a), tensor(b)
        f0, f1 = net.encode(i0), net.encode(i1)
        div, grid = self._grid(pw, ph)
        ts = torch.full([1, 1, ph, pw], float(t), dtype=self.dtype, device=self.device)
        out = net(i0, i1, ts, div, grid, f0, f1)
        out = out[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
        return (out * 255.0 + 0.5).astype(np.uint8)
