"""LaMa, a small network that paints a believable background into a hole in a picture.

The network is written out here and only its numbers are downloaded (safetensors, Apache-2.0),
so no code from a model file is ever run.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn

REPO = "AEmotionStudio/lama-inpainting"
REVISION = "d194c0932b1b022f0e34b9e574dc25e24db27c27"
FILE = "big-lama.safetensors"
SHA256 = "12cb5eb5d515400f262b48d4e7c1994183e170aedb4b86699d9a55b770038e16"
PREFIX = "model.generator."
LOCAL, WIDE = 128, 384  # Channels that look nearby, and channels that see the whole picture.


class _Fourier(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.conv_layer = nn.Conv2d(size * 2, size * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(size * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, size, height, width = x.shape
        spectrum = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        parts = torch.stack((spectrum.real, spectrum.imag), dim=2).view(batch, size * 2, height, -1)
        parts = torch.relu(self.bn(self.conv_layer(parts))).view(batch, size, 2, height, -1)
        spectrum = torch.complex(parts[:, :, 0].contiguous(), parts[:, :, 1].contiguous())
        return torch.fft.irfftn(spectrum, s=(height, width), dim=(-2, -1), norm="ortho")


class _Spectral(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        half = size // 2
        self.conv1 = nn.Sequential(nn.Conv2d(size, half, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU())
        self.fu = _Fourier(half)
        self.conv2 = nn.Conv2d(half, size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class _Mix(nn.Module):
    """Convolutions between the local and the wide channels. Either side may be missing."""

    def __init__(self, inputs: tuple[int, int], outputs: tuple[int, int], kernel: int, stride: int, padding: int) -> None:
        super().__init__()

        def conv(size_in: int, size_out: int) -> nn.Conv2d:
            return nn.Conv2d(size_in, size_out, kernel, stride, padding, bias=False, padding_mode="reflect")

        self.convl2l = conv(inputs[0], outputs[0])
        if outputs[1]:
            self.convl2g = conv(inputs[0], outputs[1])
        if inputs[1]:
            self.convg2l = conv(inputs[1], outputs[0])
            self.convg2g = _Spectral(inputs[1])


class _Layer(nn.Module):
    def __init__(
        self, inputs: tuple[int, int], outputs: tuple[int, int], kernel: int = 3, stride: int = 1, padding: int = 1
    ) -> None:
        super().__init__()
        self.ffc = _Mix(inputs, outputs, kernel, stride, padding)
        self.bn_l = nn.BatchNorm2d(outputs[0])
        if outputs[1]:
            self.bn_g = nn.BatchNorm2d(outputs[1])

    def forward(self, pair: tuple[torch.Tensor, torch.Tensor | None]) -> tuple[torch.Tensor, torch.Tensor | None]:
        near, wide = pair
        out_near = self.ffc.convl2l(near)
        out_wide = self.ffc.convl2g(near) if hasattr(self.ffc, "convl2g") else None
        if wide is not None:
            out_near = out_near + self.ffc.convg2l(wide)
            out_wide = out_wide + self.ffc.convg2g(wide)
        near = torch.relu(self.bn_l(out_near))
        return near, torch.relu(self.bn_g(out_wide)) if out_wide is not None else None


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = _Layer((LOCAL, WIDE), (LOCAL, WIDE))
        self.conv2 = _Layer((LOCAL, WIDE), (LOCAL, WIDE))

    def forward(self, pair: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        near, wide = self.conv2(self.conv1(pair))
        return pair[0] + near, pair[1] + wide


class _Join(nn.Module):
    def forward(self, pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return torch.cat(pair, dim=1)


class _Start(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return nn.functional.pad(x, (3, 3, 3, 3), mode="reflect"), None


class Lama(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            _Start(),
            _Layer((4, 0), (64, 0), kernel=7, padding=0),
            _Layer((64, 0), (128, 0), stride=2),
            _Layer((128, 0), (256, 0), stride=2),
            _Layer((256, 0), (LOCAL, WIDE), stride=2),
            *(_Block() for _ in range(18)),
            _Join(),
        ]
        size = LOCAL + WIDE
        for _ in range(3):
            layers += [
                nn.ConvTranspose2d(size, size // 2, 3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(size // 2),
                nn.ReLU(),
            ]
            size //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(size, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _weights() -> str:
    """The checked model file. A broken download is mostly zeros and would paint plain grey."""
    from huggingface_hub import hf_hub_download

    def good(path: str) -> bool:
        with open(path, "rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest() == SHA256

    try:
        path = hf_hub_download(REPO, FILE, revision=REVISION, local_files_only=True)
        if good(path):
            return path
    except Exception:
        pass
    path = hf_hub_download(REPO, FILE, revision=REVISION, force_download=True)
    if not good(path):
        raise RuntimeError("the background repair model did not download correctly")
    return path


class Painter:
    """Fills masked areas of pictures whose sides are multiples of 8."""

    def __init__(self) -> None:
        from safetensors.torch import load_file

        path = _weights()
        weights = {k.removeprefix(PREFIX): v for k, v in load_file(path).items() if k.startswith(PREFIX)}
        net = Lama()
        net.load_state_dict(weights, strict=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = net.eval().to(self.device)

    @torch.inference_mode()
    def fill(self, pictures: np.ndarray, holes: np.ndarray) -> np.ndarray:
        """pictures: N x H x W x 3 uint8, BGR. holes: N x H x W, non-zero where to paint."""
        image = torch.from_numpy(pictures[..., ::-1].copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
        mask = torch.from_numpy((holes > 0).astype(np.float32)).to(self.device)[:, None]
        painted = self.net(torch.cat((image * (1 - mask), mask), dim=1))
        painted = image * (1 - mask) + painted * mask
        out = (painted.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return out[..., ::-1].copy()

    def close(self) -> None:
        self.net = None
