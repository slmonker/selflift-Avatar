# Adapted from Comfyui_Minimax_h3_latent_Upscaler by LBH-123-AI.
# https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/tree/87d8822ee303374d09f59ac53678b48bfb81d04d
#
# MIT License
# Copyright (c) 2026 LBH-123-AI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Causal 2× spatial upsampling for normalized MiniMax H3 video latents."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

HISTORY = 4


def normalization(channels):
    return nn.GroupNorm(min(32, channels), channels)


class FourierScaleEmbedding2D(nn.Module):
    """LBH v1's scale_h, scale_w and (tier - 1) embeddings in their original order."""

    def __init__(self, embed_dim, num_frequencies=16):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.linear = nn.Sequential(
            nn.Linear(6 * num_frequencies, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, scale_h, scale_w, tier):
        weight = self.linear[0].weight
        frequencies = 2.0 ** torch.arange(
            self.num_frequencies, device=weight.device, dtype=torch.float32
        )
        phases = torch.tensor(
            [scale_h, scale_w, tier - 1], device=weight.device, dtype=torch.float32
        )[:, None] * frequencies[None]
        value = torch.cat((phases.sin(), phases.cos()), dim=1).reshape(1, -1)
        return self.linear(value.to(dtype=weight.dtype))


class ResBlockEmb(nn.Module):
    """The v1 spatial residual block with its pretrained parameter names."""

    def __init__(self, channels, embed_dim, dropout):
        super().__init__()
        self.in_layers = nn.Sequential(
            normalization(channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1)
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * channels))
        self.out_norm = normalization(channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(dropout),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x, embedding):
        h = self.in_layers(x)
        affine = self.emb_layers(embedding).to(dtype=h.dtype)
        scale, shift = affine[:, :, None, None].chunk(2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        return x + self.out_layers(h)


class LatentResizer(nn.Module):
    """Framewise spatial layers before and after bilinear interpolation."""

    def __init__(self, in_channels, channels, blocks, embed_dim, dropout):
        super().__init__()
        self.embed = FourierScaleEmbedding2D(embed_dim)
        self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.in_blocks = nn.ModuleList(
            ResBlockEmb(channels, embed_dim, dropout) for _ in range(blocks)
        )
        self.out_blocks = nn.ModuleList(
            ResBlockEmb(channels, embed_dim, dropout) for _ in range(blocks)
        )
        self.norm_out = normalization(channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)


class TemporalConv(nn.Module):
    """The five taps cover four preceding activations and the current one."""

    def __init__(self, channels):
        super().__init__()
        self.norm = normalization(channels)
        self.dwconv = nn.Conv3d(
            channels, channels, (HISTORY + 1, 1, 1), groups=channels
        )
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def _padded_input(self, x, history):
        batch, channels, frames, height, width = x.shape
        # Fold time into batch so GroupNorm never mixes frames.
        tick = x.transpose(1, 2).reshape(batch * frames, channels, height, width)
        tick = self.norm(tick).reshape(batch, frames, channels, height, width)
        h = F.silu(tick.transpose(1, 2))
        if history is None:
            return F.pad(h, (0, 0, 0, 0, HISTORY, 0))
        if history.shape != (batch, channels, HISTORY, height, width):
            raise ValueError("Temporal history shape differs from its call site")
        if history.dtype != h.dtype or history.device != h.device:
            raise ValueError("Temporal history precision or device changed")
        return torch.cat((history, h), dim=2)

    def forward(self, x):
        return x + self.pwconv(self.dwconv(self._padded_input(x, None)))

    def forward_chunk(self, x, history):
        h = self._padded_input(x, history)
        output = x + self.pwconv(self.dwconv(h))
        return output, h[:, :, -HISTORY:].contiguous()


@dataclass(frozen=True)
class StreamState:
    """Per-video state. Each temporal call site stores its own normalized features."""

    signature: tuple
    histories: tuple[torch.Tensor, ...]


class CausalVideoLatentResizer(nn.Module):
    """Upsample [B, 24, T, H, W] to [B, 24, T, 2H, 2W] in H3 latent space.

    Each stage shares one temporal convolution across six residual blocks.
    The twelve applications have separate histories, which stay bounded as T grows.
    """

    def __init__(
        self, *, in_channels=24, channels=640, blocks=12, embed_dim=128, dropout=0.1,
    ):
        super().__init__()
        self.resizer = LatentResizer(in_channels, channels, blocks, embed_dim, dropout)
        self.temporal_blocks = nn.ModuleList([TemporalConv(channels), TemporalConv(channels)])
        self.temporal_every = 2
        self.temporal_calls = 2 * len(range(0, blocks, self.temporal_every))

    def _input_size(self, x, target_hw, tier):
        if x.ndim != 5 or min(x.shape) < 1 or x.shape[1] != self.resizer.conv_in.in_channels:
            raise ValueError("Expected a nonempty normalized H3 latent [B,24,T,H,W]")
        if not x.is_floating_point():
            raise TypeError("H3 latent must be floating point")
        if type(tier) is not int or not 1 <= tier <= 6:
            raise ValueError("LBH tier must be an integer in [1,6]")
        low = x.shape[-2:]
        target = tuple(dim * 2 for dim in low)
        if target_hw is not None and tuple(target_hw) != target:
            raise ValueError(f"Expected exact spatial x2 target {target}, received {target_hw}")
        return target

    def _stage(self, x, embedding, batch, frames, layers, temporal, past, present):
        for index, layer in enumerate(layers):
            x = layer(x, embedding)
            if index % self.temporal_every == 0:
                _, channels, height, width = x.shape
                sequence = x.reshape(batch, frames, channels, height, width).transpose(1, 2)
                if past is None:
                    sequence = temporal(sequence)
                else:
                    sequence, cache = temporal.forward_chunk(sequence, next(past))
                    present.append(cache)
                x = sequence.transpose(1, 2).reshape(batch * frames, channels, height, width)
        return x

    def _run(self, x, size, tier, past=None):
        batch, channels, frames, height, width = x.shape
        embedding = self.resizer.embed(size[0] / height, size[1] / width, tier)
        embedding = embedding.expand(batch * frames, -1)
        x = x.transpose(1, 2).reshape(batch * frames, channels, height, width)
        x = self.resizer.conv_in(x)
        present = []
        x = self._stage(x, embedding, batch, frames, self.resizer.in_blocks,
                        self.temporal_blocks[0], past, present)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        x = self._stage(x, embedding, batch, frames, self.resizer.out_blocks,
                        self.temporal_blocks[1], past, present)
        x = self.resizer.conv_out(F.silu(self.resizer.norm_out(x)))
        return x.reshape(batch, frames, channels, *size).transpose(1, 2), tuple(present)

    @torch.no_grad()
    def forward(self, x, *, chunk_size=5):
        """Split a stored clip into chunks. Use forward_chunk for a live stream."""
        if self.training:
            raise RuntimeError("Call model.eval() before inference")
        size = self._input_size(x, None, 1)
        if chunk_size is None:
            return self._run(x, size, 1)[0]
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer or None")
        state = None
        outputs = []
        for chunk in x.split(chunk_size, dim=2):
            output, state = self.forward_chunk(chunk.contiguous(), state=state)
            outputs.append(output)
        return torch.cat(outputs, dim=2)

    @torch.no_grad()
    def forward_chunk(self, x, state=None, *, target_hw=None, tier=1):
        """Return the upsampled chunk and updated state for a single stream.

        Start each new video with state=None. Pass the returned state to the
        next call with only the new frames. Chunk length may change between calls,
        including a final partial chunk. No lookahead or final flush is needed.
        """
        if self.training:
            raise RuntimeError("Call model.eval() before inference")
        size = self._input_size(x, target_hw, tier)
        signature = (x.shape[:2], x.shape[-2:], size, x.device, x.dtype, tier)
        if state is None:
            histories = (None,) * self.temporal_calls
        else:
            histories = state.histories
            if state.signature != signature or len(histories) != self.temporal_calls:
                raise ValueError("Cached video shape, precision, device or tier changed")
        output, histories = self._run(x, size, tier, iter(histories))
        return output, StreamState(signature, histories)
