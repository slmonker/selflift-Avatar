"""Optional spatial tile blending for the Diffusers MiniMax H3 video VAE."""

from copy import copy
from functools import partial

import torch


def _stitch_tiles(blend, tiles, height_overlaps, width_overlaps):
    """Blend both axes at tile intersections, retaining the VAE's own ramps."""
    rows = []
    for i, row in enumerate(tiles):
        top = height_overlaps[i - 1] if i else 0
        bottom = height_overlaps[i] if i + 1 < len(tiles) else 0
        parts = []
        left = None
        for j, tile in enumerate(row):
            if top:
                tile = blend(tiles[i - 1][j], tile, top, dim=-2)
            if j and width_overlaps[j - 1]:
                tile = blend(left, tile, width_overlaps[j - 1], dim=-1)

            # Keep the vertically blended edge. Using the raw left tile here
            # would discard the top-left contribution at a four-way overlap.
            left = tile
            right = width_overlaps[j] if j + 1 < len(row) else 0
            parts.append(tile[..., :tile.shape[-2] - bottom, :tile.shape[-1] - right])
        rows.append(torch.cat(parts, dim=-1))
    return torch.cat(rows, dim=-2)


def decode_with_tile_fix(vae, z: torch.Tensor, return_dict: bool = True):
    """Call a Diffusers AutoencoderKLMiniMaxH3 decoder with corrected tile corners.

    Pass the same denormalized latent tensor as for vae.decode(z). The VAE
    controls tiling, temporal chunking, precision and the output format.
    The original instance, including its encoder, keeps its normal behavior.
    """
    if not callable(getattr(vae, "decode", None)) or not hasattr(vae, "use_tiling"):
        raise TypeError("Expected a Diffusers AutoencoderKLMiniMaxH3 instance")
    if not vae.use_tiling:
        return vae.decode(z, return_dict=return_dict)
    if not all(callable(getattr(vae, name, None)) for name in ("_stitch_tiles", "_blend")):
        raise TypeError("This VAE lacks the MiniMax H3 tile blending interface")

    # Only the method lookup changes for this call. Parameters and submodules
    # are shared, and no global or instance patch needs to be undone.
    decoder = copy(vae)
    if decoder is vae or getattr(decoder.decode, "__self__", None) is not decoder:
        raise TypeError("Pass the unwrapped Diffusers MiniMax H3 VAE to decode_with_tile_fix")
    decoder._stitch_tiles = partial(_stitch_tiles, vae._blend)
    return decoder.decode(z, return_dict=return_dict)
