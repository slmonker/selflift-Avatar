"""Streaming 2× spatial upsampling for normalized MiniMax H3 video latents."""

from collections.abc import Mapping
from pathlib import Path

import torch

from .model import CausalVideoLatentResizer, StreamState

__all__ = ["CausalVideoLatentResizer", "StreamState", "load_model"]


def load_model(checkpoint, device="cpu"):
    """Load a trained H3-Causal-Upsampler on the selected device in eval mode.

    Use a safetensors state dict or a trusted PyTorch file containing a state
    dict, directly or under 'model' or 'state_dict'. Keep FP32 parameters and
    use autocast at inference time for BF16 execution.
    """
    if str(device).split(":")[0] == "npu":
        import torch_npu  # noqa: F401  Register the NPU device before torch.device.

    path = Path(checkpoint)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, Mapping):
            state = state.get("model", state.get("state_dict", state))
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Expected a nonempty H3-Causal-Upsampler state dict")
    model = CausalVideoLatentResizer()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)
