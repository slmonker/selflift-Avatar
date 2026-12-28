# Built-in H3-Causal-Upsampler support

Since the 2026-12-28 update to `main`, the existing selflift-Avatar H3 sampler nodes can
use [WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler)
as the learned latent lifter inside SelfLift's low-resolution → high-resolution transition.
This is not a second sampler node or a post-processing stage. Existing LBH 3D upscalers keep
their previous behavior and node IDs.

## Model, original authors, and acknowledgements

Please download the weights from and star the original authors' releases:

| Project | Author / maintainer | Link |
| --- | --- | --- |
| **H3-Causal-Upsampler model weights** | **Yunfeng Wu / WillWu111** | [Hugging Face `yunfengWu/H3_Causal_Upsampler`](https://huggingface.co/yunfengWu/H3_Causal_Upsampler) |
| **H3-Causal-Upsampler original project** (code, demos, documentation) | **WillWu111 / Yunfeng Wu** | [GitHub `WillWu111/H3-Causal-Upsampler`](https://github.com/WillWu111/H3-Causal-Upsampler) |
| **LBH 3D Latent Upscaler base-model weights** | **LBH-123-AI** | [Hugging Face `LBH-123-AI/Minimax_h3_latent_Upscaler`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) |
| **Original LBH ComfyUI node and comparisons** | **LBH-123-AI** | [GitHub `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler`](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) |

> **Our heartfelt thanks to WillWu111 (Yunfeng Wu) for open-sourcing the H3-Causal-Upsampler weights, inference code, technical notes, and visual comparisons.**
> **We also sincerely thank LBH-123-AI for open-sourcing MiniMax H3 Latent Upscaler: H3-Causal-Upsampler uses it as its base model, and our existing LBH 3D support benefits directly from it.**
>
> This project only adapts those upstream works into SelfLift's internal latent lift. The model design, training, and weights belong to their original authors. For citations or further development, follow the [upstream repository](https://github.com/WillWu111/H3-Causal-Upsampler), [model card](https://huggingface.co/yunfengWu/H3_Causal_Upsampler), and the papers/projects acknowledged there.

The upstream Causal architecture also credits **Ttl's ComfyUi_NNLatentUpscale** and the **LTX 2.3 Spatial Upscaler**; the original LBH project acknowledges them as well. We thank them here too and retain all upstream license and notice texts.

## Demo

[![H3-Causal-Upsampler × SelfLift-Avatar update demo: Before / After comparison](assets/demo-causal-upsampler-poster.jpg)](assets/demo-causal-upsampler.mp4)

▶ **[Play / download the full demo (MP4, about 45 seconds, original audio)](assets/demo-causal-upsampler.mp4)**

This is the result demo attached to the update. The original MP4 is stored in `docs/assets/`.

## Install the weights

The model is not bundled in this repository. Place it in ComfyUI's standard folder:

```text
ComfyUI/models/latent_upscale_models/H3-Causal-Upsampler/
├── config.json
└── model.safetensors
```

```bash
hf download yunfengWu/H3_Causal_Upsampler \
  config.json model.safetensors \
  --local-dir ComfyUI/models/latent_upscale_models/H3-Causal-Upsampler
```

- [Hugging Face model](https://huggingface.co/yunfengWu/H3_Causal_Upsampler)
- 182,140,312 parameters; `model.safetensors` is 728,589,672 bytes.
- SHA-256: `139092bfc3b4c8c0ed835af8f37e3199121cff6095fd65d6a5acc7cc85f88515`.
- Restart the ComfyUI backend after downloading. Subfolders are scanned recursively.

## Use it

Add the normal `SelfLiftAvatarH3Sampler` (recommended) or the
`SelfLiftAvatarH3SpatialAnchoredSampler` test node. Both now accept Causal in their
`upscaler_model` dropdown. The image SelfLift sampler and the TST helper are unchanged.

1. Select `H3-Causal-Upsampler/model.safetensors` in `upscaler_model`.
2. Keep `lowres_scale=0.5`. Causal performs an **exact 2× spatial lift only**. Other effective
   ratios raise a clear `ValueError` with the input and target shapes. Check the target latent
   rounding or use an LBH upscaler for arbitrary ratios.
3. `causal_chunk_size` is a new optional widget:
   - `5` (default): five latent frames per streaming call, faster;
   - `1`: frame-by-frame, lower peak activation memory.
   It is ignored for LBH and `none`.
4. A useful starting point is `seed` fixed, `rho=0`, `transition_step=4`,
   `lowres_scale=0.5`. Keep your models, references, and sigma schedule unchanged and run a
   short same-seed A/B against your existing LBH checkpoint before longer renders.

### Migrating from the separate Causal build

Keep the original `selflift-Avatar` plugin and put the weights in the standard folder above.
If you installed `selflift-Avatar-Causal`, move that plugin folder outside `custom_nodes`.
Restart ComfyUI and refresh the page. Use the existing sampler's `upscaler_model` dropdown
to switch between LBH and Causal without adding another sampler or rewiring the graph.

When loading a saved workflow, the frontend maps the retired node types to the original
nodes and preserves separate comparison branches. Save the workflow again to persist the new types.
For direct API requests, change `SelfLiftAvatarCausalH3Sampler` to `SelfLiftAvatarH3Sampler`
and remove `Causal` from the corresponding spatial anchor type as well.

<a id="causal-detail"></a>

### Causal detail controls and limits

Both H3 video samplers apply these experimental settings during the resolution transition, before optional pixel anchoring and high-resolution re-noising. Workflows that omit them use the defaults.

| Control | Range and step | Default | Effect |
| --- | --- | --- | --- |
| `causal_strength` | 0–1 in 0.05 steps | 1.00 | Scales the full difference between Causal and a bilinear lift. At 0 the network forward is skipped and suppression has no effect. The checkpoint still loads and the exact 2× requirement still applies. |
| `causal_high_freq_suppression` | 0–1 in 0.05 steps | 0.00 | Blends the original difference with a smoothed version. At 0 the difference stays intact. At 1 the entire difference gets one smoothing pass. |

**Tuning**

Keep the reference, final H3 prompt after any automatic expansion, seed, transition step and sigma schedule fixed.
Start at `1.00 / 0.00` (strength / suppression). Raise suppression alone to `0.30`. If texture still looks excessive, lower strength to `0.85`.
Compare dark areas, hair and lettering at the same timestamp. Reduce suppression first if edges soften. These are trial settings with no validated quality gain.
Reset to `1.00 / 0.00` to bypass both adjustments. Select an LBH checkpoint for an LBH comparison.

**Scope**

- Each video latent frame uses a bilinear baseline. The filter smooths the difference between Causal and that baseline with a 3×3 binomial kernel and replicated borders. Suppression blends the two residuals. Strength scales the result before adding it back to the baseline. The controls never mix frames or process audio.
- Smoothing can attenuate real texture along with artifacts. It cannot distinguish dust or snow from other scene elements. Diagonal lines or flicker introduced during later sampling or VAE decoding may persist. Check the expanded prompt if you see excessive particles.
- `causal_chunk_size` tunes throughput and memory use. LBH and `none` ignore all Causal options. The UI hides them for standard LBH filenames. Renamed files or linked selectors may still show the controls. The loaded weights determine whether they apply.

### Default-selection compatibility

When both an LBH 3D checkpoint and Causal are installed, `upscaler_model` still prefers the
LBH 3D file (`minimax_h3_latent_upscaler_3d_*`). Adding Causal therefore does not silently
change an existing LBH user's compute path. A fresh install with only Causal weights selects
Causal automatically. You can always switch explicitly.

### Relation to the standalone Causal node

The upstream node does `H3 sampler LATENT → Causal 2× → refiner or VAE decode`. Here Causal
runs inside SelfLift's existing transition: it lifts the low-resolution clean endpoint
(`z0_low`) before SelfLift continues its high-resolution sampling. Audio stays on SelfLift's
existing H3 audio-video path; Causal receives only the 24-channel video latent.

## Implementation notes

- The vendored `h3_causal/` inference code comes from WillWu111/H3-Causal-Upsampler under
  its MIT license (`LICENSE-H3-Causal-Upsampler.txt`). The weight license text supplied by the
  model repository is in `LICENSE-H3-Causal-Weights-Apache-2.0.txt`.
- `h3_upscaler._load_model` detects Causal by weight keys
  (`resizer.conv_in.weight` and `temporal_blocks.0.dwconv.weight`), so renamed checkpoints are
  still recognized. It builds `CausalVideoLatentResizer`, never `LatentResizer3D`.
- **Do not apply LBH's normalization to Causal.** LBH nodes normalize with
  `(x - LATENTS_MEAN) / LATENTS_STD` before inference and reverse it afterwards. The official
  Causal node directly consumes ComfyUI's normalized H3 sampler latent. H3's
  `latent_format.process_out` is the identity, so SelfLift's `z0_low` is already in that domain.
  This integration passes `z0_low` directly to Causal and returns its FP32 result directly at the defaults.
  An extra LBH-style transform distorts the input and causes washed-out brightness, color
  blocks, and damaged detail.
- Weights stay FP32. On CUDA/NPU with ComfyUI's BF16 policy enabled, inference uses
  `torch.autocast(..., bfloat16)` like the upstream Causal node. Output is accumulated on
  ComfyUI's intermediate device.
- Each call starts with a fresh `StreamState`; temporal history never crosses calls or shots.
  `causal_chunk_size` controls throughput and peak memory. Each temporal convolution site caches
  features from four previous latent frames.
- The model is cached through ComfyUI's `CoreModelPatcher` and scheduled via
  `load_models_gpu` with a chunk-aware memory estimate.

## Validation and limits

Run `python tests/test_causal_upscaler.py` with the ComfyUI Python environment. Seven new tests
cover weight-key detection (including a renamed file), raw-normalized equivalence with the
official Causal forward for chunk sizes 5 and 1, state reset, exact-2×/channel validation,
automatic routing, backward-compatible defaults, and strict loading of the real 182,140,312
parameter checkpoint when present in `models/latent_upscale_models`.

The version before these detail controls passed 94 CPU regressions and both stub-frontend suites. Real weights also
passed CPU and RTX 5090 D BF16-autocast smoke forwards during development. A full H3 video
sampling run is not a repository test because it needs the large H3 stack and specific hardware.

Causal is a new model (released 2026-12-21); treat its chunk size, refinement strength, step
count, and look as items to validate on your own footage with the same seed. It performs only
spatial 2×. The vendored code matches the current Causal checkpoint format; a future architecture
will need another adapter. Its placement in SelfLift also differs from the standalone node's
refiner schedule, so do not assume identical final quality.

To fall back, select your LBH 3D checkpoint again (or `none` with an appropriate `rho`).
Deleting the model folder and restarting removes Causal from the dropdown; the plugin itself
does not need to be removed.
