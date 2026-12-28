# Changelog

## Main branch — Causal detail controls

- Add `causal_strength` (1.0) and `causal_high_freq_suppression` (0.0) to both H3 video samplers. Defaults preserve the original Causal lift. Standard LBH models and `none` ignore both settings.
- Keep existing widget positions and restore defaults for blank status entries in older workflows. The loader identifies the actual model by its weights.
- Document the experimental controls, texture trade-offs and limits in [English](docs/H3_CAUSAL_UPSAMPLER.md#causal-detail) and [中文](docs/H3_CAUSAL_UPSAMPLER_CN.md#causal-detail).

## Main branch — 2026-12-28

- Add built-in **H3-Causal-Upsampler** support to the existing `SelfLiftAvatarH3Sampler` and `SelfLiftAvatarH3SpatialAnchoredSampler` nodes. Select `H3-Causal-Upsampler/model.safetensors` in `upscaler_model`; no duplicate node or node-ID change is required.
- Detect Causal by its weight keys and route it to a dedicated streaming lifter inside SelfLift's low-resolution → high-resolution transition. Existing LBH 3D/FP16 loading and default selection remain unchanged when an LBH checkpoint is installed.
- Preserve each family's input contract: LBH keeps its mean/std normalization; Causal receives SelfLift's `z0_low` directly as ComfyUI's normalized H3 sampler latent, exactly like the official Causal node. A regression test pins the raw-normalized reference forward.
- Support `causal_chunk_size=5` (default, throughput) and `1` (lower peak activation memory), fresh per-clip streaming state, exact-2× validation, BF16 autocast where ComfyUI enables it, and chunk-aware ComfyUI model-management estimates.
- Put Causal weights in the standard `ComfyUI/models/latent_upscale_models/H3-Causal-Upsampler/` folder; weights are not bundled. Add bilingual setup/architecture/limits guides at [`docs/H3_CAUSAL_UPSAMPLER_CN.md`](docs/H3_CAUSAL_UPSAMPLER_CN.md) and [`docs/H3_CAUSAL_UPSAMPLER.md`](docs/H3_CAUSAL_UPSAMPLER.md).
- Vendor the inference architecture from WillWu111/H3-Causal-Upsampler (MIT) with its license and the weight license notice.
- Credit and thank **WillWu111 (Yunfeng Wu)** for creating and open-sourcing H3-Causal-Upsampler, and **LBH-123-AI** for the original MiniMax H3 Latent Upscaler architecture and weights that both this project and the Causal model build on. Model links are listed prominently in both READMEs, both Causal guides and `NOTICE.md`.
- Add the new updated demo video (`docs/assets/demo-causal-upsampler.mp4`, 44.9 s, 1920×982, H.264/AAC) with a poster and inline links in both READMEs and both Causal guides.
- Add 7 Causal tests. The existing 94 CPU regressions and both frontend suites still pass (101 CPU tests total when the optional real-weight fixture is present). Full real-H3 visual A/B remains outside the automated suite.

## Main branch — 2026-11-02

- Merge the full-frame low-resolution anchor, content-aware cut placement and seam diagnostics into the original `SelfLiftAvatarH3Sampler` spatial path without adding new node options.
- Add an independent spatial-anchor TEST node for A/B control (`spatial_anchor=off`).
- Fix the H3 reference payload to include `ref_audio_t=0` for the uncropped low-resolution video reference.
- Fix plan serialization for the ComfyUI WebSocket UI by excluding internal content-state objects.
- Add a compact seam diagram to the existing tiling status panel and emit per-seam `relative_diff` diagnostics.
- 94 CPU tests and both frontend suites pass.
- Special thanks to [hashu786/ComfyUI-Tessera](https://github.com/hashu786/ComfyUI-Tessera) for the inspiration around anchoring every tile to the same ground truth and treating tile/seam diagnostics as first-class engineering signals. The implementation here is adapted to SelfLift Avatar and does not copy Tessera code.

## Main branch — 2026-10-25 (not yet packaged)

- Fix the MiniMax H3 latent upscaler inventing frame-0 content in long clips (`T > 32` latent frames): temporal chunk halos now use `reflect` padding instead of repeating the causal first frame.
- Preserve the previous `replicate` behavior as a fallback for unusual custom models where the temporal overlap is not smaller than the latent length.
- Add five regression tests. Short clips remain on the unpadded path, and long-clip interior frames outside the first/last windows remain byte-for-byte unchanged.
- 80 CPU tests and both frontend suites pass. A real `minimax_h3_latent_upscaler_3d_conv_v1_bf16` A/B reduced synthetic frame-0 residual max from 13.46 (`replicate`) to 1.01 (`reflect`), versus 0.92 for the full-sequence reference.

## Main branch — 2026-10-20 (not yet packaged)

- Add `highres_tiling_mode` with `spatial`, `global_stream`, `global`, and `global_ram`.
- Add `highres_token_chunk` for global projection/MLP batching and `highres_weight_cache_gb` for the `global_stream` DynamicVRAM budget.
- Keep `spatial` as the backward-compatible default; existing workflows are unchanged.
- Add full-sequence H3 block chunking adapted from Fish4AI/comfyui-SelfLift-Fish: Q/K/V projections and MLP are batched, while K/V context and layout remain complete.
- Chunk video/audio input projections and final-head rows without changing attention math.
- Preserve arbitrary video/audio masks in global modes; `spatial` keeps its existing video-all-1/audio-all-0 restriction.
- If TST or another attention override is active, automatically fall back to full-sequence dense attention with chunked MLP instead of raising.
- Remove only the ComfyUI dense attention backend selector for the fallback path; TST/Motion Context overrides are preserved.
- Fix compatibility with ComfyUI H3 versions that do not expose `MiniMaxH3Model._embed_and_pack`.
- Add `example_workflows/H3+selflift-avatar-fixed.json`, a working `global_stream` example with the new controls and sanitized local paths.
- 75 CPU tests pass, including the existing workspace-regression tests; both stub-frontend suites pass. Real H3 GPU quality/VRAM verification remains required.
- Special thanks to [Fish4AI](https://github.com/Fish4AI) and the [comfyui-SelfLift-Fish](https://github.com/Fish4AI/comfyui-SelfLift-Fish) project for the global-context implementation this work builds on.

## Main branch — 2026-10-09 (not yet packaged)

- Fix high-resolution tiling workspace estimation crashing on `None` entries or expired wrapped model references in ComfyUI's loaded-model list.
- Preserve live-model memory accounting, deduplication, device filtering and sampling/tiling behavior; do not force model unloading or garbage collection.
- Document the trigger, interruption/retry observation, backend restart requirement and verification limits in both READMEs.
- 57 CPU tests (four new regression tests) and both stub-frontend suites pass. Full GPU generation after this fix remains unverified; the v0.1.4 release archive is unchanged.

## Documentation correction — 2026-10-06

- Clarify that dual-model sampling already existed through `model` / `model_hires`. The October 5 update renames and reorders those inputs, corrects high-resolution device selection, and adds validation/tests; it does not introduce dual-model sampling or forced unloading.
- Correct both READMEs and the update description below. No runtime code changes.

## Main branch — 2026-10-05 (not yet packaged)

- Rename existing dual-model inputs on both H3 and Image samplers: required `model` → `low_res_model`, optional `model_hires` → `high_res_model`. Preserve the existing high-resolution fallback to the low-resolution model; dual-model sampling is not new in this update.
- Breaking workflow change: the old sampler input names are no longer accepted; existing workflows must reconnect to the renamed inputs. The H3 TST patch node is unchanged.
- Display the high-resolution socket directly below the low-resolution socket and preserve link targets when reordering restored root-graph inputs.
- Use the selected high-resolution model's load device for its sampling stage and validate its sampler compatibility.
- Document wiring, migration, shared-conditioning constraints, and verification limits in both READMEs.
- 53 CPU tests and both frontend test suites pass. Real dual-model quality and peak VRAM remain unverified; the v0.1.4 release archive is unchanged.

## v0.1.4-experimental — 2026-09-18

- Display actual automatic tile count on the first line of the node panel; show pending before planning and no-split for one tile.
- Send structured plan data through live events and completed/cached UI results; preserve old cached-text support.
- Reset stale counts for settings changes and new runs; do not overwrite manual dropdown values.
- Add numeric-node-ID lookup fallback for live updates.
- Sampling and tiling algorithms unchanged. 47 CPU tests and expanded stub-DOM frontend callback tests pass.

## v0.1.3-experimental — 2026-09-18

- Add backward-compatible auto/manual tile count and direction controls to the H3 sampler.
- Manual dropdown offers 2, 4, 6, 8 (default 2); auto retains the original 1–8 search.
- Keep English as the homepage and update the separate Chinese README, including VRAM estimation caveats.
- Show actual spatial plan, estimated memory and errors in a read-only node panel.
- Keep overlaps automatic and preserve the full-audio mask restriction.
- 47 CPU tests and frontend callback tests with a stub DOM passed; real model and live frontend verification pending.

## v0.1.2-experimental — 2026-09-16

- Allow high-resolution tiling for the validated audio-only mask case: video mask all 1, audio mask all 0.
- Automatically select spatial direction and tile count from available workspace; 1–8 tiles are possible.
- Forward the complete audio latent and H3 audio conditioning to every video tile.
- Keep rejecting partial/soft video masks, partial/soft audio masks, dynamic mask schedules, and ControlNet with the H3 tiling path.
- Add tile-stitching and masked-tiling regression tests; 34 CPU tests pass.
- Add separate English and Chinese documentation; English README is the repository homepage.
- Add a clickable GIF preview and publish the maintainer-provided `_00011-audio.mp4` as a public Release asset.
- Publish the additional maintainer-provided `Selflift Avatar demo.mp4` as a public demo Release asset.

## v0.1.1-experimental

- Connect H3 native audio conditioning and model-input audio injection instead of only restoring audio after prediction.
- Separate the high-resolution noisy resume state from the clean inpaint anchor.
- Preserve dual-stream masks, multi-channel masks, and constant image-sized SolidMask audio compatibility.
- 28 CPU tests passed; no systematic lip-sync benchmark.

## v0.1.0-experimental

- Independent Avatar H3, Image, and TST node registrations without overriding the original plugin.
- H3 dual-stream masks, multi-channel video masks, packed masks, and static audio constraints.
- H3 audio-scale correction and the masked pure pixel-anchor fix.
