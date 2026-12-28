# Third-party notice

The full-sequence H3 memory-saving modules in this folder are adapted from
[Fish4AI/comfyui-SelfLift-Fish](https://github.com/Fish4AI/comfyui-SelfLift-Fish):

- `h3_global_tiling.py`
- `h3_stream_attention.py`
- `h3_ram_attention.py`
- `h3_output_chunking.py`
- `h3_prepared_weights.py`

Local changes add selflift-Avatar mask propagation, lazy loading, node wiring,
status reporting, input-projection chunking, and CPU/UI tests. The original
SelfLift project is by facok; Fish's global-context work is by the Fish4AI
maintainers. This fork is independent and is not an official release of either
project. Model weights, the H3 backbone, and ComfyUI remain subject to their own
licenses.

## H3-Causal-Upsampler

The optional Causal latent-lifter integration vendors the inference architecture in
`h3_causal/` from
[WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler),
licensed under MIT. Changes in this project add ComfyUI model management, input-contract
handling, exact-2× validation and integration with SelfLift's latent lift.

Weights are not included. The model and weights were created and released by
**Yunfeng Wu (WillWu111)**:

- Original project, inference code, demos and model notes:
  [WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler)
- Original model card and weights:
  [yunfengWu/H3_Causal_Upsampler](https://huggingface.co/yunfengWu/H3_Causal_Upsampler)

The upstream model card declares Apache-2.0 for the checkpoint. The upstream MIT license is
preserved as `LICENSE-H3-Causal-Upsampler.txt`; the model-repository license text is preserved
as `LICENSE-H3-Causal-Weights-Apache-2.0.txt`.

H3-Causal-Upsampler identifies **LBH-123-AI's MiniMax H3 Latent Upscaler** as its base model,
and its model code is adapted from LBH-123-AI's implementation. That original work is also the
basis of SelfLift-Avatar's existing LBH 3D latent upscaler:

- [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) (model and weights)
- [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) (original ComfyUI nodes and comparisons)

The upstream Causal and LBH projects also acknowledge **Ttl's ComfyUi_NNLatentUpscale** and the
**LTX 2.3 Spatial Upscaler**. We retain and pass through those acknowledgements without claiming
their work as our own.

## Thanks

Special thanks to [Fish4AI](https://github.com/Fish4AI), author of
[comfyui-SelfLift-Fish](https://github.com/Fish4AI/comfyui-SelfLift-Fish), for
publishing the global-context memory-saving work that this project adapts. The
full-sequence chunking, head-group streaming, host-RAM staging, output chunking,
and prepared-weight reuse modules in this folder originate from that work.

Thanks also to facok for the original comfyui-SelfLift project and to the
SelfLift paper authors.

**Heartfelt thanks to WillWu111 (Yunfeng Wu) for creating and open-sourcing
H3-Causal-Upsampler** — its weights, 2× streaming architecture, inference implementation,
documentation and comparisons made this integration possible. Thanks also to **LBH-123-AI**
for the original MiniMax H3 Latent Upscaler architecture, weights, ComfyUI nodes and evaluation
work on which the Causal model and our LBH support build. Finally, thanks to Ttl, the LTX 2.3
Spatial Upscaler authors, and the other projects acknowledged by those upstream authors.
