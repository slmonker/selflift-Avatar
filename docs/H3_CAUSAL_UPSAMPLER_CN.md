# 内置 H3-Causal-Upsampler 支持

自 2026-12-28 的 `main` 起，`selflift-Avatar` 的现有 H3 采样节点可以直接把
[WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler)
用作 SelfLift 内部的 learned latent lifter。它不是额外的后处理节点，也不是第二个采样器；
原来的 LBH 3D upscaler 行为保持不变。

> 模型与节点 ID 均未改变。旧工作流继续使用 `SelfLiftAvatarH3Sampler`；已有 LBH 权重时，
> 默认 `upscaler_model` 仍是 LBH 3D。要使用新路径，只需选择 Causal 权重。

## 模型、原作者与致谢

请优先通过原作者发布的渠道下载、阅读说明并给上游项目点 Star：

| 项目 | 作者 / 维护者 | 链接 |
| --- | --- | --- |
| **H3-Causal-Upsampler 模型权重（本文的主角）** | **Yunfeng Wu / WillWu111** | [Hugging Face `yunfengWu/H3_Causal_Upsampler`](https://huggingface.co/yunfengWu/H3_Causal_Upsampler) |
| **H3-Causal-Upsampler 原项目（代码、演示与说明）** | **WillWu111 / Yunfeng Wu** | [GitHub `WillWu111/H3-Causal-Upsampler`](https://github.com/WillWu111/H3-Causal-Upsampler) |
| **Causal 所基于的 LBH 3D Latent Upscaler 权重** | **LBH-123-AI** | [Hugging Face `LBH-123-AI/Minimax_h3_latent_Upscaler`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) |
| **LBH 原版 ComfyUI 节点与对比报告** | **LBH-123-AI** | [GitHub `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler`](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) |

> **衷心感谢 WillWu111（Yunfeng Wu）开源 H3-Causal-Upsampler 的模型权重、推理代码、技术说明和可视化对比！**
> **同样衷心感谢 LBH-123-AI 开源 MiniMax H3 Latent Upscaler：Causal 作者以它为 base model，本项目原有的 LBH 3D 支持也直接受益于它。**
>
> 本项目只是将上述上游成果适配进 SelfLift 的内部 latent lift。模型设计、训练和权重归原作者所有；
> 如果你想引用或进一步开发，请以[上游仓库](https://github.com/WillWu111/H3-Causal-Upsampler)、[模型卡](https://huggingface.co/yunfengWu/H3_Causal_Upsampler)以及上游致谢的原始论文和项目为准。

Causal 上游架构还明确参考了 **Ttl 的 ComfyUi_NNLatentUpscale** 以及 **LTX 2.3 Spatial Upscaler**；LBH 原项目的 README 也对这些工作致谢。我们在此一并致谢，并保留源码和模型附带的所有许可与告知。

## 更新演示

[![H3-Causal-Upsampler × SelfLift-Avatar 更新演示：Before / After 对比](assets/demo-causal-upsampler-poster.jpg)](assets/demo-causal-upsampler.mp4)

▶ **[播放 / 下载完整演示视频（MP4，约 45 秒，含原声）](assets/demo-causal-upsampler.mp4)**

该视频为本次更新附带的效果演示，原始 MP4 随仓库保存在 `docs/assets/`。

## 1. 安装权重

上游仓库提供 ComfyUI 节点，本项目只内置了推理所需的模型结构；权重仍需单独下载，且
**不要提交进本仓库**。放到 ComfyUI 标准目录：

```text
ComfyUI/
└── models/
    └── latent_upscale_models/
        └── H3-Causal-Upsampler/
            ├── config.json
            └── model.safetensors
```

例如：

```bash
hf download yunfengWu/H3_Causal_Upsampler \
  config.json model.safetensors \
  --local-dir ComfyUI/models/latent_upscale_models/H3-Causal-Upsampler
```

- Hugging Face：<https://huggingface.co/yunfengWu/H3_Causal_Upsampler>
- `model.safetensors`：728,589,672 字节，182,140,312 个参数；
  SHA-256 `139092bfc3b4c8c0ed835af8f37e3199121cff6095fd65d6a5acc7cc85f88515`。
- `config.json` 仅供工具链记录架构；节点从权重键和形状加载模型，不依赖这个文件。
- 放入后重启 ComfyUI 后端，下拉框会自动发现它。权重在子目录中会被递归扫描。

## 2. 在 SelfLift-Avatar 中使用

节点仍从 `selflift-Avatar` 分类添加：

| 节点 | 支持情况 |
| --- | --- |
| `SelfLiftAvatarH3Sampler` | **推荐。** 内部 lift 支持 LBH 3D 与 Causal。 |
| `SelfLiftAvatarH3SpatialAnchoredSampler` | TEST 节点，同样支持两种 upscaler。 |
| `SelfLiftAvatarImageSampler` | 仅图像 SelfLift；不使用本 Causal 视频模型。 |
| `SelfLiftAvatarH3TST` | 与 upscaler 无关。 |

操作步骤：

1. 先把 `SelfLiftAvatarH3Sampler` 的 `upscaler_model` 设为
   `H3-Causal-Upsampler/model.safetensors`。
2. 保持 `lowres_scale=0.5`。Causal 网络只做 **精确 2× 空间 lift**；如果目标 latent 不是
   输入的两倍，会抛出带尺寸的 `ValueError`，不会悄悄输出错误尺寸。遇到这个错误时检查
   `lowres_scale`、目标分辨率以及 H3 latent 的取整结果，或换回 LBH。
3. `causal_chunk_size` 是新加的可选控件：
   - `5`（默认）：每次流式处理 5 个 latent 帧，吞吐量优先；
   - `1`：逐帧处理，峰值激活显存最低。
   它只对 Causal 生效，LBH 和 `none` 会忽略它。
4. `rho=0`、`transition_step=4`、`lowres_scale=0.5` 是维护者测试 Causal 时的起点。
   保留你原本的模型、参考图和 sigma 日程，先用短镜头 + 固定 seed 与 LBH 做 A/B。

### 从独立 Causal 版迁移

只需保留原来的 `selflift-Avatar` 插件。将权重放入上面的标准目录，若已安装
`selflift-Avatar-Causal`，将该插件目录移到 `custom_nodes` 之外。重启 ComfyUI 并刷新页面。
打开原有采样器，在 `upscaler_model` 中切换 LBH 或 Causal，无需新增采样器或改动连线。

前端打开旧工作流时，会把独立版的节点类型映射到原节点。原来用于对比的两条分支会保留。
重新保存即可写入新的类型名。直接调用 API 的脚本请把 `SelfLiftAvatarCausalH3Sampler`
改为 `SelfLiftAvatarH3Sampler`，空间锚点版本同样去掉类型名中的 `Causal`。

<a id="causal-detail"></a>

### Causal 细节控制与局限性

这两个实验参数在 SelfLift 的低清转高清阶段生效，位于像素锚点校正和高清重加噪之前。
两个 H3 视频采样节点都支持它们。已有工作流省略这两项时使用默认值。

| 控件 | 范围与步长 | 默认值 | 实际作用 |
| --- | --- | --- | --- |
| `causal_strength` | 0–1，每次 0.05 | 1.00 | 控制 Causal 输出与双线性放大结果之间的全部差值。设为 0 会跳过网络前向，此时高频抑制无效。仍需加载权重并满足精确 2× 的尺寸要求。 |
| `causal_high_freq_suppression` | 0–1，每次 0.05 | 0.00 | 控制差值的空间平滑比例。0 保留原差值，1 使用完全经过一次滤波的差值。 |

**调参顺序**

固定参考图、最终送给 H3 的提示词、种子、切换步数和 sigma 日程。若使用自动扩写，请固定扩写后的文本。
从 `1.00 / 0.00` 开始，先只把抑制调到 `0.30`。如果仍有过多纹理，再把强度降到 `0.85`。
对照同一帧的暗部、发丝和小字。如果细节变糊，先减小抑制。以上数值仅供试调，尚无画质验证。
恢复 `1.00 / 0.00` 即可跳过这两项处理。若要对照 LBH，请直接切换权重。

**处理范围**

- 每帧以双线性放大为基准，对 Causal 输出与基准之差做 3×3 二项式平滑，边界复制。按抑制比例混合原差值与平滑差值，再乘以强度并加回基准。两项均只处理视频潜变量，不混合相邻帧。
- 这种平滑会同时影响真实纹理和伪影。它无法识别灰尘、雪花等场景内容，也无法保证消除 VAE 解码或后续采样形成的斜纹、闪烁。若画面中漂浮物过多，请检查扩写后的提示词。
- `causal_chunk_size` 调节显存与吞吐。LBH 和 `none` 忽略全部 Causal 控件。前端按文件名隐藏标准 LBH 的控件。改名文件或外接模型选择器可能仍显示控件，实际处理取决于加载的权重类型。

### 默认选择如何决定

- 如果模型目录里同时有 LBH 3D 和 Causal，`upscaler_model` 默认仍优先选 LBH 3D
  （`minimax_h3_latent_upscaler_3d_*`），避免更新插件后悄悄切换已有用户的计算路径。
- 如果只有 Causal，默认会选它；也可以随时手动切换。
- Causal 是显式选择项，不会覆盖 LBH 3D 或 FP16 文件。

### 与官方独立 Causal 节点的关系

官方独立节点是“H3 sampler LATENT → Causal 2× → refiner 或 VAE 解码”。
本项目的接入点是 SelfLift 自己的两阶段转换：低清阶段的干净端点 `z0_low` 不再只做插值，
而是经过 Causal 流式 2× 后，作为高清阶段继续采样的起点。音频仍由 SelfLift 原有的
H3 音视频路径单独处理；Causal 只接收 24 通道视频 latent。

## 3. 实现说明（维护与二次开发）

- 依赖代码 (`h3_causal/`) 派生自 WillWu111/H3-Causal-Upsampler，保留其 MIT 许可；完整
  许可见 `LICENSE-H3-Causal-Upsampler.txt`，权重 Apache-2.0 文本见
  `LICENSE-H3-Causal-Weights-Apache-2.0.txt`。
- `h3_upscaler._load_model` 按权重键识别 Causal
  （`resizer.conv_in.weight` + `temporal_blocks.0.dwconv.weight`），因此改名或移动目录
  仍能加载。旧的 LBH 检测/加载逻辑不适用于它，也不会把 Causal 误传给 `LatentResizer3D`。
- **输入约定不同，切勿“统一”归一化：** LBH 官方节点在模型前后应用一次
  `(x - LATENTS_MEAN) / LATENTS_STD`；Causal 官方节点直接消费 ComfyUI sampler 输出的
  normalized H3 latent。SelfLift 的 `latent_format.process_out` 对 H3 是恒等映射，
  `z0_low` 已经在后一个空间。因此本实现直接把 `z0_low` 送入 Causal，并在默认设置下直接返回其
  FP32 输出；额外再套 LBH 的 mean/std 会扭曲输入分布，造成发灰发亮、色块与细节损坏。
- 模型参数保持 FP32；在 CUDA/NPU 上且 ComfyUI 认为适合 BF16 时，推理用
  `torch.autocast(..., bfloat16)`，与 Causal 官方 ComfyUI 节点一致。输出写到 ComfyUI 的
  intermediate device，避免在 GPU 上累积整段输出。
- 每次调用从 `StreamState = None` 开始；时间缓存不会跨采样/跨镜头复用。`chunk_size=1/5`
  用于调节吞吐和显存。每个时间卷积位置缓存前四帧的特征。
- Causal 通过 ComfyUI 的 `CoreModelPatcher` 缓存，并用 chunk-aware 的预估显存参与
  `load_models_gpu` 调度。它与 LBH 的缓存分开，但受同一模型管理路径管理。

## 4. 验证范围与已知限制

仓库测试：`python tests/test_causal_upscaler.py`（需要 ComfyUI 的 Python）。
新增的 7 项测试覆盖：

- Causal 权重键识别，含改名文件；
- 与官方语义一致的 raw-normalized 参考前向对比（`chunk_size=5/1`）；
- 每次调用状态重置；
- 非 2× 尺寸和错误通道数拒绝；
- `learned_latent_lift` 自动路由到 Causal；
- 原 LBH 默认值保持、节点注册不变；
- 标准权重目录存在真实 `model.safetensors` 时，严格加载并核验 182,140,312 参数。

以下验证记录针对加入细节控件前的版本。该版本通过了 94 项 CPU 回归测试和两套前端测试。开发机还曾用真实权重在 CPU 与
RTX 5090 D 上做过 BF16 autocast 冒烟前向，并确认最终外部输出形状为 2×、数值有限。

**尚未把完整 H3 采样链路作为仓库自动测试**，因为它依赖很大的 H3 主模型与特定硬件。
Causal 本身是 2026-12-21 才发布的新模型；其画质、去噪强度、步数和分块大小的最佳组合
仍应以你自己的素材做固定 seed A/B。尤其是：

- 它只做空间 2×，不是任意倍率；
- 使用当前 vendored 的 H3-Causal-Upsampler 权重格式；未来新架构需要相应更新代码；
- SelfLift 与官方独立节点的精修日程不同；Causal 的输出在 SelfLift 里会按原流程重加噪
  并继续高清阶段，不能把官方独立节点的观感直接等同于这里的最终画质；
- 如遇显存不足，先把 `causal_chunk_size` 从 `5` 降到 `1`，并优先缩短镜头再考虑更高分辨率。

## 5. 回退

在 `upscaler_model` 选回现有的
`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`（或 `none` + 合适的 `rho`）
即可；不需要改工作流结构。移除 Causal 时，删除
`models/latent_upscale_models/H3-Causal-Upsampler/` 即可，插件本身可保持安装。
