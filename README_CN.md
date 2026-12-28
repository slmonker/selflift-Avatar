# selflift-Avatar

**开发版：`main`（H3-Causal-Upsampler 内置支持 + 全局上下文省显存 + 长视频 latent upscaler 修复）** · **已打包版本：`v0.1.4-experimental`** · [English README](README.md) · [更新记录](CHANGELOG.md) · [v0.1.4 发布页](https://github.com/slmonker/selflift-Avatar/releases/tag/v0.1.4-experimental)

这是一个面向 ComfyUI / MiniMax H3 的 SelfLift 独立实验分支，重点处理 H3 音视频 latent 遮罩、采样过程中的原始音频保留，以及高分辨率空间分块 / 全局上下文省显存。它使用独立的节点 ID，可以和原版 SelfLift 共存。

> **实验版本，非官方项目。** 加入细节控件前的版本已通过 101 项 CPU 测试（94 项原有回归 + 7 项 Causal）和两套模拟前端测试。此前版本已在维护者的 H3 工作流中试用；新控件仍需更多真实模型与前端测试。尚未进行系统性的口型准确率、速度和所有模型/插件组合测试。不同角色、音频、提示词、采样器、latent upscaler 和 seed 可能产生不同结果。

## 主分支新增：内置 H3-Causal-Upsampler 支持（2026-12-28）

`SelfLiftAvatarH3Sampler` 和 `SelfLiftAvatarH3SpatialAnchoredSampler` 现在可以直接把
[WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler)
作为 SelfLift 内部的 learned latent lifter：

- 它是在原有节点内部按需选择的 upscaler，**没有新增重复采样器节点，也不改变节点 ID**。
- 新增可选控件 `causal_chunk_size`：`5` 为吞吐优先，`1` 为更低峰值显存；LBH 会忽略它。
- Causal 只支持精确 **2× 空间 lift**；请使用 `lowres_scale=0.5`，尺寸不匹配会明确报错。
- Causal 权重放在 `ComfyUI/models/latent_upscale_models/H3-Causal-Upsampler/`。
  权重不随仓库分发，需从 Hugging Face 另下，下载与校验方法见
  [内置 Causal Upsampler 说明](docs/H3_CAUSAL_UPSAMPLER_CN.md)。
- **兼容性：**已有 LBH 3D 权重时，默认 `upscaler_model` 仍是 LBH 3D；Causal 是显式选择项。
- **重要：**Causal 官方节点直接消费 H3 sampler 的 normalized latent；它和 LBH 的额外
  `LATENTS_MEAN/STD` 变换不同。集成代码已分别处理，不要给 Causal 再套 LBH 归一化。
- 新增细节控件的画质效果尚未验证，建议先用短片对比。

### Causal 细节控制

更新 `main` 后重启 ComfyUI 并刷新页面。选择 Causal 权重即可调节以下参数。LBH 和 `none` 忽略这两项。

| 参数 | 范围 | 默认值 | 用法 |
| --- | --- | --- | --- |
| `causal_strength` | 0–1 | 1.00 | 调低可减弱 Causal 对双线性放大结果的改动。设为 0 时仅用双线性放大。 |
| `causal_high_freq_suppression` | 0–1 | 0.00 | 调高可逐帧平滑 Causal 新增的细密纹理。0 关闭平滑。 |

先保留默认值作对照。若细纹太重，试 `1.00 / 0.30`，再试 `0.85 / 0.30`（强度 / 高频抑制）。
过强的平滑会损失发丝、文字和金属表面细节，也无法保证去掉斜纹或漂浮颗粒。
[调参方法与局限性](docs/H3_CAUSAL_UPSAMPLER_CN.md#causal-detail)

### 模型链接与原作者致谢

- **模型权重：**H3-Causal-Upsampler，作者 **Yunfeng Wu** — [Hugging Face：yunfengWu/H3_Causal_Upsampler](https://huggingface.co/yunfengWu/H3_Causal_Upsampler)
- **原作者代码：**GitHub [WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler)
- **架构与基础模型来源：**[LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 及原作者维护的 [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)

**真诚感谢 WillWu111（Yunfeng Wu）开源 H3-Causal-Upsampler 的模型、代码与对比结果，感谢 LBH-123-AI 开源被其作为基础模型的 3D Latent Upscaler！** 本项目的内置支持只是把上游成果适配到 SelfLift 的两阶段采样路径；模型架构与权重的功劳属于原作者。上游同时致谢了 Ttl 的 ComfyUi_NNLatentUpscale 和 LTX 2.3 Spatial Upscaler，我们在此一并致谢并保留上游许可与署名。

### 本次更新演示

[![H3-Causal-Upsampler × SelfLift-Avatar 更新演示](docs/assets/demo-causal-upsampler-poster.jpg)](docs/assets/demo-causal-upsampler.mp4)

▶ **[播放 / 下载完整演示视频（MP4，约 45 秒，含原声）](docs/assets/demo-causal-upsampler.mp4)**

视频展示的是本次更新后的实际效果对比。它可以正常下载和播放；仓库内的 MP4 为原视频文件。

## 主分支修复：长视频 latent upscaler 首帧伪影（2026-10-25）

修复 [#5](https://github.com/slmonker/selflift-Avatar/issues/5)：使用学习型 H3 latent upscaler 时，长视频首帧可能生成原本不存在的内容，部分 seed 会在地面上出现明显、锁定 16 px 网格的金色符号状条块。

- **触发条件：**仅发生在学习型 latent upscaler 的时间分块路径，即视频 latent 超过 32 帧时。5 秒以内短片以及 `upscaler_model=none` 不经过该路径。伪影在同一 seed 下具有确定性，但只有部分画面会明显显现。
- **原因：**时间 halo 使用 `replicate` padding；在 5 帧 overlap 下，H3 因果 VAE 的首个 latent 帧被扩展成连续 6 帧静止画面。Upscaler 的时间卷积和整窗 GroupNorm 对这种边界分布产生反应，并可能在后续高清阶段放大成可见内容。
- **修复方式：**时间 halo 改用 `reflect` padding。对于极少数自定义 upscaler 模型，如果时间 overlap 不小于 latent 长度、无法使用 reflect，则保留原来的 `replicate` 回退，避免新增报错。
- **兼容范围：**`T <= 32` 的短片仍走原来的无 padding 路径。长视频只可能改变最前和最后的时间窗口；这些窗口之外的中间帧逐元素保持不变。音频、遮罩、分块、采样、节点接口和前端行为均未修改。
- **更新方法：**更新到当前 `main` 分支并重启 ComfyUI 后端，无需修改工作流或参数。
- **验证范围：**94 项 CPU 测试及两套前端测试通过。新增 5 项回归测试，覆盖 reflect padding、短片无 padding 路径、overlap 过大回退、长视频边界行为和中间帧不变。使用真实 `minimax_h3_latent_upscaler_3d_conv_v1_bf16` 做 A/B：合成输入的首帧残差最大值从 `replicate` 的 13.46 降至 `reflect` 的 1.01，不分块参考值为 0.92。报告者提供的同 seed 前后对比图也显示符号状条块消失。

本修复已在 `main` 提供，并包含当前开发版。已打包的 `v0.1.4-experimental` 压缩包保持不变，**不包含此修复**。

## 主分支修复：高分辨率分块遇到失效模型引用时报错（2026-10-09）

修复 `SelfLiftAvatarH3Sampler` 在准备高分辨率空间分块时出现的 `AttributeError: 'NoneType' object has no attribute 'model'`。

- **触发条件：**开启 `highres_tiling` 后，显存估算器遍历 ComfyUI 的已加载模型列表，遇到失效的模型引用。自动与手动分块均使用该估算器。此次报错前出现了中断上一轮、重新运行和垃圾回收，但不是每次中断都会触发，日志也无法确定具体哪个对象失效。
- **修复方式：**统计可回收显存时，跳过空条目和包装对象中已失效的模型引用。正常模型的统计、去重、设备筛选，以及采样、遮罩、分块选择逻辑保持不变。这是失效引用导致的崩溃，不代表模型文件损坏，也不是显存不足报错。
- **更新方法：**更新到当前 `main` 分支后，重启 ComfyUI 后端；只刷新网页不会重新加载 Python 代码。本修复无需调整参数。从已打包版本升级的用户，还需遵循下方已有的模型接口迁移说明。
- **验证范围：**57 项 CPU 测试通过，其中新增 4 项回归测试，覆盖空引用、已回收对象、混合有效条目、显存统计与边界；两套模拟前端测试通过。修复后的完整 GPU 生成尚未验证，也不保证避免其他报错或显存溢出。

本修复仅在 `main` 分支提供。现有 `v0.1.4-experimental` 发布压缩包保持不变，**不包含此修复**。

## 主分支更新：模型接口命名与布局优化（2026-10-05）

**双模型采样原本就通过 `model` 和 `model_hires` 支持，并非本次新增能力。** 本次将 MiniMax H3 和 Image 采样器的接口改为更明确的名称：`model` → `low_res_model`，`model_hires` → `high_res_model`。高分辨率接口仍为可选，不接时沿用低分辨率模型的原有逻辑不变。

本次还将两个接口相邻排列，修正高清采样调用以使用所选模型的加载设备，校验该模型的采样器兼容性，并补充回归测试。本次没有加入强制卸载模型的功能，也不保证不会显存溢出。

| 接口 | 是否必填 | 作用 |
| --- | --- | --- |
| `low_res_model` | 必填 | 前 `transition_step` 次低分辨率去噪使用的模型。 |
| `high_res_model` | 可选 | 分辨率提升后剩余采样使用的模型；不接时沿用 `low_res_model`。 |

两个接口相邻显示，`high_res_model` 位于 `low_res_model` 正下方，无需额外开关或第二个采样节点。

```text
模型 A ── low_res_model  → 低分辨率阶段
模型 B ── high_res_model → 高分辨率阶段（可选）
```

单模型工作流只接 `low_res_model` 即可。高分辨率分块和遮罩使用选定的高分辨率模型。模型加载、卸载仍由 ComfyUI 管理，不保证两个模型同时驻留显存。

### 升级与旧工作流迁移

**接口重命名导致的兼容性变更：**`model` 已改名为 `low_res_model`，`model_hires` 已改名为 `high_res_model`，旧输入名不再接受。升级前先备份工作流，更新后重启 ComfyUI 后端并强制刷新网页；如果旧接口仍残留，请重新添加采样节点，再按下列方式接线：

- 原 `model` 连线 → `low_res_model`。
- 原 `model_hires` 连线 → `high_res_model`（如有使用）。
- 重新连接其他输入并恢复采样参数，然后再运行。

独立的 H3 TST 模型补丁节点仍保留其原有 `model` 接口。接口排序不会自动迁移已删除的旧工作流输入。

### 兼容性与验证范围

两个阶段共享 VAE、正负条件、CFG、采样器和 sigma 日程。模型必须具有兼容的架构、latent 格式和采样参数化，适合同架构的不同权重或 LoRA 组合，不支持任意模型家族混用。模型切换跟随**分辨率提升边界**，不是独立设置的高噪 / 低噪阈值。

**94 项 CPU 测试**和两套 Node.js 前端测试通过，覆盖模型选择、单模型回退、阶段边界、遮罩与分块、接口排序及重排后的连线目标保持。这些是合成去噪器和模拟前端测试；双真实模型的输出质量、显存峰值及全部前端 / 子图组合仍待验证。

本次更新位于仓库 `main` 分支；已有的 `v0.1.4-experimental` 发布压缩包**不包含本次修改**，本次没有创建新的 Release 压缩包。

## 主分支更新：全局上下文省显存（2026-10-20）

> 全局上下文省显存实现基于 [Fish4AI](https://github.com/Fish4AI) 的 [comfyui-SelfLift-Fish](https://github.com/Fish4AI/comfyui-SelfLift-Fish)，特别感谢作者的公开工作。

这一版新增了 `spatial`、`global_stream`、`global`、`global_ram` 四种高分辨率省显存模式。旧工作流默认仍是 `spatial`，不会自动改变行为。

### 新增参数

| 参数 | 取值 | 意义 | 作用与建议 |
| --- | --- | --- | --- |
| `highres_tiling` | false / true | 高分辨率省显存总开关。 | 关闭时高分辨率阶段整帧处理；低分辨率阶段始终整帧处理。 |
| `highres_tiling_mode` | `spatial` / `global_stream` / `global` / `global_ram` | 省显存策略。 | `spatial`：空间裁切，最快、最省显存，但容易产生背景膨胀/位移/接缝；`global_stream`：保留完整 token/attention 上下文，按 head group、投影和 MLP 分批，推荐但需要 native SLA/sol-attn；`global`：完整上下文兼容路径，不需要 native sparse，但显存更高；`global_ram`：完整上下文 + 主机内存暂存，GPU 更省但最慢。 |
| `highres_token_chunk` | 128～16384，默认 4096 | 全局模式的 token 批次大小。 | 控制投影/MLP 每次处理多少 token。调小通常降低中间激活显存但增加开销；调大更快但更吃显存。它不是空间块，也不是 attention 窗口。 |
| `highres_weight_cache_gb` | 0～64，默认 4 | `global_stream` 的 DynamicVRAM 权重缓存预算。 | 调小给工作区留更多空间但可能增加权重换入换出；调大可能挤占工作区。`0` 表示保留自动策略，不是关闭缓存。 |
| `tiling_mode` | auto / manual | 仅 `spatial` 有效。 | 自动从 1～8 块中选择首个估计能放下的方案；手动按请求块数执行，不悄悄增加块数。 |
| `tiling_tiles` | 2 / 4 / 6 / 8，默认 2 | 仅 `spatial` + manual 有效。 | 请求的空间块数；尺寸很小时实际块数可能减少。 |
| `tiling_axis` | auto / width / height | 仅 `spatial` 有效。 | 自动沿 patch 网格长边；width 左右分条；height 上下分条。时间/音频不会被切开。 |

### 推荐配置

| 场景 | 建议 |
| --- | --- |
| 有 native SLA/sol-attn，且没有冲突的 attention override | `global_stream`、`highres_token_chunk=4096`、`highres_weight_cache_gb=4` |
| 没有 native sparse，或需要最大兼容性 | `global`；显存更高，但路径更直接 |
| 显存非常紧、主机内存很大 | `global_ram`；速度最慢 |
| 只追求速度和显存，能接受背景形变 | `spatial` |

### 遮罩、回退与状态

- `spatial` 仍要求 `video mask = 1` 全图、`audio mask = 0` 全音频。
- `global_stream` / `global` / `global_ram` 保留完整全序列 mask，支持局部/软遮罩，不需要按 tile 做坐标变换。
- 检测到 TST 或其他 attention override 时，`global_stream` / `global_ram` 会自动回退到“全序列 dense attention + 分块 MLP”，保留 override，但显存占用更高。
- 如果 override 只是 ComfyUI 的 `Model Attention Backend`（例如 comfy kitchen attention），全序列回退会移除这个后端选择，改用默认 PyTorch attention，避免长序列下后端不兼容导致异常噪点。TST / Motion Context 等真正改变 attention 语义的 override 不会被移除。
- 节点状态栏会显示实际模式、token chunk、回退原因和显存估算；这些数字是估算值，不是实测峰值。
- 此前分块功能更新时通过了 94 项 CPU 测试及两套模拟前端测试；真实 H3 模型的质量、速度和显存峰值仍需按工作流做 A/B。

## 历史升级：v0.1.4

**自动模式也会在节点状态栏第一行显示实际分块数量，不再只看到 `auto`。**

- 高清准备前：**实际分块数量：待估算**。低清阶段尚未确定自动方案。
- 方案确定后：显示 **实际 N 块**，包括自动模式选出的奇数；**1 块**明确标注为**整图、不拆分**。
- 完成后保留结果；修改分块选项或开始新运行时清除旧数量。
- 实时事件和完成/缓存的节点 UI 结果使用结构化方案数据，并兼容旧缓存文本。
- 为实时更新增加数字节点 ID 的查找回退；不代表已修复所有子图事件路由。
- 自动结果不会覆盖手动 **2 / 4 / 6 / 8** 下拉值。

**本次不改采样算法：**块数选择、空间重叠、音频遮罩限制、upscaler 时间窗口和显存估算保持不变。**47 项 CPU 测试**及扩展的模拟 DOM 前端回调测试通过。升级后请重启后端并强制刷新网页。测试不等于完整浏览器或真实大模型效果验证。

[下载 v0.1.4](https://github.com/slmonker/selflift-Avatar/releases/tag/v0.1.4-experimental) · [完整更新记录](CHANGELOG.md)

## 上一版升级：v0.1.3

**本次把空间分块改成了用户可选，并把实际方案直接显示在 H3 采样器节点上。**

| 项目 | v0.1.2 | v0.1.3 |
| --- | --- | --- |
| 块数 | 只能按显存估算自动规划 | 新增 **auto / manual**；手动下拉菜单为 **2 / 4 / 6 / 8**，默认 **2** |
| 方向 | 自动选择 patch 网格长边 | 可选 **auto / width / height**，自动和手动块数模式均可使用 |
| 方案显示 | 主要看控制台日志 | **节点内只读状态栏**显示实际块数、方向、范围、重叠和最大块尺寸 |
| 显存提示 | 控制台估算 | 节点显示预计可用/最低工作区和不足警告；**不是实测显存峰值** |
| 测试 | 34 项 CPU 测试 | **47 项 CPU 测试**，另有模拟 DOM 前端回调测试 |

**保持不变：**自动模式仍尝试 **1～8 块，包括奇数**；重叠自动处理，不改变 upscaler 的时间窗口。带遮罩分块仍要求 **视频全 1、音频全 0**。手动模式不会悄悄增加块数，没有 OOM 自动重试。本版没有宣称实测速度提升、固定显存节省比例或口型准确率提升。

**升级后操作：**重启后端并强制刷新网页；旧节点若没出现新控件，重新添加该采样器。之前本地实验工作流若保存了 1 或奇数手动块数，请重新选择 **2 / 4 / 6 / 8**。原公开 v0.1.2 工作流默认继续使用 auto。

[完整更新记录](CHANGELOG.md) · [v0.1.3 发布页与安装包](https://github.com/slmonker/selflift-Avatar/releases/tag/v0.1.3-experimental)

## v0.1.3：可选空间分块策略

H3 采样器新增可选参数，旧工作流保持原有默认行为。

| 控件 | 选项 | 作用 |
| --- | --- | --- |
| `highres_tiling` | false / true | 总开关，关闭时忽略下方分块设置。 |
| `tiling_mode` | auto / manual | 自动：从 1～8 块中选择首个估计能放下的方案；手动：按请求块数，不悄悄增加块数。 |
| `tiling_tiles` | 2 / 4 / 6 / 8，默认 2 | 仅手动有效。整图处理请关闭 highres_tiling；空间尺寸很小时，实际块数可能减少。 |
| `tiling_axis` | auto / width / height | 自动沿 patch 网格长边；width 左右分条；height 上下分条。自动和手动模式均有效。 |

节点新增只读状态栏：当前设置、上次实际方案、有效块数、空间范围、重叠区域、最大 latent 块，以及可用/最低工作区估算。高清准备阶段才产生实际方案；之前不会伪造自动块数。普通根图节点会收到运行中事件，完成或缓存执行时通过标准节点 UI 结果显示；子图中的实时事件显示尚未验证。修改选项会清除旧方案，提示重新运行。

显存数字不是实测峰值，手动模式不能保证不爆显存，也没有 OOM 自动重试。重叠范围仍然自动处理，这些参数不改变 latent upscaler 的时间窗口。视频全 1、音频全 0 的遮罩限制，以及 ControlNet/TST 限制不变。

安装后重启后端并强制刷新网页；若旧节点不显示新字段，可重新添加 H3 采样器节点。47 项 CPU 测试覆盖旧工作流默认值、手动方向和块数、实际块数显示、显存估算不足警告及节点 UI 返回。前端回调使用模拟 DOM 测试，不等于完整浏览器或真实大模型效果验证。

## 沿用 v0.1.2 的音频遮罩分块支持

- 当视频全量生成（`video mask` 全为 1）、输入音频全量保留（`audio mask` 全为 0）时，允许开启高分辨率分块。
- 根据可用工作区自动选择分块方向和数量，当前规划器可选择 1～8 块。
- 每个视频块都会收到完整音频 latent 和完整 H3 音频条件；音频不会按画面分块。
- 仍然拒绝视频局部保留、音频局部/软遮罩，以及尚未验证的其他遮罩组合。
- 新增分块拼接、完整音频保留、H3 音频遮罩传递、非法组合和无遮罩路径测试。

## 示例工作流

- [H3+selflift-avatar-fixed.json](example_workflows/H3+selflift-avatar-fixed.json)
- [示例工作流说明](example_workflows/README.md)

该工作流默认使用 `global_stream`、`highres_token_chunk=4096`、`highres_weight_cache_gb=4`。模型权重不包含在仓库中；运行前请替换 `LoadImage` 节点的本地参考图，并安装工作流中使用的自定义节点。

## Demo

[![H3 音频驱动 Demo 预览](docs/assets/demo-preview.gif)](https://github.com/slmonker/selflift-Avatar/releases/download/v0.1.2-experimental/selfliftAvatar_00011-audio.mp4)

**H3 音频驱动 Demo：** [下载 / 查看完整 13.67 秒 MP4](https://github.com/slmonker/selflift-Avatar/releases/download/v0.1.2-experimental/selfliftAvatar_00011-audio.mp4) · [打开 v0.1.2 发布页](https://github.com/slmonker/selflift-Avatar/releases/tag/v0.1.2-experimental)

上方是静音 GIF 片段，点击即可获取带声音的完整视频。该视频由维护者提供，作为公开 Release 附件发布。

[![SelfLift Avatar 工作流 Demo 预览](docs/assets/demo-selflift-avatar-preview.gif)](https://github.com/slmonker/selflift-Avatar/releases/download/v0.1.2-experimental/selflift-Avatar-demo-selflift-avatar.mp4)

**SelfLift Avatar 工作流 Demo：** [下载 / 查看完整 10.05 秒 MP4](https://github.com/slmonker/selflift-Avatar/releases/download/v0.1.2-experimental/selflift-Avatar-demo-selflift-avatar.mp4)

第二个预览同样是静音 GIF，点击即可获取带声音的完整视频。两个视频都只是维护者工作流的示例，不代表所有角色和音频都能达到相同的口型效果。仓库不包含模型权重。

## 安装

你需要已有可运行的 MiniMax H3 ComfyUI 环境，以及工作流本身需要的模型、VAE、LoRA 和可选 latent upscaler。本项目不新增依赖，也不包含模型权重。

### Git 安装

```bash
git clone https://github.com/slmonker/selflift-Avatar.git ComfyUI/custom_nodes/selflift-Avatar
```

更新已有 Git 安装：

```bash
cd ComfyUI/custom_nodes/selflift-Avatar
git pull --ff-only
```

更新后必须重启 ComfyUI 后端；仅刷新浏览器不会重新加载 Python 节点。

### ZIP 安装

从 [Releases 页面](https://github.com/slmonker/selflift-Avatar/releases) 下载最新 ZIP，将旧的 `selflift-Avatar` 文件夹备份到 `custom_nodes` 之外，用新版文件夹替换后重启 ComfyUI。不要在 `custom_nodes` 中同时放置两个本插件副本。

原版 `comfyui-SelfLift` 可以保留；本项目使用不同的节点 ID。

## 节点

| 节点 ID | 显示名称 |
| --- | --- |
| `SelfLiftAvatarH3Sampler` | selflift-Avatar Sampler (MiniMax H3) |
| `SelfLiftAvatarH3SpatialAnchoredSampler` | **测试节点：** selflift-Avatar Spatial Anchor (TEST) |
| `SelfLiftAvatarImageSampler` | selflift-Avatar Sampler (Image) |
| `SelfLiftAvatarH3TST` | selflift-Avatar H3 TST |

采样器使用标准的 `sampler` 和 `sigmas` 输入。请使用标准 Euler，并保持 `s_churn=0`。

`upscaler_model` 支持仓库原有的 LBH 3D 学习型 upscaler，以及
H3-Causal-Upsampler（见上）。三个 `causal_*` 参数只作用于 Causal，其余 upscaler 会忽略。
详见 [Causal Upsampler 使用、输入约定与验证范围](docs/H3_CAUSAL_UPSAMPLER_CN.md)。

## 测试节点：空间分块 + 全帧低清锚定

`SelfLiftAvatarH3Sampler` 的 `spatial` 模式现已默认启用全帧低清锚定、内容感知切线和接缝诊断；节点接口和已有参数保持不变。

`SelfLiftAvatarH3SpatialAnchoredSampler` 仍保留为独立测试/A-B 节点：它可以把 `spatial_anchor` 切到 `off`，用于对比旧的纯 spatial 行为。

它只走 `spatial` 路径，但会自动把低分辨率阶段的全帧结果追加为一份
不按 tile 裁切的 H3 视频参考，让每个高分辨率条带都看到同一份全局构图。
它还提供显式的 `tiling_overlap`（patch 单位）和 2 / 3 / 4 / 6 / 8 条带
选择；建议先用 2 或 3 条，只有在 OOM 时才增加条带数。

`lowres_global` 还会自动根据低清阶段的画面梯度调整切线，尽量避开人物和强结构线。采样时会在控制台记录每条接缝的 `relative_diff`，并在 TEST 节点的计划面板下方绘制一张示意接缝图：绿色表示相邻条带在重叠区较一致，黄色表示需要关注，红色表示差异较大。它是“内容一致性预警”，不是最终画质评分，仍需用相同 seed 的 A/B 视频确认。

推荐 A/B 时固定模型、提示词、音频、帧数、FPS、seed、sigmas、
`transition_step`、`lowres_scale` 和 `upscaler_model`，只切换采样器节点或
`spatial_anchor` / `tiling_tiles` / `tiling_overlap`。这是推理路径实验，
不训练底模，也不改变原有节点行为。

## 音频驱动 H3 工作流

典型的输入音频连接方式：

```text
输入音频 → 裁剪到目标片段 → H3 音频 VAE 编码
                                  ↓
SolidMask(value=0) → SetLatentNoiseMask
                                  ↓
H3 视频 latent ───────────────→ 合并 AV latent
                                  ↓
                       selflift-Avatar H3 采样器
```

- 音频遮罩为 `0` 表示保留输入音频，为 `1` 表示允许生成音频，0～1 表示软约束。
- 编码音频、视频帧范围和最终输出 FPS 必须对应同一段素材。
- 如果最终视频节点直接使用原始音频，听到正确的声音并不能证明 H3 在生成画面时真正用它驱动了嘴部；需要检查生成的视频帧。
- 本采样器不是独立的后期口型同步工具。

## 高分辨率分块

打开 `highres_tiling=true` 后，用 `tiling_mode=auto` 自动估算块数，或者用 `tiling_mode=manual` 从 **2 / 4 / 6 / 8** 下拉菜单手动选择。自动模式仍会尝试 1～8 块（包括奇数），可能选择 1 块，即不实际拆分。两种模式都可用 `tiling_axis` 指定方向。需要整图处理时，直接关闭 `highres_tiling`。

例如：`highres_tiling=true`、`tiling_mode=manual`、`tiling_tiles=4`、`tiling_axis=width` 表示请求左右分成 4 条。重叠区域仍自动处理。手动模式在估算显存不足时会警告，但不会偷偷增加块数，也不会在 OOM 后自动重试。

### 不把块数绑定到固定显卡容量

不存在可靠的“2 块需要 32GB、4 块需要 24GB”对应表。规划器综合当前空闲显存和预计可回收的权重显存，扣除预留量，再与模型估计的最低需求比较。分辨率、时长、批次、参考图、音频、权重卸载和重叠范围都会影响结果。节点显示的是**估算工作区，不是实测总显存峰值**。方案在高清准备阶段计算，不会每一步动态重算。本项目不承诺固定的显存节省比例或速度提升。

### 当前支持的带遮罩分块模式

目前经过验证的带遮罩模式被有意限制为：

```text
视频遮罩：全 1 → 生成完整视频
音频遮罩：全 0 → 保留完整输入音频
```

每个视频块都会获得完整音频 latent 和完整 H3 音频条件。分块只发生在视频空间方向，音频不会按画面空间切分。

### 开启分块时仍会拒绝

- 视频遮罩中存在 0 或软值；
- 音频局部遮罩或软遮罩；
- H3 分块路径与 ControlNet 组合。

仅支持静态遮罩：上游动态 `denoise_mask_function` 在两种模式下都会被忽略并输出警告，关闭分块不会恢复动态遮罩支持。上述空间遮罩和 ControlNet 组合请关闭 `highres_tiling`。直接删除校验并不能让它们正确运行，因为对应遮罩还需要按 tile 裁剪、变换并对齐。

在控制台中看到以下日志即可确认规划器：

```text
[selflift-Avatar plan] automatic high-resolution tiling enabled
[SelfLift tiling plan] mode=manual axis=W tiles=4 requested=4 ...
```

`axis=H` 或 `axis=W` 表示实际方向，`tiles=N` 表示有效块数，`requested` 表示手动请求值或 auto。空间尺寸过小时，实际块数可能减少。节点只读状态栏在高清准备阶段显示同一实际方案。

## 不使用分块时的遮罩支持

- 普通图像/视频 Tensor：BHW、BCHW、BCTHW；支持单通道或实际 latent 通道数。
- H3 `NestedTensor(video_mask, audio_mask)`：分别处理视频和音频遮罩。
- 与音视频 latent 展平尺寸严格匹配的 packed mask。
- 音频 T、BT、BST、BCST 布局；维度为 1 时可广播。
- 视频空间遮罩会缩放到 latent 网格；不会猜测音频时间含义，也不会自动重采样音频时间轴。
- 附加到音频上的恒定图像尺寸 `SolidMask`，例如 `[1,1,928,1664]`，会被识别为恒定音频约束，并广播到音频 latent。

遮罩语义：**0=保留，1=生成，0～1=软约束**。要产生有意义的保留效果，输入 latent 中必须确实包含要保留的内容。

## H3 原生音频条件

采样器会在采样前把打包后的遮罩传入 ComfyUI 原生 H3 条件路径，使用 H3 的 `audio_denoise_mask` 和输入侧 `scale_latent_inpaint`，而不只是模型预测后再恢复音频。高清阶段的带噪恢复状态和干净音频 anchor 分开处理，避免把残余采样噪声当成原始音频。

这修复的是遮罩和条件的传递问题，并不保证口型绝对准确。外部 H3 latent upscaler 包含时间卷积，而且不会直接接收目标音频；低分辨率前缀和高清修正步数也可能影响嘴部细节。

做对比时，请固定模型、音频片段、提示词、帧数、FPS 和 seed。一次只改变一个因素，对比原生基准、当前 SelfLift 路径、不同 `transition_step`，以及 `upscaler_model=none` 的 pixel-anchor 路径。

## 测试

使用 ComfyUI 对应的 Python 运行：

```bash
python tests/test_avatar.py
python tests/test_causal_upscaler.py
```

可选前端回调测试（需要 Node.js，无需安装 npm 包）：

```bash
node tests/test_tiling_ui.mjs
node tests/test_model_input_order.mjs
```

当前共有 101 项 CPU 测试：94 项覆盖音视频打包、H3 音频尺度、全量/局部遮罩、恒定音频 SolidMask 转换、原生音频条件、两阶段采样、自动分块规划、分块拼接、每个分块获得完整音频、非法遮罩组合和无遮罩分块路径；7 项覆盖 Causal 加载/路由/流式语义和兼容默认值（真实 Causal 权重不在标准目录时该项自动跳过）。测试不会加载大型 H3 主模型，也不衡量最终视频的口型或画质。

## 致谢

感谢 [Fish4AI](https://github.com/Fish4AI) 的 [comfyui-SelfLift-Fish](https://github.com/Fish4AI/comfyui-SelfLift-Fish)。本项目的全局上下文省显存实现，包括 `h3_global_tiling.py`、`h3_stream_attention.py`、`h3_ram_attention.py`、`h3_output_chunking.py`、`h3_prepared_weights.py`，基于 Fish4AI 的公开工作移植并适配到 selflift-Avatar 的音频/视频 mask 路径。也感谢 facok 的原版 comfyui-SelfLift 和 SelfLift 论文作者。

空间分块的全帧低清锚定、内容感知切线和接缝诊断方向受到 [hashu786/ComfyUI-Tessera](https://github.com/hashu786/ComfyUI-Tessera) 的启发，尤其是“每个 tile 都锚定同一份全局真相”和“把 tile/接缝诊断作为一等工程信号”的思路。本项目没有复制 Tessera 代码；实现已适配 SelfLift Avatar 的逐步条带融合和 H3 音视频路径。

内置 Causal 支持中的 `h3_causal/` 派生自 [WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler)（MIT），模型与权重由原作者 **Yunfeng Wu** 发布在 [yunfengWu/H3_Causal_Upsampler](https://huggingface.co/yunfengWu/H3_Causal_Upsampler)（模型卡声明 Apache-2.0）。许可文本随仓库保存在项目根目录，不属于 SelfLift 自有代码。再次感谢 H3-Causal-Upsampler 的作者，以及它所基于的 [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 原作者。

## 来源与许可

本项目基于 [facok/comfyui-SelfLift](https://github.com/facok/comfyui-SelfLift) 的本地快照修改。上游说明保存在 [`docs/upstream/`](docs/upstream/)，来源哈希记录在 [`PROVENANCE.json`](PROVENANCE.json)。

准备本项目时，上游仓库没有声明许可证。本项目没有代上游作者添加许可证，也不代表获得重新分发上游代码或模型权重的授权。论文、第三方代码和模型权重仍由各自作者负责。

## 回退

[v0.1.2-experimental](https://github.com/slmonker/selflift-Avatar/releases/tag/v0.1.2-experimental) 仍可用于对比。也可以在工作流中重新连接原版 SelfLift 节点。卸载时先停止 ComfyUI，再将本文件夹移出 `custom_nodes`。
