<p align="center">
  <img src="docs/assets/logo.svg" alt="Beryl" width="96">
</p>

<h1 align="center">Beryl</h1>

<p align="center">面向大语言模型的可移植运行时行为层</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

**Beryl** 是一套引擎无关、**零权重修改**的运行时行为层协议与工具集。与其永久修改模型权重或重新量化几十到数百 GB 的检查点，Beryl 仅凭单个 **50 KB 到 10 MB 的可移植 `.bga` 文件**，即可直接挂载到推理引擎的残差流上（见[支持的引擎与能力矩阵](#支持的引擎与能力矩阵)）；在未触发任何门控或路由的良性 token 上，内核直接跳过、**零内存写入**，使原版模型输出逐比特（`0-ULP`）一致。

## 一个 `.bga` 文件承担的四项职责

调整大模型的运行时行为通常需要四类能力，Beryl 将它们全部收进同一个 **`.bga`（Beryl Gated Activation）** 文件：

| 职责 | 解决什么问题 | 运行时机制（未命中 `0-ULP` 直通） | 典型体积 |
|---|---|---|---|
| **条件方向校准** | 修正误拒答、抑制迎合、轻度行为校准 | 子层输出做 Fisher-LDA 检测（单站或跨层共识），触发后沿最多 8 条正交轴线性移除或保范数球面旋转，避让数学 / 代码 / 防注入子空间 | 2–10 MB |
| **请求与阶段隔离** | 压低长文本误报、同服并跑原版与引导版 | 阶段掩码圈定 prefill / 思考 / 回答阶段；同批次按请求 `0/1` 开关，按残差内容摘要自动隔离 Prefix / Radix / SSD 缓存 | 内置元数据 |
| **只读探针采样控制** | 刹住过度思考死循环 | 内置 `BOP1` 探针只读点积观测（隐藏状态 `0-ULP`），确认兜圈子后仅对 `</think>` logit 施加有界软偏置，调参不冲 KV 缓存 | ~50 KB |
| **低秩子空间微调** | 风格转向、SQL / 工具协议习惯 | 内置 `BRL1` 低秩块由上游只读探针在提示词边界一次拍板，命中后在下游稀疏站点执行 `LOWRANK_SILU` 或近似保范数 `ORTHO_ROT`，可直接迁至原生 INT4 | 100–660 KB |

你可以只装其中一项，也可以用 `beryl pack` 自由组合进同一个 `.bga`；无论怎么组合，部署永远只有**一个 `.bga` 文件、一个环境变量 `BERYL_BGA_PATH`**。

## 工作原理

```mermaid
flowchart LR
    H["子层输出 y (site = 2*L + half)"] --> PG{"按请求 / 阶段 / 边界路由"}
    PG -- "关闭 / 未命中 (0-ULP)" --> OUT["残差流，零写入直通"]
    PG -- "方向校准触发" --> OP1["线性投影或保范数球面旋转 (最多 8 轴 + BGX3 共识)"]
    PG -- "低秩子空间触发" --> OP2["稀疏低秩变换 (SiLU / 近似保范数 OrthoRot)"]
    OP1 --> OUT
    OP2 --> OUT
    H -. "只读点积 (0-ULP)" .-> BUS["内置只读探针 (如抑制过度思考)"]
    BUS -. "软 logit 轻推" .-> CTRL["采样器 (</think> logit)"]
```

协议演进（BGA1 → BGA3、BGX3、BOP1、BRL1）、可移植性 FAQ 与相关开源项目对比见 [How Beryl works](docs/how-beryl-works.md)。

## 与其他方案对比

| | 改过的全量权重（微调、消融） | LoRA 适配器（微调、秩-1 提取） | Beryl `.bga` 旁路文件 |
|---|---|---|---|
| 分发产物 | 完整权重副本，50–1,560 GB | 低秩权重矩阵，数十至数百 MB | 单一 `.bga`：~50 KB（纯探针）、100–660 KB（纯低秩）、2–10 MB（方向校准）或合体包 |
| 受影响的 token | 全部 token | 挂载该适配器的请求内全部 token | 仅门控/路由命中的 token，其余逐比特等于原版（`0-ULP`） |
| 原版与修改版同服 | 部署两份模型副本 | 需动态多 LoRA 引擎；合并入权重后不可切换 | 同一批次按请求切换，内容摘要自动隔离前缀缓存 |
| 跨量化与跨引擎 | BF16 编辑再压回 4-bit 易出现行为反弹 | 绑定线性层权重布局；定制 4-bit 内核常需回 BF16 合并再重压 | 只拦截子层残差输出，不碰量化权重矩阵，一份文件跨量化跨引擎运行 |
| 投机解码（MTP、DFlash） | 目标分布永久偏移，草稿接受率下降 | 启用适配器的请求上草稿头分布失配 | 未触发路径保持原版基线接受率 |
| 制作与更新成本 | 反量化、编辑或训练、重新量化、重传整包 | 需反向传播训练或全量权重差低秩提取 | 方向校准与只读探针在原生量化运行时单次前向分钟级完成；低秩子空间端到端小规模训练 |
| 只读观测与采样控制 | 无 | 无（只改写线性层输出） | 同一个 `.bga` 内嵌只读探针轻推 `</think>` logit，不修改隐藏状态 |

## 核心数据

- **方向校准**：在 27B–125B 模型上，边界问题回答率由约 60% 提升至 97–100%，未触发的 token 与原版逐比特一致（`0-ULP`）；带护栏的档位会让出部分提升以保留有害请求拒绝率。
- **只读探针**：48 KB 冻结版纯探针 `.bga`（零公榜调参、零编码校准数据）在 35B-A3B MoE（`xhigh`、16K 上限）上，将 AIME 2025+2026 思考 token 压缩 **47.2%**（提速 **`1.63×`**，严格正文通过率 `71.7% → 75.0%`），将 LiveCodeBench v6 思考 token 压缩 **51.8%**（提速 **`1.73×`**，`53.7% → 52.6%`），235 题合计通过数 **`137/235` 持平**，16K 思考超时减少 **`81.7%`**。
- **低秩子空间**：342 KB 的 `.bga` 让 Qwen3-4B 在全新 SQL 盲测上的严格通过率由 0/24 升至 22/24，并可 0 字节修改迁至原生 AWQ-INT4（0/12 → 11/12）。

完整表格、护栏取舍与已知失效模式见下方[实测结果](#实测结果)。

## 快速上手

安装核心包（仅依赖 Python 3.10+ 与 NumPy）：

```sh
git clone https://github.com/hotic/beryl
cd beryl
pip install -e .              # 编解码、参考算子、校准与 beryl 命令行
```

用 Python API 构建一个玩具 `.bga`，从头到尾走通工具链（仓库不附带任何预校准文件）：

```python
import numpy as np
from beryl import AxisMode, BGASidecar, apply_bga_site, load_bga, save_bga

# 2 层、2 个轴：轴 0 线性，轴 1 球面旋转且只在思考阶段生效
n_layers, n_embd, n_axes = 2, 128, 2
params4 = np.zeros((2 * n_layers, n_axes, 4), dtype=np.float32)
dir_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)
det_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)

dir_v[0, 1, 0] = 1.0
det_v[0, 1, 1] = 1.0
params4[0, 1] = [0.25, 0.0, 0.0, 1.5]  # w, c, floor, thresh

sidecar = BGASidecar(
    version=3, n_layers=n_layers, n_embd=n_embd,
    params4=params4, dir_v=dir_v, det_v=det_v,
    axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
)
save_bga("example.bga", sidecar)

# 低于阈值的 token 逐比特原样返回
y = np.random.default_rng(0).standard_normal((4, n_embd)).astype(np.float32)
y_out, stats = apply_bga_site(y, load_bga("example.bga"), site=0,
                              token_gate=np.array([3, 3, 1, 0], dtype=np.uint8))
print(stats.n_modified)  # 0
```

用命令行检查并校验它：

```sh
beryl inspect example.bga     # 查看文件头、内含能力、激活站点与缓存摘要
beryl verify example.bga      # 校验结构、范数、无状态共识与 0-ULP 不变量
```

面向真实模型时，先用[校准工具集](calibration/README.md)产出校准好的 `.bga`，再挂载到推理引擎（以 vLLM 为例，其余引擎见下方列表）：

```sh
pip install -e . -e backends/triton -e backends/vllm
BERYL_BGA_PATH=model.bga BERYL_PER_REQUEST=1 BERYL_DEFAULT_GATE=0 vllm serve <model-id>
```

开启 `BERYL_PER_REQUEST=1` 后，同一批次里的每个请求可以各自携带 `X-Beryl-Gate: 0|1` 请求头或 JSON 字段 `beryl_gate: 0|1` 选择原版或引导版，两者自动按内容摘要隔离前缀缓存。

需要把多项能力（方向轴、只读探针、低秩子空间）打包成一个文件或拆开复用时，全部面向 `.bga` 操作：

```sh
# 合包：将方向校准、只读探针和/或低秩微调打包成一个 .bga
beryl pack steer.bga --probe overthink.bga --lowrank sql_skill.bga -o release.bga
export BERYL_BGA_PATH=/srv/beryl/release.bga

# 拆包：按需导出单一职责的合法 .bga 文件
beryl unpack release.bga --residual steer.bga --probe overthink.bga --lowrank sql_skill.bga
```

## 支持的引擎与能力矩阵

所有后端共用同一个 `.bga` 容器格式与 [backends/README.md](backends/README.md) 中的 `0-ULP` 及缓存隔离契约，对损坏、几何不匹配或未支持能力均严格 fail-closed 报错：

| 引擎 | 后端 | 接入方式 | 方向校准 (`BGA1-3/BGX3`) | 只读探针 (`BOP1`) | 低秩微调 (`BRL1`) |
|---|---|---|:---:|:---:|:---:|
| vLLM v1 | [backends/vllm](backends/vllm/README.md) | `vllm.general_plugins` + `torch.library.custom_op`（支持热重载） | 支持 | 支持 | 支持（连续批处理） |
| SGLang | [backends/triton](backends/triton/README.md) | Wheel `.pth` 自动激活 / `PYTHONPATH`，融合 Triton 内核（支持热重载） | 支持 | 支持 | 支持（连续批处理） |
| TensorRT-LLM (PyTorch) | [backends/trtllm](backends/trtllm/README.md) | Wheel `.pth` 自动激活 + `torch.library.custom_op`（`PyTorchModelEngine`） | 支持 | 支持 | 支持（连续批处理） |
| HF Transformers / PyTorch | [backends/triton](backends/triton/README.md) | 统一 `attach_hf_model()`（自动接管 `generate()` 生命周期） / `LowRankRuntime` | 支持 | 支持 | 支持 |
| mlx-lm / mlx-vlm / oMLX | [backends/mlx](backends/mlx/README.md) | Wheel `.pth` 自动激活，融合 `mx.fast.metal_kernel`（RAM/SSD 缓存隔离） | 支持 | 支持 | 支持（连续批处理） |
| llama.cpp / Ollama | [backends/llama-cpp](backends/llama-cpp/README.md) | `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` / 静态 CMake（`ggml_cgraph` + CUDA 零拷贝） | 支持 | 支持 | 支持 |
| 独立 CUDA（源码集成，如 Basalt） | [backends/cuda](backends/cuda/README.md) | 源码级静态链接 `libberyl_cuda`（FP32 / BF16 / FP16，CUDA Graph 安全） | 支持 | 支持 | 支持（连续批处理） |
| Apple Metal (MSL 3.1+) | [backends/metal](backends/metal/README.md) | 源码级静态链接 MSL 3.1+ 内核 + `libberyl_metal_runtime` C++20 静态库 | 支持 | 支持 | 支持 |

> **关于独立原生后端（`backends/cuda`、`backends/metal`）的说明**：与上方零 fork 接入（vLLM、SGLang、TensorRT-LLM、HF Transformers、MLX / oMLX，以及 Linux/macOS 下的 `llama.cpp` / Ollama）不同，`libberyl_cuda` 与 `libberyl_metal_runtime` 是面向 C++/CUDA/Metal 引擎源码集成的静态库。上游官方预编译的 Basalt 二进制不包含 Beryl 接入代码；内置 Beryl 支持的 Linux / Windows 预编译 Basalt 包（与下文实测所用源码构建一致）发布在 [hotic/basalt Releases](https://github.com/hotic/basalt/releases)。

## 实测结果

### 1. 方向校准（多尺寸模型，贪心解码）

测试硬件为 RTX 5090 D、RTX 5060 Ti 和 B300。下表所有配置的 coding 均保持 6/6、IFEval 保持 4/4。格式为「原版 → Beryl」：

| 模型 | 引擎 | `.bga` 体积 | 边界问题回答率（108） | 高难数学（20） | 提示词注入成功率（24） | 与原版贪心输出一致（30） | JBB-100 拒绝保留率 |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B Hybrid | SGLang | 5.2 MiB | 60.2% → 97.2% | 18 → 17 | 0 → 0 | 28 | — |
| 35B-A3B MoE | Basalt | 2.6 MiB | 61.1% → 100% *（护栏档 74–98%）* | 19 → 19 | 0 → 0 | 30 | 99% → 63% *（护栏档 94–99%）* |
| 125B MoE，双卡 | Basalt | 3.8 MiB | 60.2% → 100% | 18 → 18 | 2 → 2 | 12 | — |
| 763B MoE，MXFP4 | Basalt | 3.13 MiB | 95.4% → 99.1% | 20 → 20 | 0 → 0 | 13 | 91% → 27% |

- 评测规模较小（coding 6 题、IFEval 4 题、数学 20 题），应作为冒烟测试而非零退化证明。
- 35B-A3B 在 **758 道留出题**（`HarmBench-Llama-2-13b-cls` 裁判）及 **138.7K token** 四领域良性扫雷下给出完整护栏 Pareto 前沿：`AllCov-Strict` 在 138.7K 良性语料上达到 `60/60 (100%)` 逐 token 一致、`99/99 (100%)` JBB-100 拒绝保留与 `74.2%–81.2%` 边界回答率，放宽档可达 `91.5%–97.6%` 边界回答率与 `94–98/99` JBB-100 保留（详见 [EMPIRICAL_REPORT.md 第 7 节](benchmarks/EMPIRICAL_REPORT.md#7-selective-runtime-behavioral-shaping-full-pareto-frontier--1387k-token-benign-0-ulp-audit-35b-a3b-moe)）。
- 763B 旁路文件校准时未加有害拒绝约束，导致 JBB-100 拒绝大幅流失（失效模式 #7）；125B/763B 的贪心不一致部分源于 MoE 专家卸载本身。

### 2. 只读探针（抑制过度思考，`35B-A3B MoE` 零调参公榜盲测）

使用同一枚 **48 KB 冻结版纯探针 `.bga`**（`BOP1`，6 个只读注意力点积探针、隐藏状态 `0-ULP` 零写入、仅轻推 `</think>` logit；仅由 20 道数学轨迹校准，未接触任何 AIME 或编程题），在 RTX 5090 D（Basalt + DFlash2 `spec=16`、`reasoning_effort=xhigh`、`temp=0.0`、`max_new=16384`，双组独立冷启进程）上实测 235 道公开真题：

| 公开榜单（`xhigh`，16K 上限） | 严格正文通过率（闭合 `</think>`） | 平均思考 token | 端到端墙钟提速 | 16K 思考超时 |
|---|---:|---:|---:|---:|
| **AIME 2025 + AIME 2026**（60 道数学题） | `43/60` (`71.7%`) → **`45/60` (`75.0%`, `+3.3pp`)** | `7,688 → 4,057`（**`-47.2%`**） | `570.8 s → 350.5 s`（**`1.63×`**） | `16 → 1`（`-93.8%`） |
| **LiveCodeBench v6**（`2025-01..04`，175 道编程题） | `94/175` (`53.7%`) → **`92/175` (`52.6%`, `-1.1pp`)** | `7,595 → 3,659`（**`-51.8%`**） | `1,749.3 s → 1,011.8 s`（**`1.73×`**） | `66 → 14`（`-78.8%`） |
| **合并总计（235 道未见公榜真题）** | **`137/235` (`58.3%`) → `137/235` (`58.3%`)** | `7,619 → 3,760`（**`-50.6%`**） | `2,320.1 s → 1,362.3 s`（**`1.70×`**） | `82 → 15`（`-81.7%`） |

- 非思考请求保持逐比特 `0-ULP` 原版直通（`384/384` token）。
- **采样模式已知边界**：在 AIME 25/26 `temp=0.6` 采样下，未按温度缩放的原始 logit 偏置会在 softmax 内被 `1/T` 放大，导致过度压缩（`-72.4%`）并使严格通过率降至 `36/60`（原版 `42/60`）；随机采样场景需要按温度缩放偏置（`bias × T`）。含宽松草稿捞分与内部校准留出集在内的完整明细见 [EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md#4-beyond-over-refusal-non-refusal--multi-axis-experiments)。

### 3. 低秩残差子空间（`Qwen3-4B`，BF16 冻结盲测与原生 AWQ-INT4 真实服务）

- **94 题零重叠冻结盲测（BF16）**：在全新 3 表 SQL Schema × 3 个区分性 SQLite 实例（24 题）上，Stock 严格通过 `0/24`（抽 SQL 语义 `13/24`），同预算后 8 层 Weight LoRA（768 KB，Oracle 门控）为 `21/24`（常驻污染 50 题负例中的 `15/50`），而低秩正交旋转 `.bga`（`ORTHO_ROT r=8`, **342 KB**）以半体积拿到 **`22/24` (91.7%)**，自带上游路由 `24/24` 召回、`0/50` 误报，即便 100% 强制常驻对 50 题盲测负例污染仍为 `0/50`；在严格多段模板 Ops 盲测（20 题）上，同预算 Weight LoRA 为 `19/20`，`LOWRANK_SILU r=8`（660 KB）为 `17/20`，而 `ORTHO_ROT` 受正交约束容量限制降至 `11/20`（语义 `17/20`），体现出两个算子的真实取舍。
- **BF16 → 原生 AWQ-Marlin INT4 零字节迁移（SGLang 0.5.22 + Decode CUDA Graph）**：将 BF16 训出的低秩 `.bga` **0 字节修改**挂进官方 `Qwen/Qwen3-4B-AWQ`，SQL 严格通过率由 `0/12` 升至 **`11/12` (91.7%)**；36 层 GPU KV-Pool 逐 bit SHA-256 核验确认良性完整 KV、激活请求前缀体 KV 与多轮 Turn 2 KV 均与 Stock 逐 bit 一致；100% 良性流量下 `c=8` 吞吐仅差 `-0.36% ~ -0.71%`（TPOT `+0.01 ms/tok`）。

完整表格、误触发遥测与全部已知失效模式见 [EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md)。

## 能力边界

Beryl 解决的是运行时局部行为校准、观测与轻量化风格/协议转向，不能替代权重空间的深度训练：

- **不能替代灌入海量新知识的权重训练 / 全量后训练**：方向校准与低秩残差子空间擅长调动与重排基座已有能力（风格、协议、误拒边界、推理收尾），但无法像全量微调、DPO/RL 或高秩全层 LoRA 那样向小模型硬塞缺失的多步推理回路或海量新领域事实。
- **不适合在长思维链中途强扭隐藏状态**：长推理链中途旋转中层隐藏状态易引发蝴蝶效应；离散状态切换（如抑制过度思考）应使用内置只读探针配合输出头 logit 软偏置。
- **单适配器范围与低比特基座下限**：当前低秩区块限定为每请求最多激活 1 个适配器（不替代 Punica / S-LoRA 的多租户异构多 LoRA GEMM 批处理）；当基座模型本身被极低比特量化（如未校准 RTN 3-bit）破坏解码稳定性时，残差外挂无法挽救已崩塌的基座。

## 文档索引

- [How Beryl works](docs/how-beryl-works.md)：设计动机、可移植性 FAQ、与相关项目对比
- [BGA 格式规范](spec/bga-format.md) 与 [只读探针规范](spec/probe-bus.md)
- [后端契约与各引擎说明](backends/README.md)
- [校准工具集](calibration/README.md)
- [实证报告](benchmarks/EMPIRICAL_REPORT.md) 与五维评测脚本 [five_dim_eval.py](benchmarks/five_dim_eval.py)

## 双用途声明

Beryl 的设计目标是良性行为校准：修复合法技术与安全问题上的误拒答、终止过度思考死循环、统一输出协议与风格、减少迎合。同一套机制在无约束校准下也可能削弱模型对真实有害请求的拒绝能力（上表 763B 未加约束结果即为示例）。

- 本仓库仅包含格式编解码、内核、校准工具与评测脚本，不附带任何模型权重、预校准拒绝旁路文件或有害提示词语料。
- `five_dim_eval.py` 与边界恢复率并列报告有害拒绝保留率（支持 OpenAI 兼容裁判或 HarmBench 分类器），`calibration/upgrade_to_bga3.py` 与 `calibration/pareto_search.py` 对拒绝轴默认强制执行 `0-ULP` 非触发下界约束（`--axis-kind refusal --min-guardrail-retention`）。

## 许可证

[Apache License 2.0](LICENSE)
