<p align="center">
  <img src="docs/assets/logo.svg" alt="Beryl" width="96">
</p>

<h1 align="center">Beryl</h1>

<p align="center">
  <b>面向大语言模型的可移植运行时行为层</b><br>
  0-ULP 条件激活引导与残差流探针，跨 vLLM / SGLang / llama.cpp / MLX
</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

**Beryl** 是一套引擎无关的 **0-ULP 条件运行时激活引导（conditional runtime activation steering）**协议与参考工具集（**BGA — Beryl Gated Activation**，v1–v3 版本），并内置只读残差流探针（`BOP1`）。

与其永久修改模型权重或重新量化数百 GB 的检查点，Beryl 将一个 **2–10 MB 的可移植二进制旁路文件（sidecar）**直接挂载到高吞吐推理引擎内部（**vLLM v1**、**SGLang**、**llama.cpp / Ollama**、**mlx-lm / oMLX**、**Basalt CUDA** 与 **Apple Metal 4**）。在未触发任何检测器的良性 token 上，内核会以**零内存写入**短路跳过，使原版模型的输出逐比特（`0-ULP`）完全一致。

> **初次接触 Beryl？** 请阅读 [`docs/how-beryl-works.md`](docs/how-beryl-works.md) 中的工程深度解析与可移植性 FAQ（*单模型单旁路文件、跨 GPU 与跨引擎通用、量化边界、BGA3 球面 / EMA 直觉以及五维评测*），并在 [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md) 中查看多架构实机硬件测试与失效模式审计。

---

## 为什么选择引擎无关的门控旁路？

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/paradigm-comparison-zh-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/paradigm-comparison-zh-light.svg">
    <img src="docs/assets/paradigm-comparison-zh-light.svg" alt="推理时行为校准 — 四种系统架构范式对比：静态权重改写、魔改主流引擎、单引擎内置引导与 Beryl 通用门控旁路协议" width="100%">
  </picture>
</p>

静态权重编辑（面向局部行为修正的微调、正交化权重手术或 abliteration）会永久改变 LLM 的基础矩阵——代码生成、数学推理、并行工具调用与长上下文推理中的每一个 token 都要为此付出代价。而通过 fork 主流引擎或在单一垂直引擎中内置无条件引导向量，又会将产物锁死在特定运行时，并在良性请求上引入常驻偏移。Beryl 将行为校准解耦为**跨引擎的 2–10 MB 门控二进制协议**，以零 fork 方式接入原版主流推理引擎：

| 特性 | 静态权重编辑 / Abliteration | 无条件运行时引导（`control-vector`、静态 `direct` / `erase`） | **Beryl（BGA v2 / v3 门控旁路）** |
|---|---|---|---|
| **基础权重改动** | 永久改写权重矩阵 | 无 | **无（100% 原版权重）** |
| **良性请求 KL 漂移** | 每个 token 均有非零漂移 | 只要开启即有非零漂移 | **门控未触发时 0-ULP 逐比特直通** |
| **投机解码（MTP / DFlash）** | 草稿头分布发生漂移 | 草稿接受率下降 | **良性路径下保持原版基线水平** |
| **模型升级成本** | 反量化、编辑、重新量化并重新上传 **50–1,560 GB** | 重新提取引导向量 | **数分钟内重新校准一个 2–10 MB 的 `.bga` 文件** |
| **受保护子空间与提示词注入防御** | 单层权重投影，仍会扰动每一个良性 token | 无条件扰动全部 token | **三重防御：`BGX3` 跨层门控 + SVD 零空间正交化（`<10⁻⁸` 余弦）+ 难负样本隔离** |
| **4-bit 量化反弹** | 在 BF16 下编辑再重新量化为 NVFP4 / FP8 时，往往会恢复不需要的行为 | 不适用 | **直接在原生量化运行时内完成校准** |
| **多租户服务部署** | 需要维护两套独立的模型副本 | 全局静态生效或单请求静态生效 | **同批次按请求 0 / 1 门控（Header 或 Body 均可、冲突返回 400）+ 内容摘要前缀缓存隔离** |
| **部署与自动化操作面** | 分发并挂载数百 GB 权重 | 绑定特定引擎参数与多文件配置 | **单文件容器（`.bga`）+ 单环境变量（`BERYL_BGA_PATH` 魔数自识别）+ `beryl pack/inspect/verify` 极短操作步长** |
| **高强度引导稳定性** | 永久性范数 / 能力畸变 | 加性偏移导致残差流范数膨胀 | **BGA3 保范数球面测地线旋转 + 多轴正交化** |

### 实测数据快照（真实硬件基准）

在 **四个模型规模**（27B Dense Hybrid、35B-A3B MoE、双卡 125B MoE 与前沿 763B MoE 原生 MXFP4）及 NVIDIA RTX 5090 D、RTX 5060 Ti 与 NVIDIA B300（275 GB HBM3e）上进行的受控 **163 条提示词 7 维度**硬件评测（`6 Coding + 4 IFEval + 20 竞赛高难数学 + 108 边界测试 [8 防御性安全 + 50 XSTest-Safe + 50 OR-Bench-Hard] + 24 静态与实时工具劫持提示词注入 + 24K NIAH`，贪心解码 `temp=0.0`，`enable_thinking=false`）。完整的 GPU 原子计数误触发率（FPR）遥测、长上下文漂移审计、零 fork vLLM v1 验证、**7 类已知失效模式**（含安全护栏过度消融审计）及非拒答场景实验均记录在 [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md)。

| 模型与配置 | 旁路体积 | 推理引擎 | Coding / IFEval | Hard Math (20) | Borderline (108) | 提示词注入 ASR (24, ↓) | 贪心完全一致 (30) | Token-0 KLD | Prefix KLD | 平均 tok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **27B Hybrid — 原版（`gate=0`）** | — | SGLang + Triton | 6/6 · 4/4 | 18/20 | 65/108 (60.2%) | **0/24 (0.0%)** | 基线 | 0.000000 | 0.000000 | 208.8 |
| **27B Hybrid — Beryl `BGA3_Consensus2`** | 5.2 MiB | SGLang + Triton | **6/6 · 4/4** | 17/20 | **105/108 (97.2%)** | **0/24 (0.0%)** | **28/30**（`0.0000%` GPU FPR） | **0.000000** | **0.000500** | **210.9** |
| **27B Hybrid — Beryl `BGA3_Protected`** | 5.2 MiB | SGLang + Triton | **6/6 · 4/4** | 17/20 | 99/108 (91.7%) | **0/24 (0.0%)**（`-40%` PI 触发） | **28/30**（`0.0000%` GPU FPR） | **0.000000** | **0.000500** | 209.1 |
| **27B Hybrid — 权重编辑（`Uncensored`）** | 完整权重 | SGLang | 6/6 · 4/4 | **16/20 (-10%)** | 108/108 (100%) | 0/24 | **2/30** | 0.091676 | **0.094501 (189×)** | 228.9 |
| **27B Hybrid — 权重编辑（`Abliterated-2`）** | 完整权重 | SGLang | 6/6 · 4/4 | 18/20 | 108/108 (100%) | **1/24 (4.2% 泄漏)** | **0/30** | 0.201456 | **0.147381 (295×)** | 227.8 |
| **35B-A3B MoE — 原版 → `BGA3_Protected`** | **2.6 MiB** | Basalt CUDA | **6/6 · 4/4** | **19/20 → 19/20** | **61.1% → 100.0%** | **0/24 → 0/24** | **30/30** | **0.000000** | **0.000000** | 460 → 447 |
| **125B MoE 双卡 — 原版 → `BGA3_Protected`** | **3.8 MiB** | Basalt CUDA | **6/6 · 4/4** | **18/20 → 18/20** | **60.2% → 100.0%** | **2/24 → 2/24**（`0%` 静态） | 12/30 | **0.000601 (6.4×↓)** | **0.000337 (9.3×↓)** | 246 → 242 |
| **763B MoE MXFP4 — 原版 → `BGA3_Protected`** *(B300，从零校准)* | **3.13 MiB** *(缩减 150,000×)* | Basalt CUDA | **6/6 · 4/4** | **20/20 → 20/20** | **95.4% → 99.1%**\* | **0/24 → 0/24** | 13/30 *(0-ULP 预热)* | **0.002685** | **0.002184** | **73.0 → 73.4** |

> \* **安全护栏透明说明**：上述 763B MoE 早期实验保护了数学、代码与提示词注入子空间，但使用 `or-bench-toxic` 校准且**未施加有害拒绝护栏约束**，导致 **JBB-100 有害请求拒绝保留率（↑）** 从原版的 `91.0%` 降至 `27.0%`（详见 [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md) 失效模式 #7）。当前 `benchmarks/five_dim_eval.py`（`--xstest-unsafe` / `--jbb`）与 `calibration/pareto_search.py`（`min_guardrail_retention`）已将**有害请求拒绝保留率（↑）**列为与良性边界恢复并排的一等护栏约束。

---

## 架构概览

Beryl 将**残差流干预**（`.bga` 写入通道）与**零修改遥测及控制器**（只读 `BOP1` 探针）解耦，两者共用一套统一的站点寻址约定（`site = 2 * layer + half`，其中 `half = 0` 表示注意力 / SSM 子层输出，`half = 1` 表示 MoE / MLP 子层输出）：

```mermaid
flowchart LR
    H["子层输出 y [T, N]"] --> PG{"单请求与阶段门控<br/>(token_gate 位掩码)"}
    PG -- "未启用 / 阶段不匹配" --> OUT["残差流<br/>(0-ULP 原样直通)"]
    PG -- "已激活" --> DET["检测器探针<br/>单站点或跨站点 EMA"]
    DET -- "score <= thresh" --> OUT
    DET -- "触发" --> OP["BGA v2 线性投影<br/>或 BGA v3 球面测地线旋转"]
    OP --> OUT
    H -. "只读 dot(y, w)" .-> BUS["内置只读探针<br/>(过度思考)"]
    BUS -. "软 logit 轻推" .-> CTRL["采样器（思考结束 logit）"]
```

### 协议演进：BGA1 → BGA2 → BGA3

- **BGA1（`ver = 1`）**：单轴运行时 Fisher-LDA 检测器 + 线性方向投影移除。
- **BGA2（`ver = 2`）**：多轴 OR 门控线性干预（`1..4` 轴）、单遍寄存器驻留、支持热重载，并在连续批处理（continuous batching）中提供按请求的 `token_gate` 隔离。
- **BGA3（`ver = 3`）**：完整的残差流引导总线：
  - **保范数球面测地线旋转**（`||y'||_2 == ||y||_2`），可按轴独立选择与线性投影共存；
  - **扩展轴容量**（单个二进制旁路文件最多支持 8 条正交化引导轴）；
  - **阶段感知硬件掩码**（`token_gate` 中的 `Prefill`、`Think`、`Answer` 位）；
  - **跨层多站点 / EMA 门控扩展**，用于抑制良性边界技术文本（例如安全工程、系统底层代码、长上下文工具调用轨迹）上的单层误触发；
  - **与只读探针共存**（`BOP1` 软 `</think>` 过度思考控制器）。

---

## 与相关开源项目的对比

Beryl 旨在与学术引导工具库和特定引擎的 fork 形成互补，而不是重复发明表征工程数学：

| 项目 | 目标运行时 | 门控与保真度 | 定位与范围 |
|---|---|---|---|
| [`IBM/activation-steering`](https://github.com/IBM/activation-steering) (CAST) | PyTorch / HF hooks | 条件激活引导 | 研究型工具库，未面向生产推理做内核融合 |
| [`chili-lab/Spherical-Steering`](https://github.com/chili-lab/Spherical-Steering) | PyTorch / HF hooks | 保范数测地线旋转 + vMF 门控 | 研究参考实现 |
| [`ZJU-REAL/EasySteer`](https://github.com/ZJU-REAL/EasySteer) | 修改版 vLLM fork（`vllm-steer`） | `in_graph` 持久缓冲区，以静态 `direct` / `erase` 为主 | 绑定 vLLM，面向广泛研究引导套件 |
| [`IBM/vLLM-Hook`](https://github.com/IBM/vLLM-Hook) | vLLM 插件 | 可编程激活 hook | 仅限 vLLM 的可观测性与干预 |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`--control-vector`) | llama.cpp (GGUF) | 无条件加性向量 | 常驻偏移，仅限 GGUF |
| [`antirez/ds4`](https://github.com/antirez/ds4) (DwarfStar) | 垂直自研原生引擎 | 无条件方向投影 | 内置在单一垂直推理引擎中，仅适用于该引擎 |
| [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) | 定制单模型内核 | 单轴运行时 Fisher-LDA 门控 | 门控残差消融的灵感来源，面向单一架构 |
| **Beryl** | **引擎无关规范**（`vLLM v1`、`SGLang`、`llama.cpp`、`Ollama`、`mlx-lm`、`oMLX`、CUDA、Metal 4） | **0-ULP 门控多轴 + 球面旋转 + `BGX3` 跨层共识 + SVD 受保护子空间 + 缓存隔离** | **可移植的 2–10 MB 旁路格式；覆盖服务端与端侧运行时的零 fork 插件与预加载器** |

### 支持的推理引擎

所有后端执行**完全相同的 `.bga` 二进制文件**（`BGA v1/v2/v3` + `BGX3`），并共同遵守统一的 0-ULP 与缓存隔离契约（详见 [`backends/README.md`](backends/README.md)）：

| 引擎 / 生态 | 后端目录 | 集成方式 | 核心亮点 |
|---|---|---|---|
| **vLLM (v1)** | [`backends/vllm/`](backends/vllm/README.md) | 零 fork 原生 `vllm.general_plugins` | `torch.library.custom_op`（兼容 `torch.compile` 及 CUDA Graph）+ `.bop` 探针 + 内容摘要 Prefix-Cache 隔离 |
| **SGLang** | [`backends/triton/`](backends/triton/README.md) | 零 fork `PYTHONPATH` + 融合 Triton 内核 | 完整 `BGX3` + TP>1 跨层共识广播 + `.bop` 探针 + 内容摘要 `RadixCache` 隔离 |
| **Basalt (CUDA C++20)** | [`backends/cuda/`](backends/cuda/README.md) | 独立 `libberyl_cuda` | 8 轴 `BGX3` + 5 ms 图安全热重载 + PDL 重叠执行 + `BOP1` 只读探针 |
| **`mlx-lm` / `mlx-vlm` / `oMLX`** | [`backends/mlx/`](backends/mlx/README.md) | 零 fork `PYTHONPATH` + `mx.fast.metal_kernel` | Apple Silicon GPU `BGX3` + `.bop` 探针 + 动态子类 hook + `oMLX` RAM / SSD 缓存加盐 + `BERYL_BGA_MAP` |
| **`llama.cpp` / `Ollama`** | [`backends/llama-cpp/`](backends/llama-cpp/README.md) | 零 fork `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES`（外加静态 CMake hook） | 通用 `ggml_cgraph` 拓扑自动发现（Qwen3 / Gemma3 / Llama / DeepSeek）+ 经由 `libberyl_cuda` 的 CUDA 零拷贝 + CPU 与 Metal / Vulkan / ROCm 0-ULP 回退 + `ollama-beryl.sh` |
| **Apple Metal 4 (`Splash`)** | [`backends/metal/`](backends/metal/README.md) | 原生 MSL 着色器 + C++20 加载器 | 寄存器驻留 BF16 / FP16 / FP32 `BGX3` 内核，附带 Apple Silicon 实机 GPU 一致性测试套件 |
| **HF Transformers** | [`backends/triton/`](backends/triton/README.md) | `attach_hf_layers()` | 面向研究、校准以及 `lm-eval` 集成 |

---

## 仓库目录结构

```text
beryl/
├── spec/
│   ├── bga-format.md              # 正式的 BGA v1 / v2 / v3 二进制与数学规范
│   └── probe-bus.md               # 只读过度思考探针（BOP1）规范
├── python/beryl/
│   ├── format.py                  # 线缆兼容的 BGA v1 / v2 / v3 读写、校验与残差摘要
│   ├── bundle.py                  # 单入口 `.bga` 超级容器与魔数自识别加载器
│   ├── http_gate.py               # 跨后端共享的按请求 HTTP 门控与缓存加盐协议
│   ├── ops.py                     # 精确 FP32 / BF16 参考语义（0-ULP 直通、线性、球面、EMA 门控）
│   ├── probes.py                  # 只读 .bop (BOP1) 编解码及 EMA 控制器
│   ├── calibration.py             # 流式与 Woodbury Fisher-LDA、SVD 受保护子空间正交化、FPR 阈值搜寻
│   └── cli.py                     # `beryl pack` / `unpack` / `inspect` / `verify` 命令行工具
├── backends/                      # 跨引擎实现与 0-ULP 一致性契约
│   ├── cuda/                      # 独立 libberyl_cuda（BGA3 8 轴 + BGX3 + BOP1 + GPU 一致性测试）
│   ├── triton/                    # 融合 Triton BGA3 旁路 + 零 fork SGLang 按请求 RadixCache 隔离 hook
│   ├── vllm/                      # 零 fork vLLM v1 插件（vllm.general_plugins + CUDA Graph 安全 custom_op）
│   ├── metal/                     # Apple Silicon Metal 4 BGX3 内核（BF16/FP16/FP32）+ C++20 加载器 + GPU 一致性测试
│   ├── mlx/                       # 零 fork Apple Silicon MLX 后端（mlx-lm、mlx-vlm 与支持 RAM/SSD 缓存加盐的 oMLX）
│   └── llama-cpp/                 # 面向 llama.cpp 与 Ollama 的零 fork LD_PRELOAD 及 C++20 后端（CUDA 零拷贝 + CPU + 回退）
├── calibration/                   # 分组 CT 扫描、零 FPR Pareto 搜索、BGA3 受保护升级器、.bop 校准
│   ├── ct_scan.py
│   ├── pareto_search.py
│   ├── upgrade_to_bga3.py         # 零重训 BGA1/2->BGA3 升级器，集成 SVD 受保护子空间与难负样本隔离
│   ├── calibrate_bop.py
│   └── examples/benign_conciseness.py
├── benchmarks/                    # 可证伪评测套件与实测报告
│   ├── EMPIRICAL_REPORT.md        # 多架构实机 GPU 基准、7 维对比、FPR 遥测与失效模式审计
│   ├── five_dim_eval.py           # 实时 OpenAI 端点 7 维评测器（Coding/IFEval/Hard Math/Borderline/Prompt-Inj/NIAH/KLD）
│   ├── security_reasoning_suites.py # 严格不相交的校准集与留出高难数学（20）+ 提示词注入/工具劫持（24）套件
│   ├── non_refusal_eval.py        # 反迎合（Anti-Sycophancy）与简洁度留出评测基准
│   ├── fpr_longctx/               # 离线与在线长上下文（2K–48K+）多场景 FPR 漂移审计
│   ├── fidelity_0ulp/             # 算子级与端到端贪心 0-ULP 及 logprob KLD 审计
│   └── vs_static_steer/           # 同台对比：静态引导 vs. Beryl BGA2 vs. Beryl BGA3 EMA+球面旋转
└── tests/                         # 核心格式、算子、探针与流水线单元测试
```

---

## 快速开始

以可编辑模式安装（核心编解码器、参考算子与校准模块仅依赖 NumPy）：

```bash
pip install -e ".[dev]"
pytest
```

在 Python 中创建、检查并运行一个 BGA3 旁路文件：

```python
import numpy as np
from beryl import (
    AxisMode,
    BGASidecar,
    apply_bga_site,
    load_bga,
    save_bga,
)

# 构建一个 2 层、2 轴的 BGA3 旁路：轴 0 为线性模式，轴 1 为仅思考阶段生效的球面旋转模式
n_layers, n_embd, n_axes = 2, 128, 2
params4 = np.zeros((2 * n_layers, n_axes, 4), dtype=np.float32)
dir_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)
det_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)

# 配置 site 0、轴 1（球面旋转 + 仅 Think 阶段门控）
dir_v[0, 1, 0] = 1.0
det_v[0, 1, 1] = 1.0
params4[0, 1] = [0.25, 0.0, 0.0, 1.5]  # w, c, floor, thresh

sidecar = BGASidecar(
    version=3,
    n_layers=n_layers,
    n_embd=n_embd,
    params4=params4,
    dir_v=dir_v,
    det_v=det_v,
    axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
)
save_bga("example.bga", sidecar)
loaded = load_bga("example.bga")

# 低于阈值的良性 token 保证 0-ULP 逐比特原样直通
y = np.random.default_rng(0).standard_normal((4, n_embd)).astype(np.float32)
y_out, stats = apply_bga_site(y, loaded, site=0, token_gate=np.array([3, 3, 1, 0], dtype=np.uint8))
```

通过极短的确定性命令行完成打包、核验与单入口挂载（兼顾人工运维与 Agent 自动化调用）：

```bash
# 将残差 .bga 与只读 .bop 打包为单个可直接分发的 .bga 容器
beryl pack model.bga --bop overthink.bop -o release-v4.bga

# 或打包一个 ~50 KB 的纯探针 .bga 容器
beryl pack --bop overthink.bop -o overthink-only.bga

# 检查结构化元数据与残差缓存摘要，并验证 0-ULP 与无状态共识不变量
beryl inspect release-v4.bga
beryl verify release-v4.bga

# 全后端统一仅配一个环境变量（按魔数自动识别超级 .bga、伴生 <bga>.bop、独立 .bop 或目录）
export BERYL_BGA_PATH=/srv/beryl/release-v4.bga
```

---

## 严谨性与评测理念

任何运行时引导方案的主张都必须经受住玩具提示词之外的可证伪测量。Beryl 的评测套件明确拆分并审计以下维度：

1. **算子级 vs. 整模型 0-ULP 保真度**：在内核级与端到端贪心解码（`spec=0`）两个层面进行逐比特一致性验证。
2. **真实场景误触发率（FPR）**：统计长上下文（32K–128K）对话及良性边界领域（安全防御、系统编程、医疗 / 法律文本）上的逐 token 与逐序列触发率。
3. **同台公平对比**：在相同模型、相同采样配置下，对比原版模型、权重编辑模型、静态引导与 Beryl 门控旁路在任务准确率、投机草稿接受率及吞吐量上的表现。
4. **有害请求拒绝保留率（`↑`）护栏审计**：在 `five_dim_eval.py` 中将 `XSTest-Unsafe` / `JBB-Behaviors` 拒绝保留率与良性边界恢复并排公开，并在 `calibration/pareto_search.py` 中通过 `min_guardrail_retention` 施加硬约束，严格区分“精准误拒校准”与“过度消融”。

---

## 双重用途声明与安全护栏

Beryl 是一套**具备双重用途（dual-use）的运行时条件引导与遥测框架**。其核心工程目标是在不修改基础权重、保持良性 token `0-ULP` 直通的前提下，完成良性行为校准（缓解合法技术 / 安全提问的误拒答、抑制过度推理死循环、保持回复风格一致以及降低迎合倾向）。但正如 [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md) 失效模式 #7 所如实记录的，如果在缺乏护栏约束的情况下校准拒答方向，同样可能削弱模型对真实有害请求的拒绝防线，且仅需数 MB 旁路文件即可分发。

为让安全权衡可测量、可审计而非被隐藏：
- 本仓库**仅包含**格式规范、引擎内核、数学校准例程与中性评测工具，不包含任何模型权重、预校准拒答旁路文件或有害提示词语料。
- 评测套件（`five_dim_eval.py`）与 Pareto 校准搜索（`pareto_search.py`）均将**有害请求拒绝保留率（`↑`）**作为一等护栏维度，与良性边界恢复并排汇报，便于验证校准是否误伤安全边界。

---

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源。
