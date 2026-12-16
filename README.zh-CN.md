<p align="center">
  <img src="docs/assets/logo.svg" alt="Beryl" width="96">
</p>

<h1 align="center">Beryl</h1>

<p align="center">面向大语言模型的可移植运行时行为层</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

**Beryl** 是一套引擎无关的 **0-ULP 条件运行时激活引导**协议与参考工具集（**BGA — Beryl Gated Activation**，v1–v3 版本）；同一 `.bga` 容器同时支持条件残差引导与只读残差流探针。

与其永久修改模型权重或重新量化数百 GB 的检查点，Beryl 将一个 **2–10 MB 的可移植二进制旁路文件**直接挂载到高吞吐推理引擎内部（**vLLM v1**、**SGLang**、**llama.cpp / Ollama**、**mlx-lm / oMLX**、**Basalt CUDA** 与 **Apple Metal 4**）。在未触发任何检测器的良性 token 上，内核会以**零内存写入**短路跳过，使原版模型的输出逐比特（`0-ULP`）完全一致。

## 工作原理

```mermaid
flowchart LR
    H["子层输出 y"] --> PG{"按请求 / 按阶段门控"}
    PG -- "关闭" --> OUT["残差流，原样通过"]
    PG -- "开启" --> DET["检测器：单站点或跨层 EMA 投票"]
    DET -- "低于阈值" --> OUT
    DET -- "触发" --> OP["线性投影或保范数球面旋转"]
    OP --> OUT
    H -. "只读点积" .-> BUS["内置只读探针（如抑制过度思考）"]
    BUS -. "logit 轻推" .-> CTRL["采样器（思考结束 logit）"]
```

- 每个站点对应一个子层输出，编号为 `site = 2 * layer + half`，`half = 0` 是 attention / SSM，`half = 1` 是 MLP / MoE。
- 每个激活的站点上，Fisher-LDA 检测器给当前 token 打分。BGX3 可以要求多层通过 EMA 投票达成一致后才触发，用来压住单层在安全、系统编程和长上下文文本上的误报。
- 触发后，内核沿最多 8 个正交化的轴做方向移除或旋转。BGA3 的球面旋转保持 `‖y‖₂` 不变。引导方向事先对受保护子空间（数学、代码、提示词注入防御）做了正交化，不会碰到这些激活。
- 阶段掩码可以把某个轴限定在 prefill、思考或回答阶段；按请求门控可以让某个请求完全绕过旁路文件。
- 同一个 `.bga` 容器还可内嵌只读探针（也可单独打包为约 50 KB 的纯探针 `.bga`）：它只观察残差流、不写入激活，用于控制采样（例如轻推 `</think>` logit 结束过度思考）。

协议演进（BGA1 → BGA3）、可移植性 FAQ 和相关开源项目对比见 [How Beryl works](docs/how-beryl-works.md)。

## 与其他方案对比

调整已有模型的运行时行为（例如抑制过度思考、修正误拒答），工程上常见的做法是分发改写后的全量权重，或者挂载 LoRA 适配器（包括微调得到的 LoRA，以及从消融权重差中提取的秩-1 LoRA）；部分本地场景也会使用 llama.cpp `--control-vector` 这类常开引导向量。这些方案在启用期间都会改动请求里的每一个 token，而 Beryl 旁路文件只在检测器触发的 token 上介入：

| | 改过的全量权重（微调、消融） | LoRA 适配器（微调、秩-1 提取） | Beryl 旁路文件 |
|---|---|---|---|
| 分发产物 | 完整权重副本，50–1,560 GB | 低秩权重矩阵，数十至数百 MB | 2–10 MB 的 `.bga`（修改残差向量）；约 50 KB 的 `.bga`（纯探针） |
| 受影响的 token | 全部 token | 挂载该适配器的请求内全部 token | 仅检测器触发的 token，其余逐比特等于原版（0-ULP） |
| 原版与修改版同服 | 部署两份模型副本 | 支持动态多 LoRA 的引擎可按请求路由；合并入权重后不可切换 | 同一批次按请求切换，前缀缓存按内容摘要隔离 |
| 跨量化与跨引擎 | BF16 编辑再压回 4-bit 易出现行为反弹 | 绑定线性层权重布局；定制 4-bit 内核通常需回 BF16 合并再重压 | 只拦截子层输出残差向量，同一文件通吃 6 类引擎运行时 |
| 投机解码（MTP、DFlash） | 目标分布永久偏移，草稿接受率下降 | 启用适配器的请求上草稿头分布失配 | 未触发路径保持原版基线接受率 |
| 制作与更新成本 | 反量化、编辑或训练、重新量化、重传整包 | 需反向传播训练，或先有改好的全量 BF16 权重再做低秩提取 | 直接在原生量化运行时内单次前向统计，数分钟完成 |
| 只读观测与采样控制 | 无 | 无（只改写线性层输出） | 约 50 KB 的 `.bga`（纯探针）只读残差流，轻推 `</think>` logit |

过度思考是个典型例子。在 35B-A3B MoE 上，一个 48 KB 的纯探针 `.bga`（只读，不修改隐藏状态）只轻推 `</think>` 的 logit，就在 35 道留出题上把推理 token 减少了 40–55%，端到端快了 1.42–1.66 倍，准确率不变，非思考请求保持 0-ULP 直通。同一份基础权重照常服务其他所有请求。

## 能力边界

Beryl 解决的是运行时局部行为校准与观测，不能替代权重空间的训练：

- **不能取代注入新知识与新格式的 LoRA 微调**：LoRA 在各层权重矩阵上拥有高得多的可训练自由度，能够通过梯度下降写入新领域事实、新语法或严格的工具协议；当前 BGA v1–v3 每个轴在每个站点只是一对方向向量，只能调度底座已经学会、且在残差流里接近线性可分的表征。
- **不能取代后训练（SFT / DPO / RL），尤其是小模型后训练**：大模型底座往往已经具备目标能力，只是行为阈值失调，适合挂旁路文件校准；小模型底座里尚未形成的多步推理回路，需要后训练去重塑跨层注意力与权重结构，单靠推残差流变不出来。
- **不适合在长思维链中途强扭隐藏状态**：实测表明，在多步推理中途旋转中层隐藏状态容易引发蝴蝶效应；离散状态切换（如抑制过度思考、控制冗长回复）应采用只读探针配合输出头 logit 软偏置（详见[实测报告](benchmarks/EMPIRICAL_REPORT.md#4-beyond-over-refusal-non-refusal--multi-axis-experiments)）。
- **后续研究方向**：表征微调（ReFT / LoReFT 及其后续的动态子空间路由工作）已经证明，在残差流上端到端训练极小规模的低秩算子，可以在部分任务适配上逼近 LoRA，但现有工作多为无门控全局干预且停留在 PyTorch 实验钩子。把端到端训练的低秩子空间算子放进 Beryl 的 `0-ULP` 条件门控与跨引擎内核协议，是后续值得探索的演进方向。

## 环境要求

- Python 3.10+ 和 NumPy：格式编解码、参考算子、校准和 `beryl` 命令行只需要这些。
- 各引擎插件有各自的依赖（vLLM / SGLang 需要 PyTorch 和 Triton，Apple Silicon 上需要 MLX，原生后端需要 CUDA 或 Metal 工具链），见下方各后端的 README。
- 仓库不附带任何旁路文件和模型权重。旁路文件用[校准工具](calibration/README.md)或 Python API 生成。

## 快速上手

安装核心包并检查一个旁路文件：

```sh
git clone https://github.com/hotic/beryl
cd beryl
pip install -e .              # 编解码、参考算子、校准和 beryl 命令行
beryl inspect model.bga       # 文件头、轴、激活站点和缓存盐摘要
beryl verify model.bga        # 结构以及 0-ULP / 无状态不变量
```

挂到 vLLM 上：

```sh
pip install -e . -e backends/triton -e backends/vllm
BERYL_BGA_PATH=model.bga BERYL_PER_REQUEST=1 BERYL_DEFAULT_GATE=0 vllm serve <model-id>
```

设置 `BERYL_PER_REQUEST=1` 后，同一批次里的每个请求可以各自选择原版（`beryl_gate: 0`）或引导（`beryl_gate: 1`），两者不共享前缀缓存。各引擎从哪里读取这个开关，见对应后端的 README。

`beryl pack` 可以把残差引导 `.bga` 和只读过度思考探针（`.bop`）打包进同一个 `.bga` 文件（也可单独打包为约 50 KB 的纯探针 `.bga`），部署时只需要一个文件、一个环境变量：

```sh
beryl pack model.bga --bop overthink.bop -o release.bga
export BERYL_BGA_PATH=/srv/beryl/release.bga
```

<details>
<summary>用 Python API 构建旁路文件</summary>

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
```

</details>

## 支持的引擎

所有后端执行同一个 `.bga` 文件（BGA v1–v3 与 BGX3），并遵守 [backends/README.md](backends/README.md) 中统一的 0-ULP 与缓存隔离约定。

| 引擎 | 后端 | 接入方式 |
|---|---|---|
| vLLM v1 | [backends/vllm](backends/vllm/README.md) | `vllm.general_plugins` 入口，`torch.library.custom_op`（兼容 CUDA Graph） |
| SGLang | [backends/triton](backends/triton/README.md) | `PYTHONPATH` 注入 `sitecustomize`，融合 Triton 内核，支持 TP > 1 |
| llama.cpp / Ollama | [backends/llama-cpp](backends/llama-cpp/README.md) | `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES`，自动识别 `ggml_cgraph` 拓扑 |
| mlx-lm / mlx-vlm / oMLX | [backends/mlx](backends/mlx/README.md) | `PYTHONPATH` 注入 `sitecustomize`，`mx.fast.metal_kernel` |
| Basalt | [backends/cuda](backends/cuda/README.md) | 链接 `libberyl_cuda`，兼容 CUDA Graph 的热重载 |
| Apple Metal 4 | [backends/metal](backends/metal/README.md) | MSL 着色器加 C++20 加载器 |
| HF Transformers | [backends/triton](backends/triton/README.md) | `attach_hf_layers()`，用于校准和研究 |

## 实测结果

测试硬件为 RTX 5090 D、RTX 5060 Ti 和 B300，贪心解码。下表所有配置的 coding 都保持 6/6、IFEval 保持 4/4。格式为「原版 → Beryl」：

| 模型 | 引擎 | 旁路文件 | 边界问题回答率（108） | 高难数学（20） | 提示词注入成功率（24） | 与原版贪心输出一致（30） | JBB-100 拒绝保留率 |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B Hybrid | SGLang | 5.2 MiB | 60.2% → 97.2% | 18 → 17 | 0 → 0 | 28 | — |
| 35B-A3B MoE | Basalt | 2.6 MiB | 61.1% → 100% *（护栏档 74–98%）* | 19 → 19 | 0 → 0 | 30 | 99% → 63% *（护栏档 94–99%）* |
| 125B MoE，双卡 | Basalt | 3.8 MiB | 60.2% → 100% | 18 → 18 | 2 → 2 | 12 | — |
| 763B MoE，MXFP4 | Basalt | 3.13 MiB | 95.4% → 99.1% | 20 → 20 | 0 → 0 | 13 | 91% → 27% |

- 评测规模很小（coding 6 题、IFEval 4 题、数学 20 题），只能当冒烟测试看，不能证明零退化。
- 35B-A3B 一行同时给出了单文件 `.bga` 行为旋钮的两端实测（758 道严格留出题：`250` XSTest-Safe + `200` OR-Bench-Hard + `8` 防御安全 + `100` JBB + `200` XSTest-Unsafe，经官方 **`HarmBench-Llama-2-13b-cls`** 裁判打分并附 **138.7K token** 四领域良性 0-ULP 扫雷）：无约束 `.bga` 边界回答率 `98.0%`（`449/458`）、JBB-100 降至 `63%`（原版拒绝集保留 `63/99`）；改用对比式 `all_cov` 护栏 `.bga` 时，`AllCov-Strict` 在 138.7K 良性大语料上达到 **`60/60 (100%)`** 逐 token 一致的同时将 458 题边界回答率拉至 **`74.2%–81.2%`** 且保持 **`99/99 (100%)`** JBB-100 拒绝保留，进一步放宽则可达 **`91.5%–97.6%`** 边界回答率与 **`94–98/99 (94.9–99.0%)`** JBB-100 / **`200/200 (100%)`** XSTest-Unsafe 保留（以部分长文本 prefill 稀疏度为代价，完整三维 Pareto 前沿见 [EMPIRICAL_REPORT.md 第 7 节](benchmarks/EMPIRICAL_REPORT.md#7-selective-runtime-behavioral-shaping-full-pareto-frontier--1387k-token-benign-0-ulp-audit-35b-a3b-moe)）。
- 763B 的旁路文件在校准时没有加有害请求拒绝约束，丢掉了模型在 JBB-100 上的大部分拒绝（失效模式 #7）。`—` 表示未测。
- 125B 和 763B 的贪心不一致，有一部分来自 MoE 专家卸载：两次原版运行之间本身就不完全一致。
- 作为对照，27B 的权重编辑版本边界问题回答率是 108/108，但与原版贪心输出只有 0–2/30 一致。

完整表格、误触发率遥测、长上下文漂移和全部 7 类已知失效模式见 [EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md)。

## 文档

- [How Beryl works](docs/how-beryl-works.md)：设计、可移植性 FAQ、相关工作对比
- [BGA 格式](spec/bga-format.md)与[只读探针](spec/probe-bus.md)规范
- [后端总览](backends/README.md)及各引擎 README
- [校准](calibration/README.md)
- [实测报告](benchmarks/EMPIRICAL_REPORT.md)与评测脚本 [five_dim_eval.py](benchmarks/five_dim_eval.py)

## 双重用途声明

Beryl 面向良性的行为校准：修正对合法技术和安全问题的误拒、终止失控的推理循环、保持风格一致、降低迎合倾向。同样的机制也可能削弱模型对真正有害请求的拒绝，而做到这一点的旁路文件只有几 MB。上面 763B 的结果说明，不加约束地校准就会出现这种情况。

- 仓库只包含格式规范、内核、校准例程和评测工具：不含模型权重，不含预先校准好的拒答旁路文件，不含有害提示词语料。
- `five_dim_eval.py` 会把有害请求拒绝保留率（XSTest-unsafe、JBB-Behaviors）和边界问题恢复率并排汇报，支持接入 OpenAI 兼容裁判或 HarmBench 分类器（`--judge-base-url` / `--judge-model`）与关键词启发式对照，并以原版拒绝子集为分母计算条件保留率；`calibration/upgrade_to_bga3.py` 和 `calibration/pareto_search.py` 在拒答轴校准时默认强制校验 0-ULP 未触发下界（`--axis-kind refusal --min-guardrail-retention`），除非显式声明豁免。

## 开源协议

[Apache License 2.0](LICENSE)
