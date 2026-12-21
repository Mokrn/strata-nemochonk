# strata-nemochonk

<p align="center">
  <b>面向 Turing（<code>sm_75</code>）NVLink 双卡的 Mistral 5 Nano（<code>NemoChonk-Nano-95B-A7B-Preview-MXFP4-DenseQ4KM</code>）TP=2 + EP=2 推理引擎与生产级 HTTP/SSE 服务，支持原生 1M 上下文 Lightning Indexer + DDR4 混合 KV。</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="README.md">English</a>
</p>

`strata-nemochonk` 是与 [Mokrn/strata-turing](https://github.com/Mokrn/strata-turing) 配套打造的独立硬件特化推理引擎，专为 **NVLink（`NV2`）** 互联的双 **RTX 2080 Ti 22GB**（`sm_75`）设计，并支持将视觉塔卸载到 **Quadro K620 2GB**（`sm_50`）。

在**原生 `1,048,576`（1M）上下文**、`83.0%` 路由专家显存常驻（`23,805 / 28,672`，`18.53 GiB/GPU`）配置下，实测表现如下：
- **`3,654.38 tok/s`** `pp2048` prefill（`560.42 ms`）
- **长上下文解码**：128K **`112.33 tok/s`** · 256K **`107.52 tok/s`** · 512K **`93.99 tok/s`** · **1,000,000 (1M) `85.65 tok/s`**
- **真实 NIAH 3/3 精确通过**：`8K = 2,793.8 t/s`、`32K = 2,915.0 t/s`、`128K（141,223 tok）= 2,057.5 t/s / 68.6s`
- **Strata-OmniEval v3（L2，111 题）总分 `90.99 / 100`** — 与同机 `strata-z4g4-extreme`（`Qwen3.8-Flash-Next-UD-Q4_K_XL`，`91.00 / 100`）打平，**总耗时少 38.3%**（`1,809.5 s` vs `2,931.9 s`），**得分效率高 74.7%**（`61.71` vs `35.33` 分/100k 输出）
- **待机 CPU 占用 `0.0%`**（`1200 MHz` 基础待机频率），采用 5 ms 混合自旋 + 条件变量休眠

---

## 参考硬件

| 组件 | 配置 | 说明 |
| --- | --- | --- |
| **推理 GPU** | 2× NVIDIA RTX 2080 Ti **22GB**（`sm_75`, TU102） | **开启 NVLink `NV2` P2P**，200W 功耗墙，Persistence Mode ON |
| **视觉专用 GPU** | 1× NVIDIA Quadro K620 2GB（`sm_50`） | 常驻 `--daemon`（`mmproj-Q4_K`，`--max-img-tokens 1024`，零占用双 2080 Ti 显存） |
| **CPU** | Intel Xeon W-2135（6C/12T，**AVX-512BW**） | 混合自旋 + 休眠双卡 worker 线程 |
| **内存** | 128 GiB DDR4 | 1M 上下文零拷贝 DDR4 KV 池 `4.50 GiB` + 多 Agent 前缀缓存池 `16 GiB` |
| **软件环境** | Ubuntu 24.04（Linux 6.8），驱动 `580.196.07`，CUDA 12.8 | `nvcc -O3 -std=c++17 -arch=sm_75` 编译 |

---

## 核心架构特性

- **原生 1M 上下文 Lightning Indexer + DDR4 混合 KV（`src/indexer_kernels.cuh`, `src/engine.cu`）**：
  - 单遍 12-bit（`4,096`-bin）Lightning Indexer（`top_k=2048`），解码使用 `__dp4a` INT8，prefill 使用 FP16 WMMA 批处理（`pf_sub=64` + 寄存器 `zero_cnt` + `__match_any_sync` warp 聚合原子操作）。
  - 连续交错 `KvEntryQ8`（`576 B/token`）存于 DDR4 零拷贝内存（`2.25 GiB/GPU`，总计 `4.50 GiB`）+ 32K 热显存环（`68 MiB/GPU`）+ 1M Q8_0 Indexer K-Cache 显存常驻（`544 MiB/GPU`）。
  - 保留 **83.0%**（`23,805 / 28,672`）路由 MoE 专家常驻显存（`18.53 GiB/GPU`）。
- **Turing（`sm_75`）稀疏 MQA 与 NVLink 集合通信（`src/ops_nemochonk.cuh`, `src/tp_nvlink.cuh`, `src/prefill_kernels.cuh`）**：
  - 高占用率 Register-O `uint4` 合并访存稀疏 MQA（`26 KB` smem，`__launch_bounds__(256, 2)`，`kSparseDecSplits=32`，`kIdxPfSplits=2`）。
  - 定制 NVLink P2P TP=2 all-reduce 与 argmax merge kernel。
- **Quadro K620 常驻视觉与分词守护进程（`src/vision_k620.cpp`）**：
  - 运行在 `CUDA_VISIBLE_DEVICES=2`，`mmproj-Q4_K` + 16 槽 SHA-256 图片嵌入内存缓存（`1,547 / 2,048 MiB`，剩余 `439 MiB`）。
- **多 Agent 前缀缓存（`src/prefix_cache.hpp`）**：
  - 16 槽 / `16 GiB` 内存池，支持共享前缀分支挂起（`kMinParkGain=2048`）、前缀去重和智能检查点稀疏化（`kMaxLiveCkpts=48`）。
- **生产级 HTTP/SSE 服务（`serve/`）**：
  - 支持 OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages` + `/v1/messages/count_tokens`，以及 `/health`、`/v1/models`、`/props`、`/slots`、`/v1/status`、`/metrics`。
  - 完整 Tekken 对话模板 + `repair_tool_args_json()`（自动修复引号颠倒、尾逗号、未转义换行、缺失括号）、`fit_max_tokens`、`reasoning_budget_tokens=8192`、`reasoning_close_retry`、`reasoning_loop_recovery="recover"`、`repeat_stop_tokens=128` 及相同 prompt 重试温度抖动。
- **低待机功耗混合自旋休眠（`src/engine.hpp`, `src/engine.cu`, `src/prefill_impl.inl`, `src/mtp_impl.inl`）**：
  - 推理期间前 `5 ms` 纯 `_mm_pause()` 零延迟自旋（decode 步间零唤醒开销），空闲超 `5 ms` 自动挂起到 `std::condition_variable` 休眠（`seq_cst` + `sleeping_workers_` 双检无丢唤醒）。

---

## 引擎基准测试（`--max-ctx 1048576`）

| 测试项 | 结果 |
| --- | --- |
| **Golden 对齐（`ref/golden.json`）** | **4/4 `32/32`**（`math cos=0.999994`, `code cos=0.999527`） |
| **Prefill（`pp2048`）** | **`3,654.38 tok/s`**（`560.42 ms`） |
| **Decode @ 128K** | **`112.33 tok/s`** |
| **Decode @ 256K** | **`107.52 tok/s`** |
| **Decode @ 512K** | **`93.99 tok/s`** |
| **Decode @ 1,000,000 (1M)** | **`85.65 tok/s`** |
| **真实 NIAH 8K** | **EXACT PASS** · `2,793.8 tok/s` |
| **真实 NIAH 32K** | **EXACT PASS** · `2,915.0 tok/s` |
| **真实 NIAH 128K（`141,223` tok）** | **EXACT PASS** · `2,057.5 tok/s`（`68.6 s`） |

### 待机功耗优化前后对比（混合自旋 + 休眠）

| 指标 | 纯忙等自旋（修复前） | 5 ms 混合自旋 + CV 休眠（修复后） |
| --- | ---: | ---: |
| Worker 线程状态 | `R` / `R` | `S` / `S` |
| Worker 线程 CPU% | `99.9%` + `99.9%` | **`0.0%` + `0.0%`** |
| 整机 CPU Idle | `82.5%` | **`100.0%`** |
| 全核平均频率 | `2266 MHz` | **`1200 MHz`** |

---

## Strata-OmniEval v3 综合对比（`L2`，111 题）

完整报告与原始汇总：[`docs/eval-v3/report.md`](docs/eval-v3/report.md) · [`docs/eval-v3/summary.json`](docs/eval-v3/summary.json)

### 总分、稳定性与能效指标

| 指标 | `strata-z4g4-extreme`（`qwen3.8-flash-next-ud-q4_k_xl`） | `strata-nemochonk`（`mistral-5-nano-mxfp4`） |
| :--- | :---: | :---: |
| **加权总分** | **91.00** | **90.99** |
| **测试项数 / 错误数** | 111 / 0 | 111 / 0 |
| **截断数（`finish=length`）** | 2 | **0** |
| **复读 / 退化数** | 0 | 0 |
| **累计推理耗时** | 2,931.9 s | **1,809.5 s（-38.3%）** |
| **总输出 Tokens** | 257,579 | **147,447** |
| **平均输出 / 思考 Tokens** | 2,320.5 / 1,973.1（85.0%） | 1,328.4 / 1,190.3（89.6%） |
| **得分效率（分 / 100k 输出）** | 35.33 | **61.71（+74.7%）** |
| **时间效率（分 / 分钟）** | 1.86 | **3.02（+62.4%）** |

### 延迟与吞吐指标

| 指标 | `qwen3.8-flash-next-ud-q4_k_xl` | `mistral-5-nano-mxfp4` |
| :--- | :---: | :---: |
| **TTFT P50（含思考首字）** | 932.45 ms | **300.71 ms** |
| **TTFT P95** | 27,233.35 ms | **20,800.5 ms** |
| **TPOT P50 / P95** | 8.8 / 10.18 ms/tok | **8.57 / 10.03 ms/tok** |
| **Decode TPS Avg / P50** | 118.98 / 113.65 tok/s | 116.95 / **116.64 tok/s** |
| **长上下文 Prefill TPS Avg** | 2,360.6 tok/s | **2,515.1 tok/s** |
| **16K Prefix Cache 加速比** | **17.11x** | 2.75x |

### 七大维度得分（0–100）

| 维度 | `qwen3.8-flash-next-ud-q4_k_xl` | `mistral-5-nano-mxfp4` |
| :--- | :---: | :---: |
| `instruction` | **95.54** (15/16) | 92.19 (14/16) |
| `tool_calling` | **92.50** (18/20) | 85.00 (17/20) |
| `multi_agent` | 87.50 (6/8) | **92.50** (6/8) |
| `webdev` | 75.00 (9/12) | **91.67** (11/12) |
| `bugfix` | **92.86** (13/14) | 85.71 (12/14) |
| `multimodal` | **100.00** (16/16) | **100.00** (16/16) |
| `efficiency_long_ctx` | **100.00** (25/25) | **100.00** (25/25) |

### 可视化对比图

| 能力雷达图 | 效率对比 |
| :---: | :---: |
| ![Radar Scores](docs/eval-v3/charts/radar_scores.png) | ![Efficiency Metrics](docs/eval-v3/charts/efficiency_metrics.png) |

| 长上下文曲线 | 并发扩展 |
| :---: | :---: |
| ![Long Context Curve](docs/eval-v3/charts/long_context_curve.png) | ![Concurrency Scaling](docs/eval-v3/charts/concurrency_scaling.png) |

---

## 真实长程 Agent 生产案例对比（跑分 vs 真实体感）

尽管 `mistral-5-nano-mxfp4` 在 111 题的 OmniEval v3 综合评测中与 `qwen3.8-flash-next-ud-q4_k_xl` 打平（`90.99` vs `91.00`），但实际长程 Agent 使用体感明显不如后者。为了区分是**推理器问题**还是**模型自身问题**，我们对同一个端到端远程 Linux GPU 任务（通过 SSH 安装并实测 FastSfM，在 193 张摄影测量图像上跑通重建，并与现有 COLMAP 稀疏基线做对照）的完整执行日志进行了逐项拆解。

### 推理器遥测（排除推理器瓶颈）

| 指标 | Mistral 5 Nano（`strata-nemochonk`） | Qwen 3.8 Flash Next（`strata-z4g4-extreme`） |
| :--- | :---: | :---: |
| **前缀缓存命中率** | **`99.4%`**（`67.06M` cacheRead） | `95.4%`（`6.07M` cacheRead） |
| **平均单步耗时** | **`18.8 s / step`** | `31.1 s / step` |
| **LLM 重试次数** | 仅 Turn 1 Step 2 重试 1 次（后 255 步 **0 重试**） | 0 |

整个执行过程中，推理器本身速度更快、缓存命中率更高。

### 端到端 Agent 执行表现

| 指标 | Mistral 5 Nano | Qwen 3.8 Flash Next |
| :--- | :---: | :---: |
| **总轮数 / 总步数** | **7 轮 / 257 步**（触发 2 次压缩） | **3 轮 / 47 步**（0 次压缩） |
| **总工具调用次数** | **305**（`bash` 134、`web_fetch` 44、`read` 38、`job_output` 35） | **56**（`bash` 27、`web_fetch` 18、`read` 1） |
| **工具执行报错数** | **30** | 7 |
| **总耗时** | **146.5 分钟** | **45.3 分钟** |
| **Turn 3 交付结果** | 跑了 75 步仅处理 **8/193 张图**小样本便提前结束（需多次追问纠偏） | 31 步完成全部 **193/193 张图 100% 注册**，并主动输出与基线的完整对照表 |

**结论：** 短链条跑分（1–3 轮）主要衡量单步推理和代码片段能力，Mistral 5 Nano 在这方面确实出色；但在真实长程 Agent 场景（30–100+ 步的远程排障、环境配置、持续目标锚定）中，规划效率、任务坚持度和中文指令遵循的差距会被急剧放大——这方面 **Qwen 3.8 Flash Next** 依然明显更强。

---

## 快速开始

### 1. 编译引擎（`sm_75`）

```bash
make -j$(nproc)
# 生成 build/strata-nemochonk
```

### 2. 配置并启动

复制 `strata-nemochonk.example.json` 为 `strata-nemochonk.json` 并填入本地模型路径：

```bash
cp strata-nemochonk.example.json strata-nemochonk.json
./run-nemochonk.sh
```

验证服务：

```bash
curl -s http://127.0.0.1:8080/health
python3 serve/verify_prod.py
```

---

## 开源协议

[MIT](LICENSE)
