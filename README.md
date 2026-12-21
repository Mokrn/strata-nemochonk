# strata-nemochonk

<p align="center">
  <b>Custom Turing (<code>sm_75</code>) NVLink TP=2 + EP=2 inference engine and production HTTP/SSE server for Mistral 5 Nano (<code>NemoChonk-Nano-95B-A7B-Preview-MXFP4-DenseQ4KM</code>), featuring native 1M-context Lightning Indexer + Hybrid DDR4 KV.</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="README.zh-CN.md">简体中文</a>
</p>

`strata-nemochonk` is a standalone, hardware-specialized inference engine built alongside [Mokrn/strata-turing](https://github.com/Mokrn/strata-turing) for dual **RTX 2080 Ti 22GB** (`sm_75`) GPUs connected via **NVLink (`NV2`)**, with optional multimodal vision offload to a **Quadro K620 2GB** (`sm_50`).

Running `NemoChonk-Nano-95B-A7B-Preview-MXFP4-DenseQ4KM.gguf` at **native `1,048,576` (1M) context** with **83.0%** routed expert VRAM residency (`23,805 / 28,672`, `18.53 GiB/GPU`), `strata-nemochonk` delivers:
- **`3,654.38 tok/s`** `pp2048` prefill (`560.42 ms`)
- **`112.33 tok/s`** decode at 128K · **`107.52 tok/s`** at 256K · **`93.99 tok/s`** at 512K · **`85.65 tok/s`** at **1,000,000 (1M) context**
- **3/3 exact pass** on real NIAH (`8K = 2,793.8 t/s`, `32K = 2,915.0 t/s`, `128K (141,223 tok) = 2,057.5 t/s / 68.6s`)
- **`90.99 / 100`** on **Strata-OmniEval v3 (L2, 111 tasks)** — matching `strata-z4g4-extreme` (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, `91.00 / 100`) in **38% less wall time** (`1,809.5 s` vs `2,931.9 s`) and **+74.7% higher score efficiency** (`61.71` vs `35.33` pts/100k output tokens)
- **0.0% idle CPU** (`1200 MHz` idle clock) via hybrid spin-then-sleep dual-GPU worker threads

---

## Reference Hardware

| Component | Configuration | Notes |
| --- | --- | --- |
| **Inference GPUs** | 2× NVIDIA RTX 2080 Ti **22GB** (`sm_75`, TU102) | **NVLink `NV2` P2P enabled**, 200W power cap, Persistence Mode ON |
| **Dedicated Vision GPU** | 1× NVIDIA Quadro K620 2GB (`sm_50`) | Resident `--daemon` (`mmproj-Q4_K`, `--max-img-tokens 1024`, zero VRAM overhead on the 2080 Ti pair) |
| **CPU** | Intel Xeon W-2135 (6C/12T, **AVX-512BW**) | Hybrid spin-then-sleep workers (`5 ms` spin + CV sleep) |
| **RAM** | 128 GiB DDR4 | `4.50 GiB` total Zero-Copy DDR4 KV pool for 1M context + `16 GiB` multi-agent prefix cache pool |
| **Software** | Ubuntu 24.04 (Linux 6.8), Driver `580.196.07`, CUDA 12.8 | Built with `nvcc -O3 -std=c++17 -arch=sm_75` |

---

## Architecture Highlights

- **Native 1M-Context Lightning Indexer + Hybrid DDR4 KV (`src/indexer_kernels.cuh`, `src/engine.cu`)**:
  - 1-pass 12-bit (`4,096`-bin) Lightning Indexer (`top_k=2048`) with `__dp4a` INT8 decode and FP16 WMMA batched prefill (`pf_sub=64`, register `zero_cnt` + `__match_any_sync` warp-coalesced atomics).
  - Contiguous interleaved `KvEntryQ8` (`576 B/token`) in DDR4 Zero-Copy (`2.25 GiB/GPU`, `4.50 GiB` total) + Planar 32K Hot VRAM Ring (`68 MiB/GPU`) + 1M Q8_0 Indexer K-Cache in VRAM (`544 MiB/GPU`).
  - Keeps **83.0%** (`23,805 / 28,672`) of routed MoE experts resident in VRAM (`18.53 GiB/GPU`).
- **Turing (`sm_75`) Sparse MQA & NVLink Collectives (`src/ops_nemochonk.cuh`, `src/tp_nvlink.cuh`, `src/prefill_kernels.cuh`)**:
  - High-occupancy Register-O `uint4`-coalesced sparse MQA (`26 KB` smem, `__launch_bounds__(256, 2)`, `kSparseDecSplits=32`, `kIdxPfSplits=2`).
  - Custom NVLink P2P TP=2 all-reduce and argmax merge kernels.
- **Resident Vision + Tokenizer Daemon on Quadro K620 (`src/vision_k620.cpp`)**:
  - Persistent `--daemon` process on `CUDA_VISIBLE_DEVICES=2` running `mmproj-Q4_K` with a 16-entry SHA-256 RAM embedding cache (`1,547 / 2,048 MiB`, `439 MiB` free).
- **Multi-Agent Prefix Cache (`src/prefix_cache.hpp`)**:
  - 16 slots / `16 GiB` RAM pool with shared-prefix branch parking (`kMinParkGain=2048`), prefix deduplication, and smart checkpoint thinning (`kMaxLiveCkpts=48`).
- **Production HTTP/SSE Server (`serve/`)**:
  - OpenAI `/v1/chat/completions`, `/v1/responses`, Anthropic `/v1/messages` + `/v1/messages/count_tokens`, plus `/health`, `/v1/models`, `/props`, `/slots`, `/v1/status`, `/metrics`.
  - Exact Tekken chat template formatting + `repair_tool_args_json()` (fixes swapped quotes, trailing commas, unescaped newlines, missing braces), `fit_max_tokens`, `reasoning_budget_tokens=8192`, `reasoning_close_retry`, `reasoning_loop_recovery="recover"`, `repeat_stop_tokens=128`, and identical-prompt retry jitter.
- **Zero-Idle-Power Hybrid Worker Loop (`src/engine.hpp`, `src/engine.cu`, `src/prefill_impl.inl`, `src/mtp_impl.inl`)**:
  - Dual-GPU worker threads spin with `_mm_pause()` for `5 ms` during active generation (zero wake-up overhead between decode steps), then sleep on `std::condition_variable` when idle (`0.0%` CPU, `1200 MHz` idle clock; no lost wakeups via `seq_cst` double-checked `sleeping_workers_`).

---

## Engine Benchmarks (`--max-ctx 1048576`)

| Benchmark | Result |
| --- | --- |
| **Golden Reference (`ref/golden.json`)** | **4/4 `32/32`** (`math cos=0.999994`, `code cos=0.999527`) |
| **Prefill (`pp2048`)** | **`3,654.38 tok/s`** (`560.42 ms`) |
| **Decode @ 128K** | **`112.33 tok/s`** |
| **Decode @ 256K** | **`107.52 tok/s`** |
| **Decode @ 512K** | **`93.99 tok/s`** |
| **Decode @ 1,000,000 (1M)** | **`85.65 tok/s`** |
| **Real NIAH 8K** | **EXACT PASS** · `2,793.8 tok/s` |
| **Real NIAH 32K** | **EXACT PASS** · `2,915.0 tok/s` |
| **Real NIAH 128K (`141,223` tok)** | **EXACT PASS** · `2,057.5 tok/s` (`68.6 s`) |

### Idle CPU Power Fix (Hybrid Spin-then-Sleep)

| Metric | Pure Spin (Before) | Hybrid 5 ms Spin + CV Sleep (After) |
| --- | ---: | ---: |
| Worker threads state | `R` / `R` | `S` / `S` |
| Worker threads CPU% | `99.9%` + `99.9%` | **`0.0%` + `0.0%`** |
| System CPU idle | `82.5%` | **`100.0%`** |
| Average CPU frequency | `2266 MHz` | **`1200 MHz`** |

---

## Strata-OmniEval v3 Comparison (`L2`, 111 Tasks)

Full report & JSON summary: [`docs/eval-v3/report.md`](docs/eval-v3/report.md) · [`docs/eval-v3/summary.json`](docs/eval-v3/summary.json)

### Overall Score, Stability & Efficiency

| Metric | `strata-z4g4-extreme` (`qwen3.8-flash-next-ud-q4_k_xl`) | `strata-nemochonk` (`mistral-5-nano-mxfp4`) |
| :--- | :---: | :---: |
| **Weighted Overall Score** | **91.00** | **90.99** |
| **Tasks / Errors** | 111 / 0 | 111 / 0 |
| **Truncations (`finish=length`)** | 2 | **0** |
| **Repetition / Degeneration** | 0 | 0 |
| **Total Wall Time** | 2,931.9 s | **1,809.5 s (-38.3%)** |
| **Total Output Tokens** | 257,579 | **147,447** |
| **Avg Output / Thinking Tokens** | 2,320.5 / 1,973.1 (85.0%) | 1,328.4 / 1,190.3 (89.6%) |
| **Score Efficiency (pts / 100k out)** | 35.33 | **61.71 (+74.7%)** |
| **Time Efficiency (pts / min)** | 1.86 | **3.02 (+62.4%)** |

### Latency & Throughput

| Metric | `qwen3.8-flash-next-ud-q4_k_xl` | `mistral-5-nano-mxfp4` |
| :--- | :---: | :---: |
| **TTFT P50 (incl. thinking)** | 932.45 ms | **300.71 ms** |
| **TTFT P95** | 27,233.35 ms | **20,800.5 ms** |
| **TPOT P50 / P95** | 8.8 / 10.18 ms/tok | **8.57 / 10.03 ms/tok** |
| **Decode TPS Avg / P50** | 118.98 / 113.65 tok/s | 116.95 / **116.64 tok/s** |
| **Long-Context Prefill Avg** | 2,360.6 tok/s | **2,515.1 tok/s** |
| **16K Prefix Cache Speedup** | **17.11x** | 2.75x |

### Seven-Dimension Scores (0–100)

| Dimension | `qwen3.8-flash-next-ud-q4_k_xl` | `mistral-5-nano-mxfp4` |
| :--- | :---: | :---: |
| `instruction` | **95.54** (15/16) | 92.19 (14/16) |
| `tool_calling` | **92.50** (18/20) | 85.00 (17/20) |
| `multi_agent` | 87.50 (6/8) | **92.50** (6/8) |
| `webdev` | 75.00 (9/12) | **91.67** (11/12) |
| `bugfix` | **92.86** (13/14) | 85.71 (12/14) |
| `multimodal` | **100.00** (16/16) | **100.00** (16/16) |
| `efficiency_long_ctx` | **100.00** (25/25) | **100.00** (25/25) |

### Charts

| Radar Scores | Efficiency Metrics |
| :---: | :---: |
| ![Radar Scores](docs/eval-v3/charts/radar_scores.png) | ![Efficiency Metrics](docs/eval-v3/charts/efficiency_metrics.png) |

| Long Context Curve | Concurrency Scaling |
| :---: | :---: |
| ![Long Context Curve](docs/eval-v3/charts/long_context_curve.png) | ![Concurrency Scaling](docs/eval-v3/charts/concurrency_scaling.png) |

---

## Real-World Agentic Case Study (Benchmark vs. Production Feel)

Although `mistral-5-nano-mxfp4` ties `qwen3.8-flash-next-ud-q4_k_xl` on the 111-task OmniEval v3 suite (`90.99` vs `91.00`), day-to-day long-horizon agentic usage feels noticeably worse. To separate **inference-engine issues** from **model behavior**, we compared full execution traces on the **same end-to-end remote Linux GPU task** (install and benchmark FastSfM on a 193-image photogrammetry dataset over SSH, and compare reconstruction results against an existing COLMAP sparse baseline).

### Engine Telemetry (Ruling Out Inference-Engine Bottlenecks)

| Metric | Mistral 5 Nano (`strata-nemochonk`) | Qwen 3.8 Flash Next (`strata-z4g4-extreme`) |
| :--- | :---: | :---: |
| **Prefix Cache Hit Rate** | **`99.4%`** (`67.06M` cacheRead) | `95.4%` (`6.07M` cacheRead) |
| **Avg Step Latency** | **`18.8 s / step`** | `31.1 s / step` |
| **LLM Retries** | 1 retry (Turn 1 Step 2; **0** across remaining 255 steps) | 0 |

The inference engine remained faster and more cache-efficient throughout the entire run.

### End-to-End Agentic Execution

| Metric | Mistral 5 Nano | Qwen 3.8 Flash Next |
| :--- | :---: | :---: |
| **Turns / Steps** | **7 turns / 257 steps** (2 compactions) | **3 turns / 47 steps** (0 compactions) |
| **Total Tool Calls** | **305** (`bash` 134, `web_fetch` 44, `read` 38, `job_output` 35) | **56** (`bash` 27, `web_fetch` 18, `read` 1) |
| **Tool Errors** | **30** | 7 |
| **Total Wall Time** | **146.5 min** | **45.3 min** |
| **Turn-3 Outcome** | Spent 75 steps running only an **8/193-image subset** and stopped early (required multiple user follow-ups) | Finished all **193/193 images** with **100% registration** in 31 steps and produced a full comparison table against the baseline |

**Takeaway:** Short-horizon benchmarks (1–3 turns) reward single-step reasoning and code snippets where Mistral 5 Nano excels. In long-horizon, multi-step agentic workflows (30–100+ steps involving SSH debugging, environment setup, and persistent goal tracking), differences in planning efficiency, goal persistence, and Chinese instruction adherence dominate — where **Qwen 3.8 Flash Next** remains substantially stronger.

---

## Quick Start

### 1. Build Engine (`sm_75`)

```bash
make -j$(nproc)
# Produces build/strata-nemochonk
```

### 2. Configure & Run

Copy `strata-nemochonk.example.json` to `strata-nemochonk.json` and update your local GGUF / `mmproj` paths:

```bash
cp strata-nemochonk.example.json strata-nemochonk.json
./run-nemochonk.sh
```

Verify the running server:

```bash
curl -s http://127.0.0.1:8080/health
python3 serve/verify_prod.py
```

---

## License

[MIT](LICENSE)
