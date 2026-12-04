# ds41h native (4x H200), release R8F

![ds41h native R8F vs stock vLLM on 4x H200](https://github.com/Sequester-AG/ds41h/releases/download/R8F/ds41h-r8f-h200.png)

Native C/C++ serving of [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on one
node with **4x H200** (141 GB each, x86_64, `sm_90a`). Replaces `R6`, `R2`/`R3`, and the vLLM-based stack at tag `FPRv1`.

- **Engine.** Each sequence lives on one GPU. Routed experts are sharded across all four GPUs and long prompts prefill
  across all four via context parallelism. Engram n-gram tables (~190 GiB) live in host RAM.
- **Native loop & C++ frontend.** Scheduler, KV manager, block tables, step builders, CUDA-graph decode driver, and
  multi-reactor HTTP/TLS API server (keys, chat templates, tool-call parsers; see
  [frontend_cxx/DEVIATIONS.md](frontend_cxx/DEVIATIONS.md)) all run in C++.
- **Hopper `sm_90a` kernels.** Persistent C1 decoder, sparse-attention indexer, W4A8 routed-expert GEMM1+GEMM2 sustaining
  **3.80 TB/s HBM3e (~90% of real H200 memory bandwidth)**, TMA direct-reduce prefill MoE, FP8 DeepGEMM dense
  projections, and `STACK: 0` NVLink all-gather / reduce-scatter collectives.
- **Precision.** Checkpoint native formats (MXFP4 experts, FP8 dense weights) with dynamic per-block FP8 activations
  (UE8M0 `1x128`) on prefill and high-concurrency decode projections, and BF16 where faster at low/mid batch sizes.

vLLM 0.32.0 launches the engine process; Python remains for start-up, weight loading, and multimodal steps.

## What's new in R8F (since R6)

- **Physical H200 HBM3e ceiling on W4A8 MoE `G1+G2` (`moe_x2.cu`).** Adds `X2_G2_FIXED` FP8 GEMM2, `PTH128` register
  rebalancing (`384×160 + 128×32 = 65,536` exact fit in `k_mx<1>` cutting producer stack `128 → 72 B`; `512×112 + 128×32`
  in `k_mx<2>`), `X2_EARLY_ARR`, `X2_G2_NOINL_HI`, and `X2_GQ8_FAST`. Sustains **3.80 TB/s** across `1.858 GB/layer`
  with **0 spills** across all 96 `QGMMA` loops (`max_abs_diff = 0.0`).
- **Bit-exact `STACK: 0` Hopper PTX-guided NVLink collectives (`comm_c1.cu`).** Scalar `peer_mux4`, `__launch_bounds__(512, 2)`,
  vectorized `__ldg(int2*)` `slotmap` loads, 3-peer parallel `k_rs_cpushl_push` (`-5.1%` @ C128, `-4.8%` @ C256),
  epoch-free `k_ag_push_noep`, fused `k_rtop_agw` + `k_frow_rsl` RS+mHC, and 3-way unrolled `k_embed_hc4` (`-13.3%`).
  Eliminates all local-memory stack frames across all 5 hot comm kernels (`0` diff bytes across 4× H200).
- **C128 & C256 decode at the 600 W TDP ceiling.** Reaches **16.6–17.1K tok/s** (`27.95–28.30 ms/step`) at C128
  (**+16–19% vs R2**) and **23.1–23.6K tok/s** (`41.04–41.31 ms/step`, **100.6 mJ/tok**) at C256 (**+19–21% vs R2**),
  while cutting C64 to **22.76 ms/step** (**+12–16% vs R2**).
- **Fast boot & Pure C99 + Hopper `sm_90a` PTX reference bench.** 4-GPU parallel `mixed_cxx_ltwarm`, direct `.so`
  preloader (`FPR_FAST_SO_LOAD`), and standalone Pure C99 (`libcuda.so`) + hand-written `sm_90a` PTX benchmark in
  [`bench/c_ptx_r8e/`](bench/c_ptx_r8e/).
- **Inherits R6 prefill & production stack.** All-40-layer C++ FP8 dense prefill, 24K TMA direct-reduce W4A8 prefill MoE
  (`0x95`), fast host `TableBuilder::build`, and multi-reactor C++ HTTP/TLS frontend (`69–97K tok/s` prefill, `3.17 s`
  TTFT @ 290K).

## Performance

8K prompts, 2,048 output tokens, thinking off, 600 W, aggregate decode tok/s at *n* concurrent streams (`Cn`).

### Against stock vLLM 0.32.0 at 600 W (estimate)

Stock vLLM 0.32.0 with DSpark (`k=5`) was measured on the same 4x H200 host power-capped at ~200 W and scaled to 600 W
using in-session hardware bandwidth/GEMM ratios (x1.5–2 decode, x2.5–3.5 prefill). `ds41h` R8F is measured at 600 W with
DSpark `k=3`.

| | Stock, ~200 W (meas.) | Stock, 600 W (est.) | ds41h R8F, 600 W | Gain at 600 W |
|---|---:|---:|---:|---:|
| Decode, 1 stream | 300 tok/s | 450–600 tok/s | **607–630 tok/s** (`6.18 ms`) | ~1.05–1.4x |
| Decode, 128 streams | — | doesn't fit | **16.6–17.1K tok/s** (`28.0 ms`) | — |
| Decode, 256 streams | — | doesn't fit | **23.1–23.6K tok/s** (`41.0 ms`) | — |
| Prefill, 8K–128K | 11.2K tok/s | 27–38K tok/s | **69–97K tok/s** | **~2.5–3.0x** |
| KV cache (HBM) | 613K tokens | 613K tokens | **33.0M tokens** | **18x+ (54x raw)** |

### Against prior ds41h releases (measured, 600 W)

| Metric | `FPRv1` (vLLM) | `R2` | `R3` | `R6` | **`R8F`** | Gain vs `R2` |
|---|---:|---:|---:|---:|---:|---:|
| Decode C1 | 530 | 622 | 642 | 601–666 | **607–630** (`6.18 ms`) | ~parity |
| Decode C64 | 6,759 | 9,000–9,115 | 8,964 | 9,836 | **10,217–10,411** (`22.76 ms`) | **+12–16%** |
| Decode C128 | — | 14,325 | 14,405 | 15,824–16,154 | **16,593–17,103** (`27.95–28.30 ms`) | **+16–19%** |
| Decode C256 (window) | 12,203 | 19,462–19,499 | 19,426 | 22,012–22,601 | **23,114–23,576** (`41.04 ms`) | **+19–21%** |
| Decode C256 energy | — | — | — | 107.6 mJ/tok | **100.6 mJ/tok** | — |
| Prefill 8K | 53K | 52K | 57.0K | 69.0–71.0K | **69.0–71.0K** | **+33–37%** |
| Prefill 64K / 128K | 61K | ~65K | 66.4–67.5K | 97.2K / 95.6K | **97.2K / 95.6K** | **+47–50%** |
| First token at 290K | — | 4.71 s | 4.45 s | 3.17 s (`90.2K`) | **3.17 s** (`90.2K`) | **-33% TTFT** |
| HBM KV cache | ~21M | 67.8M | 67.5M | 33.2M | **33.0M** (`0` spill) | Sized for 630K + 24K pf |

Decode ranges for `R8F` span live public TLS `:8000` (`~8,295` prompt tokens, e.g. `23,114 tok/s` / `41.04 ms/step` at
C256, `100.6 mJ/tok`) and private `:8100` (`8,192` prompt tokens, e.g. `17,103 tok/s` at C128, `23,576 tok/s` at C256).
On a 10-minute sustained 85-conversation multi-turn agentic soak (contexts up to 630K tokens), the R6+ prefill/serving
stack completes **2,632 requests** with **0 errors**, **97%+** steady-state prefix-cache hit rate, **3,150–3,740 out/s**
(**42–48 tok/s/req**), **0.84–1.04 s** median TTFT, and **3.5–4.9 GiB** free VRAM per GPU.

## Requirements

- 4x H200 NVL or SXM in one x86_64 node, NVLink between all four. The kernels target exactly four GPUs.
- CUDA 13 driver, g++ >= 13, CMake >= 3.20, [uv](https://docs.astral.sh/uv/), OpenSSL and zlib headers.
- The checkpoint (~480 GB), plus ~195 GiB of host RAM for the Engram tables in `/dev/shm`.

## Build and run

Building runs on the CPU only.

```bash
cp deploy/h200/site.env.example deploy/h200/site.env    # set paths, model, TLS and key locations
source deploy/h200/site.env
bash setup/build-venv.sh                                # vLLM 0.32.0 + patches/
bash deploy/h200/build_native.sh                        # frontend, xgrammar, C++ core, native decode, CUDA extensions, weight cache
cp deploy/h200/endpoint_auth.example.yaml $DS41H_HOME/keys/endpoint_auth.yaml   # add real keys, chmod 600
bash deploy/h200/switch_native.sh                       # start, warm up, health check, watchdog
```

- **Third-party frontend sources.** Place zeromq 4.3.5, oniguruma 6.9.10, libjpeg-turbo 3.2.0 and simdjson 3.12.3 in
  `frontend_cxx/third_party/dl/` before building.
- **`run_native.sh`** serves TLS with API keys (`NATIVE_PRIVATE=1` serves plain HTTP on `127.0.0.1:8100` for local
  benchmarks). Wait for `warm-up done` before sending traffic.
- **Rollback.** `rollback_native.sh` restores the previous configuration; `watchdog.sh` and `mem_guard.sh` invoke it on
  fault (`touch $DS41H_RUN/NO_FALLBACK` pauses them).
- **Required settings.** Served config is `fpr/config/h200_native.env` + `deploy/h200/native.env` (256 seats), with
  `ENG_*_HEAD_PRECAPTURE_PRELOAD=0` and `PHYS_KEEP_GRAPHS=1`.

## Layout

| Path | Contents |
|---|---|
| `fpr/engine/`, `fpr/kernels/` | Model step, attention, indexer; Hopper CUDA kernels and loaders |
| `fpr/core/`, `packages/nd/` | C++ scheduler, KV manager, block tables, engine process, native decode |
| `frontend_cxx/` | Multi-reactor C++ HTTP/TLS API frontend |
| `ds41h/`, `plugins/`, `patches/` | Shared kernels/hooks, vLLM plugins and patches |
| `fpr/config/`, `scripts/`, `deploy/h200/` | Serving configuration, launchers, build, switch/rollback and guards |
| `docs/` | Design, exactness, Engram and `FPRv1` notes |

## Known limits

- Tied to vLLM 0.32.0, CUDA 13 and `sm_90a` on exactly four GPUs per node.
- Image steps run on the Python path.
- Inactive flags in the served configuration may reference kernels not included here.
- Modules with test-like names (`bench2b.py`, `test_comm.py`, `test_mhc.py`, `moe_stream/bench.py`, `commbench.py`,
  `cap_check.py`) are runtime libraries imported by the engine.

## License

Apache 2.0, see [LICENSE](LICENSE). Third-party notices are in [NOTICE](NOTICE) and [LICENSES/](LICENSES). Model
weights have their own license.
