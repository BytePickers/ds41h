# ds41h native (4x H200), release R6

![ds41h native R6 vs stock vLLM on 4x H200](https://github.com/Sequester-AG/ds41h/releases/download/R6/ds41h-r6-h200.png)

Native C/C++ serving of [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on one
node with **4x H200** (141 GB each, x86_64, `sm_90a`). Replaces `R2`/`R3` and the vLLM-based stack at tag `FPRv1`.

- **Engine.** Each sequence lives on one GPU. Routed experts are sharded across all four GPUs and long prompts prefill
  across all four via context parallelism. Engram n-gram tables (~190 GiB) live in host RAM.
- **Native loop & C++ frontend.** Scheduler, KV manager, block tables, step builders, CUDA-graph decode driver, and
  multi-reactor HTTP/TLS API server (keys, chat templates, tool-call parsers; see
  [frontend_cxx/DEVIATIONS.md](frontend_cxx/DEVIATIONS.md)) all run in C++.
- **Hopper `sm_90a` kernels.** Persistent C1 decoder, sparse-attention indexer, W4A8/W4A16 routed-expert GEMMs,
  TMA direct-reduce prefill MoE, FP8 DeepGEMM dense projections, and NVLink all-gather / reduce-scatter.
- **Precision.** Checkpoint native formats (MXFP4 experts, FP8 dense weights) with dynamic per-block FP8 activations
  (UE8M0 `1x128`) on prefill and high-concurrency decode projections, and BF16 where faster at low/mid batch sizes.

vLLM 0.32.0 launches the engine process; Python remains for start-up, weight loading, and multimodal steps.

## What's new in R6

- **Coalesced 2-stage `gather_w8` + `moe_x2` GEMM2 PDL + drafter on `moe_x2`.** Quantizes each unique token once into
  L2-resident FP8 and scatters via 128-byte coalesced swizzled stores (`moe_x2.cu`), adds PDL-overlapped W4A16 GEMM2,
  and routes the DSpark drafter MoE through the same extension (`HSD_MOE_X2=1`). Drives C256 decode to the 600 W TDP
  wall (`22.0–22.6K tok/s`, `43.6 ms/step`).
- **C++ all-40-layer FP8 dense prefill & full-M pre-warmed `wo_a`.** Runs FP8 `qkv`, `q_b`, `wo_a`, and `wo_b` natively
  inside `pieces_attn.cpp` with a shared DeepGEMM mutex and full-M init pre-warming (zero mid-step JIT stalls).
- **TMA direct-reduce W4A8 prefill MoE (`0x95`) + FP8 shared expert + 24K prefill chunks.** GEMM2 reduces directly into
  the shared-expert buffer (`pm_rs_cabi.cu`), eliminating a full BF16 slot pass per layer; `PREFILL_CAP=6144` (24K/step
  across 4 GPUs) amortizes MoE weight reads while keeping `>= 3.4 GiB` free VRAM under 630K-context load.
- **Fast host block-table expansion.** L1-resident per-sequence expansion + `memcpy` in `TableBuilder::build`
  (`tables.cpp`) and `MALLOC_MMAP_THRESHOLD_=67108864` cut mixed-step host setup 3.6x.
- **Multi-reactor C++ ingress & native pipeline cleanups.** Sharded epoll HTTP/TLS reactors (`FE_IO_THREADS=4`),
  variable-length AGCE transfers (`FPR_AGCE_VARLEN=1`), async decode migration (`ND_DECODE_MIG=1`), and bucket-aware
  scheduling (`bucket_aware=1`, `backlog_drain_wait_s=10.0`, `mixed_min_decode_steps=10`).

## Performance

8K prompts, 2,048 output tokens, thinking off, 600 W, aggregate decode tok/s at *n* concurrent streams (`Cn`).

### Against stock vLLM 0.32.0 at 600 W (estimate)

Stock vLLM 0.32.0 with DSpark (`k=5`) was measured on the same 4x H200 host power-capped at ~200 W and scaled to 600 W
using in-session hardware bandwidth/GEMM ratios (x1.5–2 decode, x2.5–3.5 prefill). `ds41h` R6 is measured at 600 W with
DSpark `k=3`.

| | Stock, ~200 W (meas.) | Stock, 600 W (est.) | ds41h R6, 600 W | Gain at 600 W |
|---|---:|---:|---:|---:|
| Decode, 1 stream | 300 tok/s | 450–600 tok/s | **601–666 tok/s** | ~1.1–1.4x |
| Decode, 256 streams | — | doesn't fit | **22.0–22.6K tok/s** | — |
| Prefill, 8K–128K | 11.2K tok/s | 27–38K tok/s | **69–97K tok/s** | **~2.5–3.0x** |
| KV cache (HBM) | 613K tokens | 613K tokens | **33.2M tokens** | **18x+ (54x raw)** |

### Against prior ds41h releases (measured, 600 W)

| Metric | `FPRv1` (vLLM) | `R2` | `R3` | **`R6`** | Gain vs `R2` |
|---|---:|---:|---:|---:|---:|
| Decode C1 | 530 | 622 | 642 | **601–666** | ~1.0–1.07x |
| Decode C64 | 6,759 | 9,000–9,115 | 8,964 | **9,836** | **+8–9%** |
| Decode C96 | — | — | 11,523 | **12,966–13,634** | *(+13–18% vs R3)* |
| Decode C128 | — | 14,325 | 14,405 | **15,824–16,154** | **+11–13%** |
| Decode C256 (window) | 12,203 | 19,462–19,499 | 19,426 | **22,012–22,601** | **+13–16%** |
| Prefill 8K | 53K | 52K | 57.0K | **69.0–71.0K** | **+33–37%** |
| Prefill 64K / 128K | 61K | ~65K | 66.4–67.5K | **97.2K / 95.6K** | **+47–50%** |
| First token at 290K | — | 4.71 s | 4.45 s | **3.17 s** (`90.2K`) | **-33% TTFT** |
| Agentic `C80x3` (wall / out/s) | — | — | 28.96 s / 1,061 | **19.44 s / 1,580** | *(+49% out/s vs R3)* |
| HBM KV cache | ~21M | 67.8M | 67.5M | **33.2M** | Sized for 630K + 24K pf |

On a 10-minute sustained 85-conversation multi-turn agentic soak (contexts up to 630K tokens), R6 completes **2,632
requests** with **0 errors**, **97%+** steady-state prefix-cache hit rate, **3,150–3,740 out/s** (**42–48 tok/s/req**),
**0.84–1.04 s** median TTFT, and **3.5–4.9 GiB** free VRAM per GPU.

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
