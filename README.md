# ds41h native (4x H200), release R12

![ds41h native R12 vs stock vLLM 0.32.0 on 4x H200](https://github.com/Sequester-AG/ds41h/releases/download/R12/ds41h-r12-h200.png)

Native C/C++ serving of [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on one
node with **4x H200** (141 GB each, x86_64, `sm_90a`). Replaces `R8F`, `R6`, `R2`/`R3`, and the vLLM-based stack at tag
`FPRv1`.

- **Engine.** Each sequence lives on one GPU. Routed experts are sharded across all four GPUs and long prompts prefill
  across all four via context parallelism. Engram n-gram tables (~190 GiB) live in host RAM.
- **Native loop & C++ frontend.** Scheduler, KV manager, block tables, step builders, CUDA-graph decode driver, C++
  piecewise `T`-span CUDA-graph executor, and multi-reactor HTTP/TLS API server (keys, chat templates, tool-call
  parsers; see [frontend_cxx/DEVIATIONS.md](frontend_cxx/DEVIATIONS.md)) all run in C++.
- **Hopper `sm_90a` kernels.** Dual adaptive-`k` (`k ∈ {3, 7}`) persistent C1 megakernels, sparse-attention indexer,
  W4A8 routed-expert GEMM1+GEMM2 sustaining **3.80 TB/s HBM3e (~90% of real H200 memory bandwidth)**, TMA direct-reduce
  prefill MoE (`0x95`), wait-free 128-SM FP8 DeepGEMM dense projections (`dg_fast`), and `STACK: 0` NVLink collectives.
- **Precision.** Checkpoint native formats (MXFP4 experts, FP8 dense weights) with dynamic per-block FP8 activations
  (UE8M0 `1x128`) on prefill and high-concurrency decode projections, and BF16 where faster at low/mid batch sizes —
  100% lossless bit-exact kernels.

vLLM 0.32.0 launches the engine process; Python remains for start-up, weight loading, and multimodal steps.

## What's new in R12 (since R8F & R2)

- **Full adaptive Dynamic-`k` (`k ∈ {3, 7}`) across C1–C256.** Dual 40-layer QGMMA C1 megakernels (`c1mega_s8mc_fp8sh`
  at `k=3` and `c1mega_s8mc_k7` at `k=7`) plus calibrated C++ dynamic-`k` scheduling across all 256 seats drive C1 to
  **727–805 tok/s** (`900` tok/s peak, `7.8 ms/step`, **1.4x vs vLLM 0.32.0**, **+17–29% vs R2**), C64 to
  **13,454–13,601 tok/s** (**+48–51% vs R2**), C128 to **19,229–19,278 tok/s** (**+34–35% vs R2**), and C256 to
  **24,396–24,528 tok/s @ 94.9–96.2 mJ/tok** (**2.01x vs vLLM/FPRv1**, **+25–26% vs R2**).
- **>100K tok/s single-prompt prefill (`32K–128K`).** 32K prefill chunks (`CAP=8192/rank`), dead-tail skip, fused
  SwiGLU+to_local+CP-send, `T`-span `moe_x2`+FP8, zero-copy host inputs, and wait-free optimal **128-SM** DeepGEMM
  dispatch (`dg_fast.h`, removing global mutex contention and GPU 3's 118-SM penalty) reach **77.6–79.4K tok/s** at 8K
  (**+49–53% vs R2**), **101.6–102.7K** at 32K, **102.3–102.8K** at 64K (**+57–58% vs R2**, **3.2x vs vLLM 0.32.0**),
  and **99.7–102.2K** at 128K (**+56–60% vs R2**).
- **Adaptive mixed prefill chunking (`rank_scheduler.cpp`).** Dynamically steps prefill chunk size down to
  `4096`/`2048` rows/rank with guaranteed decode interleaving whenever decode seats are active, slashing mixed C32
  decode ITL under simultaneous `2×64K` prefills from `~325–650 ms` stalls down to **17.0 ms P50 / 75.8 ms P95** while
  keeping pure prefill completely unthrottled (`>102K tok/s`).
- **Native C++ piecewise `T`-span CUDA graphs (`driver.cpp`).** Captures and replays contiguous non-indexer `T`-span
  segments (`5` graph launches + `4` eager `idx` boundaries per step via a persistent per-rank MemPool), cutting host
  launch overhead across mixed steps.
- **39.0M HBM KV cache (`+9.3M` vs R11, `+6.0M` vs R8F, `21x+` vs vLLM 0.32.0).** Shares one `_cxx_emb_tmp` buffer per
  rank across all 136 `onebk` A-views (`ENG_MIXED_CXX_EMB_SHARED=1`, reclaiming `5.55 GB/GPU`) and tightens
  `engine_reserve_bytes=17.8 GB`, yielding **39.0M HBM KV tokens** (`18.4 GB/rank`, `0` spill) with ~6.7–7.5 GiB free
  headroom per GPU.

## Performance

8K prompts, 2,048 output tokens, thinking off, 600 W, aggregate decode tok/s at *n* concurrent streams (`Cn`).

### Against stock vLLM 0.32.0 and R2 at 600 W

Stock vLLM 0.32.0 with DSpark (`k=5`) was measured on the same 4x H200 host power-capped at ~200 W and scaled to 600 W
using in-session hardware bandwidth/GEMM ratios (x1.5–2 decode, x2.5–3.5 prefill). `ds41h` R2 and R12 are measured
directly at 600 W (`R2` with DSpark `k=3`, `R12` with adaptive DSpark `k ∈ {3, 7}`).

| Metric | Stock vLLM 0.32.0 (600 W est.) | `ds41h` R2 (600 W) | **`ds41h` R12 (600 W)** | Gain vs vLLM 0.32.0 | Gain vs `R2` |
|---|---:|---:|---:|---:|---:|
| Decode C1 (1 stream) | 450–600 tok/s (525 mid) | 622 tok/s | **727–805 tok/s** (`900` peak, `7.8 ms`) | **1.4x** | **+17–29%** |
| Decode C64 (8K) | doesn't fit | 9,000–9,115 tok/s | **13,454–13,601 tok/s** | doesn't fit | **+48–51%** |
| Decode C128 (8K) | doesn't fit | 14,325 tok/s | **19,229–19,278 tok/s** | doesn't fit | **+34–35%** |
| Decode C256 (8K) | doesn't fit (`FPRv1`: 12.2K) | 19,462–19,499 tok/s | **24,396–24,528 tok/s** (`94.9 mJ/tok`) | **2.01x** (vs `FPRv1`) | **+25–26%** |
| Prefill 8K | 27–38K tok/s | 52.0K tok/s | **77.6–79.4K tok/s** | **~2.5x** | **+49–53%** |
| Prefill 32K–64K | 27–38K tok/s (32K mid) | ~65.0K tok/s | **101.6–102.8K tok/s** | **3.2x** | **+57–58%** |
| Prefill 128K | 27–38K tok/s | ~64.0K tok/s | **99.7–102.2K tok/s** | **3.2x** | **+56–60%** |
| Mixed C32 ITL (2×64K PF) | stalls | ~325–650 ms | **17.0 ms P50 / 75.8 ms P95** | — | **~19x lower P50** |
| First token at 290K | — | 4.71 s | **3.17 s** (`91.5–94.0K tok/s`) | — | **-33% TTFT** |
| KV cache (HBM) | 613K tokens | 67.8M (38.6M @ 24K pf) | **39.0M tokens** (`0` spill) | **21x+ (63.6x raw)** | Sized for 630K + 32K pf |

### Progression across ds41h releases (measured, 600 W)

| Metric | `FPRv1` (vLLM 0.32) | `R2` | `R3` | `R6` | `R8F` | **`R12`** | Gain vs `R2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode C1 | 530 | 622 | 642 | 601–666 | 607–630 | **727–805** (`900` peak) | **+17–29%** |
| Decode C64 | 6,759 | 9,000–9,115 | 8,964 | 9,836 | 10,217–10,411 | **13,454–13,601** | **+48–51%** |
| Decode C128 | — | 14,325 | 14,405 | 15,824–16,154 | 16,593–17,103 | **19,229–19,278** | **+34–35%** |
| Decode C256 (window) | 12,203 | 19,462–19,499 | 19,426 | 22,012–22,601 | 23,114–23,576 | **24,396–24,528** | **+25–26%** |
| Decode C256 energy | — | — | — | 107.6 mJ/tok | 100.6 mJ/tok | **94.9–96.2 mJ/tok** | — |
| Prefill 8K | 53K | 52K | 57.0K | 69.0–71.0K | 69.0–71.0K | **77.6–79.4K** | **+49–53%** |
| Prefill 64K / 128K | 61K | ~65K | 66.4–67.5K | 97.2K / 95.6K | 97.2K / 95.6K | **102.8K / 102.2K** | **+58–60%** |
| Mixed C32 ITL (2×64K PF) | — | ~325–650 ms | ~325–650 ms | ~325–650 ms | ~325–650 ms | **17.0 ms P50 / 75.8 ms P95** | **~19x lower P50** |
| First token at 290K | — | 4.71 s | 4.45 s | 3.17 s | 3.17 s | **3.17 s** (`91.5–94.0K`) | **-33% TTFT** |
| HBM KV cache | ~21M | 67.8M | 67.5M | 33.2M | 33.0M | **39.0M** (`0` spill) | Sized for 630K + 32K pf |

## Quick demo

Once `switch_native.sh` reports `warm-up done`, R12 exposes a standard OpenAI-compatible HTTPS API on `:8000` (or plain
HTTP on `127.0.0.1:8100` with `NATIVE_PRIVATE=1`):

```bash
# 1. Streaming chat completion (sub-150 ms E2E, dynamic DSpark k in {3,7})
curl -sS https://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v41-flash-h200",
    "messages": [{"role": "user", "content": "Compute (147 * 23) - (89 * 4). Give ONLY the integer."}],
    "temperature": 0, "max_tokens": 256, "stream": true
  }'
# -> 3025  (0.10 s wall, 47 reasoning+output tokens)
```

```python
# 2. 72K-token needle-in-a-haystack in ~1.5 s end-to-end (~102K tok/s prefill)
import time
from openai import OpenAI

client = OpenAI(base_url="https://127.0.0.1:8000/v1", api_key=API_KEY)
filler = "The coastal observatory recorded barometric pressure, tide tables, and salinity readings. "
prompt = filler * 2400 + "\nSECRET PASSCODE: CRIMSON-R12QC-84785.\n" + filler * 2000 + "\nReturn ONLY the passcode."

t0 = time.perf_counter()
r = client.chat.completions.create(
    model="deepseek-v41-flash-h200",
    messages=[{"role": "user", "content": prompt}],
    temperature=0, max_tokens=128,
)
print(r.choices[0].message.content, f"({r.usage.prompt_tokens} tok in {time.perf_counter()-t0:.2f}s)")
# -> CRIMSON-R12QC-84785 (72090 tok in 1.47s)
```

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
- **Required settings.** Served config is `fpr/config/h200_r11_dynk.env` + `deploy/h200/native.env` (256 seats), with
  `ENG_*_HEAD_PRECAPTURE_PRELOAD=0`, `PHYS_KEEP_GRAPHS=1`, `ENG_DG_FAST=1`, `ENG_MIXED_CXX_TGRAPH=1`, and
  `ENG_MIXED_CXX_EMB_SHARED=1`.

## Layout

| Path | Contents |
|---|---|
| `fpr/engine/`, `fpr/kernels/` | Model step, attention, indexer, `dg_fast`, `T`-span CUDA graphs; Hopper CUDA kernels and loaders |
| `fpr/core/`, `packages/nd/` | C++ scheduler (adaptive mixed prefill + dynamic-`k`), KV manager, block tables, engine process, native decode |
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
