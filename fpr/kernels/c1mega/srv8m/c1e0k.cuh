// c1e0k.cuh: E0 as its own launch. The SAME c1e0.cuh device code as c1mega's layer 0
// with C1IDX_E0=1 (hooks 2 / 1 / 3: c1e0::e0_push_x, e0_produce, e0_consume), in a 132-CTA kernel of its own: 8 consumer
// warps (c1e0::CTH, named barrier 1) + 1 producer warp, a local ring of NS stages (the half tile's 16,448 B + the NR x rows),
// per-CTA epochs E.tick[c] advanced exactly as layer 0 does. So: the same units (CTA c < 100 = (layer c / 50, half tile
// c % 50) of this GPU), the same k order, the same per-(row, k32) prescales and accumulation order -> the same kv bits on
// every GPU; the same kvcnt arrivals (132 CTAs x 4 GPUs per layer per call) -> layers 1 / 14 (local mode, c1eng.cuh) wait
// for kvcnt[li] >= 528 x e0tick[c] as before. c1mega's layer 0 then has no E0 (Args::eg = 0): a regular layer.
// Launch (c1idx_host.C1Idx.e0_launch): rank r's Engram stream, after e0_prepare's gathers there, joined into rank r's stream
// before its c1mega launch. No intra-GPU co-residency is needed (no CTA waits on another CTA of the same GPU); the peers'
// producers wait for the owner's x push (xcnt), which the owner's launch issues without waiting on anything.
#pragma once
#include "c1e0.cuh"

namespace c1e0k {
// R11: 2-way K-split (200 active CTAs = 2 CTAs/SM, NS=4 -> ~77 KB SMEM <= 114 KB, 16 consumer warps/SM!)
constexpr int NS = 4;                         // ring stages (NS=4 fits 2 CTAs/SM on Hopper 228 KB SMEM)
constexpr int STG = (c1e0::STAGE_BYTES + 127) & ~127;   // stage stride: >= HALF + NRM x XST, a 128-B multiple
static_assert(STG >= c1e0::STAGE_BYTES && STG % 128 == 0 && NS <= 8, "E0K ring");
constexpr int NCW = c1e0::CTH / 32;           // 8 consumer warps (the ring's empty count)
constexpr int THR = c1e0::CTH + 32;           // + the producer warp
constexpr int OB = c1e0::NRM * 128 * 2;       // e0_consume's ob scratch: [NRM][128] bf16
constexpr int SMEM = NS * STG + OB + 2 * NS * 8 + 128;   // (+ 128: base alignment)
constexpr int KHALF = c1e0::NCH / 2;          // 24 chunks per K-half
constexpr int GRID = 2 * c1e0::UNITS;         // 200 CTAs (c = 0..99: kh=0, c = 100..199: kh=1)

__device__ float g_e0_part[2][2][c1e0::UNITS][8][128];   // [par][kh][u][n][row] fp32 partial sums (1.6 MB/GPU)
__device__ unsigned g_e0_arr[2][c1e0::UNITS];            // [par][u] arrival counter (0, 1, 2)

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t a, unsigned n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t a, unsigned b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t par) {
  asm volatile(
      "{\n .reg .pred p;\n LAB_W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_W%=;\n}" ::"r"(a),
      "r"(par)
      : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {   // the weights: streamed once per step
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_last() {    // the x rows: read by the 50 units of their layer
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, unsigned bytes, uint32_t mbar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(mbar), "l"(pol)
      : "memory");
}

// grid GRID (= 200 CTAs, 2 CTAs/SM), THR threads, SMEM dynamic bytes
__global__ void __launch_bounds__(THR, 2) k_e0(const c1e0::E0Args* __restrict__ ep, int rank) {
  extern __shared__ unsigned char sm_[];
  const uint32_t s0 = su32(sm_), base = (s0 + 127u) & ~127u;
  const uint32_t ring = base, obs = base + NS * STG, full = obs + OB, empty = full + 8 * NS;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(sm_ + (obs - s0));
  __shared__ unsigned s_prev;
  const int tid = threadIdx.x, c = blockIdx.x;
  const int u = c < c1e0::UNITS ? c : c - c1e0::UNITS;
  const int kh = c < c1e0::UNITS ? 0 : 1;
  const int li = u / c1e0::UNITS_L, hu = u % c1e0::UNITS_L;
  const int kc0 = kh * KHALF, kc1 = kc0 + KHALF;
  const c1e0::E0Args& E = *ep;
  const unsigned call = E.tick[u] + 1u;
  const unsigned par = call & 1u;
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) mb_init(full + 8 * i, 1), mb_init(empty + 8 * i, NCW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= c1e0::CTH) {   // producer warp: lane 0 streams this half's 24 chunks
    if (tid == c1e0::CTH) {
      const uint64_t pw = pol_first(), px = pol_last();
      const uint8_t* wb = E.wp[li] + (size_t)(25 * rank + (hu >> 1)) * c1e0::TILE_B + (size_t)(hu & 1) * c1e0::HALF;
      const __nv_bfloat16* xs = rank == E.owner ? E.xo[li] : E.xl[rank][li];
      bool xok = rank == E.owner;
      int pend = kc0;
      int stg[8];
      int ss = 0;
      unsigned ph = 0;
      auto xready = [&](bool block) {
        if (xok) return true;
        do {
          xok = (int)(c1e0::ld_rlx_sys(E.xcnt[rank]) - (unsigned)c1e0::NCTA * call) >= 0;
        } while (block && !xok);
        if (xok) {
          c1e0::fence_acq_sys();
          c1e0::fence_proxy_async_global();
        }
        return xok;
      };
      auto issue_x = [&](int upto) {
        for (; pend < upto; ++pend)
          for (int n = 0; n < E.NR; ++n)
            bulk(ring + stg[pend & 7] * STG + c1e0::XO + n * c1e0::XST, xs + (size_t)n * c1e0::KX + pend * c1e0::KC,
                 256u, full + 8 * stg[pend & 7], px);
      };
#pragma unroll 1
      for (int kc = kc0; kc < kc1; ++kc) {
        if (kc - pend >= NS && xready(true)) issue_x(kc - NS + 1);
        const int s = ss;
        mb_wait(empty + 8 * s, ph ^ 1u);
        mb_expect(full + 8 * s, (unsigned)(c1e0::HALF + E.NR * 256));
        if (++ss == NS) ss = 0, ph ^= 1u;
        stg[kc & 7] = s;
        bulk(ring + s * STG, wb + (size_t)kc * E.cstride, (unsigned)c1e0::HALF, full + 8 * s, pw);
        if (xready(false)) issue_x(kc + 1);
      }
      xready(true);
      issue_x(kc1);
    }
    return;
  }
  if (c < c1e0::NCTA) c1e0::e0_push_x(E, rank, c, tid);   // exact 132 CTAs push x & signal xcnt
  const int lane = tid & 31, wv = tid >> 5, g = lane >> 2, t = lane & 3, m = wv >> 2, w4 = wv & 3;
  const bool hasg = g < E.NR;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int s = 0;
  unsigned ph = 0;
#pragma unroll 1
  for (int kc = kc0; kc < kc1; ++kc) {
    mb_wait(full + 8 * s, ph);
    const uint32_t st = ring + s * STG;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t xb[4] = {0u, 0u, 0u, 0u};
      if (hasg)
#pragma unroll
        for (int j = 0; j < 4; ++j) xb[j] = c1e0::lds32(st + c1e0::XO + g * c1e0::XST + (32 * kb + 2 * t + 8 * j) * 2);
      float f[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) f[2 * j] = __uint_as_float(xb[j] << 16), f[2 * j + 1] = __uint_as_float(xb[j] & 0xffff0000u);
      float mx = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(f[i]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      int p = 0;
      if (mx > 0.f) p = 140 - (int)((__float_as_uint(mx) >> 23) & 0xff);
      p = max(-126, min(126, p));
      const float sx = c1e0::pow2f(p);
      const unsigned b0 = c1e0::h2pack(f[0] * sx, f[1] * sx), b1 = c1e0::h2pack(f[2] * sx, f[3] * sx);
      const unsigned b2 = c1e0::h2pack(f[4] * sx, f[5] * sx), b3 = c1e0::h2pack(f[6] * sx, f[7] * sx);
      const int pa = __shfl_sync(0xffffffffu, p, 8 * t), pb = __shfl_sync(0xffffffffu, p, 8 * t + 4);
      const uint4 a = c1e0::lds128(st + kb * 4096 + m * 2048 + w4 * 512 + lane * 16);
      unsigned a0, a1, a2, a3, c0, c1, c2, c3;
      c1e0::cvt_e4m3x4(a.x, a0, a1);
      c1e0::cvt_e4m3x4(a.y, a2, a3);
      c1e0::cvt_e4m3x4(a.z, c0, c1);
      c1e0::cvt_e4m3x4(a.w, c2, c3);
      float tmp[4] = {0.f, 0.f, 0.f, 0.f};
      c1e0::mma16816(tmp, a0, a1, a2, a3, b0, b1);
      c1e0::mma16816(tmp, c0, c1, c2, c3, b2, b3);
      unsigned sb;
      asm volatile("ld.shared.u8 %0, [%1];" : "=r"(sb) : "r"(st + 16384 + 4 * kb + 2 * m + (w4 >> 1)));
      const float sc = __uint_as_float(sb << 23);
      const float ua = c1e0::pow2f(-pa), ub = c1e0::pow2f(-pb);
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[e] = fmaf(tmp[e] * ((e & 1) ? ub : ua), sc, acc[e]);
    }
    __syncwarp();
    if (lane == 0) mb_arrive(empty + 8 * s);
    if (++s == NS) s = 0, ph ^= 1u;
  }
  // Store this half's partial sum; symmetric atomic arrival decides which half combines & posts kvd
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int row = 64 * m + 16 * w4 + g + 8 * (e >> 1), n = 2 * t + (e & 1);
    if (n < c1e0::NRM) g_e0_part[par][kh][u][n][row] = acc[e];
  }
  c1e0::cbar();
  if (tid == 0) {
    __threadfence();
    s_prev = atomicAdd(&g_e0_arr[par][u], 1u);
  }
  c1e0::cbar();
  if (s_prev == 0u) return;   // first half exits immediately (E.tick untouched until both halves done!)
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  // Second half combines both K-halves in exact order (kh0 + kh1), posts kvd to all 4 GPUs, and signals kvcnt
  if (tid == 0) {
    g_e0_arr[par ^ 1u][u] = 0u;
    E.tick[u] = call;
    if (u < c1e0::NCTA - c1e0::UNITS) E.tick[c1e0::UNITS + u] = call;
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int row = 64 * m + 16 * w4 + g + 8 * (e >> 1), n = 2 * t + (e & 1);
    if (n < c1e0::NRM) {
      const float other = g_e0_part[par][kh ^ 1][u][n][row];
      ob[n * 128 + row] = __float2bfloat16_rn(kh == 0 ? (acc[e] + other) : (other + acc[e]));
    }
  }
  c1e0::cbar();
  const int row0 = 256 * (25 * rank + (hu >> 1)) + 128 * (hu & 1);
  for (int idx = tid; idx < c1e0::W * E.NR * 16; idx += c1e0::CTH) {
    const int s2 = idx / (E.NR * 16), n = (idx / 16) % E.NR, q = idx & 15;
    *reinterpret_cast<uint4*>(E.kvd[s2][li] + (size_t)n * c1e0::NO + row0 + 8 * q) =
        reinterpret_cast<const uint4*>(ob)[n * 16 + q];
  }
  c1e0::cbar();
  if (tid == 0) {
    __threadfence_system();
    const unsigned inc = (hu == 0) ? (unsigned)(c1e0::NCTA - c1e0::UNITS_L + 1) : 1u;   // 83 + 49*1 = 132 per GPU per layer
#pragma unroll
    for (int s2 = 0; s2 < c1e0::W; ++s2) c1e0::red_rel_sys(E.kvcnt[s2] + li, inc);
  }
}
}  // namespace c1e0k
