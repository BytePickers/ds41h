// pm_rs_cabi.cu
//
// Three translation units, as the served builds (agrs_pm_rs: moe_route.cu, moe_prefill.cu, pm_rs.cu), each source
// #included UNCHANGED with HOST code added only (device code, hence SASS, as served; gate tests/sass_gate.py):
//   moe_route_ws.cu   moe_route.cu + agrs_pmws_moe_permute (production's permute with the hist from the caller's ws).
//   moe_prefill_ws.cu moe_prefill.cu + agrs_pmws_set_hybrid (its set_hybrid statics, for agrs_pmws_init).
//   this file         agrs/pm_rs.cu (the RSF kernels k_pm_prep / k_pm_combine / k_pm_combine_push, pm_layer_impl, its
//                     bindings: PYBIND11_MODULE renamed to pm_rs_bind by push_macro, called from this module's init) +
//                     the C ABI + its pybind callers.
// (One combined TU compiled moe_count_kernel and moe_gemm2_bs_kernel<0> to different SASS: not used.)
// pm_core: pm_layer_impl's statements in order with every buffer from the caller's workspace (pm_rs_ws.cu's layout +
// hist; xp and slot share one region, as the caching allocator reuses xp's block for slot), launched on Args.stream:
// torch's current stream is set to it for the call (CUDAStreamGuard over getStreamFromExternal: thread-local), so
// production's launch_pdl and at::mm_out (cuBLAS) use it. No allocation, no host sync, no event, no device change.
// Errors -> FPR_E_* (exceptions caught at the boundary).
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "fpr_cabi.h"
#include "pm_rs_cabi.h"
// the shared-expert GEMMs through fpr_lt, which lives in pm_rs_lt.cpp (host TU of this .so: cudafe++ cannot
// compile fpr_lt.h); host code only, device code / SASS unchanged
void agrs_lt_mm(at::Tensor& y, const at::Tensor& a, const at::Tensor& w, const char* site);
void agrs_dg_init_ops();
void agrs_dg_set_lock(int64_t lock_fn, int64_t unlock_fn);
bool agrs_dg_fp8_has_fast(int64_t m, int64_t n, int64_t k, int64_t y_ld, int64_t xs_s1);
bool agrs_dg_fp8_mm(at::Tensor& y, const at::Tensor& xq, const at::Tensor& xs, const at::Tensor& wq,
                    const at::Tensor& ws, int dev, cudaStream_t stream, bool allow_build = false);

#pragma push_macro("PYBIND11_MODULE")
#undef PYBIND11_MODULE
#define PYBIND11_MODULE(name, variable) static void pm_rs_bind(pybind11::module_& variable)
#include "pm_rs.cu"
#pragma pop_macro("PYBIND11_MODULE")

#if __has_include("agrs_pmws_md5.h")
#include "agrs_pmws_md5.h"   // written by agrs_pmws_cabi.sync_sources into build/pmc_src: md5 of the sources of this build
#endif
#ifndef AGRS_PMWS_SRC_MD5
#define AGRS_PMWS_SRC_MD5 "unset"
#endif

// host shims in the production TUs (moe_route_ws.cu / moe_prefill_ws.cu)
int64_t agrs_pmws_hist_ints(int64_t R, int64_t E);
int agrs_pmws_moe_permute(const int* topk_ids, const float* topk_w, int R, int K, int64_t E, int* meta, float* perm_w, int* hist);
void agrs_pmws_set_hybrid(int64_t split, int64_t engine);
void ds41h_act_quant_perm(torch::Tensor x, torch::Tensor pos_of, int64_t K, torch::Tensor xq, torch::Tensor xs);
void ds41h_h_quant(torch::Tensor h, torch::Tensor nrows, torch::Tensor hq, torch::Tensor hs, c10::optional<torch::Tensor> hs_idx);

namespace {
constexpr int64_t C_ALIGN = 4096;
constexpr int C_MAXDEV = 32;
constexpr int64_t C_MAX_E = 1024;   // production's MAX_EXPERTS (moe_route.cu) = MAX_E (moe_prefill.cu)
inline int64_t c_up(int64_t v) { return (v + C_ALIGN - 1) / C_ALIGN * C_ALIGN; }

// R5/R6 opt-in W4A8 prefill MoE + direct-reduce (0x95) + FP8 shared expert inside pm_core
// (keeps C++ mixed_cxx + AGRS_RSF fused RS + zero dynamic allocs)
bool pm_w4a8_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FPR_PM_W4A8");
    return e && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}
int64_t pm_w4a8_min_t() {
  static const int64_t v = []() -> int64_t {
    const char* e = std::getenv("FPR_PM_W4A8_MIN_T");
    return e && e[0] ? std::strtoll(e, nullptr, 0) : 256;
  }();
  return v;
}
int64_t pm_w4a8_variant() {
  static const int64_t v = []() -> int64_t {
    const char* e = std::getenv("FPR_PM_W4A8_V");
    return e && e[0] ? std::strtoll(e, nullptr, 0) : 0x75;
  }();
  return v;
}
bool pm_w4a8_is_direct() {
  const int b2 = int((pm_w4a8_variant() >> 4) & 15);
  return b2 == 9 || b2 == 10;
}
bool pm_sh_fp8_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FPR_PM_SH_FP8");
    return e && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}
int64_t pm_sh_fp8_min_t() {
  static const int64_t v = []() -> int64_t {
    const char* e = std::getenv("FPR_PM_SH_FP8_MIN_T");
    return e && e[0] ? std::strtoll(e, nullptr, 0) : 4096;
  }();
  return v;
}

// R6: registered FP8 shared-expert weights keyed by sw13 bf16 pointer (populated once at engine init)
struct ShFp8Entry {
  const void* sw13_key;
  const void* w13_q;
  const void* w13_s;
  int64_t n13, kp13;
  int64_t ws13_sz[2], ws13_st[2];
  const void* w2_q;
  const void* w2_s;
  int64_t n2, kp2;
  int64_t ws2_sz[2], ws2_st[2];
};
constexpr int C_MAX_SH_FP8 = 256;
ShFp8Entry g_sh_fp8[C_MAX_SH_FP8];
std::atomic<int> g_sh_fp8_n{0};

const ShFp8Entry* find_sh_fp8(const void* sw13_ptr) {
  const int n = g_sh_fp8_n.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    if (g_sh_fp8[i].sw13_key == sw13_ptr) return &g_sh_fp8[i];
  }
  return nullptr;
}

// R6: UE8M0 1x128 FP8 activation quantizer for DeepGEMM 1D2D (matches ds41h/kernels/fp8_linear.cu act_quant_128)
__device__ __forceinline__ __nv_bfloat162 pm_as_bf162(unsigned u) { return *reinterpret_cast<__nv_bfloat162*>(&u); }
__device__ __forceinline__ unsigned pm_as_u32(__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); }
__device__ __forceinline__ unsigned pm_e4m3x2_bf162(unsigned w) {
  return e4m3x2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

__global__ void __launch_bounds__(1024) k_pm_act_quant_128(const __nv_bfloat16* __restrict__ x, long ldx, int K, int KP,
                                                           uint8_t* __restrict__ q, float* __restrict__ s, int MA) {
  const int row = blockIdx.x;
  const int kb = threadIdx.x / 8;
  const int sub = threadIdx.x % 8;
  const bool valid = kb < KP / 128;
  const int col = kb * 128 + sub * 16;
  uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
  if (valid && col < K) {
    const uint4* p = reinterpret_cast<const uint4*>(x + long(row) * ldx + col);
    v0 = __ldg(p);
    v1 = __ldg(p + 1);
  }
  unsigned w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  __nv_bfloat162 m2 = __habs2(pm_as_bf162(w[0]));
#pragma unroll
  for (int i = 1; i < 8; ++i) m2 = __hmax2(m2, __habs2(pm_as_bf162(w[i])));
  float amax = fmaxf(__low2float(m2), __high2float(m2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  const int e = quant_exp(amax, AMAX_FLOOR);
  const float scale = pow2(e);
  const float inv = pow2(-e);
  const __nv_bfloat162 inv2 = __floats2bfloat162_rn(inv, inv);
  unsigned o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned a = pm_as_u32(__hmul2(pm_as_bf162(w[2 * i]), inv2));
    const unsigned b = pm_as_u32(__hmul2(pm_as_bf162(w[2 * i + 1]), inv2));
    o[i] = pm_e4m3x2_bf162(a) | (pm_e4m3x2_bf162(b) << 16);
  }
  if (valid) {
    *reinterpret_cast<uint4*>(q + long(row) * KP + col) = make_uint4(o[0], o[1], o[2], o[3]);
    if (sub == 0) s[long(kb) * MA + row] = scale;
  }
}

// R12: Fused clamped SwiGLU + UE8M0 1x128 FP8 quant for prefill shared expert sh2 (eliminates hv BF16 HBM round-trip)
__global__ void __launch_bounds__(1024) k_pm_swiglu_quant_128(const __nv_bfloat16* __restrict__ gu, int Is, int KP,
                                                              uint8_t* __restrict__ q, float* __restrict__ s, int MA) {
  const int row = blockIdx.x;
  const int kb = threadIdx.x / 8;
  const int sub = threadIdx.x % 8;
  const bool valid = kb < KP / 128;
  const int col = kb * 128 + sub * 16;
  unsigned w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  if (valid && col < Is) {
    const uint4* gp = reinterpret_cast<const uint4*>(gu + long(row) * 2 * Is + col);
    const uint4* up = reinterpret_cast<const uint4*>(gu + long(row) * 2 * Is + Is + col);
    const uint4 g0 = __ldg(gp), g1 = __ldg(gp + 1);
    const uint4 u0 = __ldg(up), u1 = __ldg(up + 1);
    const unsigned gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const unsigned uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 gf = __bfloat1622float2(pm_as_bf162(gw[i]));
      const float2 uf = __bfloat1622float2(pm_as_bf162(uw[i]));
      const float ga = fminf(gf.x, 10.f), gb = fminf(gf.y, 10.f);
      const float ua = fminf(fmaxf(uf.x, -10.f), 10.f), ub = fminf(fmaxf(uf.y, -10.f), 10.f);
      w[i] = pm_as_u32(__floats2bfloat162_rn(ga / (1.f + __expf(-ga)) * ua, gb / (1.f + __expf(-gb)) * ub));
    }
  }
  __nv_bfloat162 m2 = __habs2(pm_as_bf162(w[0]));
#pragma unroll
  for (int i = 1; i < 8; ++i) m2 = __hmax2(m2, __habs2(pm_as_bf162(w[i])));
  float amax = fmaxf(__low2float(m2), __high2float(m2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  const int e = quant_exp(amax, AMAX_FLOOR);
  const float scale = pow2(e);
  const float inv = pow2(-e);
  const __nv_bfloat162 inv2 = __floats2bfloat162_rn(inv, inv);
  unsigned o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned a = pm_as_u32(__hmul2(pm_as_bf162(w[2 * i]), inv2));
    const unsigned b = pm_as_u32(__hmul2(pm_as_bf162(w[2 * i + 1]), inv2));
    o[i] = pm_e4m3x2_bf162(a) | (pm_e4m3x2_bf162(b) << 16);
  }
  if (valid) {
    *reinterpret_cast<uint4*>(q + long(row) * KP + col) = make_uint4(o[0], o[1], o[2], o[3]);
    if (sub == 0) s[long(kb) * MA + row] = scale;
  }
}

// R6: direct RS push for W4A8 0x95/0xA5 (v2=9/10 already reduced shared + routed into src [T, H])
__global__ void __launch_bounds__(256) k_pm_push_direct(const __nv_bfloat16* __restrict__ src, int H, RsPeers rp,
                                                        const int* __restrict__ nv, int W, int R, int compact, int rank,
                                                        unsigned* __restrict__ epoch) {
  if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(epoch, 1u);
  const int per_row = H / 8;
  const int nc = gridDim.x / W;
  const int q = (rank + 1 + int(blockIdx.x) / nc) % W, b = int(blockIdx.x) % nc;
  const long nq = (int(blockIdx.x) < nc * W) ? long(R) * per_row : 0;
  for (long j = long(b) * blockDim.x + threadIdx.x; j < nq; j += long(nc) * blockDim.x) {
    const int i = int(j / per_row), c = int(j % per_row) * 8;
    __nv_bfloat16* out = rp.buf[q] + (size_t(rank) * R + i) * H + c;
    if (i >= nv[q]) {
      *reinterpret_cast<uint4*>(out) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    int t = q * R + i;
    if (compact) {
      t = i;
      for (int k = 0; k < q; ++k) t += nv[k];
    }
    *reinterpret_cast<uint4*>(out) = __ldg(reinterpret_cast<const uint4*>(src + size_t(t) * H + c));
  }
  agrs_fence_sys();
  __syncthreads();
  if (threadIdx.x < W) agrs_red_release_sys(rp.flag[threadIdx.x], 1u);
}

__global__ void __launch_bounds__(256) k_pm_copy_direct(const __nv_bfloat16* __restrict__ src, int H,
                                                        __nv_bfloat16* __restrict__ out, const int* __restrict__ nv,
                                                        int W, int R, int compact) {
  const int per_row = H / 8;
  const long idx = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= long(W) * R * per_row) return;
  const int p = int(idx / per_row), c = int(idx % per_row) * 8;
  const int q = p / R, i = p - q * R;
  if (i >= nv[q]) {
    *reinterpret_cast<uint4*>(out + size_t(p) * H + c) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  int t = p;
  if (compact) {
    t = i;
    for (int k = 0; k < q; ++k) t += nv[k];
  }
  *reinterpret_cast<uint4*>(out + size_t(p) * H + c) = __ldg(reinterpret_cast<const uint4*>(src + size_t(t) * H + c));
}

struct CLayout {
  int64_t x = 0, h = 0, xs = 0, ids = 0, tw = 0, pw = 0, meta = 0, hist = 0, xsc = 0, hq = 0, hs = 0, bytes = 0;
};

CLayout c_layout(int64_t T, int64_t H, int64_t E, int64_t I) {
  const int64_t RR = T * KTOP;
  CLayout L;
  int64_t o = 0;
  L.x = o;    o = c_up(o + T * H * 2);                              // x [T, H] bf16 (compact gather)
  L.h = o;    o = c_up(o + RR * I * 2);                             // h [RR, I] bf16
  if (pm_w4a8_enabled() && pm_w4a8_is_direct()) {
    // 0x95/0xA5 direct-reduce needs no BF16 slot [RR, H] buffer: xq [RR, H] u8 is half the size!
    // Keep enough bytes for W4A16 fallback when T < pm_w4a8_min_t().
    const int64_t xs_w4a8 = RR * H;
    const int64_t xs_fb = std::min<int64_t>(T, pm_w4a8_min_t()) * KTOP * H * 2;
    L.xs = o; o = c_up(o + std::max(xs_w4a8, xs_fb));
  } else {
    L.xs = o; o = c_up(o + RR * H * 2);                             // xp / xq, then slot [RR, H] bf16
  }
  L.ids = o;  o = c_up(o + T * KTOP * 4);                           // ids [T, 6] i32
  L.tw = o;   o = c_up(o + T * KTOP * 4);                           // tw [T, 6] f32
  L.pw = o;   o = c_up(o + RR * 4);                                 // perm_w [RR] f32
  L.meta = o; o = c_up(o + ds41h_moe_meta_size(E, RR) * 4);         // meta i32
  L.hist = o; o = c_up(o + agrs_pmws_hist_ints(RR, E) * 4);         // moe_permute's hist [G E] i32
  if (pm_w4a8_enabled()) {
    L.xsc = o; o = c_up(o + T * 4);                                 // xs [T] f32
    L.hq = o;  o = c_up(o + RR * I);                                // hq [RR, I] u8 (e4m3)
    L.hs = o;  o = c_up(o + RR * 4);                                // hs [RR] f32 (slot or routed-row order)
  }
  L.bytes = o;
  return L;
}

// init state: written by agrs_pmws_init only (rule 4: settings made at init, identical for all devices)
std::atomic<uint32_t> g_init_mask{0};
std::atomic<int> g_init_set{0};
int64_t g_init_split = 0, g_init_engine = 0, g_init_swiglu = 0;

at::Tensor view(const void* p, at::IntArrayRef sizes, at::ScalarType dt, int dev) {
  const at::Device d(at::kCUDA, static_cast<c10::DeviceIndex>(dev));
  return at::for_blob(const_cast<void*>(p), sizes).options(at::TensorOptions().dtype(dt).device(d)).target_device(d).make_tensor();
}

int64_t layer_T(const AgrsPmwsLayerArgs* a) { return a->padded ? a->W * a->R : a->vcount; }

int pm_core(const AgrsPmwsLayerArgs* a, bool rs) {
  if (a == nullptr) return FPR_E_ARG;
  const int dev = a->call.device;
  if (dev < 0 || dev >= C_MAXDEV) return FPR_E_ARG;
  if (!(g_init_mask.load() & (1u << dev)) || g_swiglu == nullptr) return FPR_E_INIT;
  const int64_t W = a->W, R = a->R, H = a->H, E = a->E, I = a->I, Is = a->Is;
  if (W < 1 || W > AGRS_PMWS_MAXW || R < 1 || H < 8 || H % 8 || Is < 8 || Is % 8 || E < 1 || I < 1) return FPR_E_ARG;
  if (E > C_MAX_E) return FPR_E_SHAPE;
  const int64_t Tall = W * R, T = layer_T(a);
  if (T < 1 || T > Tall || a->scratch_rows < T) return FPR_E_ARG;
  const int v1 = int(a->variant & 15), v2 = int((a->variant >> 4) & 15);
  if ((a->variant & ~int64_t(0xff)) || !(v1 == 9 || v1 == 10 || v1 == 11 || v1 == 12) || v2 < 11 || v2 > 15) return FPR_E_SHAPE;
  if (!a->fall || !a->gr || !a->nv || !a->w13 || !a->s13 || !a->w2 || !a->s2 || !a->sw13 || !a->sw2 || !a->gu || !a->hsh ||
      !a->sh || !a->ws)
    return FPR_E_ARG;
  RsPeers rp{};
  if (rs) {
    if (a->grid < W || a->grid % W || a->grid > 65535 || a->call.rank < 0 || a->call.rank >= W || a->epoch == nullptr) return FPR_E_ARG;
    for (int q = 0; q < W; ++q) {
      if (a->rs_buf[q] == nullptr || a->rs_flag[q] == nullptr) return FPR_E_ARG;
      rp.buf[q] = reinterpret_cast<__nv_bfloat16*>(a->rs_buf[q]);
      rp.flag[q] = reinterpret_cast<unsigned*>(a->rs_flag[q]);
    }
  } else if (a->part == nullptr) {
    return FPR_E_ARG;
  }
  const CLayout L = c_layout(T, H, E, I);
  if (a->ws_bytes < L.bytes) return FPR_E_WS;
  if (reinterpret_cast<uintptr_t>(a->ws) % 512) return FPR_E_ARG;
  try {
    const c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal(a->call.stream, static_cast<c10::DeviceIndex>(dev)));
    const cudaStream_t stream = a->call.stream;
    uint8_t* base = static_cast<uint8_t*>(a->ws);
    const int Wi = int(W);
    int* ids = reinterpret_cast<int*>(base + L.ids);
    float* tw = reinterpret_cast<float*>(base + L.tw);
    void* xptr = a->padded ? const_cast<void*>(a->fall) : static_cast<void*>(base + L.x);
    k_pm_prep<<<unsigned(T), 128, 0, stream>>>(reinterpret_cast<const uint4*>(a->fall), a->gr, a->nv, Wi, int(R), int(H / 8),
                                               a->padded ? 0 : 1, a->padded ? nullptr : reinterpret_cast<uint4*>(base + L.x), ids, tw);
    if (cudaGetLastError() != cudaSuccess) return FPR_E_CUDA;
    // shared expert slice (R6: opt-in FP8 DeepGEMM when FPR_PM_SH_FP8=1 and T >= min_t and T % 4 == 0; else BF16 fpr_lt)
    const at::Tensor x = view(xptr, {T, H}, at::kBFloat16, dev);
    at::Tensor guv = view(a->gu, {T, 2 * Is}, at::kBFloat16, dev), hv = view(a->hsh, {T, Is}, at::kBFloat16, dev),
               shv = view(a->sh, {T, H}, at::kBFloat16, dev);
    const ShFp8Entry* she = (pm_sh_fp8_enabled() && T >= pm_sh_fp8_min_t() && (H % 16 == 0) && (Is % 16 == 0))
                                ? find_sh_fp8(a->sw13)
                                : nullptr;
    if (she != nullptr) {
      const int64_t ma_chk = (T + 3) / 4 * 4;
      if (!agrs_dg_fp8_has_fast(T, she->n13, she->kp13, 2 * Is, ma_chk) ||
          !agrs_dg_fp8_has_fast(T, she->n2, she->kp2, H, ma_chk)) {
        she = nullptr;  // oddball T not in dg_fast -> use pre-warmed cuBLAS BF16 (never JIT DeepGEMM mid-collective)
      }
    }
    if (she != nullptr) {
      const int64_t MA = (T + 3) / 4 * 4;
      const auto d_dev = at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(dev));
      // sh13: quantize x [T, H] -> e4m3 [T, kp13] + MN-major scales [T, kp13/128] inside base + L.xs (free until routed)
      uint8_t* xq13_p = base + L.xs;
      float* xs13_p = reinterpret_cast<float*>(base + L.xs + c_up(T * she->kp13));
      const int th13 = int(((she->kp13 / 128) * 8 + 31) / 32 * 32);
      k_pm_act_quant_128<<<unsigned(T), unsigned(th13), 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(xptr), long(H), int(H), int(she->kp13), xq13_p, xs13_p, int(MA));
      if (cudaGetLastError() != cudaSuccess) return FPR_E_CUDA;
      at::Tensor xq13 = at::for_blob(xq13_p, {T, she->kp13}).options(at::TensorOptions().dtype(at::kFloat8_e4m3fn).device(d_dev)).target_device(d_dev).make_tensor();
      at::Tensor xs13 = at::for_blob(xs13_p, {T, she->kp13 / 128}).strides({1, MA}).options(at::TensorOptions().dtype(at::kFloat).device(d_dev)).target_device(d_dev).make_tensor();
      at::Tensor w13q = at::for_blob(const_cast<void*>(she->w13_q), {she->n13, she->kp13}).options(at::TensorOptions().dtype(at::kFloat8_e4m3fn).device(d_dev)).target_device(d_dev).make_tensor();
      at::Tensor w13s = at::for_blob(const_cast<void*>(she->w13_s), {she->ws13_sz[0], she->ws13_sz[1]}).strides({she->ws13_st[0], she->ws13_st[1]}).options(at::TensorOptions().dtype(at::kFloat).device(d_dev)).target_device(d_dev).make_tensor();
      if (!agrs_dg_fp8_mm(guv, xq13, xs13, w13q, w13s, dev, stream)) return FPR_E_INIT;
      // R12: fused SwiGLU + 1x128 FP8 quant directly from guv -> hq2, hs2 (skips hv BF16 HBM round-trip)
      uint8_t* hq2_p = base + L.xs;
      float* hs2_p = reinterpret_cast<float*>(base + L.xs + c_up(T * she->kp2));
      const int th2 = int(((she->kp2 / 128) * 8 + 31) / 32 * 32);
      k_pm_swiglu_quant_128<<<unsigned(T), unsigned(th2), 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(a->gu), int(Is), int(she->kp2), hq2_p, hs2_p, int(MA));
      if (cudaGetLastError() != cudaSuccess) return FPR_E_CUDA;
      at::Tensor hq2 = at::for_blob(hq2_p, {T, she->kp2}).options(at::TensorOptions().dtype(at::kFloat8_e4m3fn).device(d_dev)).target_device(d_dev).make_tensor();
      at::Tensor hs2 = at::for_blob(hs2_p, {T, she->kp2 / 128}).strides({1, MA}).options(at::TensorOptions().dtype(at::kFloat).device(d_dev)).target_device(d_dev).make_tensor();
      at::Tensor w2q = at::for_blob(const_cast<void*>(she->w2_q), {she->n2, she->kp2}).options(at::TensorOptions().dtype(at::kFloat8_e4m3fn).device(d_dev)).target_device(d_dev).make_tensor();
      at::Tensor w2s = at::for_blob(const_cast<void*>(she->w2_s), {she->ws2_sz[0], she->ws2_sz[1]}).strides({she->ws2_st[0], she->ws2_st[1]}).options(at::TensorOptions().dtype(at::kFloat).device(d_dev)).target_device(d_dev).make_tensor();
      if (!agrs_dg_fp8_mm(shv, hq2, hs2, w2q, w2s, dev, stream)) return FPR_E_INIT;
    } else {
      const at::Tensor sw13 = view(a->sw13, {2 * Is, H}, at::kBFloat16, dev), sw2 = view(a->sw2, {H, Is}, at::kBFloat16, dev);
      agrs_lt_mm(guv, x, sw13, "agrs_cabi_sh_gu");   // = at::mm_out(guv, x, sw13.t()) through fpr_lt
      g_swiglu(guv.data_ptr(), hv.data_ptr(), int(T), int(Is), stream);
      if (cudaGetLastError() != cudaSuccess) return FPR_E_CUDA;
      agrs_lt_mm(shv, hv, sw2, "agrs_cabi_sh_down");   // = at::mm_out(shv, hv, sw2.t())
    }
    // routed experts (= ds41h_moe_forward's W4A16 or W4A8 path)
    const int64_t RR = T * KTOP;
    int* meta = reinterpret_cast<int*>(base + L.meta);
    float* perm_w = reinterpret_cast<float*>(base + L.pw);
    if (agrs_pmws_moe_permute(ids, tw, int(RR), KTOP, E, meta, perm_w, reinterpret_cast<int*>(base + L.hist)) != 0) return FPR_E_SHAPE;
    const int64_t t0 = 2 * (E + 1) + META_CTR_PM;
    const at::Tensor metat = view(meta, {ds41h_moe_meta_size(E, RR)}, at::kInt, dev), pwt = view(perm_w, {RR}, at::kFloat, dev);
    const at::Tensor w13 = view(a->w13, {E, 2 * I, H / 2}, at::kByte, dev), s13 = view(a->s13, {E, 2 * I, H / 32}, at::kByte, dev);
    const at::Tensor w2 = view(a->w2, {E, H, I / 2}, at::kByte, dev), s2 = view(a->s2, {E, H, I / 32}, at::kByte, dev);
    at::Tensor h = view(base + L.h, {RR, I}, at::kBFloat16, dev);
    const bool use_w4a8 = pm_w4a8_enabled() && T >= pm_w4a8_min_t();
    const float* comb_scale = tw;
    bool direct_red = false;
    if (use_w4a8) {
      const int64_t v8 = pm_w4a8_variant();
      const int b1 = int(v8 & 15), b2 = int((v8 >> 4) & 15);
      if ((v8 & ~int64_t(0xff)) || !(b1 == 5 || b1 == 6) ||
          !(b2 == 1 || b2 == 2 || b2 == 3 || b2 == 4 || b2 == 7 || b2 == 8 || b2 == 9 || b2 == 10))
        return FPR_E_SHAPE;
      {
        at::Tensor xq = view(base + L.xs, {RR, H}, at::kByte, dev);
        at::Tensor xsc = view(base + L.xsc, {T}, at::kFloat, dev);
        ds41h_act_quant_perm(x, metat.narrow(0, t0 + 2 * RR, RR), KTOP, xq, xsc);
        ds41h_moe_gemm(1, xq, xsc, w13, s13, metat, pwt, RR, b1, a->limit, h);
      }
      at::Tensor hq = view(base + L.hq, {RR, I}, at::kByte, dev);
      at::Tensor hs = view(base + L.hs, {RR}, at::kFloat, dev);
      if (b2 == 9 || b2 == 10) {
        // R6: TMA direct-reduce (0x95/0xA5): hs in routed-row order, GEMM2 reduces directly into shv [T, H] (already holds shared!)
        ds41h_h_quant(h, metat.narrow(0, E, 1), hq, hs, c10::nullopt);
        ds41h_moe_gemm(2, hq, hs, w2, s2, metat, pwt, RR, b2, a->limit, shv);
        direct_red = true;
      } else {
        ds41h_h_quant(h, metat.narrow(0, E, 1), hq, hs, metat.narrow(0, t0 + RR, RR));
        at::Tensor slot = view(base + L.xs, {RR, H}, at::kBFloat16, dev);
        ds41h_moe_gemm(2, hq, hs, w2, s2, metat, pwt, RR, b2, a->limit, slot);
        comb_scale = hs.data_ptr<float>();
      }
    } else {
      {
        at::Tensor xp = view(base + L.xs, {RR, H}, at::kBFloat16, dev);
        ds41h_act_perm16(x, metat.narrow(0, t0 + 2 * RR, RR), KTOP, xp);
        ds41h_moe_gemm(1, xp, pwt, w13, s13, metat, pwt, RR, v1, a->limit, h);
      }
      at::Tensor slot = view(base + L.xs, {RR, H}, at::kBFloat16, dev);   // xp's region (GEMM1 has read it, stream order)
      ds41h_moe_gemm(2, h, pwt, w2, s2, metat, pwt, RR, v2, a->limit, slot);
    }
    if (direct_red) {
      const __nv_bfloat16* src_ptr = reinterpret_cast<const __nv_bfloat16*>(shv.data_ptr());
      if (rs) {
        k_pm_push_direct<<<unsigned(a->grid), 256, 0, stream>>>(src_ptr, int(H), rp, a->nv, Wi, int(R), a->padded ? 0 : 1,
                                                                a->call.rank, reinterpret_cast<unsigned*>(a->epoch));
      } else {
        const long n = long(Tall) * (H / 8);
        k_pm_copy_direct<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
            src_ptr, int(H), reinterpret_cast<__nv_bfloat16*>(a->part), a->nv, Wi, int(R), a->padded ? 0 : 1);
      }
    } else {
      const __nv_bfloat16* slot_ptr = reinterpret_cast<const __nv_bfloat16*>(base + L.xs);
      if (rs) {
        k_pm_combine_push<<<unsigned(a->grid), 256, 0, stream>>>(slot_ptr, ids, KTOP,
                                                               int(H), int(E), comb_scale, reinterpret_cast<const __nv_bfloat16*>(shv.data_ptr()),
                                                               rp, a->nv, Wi, int(R), a->padded ? 0 : 1, a->call.rank,
                                                               reinterpret_cast<unsigned*>(a->epoch));
      } else {
        const long n = long(Tall) * (H / 8);
        k_pm_combine<<<unsigned((n + 255) / 256), 256, 0, stream>>>(slot_ptr, ids, KTOP,
                                                                   int(H), int(E), comb_scale, reinterpret_cast<const __nv_bfloat16*>(shv.data_ptr()),
                                                                   reinterpret_cast<__nv_bfloat16*>(a->part), a->nv, Wi, int(R),
                                                                   a->padded ? 0 : 1);
      }
    }
    if (cudaGetLastError() != cudaSuccess) return FPR_E_CUDA;
  } catch (const std::exception&) {
    return FPR_E_ARG;   // a production TORCH_CHECK (shape / dtype) or launch_pdl failure
  }
  return FPR_OK;
}
}  // namespace

extern "C" {

int64_t agrs_pmws_ws_bytes_for(int64_t T, int64_t H, int64_t E, int64_t I) {
  if (T < 1 || H < 8 || E < 1 || E > C_MAX_E || I < 1) return FPR_E_ARG;
  return c_layout(T, H, E, I).bytes;
}

int64_t agrs_pmws_layer_ws_bytes(const void* p) {
  const auto* a = static_cast<const AgrsPmwsLayerArgs*>(p);
  if (a == nullptr) return FPR_E_ARG;
  return agrs_pmws_ws_bytes_for(layer_T(a), a->H, a->E, a->I);
}

int agrs_pmws_init(const void* p) {
  const auto* a = static_cast<const AgrsPmwsInitArgs*>(p);
  if (a == nullptr || a->device < 0 || a->device >= C_MAXDEV || a->swiglu_fn == 0 || a->hybrid_split < 0) return FPR_E_ARG;
  int expect = 0;
  if (g_init_set.compare_exchange_strong(expect, 1)) {   // first init in the process: take the settings
    g_init_split = a->hybrid_split;
    g_init_engine = a->hybrid_engine;
    g_init_swiglu = a->swiglu_fn;
    agrs_pmws_set_hybrid(a->hybrid_split, a->hybrid_engine);
    pm_set_swiglu(a->swiglu_fn);
    g_init_set.store(2);
  } else {
    while (g_init_set.load() != 2) {
    }
    if (a->hybrid_split != g_init_split || a->hybrid_engine != g_init_engine || a->swiglu_fn != g_init_swiglu) return FPR_E_ARG;
  }
  g_init_mask.fetch_or(1u << a->device);
  return FPR_OK;
}

int agrs_pmws_init_thread(const void* p) {
  const auto* a = static_cast<const AgrsPmwsThreadArgs*>(p);
  if (a == nullptr || a->call.device < 0 || a->call.device >= C_MAXDEV || a->ws == nullptr) return FPR_E_ARG;
  if (a->ws_bytes < 3 * 64 * 128 * 2) return FPR_E_WS;
  try {
    const int dev = a->call.device;
    const c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal(a->call.stream, static_cast<c10::DeviceIndex>(dev)));
    uint8_t* b = static_cast<uint8_t*>(a->ws);
    const at::Tensor A = view(b, {64, 128}, at::kBFloat16, dev), B = view(b + 64 * 128 * 2, {64, 128}, at::kBFloat16, dev);
    at::Tensor C = view(b + 2 * 64 * 128 * 2, {64, 64}, at::kBFloat16, dev);
    at::mm_out(C, A, B.t());   // the layer's mm pattern (x [T, H] @ w [N, H]^T): cuBLAS handle + workspace for this thread / stream
  } catch (const std::exception&) {
    return FPR_E_CUDA;
  }
  return cudaGetLastError() == cudaSuccess ? FPR_OK : FPR_E_CUDA;
}

int agrs_pmws_layer(const void* p) { return pm_core(static_cast<const AgrsPmwsLayerArgs*>(p), false); }
int agrs_pmws_layer_rs(const void* p) { return pm_core(static_cast<const AgrsPmwsLayerArgs*>(p), true); }

static const FprFnEntry kFns[] = {
    {"agrs_pmws.init", agrs_pmws_init, nullptr, int64_t(sizeof(AgrsPmwsInitArgs))},
    {"agrs_pmws.init_thread", agrs_pmws_init_thread, nullptr, int64_t(sizeof(AgrsPmwsThreadArgs))},
    {"agrs_pmws.layer", agrs_pmws_layer, agrs_pmws_layer_ws_bytes, int64_t(sizeof(AgrsPmwsLayerArgs))},
    {"agrs_pmws.layer_rs", agrs_pmws_layer_rs, agrs_pmws_layer_ws_bytes, int64_t(sizeof(AgrsPmwsLayerArgs))},
};
static const FprExtTable kTable = {FPR_CABI_VERSION, "agrs_pmws", AGRS_PMWS_SRC_MD5, int(sizeof(kFns) / sizeof(kFns[0])), kFns};

__attribute__((visibility("default"))) const FprExtTable* fpr_agrs_pmws_table(void) { return &kTable; }

}  // extern "C"

// ---- pybind: thin callers of the same C functions (tensors -> Args)
namespace {
void chk(int rc, const char* fn) { TORCH_CHECK(rc == FPR_OK, "agrs_pmws.", fn, ": error ", rc); }

void ck_bf16(const torch::Tensor& t, const char* nm) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dtype() == torch::kBFloat16, nm, ": contiguous CUDA bf16");
}

AgrsPmwsLayerArgs make_args(torch::Tensor fall, torch::Tensor gr, torch::Tensor nv, int64_t R, int64_t vcount, torch::Tensor w13,
                            torch::Tensor s13, torch::Tensor w2, torch::Tensor s2, torch::Tensor sw13, torch::Tensor sw2,
                            torch::Tensor gu, torch::Tensor hsh, torch::Tensor sh, double limit, int64_t variant, bool padded,
                            torch::Tensor ws) {
  ck_bf16(fall, "fall"), ck_bf16(sw13, "sw13"), ck_bf16(sw2, "sw2"), ck_bf16(gu, "gu"), ck_bf16(hsh, "hsh"), ck_bf16(sh, "sh");
  for (const auto* t : {&w13, &s13, &w2, &s2, &gr, &ws})
    TORCH_CHECK(t->is_cuda() && t->is_contiguous() && t->dtype() == torch::kUInt8, "u8 operands / ws: contiguous CUDA uint8");
  TORCH_CHECK(nv.is_cuda() && nv.is_contiguous() && nv.dtype() == torch::kInt32, "nv: contiguous CUDA int32");
  TORCH_CHECK(gu.size(0) == hsh.size(0) && hsh.size(0) == sh.size(0), "gu / hsh / sh: same rows");
  AgrsPmwsLayerArgs a{};
  const int dev = int(fall.get_device());
  a.call.stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream();
  a.call.device = dev;
  a.call.rank = 0;
  a.fall = fall.data_ptr();
  a.gr = gr.data_ptr<uint8_t>();
  a.nv = nv.data_ptr<int32_t>();
  a.W = nv.numel(), a.R = R, a.vcount = vcount, a.H = fall.size(1);
  a.w13 = w13.data_ptr<uint8_t>(), a.s13 = s13.data_ptr<uint8_t>(), a.w2 = w2.data_ptr<uint8_t>(), a.s2 = s2.data_ptr<uint8_t>();
  a.E = w13.size(0), a.I = w13.size(1) / 2;
  a.sw13 = sw13.data_ptr(), a.sw2 = sw2.data_ptr(), a.Is = sw2.size(1);
  a.gu = gu.data_ptr(), a.hsh = hsh.data_ptr(), a.sh = sh.data_ptr(), a.scratch_rows = gu.size(0);
  a.limit = limit, a.variant = variant, a.padded = padded ? 1 : 0;
  a.ws = ws.data_ptr(), a.ws_bytes = ws.numel();
  TORCH_CHECK(fall.size(0) == a.W * R, "fall must hold W R rows");
  TORCH_CHECK(gr.dim() == 2 && gr.size(0) >= a.W * R && gr.size(1) == 64, "gr: u8 [>= W R, 64]");
  TORCH_CHECK(w13.dim() == 3 && s13.dim() == 3 && w2.dim() == 3 && s2.dim() == 3 && w2.size(1) == a.H && s2.size(1) == a.H &&
                  w13.size(2) * 2 == a.H && w2.size(2) * 2 == a.I && sw13.size(0) == 2 * a.Is && sw13.size(1) == a.H && sw2.size(0) == a.H,
              "expert / shared-slice shapes");
  return a;
}

void py_layer(torch::Tensor fall, torch::Tensor gr, torch::Tensor nv, int64_t R, int64_t vcount, torch::Tensor w13, torch::Tensor s13,
              torch::Tensor w2, torch::Tensor s2, torch::Tensor sw13, torch::Tensor sw2, torch::Tensor gu, torch::Tensor hsh,
              torch::Tensor sh, torch::Tensor part, double limit, int64_t variant, bool padded, torch::Tensor ws) {
  AgrsPmwsLayerArgs a = make_args(fall, gr, nv, R, vcount, w13, s13, w2, s2, sw13, sw2, gu, hsh, sh, limit, variant, padded, ws);
  ck_bf16(part, "part");
  TORCH_CHECK(part.size(0) == a.W * R && part.size(1) == a.H, "part [W R, H]");
  a.part = part.data_ptr();
  chk(agrs_pmws_layer(&a), "layer");
}

void py_layer_rs(torch::Tensor fall, torch::Tensor gr, torch::Tensor nv, int64_t R, int64_t vcount, torch::Tensor w13,
                 torch::Tensor s13, torch::Tensor w2, torch::Tensor s2, torch::Tensor sw13, torch::Tensor sw2, torch::Tensor gu,
                 torch::Tensor hsh, torch::Tensor sh, std::vector<torch::Tensor> bufs, std::vector<torch::Tensor> flags,
                 torch::Tensor epoch, int64_t rank, int64_t grid, double limit, int64_t variant, bool padded, torch::Tensor ws) {
  AgrsPmwsLayerArgs a = make_args(fall, gr, nv, R, vcount, w13, s13, w2, s2, sw13, sw2, gu, hsh, sh, limit, variant, padded, ws);
  TORCH_CHECK(int64_t(bufs.size()) == a.W && int64_t(flags.size()) == a.W, "one receive buffer and one flag per rank");
  for (int64_t q = 0; q < a.W; ++q) {
    ck_bf16(bufs[q], "rs buffer");
    TORCH_CHECK(bufs[q].numel() >= a.W * R * a.H, "rs buffer: >= W R H elements");
    TORCH_CHECK(flags[q].is_cuda() && flags[q].dtype() == torch::kInt32, "flag: CUDA int32");
    a.rs_buf[q] = bufs[q].data_ptr();
    a.rs_flag[q] = reinterpret_cast<uint32_t*>(flags[q].data_ptr());
  }
  TORCH_CHECK(epoch.is_cuda() && epoch.dtype() == torch::kInt32 && epoch.device() == fall.device(), "epoch: int32 on fall's device");
  a.epoch = reinterpret_cast<uint32_t*>(epoch.data_ptr());
  a.call.rank = int(rank);
  a.grid = grid;
  chk(agrs_pmws_layer_rs(&a), "layer_rs");
}

void py_init(int64_t device, int64_t hybrid_split, int64_t hybrid_engine, int64_t swiglu_fn) {
  AgrsPmwsInitArgs a{};
  a.device = int32_t(device), a.hybrid_split = hybrid_split, a.hybrid_engine = hybrid_engine, a.swiglu_fn = swiglu_fn;
  chk(agrs_pmws_init(&a), "init");
}

void py_init_thread(torch::Tensor ws) {
  TORCH_CHECK(ws.is_cuda() && ws.dtype() == torch::kUInt8, "ws: CUDA uint8");
  AgrsPmwsThreadArgs a{};
  const int dev = int(ws.get_device());
  a.call.stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream();
  a.call.device = dev;
  a.ws = ws.data_ptr(), a.ws_bytes = ws.numel();
  chk(agrs_pmws_init_thread(&a), "init_thread");
}

void py_register_sh_fp8(torch::Tensor sw13_bf16, torch::Tensor w13_q, torch::Tensor w13_s,
                        torch::Tensor sw2_bf16, torch::Tensor w2_q, torch::Tensor w2_s) {
  agrs_dg_init_ops();
  TORCH_CHECK(w13_q.is_cuda() && w13_q.is_contiguous() && w13_q.dtype() == torch::kFloat8_e4m3fn && w13_q.dim() == 2);
  TORCH_CHECK(w13_s.is_cuda() && w13_s.dtype() == torch::kFloat && w13_s.dim() == 2);
  TORCH_CHECK(w2_q.is_cuda() && w2_q.is_contiguous() && w2_q.dtype() == torch::kFloat8_e4m3fn && w2_q.dim() == 2);
  TORCH_CHECK(w2_s.is_cuda() && w2_s.dtype() == torch::kFloat && w2_s.dim() == 2);
  const void* key = sw13_bf16.data_ptr();
  int n = g_sh_fp8_n.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    if (g_sh_fp8[i].sw13_key == key) return;  // already registered
  }
  TORCH_CHECK(n < C_MAX_SH_FP8, "agrs_pmws: sh_fp8 registry full");
  ShFp8Entry& e = g_sh_fp8[n];
  e.sw13_key = key;
  e.w13_q = w13_q.data_ptr();
  e.w13_s = w13_s.data_ptr();
  e.n13 = w13_q.size(0);
  e.kp13 = w13_q.size(1);
  e.ws13_sz[0] = w13_s.size(0); e.ws13_sz[1] = w13_s.size(1);
  e.ws13_st[0] = w13_s.stride(0); e.ws13_st[1] = w13_s.stride(1);
  e.w2_q = w2_q.data_ptr();
  e.w2_s = w2_s.data_ptr();
  e.n2 = w2_q.size(0);
  e.kp2 = w2_q.size(1);
  e.ws2_sz[0] = w2_s.size(0); e.ws2_sz[1] = w2_s.size(1);
  e.ws2_st[0] = w2_s.stride(0); e.ws2_st[1] = w2_s.stride(1);
  g_sh_fp8_n.store(n + 1, std::memory_order_release);
}

void py_warm_sh_fp8(int64_t T, torch::Tensor w13_q, torch::Tensor w13_s, torch::Tensor w2_q, torch::Tensor w2_s) {
  agrs_dg_init_ops();
  const int dev = int(w13_q.get_device());
  const c10::cuda::CUDAGuard dg(w13_q.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream();
  const auto opt_f8 = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(w13_q.device());
  const auto opt_f32 = torch::TensorOptions().dtype(torch::kFloat).device(w13_q.device());
  const auto opt_bf = torch::TensorOptions().dtype(torch::kBFloat16).device(w13_q.device());
  const int64_t kp13 = w13_q.size(1), n13 = w13_q.size(0);
  const int64_t kp2 = w2_q.size(1), n2 = w2_q.size(0);
  auto xq13 = torch::zeros({T, kp13}, opt_f8);
  auto xs13_raw = torch::ones({kp13 / 128, T}, opt_f32);
  auto xs13 = xs13_raw.transpose(0, 1);  // strides {1, T} MN-major
  auto y13 = torch::empty({T, n13}, opt_bf);
  TORCH_CHECK(agrs_dg_fp8_mm(y13, xq13, xs13, w13_q, w13_s, dev, stream, true), "warm_sh_fp8 sh13 failed");
  auto xq2 = torch::zeros({T, kp2}, opt_f8);
  auto xs2_raw = torch::ones({kp2 / 128, T}, opt_f32);
  auto xs2 = xs2_raw.transpose(0, 1);
  auto y2 = torch::empty({T, n2}, opt_bf);
  TORCH_CHECK(agrs_dg_fp8_mm(y2, xq2, xs2, w2_q, w2_s, dev, stream, true), "warm_sh_fp8 sh2 failed");
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pm_rs_bind(m);   // pm_rs.cu's module body: production's moe_prefill bindings, set_swiglu, layer_rs, layer (allocating)
  m.def("cabi_layer", &py_layer, "agrs_pmws.layer through the C ABI (caller-owned ws)");
  m.def("cabi_layer_rs", &py_layer_rs, "agrs_pmws.layer_rs through the C ABI (caller-owned ws)");
  m.def("cabi_init", &py_init, "agrs_pmws.init(device, hybrid_split, hybrid_engine, swiglu launcher)");
  m.def("cabi_init_thread", &py_init_thread, "agrs_pmws.init_thread on the current stream (ws >= 48 KiB)");
  m.def("cabi_ws_bytes", &agrs_pmws_ws_bytes_for, "workspace bytes for T call rows, H, E, I");
  m.def("cabi_args_size", []() { return int64_t(sizeof(AgrsPmwsLayerArgs)); });
  m.def("cabi_table_md5", []() { return std::string(fpr_agrs_pmws_table()->src_md5); });
  m.def("cabi_register_sh_fp8", &py_register_sh_fp8, "register FP8 shared-expert weights for pm_core");
  m.def("cabi_warm_sh_fp8", &py_warm_sh_fp8, "pre-warm DeepGEMM FP8 shared-expert kernels for pm_core");
  m.def("cabi_set_dg_lock", &agrs_dg_set_lock, "share process-wide DeepGEMM mutex with pieces_attn");
}
