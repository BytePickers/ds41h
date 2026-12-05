// pm_rs_lt.cpp: the HOST translation unit of the agrs_pmws_c .so that holds
// fpr_lt.h. It is a separate .cpp because
// nvcc's front end (cudafe++) crashes on fpr_lt.h inside a .cu TU ("internal error ... lexical.c ... find_allocated_name_reference",
// reproduced with a 3-line .cu). pm_rs_cabi.cu calls agrs_lt_mm() for its two shared-expert GEMMs (pool threads).
// ONE fpr_lt state for this .so; FPR's mixed_cxx_ltwarm warms it through the C entry fpr_agrs_lt_warm (+ fpr_agrs_lt_warm_dump).
#include <torch/extension.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <mutex>
#include <string>

#include "fpr_lt.h"
#include "dg_fast.h"

FPR_LT_DEFINE_WARM_ENTRY(fpr_agrs_lt_warm)

// y = a @ w^T (w un-transposed [N, K]) = at::mm_out(y, a, w.t()); site = the caller's label in fpr_lt's key dump
void agrs_lt_mm(at::Tensor& y, const at::Tensor& a, const at::Tensor& w, const char* site) { fpr_lt::mm(y, a, w, site); }

namespace {
std::mutex g_dg_mu;
void (*g_ext_dg_lock)(void) = nullptr;
void (*g_ext_dg_unlock)(void) = nullptr;
bool g_dg_ready = false;
c10::OperatorHandle* g_dg_gemm = nullptr;
c10::OperatorHandle* g_dg_set_sms = nullptr;
c10::OperatorHandle* g_dg_get_sms = nullptr;
int g_dg_base_sms[32] = {};

struct DgLockGuard {
  void (*u)(void) = nullptr;
  std::unique_lock<std::mutex> lk;
  DgLockGuard() {
    auto l = g_ext_dg_lock;
    auto ul = g_ext_dg_unlock;
    if (l && ul) {
      l();
      u = ul;
    } else {
      lk = std::unique_lock<std::mutex>(g_dg_mu);
    }
  }
  ~DgLockGuard() {
    if (u) u();
  }
};
}  // namespace

void agrs_dg_set_lock(int64_t lock_fn, int64_t unlock_fn) {
  std::lock_guard<std::mutex> lk(g_dg_mu);
  g_ext_dg_lock = reinterpret_cast<void (*)(void)>(static_cast<uintptr_t>(lock_fn));
  g_ext_dg_unlock = reinterpret_cast<void (*)(void)>(static_cast<uintptr_t>(unlock_fn));
}

void agrs_dg_init_ops() {
  DgLockGuard lk;
  if (g_dg_ready) return;
  auto& D = c10::Dispatcher::singleton();
  g_dg_gemm = new c10::OperatorHandle(D.findSchemaOrThrow("deep_gemm::fp8_fp4_gemm_nt", ""));
  g_dg_set_sms = new c10::OperatorHandle(D.findSchemaOrThrow("deep_gemm::set_num_sms", ""));
  g_dg_get_sms = new c10::OperatorHandle(D.findSchemaOrThrow("deep_gemm::get_num_sms", ""));
  int ndev = 0;
  cudaGetDeviceCount(&ndev);
  for (int d = 0; d < ndev && d < 32; ++d) {
    int sms = 132;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d);
    g_dg_base_sms[d] = sms;
  }
  g_dg_ready = true;
}

// Wait-free check: true iff dg_fast already has a pre-warmed template for this exact shape
// (prevents runtime DeepGEMM JIT / cuModuleLoadData mid-collective, which deadlocks 4-GPU NVLink waits).
bool agrs_dg_fp8_has_fast(int64_t m, int64_t n, int64_t k, int64_t y_ld, int64_t xs_s1) {
  if (!fpr_dg_fast::enabled()) return true;
  const fpr_dg_fast::ShapeKey sk{fpr_dg_fast::kGemm, m, n, k, y_ld, xs_s1};
  const fpr_dg_fast::Template* tpl = fpr_dg_fast::reg().find_waitfree(sk);
  return tpl != nullptr && tpl->ok;
}

// R6: DeepGEMM FP8 1D2D GEMM for shared expert inside pm_core (thread-safe across 4 rank threads)
bool agrs_dg_fp8_mm(at::Tensor& y, const at::Tensor& xq, const at::Tensor& xs, const at::Tensor& wq,
                    const at::Tensor& ws, int dev, cudaStream_t stream, bool allow_build) {
  if (!g_dg_ready || dev < 0 || dev >= 32) return false;
  if (fpr_dg_fast::enabled() && xq.dim() == 2 && wq.dim() == 2 && y.dim() == 2 && xs.dim() == 2 && xs.stride(0) == 1) {
    const fpr_dg_fast::ShapeKey sk{fpr_dg_fast::kGemm, xq.size(0), wq.size(0), xq.size(1), y.stride(0), xs.stride(1)};
    auto& reg = fpr_dg_fast::reg();
    const fpr_dg_fast::Template* tpl = reg.find_waitfree(sk);
    if (allow_build) {
      if (!tpl) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
          DgLockGuard lk;
          reg.build_under_dg_lock(sk, wq, ws, g_dg_gemm, nullptr, g_dg_get_sms, g_dg_set_sms);
        }
      }
      // Fall through during startup warmup so DeepGEMM's per-device RuntimeCache is also warmed for oddball M.
    } else if (reg.try_launch(tpl, dev, stream, xq.data_ptr(), xs.data_ptr(), wq.data_ptr(), ws.data_ptr(), y.data_ptr())) {
      return true;
    }
  }
  DgLockGuard lk;
  if (!g_dg_ready || dev < 0 || dev >= 32) return false;
  c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal(stream, static_cast<c10::DeviceIndex>(dev)));
  // Strictly obey attn_act8.py's mod-8 per-GPU disjoint residue (4-2*d mod 8) to prevent DeepGEMM JIT cache collisions.
  int64_t target_sms = std::max<int64_t>(1, int64_t(g_dg_base_sms[dev]) - 2 * int64_t(dev));
  if (g_dg_base_sms[dev] >= 132 && dev >= 0 && dev < 4) {
    const int64_t M = xq.size(0), N = wq.size(0);
    if (M >= 24576 && N == 2560) {
      static constexpr int64_t kSh1Big[4] = {124, 130, 128, 126};
      target_sms = kSh1Big[dev];
    } else {
      static constexpr int64_t kFast[4] = {132, 130, 128, 118};
      target_sms = kFast[dev];
    }
  }
  torch::jit::Stack st;
  g_dg_get_sms->callBoxed(&st);
  const int64_t old_sms = st.back().toInt();
  st.clear();
  st.emplace_back(target_sms);
  g_dg_set_sms->callBoxed(&st);
  try {
    st = {xq, xs, wq, ws, y, c10::IValue(), c10::IValue(), c10::IValue(), c10::IValue(),
          std::string("nk"), true, c10::IValue()};
    g_dg_gemm->callBoxed(&st);
  } catch (...) {
    st.clear();
    st.emplace_back(old_sms);
    g_dg_set_sms->callBoxed(&st);
    throw;
  }
  st.clear();
  st.emplace_back(old_sms);
  g_dg_set_sms->callBoxed(&st);
  return true;
}
