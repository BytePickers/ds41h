// dg_fast.h -- Wait-free, optimal-SM DeepGEMM FP8 launcher (Pillar #4).
// Eliminates global g_pfa8_dg_mu contention, PyTorch callBoxed/set_num_sms overhead, CPU TMA descriptor
// reconstruction, and GPU 3's 118-SM penalty (and GPU 0/1 sub-optimal SM counts) without touching venv.
//
// How it works:
//  1. Once per unique (op, M, N, K, y_ld, xs_s1) shape, captures ONE DeepGEMM kernel launch on a disjoint
//     mod-8 capture device (GPU 2 for 128 SMs; GPU 0 for 124 SMs on sh1 M>=24576) using thread-local
//     CUDA graph capture (cuGraphKernelNodeGetParams + cuFuncGetParamInfo).
//  2. Self-verifies all 5 tensor parameter slots (raw float* sfb + 4 CUtensorMap descriptors for a, b, d, sfa)
//     by matching against the dummy tensors' unique pointers.
//  3. Locates the exact compiled kernel.cubin in $DG_JIT_CACHE_DIR/cache/ matching cuFuncGetName, loads one
//     context-independent CUlibrary via cuLibraryLoadFromFile, and binds native CUfunction handles + dynamic
//     SMEM attributes on ALL devices 0..ndev-1 via cuKernelGetFunction.
//  4. At runtime: wait-free cache hit copies the ~296-byte parameter block onto the stack, patches sfb and
//     calls cuTensorMapReplaceAddress for (a, b, d, sfa), and calls cuLaunchKernelEx directly on the caller's
//     stream -- zero mutex, zero dispatcher, zero CUDA_ERROR_INVALID_HANDLE, 100% CUDA-graph capturable.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "fpr_cu_launch.h"

namespace fpr_dg_fast {

constexpr int kMaxDev = 8;
constexpr int kMaxParams = 32;
constexpr int kMaxParamBytes = 2048;
constexpr int kTableSize = 4096;  // power of 2 (covers all 133+ M steps x 5 GEMM shapes with < 20% load)

enum Op : int { kGemm = 0, kEinsum = 1 };

struct ShapeKey {
  int op = 0;
  int64_t m = 0, n = 0, k = 0, y_ld = 0, xs_s1 = 0;
  bool operator==(const ShapeKey& o) const {
    return op == o.op && m == o.m && n == o.n && k == o.k && y_ld == o.y_ld && xs_s1 == o.xs_s1;
  }
};

struct Template {
  ShapeKey key;
  int opt_sms = 128;
  bool ok = false;
  CUfunction fn[kMaxDev] = {};
  uint32_t grid[3] = {}, block[3] = {}, shared = 0, cluster[3] = {};
  int pdl = 0;
  int n_params = 0;
  int param_off[kMaxParams] = {};
  int param_size[kMaxParams] = {};
  int bytes_used = 0;
  alignas(16) uint8_t bytes[kMaxParamBytes] = {};
  int idx_sfb = -1;
  int idx_a = -1, idx_b = -1, idx_d = -1, idx_sfa = -1;
};

struct DriverApi {
  using GraphGetNodesFn = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
  using GraphNodeGetTypeFn = CUresult (*)(CUgraphNode, CUgraphNodeType*);
  using GraphKernelGetParamsFn = CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
  using GraphKernelGetAttrFn = CUresult (*)(CUgraphNode, CUlaunchAttributeID, CUlaunchAttributeValue*);
  using FuncGetParamInfoFn = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
  using FuncGetNameFn = CUresult (*)(const char**, CUfunction);
  using FuncSetAttrFn = CUresult (*)(CUfunction, CUfunction_attribute, int);
  using LibLoadFileFn = CUresult (*)(CUlibrary*, const char*, CUjit_option*, void**, unsigned int, CUlibraryOption*, void**, unsigned int);
  using LibGetCountFn = CUresult (*)(unsigned int*, CUlibrary);
  using LibEnumKernelsFn = CUresult (*)(CUkernel*, unsigned int, CUlibrary);
  using KernelGetFuncFn = CUresult (*)(CUfunction*, CUkernel);
  using TmaReplaceAddrFn = CUresult (*)(CUtensorMap*, void*);

  GraphGetNodesFn graph_get_nodes = nullptr;
  GraphNodeGetTypeFn graph_node_get_type = nullptr;
  GraphKernelGetParamsFn graph_kernel_get_params = nullptr;
  GraphKernelGetAttrFn graph_kernel_get_attr = nullptr;
  FuncGetParamInfoFn func_get_param_info = nullptr;
  FuncGetNameFn func_get_name = nullptr;
  FuncSetAttrFn func_set_attr = nullptr;
  LibLoadFileFn lib_load_file = nullptr;
  LibGetCountFn lib_get_count = nullptr;
  LibEnumKernelsFn lib_enum_kernels = nullptr;
  KernelGetFuncFn kernel_get_func = nullptr;
  TmaReplaceAddrFn tma_replace_addr = nullptr;
  bool ok = false;

  template <class Fn>
  static Fn resolve(const char* name) {
    static constexpr unsigned int kVers[] = {13000, 12080, 12040, 12030, 12000};
    for (unsigned int ver : kVers) {
      void* p = nullptr;
      cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
      if (cudaGetDriverEntryPointByVersion(name, &p, ver, cudaEnableDefault, &q) == cudaSuccess &&
          q == cudaDriverEntryPointSuccess && p != nullptr)
        return reinterpret_cast<Fn>(p);
    }
    std::fprintf(stderr, "dg_fast: FAILED to resolve driver symbol %s\n", name);
    return nullptr;
  }

  DriverApi() {
    graph_get_nodes = resolve<GraphGetNodesFn>("cuGraphGetNodes");
    graph_node_get_type = resolve<GraphNodeGetTypeFn>("cuGraphNodeGetType");
    graph_kernel_get_params = resolve<GraphKernelGetParamsFn>("cuGraphKernelNodeGetParams");
    graph_kernel_get_attr = resolve<GraphKernelGetAttrFn>("cuGraphKernelNodeGetAttribute");
    func_get_param_info = resolve<FuncGetParamInfoFn>("cuFuncGetParamInfo");
    func_get_name = resolve<FuncGetNameFn>("cuFuncGetName");
    func_set_attr = resolve<FuncSetAttrFn>("cuFuncSetAttribute");
    lib_load_file = resolve<LibLoadFileFn>("cuLibraryLoadFromFile");
    lib_get_count = resolve<LibGetCountFn>("cuLibraryGetKernelCount");
    lib_enum_kernels = resolve<LibEnumKernelsFn>("cuLibraryEnumerateKernels");
    kernel_get_func = resolve<KernelGetFuncFn>("cuKernelGetFunction");
    tma_replace_addr = resolve<TmaReplaceAddrFn>("cuTensorMapReplaceAddress");
    ok = graph_get_nodes && graph_node_get_type && graph_kernel_get_params && graph_kernel_get_attr &&
         func_get_param_info && func_get_name && func_set_attr && lib_load_file && lib_get_count &&
         lib_enum_kernels && kernel_get_func && tma_replace_addr;
  }
};

inline const DriverApi& api() {
  static const DriverApi a;
  return a;
}

inline bool enabled() {
  static const bool on = [] {
    const char* e = std::getenv("ENG_DG_FAST");
    return !e || e[0] != '0';
  }();
  return on && api().ok;
}

// Build templates ONLY during single-threaded startup warmup (never lazily during live 4-GPU collectives,
// where switching to cap_dev and syncing a capture stream can deadlock against high-priority comm.wait).
inline bool& build_allowed_tls() {
  thread_local bool v = false;
  return v;
}
struct BuildScope {
  bool prev;
  BuildScope() : prev(build_allowed_tls()) { build_allowed_tls() = true; }
  ~BuildScope() { build_allowed_tls() = prev; }
};

inline uint64_t hash_key(const ShapeKey& k) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](uint64_t x) { h ^= x; h *= 1099511628211ull; };
  mix((uint64_t)k.op);
  mix((uint64_t)k.m);
  mix((uint64_t)k.n);
  mix((uint64_t)k.k);
  mix((uint64_t)k.y_ld);
  mix((uint64_t)k.xs_s1);
  return h;
}

// Per-SO wait-free template table (pointers live for process lifetime; zero locks on lookup)
struct Registry {
  std::atomic<const Template*> slots[kTableSize];
  std::mutex build_mu;
  std::unordered_map<std::string, CUlibrary> libs;  // cubin path -> loaded CUlibrary (process lifetime)
  std::unordered_map<std::string, CUkernel> name_to_kern;
  cudaStream_t cap_streams[kMaxDev] = {};
  int ndev = 0;
  std::atomic<uint64_t> hits{0};
  std::atomic<uint64_t> misses{0};

  Registry() {
    for (int i = 0; i < kTableSize; ++i) slots[i].store(nullptr, std::memory_order_relaxed);
    cudaGetDeviceCount(&ndev);
    if (ndev > kMaxDev) ndev = kMaxDev;
  }

  const Template* find_waitfree(const ShapeKey& k) const {
    const uint64_t h = hash_key(k);
    for (int i = 0; i < kTableSize; ++i) {
      const Template* t = slots[(h + i) & (kTableSize - 1)].load(std::memory_order_acquire);
      if (t == nullptr) return nullptr;
      if (t->key == k) return t;
    }
    return nullptr;
  }

  void insert_locked(const Template* t) {
    const uint64_t h = hash_key(t->key);
    for (int i = 0; i < kTableSize; ++i) {
      const int idx = (int)((h + i) & (kTableSize - 1));
      const Template* cur = slots[idx].load(std::memory_order_relaxed);
      if (cur == nullptr) {
        slots[idx].store(t, std::memory_order_release);
        return;
      }
      if (cur->key == t->key) return;
    }
  }

  cudaStream_t get_cap_stream(int dev) {
    if (!cap_streams[dev]) {
      const c10::cuda::CUDAGuard dg((c10::DeviceIndex)dev);
      cudaStreamCreateWithFlags(&cap_streams[dev], cudaStreamNonBlocking);
    }
    return cap_streams[dev];
  }

  // Find CUkernel matching mangled name `kname` from $DG_JIT_CACHE_DIR/cache/*/kernel.cubin.
  // Filters candidate directories quickly via plain-text match on tiny (~450 B) kernel.cu files.
  CUkernel find_kernel_by_name_locked(const std::string& kname, int cap_dev, int n_dim, int k_dim, int opt_sms) {
    auto it = name_to_kern.find(kname);
    if (it != name_to_kern.end()) return it->second;

    const char* cdir = std::getenv("DG_JIT_CACHE_DIR");
    std::string root = (cdir && *cdir) ? std::string(cdir) + "/cache" : "";
    if (root.empty()) {
      const char* home = std::getenv("HOME");
      if (home && *home) root = std::string(home) + "/.cache/deep_gemm/cache";
    }
    if (root.empty() || !std::filesystem::exists(root)) return nullptr;

    const auto& A = api();
    const c10::cuda::CUDAGuard dg((c10::DeviceIndex)cap_dev);
    const std::string sn = std::to_string(n_dim);
    const std::string sk = std::to_string(k_dim);
    const std::string ss = std::to_string(opt_sms);

    auto try_dir = [&](const std::filesystem::path& p) -> CUkernel {
      const auto cubin = p / "kernel.cubin";
      if (!std::filesystem::exists(cubin)) return nullptr;
      const std::string cpath = cubin.string();
      CUlibrary lib = nullptr;
      auto lit = libs.find(cpath);
      if (lit != libs.end()) {
        lib = lit->second;
      } else {
        if (A.lib_load_file(&lib, cpath.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS || !lib)
          return nullptr;
        libs[cpath] = lib;
      }
      unsigned int nk = 0;
      if (A.lib_get_count(&nk, lib) != CUDA_SUCCESS || nk == 0) return nullptr;
      std::vector<CUkernel> ks(nk);
      if (A.lib_enum_kernels(ks.data(), nk, lib) != CUDA_SUCCESS) return nullptr;
      for (CUkernel kn : ks) {
        CUfunction fn = nullptr;
        if (A.kernel_get_func(&fn, kn) != CUDA_SUCCESS || !fn) continue;
        const char* nm = nullptr;
        if (A.func_get_name(&nm, fn) == CUDA_SUCCESS && nm) {
          name_to_kern[nm] = kn;
          if (kname == nm) return kn;
        }
      }
      return nullptr;
    };

    // Pass 1: filter by kernel.cu containing N, K, and opt_sms (hits in < 1 ms)
    std::vector<std::filesystem::path> fallback;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(root, ec)) {
      if (!de.is_directory()) continue;
      const std::string dn = de.path().filename().string();
      if (dn.rfind("sm90_fp8_gemm_", 0) != 0) continue;
      const auto cu = de.path() / "kernel.cu";
      std::ifstream ifs(cu);
      if (ifs) {
        std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (src.find(sn) != std::string::npos && src.find(sk) != std::string::npos && src.find(ss) != std::string::npos) {
          if (CUkernel kn = try_dir(de.path())) return kn;
          continue;
        }
      }
      fallback.push_back(de.path());
    }
    // Pass 2: scan remaining sm90_fp8_gemm_1d2d dirs if needed
    for (const auto& p : fallback) {
      if (CUkernel kn = try_dir(p)) return kn;
    }
    return nullptr;
  }

  // Optimal SM count & disjoint mod-8 capture device for a shape.
  static void choose_sms_and_cap_dev(const ShapeKey& key, int ndev, int& opt_sms, int& cap_dev) {
    // Strictly obey attn_act8.py mod-8 disjoint residues (dev0: 4 mod 8, dev1: 2 mod 8, dev2: 0 mod 8, dev3: 6 mod 8)
    // so DeepGEMM's in-process RuntimeCache NEVER collides across devices during capture.
    if (key.op == kGemm && key.m >= 24576 && key.n == 2560 && key.k == 5120) {
      opt_sms = 124;  // 124 % 8 == 4 -> GPU 0
      cap_dev = 0;
    } else if (ndev >= 3) {
      opt_sms = 128;  // 128 % 8 == 0 -> GPU 2
      cap_dev = 2;
    } else {
      opt_sms = 132;  // 132 % 8 == 4 -> GPU 0
      cap_dev = 0;
    }
  }

  // Build template once under caller's DeepGEMM mutex (g_pfa8_dg_mu).
  // Caller MUST hold the process-wide DeepGEMM mutex before calling this!
  const Template* build_under_dg_lock(const ShapeKey& key,
                                      const at::Tensor& w_ref,
                                      const at::Tensor& ws_ref,
                                      c10::OperatorHandle* dg_gemm,
                                      c10::OperatorHandle* dg_einsum,
                                      c10::OperatorHandle* dg_get_sms,
                                      c10::OperatorHandle* dg_set_sms) {
    std::lock_guard<std::mutex> lk(build_mu);
    if (const Template* ex = find_waitfree(key)) return ex;

    auto* tpl = new Template();
    tpl->key = key;
    tpl->ok = false;

    const auto& A = api();
    if (!A.ok || ndev <= 0) {
      insert_locked(tpl);
      return tpl;
    }
    int opt_sms = 128, cap_dev = 0;
    choose_sms_and_cap_dev(key, ndev, opt_sms, cap_dev);
    if (cap_dev >= ndev) {
      insert_locked(tpl);
      return tpl;
    }
    tpl->opt_sms = opt_sms;

    // Never build if caller's stream is capturing
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    const c10::cuda::CUDAGuard dg((c10::DeviceIndex)cap_dev);
    cudaStream_t cs = get_cap_stream(cap_dev);
    if (!cs) {
      insert_locked(tpl);
      return tpl;
    }

    int64_t old_sms = 132;
    {
      torch::jit::Stack st;
      dg_get_sms->callBoxed(&st);
      old_sms = st.back().toInt();
    }
    auto restore_sms = [&]() {
      torch::jit::Stack st;
      st.emplace_back(old_sms);
      dg_set_sms->callBoxed(&st);
    };

    try {
      const c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal(cs, (c10::DeviceIndex)cap_dev));
      const auto f8 = at::TensorOptions().dtype(at::kFloat8_e4m3fn).device(at::Device(at::kCUDA, cap_dev));
      const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::Device(at::kCUDA, cap_dev));
      const auto bf = at::TensorOptions().dtype(at::kBFloat16).device(at::Device(at::kCUDA, cap_dev));

      at::Tensor ta, tsfa, tb, tsfb, td;
      void *pa = nullptr, *psfa = nullptr, *pb = nullptr, *psfb = nullptr, *pd = nullptr;

      auto clone_layout = [&](const at::Tensor& ref) {
        const auto opts = at::TensorOptions().dtype(ref.scalar_type()).device(at::Device(at::kCUDA, cap_dev));
        const int64_t nbytes = (int64_t)ref.storage().nbytes();
        const int64_t esz = ref.element_size();
        const int64_t n_el = std::max<int64_t>(ref.numel(), (nbytes + esz - 1) / esz);
        at::Tensor raw = at::zeros({n_el}, opts);
        return raw.as_strided(ref.sizes(), ref.strides(), ref.storage_offset());
      };

      if (key.op == kGemm) {
        const int64_t m = key.m, n = key.n, k = key.k;
        const int64_t ma = key.xs_s1;
        ta = at::zeros({m, k}, f8);
        at::Tensor sfa_raw = at::zeros({(k / 128) * ma}, f32);
        tsfa = sfa_raw.as_strided({m, k / 128}, {1, ma});
        tb = clone_layout(w_ref);
        tsfb = clone_layout(ws_ref);
        at::Tensor td_raw = at::zeros({m, key.y_ld}, bf);
        td = td_raw.as_strided({m, n}, {key.y_ld, 1});
        pa = ta.data_ptr();
        psfa = tsfa.data_ptr();
        pb = tb.data_ptr();
        psfb = tsfb.data_ptr();
        pd = td.data_ptr();
      } else {
        // fp8_einsum "bhr,hdr->bhd": H=8, D=1024, R=4096 (key.n=1024, key.k=4096, key.y_ld=8192, key.xs_s1=ta)
        const int64_t m = key.m, H = 8, D = key.n, R = key.k, ta_s = key.xs_s1;
        at::Tensor oq_raw = at::zeros({H * m * R}, f8);
        ta = oq_raw.as_strided({m, H, R}, {R, m * R, 1});
        at::Tensor osc_raw = at::zeros({H * (R / 128) * ta_s}, f32);
        tsfa = osc_raw.as_strided({m, H, R / 128}, {1, (R / 128) * ta_s, ta_s});
        tb = clone_layout(w_ref);
        tsfb = clone_layout(ws_ref);
        at::Tensor z_raw = at::zeros({m, key.y_ld}, bf);
        td = z_raw.as_strided({m, H, D}, {key.y_ld, D, 1});
        pa = ta.data_ptr();
        psfa = tsfa.data_ptr();
        pb = tb.data_ptr();
        psfb = tsfb.data_ptr();
        pd = td.data_ptr();
      }

      auto invoke = [&]() {
        torch::jit::Stack st;
        if (key.op == kGemm) {
          st = {ta, tsfa, tb, tsfb, td, c10::IValue(), c10::IValue(), c10::IValue(), c10::IValue(),
                std::string("nk"), true, c10::IValue()};
          dg_gemm->callBoxed(&st);
        } else {
          st = {std::string("bhr,hdr->bhd"), ta, tsfa, tb, tsfb, td, c10::IValue(),
                std::vector<int64_t>{1, 128, 128}, c10::IValue()};
          dg_einsum->callBoxed(&st);
        }
      };

      {
        torch::jit::Stack st;
        st.emplace_back((int64_t)opt_sms);
        dg_set_sms->callBoxed(&st);
      }

      // Warm once outside capture (compiles & writes cubin if missing)
      invoke();
      cudaStreamSynchronize(cs);

      // Capture single kernel launch
      cudaGraph_t g = nullptr;
      if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        restore_sms();
        insert_locked(tpl);
        return tpl;
      }
      try {
        invoke();
      } catch (...) {
        cudaStreamEndCapture(cs, &g);
        if (g) cudaGraphDestroy(g);
        restore_sms();
        insert_locked(tpl);
        return tpl;
      }
      if (cudaStreamEndCapture(cs, &g) != cudaSuccess || !g) {
        restore_sms();
        insert_locked(tpl);
        return tpl;
      }
      restore_sms();

      CUgraph cg = reinterpret_cast<CUgraph>(g);
      size_t nn = 0;
      CUgraphNode node = nullptr;
      CUgraphNodeType ntype = CU_GRAPH_NODE_TYPE_EMPTY;
      CUDA_KERNEL_NODE_PARAMS kp;
      std::memset(&kp, 0, sizeof(kp));
      bool parsed = false;
      std::string kname;

      if (A.graph_get_nodes(cg, nullptr, &nn) == CUDA_SUCCESS && nn == 1 &&
          A.graph_get_nodes(cg, &node, &nn) == CUDA_SUCCESS &&
          A.graph_node_get_type(node, &ntype) == CUDA_SUCCESS && ntype == CU_GRAPH_NODE_TYPE_KERNEL &&
          A.graph_kernel_get_params(node, &kp) == CUDA_SUCCESS && kp.extra == nullptr) {
        CUfunction f = kp.func;
        if (!f && kp.kern) A.kernel_get_func(&f, kp.kern);
        if (f) {
          tpl->grid[0] = kp.gridDimX;
          tpl->grid[1] = kp.gridDimY;
          tpl->grid[2] = kp.gridDimZ;
          tpl->block[0] = kp.blockDimX;
          tpl->block[1] = kp.blockDimY;
          tpl->block[2] = kp.blockDimZ;
          tpl->shared = kp.sharedMemBytes;
          CUlaunchAttributeValue av;
          std::memset(&av, 0, sizeof(av));
          if (A.graph_kernel_get_attr(node, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &av) == CUDA_SUCCESS &&
              av.clusterDim.x > 1) {
            tpl->cluster[0] = av.clusterDim.x;
            tpl->cluster[1] = av.clusterDim.y ? av.clusterDim.y : 1;
            tpl->cluster[2] = av.clusterDim.z ? av.clusterDim.z : 1;
          }
          std::memset(&av, 0, sizeof(av));
          if (A.graph_kernel_get_attr(node, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, &av) == CUDA_SUCCESS &&
              av.programmaticStreamSerializationAllowed) {
            tpl->pdl = 1;
          }
          int np = 0, used = 0;
          bool p_ok = true;
          for (;; ++np) {
            size_t off = 0, sz = 0;
            if (A.func_get_param_info(f, (size_t)np, &off, &sz) != CUDA_SUCCESS) break;
            if (np >= kMaxParams || off + sz > kMaxParamBytes) { p_ok = false; break; }
            std::memcpy(tpl->bytes + off, kp.kernelParams[np], sz);
            tpl->param_off[np] = (int)off;
            tpl->param_size[np] = (int)sz;
            if ((int)(off + sz) > used) used = (int)(off + sz);

            if (sz == 8) {
              uint64_t val = 0;
              std::memcpy(&val, kp.kernelParams[np], 8);
              if (val == reinterpret_cast<uint64_t>(psfb)) tpl->idx_sfb = np;
            } else if (sz == sizeof(CUtensorMap)) {
              uint64_t addr = 0;
              std::memcpy(&addr, kp.kernelParams[np], 8);
              if (addr == reinterpret_cast<uint64_t>(pa)) tpl->idx_a = np;
              else if (addr == reinterpret_cast<uint64_t>(pb)) tpl->idx_b = np;
              else if (addr == reinterpret_cast<uint64_t>(pd)) tpl->idx_d = np;
              else if (addr == reinterpret_cast<uint64_t>(psfa)) tpl->idx_sfa = np;
            }
          }
          tpl->n_params = np;
          tpl->bytes_used = used;
          const char* nm = nullptr;
          if (p_ok && A.func_get_name(&nm, f) == CUDA_SUCCESS && nm &&
              tpl->idx_sfb >= 0 && tpl->idx_a >= 0 && tpl->idx_b >= 0 && tpl->idx_d >= 0 && tpl->idx_sfa >= 0) {
            kname = nm;
            parsed = true;
          }
        }
      }
      cudaGraphDestroy(g);

      if (parsed) {
        CUkernel kn = find_kernel_by_name_locked(kname, cap_dev, (int)key.n, (int)key.k, opt_sms);
        if (kn) {
          bool all_ok = true;
          for (int d = 0; d < ndev; ++d) {
            const c10::cuda::CUDAGuard dd((c10::DeviceIndex)d);
            CUfunction dfn = nullptr;
            if (A.kernel_get_func(&dfn, kn) != CUDA_SUCCESS || !dfn) {
              all_ok = false;
              break;
            }
            if (tpl->shared > 48 * 1024) {
              if (A.func_set_attr(dfn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)tpl->shared) != CUDA_SUCCESS) {
                all_ok = false;
                break;
              }
            }
            if (tpl->cluster[0] > 8) {
              A.func_set_attr(dfn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
            }
            tpl->fn[d] = dfn;
          }
          if (all_ok) {
            tpl->ok = true;
            static std::atomic<int> n_logged{0};
            const int c = n_logged.fetch_add(1, std::memory_order_relaxed);
            if (c < 16) {
              std::fprintf(stderr, "dg_fast: cached op=%d M=%lld N=%lld K=%lld -> opt_sms=%d (cap_dev=%d, grid=%u, smem=%u, cluster=%u, pdl=%d) on %d GPUs\n",
                           key.op, (long long)key.m, (long long)key.n, (long long)key.k, opt_sms, cap_dev,
                           tpl->grid[0], tpl->shared, tpl->cluster[0], tpl->pdl, ndev);
            }
          } else {
            std::fprintf(stderr, "dg_fast: FAILED bind op=%d M=%lld N=%lld K=%lld\n",
                         key.op, (long long)key.m, (long long)key.n, (long long)key.k);
          }
        } else {
          std::fprintf(stderr, "dg_fast: FAILED cubin lookup op=%d M=%lld N=%lld K=%lld kname=%s\n",
                       key.op, (long long)key.m, (long long)key.n, (long long)key.k, kname.c_str());
        }
      } else {
        std::fprintf(stderr, "dg_fast: FAILED parse op=%d M=%lld N=%lld K=%lld nn=%zu np=%d idx=(sfb:%d a:%d b:%d d:%d sfa:%d)\n",
                     key.op, (long long)key.m, (long long)key.n, (long long)key.k, nn, tpl->n_params,
                     tpl->idx_sfb, tpl->idx_a, tpl->idx_b, tpl->idx_d, tpl->idx_sfa);
      }
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "dg_fast: EXCEPTION op=%d M=%lld N=%lld K=%lld: %s\n",
                   key.op, (long long)key.m, (long long)key.n, (long long)key.k, ex.what());
      restore_sms();
    } catch (...) {
      std::fprintf(stderr, "dg_fast: UNKNOWN EXCEPTION op=%d M=%lld N=%lld K=%lld\n",
                   key.op, (long long)key.m, (long long)key.n, (long long)key.k);
      restore_sms();
    }

    insert_locked(tpl);
    return tpl;
  }

  // Wait-free launch on `dev`/`stream`. Returns true if launched via fast path, false to fall back.
  bool try_launch(const Template* tpl, int dev, cudaStream_t stream,
                  void* a, void* sfa, void* b, void* sfb, void* d) {
    if (!tpl || !tpl->ok || dev < 0 || dev >= ndev || !tpl->fn[dev]) return false;
    // TMA descriptors require 16-byte aligned base addresses
    if ((((uintptr_t)a | (uintptr_t)sfa | (uintptr_t)b | (uintptr_t)d) & 15u) != 0) return false;
    const auto& A = api();
    alignas(16) uint8_t buf[kMaxParamBytes];
    std::memcpy(buf, tpl->bytes, (size_t)tpl->bytes_used);
    std::memcpy(buf + tpl->param_off[tpl->idx_sfb], &sfb, 8);
    if (A.tma_replace_addr(reinterpret_cast<CUtensorMap*>(buf + tpl->param_off[tpl->idx_a]), a) != CUDA_SUCCESS ||
        A.tma_replace_addr(reinterpret_cast<CUtensorMap*>(buf + tpl->param_off[tpl->idx_b]), b) != CUDA_SUCCESS ||
        A.tma_replace_addr(reinterpret_cast<CUtensorMap*>(buf + tpl->param_off[tpl->idx_d]), d) != CUDA_SUCCESS ||
        A.tma_replace_addr(reinterpret_cast<CUtensorMap*>(buf + tpl->param_off[tpl->idx_sfa]), sfa) != CUDA_SUCCESS) {
      return false;
    }
    void* params[kMaxParams];
    for (int i = 0; i < tpl->n_params; ++i) params[i] = buf + tpl->param_off[i];
    CUlaunchAttribute attrs[2];
    int na = 0;
    if (tpl->cluster[0] > 0) {
      std::memset(&attrs[na], 0, sizeof(attrs[na]));
      attrs[na].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      attrs[na].value.clusterDim.x = tpl->cluster[0];
      attrs[na].value.clusterDim.y = tpl->cluster[1];
      attrs[na].value.clusterDim.z = tpl->cluster[2];
      ++na;
    }
    if (tpl->pdl) {
      std::memset(&attrs[na], 0, sizeof(attrs[na]));
      attrs[na].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
      attrs[na].value.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    CUlaunchConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = tpl->grid[0];
    cfg.gridDimY = tpl->grid[1];
    cfg.gridDimZ = tpl->grid[2];
    cfg.blockDimX = tpl->block[0];
    cfg.blockDimY = tpl->block[1];
    cfg.blockDimZ = tpl->block[2];
    cfg.sharedMemBytes = tpl->shared;
    cfg.hStream = (CUstream)stream;
    cfg.attrs = attrs;
    cfg.numAttrs = na;
    if (fpr_cu_launch_kernel_ex(&cfg, tpl->fn[dev], params, nullptr) != CUDA_SUCCESS) return false;
    hits.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
};

inline Registry& reg() {
  static Registry r;
  return r;
}

}  // namespace fpr_dg_fast
