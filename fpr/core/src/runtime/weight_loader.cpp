// weight_loader.cpp: Pure-C++ parallel 4-GPU zero-copy pread -> double-buffered DMA weight loader.
#include "weight_loader.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#ifndef FPR_CPU_STUB
#include <cuda_runtime.h>
#endif

namespace fpr::rt {

namespace {

constexpr int64_t kAlign = 256;
constexpr int64_t kChunk = 64LL << 20;  // 64 MiB pinned double-buffer

inline int64_t align_up(int64_t x, int64_t a = kAlign) { return (x + a - 1) & ~(a - 1); }

// Minimal fast recursive-descent reader specialized for wcache_index.json (zero external JSON deps).
struct JScan {
  const char* p;
  const char* e;

  void ws() {
    while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  bool ch(char c) {
    ws();
    if (p < e && *p == c) { ++p; return true; }
    return false;
  }
  bool str(std::string* out) {
    ws();
    if (p >= e || *p != '"') return false;
    ++p;
    out->clear();
    while (p < e && *p != '"') {
      if (*p == '\\' && p + 1 < e) { ++p; out->push_back(*p++); }
      else out->push_back(*p++);
    }
    if (p >= e || *p != '"') return false;
    ++p;
    return true;
  }
  bool i64(int64_t* out) {
    ws();
    if (p >= e) return false;
    char* end = nullptr;
    long long v = std::strtoll(p, &end, 10);
    if (end == p) return false;
    *out = static_cast<int64_t>(v);
    p = end;
    return true;
  }
  bool skip() {
    ws();
    if (p >= e) return false;
    if (*p == '"') { std::string tmp; return str(&tmp); }
    if (*p == '{') {
      ++p;
      if (ch('}')) return true;
      for (;;) {
        std::string k;
        if (!str(&k) || !ch(':') || !skip()) return false;
        if (ch('}')) return true;
        if (!ch(',')) return false;
      }
    }
    if (*p == '[') {
      ++p;
      if (ch(']')) return true;
      for (;;) {
        if (!skip()) return false;
        if (ch(']')) return true;
        if (!ch(',')) return false;
      }
    }
    while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    return true;
  }
};

}  // namespace

WeightLoader::~WeightLoader() { free_slabs(); }

void WeightLoader::free_slabs() {
  for (auto& s : slabs_) {
    if (!s.base) continue;
#ifndef FPR_CPU_STUB
    cudaSetDevice(s.device);
    cudaFree(s.base);
#else
    std::free(s.base);
#endif
    s.base = nullptr;
  }
  slabs_.clear();
}

bool WeightLoader::load_index(const std::string& index_json_path, std::string* err) {
  std::ifstream f(index_json_path, std::ios::binary);
  if (!f.is_open()) {
    if (err) *err = "cannot open " + index_json_path;
    return false;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  std::string txt = ss.str();

  index_.clear();
  root_.clear();
  JScan sc{txt.data(), txt.data() + txt.size()};
  if (!sc.ch('{')) {
    if (err) *err = "invalid json root";
    return false;
  }
  while (!sc.ch('}')) {
    std::string topk;
    if (!sc.str(&topk) || !sc.ch(':')) {
      if (err) *err = "json parse error at top key";
      return false;
    }
    if (topk == "root") {
      if (!sc.str(&root_)) return false;
    } else if (topk == "keys") {
      if (!sc.ch('{')) return false;
      while (!sc.ch('}')) {
        std::string wkey;
        if (!sc.str(&wkey) || !sc.ch(':') || !sc.ch('{')) return false;
        std::string fname;
        std::vector<TensorSpec> specs;
        while (!sc.ch('}')) {
          std::string fk;
          if (!sc.str(&fk) || !sc.ch(':')) return false;
          if (fk == "file") {
            if (!sc.str(&fname)) return false;
          } else if (fk == "tensors") {
            if (!sc.ch('[')) return false;
            while (!sc.ch(']')) {
              if (!sc.ch('{')) return false;
              TensorSpec ts;
              ts.key = wkey;
              while (!sc.ch('}')) {
                std::string tk;
                if (!sc.str(&tk) || !sc.ch(':')) return false;
                if (tk == "name") { if (!sc.str(&ts.name)) return false; }
                else if (tk == "offset") { if (!sc.i64(&ts.file_offset)) return false; }
                else if (tk == "nbytes") { if (!sc.i64(&ts.nbytes)) return false; }
                else if (tk == "dtype") { if (!sc.str(&ts.dtype)) return false; }
                else if (tk == "shape") {
                  if (!sc.ch('[')) return false;
                  while (!sc.ch(']')) {
                    int64_t d = 0;
                    if (!sc.i64(&d)) return false;
                    ts.shape.push_back(d);
                    sc.ch(',');
                  }
                } else {
                  if (!sc.skip()) return false;
                }
                sc.ch(',');
              }
              specs.push_back(std::move(ts));
              sc.ch(',');
            }
          } else {
            if (!sc.skip()) return false;
          }
          sc.ch(',');
        }
        for (auto& ts : specs) ts.file = fname;
        index_[wkey] = std::move(specs);
        sc.ch(',');
      }
    } else {
      if (!sc.skip()) return false;
    }
    sc.ch(',');
  }
  return true;
}

bool WeightLoader::load_ranks(const std::vector<std::vector<std::string>>& rank_keys,
                              LoadStats* stats, std::string* err, bool dry_verify_pread) {
  free_slabs();
  const int n_ranks = static_cast<int>(rank_keys.size());
  slabs_.resize(n_ranks);

  auto t0 = std::chrono::steady_clock::now();
  std::atomic<bool> ok{true};
  std::atomic<int64_t> tot_bytes{0}, tot_tensors{0};
  std::mutex emu;
  std::string first_err;

  auto fail = [&](const std::string& m) {
    ok.store(false);
    std::lock_guard<std::mutex> lk(emu);
    if (first_err.empty()) first_err = m;
  };

  std::vector<std::thread> threads;
  threads.reserve(n_ranks);
  for (int r = 0; r < n_ranks; ++r) {
    threads.emplace_back([&, r]() {
      RankSlab& slab = slabs_[r];
      slab.device = r;

      // 1. Plan contiguous aligned HBM slab layout for rank r
      struct Job {
        const TensorSpec* sp;
        int64_t slab_off;
      };
      std::vector<Job> jobs;
      int64_t cursor = 0;
      for (const auto& k : rank_keys[r]) {
        auto it = index_.find(k);
        if (it == index_.end()) {
          fail("rank " + std::to_string(r) + ": missing wcache key " + k);
          return;
        }
        for (const auto& ts : it->second) {
          jobs.push_back(Job{&ts, cursor});
          cursor += align_up(ts.nbytes);
        }
      }
      // 2. Allocate contiguous slab & populate TensorView map
      slab.total_bytes = cursor;
#ifndef FPR_CPU_STUB
      if (cudaSetDevice(r) != cudaSuccess) { fail("cudaSetDevice failed"); return; }
      if (!dry_verify_pread && cursor > 0) {
        if (cudaMalloc(&slab.base, static_cast<size_t>(cursor)) != cudaSuccess) {
          fail("cudaMalloc failed on GPU " + std::to_string(r));
          return;
        }
      }
#else
      if (!dry_verify_pread && cursor > 0) {
        slab.base = std::aligned_alloc(kAlign, static_cast<size_t>(align_up(cursor)));
        if (!slab.base) { fail("aligned_alloc failed"); return; }
      }
#endif
      slab.tensors.reserve(jobs.size() * 2);
      for (const auto& jb : jobs) {
        const TensorSpec& ts = *jb.sp;
        TensorView tv;
        tv.ptr = slab.base ? (static_cast<char*>(slab.base) + jb.slab_off) : nullptr;
        tv.nbytes = ts.nbytes;
        tv.shape = ts.shape;
        tv.dtype = ts.dtype;
        tv.device = r;
        slab.tensors[ts.key + ":" + ts.name] = std::move(tv);
      }

      // 3. Stream every file via parallel pread() -> double-buffered pinned staging -> async DMA (multi-thread per GPU)
      int tpr = 4;
      if (const char* ev = std::getenv("FPR_WL_THREADS_PER_RANK")) {
        int v = std::atoi(ev);
        if (v >= 1 && v <= 8) tpr = v;
      }
      const int64_t chunk_sz = (tpr >= 4) ? (16LL << 20) : (32LL << 20);
      std::atomic<size_t> next_job{0};
      std::atomic<int64_t> r_bytes{0};
      auto worker_fn = [&]() {
        void* stag[2] = {nullptr, nullptr};
#ifndef FPR_CPU_STUB
        if (cudaSetDevice(r) != cudaSuccess) { fail("cudaSetDevice failed"); return; }
        cudaStream_t stream{};
        cudaEvent_t ev[2]{};
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        for (int b = 0; b < 2; ++b) {
          cudaHostAlloc(&stag[b], static_cast<size_t>(chunk_sz), cudaHostAllocDefault);
          cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming);
          cudaEventRecord(ev[b], stream);
        }
#else
        for (int b = 0; b < 2; ++b) stag[b] = std::aligned_alloc(4096, static_cast<size_t>(chunk_sz));
#endif
        int cur_fd = -1;
        std::string cur_file;
        int buf_i = 0;
        int64_t local_bytes = 0;
        for (;;) {
          if (!ok.load()) break;
          size_t idx = next_job.fetch_add(1);
          if (idx >= jobs.size()) break;
          const auto& jb = jobs[idx];
          const TensorSpec& ts = *jb.sp;
          if (ts.nbytes == 0) continue;
          if (ts.file != cur_file) {
            if (cur_fd >= 0) ::close(cur_fd);
            std::string full = root_ + "/" + ts.file;
            cur_fd = ::open(full.c_str(), O_RDONLY);
            if (cur_fd < 0) { fail("open failed: " + full); break; }
            cur_file = ts.file;
          }
          int64_t done = 0;
          while (done < ts.nbytes) {
            int64_t take = std::min(chunk_sz, ts.nbytes - done);
#ifndef FPR_CPU_STUB
            cudaEventSynchronize(ev[buf_i]);
#endif
            char* dst_h = static_cast<char*>(stag[buf_i]);
            int64_t rd = 0;
            while (rd < take) {
              ssize_t n = ::pread(cur_fd, dst_h + rd, static_cast<size_t>(take - rd), ts.file_offset + done + rd);
              if (n <= 0) { fail("pread failed on " + cur_file); break; }
              rd += n;
            }
            if (!ok.load()) break;
            if (!dry_verify_pread && slab.base) {
              char* dst_d = static_cast<char*>(slab.base) + jb.slab_off + done;
#ifndef FPR_CPU_STUB
              cudaMemcpyAsync(dst_d, dst_h, static_cast<size_t>(take), cudaMemcpyHostToDevice, stream);
              cudaEventRecord(ev[buf_i], stream);
#else
              std::memcpy(dst_d, dst_h, static_cast<size_t>(take));
#endif
            }
            done += take;
            local_bytes += take;
            buf_i ^= 1;
          }
        }
        if (cur_fd >= 0) ::close(cur_fd);
#ifndef FPR_CPU_STUB
        cudaStreamSynchronize(stream);
        for (int b = 0; b < 2; ++b) { cudaEventDestroy(ev[b]); cudaFreeHost(stag[b]); }
        cudaStreamDestroy(stream);
#else
        for (int b = 0; b < 2; ++b) std::free(stag[b]);
#endif
        r_bytes.fetch_add(local_bytes);
      };
      if (tpr == 1) {
        worker_fn();
      } else {
        std::vector<std::thread> sub;
        sub.reserve(tpr);
        for (int w = 0; w < tpr; ++w) sub.emplace_back(worker_fn);
        for (auto& w : sub) w.join();
      }
      tot_bytes.fetch_add(r_bytes.load());
      tot_tensors.fetch_add(static_cast<int64_t>(jobs.size()));
    });
  }
  for (auto& th : threads) th.join();

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (stats) {
    stats->total_bytes = tot_bytes.load();
    stats->num_tensors = tot_tensors.load();
    stats->wall_s = dt;
    stats->gbps = dt > 0.0 ? (static_cast<double>(stats->total_bytes) / 1e9 / dt) : 0.0;
  }
  if (!ok.load()) {
    if (err) *err = first_err;
    return false;
  }
  return true;
}

const TensorView* WeightLoader::get(int rank, const std::string& key, const std::string& name) const {
  if (rank < 0 || rank >= static_cast<int>(slabs_.size())) return nullptr;
  auto it = slabs_[rank].tensors.find(key + ":" + name);
  return it == slabs_[rank].tensors.end() ? nullptr : &it->second;
}

}  // namespace fpr::rt
