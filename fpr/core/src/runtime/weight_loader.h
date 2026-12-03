// weight_loader.h: Pure-C++ parallel 4-GPU weight loader over $PHYS_WCACHE (R8 Track 1B).
//
// Zero Python, zero PyTorch, zero disk duplication:
//   - Parses wcache_index.json (file, offset, nbytes, shape, dtype per tensor).
//   - Allocates one contiguous aligned HBM slab per GPU (cudaMalloc) — zero allocator fragmentation.
//   - Spawns 1 worker thread per GPU, streaming tensors directly via pread() -> double-buffered
//     64 MiB pinned staging -> cudaMemcpyAsync at full PCIe Gen5 speed (~25 GB/s per GPU).
//   - Compiles with -DFPR_CPU_STUB=1 on CPU-only hosts for offline verification without GPUs.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fpr::rt {

struct TensorSpec {
  std::string file;     // basename inside wcache root
  std::string key;      // wcache key (e.g. "L0_r0_raw_experts_v1")
  std::string name;     // tensor field path inside key (e.g. "w13")
  int64_t file_offset = 0;
  int64_t nbytes = 0;
  std::vector<int64_t> shape;
  std::string dtype;
};

struct TensorView {
  void* ptr = nullptr;  // device pointer (or host malloc ptr under FPR_CPU_STUB=1)
  int64_t nbytes = 0;
  std::vector<int64_t> shape;
  std::string dtype;
  int device = -1;
};

struct RankSlab {
  int device = 0;
  void* base = nullptr;
  int64_t total_bytes = 0;
  std::unordered_map<std::string, TensorView> tensors;  // key + ":" + name -> TensorView
};

struct LoadStats {
  int64_t total_bytes = 0;
  int64_t num_tensors = 0;
  double wall_s = 0.0;
  double gbps = 0.0;
};

class WeightLoader {
 public:
  WeightLoader() = default;
  ~WeightLoader();
  WeightLoader(const WeightLoader&) = delete;
  WeightLoader& operator=(const WeightLoader&) = delete;

  // Parse wcache_index.json produced by wcache_indexer.py.
  bool load_index(const std::string& index_json_path, std::string* err);

  // Load requested wcache keys onto each rank in parallel (rank_keys[r] = keys to place on GPU r).
  // If dry_verify_pread is true (CPU stub mode), verifies pread() throughput without allocating 87 GB RAM.
  bool load_ranks(const std::vector<std::vector<std::string>>& rank_keys,
                  LoadStats* stats = nullptr, std::string* err = nullptr,
                  bool dry_verify_pread = false);

  const TensorView* get(int rank, const std::string& key, const std::string& name) const;
  const RankSlab& slab(int rank) const { return slabs_[rank]; }
  size_t num_indexed_keys() const { return index_.size(); }
  const std::string& root() const { return root_; }

 private:
  void free_slabs();
  std::string root_;
  std::unordered_map<std::string, std::vector<TensorSpec>> index_;
  std::vector<RankSlab> slabs_;
};

}  // namespace fpr::rt
