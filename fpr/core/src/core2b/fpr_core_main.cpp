// fpr_core_main.cpp: 100% pure-C++ standalone Engine Core binary (R8 Track 1 — ZERO Python, ZERO vLLM!).
//
// Links directly against:
//   - fpr::kvimpl::OwnedKVManager (kv_manager.cpp)
//   - fpr::RankScheduler (rank_scheduler.cpp)
//   - fpr::core2b::NativeWorker + FakeNd (or nd::Engine + C++ FprEngine in Phase 1B/1C)
//   - fpr::make_core (core.cc, lifecycle.cc, blockhash.cc, grammar.cc, v1wire.cc)
//   - fpr::core2b::Server (server.cc, libzmq)
//
// Together with `fpr_launch` and `frontend_cxx`, this forms a 100% zero-Python C++ serving stack:
//   fpr_launch (C++) -> frontend_cxx (C++) <--- ZMQ IPC ---> fpr_core_cxx (C++)
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "blockhash.h"
#include "core.h"
#include "fake_nd.h"
#include "geometry.h"
#include "kv.h"
#include "native_worker.h"
#include "sched_config.h"
#include "server.h"
#include "tables.h"
#include "../kv/kv_manager.h"
#include "../scheduler/rank_scheduler.h"
#include "../v1wire/msgpack.h"

namespace {

std::atomic<int> g_sig{0};
void on_sig(int s) { g_sig.store(s); }

std::string env_or(const char* k, const std::string& def = "") {
  const char* v = std::getenv(k);
  return (v && *v) ? std::string(v) : def;
}

double mono_s() {
  using C = std::chrono::steady_clock;
  return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

// Parse vocab_size from model's config.json (simple key scan, zero external JSON dep needed).
int32_t read_vocab_size(const std::string& model_dir) {
  std::ifstream f(model_dir + "/config.json");
  if (!f.is_open()) return 129280;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  size_t pos = s.find("\"vocab_size\"");
  if (pos == std::string::npos) return 129280;
  pos = s.find(':', pos);
  if (pos == std::string::npos) return 129280;
  int v = std::atoi(s.c_str() + pos + 1);
  return v > 0 ? v : 129280;
}

std::string encode_ready_response(int64_t max_model_len, int64_t num_gpu_blocks, int64_t block_size,
                                  int64_t world_size, int64_t max_num_seqs, int64_t max_batched_tokens) {
  fpr::mp::Writer w;
  w.map(15);
  auto kv_i = [&](const char* k, int64_t v) { w.str(k); w.i64(v); };
  auto kv_s = [&](const char* k, const char* v) { w.str(k); w.str(v); };
  kv_i("max_model_len", max_model_len);
  kv_i("num_gpu_blocks", num_gpu_blocks);
  kv_i("block_size", block_size);
  kv_s("dtype", "bfloat16");
  kv_s("vllm_version", "0.32.0-fpr-r8-cxx");
  kv_i("world_size", world_size);
  kv_i("data_parallel_size", 1);
  kv_i("tensor_parallel_size", 1);
  kv_i("pipeline_parallel_size", 1);
  kv_i("decode_context_parallel_size", 1);
  kv_i("data_parallel_rank", 0);
  kv_i("max_num_seqs", max_num_seqs);
  kv_i("max_num_batched_tokens", max_batched_tokens);
  kv_i("kv_cache_size_tokens", num_gpu_blocks * block_size);
  kv_i("effective_attention_block_size", block_size);
  return std::move(w.buf);
}

}  // namespace

int main(int argc, char** argv) {
  const double t0 = mono_s();
  bool fake_mode = true;
  std::string model = env_or("FPR_MODEL", env_or("MODEL"));
  int64_t max_model_len = std::atoll(env_or("FPR_MAX_MODEL_LEN", "655360").c_str());
  int32_t max_seqs = std::atoi(env_or("NATIVE_SEATS", env_or("MAX_SEQS", "256")).c_str());
  int32_t spec_k = std::atoi(env_or("FPR_SPEC_K", "3").c_str());
  int64_t max_batched_tokens = std::atoll(env_or("MAX_BATCHED_TOKENS", "25856").c_str());
  double sim_step_ms = 0.5;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--fake") fake_mode = true;
    else if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--max-model-len" && i + 1 < argc) max_model_len = std::atoll(argv[++i]);
    else if (a == "--max-seqs" && i + 1 < argc) max_seqs = std::atoi(argv[++i]);
    else if (a == "--spec-k" && i + 1 < argc) spec_k = std::atoi(argv[++i]);
    else if (a == "--sim-step-ms" && i + 1 < argc) sim_step_ms = std::atof(argv[++i]);
  }

  const std::string ipc_in = env_or("FPR_IPC_IN");
  const std::string ipc_out = env_or("FPR_IPC_OUT");
  if (ipc_in.empty() || ipc_out.empty()) {
    std::fprintf(stderr, "[fpr_core_cxx] ERROR: FPR_IPC_IN and FPR_IPC_OUT must be set\n");
    return 2;
  }

  const int32_t vocab = read_vocab_size(model);

  // 1. Geometry + OwnedKVManager + RankScheduler (100% pure C++)
  fpr::Geometry geom;
  geom.max_model_len = max_model_len;
  geom.spec_k = spec_k;
  geom.draft_window_tokens = spec_k;
  geom.max_seqs = max_seqs;
  if (fake_mode) {
    geom.kv_bytes_per_rank = 64LL * 1024 * 1024 * 8;  // ~4,096 paged pages on CPU
    geom.window_pool_bytes = 64LL * 1024 * 1024;
    geom.state_pool_slots = 64;
  }
  const fpr::KVGeometry kvg = fpr::kv_geometry(geom);
  const int64_t num_gpu_blocks = kvg.paged.num_pages;

  auto kv = std::make_unique<fpr::kvimpl::OwnedKVManager>(kvg);
  auto* kv_raw = kv.get();

  fpr::CostParams cost;
  fpr::SchedConfig scfg;
  auto rs = std::make_unique<fpr::RankScheduler>(geom, cost, scfg, std::move(kv));

  // 2. NativeWorker + FakeNd (pure C++; Phase 1B/1C swaps FakeNd -> nd::Engine + C++ FprEngine!)
  fpr::core2b::SimConfig sim;
  sim.step_ms = sim_step_ms;
  auto nd = std::make_unique<fpr::core2b::FakeNd>(vocab, spec_k, /*seed=*/0, sim);
  fpr::core2b::NativeWorkerConfig nw_cfg;
  nw_cfg.k1 = spec_k + 1;
  auto worker = std::make_unique<fpr::core2b::NativeWorker>(nd.get(), nw_cfg);

  // 3. Core + ZMQ Server (100% pure C++, zero Python!)
  fpr::CoreConfig ccfg;
  ccfg.lifecycle.num_spec_tokens = spec_k;
  ccfg.lifecycle.max_model_len = max_model_len;
  ccfg.lifecycle.page_tokens = static_cast<int32_t>(geom.page_tokens);
  ccfg.lifecycle.vocab_size = vocab;
  ccfg.lifecycle.t0_mono = t0;
  ccfg.lifecycle.log_stats = true;
  ccfg.structured_outputs = false;  // tokenizer_info loaded when xgrammar enabled
  ccfg.engine_index = 0;

  // Static utilities expected by frontend_cxx
  {
    fpr::mp::Val tasks = fpr::mp::Val::arr_();
    tasks.a.push_back(fpr::mp::Val::str_("generate"));
    ccfg.static_utilities["get_supported_tasks"] = std::move(tasks);
    ccfg.static_utilities["phys_sampling_caps"] = fpr::mp::Val::arr_();
  }

  auto bb = [kv_raw](const fpr::StepPlan& plan, int rank, fpr::StepBatch* out) -> fpr::Status {
    return fpr::build_step_batch(plan, *kv_raw, rank, out);
  };
  const int32_t blk_toks = static_cast<int32_t>(geom.page_tokens);
  fpr::core::BlockHasher hasher = [blk_toks](const fpr::core::VReq& r, std::vector<fpr::Hash>* keys) {
    fpr::core::BlockKeyCtx ctx;
    ctx.salt = r.cache_salt;
    if (r.skip_reading_prefix_cache) ctx.private_rid = r.rid;
    ctx.block_tokens = blk_toks;
    fpr::core::extend_block_keys(ctx, r.all, keys);
  };

  std::string err;
  auto core = fpr::make_core(ccfg, std::move(rs), bb, std::move(worker),
                             fpr::core::kv_facade_of([kv_raw]() -> const fpr::IKVManager* { return kv_raw; }),
                             hasher, &err);
  if (!core) {
    std::fprintf(stderr, "[fpr_core_cxx] make_core failed: %s\n", err.c_str());
    return 1;
  }

  fpr::core2b::ServerConfig sc;
  sc.inputs = {ipc_in};
  sc.outputs = {ipc_out};
  sc.identity = std::string("\x00\x00", 2);
  sc.ready_payload = encode_ready_response(max_model_len, num_gpu_blocks, geom.page_tokens,
                                           geom.n_ranks, max_seqs, max_batched_tokens);
  sc.poll_ms = 50;

  fpr::core2b::Server srv;
  if (!srv.start(sc, &err)) {
    std::fprintf(stderr, "[fpr_core_cxx] Server::start failed: %s\n", err.c_str());
    return 1;
  }
  srv.attach(core.get());
  core->start();

  std::fprintf(stderr, "[fpr_core_cxx] 100%% pure-C++ engine up in %.3f s (0 Python, 0 vLLM! vocab=%d k=%d pages=%lld)\n",
               mono_s() - t0, vocab, spec_k, (long long)num_gpu_blocks);
  std::fflush(stderr);

  struct sigaction sa{};
  sa.sa_handler = on_sig;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
  ::signal(SIGPIPE, SIG_IGN);

  int rc = 0;
  while (g_sig.load() == 0) {
    std::string why = core->fatal();
    if (!why.empty()) {
      std::fprintf(stderr, "[fpr_core_cxx] fatal: %s\n", why.c_str());
      srv.dead();
      rc = 1;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  core->stop();
  srv.stop();
  std::fprintf(stderr, "[fpr_core_cxx] clean shutdown (in_msgs=%lld out_msgs=%lld)\n",
               (long long)srv.stats().in_msgs.load(), (long long)srv.stats().out_msgs.load());
  return rc;
}
