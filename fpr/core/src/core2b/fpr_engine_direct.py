#!/usr/bin/env python3
"""fpr_engine_direct.py: Direct zero-vLLM engine core bootstrap for fpr_launch (R8 Track 1A).

Connects directly to fpr_launch's ZMQ IPC sockets (FPR_IPC_IN / FPR_IPC_OUT) via C++ core2b::Server
and runs the C++ core2b::Core2b event loop without importing `vllm serve`, `vllm.v1.engine.core`,
Ray, FastAPI, Uvicorn, or `fpr/adapter/phys_*`.

Modes:
  --fake    CPU-only FakeNd engine (zero GPU usage; ideal for offline CI & protocol verification).
  --native  Full 4xH200 GPU engine (serve/worker.py + engine/engine.py + nd::Engine + mixed_cxx).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import signal
import sys
import time

import msgspec


def _load_so(name: str, directory: str):
    pat = os.path.join(directory, f"{name}*.so")
    matches = sorted(glob.glob(pat))
    if not matches:
        raise FileNotFoundError(f"no {pat}")
    spec = importlib.util.spec_from_file_location(name, matches[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _vocab_size(model_dir: str) -> int:
    cfg_p = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg_p):
        try:
            d = json.load(open(cfg_p))
            v = d.get("vocab_size") or (d.get("text_config") or {}).get("vocab_size")
            if v:
                return int(v)
        except Exception:
            pass
    return 129280


def _kv_dict(s: str) -> dict:
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if ":" in v and all(x.isdigit() for x in v.split(":")):
            out[k] = tuple(int(x) for x in v.split(":"))
        elif v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


class _DirectSchedShim:
    """Minimal zero-vLLM shim providing _plan(plan_t) and geometry fields for core2b_proc._Embedded."""

    def __init__(self, rs, geom, vocab_size: int, num_spec_tokens: int):
        self.rs = rs
        self.geom = geom
        self.vocab_size = int(vocab_size)
        self.num_spec_tokens = int(num_spec_tokens)
        self.mm = None

    def _plan(self, t):
        from interfaces import CPRole
        from kv_manager import CopyOp
        from scheduler import SeqWork, StepPlan
        POOLS = ("paged", "window", "state")
        step, work, copies, preempted, migrated, est_us, idle_frac = t
        p = StepPlan(step)
        for (rid, rank, kind, start, n, cached_upto, replay_start, last_chunk, score, forced, uid, known, cp, ims) in work:
            w = SeqWork(rid, rank, kind, start, n, cached_upto, replay_start, last_chunk, score, forced, uid, known)
            if cp is not None:
                g, crid, owner, subs, me = cp
                w.cp = CPRole(g, crid, owner, [tuple(s) for s in subs], me)
            if ims:
                w.images = tuple(tuple(x) for x in ims)
            p.work.append(w)
        p.copies = [CopyOp(POOLS[c[0]], c[1], c[2], c[3], c[4], c[5]) for c in copies]
        p.preempted = list(preempted)
        p.migrated = list(migrated)
        p.est_us, p.idle_frac = est_us, idle_frac
        return p


class _NullMM:
    """No-op MM shim when running text-only direct engine."""

    def admit(self, _frames):
        return None, "mm not enabled in direct mode"

    def free(self, _fin, _pre):
        return None

    def step(self, _view):
        return None


def _build_direct_embedded(sched, w, eng, ex, k1: int):
    """Build core2b_proc._Embedded (full native decode + native mixed + post() precapture/late-create)."""
    import core2b_proc as C2P
    emb = C2P._Embedded(sched, w, eng, ex, _NullMM(), k1)
    return emb, C2P._mixed_snap(eng)


def main() -> int:
    t0_boot = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="Run CPU-only FakeNd backend (no GPU)")
    ap.add_argument("--model", default=os.environ.get("FPR_MODEL", os.environ.get("MODEL", "")))
    ap.add_argument("--max-model-len", type=int, default=int(os.environ.get("FPR_MAX_MODEL_LEN", "655360")))
    ap.add_argument("--max-seqs", type=int, default=int(os.environ.get("NATIVE_SEATS", os.environ.get("MAX_SEQS", "256"))))
    ap.add_argument("--spec-k", type=int, default=int(os.environ.get("FPR_SPEC_K", "3")))
    ap.add_argument("--max-batched-tokens", type=int, default=int(os.environ.get("MAX_BATCHED_TOKENS", "25856")))
    args = ap.parse_args()

    ipc_in = os.environ.get("FPR_IPC_IN", "")
    ipc_out = os.environ.get("FPR_IPC_OUT", "")
    if not ipc_in or not ipc_out:
        print("[fpr_engine_direct] ERROR: FPR_IPC_IN and FPR_IPC_OUT must be set (by fpr_launch)", file=sys.stderr)
        return 2

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    phys = os.environ.get("PHYS_ROOT", os.path.join(repo, "fpr"))
    b2a = os.environ.get("PHYS_CXX_CORE2B_DIR", os.path.join(os.environ.get("DS41H_BUILD", os.path.join(repo, "build")), "b2a"))
    for p in (
        os.path.join(phys, "serve"),
        os.path.join(phys, "core", "src", "scheduler"),
        os.path.join(phys, "core", "src", "py"),
        os.path.join(phys, "core", "src", "core2b"),
        phys,
        repo,
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Load prebuilt C++ core2b, sched, kv modules directly (zero vllm imports!)
    X = _load_so("fpr_core2b", b2a)
    import geometry as G
    import scheduler as SC
    import cxx_sched as CS

    vocab = _vocab_size(args.model)
    geom = G.Geometry(max_model_len=args.max_model_len, spec_k=args.spec_k, max_seqs=args.max_seqs)
    if os.environ.get("PHYS_GEOM"):
        g_over = _kv_dict(os.environ["PHYS_GEOM"])
        import dataclasses
        valid = {f.name for f in dataclasses.fields(geom)}
        geom = dataclasses.replace(geom, **{k: v for k, v in g_over.items() if k in valid})

    scfg = SC.SchedConfig()
    sched_env = os.environ.get("PHYS_SCHED") or os.environ.get("FPR_SCHED", "")
    if sched_env:
        s_over = _kv_dict(sched_env)
        import dataclasses
        valid = {f.name for f in dataclasses.fields(scfg)}
        scfg = dataclasses.replace(scfg, **{k: v for k, v in s_over.items() if k in valid})

    cost = SC.CostModel()
    if os.environ.get("PHYS_COST"):
        for k, v in _kv_dict(os.environ["PHYS_COST"]).items():
            if hasattr(cost, k):
                setattr(cost, k, v)

    num_gpu_blocks = 4096
    rs = None
    eng = None
    worker_obj = None
    ex = None
    ndo = None
    emb = None

    if args.fake:
        # Pure CPU KV + C++ RankScheduler + C++ FakeNd (0 GPU memory, 0 PyTorch CUDA init)
        geom = G.SmallGeometry(
            max_model_len=args.max_model_len,
            spec_k=args.spec_k,
            max_seqs=args.max_seqs,
            paged_pages=num_gpu_blocks,
            window_pages=512,
            state_slots=64,
        )
        rs = CS.CxxRankScheduler(geom, cost, scfg)
        native_cfg = dict(kind="fake", vocab=vocab, k=args.spec_k, seed=0, sim_step_ms=1.0)
        print(f"[fpr_engine_direct] fake CPU mode ready in {time.monotonic()-t0_boot:.2f}s (vocab={vocab}, k={args.spec_k})", flush=True)
    else:
        import worker as W
        import dataclasses
        wcfg = W.WorkerConfig(model=args.model, engine_cls="engine.engine.Engine", async_mode=True)
        if os.environ.get("PHYS_WORKER_RESERVE"):
            wcfg = dataclasses.replace(wcfg, reserve_bytes=int(float(os.environ["PHYS_WORKER_RESERVE"])))
        kw_env = os.environ.get("PHYS_ENGINE_KW") or os.environ.get("PHYS_ENGINE") or os.environ.get("FPR_ENGINE", "")
        kw = _kv_dict(kw_env)
        if kw:
            wcfg = dataclasses.replace(wcfg, engine_kw=dict(wcfg.engine_kw or {}, **kw))
        worker_obj = W.Worker(wcfg, geom, "engine", max_rows=512, log=lambda *a: print("[worker]", *a, flush=True))
        geom = worker_obj.geom
        eng = worker_obj.backend
        num_gpu_blocks = int(geom.pools()[0].num_pages)
        rs = CS.CxxRankScheduler(geom, cost, scfg)
        sched_shim = _DirectSchedShim(rs, geom, vocab, args.spec_k)

        nd_dir = os.environ.get("PHYS_CXX_ND_DIR", os.path.join(repo, "packages", "nd", "fpr", "core", "src", "nd"))
        if nd_dir not in sys.path:
            sys.path.insert(0, nd_dir)
        import nd_cxx
        import nd_export
        if os.environ.get("PHYS_CXX_ND_PREBUILT", "1") == "1":
            nd_cxx._X = _load_so("fpr_nd", os.path.join(nd_dir, "build", "nd"))
            nd_cxx._X2 = _load_so("fpr_nd2", os.path.join(nd_dir, "build", "nd2"))
        ex = nd_export.Exporter(
            eng,
            n_gens=int(os.environ.get("PHYS_CXX_ND_GENS", "8192")),
            graph_capacity=int(os.environ.get("PHYS_CXX_ND_GRAPH_CAP", "65536")),
        )
        ndo = nd_cxx.ext2().Engine2b()
        emb, msnap = _build_direct_embedded(sched_shim, worker_obj, eng, ex, args.spec_k + 1)
        tb = worker_obj.tb
        native_cfg = dict(
            kind="nd",
            engine=ndo.iengine(),
            owner=ndo,
            handover=int(ex.ptr()),
            embedded=emb,
            k=args.spec_k,
            sources=[int(x) for x in tb.sources],
            stub_indexer=bool(tb.stub_indexer),
            full_block_tables=bool(tb.full_block_tables),
        )
        if os.environ.get("PHYS_CXX_MIXED_NATIVE", "1") == "1":
            native_cfg["mixed"] = True
            native_cfg["tail_bound"] = bool(getattr(sys.modules[type(eng).__module__], "TAIL_BOUND", True))
            if os.environ.get("PHYS_CXX_MIXED_EXEC", "1") == "1":
                native_cfg["mixed_exec"] = msnap
                try:
                    p1_dir = os.path.join(phys, "kernels", "p1")
                    if p1_dir not in sys.path:
                        sys.path.insert(0, p1_dir)
                    import p1k as _p1k
                    _p1k.build()
                except Exception as e:
                    print(f"[fpr_engine_direct] warning: p1k not loaded: {e}", flush=True)
                if os.environ.get("PHYS_CXX_MIXED_ASYNC", "1") == "1":
                    native_cfg["mixed_async"] = True
        print(f"[fpr_engine_direct] native 4xH200 engine ready in {time.monotonic()-t0_boot:.2f}s (blocks={num_gpu_blocks})", flush=True)

    # Wire-compatible EngineCoreReadyResponse msgpack (matches frontend_cxx/src/engine/protocol.cpp:258)
    ready_map = {
        "max_model_len": int(args.max_model_len),
        "num_gpu_blocks": int(num_gpu_blocks),
        "block_size": int(geom.page_tokens),
        "dtype": "bfloat16",
        "vllm_version": "0.32.0-fpr-r8-direct",
        "world_size": int(geom.n_ranks),
        "data_parallel_size": 1,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "data_parallel_rank": 0,
        "max_num_seqs": int(args.max_seqs),
        "max_num_batched_tokens": int(args.max_batched_tokens),
        "kv_cache_size_tokens": int(num_gpu_blocks * geom.page_tokens),
        "effective_attention_block_size": int(geom.page_tokens),
    }
    ready_payload = msgspec.msgpack.encode(ready_map)

    srv = X.Server()
    srv.start([ipc_in], [ipc_out], (0).to_bytes(2, "little"), ready_payload, 50)
    print(f"[fpr_engine_direct] core2b::Server connected ({ipc_in}, {ipc_out}) in {time.monotonic()-t0_boot:.2f}s", flush=True)

    cfg = {
        "k": int(args.spec_k),
        "max_model_len": int(args.max_model_len),
        "page_tokens": int(geom.page_tokens),
        "async": False,
        "log_stats": True,
        "spec_decode_metrics_level": "none",
        "include_finished_set": False,
        "grammar_hold": False,
        "grammar_max_frac": 0.5,
        "vocab_size": int(vocab),
        "t0": float(time.monotonic()),
        "sampling_caps": None,
        "static_utilities": {
            "get_supported_tasks": ("generate",),
            "phys_sampling_caps": [],
        },
        "native": native_cfg,
    }

    core = X.Core2b(cfg, rs._cx._ischeduler(), rs._cx.kv_capsule(), rs, None, [], None, 0)
    if emb is not None:
        emb.core = core
        if os.environ.get("PHYS_CXX_H1_EPOCH", "1") == "1" and hasattr(core, "set_h1_epoch"):
            try:
                EM_ = sys.modules[type(eng).__module__]
                mxh_ = EM_._mxh() if getattr(EM_, "MIXED_CXX_HEAD", False) else None
                if mxh_ is not None and hasattr(mxh_, "epoch_addr"):
                    core.set_h1_epoch(int(mxh_.epoch_addr()))
                    print("[fpr_engine_direct] H1 epoch fast path wired", flush=True)
            except Exception as e:
                print(f"[fpr_engine_direct] H1 epoch not wired: {e}", flush=True)
        emb.post()
        print(f"[fpr_engine_direct] post-init nd export done ({len(ex._state_of)} buckets) in {time.monotonic()-t0_boot:.2f}s", flush=True)
    srv.attach(core)
    core.start()
    print(f"[fpr_engine_direct] C++ core2b loop running (0 vllm serve!) in {time.monotonic()-t0_boot:.2f}s", flush=True)

    stop = False

    def _on_sig(signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        while not stop:
            for _ in range(64):
                if core.serve_python(0.2) <= 0:
                    break
            why = core.fatal()
            if why:
                raise RuntimeError(f"core2b fatal: {why}")
    finally:
        try:
            core.stop()
        finally:
            srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
