"""hsdt_c1k: C1 wide-k lane HSD (FPR_C1_KMAX > spec_k) on top of hsdt_c1m3e.HSDT.

Architecture (zero duplicate checkpoint weights, lossless C1 <-> multi-seq transitions):
  - `self` (`self.main = self`): standard hsdt_c1m3e.HSDT at `k = spec_k` (e.g., 3, 4, or 5) for multi-sequence
    decode / mixed steps and narrow C1 fallback steps (when FPR_ADAPTIVE_K=1 keeps low-acceptance C1 at spec_k).
  - `self.lane`: single-sequence (`seq_buckets=(1,)`) hsdt_c1m3e.HSDT at `k = FPR_C1_KMAX` (5 or 7) using the
    matching wide-k c1d3 megakernel (`s8m_nox2_k5` for k=5, `s8m_nox2_k7` for k=7) and `ctx3f` fused context KV.
  - Shared GPU weights & sampler state: `self.lane` reuses `self.main`'s `vhead` / `dhead` / `emb` / `ranks0`
    weight tensors (so VRAM overhead is < 150 MB) and shares `st[r]` (sized to `max(k, C1_KMAX)`) so C1 wide <->
    multi-seq transitions are 100% lossless with zero extra draft-cache copies.

Engine side (already wired in engine.py):
  FPR_C1_KMAX=7 ENG_HSDT_MOD=hsdt_c1k ENG_HSDT=mhcf,par,dmask,xg,c1d=s8m_nox2,ctxtp,dhead,ctx3f
"""
from __future__ import annotations

import os

import torch

import hsdt_c1m3e as _M

C1D3_KINDS = _M.C1D3_KINDS


def _lane_c1d_kind(k_max: int) -> str | None:
    if k_max == 3:
        return "s8m_nox2"
    if k_max == 5:
        return "s8m_nox2_k5"
    if k_max == 7:
        return "s8m_nox2_k7"
    return None


class HSDT(_M.HSDT):
    """hsdt_c1m3e.HSDT + optional wide-k single-sequence C1 lane (`self.lane`) when FPR_C1_KMAX > k."""

    def __init__(self, devs, reader, cfg, window_pools=None, max_seqs=80, k=3, draft_head="e4m3",
                 seq_buckets=(8, 16, 28, 32, 48, 64, 80), mode="peer", ncta=8, max_tail_rows=1024, prep=None,
                 fuse_rs=None, mhc_split=None, mhc2=None, moe_mode="route2"):
        super().__init__(devs, reader, cfg, window_pools=window_pools, max_seqs=max_seqs, k=k, draft_head=draft_head,
                         seq_buckets=seq_buckets, mode=mode, ncta=ncta, max_tail_rows=max_tail_rows, prep=prep,
                         fuse_rs=fuse_rs, mhc_split=mhc_split, mhc2=mhc2, moe_mode=moe_mode)
        self.main = self
        self.lane = None
        c1_kmax = int(os.environ.get("FPR_C1_KMAX", "0") or 0)
        if c1_kmax > k:
            # Build single-sequence wide-k lane (seq_buckets=(1,)) with minimal scratch footprint.
            # Cap lane buckets so DraftRank/heads only allocate for D_max = 1 sequence (S_max = c1_kmax + 1).
            old_cap = os.environ.get("FPR_HSD_CAP_BUCKETS")
            os.environ["FPR_HSD_CAP_BUCKETS"] = "1"
            try:
                lane = _M.HSDT(devs, reader, cfg, window_pools=window_pools, max_seqs=max_seqs, k=c1_kmax,
                               draft_head=draft_head, seq_buckets=(1,), mode=mode, ncta=ncta,
                               max_tail_rows=max(c1_kmax + 1, 16), prep=prep, fuse_rs=fuse_rs,
                               mhc_split=mhc_split, mhc2=mhc2, moe_mode=moe_mode)
            finally:
                if old_cap is None:
                    os.environ.pop("FPR_HSD_CAP_BUCKETS", None)
                else:
                    os.environ["FPR_HSD_CAP_BUCKETS"] = old_cap
            # Share read-only weight tensors (head, embed, drafter blocks) with main to avoid VRAM duplication,
            # and share per-slot sampler cache + by_slot + next_ids (sized to c1_kmax) for lossless lane transitions.
            for r in range(len(self.devs)):
                lane.emb[r] = self.emb[r]
                lane.vhead[r].w = self.vhead[r].w
                if hasattr(self.dhead[r], "w") and hasattr(lane.dhead[r], "w"):
                    lane.dhead[r].w = self.dhead[r].w
                if hasattr(self.dhead[r], "wq") and hasattr(lane.dhead[r], "wq"):
                    lane.dhead[r].wq = self.dhead[r].wq
                    lane.dhead[r].ws = self.dhead[r].ws
                for nm in ("main_proj", "main_norm", "final_norm", "blocks", "cos_sin"):
                    setattr(lane.ranks0[r], nm, getattr(self.ranks0[r], nm))
                # Share c1_kmax-sized draft cache/logits and per-slot/next_ids tables (temp/seeds stay per-HSD blob views).
                self.st[r].cache = lane.st[r].cache
                self.st[r].token_logit = lane.st[r].token_logit
                self.st[r].lse = lane.st[r].lse
                lane.by_slot[r].fill_(-1)
                self.by_slot[r] = lane.by_slot[r]
                self.next_ids[r] = lane.next_ids[r]
            lane._is_c1_lane = True
            self.lane = lane
            torch.cuda.empty_cache()

    def configure(self, **kw):
        super().configure(**kw)
        if self.lane is not None:
            lane_kw = dict(kw)
            kind = _lane_c1d_kind(self.lane.k)
            if kind is not None and lane_kw.get("c1d"):
                lane_kw["c1d"] = kind
            else:
                lane_kw["c1d"] = False
            # Prefer fused ctx3f on the C1 lane for lower context-KV latency
            if lane_kw.get("ctx3"):
                lane_kw["ctx3"] = "fused"
            self.lane.configure(**lane_kw)

    def bind_pools(self, window_pools):
        super().bind_pools(window_pools)
        if self.lane is not None:
            self.lane.bind_pools(window_pools)

    def reset(self):
        super().reset()
        if self.lane is not None:
            self.lane.reset()

    def for_rows(self, n_rows: int):
        """Return self.lane for widened C1 steps (n_rows == lane.k + 1), else self.main."""
        if self.lane is not None and n_rows == self.lane.k + 1:
            return self.lane
        return self.main


def parse_switches(spec):
    return _M.parse_switches(spec)


def __getattr__(name):
    return getattr(_M, name)
