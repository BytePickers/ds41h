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
SMAX = int(os.environ.get("HSDT_C1D_SMAX", "0") or 0)


def _lane_c1d_kind(k_max: int) -> str | None:
    ov = os.environ.get("HSDT_LANE_C1D", "")
    if ov:
        return ov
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
        dyn_k = os.environ.get("FPR_DYN_K", "0") == "1"
        if c1_kmax > k:
            # Build wide-k lane HSD sharing read-only weights + persistent nd blobs/tables with self.main.
            # When FPR_DYN_K=1, include multi-seq lane buckets up to max_rank_seqs (default 40 -> C160 @ k=7).
            old_cap = os.environ.get("FPR_HSD_CAP_BUCKETS")
            os.environ["FPR_HSD_CAP_BUCKETS"] = "1"
            lane_max_d = int(os.environ.get("FPR_DYN_K_MAX_RANK_SEQS", "40") or 40)
            if dyn_k:
                lk1 = c1_kmax + 1
                max_rows = max(self.row_buckets)
                cand = sorted({1} | {b // lk1 for b in (8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 240, 256, 288, 320, 384, 512)
                                     if b % lk1 == 0 and b <= max_rows and b // lk1 <= lane_max_d})
                lane_sb = tuple(cand)
                lane_tail = max(max_tail_rows, max(lane_sb) * lk1)
            else:
                lane_sb = (1,)
                lane_tail = max(c1_kmax + 1, 16)
            try:
                lane = _M.HSDT(devs, reader, cfg, window_pools=window_pools, max_seqs=max_seqs, k=c1_kmax,
                               draft_head=draft_head, seq_buckets=lane_sb, mode=mode, ncta=ncta,
                               max_tail_rows=lane_tail, prep=prep, fuse_rs=fuse_rs,
                               mhc_split=mhc_split, mhc2=mhc2, moe_mode=moe_mode)
            finally:
                if old_cap is None:
                    os.environ.pop("FPR_HSD_CAP_BUCKETS", None)
                else:
                    os.environ["FPR_HSD_CAP_BUCKETS"] = old_cap
            # Share read-only weights, persistent nd blobs/tables (dblob/hblob/h_own/h_all/num_emitted/next_ids/by_slot),
            # and sampler output/cache buffers with self.main so nd runs BOTH k=3 and k=7 natively with zero duplicate blobs!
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
                # Share c1_kmax-sized draft cache/logits and per-slot/next_ids/num_emitted/sampled tables.
                self.st[r].cache = lane.st[r].cache
                self.st[r].token_logit = lane.st[r].token_logit
                self.st[r].lse = lane.st[r].lse
                lane.st[r].num_sampled = self.st[r].num_sampled
                self.st[r].sampled = lane.st[r].sampled
                lane.st[r].last = self.st[r].last
                lane.st[r].temp = self.st[r].temp
                lane.st[r].seeds = self.st[r].seeds
                lane.by_slot[r].fill_(-1)
                self.by_slot[r] = lane.by_slot[r]
                self.next_ids[r] = lane.next_ids[r]
                lane.num_emitted[r] = self.num_emitted[r]
                if self.h_own[r].shape[0] >= lane.h_own[r].shape[0]:
                    lane.h_own[r] = self.h_own[r]
                if self.h_all[r].shape[0] >= lane.h_all[r].shape[0]:
                    lane.h_all[r] = self.h_all[r]
            if hasattr(self, "_dblob") and hasattr(lane, "_dblob"):
                # Share main's persistent host/device table blob (sized to main's larger D_max/S_max/NT/MR)
                # so nd's single HsdPrep + H2D blob copy drives both main and lane graphs directly.
                if (self._dims["T"] >= lane._dims["T"] and self._dims["WD"] >= lane._dims["WD"]
                        and self._dims["D"] >= lane._dims["D"] and self._dims["NT"] >= lane._dims["NT"]
                        and self._dims["MR"] >= lane._dims["MR"]):
                    lane._dims = self._dims
                    lane._lay = self._lay
                    lane._nbytes = self._nbytes
                    lane._shared_end = self._shared_end
                    lane._hblob = self._hblob
                    lane._hv = self._hv
                    lane._hev = self._hev
                    lane._dblob = self._dblob
                    lane._dv = self._dv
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
