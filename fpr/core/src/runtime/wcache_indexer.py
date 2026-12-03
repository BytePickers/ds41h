#!/usr/bin/env python3
"""wcache_indexer.py: One-time offline CPU indexer for $PHYS_WCACHE -> wcache_index.json.

Inspects the uncompressed PyTorch ZIP records in $PHYS_WCACHE without loading tensor bytes
into RAM (zero GPU, zero disk duplication!) and emits a flat JSON manifest mapping every
cache key & tensor path to {file, offset, nbytes, shape, dtype} for pure-C++ WeightLoader.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import torch


def _collect_tensors(obj, prefix: str, out: list):
    if torch.is_tensor(obj):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            _collect_tensors(v, p, out)
    elif isinstance(obj, tuple) and hasattr(obj, "_fields"):
        for f in obj._fields:
            p = f"{prefix}.{f}" if prefix else f
            _collect_tensors(getattr(obj, f), p, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]" if prefix else f"[{i}]"
            _collect_tensors(v, p, out)


def index_one(pt_path: str) -> dict | None:
    obj = torch.load(pt_path, mmap=True, map_location="cpu", weights_only=False)
    ts: list[tuple[str, torch.Tensor]] = []
    _collect_tensors(obj, "", ts)
    if not ts:
        return None
    with open(pt_path, "rb") as fh:
        rd = torch._C.PyTorchFileReader(fh)
        offs = sorted(rd.get_record_offset(r) for r in rd.get_all_records() if r.startswith("data/"))
    ptrs = sorted({t.untyped_storage().data_ptr() for _, t in ts if t.untyped_storage().nbytes() > 0})
    if not ptrs or not offs:
        return None
    base = ptrs[0] - offs[0]
    entries = []
    total_bytes = 0
    for name, t in ts:
        if not t.is_contiguous():
            continue
        nbytes = int(t.numel() * t.element_size())
        off = int(t.untyped_storage().data_ptr() - base + t.storage_offset() * t.element_size()) if nbytes else 0
        entries.append({
            "name": name,
            "offset": off,
            "nbytes": nbytes,
            "shape": [int(x) for x in t.shape],
            "dtype": str(t.dtype).replace("torch.", ""),
        })
        total_bytes += nbytes
    return {"file": os.path.basename(pt_path), "total_bytes": total_bytes, "tensors": entries}


def main() -> int:
    wdir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PHYS_WCACHE", "/data/claude-ds/fpr_native_port/wcache")
    out_p = sys.argv[2] if len(sys.argv) > 2 else os.path.join(wdir, "wcache_index.json")
    t0 = time.monotonic()
    pts = sorted(glob.glob(os.path.join(wdir, "*.pt")))
    # Index only the active serving keys (raw_experts, dense, mhc, engram, idxw, head/dspark)
    keys = {}
    tot_b = 0
    tot_t = 0
    for p in pts:
        key = os.path.splitext(os.path.basename(p))[0]
        try:
            rec = index_one(p)
        except Exception as e:
            print(f"SKIP {key}: {e}", file=sys.stderr)
            continue
        if rec:
            keys[key] = rec
            tot_b += rec["total_bytes"]
            tot_t += len(rec["tensors"])
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    with open(out_p, "w") as f:
        json.dump({"root": wdir, "keys": keys}, f)
    print(f"Indexed {len(keys)} wcache files ({tot_t:,d} tensors, {tot_b/1e9:.2f} GB) -> {out_p} in {time.monotonic()-t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
