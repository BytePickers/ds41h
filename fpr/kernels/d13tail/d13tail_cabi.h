// d13tail_cabi.h -- C ABI of kernels/d13tail/d13tail.cu, per fpr/engine/mixed_cxx/fpr_cabi.h.
// Steady owner-rank decode prep (graph T' fused into 1 CTA, ~9 us).
#pragma once
#include "../../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  FprCall c;
  int64_t* rslot; const int64_t* rbase; int32_t n_rslot; int32_t pad0_;
  int32_t* b_start; const int32_t* sbase; int32_t n_sbase; int32_t pad1_;
  int64_t* tok; const int64_t* dt; int64_t dt_stride; int32_t n_tok; int32_t pad2_;
  const int64_t* next_ids;
  const int32_t* slot; const int32_t* row0; const int32_t* nrows;
  const int64_t* start; const int64_t* replay; const int64_t* cached;
  const int32_t* counts;
  int32_t* ring; const int32_t* ops; const int32_t* dbt; int64_t dbt_stride;
  const int32_t* nc; int32_t R; int32_t pad3_; int64_t scratch;
  int64_t* pos; int64_t* own; int32_t* si; int32_t* sl; int64_t* paged;
  int64_t* start_o; int32_t* seq; int32_t* err;
  int32_t has_seqs; int32_t pad4_;
  const int64_t* nb; const uint8_t* valid; int32_t* sl1; int32_t* sl2;
  int64_t* cs1; int64_t* cs2;
} FprD13tailArgs;

const FprExtTable* fpr_d13tail_table(void);

#ifdef __cplusplus
}
#endif
