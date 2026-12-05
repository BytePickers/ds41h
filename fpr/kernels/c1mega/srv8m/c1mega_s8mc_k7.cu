// R10 C1 wide lane (FPR_C1_KMAX=7 -> NRM=8 rows): true hardware QGMMA.64x8x32 (WgF8<8>) W4A8 MoE on 2 warpgroups
// (THR=320, STAGE=20480, 4608B SW64 himg, 0 F2FP/HMUL2 in routed+shared GEMM1/GEMM2), AK=64 1-pass attention + CML + uearly.
#define C1M_NRM 8
#define C1M_QGMMA
#define C1M_SPIN_RLX
#define C1M_ARP
#define C1M_WGREG
#define C1M_WGREG_C 208
#define C1M_WGREG_P 88
#define C1M_AK 64
#define C1M_NSF 5
#define C1M_NOTIM
#define C1M_ONE_BODY
#define C1IDX_MMA
#define X2T_NGRAB 132
#define X2Y_B 0
#define X2T_TAILK 0
#define C1M_CML
#define C1M_UNIT_EARLY
#define C1S_CLS 2
#define C1S_OGMC
#define C1M_FN_FRAG2
#define C1M_DENSE_A5 "c1dense_a5_e8.inc"
#define C1M_DEP_IX
#define C1M_HOOKS "c1hooks_ix.inc"
#define C1M_ONLY_FULL
#define C1M_DEP_B16 113   // (1 wqkv | 16 qb8 | 32 woa8 | 64 wob8; sh = FP8!)
#define C1M_WQKV_F8BF     // R11: stream FP8 wqkv (-367 MB/step) x natural bf16 A2 img (keeps C1IDX_X1IMG intact!)
#define C1M_NO_FOUT       // R11: skip unread a.fout global stores in F_img (-3.2 MB/step)
#define C1M_MOE_DEFS "c1moe_qgmma_fn.cuh"
#define C1M_MOE_PRODUCE "c1moe_qgmma_produce.inc"
#define C1M_MOE_CONSUME "c1moe_qgmma_consume.inc"
#define C1M_RTL
#define C1M_RTF
#define C1M_FONE_H
#define C1M_DU
#define C1M_FIMG
#define C1M_RNP
#define C1M_NWP
#define C1M_OWNSTG
#define C1M_STF
#define C1M_LBM
#define C1IDX_NO_V14
#define C1IDX_X1EARLY
#define C1IDX_ARRM
#define C1M_DENSE_A3 "c1dense_a3_l.inc"
#define C1M_DENSE_F1 "c1dense_f1_l8.inc"
#define C1M_DENSE_F2 "c1dense_f2_u8.inc"
#define C1S_RTS2
#define C1S_RT1T
#define C1S_GPF
#define C1S_T6W
#define C1S_SVC
#include "c1mega_depn.cu"
