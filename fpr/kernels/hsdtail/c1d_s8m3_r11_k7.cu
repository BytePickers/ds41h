// R11 C1 DSpark drafter megakernel for k=7 (NRM=8, WIN=135, TOPK=3, NE=128):
// srv8m Hopper C1M_WGREG (208/88, cuts STACK 248->16) + C1M_AK 48 (5->3 attn passes) + C1M_CML + C1M_NO_FOUT + C1M_ARP,
// keeping c1moe_x2j (36 items/expert -> zero load imbalance at TOPK=3).
#define C1M_NRM 8
#define C1M_NOTIM
#define C1M_SPIN_RLX
#define C1M_ARP
#define C1M_WGREG
#define C1M_WGREG_C 208
#define C1M_WGREG_P 88
#define C1M_AK 32
#define C1M_CML
#define C1M_NSF 4
#define C1M_NE 128
#define C1M_TOPK 3
#define C1M_WIN 135
#define C1M_TKA 0
#define C1S_CLS 2
#define C1S_OGMC
#define C1M_DENSE_A5 "c1dense_a5_e8.inc"
#define C1M_ONLY_FULL
#define C1M_DEP_B16 0
#define C1M_NO_FOUT
#define C1M_RTL
#define C1M_RTF
#define C1M_FONE_H
#define C1M_DU
#define C1M_FIMG
#define C1M_RNP
#define C1M_NWP
#define C1M_LBM
#define C1S_RTS2
#define C1S_GPF
#define C1S_T6W
#define C1S_SVC
#define C1M_MOE_PRODUCE "c1moe_x2j_produce.inc"
#define C1M_MOE_CONSUME "c1moe_x2j_consume.inc"
#include "../c1mega/srv8m/c1mega_depn.cu"
