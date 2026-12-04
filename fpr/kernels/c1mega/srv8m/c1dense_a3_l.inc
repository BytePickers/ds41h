// c1dense_a3_l.inc: c1dense_a3.inc with the q_a | wkv rows written as polled data
// (parity buffers [2][NRM][1792], the other parity reset to L16_SENT) + the C1M_TS stamp 41. Same values
// c1dense_a3.inc: A3 q_a | wkv (replicated on every GPU): CTA c < 112 owns output columns 16c .. 16c + 15 of [1280 q_a | 512 kv].
//  C1M_DPART 0 (producer, warp NCW lane 0, inside the layer loop): a (this layer's Args), c, slot(bytes) / sbase(s) / S.full[s],
//    tma3d / bulk, pol, ++it per stage. Today: 10 bf16 stages (TM_WQKV16, B16 bit 0) or 5 fp8 stages (TM_WQKV + 32 B scales).
//  C1M_DPART 1 (consumers, inside `if (c < 112) {`, followed by arrive(C_QA)): in: img (the A2 image: f16 P8 x 2^S.pv[n], or natural
//    bf16 when B16(a, wqkv16, 0)), NR, w, lane, g, t4, cwait() / crel(), S.red; out: a.qakv[n * 1792 + col] bf16 (descaled).
// Default = the code as it was in c1mega.cu, verbatim. Variants: a wrapper .cu that defines C1M_DENSE_A3 to
// another file, then includes the deployment wrapper (see c1mega_x2hq29.cu).
#if C1M_DPART == 0
      // A3: q_a | wkv tile c (16 rows x 5120): 5 chunks of 1024 K (fp8) or 10 chunks of 512 K (the engine's bf16)
#ifdef C1M_WQKV_F8BF
      if (c < 112)
        for (int kc = 0; kc < 5; ++kc) {
          const uint32_t s = slot(16 * 1024 + 32), b = sbase(s), fb = su32(&S.full[s]);
          tma3d(b, a.tm + TM_WQKV, 0, 16 * c, 8 * kc, fb, pol);
          bulk(b + L_D_S, a.wqkv_s + (size_t)((16 * c) / 32) * 160 + 32 * kc, 32, fb, pol);
          ++it;
        }
#else
      if (c < 112 && B16(a, wqkv16, 0))
        for (int kc = 0; kc < 10; ++kc) {
          const uint32_t s = slot(16 * 512 * 2), b = sbase(s), fb = su32(&S.full[s]);
          tma3d(b, a.tm + TM_WQKV16, 0, 16 * c, 8 * kc, fb, pol);
          ++it;
        }
      else if (c < 112)
        for (int kc = 0; kc < 5; ++kc) {
          const uint32_t s = slot(16 * 1024 + 32), b = sbase(s), fb = su32(&S.full[s]);
          tma3d(b, a.tm + TM_WQKV, 0, 16 * c, 8 * kc, fb, pol);
          bulk(b + L_D_S, a.wqkv_s + (size_t)((16 * c) / 32) * 160 + 32 * kc, 32, fb, pol);
          ++it;
        }
#endif
#else
      float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
      const bool b16 = B16(a, wqkv16, 0);
#ifdef C1M_WQKV_F8BF
      // FP8 TM_WQKV (5 stages, -367 MB/step) x natural bf16 A2 img (keeps C1IDX_X1IMG intact!)
      for (int kc = 0; kc < 5; ++kc) {
        const uint32_t st = cwait();
        const int kofs = 1024 * kc;
        for (int kb = w; kb < 32; kb += NCW) {
          unsigned b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
          if (g < NR) {
            const uint32_t ba = img + g * IMS + (kofs + 32 * kb) * 2 + 4 * t4;
            b00 = lds32(ba); b01 = lds32(ba + 16);
            b10 = lds32(ba + 32); b11 = lds32(ba + 48);
          }
          unsigned sb;
          asm volatile("ld.shared.u8 %0, [%1];" : "=r"(sb) : "r"(st + L_D_S + kb));
          const unsigned m2 = scale_m2b(sb);
          const int j0 = (kb & 3) << 1;
          const uint32_t r0 = st + (kb >> 2) * 2048 + g * 128 + ((j0 ^ g) << 4);
          const uint32_t r1 = st + (kb >> 2) * 2048 + g * 128 + (((j0 | 1) ^ g) << 4);
          unsigned short lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo0) : "r"(r0 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi0) : "r"(r0 + 8 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo1) : "r"(r0 + 1024 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi1) : "r"(r0 + 1024 + 8 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo2) : "r"(r1 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi2) : "r"(r1 + 8 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo3) : "r"(r1 + 1024 + 2 * t4));
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi3) : "r"(r1 + 1024 + 8 + 2 * t4));
          unsigned a0, a1, a2, a3;
          e4m3x4_to_bf((unsigned)lo0 | ((unsigned)hi0 << 16), m2, a0, a2);
          e4m3x4_to_bf((unsigned)lo1 | ((unsigned)hi1 << 16), m2, a1, a3);
          hmma_bf16(acc[0], a0, a1, a2, a3, b00, b01);
          e4m3x4_to_bf((unsigned)lo2 | ((unsigned)hi2 << 16), m2, a0, a2);
          e4m3x4_to_bf((unsigned)lo3 | ((unsigned)hi3 << 16), m2, a1, a3);
          hmma_bf16(acc[0], a0, a1, a2, a3, b10, b11);
        }
        crel();
      }
#else
#ifdef C1M_DU
      if (b16)   // (C1M_DU: two stages per wait / release, loads hoisted; the same MMA order)
        for (int kc = 0; kc < 10; kc += 2) {
          const uint32_t st0 = cwait(), st1 = cwait1();
          dense16_c1u(acc[0], st0, img, 512 * kc, NR, w, lane);
          dense16_c1u(acc[0], st1, img, 512 * (kc + 1), NR, w, lane);
          crel();
          crel();
        }
      else
#endif
      for (int kc = 0; kc < (b16 ? 10 : 5); ++kc) {
        const uint32_t st = cwait();
        if (b16) dense16_chunk<1>(acc, st, 0, 32, img, 512 * kc, NR, w, lane);
        else dense_chunk<1>(acc, st, 0, 32, st + L_D_S, 32, img, 1024 * kc, NR, w, lane);
        crel();
      }
#endif
#ifdef C1M_TS
      stamp(41);   // (diagnostic builds: the chunk loop done)
#endif
      reduce_warps<1>(acc, S.red, w, lane);
      if (w == 0)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int row = g + 8 * (i >> 1), n = 2 * t4 + (i & 1);
#ifdef C1M_QAL
          if (n < NR) {   // (C1M_QAL: this layer's parity, relaxed; the other parity back to the sentinel)
            st_rlx_h(a.qakv + ((size_t)par * NRM + n) * 1792 + 16 * c + row,
                     __float2bfloat16_rn(b16 ? acc[0][i] : acc[0][i] * pow2i(-S.pv[n])));
            a.qakv[((size_t)(par ^ 1u) * NRM + n) * 1792 + 16 * c + row] = __ushort_as_bfloat16(L16_SENT);
          }
#else
          if (n < NR) a.qakv[(size_t)n * 1792 + 16 * c + row] = __float2bfloat16_rn(b16 ? acc[0][i] : acc[0][i] * pow2i(-S.pv[n]));
#endif
        }
#endif
