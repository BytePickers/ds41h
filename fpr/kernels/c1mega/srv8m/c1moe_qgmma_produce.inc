// c1moe_qgmma_produce.inc: Producer for true hardware QGMMA.64x8x32 (WgF8<8>) W4A8 MoE inside c1mega (NRM = 8).
// - Shared GEMM1: 72 halves (5 chunks of 512 K, FP8 sw13), same as x2r.
// - Routed GEMM1: Q1_NU = 18 items/expert (32 gate + 32 up = 64 rows = exact QGMMA M=64!), 10 chunks of 512 K
//   (TM_W13 box {128, 32, 2, 2} = 16,384 B + TM_S13 box {16, 32, 2} = 1,024 B -> 17,408 B/stage <= 20,480 B).
//   Zero scale double-buffer stall, zero proxy fence per stage, fine-grained dynamic work queue across 132 CTAs!
// - Routed GEMM2: ncols * 288 (w2) + ncols * 18 (s2) + 4,608 B (SW64 e4m3 himg: 9 k64 slabs x 512 B) <= 20,480 B.
// - Shared GEMM2: FP8 sw2 (header 5) overlapped inside the routed tail.
#ifndef X2T_NGRAB
#define X2T_NGRAB NCTA
#endif
#ifndef X2T_TAILK
#define X2T_TAILK 36
#endif
#ifndef X2T_TAIL0
#define X2T_TAIL0 56
#endif
#ifndef X2Y_B
#define X2Y_B 2
#endif
    constexpr int Q1_NU = SH_NU / 2;   // 18 items per expert (32 intermediates each)
    constexpr int C_X2G = 44;
    static_assert(STAGE >= 20480 && L_G2_H + 9 * 512 <= STAGE && L_S2_HM + SH_NU * NRM * 4 <= STAGE, "qgmma stage");
    // 1. Shared GEMM1 halves (items g = c + 128*i < 72, starting at CTA 56)
    for (int g = g1first(c); g < SH_NH; g += NWK) {
      const int u = g >> 1, hf = g & 1, i0 = 16 * u;
      for (int kc = 0; kc < 5; ++kc) {
        const int k0 = 2560 * hf + 512 * kc;
        const uint32_t s = slot(32 * 512 + 32), b = sbase(s), fb = su32(&S.full[s]);
        tma4d(b, a.tm + TM_SW13, 0, i0, k0 / 128, 0, fb, pol);
        bulk(b + L_SH1_S, a.sw13_s + (size_t)(i0 / 32) * 160 + k0 / 32, 16, fb, pol);
        bulk(b + L_SH1_S + 16, a.sw13_s + (size_t)(18 + i0 / 32) * 160 + k0 / 32, 16, fb, pol);
        ++it;
      }
    }
    // 2. Wait for consumers' top-6 routing
    mb_wait(su32(&S.route), (unsigned)(l & 1));
    {
      const int nexp = S.nexp;
      const int nrt = Q1_NU * nexp;
      // Stage headers [NS][2] ints live at end of ATTX (never written by async proxy -> zero proxy fence!)
      volatile int* const xh = reinterpret_cast<volatile int*>(imgp + NRM * IMS + ATTX - NS * 8);
      auto hslot = [&](int type, int value, unsigned bytes) -> uint32_t {
        const int s = (int)(it % NS);
        mb_wait(su32(&S.empty[s]), (unsigned)(((it / NS) & 1) ^ 1));
        xh[2 * s] = type, xh[2 * s + 1] = value;
        if (bytes)
          mb_expect(su32(&S.full[s]), bytes);
        else
          mb_arrive(su32(&S.full[s]));
        return (uint32_t)s;
      };
      int g2n = 0;
      auto g2_stage_nofence = [&](int j) {
        const int e = S.xid[j];
        const uint32_t s = hslot(2, j, ncols * 288 + ncols * 18 + 4608), b = sbase(s), fb = su32(&S.full[s]);
        bulk(b, a.w2 + ((size_t)e * D + col0) * 288, ncols * 288, fb, pol);
        bulk(b + L_G2_S, a.s2 + ((size_t)e * D + col0) * 18, ncols * 18, fb, pol);
        bulk_nc(b + L_G2_H, reinterpret_cast<const uint8_t*>(a.himg) + (size_t)j * 4608, 4608, fb);
        ++it;
      };
      auto ld_rlx_u = [](const unsigned* p) -> unsigned {
        unsigned v;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
      };
      auto g2_ready = [&]() {
        int n_rdy = 0;
        while (g2n + n_rdy < nexp && (int)(ld_rlx_u(a.cnt + C_H + g2n + n_rdy) - SH_NU * ncall) >= 0) ++n_rdy;
        if (n_rdy > 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
          for (int k = 0; k < n_rdy; ++k) g2_stage_nofence(g2n++);
        }
      };
      if (c < X2T_NGRAB && nrt > 0) {
        const int x2r_k = X2T_TAILK < nrt ? X2T_TAILK : nrt - 1;
        const int nrd = nrt - x2r_k;
        constexpr int X2T_BSPAN = 128 - X2T_TAIL0;
        int st_off = (c >= X2T_TAIL0 && c < 128) ? (c - X2T_TAIL0) : x2r_k;
        bool dyn = true;
        for (;;) {
          int q = -1;
          if (dyn) {
            q = (int)atomicAdd(a.cnt + C_X2G, 1u);
            if (q >= nrd) {
              if (q == nrd + X2T_NGRAB - 1) atomicExch(a.cnt + C_X2G, 0u);
              dyn = false;
            }
          }
          if (!dyn) {
            if (st_off >= x2r_k) break;
            q = nrd + st_off;
            st_off += X2T_BSPAN;
          }
          constexpr int XP = X2Y_B + 4;
          unsigned xpv[XP];
          const int xpj = g2n;
#pragma unroll
          for (int k = 0; k < XP; ++k) {
            xpv[k] = 0u;
            if (xpj + k < nexp) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(xpv[k]) : "l"(a.cnt + C_H + xpj + k) : "memory");
          }
          const int j = q / Q1_NU, i0 = 32 * (q % Q1_NU), e = S.xid[j];
          for (int kc = 0; kc < 10; ++kc) {   // 10 chunks of 512 K (2 k-blocks of 128 B x 32 gate + 32 up = 16,384 B + 1,024 B scales)
            const uint32_t s = hslot(1, q * 16 + kc, 16384 + 1024), b = sbase(s), fb = su32(&S.full[s]);
            tma4d(b, a.tm + TM_W13, 0, i0, 2 * kc, 2 * e, fb, pol);
            tma3d(b + 16384, a.tm + TM_S13, 16 * kc, i0, 2 * e, fb, pol);
            ++it;
          }
          int xk = 0;
#pragma unroll
          for (int k = 0; k < XP; ++k)
            if (xk == k && xpj + k < nexp && (int)(xpv[k] - SH_NU * ncall) >= 0) ++xk;
          if (xk > X2Y_B) {
            const int np = (xk - X2Y_B) & ~1;   // stage even pairs so wg0 (even j) & wg1 (odd j) overlap with 0 cbar stall!
            if (np > 0) {
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
              for (int k = 0; k < np; ++k) g2_stage_nofence(g2n++);
            }
          }
        }
      }
      g2_ready();
      spin_ge(a.cnt + C_SH, SH_NU * ncall);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      for (int ti = 0; ti < nt; ++ti) {   // Shared GEMM2 FP8 overlapped with routed tail (hsh+hmax staged ONCE into imgp[0..10368] on ti==0!)
        const unsigned hbytes = (ti == 0) ? (unsigned)(NR * IR * 2 + SH_NU * NRM * 4) : 0u;
        const uint32_t s = hslot(5, ti, 16 * IR + 32 + hbytes), b = sbase(s), fb = su32(&S.full[s]);
        bulk(b, a.sw2 + (size_t)(col0 + 16 * ti) * IR, 16 * IR, fb, pol);
        bulk(b + L_S2_S, a.sw2_s + (size_t)((col0 + 16 * ti) / 32) * 32, 32, fb, pol);
        if (ti == 0) {
          bulk_nc(su32(imgp), a.hsh, NR * IR * 2, fb);
          bulk_nc(su32(imgp) + NR * IR * 2, a.hmax, SH_NU * NRM * 4, fb);
        }
        ++it;
      }
      while (g2n < nexp) {
        spin_ge(a.cnt + C_H + g2n, SH_NU * ncall);
        int n_rdy = 1;
        while (g2n + n_rdy < nexp && (int)(ld_rlx_u(a.cnt + C_H + g2n + n_rdy) - SH_NU * ncall) >= 0) ++n_rdy;
        if (n_rdy > 1) asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        for (int k = 0; k < n_rdy; ++k) g2_stage_nofence(g2n++);
      }
      hslot(3, 0, 0u);   // END
      ++it;
    }
