// c1moe_qgmma_fn.cuh: Zero-spill, branch-free 2x2 PS=2 hardware QGMMA.64x8x32 W4A8 MoE consumer (NRM = 8, 2 warpgroups).
// - Single __noinline__ entry c1moe_qgmma_run (1 call/layer -> 0 per-chunk call/spill overhead).
// - All hot inner loops (sh1, g1, g2) are branch-free (clamped warp row index instead of if(active)/if(wl<2))
//   and use compact P[2][2][4] + A[2][4] in registers -> ZERO LDL/STL spills, full instruction scheduling
//   of LDS + FP4 unpack + FFMA inside QGMMA latency!
// - sh2 runs 6-warp parallel across 18 k-blocks (3 kb/warp).

static __device__ __forceinline__ void qmma8_sw64_sync(float (&d)[4], const unsigned (&a)[4], uint32_t slab_base,
                                                       int bo, int g, int t4) {
  const unsigned b0 = lds32(slab_base + sw64(g, bo + 4 * t4));
  const unsigned b1 = lds32(slab_base + sw64(g, bo + 16 + 4 * t4));
  d[0] = 0.f; d[1] = 0.f; d[2] = 0.f; d[3] = 0.f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#ifdef C1M_QG_NOINL
#define C1M_QG_ATTR __noinline__
#else
#define C1M_QG_ATTR __forceinline__
#endif

template <bool USE_QGMMA>
static __device__ C1M_QG_ATTR void c1moe_qgmma_run(Smem& S, char* ring, char* imgp, long* it_io,
                                                    unsigned long long* st_w_io, unsigned long long* tim_p, unsigned ncall,
                                                    int c, int nt, int NR) {
  constexpr int NS = LayCfg<true>::NS, ATTX = LayCfg<true>::ATTX;
  static_assert(NCW == 8 && NCWX == 8 && NRM == 8, "c1moe_qgmma: 2 warpgroups (8 consumer warps), NRM=8");
  const Args& a = S.args;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int wg = w >> 2, wl = w & 3;
  const uint32_t ring_u = su32(ring), img = su32(imgp + IMG_Q_OFF);
  const unsigned dlo_img = __shfl_sync(~0u, (img & 0x3FFFFu) >> 4, 0);
  long it = *it_io;
  unsigned long long st_w = *st_w_io;
  const bool has_tim = (tim_p != nullptr);
  auto cbar_ = []() { asm volatile("bar.sync 1, 256;" ::: "memory"); };
  auto cwait_ = [&]() -> uint32_t {
    const int s = (int)(it % NS);
    const unsigned pr = (unsigned)((it / NS) & 1);
    if (has_tim && tid == 0 && !mb_test(su32(&S.full[s]), pr)) {
      const unsigned long long tw0 = gtime();
      mb_wait(su32(&S.full[s]), pr);
      st_w += gtime() - tw0;
    } else {
      mb_wait(su32(&S.full[s]), pr);
    }
    return ring_u + s * STAGE;
  };
  auto crel_ = [&]() {
    __syncwarp();
    if (lane == 0) mb_arrive(su32(&S.empty[(int)(it % NS)]));
    ++it;
  };

  // 0. Zero-spill 1-barrier BF16 -> SW64 e4m3 at imgp + IMG_Q_OFF (runs after S.route while TMA loads sh1/w13)
  fimage_qgmma_fn(imgp, S.pv, NR, tid);
  cbar_();

  // 1. Shared GEMM1 (branch-free 2x2 PS=2 QGMMA; wl>=2 clamps to wl=0 and discards output)
  const int wl_sh = wl < 2 ? wl : 0;
  for (int gq = g1first(c); gq < SH_NH; gq += NWK) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int u = gq >> 1, hf = gq & 1;
    for (int kc = 0; kc < 5; ++kc) {
      const uint32_t st = cwait_();
      const int sb0 = 40 * hf + 8 * kc + 4 * wg;
      float P[2][2][4];
      float sc[2][2];
#pragma unroll
      for (int gr = 0; gr < 4; ++gr) {
        const int ps = gr & 1;
        unsigned A[2][4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int kb = 8 * wg + 2 * gr + q;
          const uint32_t off = (kb >> 2) * 2048 + g * 128 + (((((kb & 3) << 1) | (t4 >> 1)) ^ g) << 4) + ((t4 & 1) << 3);
          const uint32_t ra = st + wl_sh * 8192 + off;
          const uint2 wgv = lds64(ra), whv = lds64(ra + 1024);
          A[q][0] = __byte_perm(wgv.x, wgv.y, 0x6420); A[q][1] = __byte_perm(whv.x, whv.y, 0x6420);
          A[q][2] = __byte_perm(wgv.x, wgv.y, 0x7531); A[q][3] = __byte_perm(whv.x, whv.y, 0x7531);
          unsigned sb_;
          asm volatile("ld.shared.u8 %0, [%1];" : "=r"(sb_) : "r"(st + L_SH1_S + wl_sh * 16 + kb));
          sc[ps][q] = ue8m0(sb_);
        }
        if constexpr (USE_QGMMA) {
          wg_fence();
          qgmma8_sw64(P[ps][0], A[0], dlo_img + (unsigned)((sb0 + gr) * 32));
          qgmma8_sw64(P[ps][1], A[1], dlo_img + (unsigned)((sb0 + gr) * 32 + 2));
          wg_commit();
          if (gr > 0) {
            wg_wait<1>();
            const int pps = ps ^ 1;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              reg_fence4(P[pps][q]);
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[i] = fmaf(P[pps][q][i], sc[pps][q], acc[i]);
            }
          }
        } else {
          const uint32_t sl_u = img + (unsigned)((sb0 + gr) * 512);
          qmma8_sw64_sync(P[0][0], A[0], sl_u, 0, g, t4);
          qmma8_sw64_sync(P[0][1], A[1], sl_u, 32, g, t4);
#pragma unroll
          for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(P[0][q][i], sc[ps][q], acc[i]);
        }
      }
      if constexpr (USE_QGMMA) {
        wg_wait<0>();
        crel_();
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          reg_fence4(P[1][q]);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[i] = fmaf(P[1][q][i], sc[1][q], acc[i]);
        }
      } else {
        crel_();
      }
    }
    if (wg == 1 && wl < 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) S.red[(wl * 32 + lane) * 4 + i] = acc[i];
    }
    cbar_();
    if (wg == 0 && wl < 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float tot = acc[i] + S.red[(wl * 32 + lane) * 4 + i];
        const int row = 16 * wl + g + 8 * (i >> 1), n = 2 * t4 + (i & 1);
        if (n < NR) a.shp[((size_t)gq * 32 + row) * NRM + n] = tot * pow2i(6 - S.pv[n]);
      }
    }
    cbar_();
    if (tid == 0) {
      unsigned tk;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(tk) : "l"(a.cnt + C_SHT + u) : "memory");
      S.ticket = (int)(tk & 1u);
    }
    cbar_();
    if (S.ticket) {
      if (tid < 16 * NRM) {
        const int i = tid & 15, n = tid >> 4;
        float m = 0.f;
        if (n < NR) {
          const float g0 = __ldcg(a.shp + ((size_t)(2 * u) * 32 + i) * NRM + n);
          const float g1 = __ldcg(a.shp + ((size_t)(2 * u + 1) * 32 + i) * NRM + n);
          const float u0 = __ldcg(a.shp + ((size_t)(2 * u) * 32 + 16 + i) * NRM + n);
          const float u1 = __ldcg(a.shp + ((size_t)(2 * u + 1) * 32 + 16 + i) * NRM + n);
          const float gf = bfr(g0 + g1), uf = bfr(u0 + u1);
          const float ga = fminf(gf, 10.f), ua = fminf(fmaxf(uf, -10.f), 10.f);
          const bf16 hb = __float2bfloat16_rn(ga / (1.f + expf(-ga)) * ua);
          a.hsh[(size_t)n * IR + 16 * u + i] = hb;
          m = fabsf(__bfloat162float(hb));
        }
#pragma unroll
        for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
        if (i == 0 && n < NR) a.hmax[u * NRM + n] = m;
      }
      cbar_();
      if (tid == 0) red_rel(a.cnt + C_SH, 1u);
    }
  }

  // 2. Routed + Shared GEMM2 loop
  constexpr int Q1_NU = SH_NU / 2;
  const uint32_t xh_u = su32(imgp + NRM * IMS + ATTX - NS * 8);
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  const int half1 = wl >> 1, rbase1 = (wl & 1) * 16;
  const int r0_g1 = rbase1 + g;
  const bool g2_act = wl < nt;
  const int r0_g2 = 16 * (g2_act ? wl : 0) + g;
  const float iv0 = (2 * t4 < NR) ? pow2i(12 - S.pv[2 * t4]) : 0.f;
  const float iv1 = (2 * t4 + 1 < NR) ? pow2i(12 - S.pv[2 * t4 + 1]) : 0.f;
  int g1_ep = 0;
  float sh2_scg = 1.f;
  int sh2_ph[2] = {0, 0};
  for (;;) {
    const uint32_t st = cwait_();
    const uint2 hv = lds64(xh_u + 8 * (uint32_t)(it % NS));
    const int typ = (int)hv.x, val = (int)hv.y;
    if (typ == 3) {   // END
      crel_();
      break;
    }
    if (typ == 2) {   // Routed GEMM2: branch-free 2x2 PS=2 over 9 slabs (wg0 even, wg1 odd)
      const int j = val;
      if ((j & 1) != wg) {
        crel_();
        continue;
      }
      const unsigned dlo_h = __shfl_sync(~0u, ((st + L_G2_H) & 0x3FFFFu) >> 4, 0);
      const uint32_t wg_base = st + r0_g2 * 288 + 4 * t4;
      const uint32_t wh_base = wg_base + 8 * 288;
      const uint32_t sg_base = st + L_G2_S + r0_g2 * 18;
      const uint32_t sh_base = sg_base + 8 * 18;
      float gacc[4] = {0.f, 0.f, 0.f, 0.f};
      float P[2][2][4];
      unsigned short psg = 0, psh = 0;
#pragma unroll
      for (int gr = 0; gr < 9; ++gr) {
        const int ps = gr & 1;
        unsigned short sg2, sh2;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(sg2) : "r"(sg_base + 2 * gr));
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(sh2) : "r"(sh_base + 2 * gr));
        const unsigned wg0 = lds32(wg_base + 32 * gr);
        const unsigned wh0 = lds32(wh_base + 32 * gr);
        const unsigned wg1 = lds32(wg_base + 32 * gr + 16);
        const unsigned wh1 = lds32(wh_base + 32 * gr + 16);
        unsigned A[2][4];
        A[0][0] = fp4_lo_e4m3(wg0); A[0][1] = fp4_lo_e4m3(wh0);
        A[0][2] = fp4_hi_e4m3(wg0); A[0][3] = fp4_hi_e4m3(wh0);
        A[1][0] = fp4_lo_e4m3(wg1); A[1][1] = fp4_lo_e4m3(wh1);
        A[1][2] = fp4_hi_e4m3(wg1); A[1][3] = fp4_hi_e4m3(wh1);
        if constexpr (USE_QGMMA) {
          wg_fence();
          qgmma8_sw64(P[ps][0], A[0], dlo_h + (unsigned)(gr * 32));
          qgmma8_sw64(P[ps][1], A[1], dlo_h + (unsigned)(gr * 32 + 2));
          wg_commit();
          if (gr > 0) {
            wg_wait<1>();
            const int pps = ps ^ 1;
            const float sg0 = __uint_as_float(((unsigned)psg & 0xffu) << 23);
            const float sh0 = __uint_as_float(((unsigned)psh & 0xffu) << 23);
            const float sg1 = __uint_as_float(((unsigned)psg >> 8) << 23);
            const float sh1 = __uint_as_float(((unsigned)psh >> 8) << 23);
            reg_fence4(P[pps][0]);
            gacc[0] = fmaf(P[pps][0][0], sg0, gacc[0]); gacc[1] = fmaf(P[pps][0][1], sg0, gacc[1]);
            gacc[2] = fmaf(P[pps][0][2], sh0, gacc[2]); gacc[3] = fmaf(P[pps][0][3], sh0, gacc[3]);
            reg_fence4(P[pps][1]);
            gacc[0] = fmaf(P[pps][1][0], sg1, gacc[0]); gacc[1] = fmaf(P[pps][1][1], sg1, gacc[1]);
            gacc[2] = fmaf(P[pps][1][2], sh1, gacc[2]); gacc[3] = fmaf(P[pps][1][3], sh1, gacc[3]);
          }
          psg = sg2, psh = sh2;
        } else {
          const uint32_t sl_u = st + L_G2_H + (unsigned)(gr * 512);
          qmma8_sw64_sync(P[0][0], A[0], sl_u, 0, g, t4);
          qmma8_sw64_sync(P[0][1], A[1], sl_u, 32, g, t4);
          const float sg0 = __uint_as_float(((unsigned)sg2 & 0xffu) << 23);
          const float sh0 = __uint_as_float(((unsigned)sh2 & 0xffu) << 23);
          const float sg1 = __uint_as_float(((unsigned)sg2 >> 8) << 23);
          const float sh1 = __uint_as_float(((unsigned)sh2 >> 8) << 23);
          gacc[0] = fmaf(P[0][0][0], sg0, gacc[0]); gacc[1] = fmaf(P[0][0][1], sg0, gacc[1]);
          gacc[2] = fmaf(P[0][0][2], sh0, gacc[2]); gacc[3] = fmaf(P[0][0][3], sh0, gacc[3]);
          gacc[0] = fmaf(P[0][1][0], sg1, gacc[0]); gacc[1] = fmaf(P[0][1][1], sg1, gacc[1]);
          gacc[2] = fmaf(P[0][1][2], sh1, gacc[2]); gacc[3] = fmaf(P[0][1][3], sh1, gacc[3]);
        }
      }
      if constexpr (USE_QGMMA) wg_wait<0>();
      crel_();
      if (g2_act) {
        if constexpr (USE_QGMMA) {
          const float sg0 = __uint_as_float(((unsigned)psg & 0xffu) << 23);
          const float sh0 = __uint_as_float(((unsigned)psh & 0xffu) << 23);
          const float sg1 = __uint_as_float(((unsigned)psg >> 8) << 23);
          const float sh1 = __uint_as_float(((unsigned)psh >> 8) << 23);
          reg_fence4(P[0][0]);
          gacc[0] = fmaf(P[0][0][0], sg0, gacc[0]); gacc[1] = fmaf(P[0][0][1], sg0, gacc[1]);
          gacc[2] = fmaf(P[0][0][2], sh0, gacc[2]); gacc[3] = fmaf(P[0][0][3], sh0, gacc[3]);
          reg_fence4(P[0][1]);
          gacc[0] = fmaf(P[0][1][0], sg1, gacc[0]); gacc[1] = fmaf(P[0][1][1], sg1, gacc[1]);
          gacc[2] = fmaf(P[0][1][2], sh1, gacc[2]); gacc[3] = fmaf(P[0][1][3], sh1, gacc[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int row = g + 8 * (i >> 1), n = 2 * t4 + (i & 1);
          const int kk = S.xk[j][n];
          if (n < NR && kk >= 0)
            S.Ybf[n][kk][16 * wl + row] = __float2bfloat16_rn(gacc[i] * (S.wts[n][kk] * 16.f));
        }
      }
      continue;
    }
    if (typ == 5) {   // Shared GEMM2 FP8 tile ti = val: 6-warp parallel over 18 k-blocks (3 per warp)
      const int ti = val;
      if (ti == 0) cbar_();
      if (w < 6) {
        if (ti == 0) {
          float m = 0.f;
          if (g < NR)
            for (int u = 0; u < SH_NU; ++u) m = fmaxf(m, *(const float*)(imgp + NR * IR * 2 + (u * NRM + g) * 4));
          sh2_scg = pow2i(p_of(m));
        }
        const float scg = sh2_scg;
        float accs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kbi = 0; kbi < 3; ++kbi) {
          const int kb = 3 * w + kbi;
          uint4 bv = make_uint4(0u, 0u, 0u, 0u);
          if (g < NR) bv = p8_f16(*(const uint4*)(imgp + g * IR * 2 + (32 * kb + 8 * t4) * 2), scg);
          const uint32_t ra = st + g * IR + kb * 32 + 8 * t4;
          const uint2 wgv = lds64(ra), whv = lds64(ra + 8 * IR);
          const unsigned pg_ = __byte_perm(wgv.x, wgv.y, 0x6420), qg = __byte_perm(wgv.x, wgv.y, 0x7531);
          const unsigned ph_ = __byte_perm(whv.x, whv.y, 0x6420), qh = __byte_perm(whv.x, whv.y, 0x7531);
          unsigned g02, g46, h02, h46, g13, g57, h13, h57;
          cvt_e4m3x4(pg_, g02, g46); cvt_e4m3x4(ph_, h02, h46);
          cvt_e4m3x4(qg, g13, g57); cvt_e4m3x4(qh, h13, h57);
          float tmp[4] = {0.f, 0.f, 0.f, 0.f};
          mma16816(tmp, g02, h02, g46, h46, bv.x, bv.y);
          mma16816(tmp, g13, h13, g57, h57, bv.z, bv.w);
          unsigned sbb;
          asm volatile("ld.shared.u8 %0, [%1];" : "=r"(sbb) : "r"(st + L_S2_S + kb));
          const float sc = ue8m0(sbb);
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) accs[i2] = fmaf(tmp[i2], sc, accs[i2]);
        }
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) S.red[(w * 32 + lane) * 4 + i2] = accs[i2];
      }
      cbar_();
      if (w == 0) {
        if (ti == 0) {
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int n = 2 * t4 + q;
            float m = 0.f;
            if (n < NR)
              for (int u = 0; u < SH_NU; ++u) m = fmaxf(m, *(const float*)(imgp + NR * IR * 2 + (u * NRM + n) * 4));
            sh2_ph[q] = p_of(m);
          }
        }
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          float tot = 0.f;
#pragma unroll
          for (int ww = 0; ww < 6; ++ww) tot += S.red[(ww * 32 + lane) * 4 + i2];
          const int row = g + 8 * (i2 >> 1), n = 2 * t4 + (i2 & 1);
          if (n < NR) S.shbf[n][16 * ti + row] = __float2bfloat16_rn(tot * pow2i(-sh2_ph[i2 & 1]));
        }
      }
      crel_();
      cbar_();
      continue;
    }
    // typ == 1: Routed GEMM1 (branch-free 2x2 PS=2 QGMMA)
    const int q = val >> 4, kc = val & 15, j = q / Q1_NU, i0 = 32 * (q % Q1_NU);
    {
      const uint32_t sb_base = st + 16384 + half1 * 512 + r0_g1 * 16 + 8 * wg;
      const uint2 sg8 = lds64(sb_base), sh8 = lds64(sb_base + 8 * 16);
      const uint32_t wbase = st + half1 * 8192 + wg * 4096 + r0_g1 * 128 + 4 * t4;
      const int sl0 = 8 * kc + 4 * wg;
      float P[2][2][4];
#pragma unroll
      for (int gr = 0; gr < 4; ++gr) {
        const int ps = gr & 1;
        unsigned A[2][4];
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
          const uint32_t ra = wbase + (((2 * gr + qq) ^ g) << 4);
          const unsigned wgv = lds32(ra), whv = lds32(ra + 1024);
          A[qq][0] = fp4_lo_e4m3(wgv); A[qq][1] = fp4_lo_e4m3(whv);
          A[qq][2] = fp4_hi_e4m3(wgv); A[qq][3] = fp4_hi_e4m3(whv);
        }
        if constexpr (USE_QGMMA) {
          wg_fence();
          qgmma8_sw64(P[ps][0], A[0], dlo_img + (unsigned)((sl0 + gr) * 32));
          qgmma8_sw64(P[ps][1], A[1], dlo_img + (unsigned)((sl0 + gr) * 32 + 2));
          wg_commit();
          if (gr > 0) {
            wg_wait<1>();
            const int pps = ps ^ 1, pgr = gr - 1;
            const unsigned sgw = (pgr < 2) ? sg8.x : sg8.y;
            const unsigned shw = (pgr < 2) ? sh8.x : sh8.y;
            const int sh0 = (pgr & 1) * 16;
            const float sg0 = __uint_as_float(((sgw >> sh0) & 0xffu) << 23);
            const float sh0f = __uint_as_float(((shw >> sh0) & 0xffu) << 23);
            const float sg1 = __uint_as_float(((sgw >> (sh0 + 8)) & 0xffu) << 23);
            const float sh1f = __uint_as_float(((shw >> (sh0 + 8)) & 0xffu) << 23);
            reg_fence4(P[pps][0]);
            acc1[0] = fmaf(P[pps][0][0], sg0, acc1[0]); acc1[1] = fmaf(P[pps][0][1], sg0, acc1[1]);
            acc1[2] = fmaf(P[pps][0][2], sh0f, acc1[2]); acc1[3] = fmaf(P[pps][0][3], sh0f, acc1[3]);
            reg_fence4(P[pps][1]);
            acc1[0] = fmaf(P[pps][1][0], sg1, acc1[0]); acc1[1] = fmaf(P[pps][1][1], sg1, acc1[1]);
            acc1[2] = fmaf(P[pps][1][2], sh1f, acc1[2]); acc1[3] = fmaf(P[pps][1][3], sh1f, acc1[3]);
          }
        } else {
          const uint32_t sl_u = img + (unsigned)((sl0 + gr) * 512);
          qmma8_sw64_sync(P[0][0], A[0], sl_u, 0, g, t4);
          qmma8_sw64_sync(P[0][1], A[1], sl_u, 32, g, t4);
          const unsigned sgw = (gr < 2) ? sg8.x : sg8.y;
          const unsigned shw = (gr < 2) ? sh8.x : sh8.y;
          const int sh0 = (gr & 1) * 16;
          const float sg0 = __uint_as_float(((sgw >> sh0) & 0xffu) << 23);
          const float sh0f = __uint_as_float(((shw >> sh0) & 0xffu) << 23);
          const float sg1 = __uint_as_float(((sgw >> (sh0 + 8)) & 0xffu) << 23);
          const float sh1f = __uint_as_float(((shw >> (sh0 + 8)) & 0xffu) << 23);
          acc1[0] = fmaf(P[0][0][0], sg0, acc1[0]); acc1[1] = fmaf(P[0][0][1], sg0, acc1[1]);
          acc1[2] = fmaf(P[0][0][2], sh0f, acc1[2]); acc1[3] = fmaf(P[0][0][3], sh0f, acc1[3]);
          acc1[0] = fmaf(P[0][1][0], sg1, acc1[0]); acc1[1] = fmaf(P[0][1][1], sg1, acc1[1]);
          acc1[2] = fmaf(P[0][1][2], sh1f, acc1[2]); acc1[3] = fmaf(P[0][1][3], sh1f, acc1[3]);
        }
      }
      if constexpr (USE_QGMMA) {
        wg_wait<0>();
        crel_();
        const float sg0 = __uint_as_float(((sg8.y >> 16) & 0xffu) << 23);
        const float sh0f = __uint_as_float(((sh8.y >> 16) & 0xffu) << 23);
        const float sg1 = __uint_as_float((sg8.y >> 24) << 23);
        const float sh1f = __uint_as_float((sh8.y >> 24) << 23);
        reg_fence4(P[1][0]);
        acc1[0] = fmaf(P[1][0][0], sg0, acc1[0]); acc1[1] = fmaf(P[1][0][1], sg0, acc1[1]);
        acc1[2] = fmaf(P[1][0][2], sh0f, acc1[2]); acc1[3] = fmaf(P[1][0][3], sh0f, acc1[3]);
        reg_fence4(P[1][1]);
        acc1[0] = fmaf(P[1][1][0], sg1, acc1[0]); acc1[1] = fmaf(P[1][1][1], sg1, acc1[1]);
        acc1[2] = fmaf(P[1][1][2], sh1f, acc1[2]); acc1[3] = fmaf(P[1][1][3], sh1f, acc1[3]);
      } else {
        crel_();
      }
    }
    if (kc != 9) continue;
    const int roff = (g1_ep++ & 1) ? 768 : 0;
    if (wg == 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i) S.red[roff + (wl * 32 + lane) * 4 + i] = acc1[i], acc1[i] = 0.f;
    } else if (wl >= 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) S.red[roff + ((wl + 2) * 32 + lane) * 4 + i] = acc1[i], acc1[i] = 0.f;
    }
    cbar_();
    if (wg == 0 && wl < 2) {
      uint8_t* const hb = reinterpret_cast<uint8_t*>(a.himg) + (size_t)j * 4608;
      uint8_t* const sh = reinterpret_cast<uint8_t*>(S.red + 1536);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = 16 * wl + g + 8 * (i >> 1), n = 2 * t4 + (i & 1);
        const float gv = acc1[i] + S.red[roff + (wl * 32 + lane) * 4 + i];
        const float uv = S.red[roff + ((wl + 4) * 32 + lane) * 4 + i] + S.red[roff + ((wl + 2) * 32 + lane) * 4 + i];
        acc1[i] = 0.f;
        const int kk = row & 31;
        const int L = (kk & 1) ? 16 + (kk >> 1) : (kk >> 1);
        uint8_t h8 = 0u;
        if (n < NR && S.xk[j][n] >= 0) {
          const float iv = (i & 1) ? iv1 : iv0;
          const float gt = fminf(gv * iv, 10.f);
          const float up = fminf(fmaxf(uv * iv, -10.f), 10.f);
          h8 = (uint8_t)__nv_cvt_float_to_fp8(__fdividef(gt, 1.f + __expf(-gt)) * up * 4.f, __NV_SATFINITE, __NV_E4M3);
        }
        sh[n * 32 + L] = h8;
      }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      if (tid < 16) {
        const int n = tid >> 1, h16 = tid & 1;
        *reinterpret_cast<uint4*>(hb + (i0 >> 6) * 512 + sw64(n, (i0 & 32) + h16 * 16)) =
            *reinterpret_cast<const uint4*>(sh + n * 32 + h16 * 16);
      }
      if (wl == 0) {
        __syncwarp();
        if (lane == 0) red_rel(a.cnt + C_H + j, 2u);
      }
    }
  }
  *it_io = it;
  *st_w_io = st_w;
}
