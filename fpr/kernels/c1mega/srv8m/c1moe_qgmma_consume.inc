// c1moe_qgmma_consume.inc: thin call into c1moe_qgmma_run (defined in c1moe_qgmma_fn.cuh).
#ifdef C1M_ONE_BODY
  c1moe_qgmma_run<true>(S, ring, imgp, &it, &st_w, tim != nullptr, ncall, c, nt, NR);
#else
  c1moe_qgmma_run<!HX>(S, ring, imgp, &it, &st_w, tim != nullptr, ncall, c, nt, NR);
#endif
  stamp(11);
