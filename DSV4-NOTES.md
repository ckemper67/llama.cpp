# DeepSeek V4 Flash (ds4f-q2.gguf) on llama.cpp Metal, M1 Ultra -- beat ds4

Goal: llama.cpp decode faster than ds4 on the same file (ds4: 26.4 t/s at depth 2048-4096,
prefill ~255 t/s). Clone: ~/work/llama-dsv4, branch dsv4-fast at 49603fd83 (uncommitted work).

## Baseline (2026-11-20, interleaved 3 rounds)
- ds4: tg 26.4 t/s (depth 2048-4096), pp 241-262 t/s.
- llama.cpp: tg 23.9 t/s @ d4096, pp2048 257 t/s (ub 512; ub 2048 is 2.5% slower).
- Bandwidth floor: 9.57 GB/token -> 13.4 ms at 714 GB/s (75 t/s). Both engines ~3x off.

## Tools added (env-gated, diagnostic)
- GGML_METAL_GPU_TIME=1: per graph, GPU span / cb busy sum / host interval (needs llama-bench -v).
- GGML_METAL_N_CB=n: encoder threads (n_cb=1 is best; encoding is not the bottleneck).
- GGML_METAL_OP_PROFILE=1: one encoder per op group with GPU timestamps, table at exit per
  (graph size, tokens). ~5 us encoder overhead per op: rank with it, do not sum it.
  GGML_METAL_OP_SEQ=<file>: ordered op groups of the 3rd decode graph, with times.
- GGML_METAL_FA_DEBUG=1: each distinct FLASH_ATTN_EXT configuration once.
- GGML_METAL_DISPATCH_COUNT=1 (from the qwen38 hooks patch).
- test-backend-ops: DSV4 decode shapes in perf (MUL_MAT_ID iq2_xxs/q2_K, q8_0, FA MQA) and eval
  (FA 512/64-head MQA dense + sparse). TEMP knobs: TEST_FA_Q_RANGE, TEST_FA_SPARSE_COUNT, TEST_PRINT_ERR.
- Scratchpad scripts: ab_gpu.sh (median cb busy per decode step, interleaved), sweep_iq2.sh.

## Decode step at d4096 (37.8-38.7 ms GPU busy, 4374 dispatches, 8242 graph nodes)
Per op (profiled, us/call x per step): FA 111 x43; attn_q_b q8_0 84 x43; gate/up iq2_xxs 69+68 x43;
attn_out 64 x43; attn_wo_a 61 x43; down q2_K 60 x43; ~3900 small dispatches ~2-2.6 us each real.
CSA layer = 128 dispatches, of which ~56 are KV-compressor state ops; HCA ~77.

## Levers
| lever | status | effect |
|---|---|---|
| FA MQA kernel (kernel_flash_attn_ext_mqa_f16_dk512, sparse CSA layers only) | done, GGML_METAL_FA_MQA=0 disables | busy 38.65 -> 37.65 ms (3 rounds); KLD 0.0084 = benign-change floor (fusion-off gives 0.0097) |
| HC gate fusion MUL+ADD+SIGMOID+SCALE (GGML_METAL_FUSION_HC_GATE) | done, byte-identical greedy | -519 dispatches, busy 37.66 -> 36.63 ms |
| IQ2_XXS mat-vec | 3 variants slower/neutral (vector form, prefetch, nr0/nsg sweep); default 4/2 best | -- |
| FA fold heads into rows (non-vec kernel) | slower (8 TGs only) | -- |
| n_cb encoder threads | n_cb=1 best | -- |
| KV compressor fusion: new op GGML_OP_DSV4_COMP_POOL (CPU ref + Metal), graph via cparams.fused_dsv4_comp_pool (probe; LLAMA_DSV4_COMP_POOL=0 disables) | done | -978 dispatches; busy 36.65 -> 33.06 ms; prefill KLD 0.0092, decode KLD 0.0080 (floor); first kernel version (1 TG per block, 3 passes) gave 0 gain, fixed with 1 simdgroup per 32 columns + online softmax |
| fused gate+up+swiglu_clamp (ds4 pair_swiglu design) | later | est. ~1.2 ms |

## Correctness notes
- Decode-path KL: llama-perplexity -b 1 -ub 1 -c 2048 --chunks 1 (batched perplexity would not
  run the decode kernels). One chunk: PPL ratio noise ~1.5%; KLD floor of benign float changes ~0.009.
- Greedy 128 tokens after a 4.7k-token prompt (promessi_sposi head -c 15000), llama-completion --temp 0.

## Result (2026-11-20, interleaved 3 rounds, uninstrumented)
| | decode d4096 | decode d16384 | prefill 2048 |
|---|---|---|---|
| ds4 | 26.38 t/s | 26.0 t/s | 241 (first 2048) / 261 (2048-4096) |
| llama.cpp baseline | 23.54 t/s | | 257 |
| llama.cpp now | 28.53 t/s (+8.2% vs ds4) | 27.9 t/s (+7.3%) | 259 |
Dispatches per decode step: 4374 -> 2877. GPU busy: 38.65 -> 33.06 ms.

## Not yet done
- Mirage: not used yet for these fusions (they came from the dispatch profile, hand-written).
- fused gate+up+swiglu_clamp for the routed experts; IQ2_XXS kernel itself.
- remaining small-op chains (see GGML_METAL_OP_SEQ dump).

## Mirage pass 1: HC mixes (rms_norm(flat[16384]) @ hc_fn[16384x24], 86x per decode step)
Search + profiles in ~/work/dsv4-kern/mirage_hc (data, not in git); the scripts (search_hc.py, prof.py,
costdata.py, fitcost.py, ...) are in mirage-wt metal/tools/search_cost.
- K=1024 tile: 41 verified muGraphs in 20 s; best is one kernel computing (x@W)/rms(x), grid 3
  (N split 3x8): 6.1 us.
- K=16384 (real): 4 muGraphs in 59 s; best 21.1 us, same structure, 3 threadgroups. The search
  space has no split over K (it would need a cross-threadgroup reduction of sum x^2 and the dot
  partials), so the generated kernel cannot stream the 786 KB weight from more than 3 cores.
  llama.cpp today: RMS_NORM + MUL_MAT f16, two dispatches, ~13 us real.
- Takeaway: Mirage finds the right algebra (norm folded into the matmul), not the right
  parallelization at this shape. Options: hand kernel with split-K + last-threadgroup epilogue
  (also folding hc_comb, the two gates and HC_PRE: 6 -> 2 dispatches per hc block, ~0.7 ms), or
  add split-K to Mirage's Metal search space.

## Mirage pass 2: split-K in the Metal search (option 3) (mirage-wt 41002f0f)
Changes (branch metal-compiler-probe, ~/work/mirage-metal-assessment/mirage-wt):
- search config "splitk" (search(..., default_config="splitk")): enables KN_REDUCTION_0/1 at
  kernel level, and lets a 2-input graph feed a threadblock graph as [a, b, a] / [a, b, b]
  (one copy split over the grid, one read whole).
- codegen.py: kernel-level reductions (one thread per output, strided) and identity reductions
  over a size-1 dim aliased away (the search also uses those to get a second copy of a tensor).
Result for rms_norm(x[16384]) @ W[16384x24]: 137 verified muGraphs in 669 s. Best: one fused
kernel on 64 threadgroups (x whole for the exact RMS via the rms accumulator, x and W split along K
for the dot, out = dot/rms written as [64, 24] partials) + a reduction kernel: 14.1 us (DRAM-rotated
mgrun timing), vs 21.1 us without split-K. llama.cpp RMS_NORM + MUL_MAT f16 at this shape:
7.8 + 7.6 us (test-backend-ops, warm weights). Fastest graphs use the duplicate-input candidates;
the identity-reduction route reaches the same time.
Next: codegen folds a reduction that only consumes a customized op's partials into that kernel
(last-threadgroup epilogue, 1 dispatch); then port the generated kernel as the llama.cpp
RMS_NORM + MUL_MAT(hc_mixes) fusion and measure in-graph.

## Mirage pass 3: folded reduction + codegen vectorization (mirage-wt 41002f0f, 05cc6869)
- folded split-K reduction (last-threadgroup epilogue, coherent partials + device fences): one
  launch; vectorized + unrolled accumulators. rms_norm(x) @ W, half operands: 11.0 us one kernel
  (was 14.1 two kernels, 21.1 without split-K).
- With llama.cpp's operands (x f32, W f16, f32 out; muGraph retyped, ~/work/dsv4-kern/mirage_hc/f32):
  17.5 us, error 5e-7. llama.cpp RMS_NORM + MUL_MAT f16: 7.8 + 7.6 us in test-backend-ops (~3.5 us
  harness floor each) -> ~8.4 us GPU. Not a win: every one of the 64 threadgroups recomputes the
  RMS over the whole x (redundant 64 x 64 KB reads), because the search cannot express a global
  mean across threadblocks (no constant 1/K at kernel level): the split-K form with partial sums
  of squares needs a kernel-level mean (or scale-by-constant) op in the search space.
- Not ported to llama.cpp.

## Mirage pass 4: kernel-level mean (mirage-wt dc892faf)
Changes:
- New ops KN_MEAN_0/1/2 (KNReductionOp with mean=true; fingerprint = sum then modular-inverse
  divide by the factor, CPU port only; JSON load; Python g.mean(x, dim)).
- Abstract expr: mean -> sum (constants dropped, as for TB_FORLOOP_ACCUM_RED_LD_MEAN); egg rule
  rms(n, a) <-> sqrt(sum n (square a)), and the size regex also reads rms sizes. Unit test on the
  K=16384 target: every split form (sum 64 (sum 256 (square v_0))), its sqrt, the final div found;
  e-graph 5.8k nodes, 0.3 s.
- "splitk" config adds KN_MEAN_0/1 and the TB mean accumulator, max kernel ops 5 -> 7
  (2 inputs + customized + sum + mean + sqrt + div).
- Metal codegen: kn_mean_*; the split-K fold generalized to a tail: all small kernel-level ops
  after the customized kernel (sum, mean, elementwise) run in the last threadgroup, one launch.
Hand-built muGraph (hand_mean.py; TB: dot partials P[G,24] + mean-of-squares partials S[G,1];
then sum_0(P) / sqrt(mean_0(S))), llama.cpp operands, mgrun (DRAM-rotated, back-to-back
dispatches; harness floor for a trivial 1-dispatch graph = 3.87 us):
  grid 32 frange 16 (1024 thr): 12.65 us (~8.8 over floor), 1 launch
  grid 64 frange 4: 14.5; old split-K graph without mean (117): 14.6 (~10.7 over floor)
  llama.cpp RMS_NORM + MUL_MAT f16: 7.8 + 7.6 us test-backend-ops (~3.5 floor each) -> ~8.4 work, 2 launches
Correction to pass 3: "17.5 vs 8.4" compared Mirage with its harness floor against llama.cpp
without; like for like the old graph was ~10.7-13.6 vs 8.4.
Search: K=1024 splitk with 7 kernel ops runs > 15 min (was 20 s with 5 ops, mlp config).

## Mirage pass 5: mean-aware pruning, streamed results, cost-ordered search (mirage-wt b1577462,
1bed6d13, 5625a050)
- search.cc: every verified muGraph is appended to <checkpoint>.partial.jsonl as found (a killed
  search keeps its results); mirage_hc/split_partial.py turns it into mugraph_<i>.json for prof.py.
- Pruning: a mean was abstracted as a sum, so every sum position also admitted a mean and every
  sum/mean mix passed the egg subexpression check (only the fingerprint rejected them). Now the
  abstract expr has a separate mean node (egg "mean"): rms(n, a) = sqrt(mean_n(a^2)), mean factor
  rules (mean of equal-sized means), mean-add/mul/div analogs; no sum <-> mean rule. Egg unit test:
  all split mean forms accepted, 6 mismatched sum/mean forms rejected; mlp K=1024 still 41 graphs.
- K=1024 splitk (7 kernel ops): old pruning 0 graphs at 60 s, 769 at 96 min, 1474 at 4 h (killed,
  not saved); new pruning 76 at 60 s, 1488 at ~4 min, 50 with TB mean + kernel mean (the split
  normalization, found by the search itself). At K=1024 all are near the harness floor (best 4.17
  us vs 3.87 floor, the redundant-RMS form), so K=1024 cannot rank them; K=16384 run started.
- Cost-ordered search (MIRAGE_SEARCH_COST=1): iterative deepening on a runtime lower bound (DRAM
  bytes / 400 GB/s + launches * 2 us; customized inputs counted once per threadblock not split
  along them; small ops after the customized op fold, no launch). Budget 1.25x the cheapest
  conceivable graph, x1.5 per round; graphs stream cheapest first. mlp K=1024: 39/41 graphs in
  12.6 s, all 41 in 23.6 s (plain search 60 s). K=16384 splitk: round 0 (5.06 us budget) found 85
  graphs in 44 s, 12 with the split normalization (customized -> mean_0 + reduction_0 -> sqrt ->
  div); the uncosted search found none in 15+ min. Best found (mugraph_90, grid 64, frange 1):
  14.49 us vs hand-built 14.45 and old 117 13.38 in the same quiet run (llama.cpp operands).
- Timing noise: a fresh mgrun process timed partly at a ramping GPU clock; the same graph measured
  11.5-18 us at 200 iters. mgrun now runs >= 100 ms of work before timing: 10.44 +- 0.05 us.
  Every fine-grained number above (12.65, 14.5, 14.6, the 3.87 us floor, 14.49) is from before
  this and is noise-level; re-measured, several structures (redundant-RMS, split normalization,
  old 117) tie at ~10.4 us with llama.cpp operands. llama.cpp RMS_NORM + MUL_MAT is ~8.4 us of
  work, so the generated kernel still does not beat it; a port would be worth ~0.5% of decode.
- Codegen: the tail fold now also starts at an elementwise op reading the customized outputs;
  a folded reduction/mean over >= 32 elements uses one simdgroup per output (simd_sum) instead of
  one thread per output (a threadgroup-wide cooperative version regressed the common 24 x 64 tail).
  Graphs that fall back to the v0 codegen (tb_forloop_accum_nored_op, a TB matmul with an
  elementwise op on the weight tile) run as slow 256-thread code: a codegen gap, not a search one.
- No kn_matmul in the Metal search (the codegen has none; the model rated them cheapest).
- Fitted cost model (search.h CostParams defaults; MIRAGE_SEARCH_COST_FIT=<json> overrides):
  per customized kernel max(dram / bw, waves * (tbfix + macs * mm)) + (launches - 1) * L + tail
  terms (simdgroup tail reductions outs * cout + elems * celem, other tail ops elems * tail);
  replicated threadblock reads cost threadblock time, not DRAM. Fit on 352 (K=16384) + 138
  (K=1024) profiled v1 graphs, absolute log loss: spearman 0.973 / 0.813, the measured best is in
  the predicted top 5 at both shapes; fit on K=1024 only, K=16384 held out: 0.953. Budget checks
  also run when the threadblock inputs are made and when a customized op is complete.
- K=16384 splitk with the fitted model (k16384_cost3): round 0 (budget 9.57 us) found nothing in
  288 s - the best graphs are predicted at ~9.95-10.6 us, just over 1.25x the floor estimate; round 1
  (14.36) streams them first (cheapest estimate 9.95 us, 18 graphs). 479 graphs after 87 min, round
  5. Next: start the budget higher (1.5x) to skip the empty round; profile the streamed order.
- Like-for-like check (~/work/dsv4-kern/llama_hc/hcbench.c: llama.cpp's own kernels, 200 dependent
  repetitions per graph, 8 rotated x/W copies, GGML_METAL_CONCURRENCY_DISABLE=1, GPU span from
  GGML_METAL_GPU_TIME): K=16384 RMS_NORM 7.74 + MUL_MAT 7.79 = 15.5 us per pair; K=1024 7.2 us;
  a 32-element op alone 3.8 us (per dependent dispatch). Mirage mgrun, same session: 10.4 us
  (mugraph_84) and 3.8 us (K=1024). Mirage wins by ~5 us per call (~0.44 ms per decode step at 86
  calls). The earlier "~8.4 us work" subtracted a harness floor per op; that latency is paid per
  dependent dispatch in the real graph too.
- Port (kernel_rms_norm_mul_mv_f16_f32, fusion GGML_METAL_FUSION_RMS_NORM_MUL_MV, opt-in with
  GGML_METAL_FUSION_HC_MIX=1): mugraph_84's structure in ggml-metal - K/256 threadgroups of 1024
  threads, each recomputes the row's sum of squares, each simdgroup n < N dots a 256-wide slice,
  partials go to the norm's (now dead) dst, the last threadgroup (atomic counter in a persistent
  zeroed device buffer, one slot per node index, self-resetting) sums them. hcbench: K=16384 N=24
  9.17 vs 15.54 us, N=4 8.70 vs 15.49, K=1024 6.58 vs 7.14; max rel err vs f64 1.6e-5 (unfused
  2.35e-5). Fires 87x per decode step (86 hc_fn mixes + the output HC).
  End to end, d=4096 tg32, interleaved: concurrency on (default) busy 33.07 -> 33.05 ms, tg
  28.46 -> 28.35 (3 rounds, noise); concurrency off 38.16 -> 37.28 ms (-0.88 ms), tg 24.98 -> 25.66.
  Serial op profile: 87 RMS_NORM (~11.4 us each) + hc MUL_MAT 1126 us -> fused 1171 us, op sum
  47.06 -> 46.02 ms. So the fusion removes ~1 ms of serial work, but in the concurrent graph the
  unfused pair already overlaps its neighbors and that latency was hidden. Left opt-in; not
  checked with KLD/greedy on the model (kernel-level error only). Lesson: the like-for-like bench
  must use the real graph's concurrency, not dependent serial dispatches.
- Correction (segment profile, GGML_METAL_OP_PROFILE=seg: a timed encoder per concurrent segment,
  i.e. only where the encoder puts a barrier, so the segment times add up to the critical path;
  sum 36.8 ms vs 33.0 ms real busy, ~2.3 us per extra encoder boundary): the unfused hc norm
  (11.6 us) and mat-vec (13.3 us) are each a serial segment of their own - nothing overlapped them.
  The fusion did remove them (fused 13.3 us), but packing the pair as one unit for the graph
  optimizer changed its greedy reorder elsewhere: 1624 -> 1688 segments, the MoE
  probs|gate_id|up_id|gate|up segment (127 us) split into 63.6 + 79.7 us, hc_post|hc_comb|hc_pre
  split in two. Fix: the pattern returns false in STRUCTURAL mode (not packed for the reorder);
  the reorder is unchanged and the pair stays adjacent, so the encoders still fuse it (86 of 87).
  Segments 1624 -> 1537, sum 36.81 -> 36.22 ms.
  End to end d=4096 tg32, 3 interleaved rounds: busy 33.02 -> 32.39 ms (-0.63 ms, -1.9%, every
  round), tg 28.25 -> 29.09. Decode KLD vs kl_dec_base: 0.0084 +- 0.0008 (unfused, same build:
  0.0080 +- 0.0007), same top 96.4 vs 96.6%; greedy 128 on prompt4k byte-identical. Now on by
  default (GGML_METAL_FUSION_HC_MIX=0 disables).
  Lesson: a new fusion pattern also changes the optimizer's packing; check the segment count.
- Small-segment chains, step 1 (segment profile, d=4096): the critical path is 430 weight/attention
  segments (25.1 ms) + 1107 small latency-bound segments (11.2 ms profiled, ~8.6 ms real).
  Two scheduling fixes, no math change:
  - ggml_mem_ranges_check treated [p0, p1) ranges that only touch as overlapping (p1 >= p0).
    The linear allocator places buffers back to back, so the encoder put false barriers between
    independent ops, e.g. the MoE up projection after gate (its input ends where gate's output
    begins). Now p1 > p0. Upstream has the same test.
  - The reorder packs MUL_MAT + ADD at every row count (so ubatch sizes share one order and one
    allocation; test-metal-graph-optimize checks it), but the packed ffn_shexp + ffn_out could not
    be hoisted past the routed experts' output sum (ffn_out reads it): one serial segment per layer.
    The reorder now splits a blocked pack when the mat-mul alone could move: the mat-mul is hoisted,
    the ADD stays. Hazards only, so the order is still row-independent; the ADD no longer fuses
    there (one small op at 2-16 rows, nothing at one row).
    (Not packing at src1 rows == 1 measured -0.60 ms instead of -0.29, but breaks the shared order.)
  Segments 1537 -> 1494, profile sum 36.22 -> 35.85 ms. End to end d=4096 tg32, 3 interleaved
  rounds: busy 32.43 -> 32.13 ms (-0.29 ms, -0.9%); pp512 277.8 -> 283.5 (+2.0%, the half-open
  fix). Greedy 128 byte-identical, decode KLD identical (0.008388).
  Lesson: an encoder barrier the reorder did not plan comes from real addresses (allocation);
  GGML_METAL_GRAPH_DEBUG=3 prints the overlapping ranges.
- Small-segment chains, step 2: DSV4_HC_PRE + RMS_NORM + MUL fused (kernel_dsv4_hc_pre_rms_norm_mul_f32,
  GGML_METAL_FUSION_HC_PRE_NORM=0 disables): one threadgroup per token, the thread count of
  ggml_metal_op_norm, y kept in registers. Fires at all 86 sites (attn and ffn); the chain is adjacent
  after the reorder, so it is not packed (STRUCTURAL false). Segments 1494 -> 1411.
  Bit-identical to the separate kernels (hcpre_eq.c in ~/work/dsv4-kern/llama_hc: fused vs
  GGML_METAL_FUSION_HC_PRE_NORM=0 output, cmp): fast math had computed (y*w)*scale instead of
  (y*scale)*w (found by emulating candidate orders in float32); #pragma clang fp reassociate(off)
  on the store fixes it. Greedy 128 byte-identical, decode KLD identical (0.008388).
  First version: busy -0.04 ms only - the profile overstates a removed segment (each profiled
  segment carries ~2.3 us of encoder overhead), and the one-threadgroup fused kernel did 16 strided
  scalar loads per thread (11.5 us). One float4 per stream: 9.1 us; d=4096 tg32, 3 interleaved
  rounds: busy 32.16 -> 31.86 ms (-0.30 ms, -0.9%). pp512 unchanged (284.0).
  Lesson: in the small segments the kernel's own latency (one threadgroup, load pattern) is most of
  the cost, not the barrier; profiled time minus ~2.3 us is the real time of a segment.
- Small-segment chains, step 3: TOP_K + CONT + TOP_K_MASK fused (kernel_top_k_mask_select,
  GGML_METAL_FUSION_TOP_K_MASK=0 disables). In the CSA layers the lightning indexer picks the top 512
  of the compressed positions and the picks only build the attention mask, so their order does not
  matter: one threadgroup per row finds the k-th key with the radix select of kernel_top_k_f32_i32
  and writes mask[c] or -inf by comparing; ties at the threshold go to the lowest columns. Replaces
  the bitonic top-k (36.7 us at 1024 scores) + copy (11.1) + mask fill/scatter (12.0) with one
  15.4 us kernel, 21 sites per step; segments 1411 -> 1369.
  d=4096 tg32, 3 interleaved rounds: busy 31.98 -> 30.84 ms (-1.14 ms, -3.6%), tg 29.3 -> 30.3.
  pp512 unchanged. Greedy 128 (4k prompt: ~1024 candidates, selection active) byte-identical, decode
  KLD identical (at c=2048 every candidate is picked, so it does not exercise the selection).
  topk_mask_eq.c (~/work/dsv4-kern/llama_hc): bit-identical masks for 300..16384 columns and 1..7 rows;
  with forced ties at <= 2048 columns the bitonic sort picks a different tied column (unstable),
  above 2048 the separate path is the same radix select and matches.
- Small-segment chains, step 4: the attn_wo_a copy. In decode the permute of attn_wo_a moves a size-1
  dimension, so CONT copies 32 KB into the same layout (12 us, 43 per step).
  First try, in the model (reshape instead of cont when contiguous): -0.41 ms, but greedy became
  nondeterministic. RESHAPE replaces CONT one for one, so the decode graph has the prefill graph's node
  count and ggml-alloc reuses the prefill plan without re-planning; in that plan the attn_wo_a result is
  dead after the CONT and its memory reused, while in decode attn_out still reads it through the view.
  Reverted: the graph must keep one topology for every batch size.
  Second try, in the encoder (GGML_METAL_FUSION_MUL_MAT_CONT=0 disables): MUL_MAT + CONT of a view
  with the mat-mul's own layout; the mat-vec writes the CONT's buffer (dst alias) and the copy is
  skipped. The CONT is allocated after the mat-mul's inputs are dead, so it can be one of them: the
  first version raced (decode KLD 0.0087..0.0093 run to run, also with concurrency off). Guard: the
  CONT must not overlap the mat-mul's sources. The same aliasing can hit the earlier fusions (the
  hc_pre_norm output vs the hc_pre weights, the top-k mask vs the scores): same guard added there.
  All still fire at every site in decode (86, 21, 43).
  d=4096 tg32, 3 interleaved rounds: busy 30.92 -> 30.41 ms (-0.51 ms, -1.6%). Greedy 128 identical
  3 runs out of 3, decode KLD 0.008388 twice, batched perplexity (ub 512) identical twice.
  Lesson: a fused kernel's output is allocated after its intermediates' inputs are dead; check that it
  does not alias anything the kernel reads, and run the correctness checks more than once.
- Small-segment chains, step 5: CONCAT copied one element per thread (2-byte loads for the f16 K cache).
  hca_k_all concatenates the raw window K (768 rows) and the compressed K (256 rows at d=4096) into a
  1 MB tensor every token: 19.7 us, ~50 GB/s, and it grows with the context. When the rows are
  contiguous and their sizes and starts are multiples of 16 bytes, the same kernel now runs on 16-byte
  units (kernel_concat_v16): 11.4 us. test-backend-ops CONCAT 238/238 OK.
  d=4096 tg32, 3 interleaved rounds: busy 30.35 -> 29.89 ms (-0.46 ms, -1.5%); pp512 unchanged.
  Greedy 128 identical twice, decode KLD identical.
- Small-segment chains, step 6: DSV4_COMP_POOL. The HCA pool (ratio 128) ran one simdgroup per 32
  columns with a sequential online softmax over the 128 pooled rows: 16 simdgroups on the whole GPU,
  ~42 us. Issuing the loads in batches ahead of the (order-preserving) updates made it slower
  (16/8/4 rows per batch: 1.94/1.53/1.41 ms vs 1.19 ms per step serial), so load latency was not the
  limit. Now pools of >= 64 rows are split over 8 simdgroups (rows s, s+8, ...) and the partial
  softmax states are merged in simdgroup order; short pools (CSA/indexer, <= 16 rows) keep the
  sequential pass and stay bit-identical. Serial profile 1.19 -> 0.66 ms per step.
  d=4096 tg32, 3 interleaved rounds: busy 29.96 -> 29.47 ms (-0.49 ms, -1.6%).
  Not bit-identical (summation order of the HCA pools): decode KLD 0.008414 vs 0.008388 before
  (+-0.0007), same top 96.383% unchanged; batched perplexity 3.7813 vs 3.7746 (+-0.13); greedy 128
  diverges at a near tie (line 2), both continuations coherent; all runs repeat exactly.
- Small-segment chains, step 7: ADD ffn_out + DSV4_HC_POST fused (kernel_dsv4_hc_post_add_f32,
  GGML_METAL_FUSION_ADD_HC_POST=0 disables): the hc post adds the MoE output and the shared expert
  itself (one float add, as the binary kernel). The aliasing guard rejected 18 of 43 sites (the post's
  output reuses a dead summand); with one token a summand that is exactly one row of the output is
  harmless (each element is read, then overwritten, by the same thread), so that case is allowed;
  all 43 fire. Segments 1326 -> 1283.
  d=4096 tg32, 3 interleaved rounds: busy 29.44 -> 29.34 ms (-0.09 ms, -0.3%, every round).
  Greedy 128 identical twice (to the comp-pool build), decode KLD 0.008414 twice, batched
  perplexity 3.7813 twice.
- Small-segment chains, step 8: LIGHTNING_INDEXER in decode. kernel_lightning_indexer tiles 64 keys
  per threadgroup (16 threadgroups at 1024 keys) and walks the 64 heads in 8 serial steps (stage Q,
  barrier, 8x8 products, barrier). kernel_lightning_indexer_dec (one or two query tokens): one
  threadgroup per 8 keys, one simdgroup per 8-head tile, all tiles at once; the same tile products,
  then one lane per key sums ReLU(qk)*w over the heads in the original order, so the scores are
  bit-identical. 36 -> 16.3 us (segment profile, 21 sites). test-backend-ops LIGHTNING_INDEXER
  192/192; prefill keeps the batched kernel.
  d=4096 tg32, 3 interleaved rounds: busy 29.31 -> 29.07 ms (-0.25 ms, -0.8%); pp512 unchanged.
  Greedy 128 and decode KLD identical, each twice.

## Plan for 2026-11-22

State at the end of 2026-11-21: tg32 33.8 / 32.8 / 31.7 t/s at d=0 / 4096 / 16384, GPU busy 29.07 ms per
token at d=4096 (33.02 at the start of the small-segment work). Bandwidth floor 9.57 GB/token -> 13.4 ms.
Segment profile (segseq19): 351 weight/attention segments 21.5 ms + 932 small segments 10.9 ms
profiled (~8.8 ms real). A llama-server for other work runs on 127.0.0.1:8000 (PID 39784) and must be
stopped for any measurement.

Floors per segment (weight bytes from the gguf header, 714 GB/s):

| segment (per layer)                    | bytes    | floor  | measured | x floor |
|----------------------------------------|----------|--------|----------|---------|
| MoE gate+up, 6 experts, IQ2_XXS        | 26.0 MB  | 36 us  | 111 us   | 3.1     |
| MoE down (+ shexp), 6 experts, Q2_K    | 16.5 MB  | 23 us  | 56 us    | 2.4     |
| shexp gate+up, Q8_0                    | 17.8 MB  | 25 us  | 32 us    | 1.3     |
| attn_q_b, Q8_0                         | 35.7 MB  | 50 us  | 78 us    | 1.6     |
| attn_output_a / _b, Q8_0               | 35.7 MB  | 50 us  | 57/59 us | 1.15    |
| FA CSA (kv 1792) / HCA (kv 1024)       | 1.8/1 MB | ~3 us  | 100/64 us| compute/latency bound |

Order (by expected gain; each step: interleaved 3-round A/B on GPU busy, correctness checks run twice,
commit when verified):

1. Morning setup (30 min): stop the server, quiet machine; baseline segment profile and A/B at d=4096
   and d=16384. Add a bytes column to GGML_METAL_OP_PROFILE=seg (weight + activation bytes per
   segment, time over floor) so the gap ledger is printed, not hand-computed.
2. MoE expert mat-vecs (gap ~4 ms per token): kernel_mul_mv_id for IQ2_XXS (gate/up) and Q2_K (down)
   run at ~33-40% of bandwidth. Read the ISA (applegpu disassembler) before concluding: IQ2_XXS
   grid/sign lookups may make it ALU- or table-bound on M1; check rows per simdgroup, threadgroups
   for 6 experts x 2048 rows, whether gate and up are one dispatch. Candidates: fused gate+up
   kernel reading both experts' rows per x load, more rows per threadgroup, dequant via threadgroup
   tables. Bit-identity is not required if KLD stays at the floor (~0.0084 +- 0.0007).
3. Flash attention decode (gap ~2-3 ms): kernel_flash_attn_ext_mqa_f16_dk512 at 100 us for 1792 keys
   x 64 heads is ~8x its compute floor. Profile the split count (nwg), the gather of sparse keys, and
   the reduce pass; HCA (dense, 1024 keys) at 64 us likewise.
4. attn_q_b (1.6x floor): check why one Q8_0 mat-vec of 35.7 MB is slower than attn_output_a/b.
5. Small segments, if time remains (~1-2 ms reachable): hc mixes still 13.8 us x 86 (1.2 ms; fold the
   hc gate / HC_PRE into the mix kernel's last threadgroup), moe_logits -> softplus/top-k chain,
   csa/hca state kv+score pairs, hc_post|comb|pre gates.
6. Mirage track (parallel, no GPU while measuring): the segment profile + bytes ledger as Mirage's
   input; re-fit the launch term L to in-situ segment cost (~5-8 us); acceptance = segment count and
   in-graph busy both drop; later, emit ggml-metal fusion entries from Mirage graphs.

Rules carried over from today: keep one graph topology for every batch size (ggml-alloc reuses the
plan); a fused kernel's output must not alias anything it reads (allocated after the intermediates'
inputs die); new fusion patterns must not be packed for the reorder unless the segment count is
checked; run greedy / KLD / batched perplexity twice; the segment profile overstates small segments
by ~2.3 us each, the A/B decides.

## Prefill study, 2026-11-25 (M1 Ultra, ds4f-q2.gguf, llama-bench -fa 1 -ub 512)

Baseline 36c66236d: pp512 284.5, pp2048 265.4 t/s (ds4: 186 at 512, 241.5 at 2048; ds4-bench --gen-tokens 0).
Op profile (GGML_METAL_OP_PROFILE=1, pp512, 1842 ms/graph): MoE gate+up+down 888 ms (48%, 7.3-8 TFLOPS),
attn_wo_a 293 ms (16%, 5 TFLOPS), FA 144+42 ms, attn_out 98 ms (15 TFLOPS), hc_mixes 53 ms.
ub 2048 vs 512, per token: moe gate/up 30% cheaper (tile padding: ~12 tokens per expert at 512), but
moe down 1.8x worse and attn_wo_a 1.3x worse; FA grows with kv.

Step 1, attn_wo_a: same FLOPs as attn_out (34 GFLOP/layer) but 2.4x slower. src1 is the permuted
[4096, nt, 8] view of the attention output, token stride 128 KB (power of two): test-backend-ops
test_dsv4_wo_a 6.4 TFLOPS (permuted) vs 15.5 (contiguous), 4.5 vs 16.1 at 2048 tokens. A CONT in the
model fixes it (2.42 ms) but would add a copy to decode; instead the existing f16 src1 copy of
kernel_mul_mm (ggml_metal_op_mul_mat_use_src1_f16) now also takes batched src1 when it is not
contiguous (kernel_mul_mm_cvt_f32_f16 reads nb11/nb12/nb13, 2D grid row x batch).
Test: 5.38 -> 2.28 ms (512), 30.5 -> 8.9 ms (2048). End to end, 3 interleaved rounds (disable with
GGML_METAL_MUL_MM_SRC1_F16_DISABLE=1): pp512 281.9 -> 316.5 (+12.3%), pp2048 264.0 -> 293.6 (+11.2%).
Batched perplexity (ub 512, 4 chunks) identical, twice. test-backend-ops MUL_MAT 2673/2673, MUL_MAT_ID ok.
Critical path (GGML_METAL_OP_PROFILE=seg, 1624 ms): attn_wo_a was a serial segment of its own, so the
whole 197 ms came off the end-to-end time. Now: MoE segments (gate+up with the shared expert gate/up
overlapped, 653 ms; down + shexp, 302 ms) 59%, FA 190 ms 12%, attn_out+hc_comb 100 ms, wo_a 96 ms,
hc_mixes 52 ms (86 serial segments, 600 us each vs ~50 us memory floor), small ops ~14%.

Step 2, MoE down at large ubatch: at ub 2048 MUL_MAT_ID ffn_moe_down cost 22 us/token against 12.6 at ub 512
(45.9 ms/layer for 2048 tokens). Its src1 is one f32 row per (token, used expert): 100 MB at 2048 tokens, past the
M1 Ultra system cache, and kernel_mul_mm_id gathers rows of it by id. Synthetic ids in test-backend-ops do not
reproduce it (the real routing does); measured in the model. kernel_mul_mm_id now reads an f16 copy of a large
f32 src1 too (ggml_metal_op_mul_mat_id_use_src1_f16, same threshold and cvt kernel as mul_mat, scratch after the
id map; GGML_METAL_MUL_MM_ID_SRC1_F16_DISABLE=1 turns it off).
ub 2048 op profile (pp2048): ffn_moe_down 1975 -> 1037 ms (24.1 ms/layer, 11.8 us/token), gate/up 851 -> 772 ms
each; graph 8069 -> 5801 ms together with step 1. llama-bench, interleaved:
  ub 512:  pp512 316.8 -> 324.9, pp2048 293.4 -> 301.1 (+2.6%, step 2 alone, 3 rounds)
  ub 2048: pp2048 248.6 -> 355.0 t/s (+43%, steps 1+2 against both off; ub 512 baseline was 265.4, ds4 241.5)
Batched perplexity identical at ub 512 and ub 2048, twice each. test-backend-ops MUL_MAT_ID 1084/1084.
Critical path at ub 2048 is now FA (kv=2560, 51 ms per sparse layer, 18.5%), then MoE down 17.9%, gate+up 26.6%.
Server note: ~/Models/models.ini runs the router with ubatch-size 2048, so the ub 2048 numbers are the ones that apply there.

Step 3, sparse (CSA) flash attention at prefill: with a token batch, FA on the CSA layers (mask kv=768/2560, n_kv_max
384/640) took the sparse path with the decode vec kernel, one query token per threadgroup on SIMD FMAs: 6.88 ms
per layer at 512 tokens, 51.0 ms at 2048 (about 3.5 TFLOPS of useful work). kernel_flash_attn_ext_mqa_prefill_f16_dk512
(fa_aux.metal) is the decode MQA kernel for many tokens: one threadgroup per (8 heads, token), the token's keys read
through its index list (kernel_flash_attn_ext_vec_idx lists are compact, ascending, -1 padded: stop at the first
all -1 block), 16-key blocks staged in threadgroup memory (rows padded by 8 halves against bank conflicts) because
simdgroup_load cannot read scattered rows, the same 8x8 matrix products, softmax and sink handling, no key splits (nwg 1,
no reduce pass, O/S written to dst directly). GGML_METAL_FA_MQA_PREFILL=0 disables it.
Op profile: FA kv=2560 51.0 -> 23.0 ms per layer, kv=768 6.88 -> 3.08 ms. llama-bench, new vs disabled:
  ub 512:  pp512 325.1 -> 342.1 (+5.2%), pp2048 301.0 -> 329.0 (+9.3%)
  ub 2048: pp2048 355.1 -> 395.4 (+11.4%)
Batched perplexity 7.0707 vs 7.0777 (ub 2048, 2 chunks; different summation order). test-backend-ops FLASH_ATTN_EXT
hsk=512: 148/148 against the CPU, including new prefill cases (nb 2, 8, 33, 32; kv 768..2048; n_kv_max 384/640; sinks).
Profile at ub 2048 now (5212 ms/graph): MoE gate+up+down 50% (2581 ms), FA 13% (sparse 484 + dense HCA 191 ms),
attn_wo_a 7%, attn_out 7%, then small ops. Next: the routed-expert kernels.

Step 4, routed experts at prefill. Real routing (llama-imatrix expert counts, one 2048-token chunk, 43 layers, 12288
selections per layer): 218-256 experts used per layer, tiles of 32 entries 73% full (86% with the half-tile skip the
kernel already has, 93% at a granularity of 8), and strongly skewed in the later layers: the busiest 10% of the experts
take 43-60% of the tokens, one expert got 1578 of the 2048. test-backend-ops uses uniform random ids, which have no token
locality, so its MUL_MAT_ID numbers (gate 4.6, down 11.8 TFLOPS at 2048) do not describe the model (11.5 and 8.5).
Dense kernel_mul_mm on the same weight types and shapes: iq2_xxs 13.5, q2_K 14.9, q8_0 15.6 TFLOPS at 2048 tokens: gate/up
(11.5 / 0.86 utilization = 13.4) are at dense parity, so the 2 bit dequantization is not the limit. down was 33% below it.
Experiment (wrong results): replace the id lookup with idb + lr1 (consecutive src1 rows and consecutive output rows):
down 24.1 -> 14.4 ms, gate/up 18.0 -> 15.3 ms per layer. The gather of 32 scattered 4-8 KB rows per tile costs.
Fix for down: kernel_mul_mm_id_cvt_f32_f16 writes the f16 copy of src1 in the order of the id list (position p takes the
row of entry ids[p], after kernel_mul_mm_id_map0; scratch of ne20*ne21 + n_expert rows) and kernel_mul_mm_id reads y
linearly from idb + lr1 (function constant FC_mul_mm_id_sorted, FC_MUL_MM + 8). Only for a src1 with a row per used
expert (ne11 > 1, the down projection): for gate/up the copy is 6x larger and measured no faster (17.97 -> 18.2 ms).
GGML_METAL_MUL_MM_ID_SORT_DISABLE=1 turns it off. ub 2048: ffn_moe_down 24.1 -> 16.7 ms per layer, graph 5212 -> 4897 ms.
llama-bench, 2 rounds interleaved: ub 2048 pp2048 395.2 -> 421.1 t/s (+6.6%); ub 512 pp512 341.8 -> 341.9, pp2048
328.6 -> 328.5 (neutral). Batched perplexity identical at ub 512 and 2048. test-backend-ops MUL_MAT_ID 1086/1086
(new cases with a src1 large enough for the copy: q2_K down shape, iq2_xxs gate shape).
Left: the output scatter (the hack's remaining gain: gate/up 2.7 ms, down 2.3 ms per layer) and tile padding (93% at
granularity 8 against 86%); both would need the MoE intermediates kept in id-list order across gate/up/swiglu/down, a
graph change.

Step 5, multi-token steps (decode batches of 2-8 tokens: speculative verification, parallel slots). llama-bench -p k -d 4096,
ms per step: k=1 31.1, 2 54.1, 3 59.5, 4 66.6, 6 82.4, 8 98.8 -- one token to two cost 23 ms, then about 7 ms per token.
Op profile of the 2 token step against 1: CSA flash attention 118 -> 525 us per layer (+8.5 ms: the prefill MQA kernel
launches 8 threadgroups per token, 16 for two tokens, each walking its whole key list) and hc_mixes 15 -> 50 us (+2.9 ms:
the fused RMS_NORM + mat-vec covered one row only; 2 rows took the separate path, 4 rows less badly).
Fixes:
 - kernel_flash_attn_ext_mqa_prefill_f16_dk512 splits the key list over nwg threadgroups for up to 32 tokens
   (nwg = 32/tokens, at most 16: about 256 threadgroups), partial O/S/M to the temp buffer and the decode path's
   kernel_flash_attn_ext_mqa_reduce (rows = heads x tokens x streams); one split writes dst directly as before.
   GGML_METAL_FA_MQA_PREFILL_SPLIT=0 disables. test-backend-ops FLASH_ATTN_EXT hsk=512 154/154 (nb 2, 3, 4, 8, 16, 33).
 - kernel_rms_norm_mul_mv_f16_f32 takes up to 8 rows: grid (K/256, rows), partials per row, one counter, the last
   threadgroup of the grid merges every row. Fusion check allows 1..8 rows (GGML_METAL_FUSION_HC_MIX=0 disables).
   KL divergence fused vs unfused at 4 tokens per batch: 0.001, same top p 98.0%.
ms per step at depth 4096 (flash attention splits, then plus hc_mix):
  k=2 54.0 -> 46.3 -> 43.7;  k=3 59.2 -> 52.2 -> 51.1;  k=4 66.7 -> 60.0 -> 59.5;  k=8 98.7 -> 94.7 -> 94.1
tg32 unchanged (34.1 / 33.1 t/s at depth 0 / 4096). MUL_MAT 2673/2673.
What is left in a k-token step is the MoE mat-vec (mul_mv_id): gate 77 / 128 / 228 us at k = 1 / 2 / 4, about 3-4x
its bandwidth floor and linear in k (each (token, expert) pair rereads its expert); then attn_wo_a / attn_out at 80-86 us.

Step 6, DSpark speculative decoding in llama.cpp (2026-11-25). Drafter: singulared/DeepSeek-V4-Flash-0731-DSpark-GGUF,
file DeepSeek-V4-Flash-0731-DSpark-Q2K-Q4K.gguf (8.41 GB, MIT, GGUF v3, arch dflash, 81 tensors, 3 blocks, block_size 5,
target layers 41-43; Q2_K gate/up, Q4_K down, Q8_0 attention), saved in ~/Models/dwarfstar/dspark-singulared/. ds4's own
support files (deepseek4-dspark, deepseek4_mtp_support) are a different format and do not load in llama.cpp. The target
is ds4f-q2.gguf (the 0731 checkpoint); deepseek4.cpp already exports the layer inputs.
  llama-server -m ds4f-q2.gguf -md <drafter> -ngl 99 -ngld 99 -fa on --spec-type draft-dspark --spec-draft-n-max N -c 32768 -np 1
Without -c the context defaults to the model's 983808-token train length, 4 slots, and the KV plus the 81 GB target
(89 GB of weights) puts wired memory at 120.6 GB on a 128 GiB M1 Ultra: past iogpu.wired_limit_mb (110 GB), so Metal
prints "error: Insufficient Memory (00000008:***)" and every request 500s with "Compute error" (load still reports
"model loaded"). -c 32768 -np 1 gives 92.5 GB wired, 22 GB free, 39.4 t/s on a 256 token greedy run (183/359 drafted
tokens accepted), and holds at depth (16810 token prompt, 299 t/s prefill, 59.2 t/s decode). KV costs about 31 KiB per
token (0.97 GB per 32k), so projected wired is 95.4 GB at 131072 and 99.3 GB at 262144, both under the 110 GB limit;
524288 (107 GB) is the point where there is no headroom left. Only one instance of this model can run at a time.
Default port 8080 also collides with the Signal gateway.
M1 Ultra, greedy, 400 tokens, llama-server /completion; plain decode 33.8 / 34.0 t/s (rewrite a file / write from scratch):
  n_max 1: 38.2 (rewrite)
  n_max 2: 45.3 (rewrite)
  n_max 3: 51.8 / 57.9      accepted 286/336 and 298/303 drafted tokens
  n_max 4: 53.8 / 63.3
  n_max 5: 58.4 / 67.5      accepted 321/388 and 331/340   (+73% / +98%)
Output at n_max 5: the from-scratch generation is byte-identical to plain decoding (2011 bytes); the rewrite diverges at a
near tie (one space after a period) and stays coherent. Before the multi-token fixes (step 5) the same drafter would have
paid 54 ms for a 2 token step instead of 43.7 ms. ds4's own DSpark on this machine: 25.9 against 27.8 t/s plain (slower).
Not tried: n_max above 5 (block_size is 5), parallel slots with speculation, the BF16 drafter (10.9 GB, MXFP4 experts),
agentic prompts with long contexts. The card's own numbers (n_max 2 best, +44%) are for an AMD gfx1151.

Step 7, IQ2_XXS mat-vec (MoE gate/up decode), hand experiments, none kept. test-backend-ops perf, MUL_MAT_ID iq2_xxs,
256 experts, 6 used, m=2048 k=4096 n=1 (13 MB of weights): baseline 57.7 us (225 GB/s); Q2_K down shape (m=4096 k=2048) 47.2 us (340 GB/s).
Isolation on the baseline kernel: loads only 24 us; no sign handling 48.9; table lookup replaced by arithmetic 62.7 (slower:
the grid lookup is not the cost); neither table nor signs 50.1. So the cost is the multiply-accumulate with the int -> float
convert (about 26 us above the loads), the signs add about 9 us, the table is cheap. At this size the kernel is limited by
ALU work per weight, not by bandwidth: 2 bit weights are 4 per byte and M1 Ultra has about 26 ALU ops per byte of bandwidth.
Variants (all correct, all slower): float4 grid table with a 16 entry sign table 108.7 us (8 KB table init per threadgroup,
16 byte gathers); integer grid table, uchar4 -> float4 unpack, float4 sign-nibble table 72.8 us; bytes as half denormals
(no convert, 2^24 applied once per 32 weights, sign bits ORed into bit 15 from a 4 byte mask table) 70.9 us -- the
denormals survive on this GPU (tests pass) but the extra masks and loads cost more than the convert they save.
Left: Mirage's quant_gen search (decoders per machine) for q2_k / iq2_xxs; realistic ceiling about 10-20% of the kernel
(sign handling and convert), roughly 1 ms of the 31 ms decode token.

## Step 8: persistent disk KV cache for llama-server

`--kv-disk-dir PATH` and `--kv-disk-space-mb N` (default 16384, 0 = no limit; env LLAMA_ARG_KV_DISK_DIR / _SPACE_MB).
- A finished request offers the slot state to the disk tier (slot file + checkpoints + draft state, same format as
  `/slots/{id}?action=save`, plus a `.tok` file with the tokens). It is written only when the disk holds fewer than
  min_step (2048) tokens of that prompt, and entries contained in a new one are deleted.
- A new request restores the stored state sharing the longest prefix when that beats the slot's own prefix by 1024+ tokens.
  The live state goes to the RAM prompt cache first if that is enabled.
- Entries are tagged by model (desc, size, params, draft yes/no), listed again at startup, dropped LRU over the budget.
- Not supported with multimodal input. Child/parent (n>1) tasks do not restore.
- Measured (37.4k tokens, DSpark setup): save 123 ms (312 MiB), restore 89 ms; same prompt after a server restart
  1.0 s instead of 106 s. A changed question after the shared prefix reused 35.4k tokens (7 s).
- The first token text of a reused prefix can differ from the cold run (4 tail tokens are re-evaluated); the same happens
  with plain in-memory reuse without the disk tier, so it is not caused by it.

## Step 9: q8_0 mat-vec, 4 rows per simdgroup, simdgroups by shape

N_R0_Q8_0 2 -> 4, N_SG_Q8_0 4 -> 2; mul_mv picks 1 simdgroup for K <= 1024 (attn_q_b), 4 for rows <= 1024, else 2
(GGML_METAL_Q8_NSG=n forces it). Row pointers are clamped to the last row so ne01 not a multiple of 4 is safe.
Isolated (test-backend-ops perf): 32768 x 1024 75.3 -> 36.5 us, 4096 x 8192 45.3 -> 41.2, 4096 x 2048 15.7 -> 13.1 (nsg 1 -> 2),
512 x 4096 8.2 -> 6.8. End to end tg32 @ d4096, interleaved A/B (DYLD_LIBRARY_PATH per copy: llama-bench has an absolute
rpath into build/bin, so copied binaries silently load the same libraries without it): 32.47 -> 32.97 t/s (+1.5%).
MUL_MAT q8_0 132/132 and MUL_MAT_ID 1086/1086 pass; greedy generation is still coherent ("The capital of France is Paris. It is located in the north-central part...").

## Step 10: fused top-k mask select tail (CSA indexer chain)

kernel_top_k_mask_select (fused TOP_K + CONT + TOP_K_MASK) was slower than the unfused chain at 37120 columns / top 512
(163 us vs 87 us). The radix passes are fine; the tail was slow: each thread walked a contiguous chunk (lanes 148 bytes
apart) and the tie ranking ran even when no tie needed truncating. Now the last pass reports the count of the chosen
bucket; when it equals the number still wanted (or top_k >= ncols) the kernel writes the mask with a coalesced loop and
returns. Chain: 163 -> 73 us (standalone tkbench, realistic score distributions); all-equal / narrow-range scores still
take the ranking path (240 / 180 us). Warp-aggregated histogram tried: slower (110 us), histogram is throughput bound.
End to end tg32 @ d147456 (llama-bench, 2 repeats): 23.72 -> 24.70 t/s (+4.1%).
New tests: test_top_k_mask_select (whole-graph compare against CPU, several score distributions). Note the harness perf
mode repeats only the last node, so it cannot time this chain; use a standalone benchmark.

## Step 11: lightning indexer decode / verify kernel, Q in registers

kernel_lightning_indexer_dec took one threadgroup per 8 keys and restaged all of Q (64 heads x 128, f32 -> half,
32 KB read) for each of them: 16x more Q traffic than K. At 147k context (36864 compressed keys) that was 205 us per
CSA layer for one token. Now one threadgroup per query token and range of keys (args.nkptg, about 512 threadgroups):
Q is staged once, each simdgroup keeps Q^T of its 8 heads in registers, and the keys are walked in chunks of 32
(stage, 4 independent 8x8 accumulators computing K*Q^T, one lane per key sums ReLU(qk)*w over the heads in order).
It also takes 3-8 query tokens (DSpark verify), which used the batched prefill kernel before (GGML_METAL_LID_DEC_MAX,
default 8).
Isolated (test-backend-ops perf, kv 36864, 64 heads, f16 K): 1 token 205 -> 73 us, 2 tokens 400 -> 118, 6 tokens
559 -> 325. Steps: Q in registers 205 -> 82; K*Q^T instead of Q*K^T (plain K tile loads, Q^T loaded transposed once)
82 -> 73. Tried and dropped: f16 K tiles read straight from device memory (275 us, 8 simdgroups re-read each tile),
2 tokens per threadgroup sharing the K chunk (177 vs 118 us), the threadgroup count (128..4096 all within 5%).
Now the tile products dominate (68 us without K staging and the head sum): about 9 TFLOPS.
New tests: few-token cases (1, 2, 3, 6, 8 tokens; 17 / 65 / 1000 / 4133 keys; f16 and q8_0; 1 and 4 streams);
LIGHTNING_INDEXER 272/272; a sabotaged head sum fails 128 of them.
End to end at d147456 (llama-bench, 2 repeats; A = libraries of the top-k commit via DYLD_LIBRARY_PATH, B = new):
tg32 25.10 -> 26.71 t/s (+6.4%, 39.8 -> 37.4 ms per token); pp6 (DSpark-like 6-token verify step) 58.61 -> 61.32 t/s
(+4.6%, 102.4 -> 97.8 ms per step).
