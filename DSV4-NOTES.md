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
