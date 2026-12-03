# DSV4 llama.cpp work list (ranked, re-rank when new data arrives)

Machine: M1 Ultra 128 GB. Model: ds4f-q2.gguf (IQ2_XXS/Q2_K), optional DSpark drafter.
Numbers are real unless marked (est). "Profiled" times come from GGML_METAL_OP_PROFILE=1
and are inflated by one encoder per op: use them to rank, not to sum.

Reference numbers (2026-12-03):
- plain decode 33 t/s at depth 0, 23.1 t/s at 147k depth
- DSpark at 147k (5 draft tokens): 29.4 / 25.4 / 44.9 t/s (code / prose / easy code)
- best speculation setting so far: --spec-draft-p-min 0.5 (32.1 / 29.5 / 44.5) or n-max 4 (32.1 / 29.2 / 44.8)
- prefill 421 t/s at shallow depth, about 281 t/s at 147k

## Ranked list (by critical path: segment profile, GGML_METAL_OP_PROFILE=seg, one token)

Segment profile totals: 33.5 ms at d=4096, 44.5 ms at d=147456 (real steps 30 and 43 ms). The +11.0 ms from depth is:
CSA indexer +3.9, top-k mask +2.8, CSA attention +1.5, HCA attention +1.1, rest about +1.7 (spread thin).
The csa_k_all CONCAT does not show up on the critical path (it overlaps the indexer), so removing it gains about nothing.

| # | item | critical-path gain (est) | evidence | status |
|---|------|--------------------------|----------|--------|
| 1 | CSA indexer chain at depth: lightning indexer scoring (213 us x 16 at 147k) + top-k mask (155 us x 16), fuse or speed up | top-k half DONE (+4.1% at 147k, 1.7 ms); indexer scoring DONE (+6.4% tg / +4.6% 6-token verify at 147k); up to 6.7 ms at 147k, so about 3 ms (+7% decode at depth) if half is recovered; nothing at shallow depth | segment profile: 7.3 ms vs 0.6 ms at 4k | mostly done; scoring now compute-bound (73 us, about 9 TFLOPS), radix/tie paths left |
| 2 | Verify-step profile at 147k (5-6 token step) | decides what speculation is worth at depth | n5 vs n4: a 5-token verify costs more than it earns on hard content | needs a profile first |
| 3 | attn_wo_a (61 us x 43) and attn_out (65 us x 43, merged with hc_comb): q8_0 roofline check | 5.3 ms of the 4k step on the critical path; unknown headroom | segment profile; isolated 4096 x 8192 is 41 us | needs an isolated check |
| 4 | CSA attention at kv=39424 (176 us vs 104 us at 4k) and HCA attention (137 us vs 79 us) | about 2.6 ms together at depth | segment profile | open, look at what the masked keys cost |
| 5 | MoE gate+up+swiglu segment (115 us x 40, 4.6 ms) via Mirage quant_gen / IQ2_XXS decoder | about 1 ms | ALU-bound; three hand variants lost | open, large effort |
| 6 | Speculation settings: p-min 0.6-0.8, p-min with n-max 4, n-gram drafting for tool-call payloads, DSpark plus n-gram | a few t/s on hard content | n-max 6 == n-max 5; p-min 0.5 beat n5 by 3-4 t/s | partly done |
| 7 | Small-segment fusions (hc_mixes 14 us x 86, hc_comb/post chains) | about 1 ms | about 1100 small segments | open |
| 8 | KV cache q8_0 | under 1 ms (est) | attention op is small; concat is hidden | untested, low priority |
| 9 | csa_k_all concat removal (115 us x 16) | about 0 on the critical path | hidden behind the indexer in the segment profile | demoted; revisit only after item 1 (it may become exposed) |
| 10 | Prefill at depth (281 vs 421 t/s): profile prefill at 147k | unknown | measured only end to end | needs a profile |
| - | attn_q_b q8_0 mat-vec | done: +1.5% (0.45 ms) | commit 66e01655a | done |

## Server and cache follow-ups (not kernel work)
- Disk cache: test several slots, tool-call conversations (re-rendered history vs stored tokens), n>1 requests; async save;
  delete entries of old tags (a tag change leaves orphans); confirm how --cache-ram behaves with the DSpark drafter.
- Hermes setup: add --spec-draft-p-min 0.5 to the launch command.
- Reasoning effort: real evaluation of none/high/max when the machine is free; check the V4.1 template.
- Agent-style prompt test with DSpark and parallel slots.

## How to re-rank
After each measurement, update the evidence column, move the item, and add a line to the log below.

## Log
- 2026-12-03: depth profile (4k vs 147k) shows the +9.7 ms per token comes from the CSA indexer, top-k mask and
  concat (about 9.3 ms profiled), not from KV bytes. Items 2-4 added; KV q8_0 demoted.
- 2026-12-03: speculation sweep at 147k: n-max above 5 does nothing, n-max 4 and p-min 0.5 beat 5.
- 2026-12-03: attn_q_b q8_0 mat-vec: 4 rows per simdgroup, simdgroups by shape (K<=1024: 1; rows<=1024: 4; else 2).
  Isolated 75.3 -> 36.5 us (2.07x), 4096 x 8192 45.3 -> 41.2 us. End to end (interleaved A/B, tg32 @ d4096, 3 rounds)
  32.47 -> 32.97 t/s (+1.5%, about 0.45 ms), far below the 1.7 ms the isolated number suggests: the op overlaps other work
  in the graph, so isolated gains overstate the critical-path gain. Lesson: rank items by the segment profile
  (GGML_METAL_OP_PROFILE=seg), not by isolated op timings.
- 2026-12-03: segment (critical path) profile at d=4096 vs d=147456 replaced the per-op ranking: the indexer chain is
  +6.7 ms of the +11.0 ms; the concat is hidden; attn_wo_a / attn_out (5.3 ms at 4k) added as an item to check.
- 2026-12-03: top-k mask select tail fix (no tie truncation needed -> coalesced write): chain 163 -> 73 us; tg32 @ d147456
  23.72 -> 24.70 t/s (+4.1%). Remaining in item 1: lightning indexer scoring (213 us x 16), radix passes, tie path.
- 2026-12-03: verify-step profile (6 tokens at 147k): MoE expert matmuls are 41% of a DSpark verify step. Real routing in
  6-token windows: about 21 distinct experts per 36 pairs (1.7x reuse); per window 13.9 experts get 1 token, 3.9 get 2,
  3.6 get 3-6. Grouped MUL_MAT_ID (MMA for shared experts + plain path for single-token ones) is correct but slower on
  real routing (338 vs 290 us at 6 tokens; 146 vs 290 only when all tokens share 6 experts): the generic few-row MMA
  iq2_xxs dequant runs at about 90 GB/s vs 225 GB/s for the mat-vec, plus 15-45 us of scan/second-dispatch overhead.
  Committed opt-in (GGML_METAL_MMID_GRP=1, off by default). Revisit with fast few-row IQ2_XXS/Q2_K MMA decoders
  (Mirage quant_gen) or MMA only for experts with 3+ tokens. Next: lightning indexer scoring (item 1).
- 2026-12-03: lightning indexer decode/verify kernel keeps Q in registers (was restaging all of Q per 8 keys) and also
  takes 3-8 token verify steps: isolated 205 -> 73 us (1 token), 559 -> 325 us (6 tokens); tg32 @ d147456
  25.10 -> 26.71 t/s (+6.4%), pp6 @ d147456 58.61 -> 61.32 t/s (+4.6%).
